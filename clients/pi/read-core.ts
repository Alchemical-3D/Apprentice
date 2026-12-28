/**
 * Pure Node smart read router:
 * - <0.1ms secret/CAD/symlink-escape firewall on ALL paths
 * - Single-fd open+fstat+read for <4KB files & bounded <=4KB offset+limit slices (<0.1ms)
 * - Image files -> delegate to Pi's native image reader
 * - >=4KB text files -> persistent warm Python worker `apprentice_read`
 */
import fs from "node:fs";
import fsp from "node:fs/promises";
import path from "node:path";
import { StringDecoder } from "node:string_decoder";
import { type SessionPolicy, formatTokenCount } from "./policy.ts";
import {
  READ_FLOOR_BYTES,
  checkPathNameSecurity,
  checkPathSecurity,
  hasBinaryNul,
  inspectPathSecurity,
  isBinaryExtension,
  isImageExtension,
  isPathWithin,
  loadForbiddenSegments,
  resolveInputPath,
} from "./security.ts";
import { type ApprenticeWorker } from "./worker.ts";

const FAST_READ_SCRATCH = Buffer.allocUnsafe(65_536);
const LOCAL_HIGH_CTX_SLICE_BYTES = 49_152;
const LOCAL_HIGH_CTX_BATCH_FAST_BYTES = 16_384;
const INFLIGHT_SYNC_GPU_OWNERS = new WeakMap<SessionPolicy, symbol[]>();
const POST_EDIT_MAX_BYTES = 512 * 1024;
const SLICE_SUFFIX_RE = /(?:#L?\d+(?:-L?\d+)?|:L?\d+(?:-L?\d+)?)$/i;
const GLOB_META_RE = /[*?[\]{}]/;
const FALLBACK_STATUSES: ReadonlySet<string> = new Set(["handoff_to_cloud", "busy", "unsupported", "error"]);
const JSONC_FILE_RE = /^(?:tsconfig(?:\.[^.]+)?|jsconfig(?:\.[^.]+)?|devcontainer|biome|tslint|cspell)\.json$/i;
const JSONC_DIR_SEGMENTS: ReadonlySet<string> = new Set([".vscode", ".devcontainer", ".zed"]);

export interface ApprenticeTelemetry {
  tool: "read" | "apprentice_read" | "apprentice_review" | "apprentice_runtime" | "bash_sieve";
  route?: string;
  mode?: string;
  tier?: string;
  status?: string;
  net_tokens_saved?: number;
  native_baseline_tokens?: number;
  elapsed_ms?: number;
  anchored_pct?: number;
  raw_bytes?: number;
  out_bytes?: number;
  verdict?: string;
}

export function extractWorkerTelemetry(
  tool: ApprenticeTelemetry["tool"],
  resp: Record<string, unknown>,
  savedTokens: number,
  wallMs: number,
  extras?: Partial<ApprenticeTelemetry>,
): ApprenticeTelemetry {
  const metrics = (resp.metrics && typeof resp.metrics === "object")
    ? (resp.metrics as Record<string, unknown>)
    : null;
  const grounding = (resp.grounding && typeof resp.grounding === "object")
    ? (resp.grounding as Record<string, unknown>)
    : null;
  const nativeBase = typeof metrics?.native_baseline_tokens === "number" ? metrics.native_baseline_tokens : typeof resp.native_baseline_tokens === "number" ? resp.native_baseline_tokens : undefined;
  return {
    tool,
    mode: typeof resp.mode === "string" ? resp.mode : extras?.mode,
    tier: typeof resp.tier === "string" ? resp.tier : (extras?.tier || "0-GPU"),
    status: typeof resp.status === "string" ? resp.status : (extras?.status || "ok"),
    net_tokens_saved: savedTokens,
    elapsed_ms: Math.round((typeof metrics?.elapsed_s === "number" ? metrics.elapsed_s * 1000 : wallMs) * 100) / 100,
    ...(nativeBase !== undefined ? { native_baseline_tokens: nativeBase } : {}),
    ...(typeof grounding?.verified_pct === "number" ? { anchored_pct: grounding.verified_pct } : {}),
    ...extras,
  };
}

export interface SmartReadParams {
  path: string;
  offset?: number;
  limit?: number;
  task?: string;
  mode?: string;
  async_job?: boolean;
}

export type SmartReadOutcome =
  | {
      kind: "text";
      text: string;
      route: "fast_path" | "fast_slice" | "worker" | "binary_notice" | "disabled_native";
      savedTokens: number;
      mode?: string;
      tier?: string;
      badge?: string;
      submittedJobId?: string;
      submittedKind?: string;
      telemetry?: ApprenticeTelemetry;
    }
  | { kind: "delegate_native_image"; absolutePath: string };

export interface ApprenticeReadParams {
  files: string[];
  task?: string;
  mode?: string;
  repo?: string;
  async_job?: boolean;
}

export interface ApprenticeReadOutcome {
  text: string;
  badge: string;
  mode: string;
  tier: string;
  savedTokens: number;
  submittedJobId?: string;
  submittedKind?: string;
  telemetry?: ApprenticeTelemetry;
}

const OUTLINE_EXTENSIONS: ReadonlySet<string> = new Set([
  ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go", ".rs", ".c", ".h", ".cpp", ".cc", ".hpp",
  ".java", ".cs", ".rb", ".sh", ".bash", ".zsh", ".php", ".kt", ".swift",
  ".md", ".rst", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
]);
const LOG_EXTENSIONS: ReadonlySet<string> = new Set([".log", ".out", ".err", ".trace"]);

function detectImageMagic(b: Buffer): boolean {
  if (b.length < 4) return false;
  return (
    (b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) || // PNG
    (b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) || // JPEG
    (b[0] === 0x47 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x38) || // GIF
    (b[0] === 0x42 && b[1] === 0x4d) || // BMP
    (b.length >= 12 &&
      b[0] === 0x52 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x46 &&
      b[8] === 0x57 && b[9] === 0x45 && b[10] === 0x42 && b[11] === 0x50) // WEBP
  );
}

function sliceLines(content: string, offset?: number, limit?: number): string {
  const lines = content.split("\n");
  const start = offset !== undefined && offset > 0 ? Math.floor(offset) - 1 : 0;
  if (start >= lines.length && lines.length > 0) {
    throw new Error(`Offset ${offset} is beyond end of file (${lines.length} lines total)`);
  }
  const end = limit !== undefined && limit >= 0 ? Math.min(start + Math.floor(limit), lines.length) : lines.length;
  const body = lines.slice(start, end).join("\n");
  return end < lines.length ? `${body}\n\n[${lines.length - end} more lines in file. Use offset=${end + 1} to continue.]` : body;
}

function tryBoundedFastSliceFromFd(
  fd: number,
  initialBytesRead: number,
  fileSize: number,
  offset: number,
  limit: number,
  maxBytes = READ_FLOOR_BYTES,
): string | null {
  if (!Number.isInteger(offset) || offset < 1 || !Number.isInteger(limit) || limit < 1) return null;
  const startLine = offset - 1;
  const endLine = startLine + limit;
  const selected: string[] = [];
  const decoder = new StringDecoder("utf8");
  let lineIdx = 0;
  let selectedBytes = 0;
  let carry = "";
  let hasMore = false;
  let bytesRead = initialBytesRead;
  let filePos = initialBytesRead;

  while (bytesRead > 0) {
    const chunkText = decoder.write(FAST_READ_SCRATCH.subarray(0, bytesRead));
    const parts = (carry + chunkText).split("\n");
    carry = parts.pop() ?? "";
    for (const ln of parts) {
      if (lineIdx >= startLine && lineIdx < endLine) {
        selectedBytes += Buffer.byteLength(ln, "utf8") + (selected.length > 0 ? 1 : 0);
        if (selectedBytes > maxBytes) return null;
        selected.push(ln);
      } else if (lineIdx >= endLine) {
        hasMore = true;
        break;
      }
      lineIdx++;
    }
    if (hasMore || filePos >= fileSize) break;
    bytesRead = fs.readSync(fd, FAST_READ_SCRATCH, 0, FAST_READ_SCRATCH.length, filePos);
    filePos += bytesRead;
  }

  if (!hasMore) {
    const tail = carry + decoder.end();
    if (tail.length > 0) {
      if (lineIdx >= startLine && lineIdx < endLine) {
        if (selectedBytes + Buffer.byteLength(tail, "utf8") + (selected.length > 0 ? 1 : 0) > maxBytes) return null;
        selected.push(tail);
      } else if (lineIdx >= endLine) {
        hasMore = true;
      }
      lineIdx++;
    }
  }

  if (startLine >= Math.max(lineIdx, 1) && selected.length === 0) {
    throw new Error(`Offset ${offset} is beyond end of file (${lineIdx} lines total)`);
  }
  const out = selected.join("\n");
  return hasMore ? `${out}\n\n[More lines remain in file. Use offset=${endLine + 1} to continue.]` : out;
}

/** Shared compact formatter for Apprentice read & bash-sieve worker responses. */
export function formatWorkerSections(resp: Record<string, unknown>, includeSlices = true): string[] {
  const parts: string[] = [];
  if (typeof resp.summary === "string" && resp.summary.trim()) parts.push(resp.summary.trim());

  const slices = includeSlices && Array.isArray(resp.slices) ? (resp.slices as Array<Record<string, unknown>>) : [];
  for (const sl of slices) {
    if (typeof sl.text === "string" && sl.text.trim()) parts.push(sl.text.trimEnd());
  }

  for (const blk of (Array.isArray(resp.blocks) ? (resp.blocks as Array<Record<string, unknown>>) : [])) {
    const txt = typeof blk.text === "string" ? blk.text.trimEnd() : "";
    if (!txt) continue;
    const hdr = [blk.file, blk.lines].filter(Boolean).join("#");
    const labels = Array.isArray(blk.labels) ? (blk.labels as unknown[]).map((x) => (typeof x === "string" ? x.trim() : "")).filter(Boolean) : [];
    const sfx = labels.length > 0 ? ` [${labels.join("; ")}]` : "";
    parts.push(hdr ? `--- ${hdr}${sfx} ---\n${txt}` : sfx ? `${sfx.trim()}\n${txt}` : txt);
  }
  const items = Array.isArray(resp.items) ? resp.items : [];
  if (items.length > 0 && slices.length === 0) {
    const rendered = items.map((it) => (typeof it === "string" ? it : JSON.stringify(it))).join("\n");
    if (rendered) parts.push(rendered);
  }
  const anchors = Array.isArray(resp.outline_anchors) ? (resp.outline_anchors as unknown[]).map((x) => (typeof x === "string" ? x.trim() : "")).filter(Boolean) : [];
  if (anchors.length > 0) parts.push(`Outline anchors:\n${anchors.join("\n")}`);
  return parts;
}

function chooseDefaultWorkerMode(filePath: string, task: string): string {
  if (task) return "auto";
  const ext = path.extname(filePath).toLowerCase();
  return LOG_EXTENSIONS.has(ext) ? "sieve" : OUTLINE_EXTENSIONS.has(ext) ? "outline" : "extract";
}

const BURST_SUBMIT_NOTE = "Queued behind active 1-slot sidecar call; full result will auto-deliver on completion.";

function localReadOutcome(
  route: "fast_path" | "fast_slice" | "binary_notice" | "disabled_native",
  text: string,
  rawBytes: number,
  t0: number,
  tier = "0-GPU",
): SmartReadOutcome {
  return {
    kind: "text", text, route, savedTokens: 0,
    telemetry: {
      tool: "read", route, tier, status: "ok", net_tokens_saved: 0,
      raw_bytes: rawBytes, out_bytes: Buffer.byteLength(text, "utf8"),
      elapsed_ms: Math.round((performance.now() - t0) * 100) / 100,
    },
  };
}

function submittedBadge(jobId: string, burst: boolean): string {
  return burst ? `apprentice:async(burst) · ${jobId}` : `apprentice:async · ${jobId}`;
}

export async function executeSmartRead(
  params: SmartReadParams,
  opts: { cwd: string; worker: ApprenticeWorker; policy: SessionPolicy; signal?: AbortSignal; allowBurstAutoEnqueue?: boolean },
): Promise<SmartReadOutcome> {
  const { cwd, worker, policy, signal, allowBurstAutoEnqueue } = opts;

  const t0 = performance.now();
  const sec = inspectPathSecurity(params.path, cwd);
  if (sec.blocked) throw new Error(`[APPRENTICE_SECURITY_BLOCKED] ${sec.blocked}`);
  const { unresolved: absolutePath, realPath: realTarget, realCwd } = sec;

  if (isImageExtension(absolutePath)) {
    if (fs.statSync(realTarget).isDirectory()) {
      throw new Error(`EISDIR: illegal operation on a directory, read '${params.path}'`);
    }
    return { kind: "delegate_native_image", absolutePath };
  }

  const explicitWorkerReq = Boolean(params.task?.trim() || params.mode?.trim() || params.async_job);
  const wantBoundedSlice =
    params.offset !== undefined && !explicitWorkerReq && !policy.isDisabled();

  const fd = fs.openSync(realTarget, "r");
  try {
    const st = fs.fstatSync(fd);
    if (st.isDirectory()) throw new Error(`EISDIR: illegal operation on a directory, read '${params.path}'`);
    const binaryNotice = (): SmartReadOutcome =>
      localReadOutcome("binary_notice", `[Binary file: ${params.path} (${st.size} bytes) — not decoded as UTF-8 text]`, st.size, t0);
    if (isBinaryExtension(absolutePath)) return binaryNotice();

    const maxSliceBytes = policy.isHighContextLocal() ? LOCAL_HIGH_CTX_SLICE_BYTES : READ_FLOOR_BYTES;
    const probeCap = st.size < READ_FLOOR_BYTES
      ? st.size
      : wantBoundedSlice
        ? Math.min(st.size, Math.max(16_384, maxSliceBytes), FAST_READ_SCRATCH.length)
        : Math.min(512, st.size);
    const bytesRead = probeCap > 0 ? fs.readSync(fd, FAST_READ_SCRATCH, 0, probeCap, 0) : 0;
    const sample = FAST_READ_SCRATCH.subarray(0, bytesRead);
    if (detectImageMagic(sample)) return { kind: "delegate_native_image", absolutePath };
    if (hasBinaryNul(sample)) return binaryNotice();

    if (st.size < READ_FLOOR_BYTES && !explicitWorkerReq) {
      policy.recordFastPath();
      return localReadOutcome("fast_path", sliceLines(FAST_READ_SCRATCH.toString("utf8", 0, bytesRead), params.offset, params.limit), st.size, t0);
    }

    if (wantBoundedSlice && params.offset !== undefined) {
      const fastSlice = tryBoundedFastSliceFromFd(fd, bytesRead, st.size, params.offset, params.limit ?? 120, maxSliceBytes);
      if (fastSlice !== null) {
        policy.recordFastPath();
        return localReadOutcome("fast_slice", fastSlice, st.size, t0);
      }
    }
  } finally {
    fs.closeSync(fd);
  }

  if (policy.isDisabled()) {
    const raw = await fsp.readFile(realTarget, "utf8");
    return localReadOutcome("disabled_native", sliceLines(raw, params.offset, params.limit), Buffer.byteLength(raw, "utf8"), t0, "OFF");
  }

  policy.syncHostGate();
  const inCwd = isPathWithin(realTarget, realCwd);
  const repo = inCwd ? realCwd : path.dirname(realTarget);
  const relPath = inCwd ? path.relative(realCwd, realTarget).split(path.sep).join("/") : path.basename(realTarget);
  const task = (params.task || "").trim();
  const explicitMode = (params.mode || "").trim().toLowerCase();
  let mode = explicitMode || chooseDefaultWorkerMode(absolutePath, task);
  let fileSpec = relPath;

  if (params.offset !== undefined) {
    const start = Math.max(1, Math.floor(params.offset));
    const count = params.limit !== undefined ? Math.max(1, Math.floor(params.limit)) : 120;
    fileSpec = `${relPath}#L${start}-${start + count - 1}`;
    if (!explicitMode) mode = "slice";
  }

  const out = await runWorkerReadWithFallback({
    toolName: "read",
    worker,
    policy,
    repo,
    files: [fileSpec],
    task,
    mode,
    explicitMode,
    fallback0GpuMode: chooseDefaultWorkerMode(absolutePath, ""),
    scopeLabel: relPath,
    asyncJob: Boolean(params.async_job),
    allowBurstAutoEnqueue,
    signal,
  });
  return { kind: "text", route: "worker", ...out };
}

function isEmptyExtract(resp: Record<string, unknown>): boolean {
  if (resp.status !== "ok" || resp.mode !== "extract") return false;
  const has = (k: string) => Array.isArray(resp[k]) && (resp[k] as unknown[]).length > 0;
  return !has("blocks") && !has("items") && !has("slices") && !has("chunks");
}

export async function withSyncGpuSlot<T>(
  policy: SessionPolicy,
  enabled: boolean,
  awaitCal: boolean,
  signal: AbortSignal | undefined,
  fn: (autoEnqueuedBurst: boolean) => Promise<T>,
): Promise<T> {
  if (!enabled) {
    if (awaitCal) await policy.awaitCalibration(12_000, signal);
    return fn(false);
  }
  const token = Symbol("sync_gpu");
  let q = INFLIGHT_SYNC_GPU_OWNERS.get(policy);
  if (!q) { q = []; INFLIGHT_SYNC_GPU_OWNERS.set(policy, q); }
  if (q.length >= 1 && policy.isSingleSlotSplitCompute()) {
    if (awaitCal) await policy.awaitCalibration(12_000, signal);
    return fn(true);
  }
  q.push(token);
  let active = true;
  const release = () => {
    if (!active) return;
    active = false;
    const cur = INFLIGHT_SYNC_GPU_OWNERS.get(policy);
    if (!cur) return;
    const idx = cur.indexOf(token);
    if (idx !== -1) cur.splice(idx, 1);
    if (cur.length === 0) INFLIGHT_SYNC_GPU_OWNERS.delete(policy);
  };
  try {
    if (awaitCal) await policy.awaitCalibration(12_000, signal);
    const cur = INFLIGHT_SYNC_GPU_OWNERS.get(policy);
    if (policy.isSingleSlotSplitCompute() && cur && cur[0] !== token) { release(); return await fn(true); }
    return await fn(false);
  } finally { release(); }
}

async function runWorkerReadWithFallback(opts: {
  toolName: "read" | "apprentice_read";
  worker: ApprenticeWorker;
  policy: SessionPolicy;
  repo: string;
  files: string[];
  task: string;
  mode: string;
  explicitMode: string;
  fallback0GpuMode: string;
  scopeLabel: string;
  asyncJob?: boolean;
  allowBurstAutoEnqueue?: boolean;
  signal?: AbortSignal;
}): Promise<ApprenticeReadOutcome> {
  const { toolName, worker, policy, repo, files, task, explicitMode, fallback0GpuMode, scopeLabel, asyncJob, allowBurstAutoEnqueue, signal } = opts;
  const t0 = performance.now();
  let mode = opts.mode;
  if (mode === "answer" && !policy.effectiveGpuAllowed()) mode = task ? "extract" : fallback0GpuMode;
  const awaitCal = policy.effectiveGpuAllowed() && (mode === "auto" || mode === "answer");
  const gpuEligible = policy.effectiveGpuAllowed() && (mode === "answer" || (mode === "auto" && Boolean(task)));

  return withSyncGpuSlot(policy, !asyncJob && gpuEligible && Boolean(allowBurstAutoEnqueue), awaitCal, signal, async (autoEnqueuedBurst) => {
    const effectiveAsyncJob = Boolean(asyncJob) || autoEnqueuedBurst;

    const readArgs: Record<string, unknown> = { repo, files, mode, task };
    if (effectiveAsyncJob) readArgs.async_job = true;
    const isSyncGpuRead = !effectiveAsyncJob && (mode === "answer" || mode === "auto") && policy.effectiveGpuAllowed();
    const readTimeoutMs = effectiveAsyncJob ? 15_000 : isSyncGpuRead ? policy.syncGpuCallTimeoutMs() : 30_000;
    let resp = await worker.callTool("apprentice_read", readArgs, { signal, timeoutMs: readTimeoutMs });
    if (effectiveAsyncJob && resp.status === "submitted" && typeof resp.job_id === "string" && resp.job_id) {
      const jobId = resp.job_id, kind = String(resp.kind || "read"), tier = String(resp.tier || policy.getStats().backendTier || "GPU");
      const text = JSON.stringify({ status: "submitted", job_id: jobId, kind, auto_delivery: true, ...(autoEnqueuedBurst ? { auto_enqueued_burst: true, note: BURST_SUBMIT_NOTE } : {}) });
      return {
        text, badge: submittedBadge(jobId, autoEnqueuedBurst), mode: "async", tier, savedTokens: 0, submittedJobId: jobId, submittedKind: kind,
        telemetry: extractWorkerTelemetry(toolName, resp, 0, performance.now() - t0, { route: autoEnqueuedBurst ? "worker_async_burst" : "worker_async", mode: "async", tier, out_bytes: Buffer.byteLength(text, "utf8") }),
      };
    }
    if (FALLBACK_STATUSES.has(String(resp.status || "")) && (mode === "answer" || mode === "auto")) {
      resp = await worker.callTool(
        "apprentice_read",
        { repo, files, mode: task ? "extract" : fallback0GpuMode, task },
        { signal, timeoutMs: 30_000 },
      );
    }
    if (explicitMode !== "extract" && isEmptyExtract(resp)) {
      resp = await worker.callTool("apprentice_read", { repo, files, mode: "outline", task: "" }, { signal, timeoutMs: 30_000 });
    }
    if (resp.status === "error") {
      throw new Error(String(resp.error || resp.reason || "apprentice_read failed"));
    }

    const saved = policy.recordWorkerResult(resp);
    const parts = formatWorkerSections(resp, true);
    if (parts.length === 0) {
      parts.push(String(resp.reason || resp.error || JSON.stringify(resp)));
    }
    const effMode = String(resp.mode || mode);
    const effTier = String(resp.tier || "0-GPU");
    const blocks = Array.isArray(resp.blocks) ? resp.blocks : [];
    if (effMode === "answer" && !resp.summary && blocks.length > 0) {
      const cov = typeof resp.coverage === "string" && resp.coverage ? `, ${resp.coverage}` : "";
      parts.unshift(`Apprentice verified spans across ${scopeLabel} (${blocks.length} verbatim block(s)${cov}):`);
    }
    const grounding = (resp.grounding && typeof resp.grounding === "object")
      ? (resp.grounding as Record<string, unknown>)
      : null;
    const fullyVerifiedAnswer =
      effMode === "answer" &&
      grounding?.verified_pct === 100 &&
      Number(grounding?.flagged_count ?? 0) === 0 &&
      resp.coverage !== "partial";
    const nextHint =
      effMode === "outline"
        ? "use apprentice_read(files=[...], task) for Q&A/audits, or read(path, offset, limit) for exact lines"
        : effMode === "answer"
          ? (fullyVerifiedAnswer
            ? "100% line-verified verbatim spans — cite directly; only slice via read(path, offset, limit) if needed lines were omitted"
            : "partial/flagged coverage — verify missing lines via read(path, offset, limit)")
          : "use read(path, offset, limit) for exact lines";
    parts.push(`[apprentice:${effMode} | ${effTier} | saved ~${saved} tok | ${scopeLabel} — ${nextHint}]`);
    const badge = `apprentice:${effMode} · ${effTier}${saved > 0 ? ` · -${formatTokenCount(saved)} tok` : ""}`;
    const text = parts.join("\n\n");
    const telemetry = extractWorkerTelemetry(toolName, resp, saved, performance.now() - t0, {
      route: "worker",
      mode: effMode,
      tier: effTier,
      out_bytes: Buffer.byteLength(text, "utf8"),
    });
    return { text, badge, mode: effMode, tier: effTier, savedTokens: saved, telemetry };
  });
}

function stripSliceSpec(spec: string): string {
  return spec.trim().replace(SLICE_SUFFIX_RE, "");
}

export function assertSpecsSafe(specs: string[] | undefined, repo: string): void {
  const repoSec = inspectPathSecurity(repo, repo);
  if (repoSec.blocked) throw new Error(`[APPRENTICE_SECURITY_BLOCKED] ${repoSec.blocked}`);
  if (!Array.isArray(specs)) return;
  const forbidden = loadForbiddenSegments();
  for (const raw of specs) {
    const clean = stripSliceSpec(String(raw || ""));
    if (!clean) continue;
    if (GLOB_META_RE.test(clean)) {
      for (const seg of clean.split(/[\\/]+/)) {
        if (!seg) continue;
        const low = seg.toLowerCase();
        if (forbidden.has(low)) {
          throw new Error(`[APPRENTICE_SECURITY_BLOCKED] Forbidden path segment ['${low}'] in ${clean}`);
        }
        if (low === ".env" || low.startsWith(".env.") || low.startsWith(".env*")) {
          throw new Error(`[APPRENTICE_SECURITY_BLOCKED] Credential glob blocked: ${clean}`);
        }
        const segErr = checkPathNameSecurity(seg);
        if (segErr) throw new Error(`[APPRENTICE_SECURITY_BLOCKED] ${segErr}`);
      }
      const metaIdx = clean.search(GLOB_META_RE);
      const staticPrefix = clean.slice(0, metaIdx).replace(/[\\/][^\\/]*$/, "");
      if (staticPrefix) {
        const prefixErr = checkPathSecurity(staticPrefix, repo);
        if (prefixErr) throw new Error(`[APPRENTICE_SECURITY_BLOCKED] ${prefixErr}`);
      }
      continue;
    }
    const err = checkPathSecurity(clean, repo);
    if (err) throw new Error(`[APPRENTICE_SECURITY_BLOCKED] ${err}`);
  }
}

/**
 * Multi-file / dir / glob grounded batch read routed through warm Apprentice worker.
 * Auto-uses local GPU when online & allowed; cleanly falls back to 0-GPU extract/outline
 * when offline, busy, over-cap, Tier S, or in 0-GPU mode.
 */
function tryLocalSmallBatchFastRead(files: string[], repo: string, t0: number): ApprenticeReadOutcome | null {
  const seen = new Set<string>();
  const resolved: Array<{ real: string; rel: string }> = [];
  let totalBytes = 0;
  for (const rawSpec of files) {
    const spec = (rawSpec || "").trim();
    if (!spec || GLOB_META_RE.test(spec) || SLICE_SUFFIX_RE.test(spec)) return null;
    const sec = inspectPathSecurity(spec, repo);
    if (sec.blocked || isImageExtension(sec.unresolved) || isBinaryExtension(sec.unresolved) || LOG_EXTENSIONS.has(path.extname(sec.unresolved).toLowerCase())) return null;
    if (seen.has(sec.realPath)) continue;
    seen.add(sec.realPath);
    let st: fs.Stats;
    try { st = fs.statSync(sec.realPath); } catch { return null; }
    if (!st.isFile() || (totalBytes += st.size) > LOCAL_HIGH_CTX_BATCH_FAST_BYTES) return null;
    const rel = isPathWithin(sec.realPath, repo) ? path.relative(repo, sec.realPath).split(path.sep).join("/") : path.basename(sec.realPath);
    resolved.push({ real: sec.realPath, rel });
  }
  if (resolved.length === 0 || totalBytes === 0) return null;
  const sections: string[] = [];
  for (const item of resolved) {
    let buf: Buffer;
    try { buf = fs.readFileSync(item.real); } catch { return null; }
    if (hasBinaryNul(buf) || detectImageMagic(buf)) return null;
    const raw = buf.toString("utf8");
    const lines = raw.endsWith("\n") ? raw.slice(0, -1).split("\n") : raw.split("\n");
    sections.push(`--- ${item.rel}#L1-L${lines.length} ---\n${lines.map((ln, i) => `${i + 1}: ${ln}`).join("\n")}`);
  }
  sections.push(`[apprentice:fast_batch | 0-GPU | ${resolved.length} file(s), ${totalBytes} B — full verbatim source; cite directly without re-reading]`);
  const text = sections.join("\n\n");
  return {
    text, badge: `apprentice:fast_batch · 0-GPU · ${resolved.length}f`, mode: "fast_batch", tier: "0-GPU", savedTokens: 0,
    telemetry: {
      tool: "apprentice_read", route: "fast_batch", mode: "fast_batch", tier: "0-GPU", status: "ok",
      net_tokens_saved: 0, raw_bytes: totalBytes, out_bytes: Buffer.byteLength(text, "utf8"),
      elapsed_ms: Math.round((performance.now() - t0) * 100) / 100,
    },
  };
}

export async function executeApprenticeRead(
  params: ApprenticeReadParams,
  opts: { cwd: string; worker: ApprenticeWorker; policy: SessionPolicy; signal?: AbortSignal; allowBurstAutoEnqueue?: boolean },
): Promise<ApprenticeReadOutcome> {
  const { cwd, worker, policy, signal, allowBurstAutoEnqueue } = opts;
  if (policy.isDisabled()) {
    return {
      text: "Apprentice is OFF (user override). Use read(path) or apprentice_runtime(action='on'|'0gpu') to re-enable.",
      badge: "apprentice:off",
      mode: "off",
      tier: "OFF",
      savedTokens: 0,
    };
  }
  if (!Array.isArray(params.files) || params.files.length === 0) {
    throw new Error("apprentice_read requires a non-empty `files` array.");
  }

  const repo = resolveInputPath(params.repo || cwd, cwd);
  assertSpecsSafe(params.files, repo);
  policy.syncHostGate();

  const task = (params.task || "").trim();
  const explicitMode = (params.mode || "").trim().toLowerCase();
  if (policy.isHighContextLocal() && !params.async_job && (!explicitMode || explicitMode === "auto")) {
    const fastBatch = tryLocalSmallBatchFastRead(params.files, repo, performance.now());
    if (fastBatch) { policy.recordFastPath(); return fastBatch; }
  }
  return runWorkerReadWithFallback({
    toolName: "apprentice_read",
    worker,
    policy,
    repo,
    files: params.files,
    task,
    mode: explicitMode || "auto",
    explicitMode,
    fallback0GpuMode: "outline",
    scopeLabel: `${params.files.length} spec(s)`,
    asyncJob: Boolean(params.async_job),
    allowBurstAutoEnqueue,
    signal,
  });
}

const GPU_FOCUS_ALIASES: ReadonlySet<string> = new Set(["gpu", "critic", "second-eyes", "second_eyes"]);

function splitUnquotedPlus(text: string): string[] {
  const parts: string[] = [];
  let buf = "";
  let quote: string | null = null;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quote !== null) {
      if (quote === '"' && ch === "\\" && i + 1 < text.length && (text[i + 1] === '"' || text[i + 1] === "\\")) {
        buf += ch + text[i + 1];
        i++;
        continue;
      }
      buf += ch;
      if (ch === quote) quote = null;
    } else if (ch === "'" || ch === '"') {
      quote = ch;
      buf += ch;
    } else if (ch === "+") {
      parts.push(buf);
      buf = "";
    } else {
      buf += ch;
    }
  }
  parts.push(buf);
  return parts;
}

function classifyReviewFocusSegment(seg: string): "gpu" | "diff" | "tests" | "validators" | null {
  const s = seg.trim();
  if (!s) return null;
  const low = s.toLowerCase();
  if (GPU_FOCUS_ALIASES.has(low)) return "gpu";
  for (const alias of GPU_FOCUS_ALIASES) {
    if (low.startsWith(`${alias}:`)) return "gpu";
  }
  if (low === "diff") return "diff";
  if (low === "tests" || low.startsWith("tests:")) return "tests";
  if (low === "validators" || low.startsWith("validators:")) return "validators";
  return null;
}

/** Exact client-side mirror of Python `parse_review_focus` GPU intent detection. */
export function focusRequestsGpu(focus: string, deep?: boolean): boolean {
  const clean = (focus || "").trim();
  if (!clean) return Boolean(deep);
  const rawParts = splitUnquotedPlus(clean);
  if (rawParts.length > 1) {
    const nonEmpty = rawParts.map((p) => p.trim()).filter(Boolean);
    if (nonEmpty.length > 0) {
      const kinds = nonEmpty.map(classifyReviewFocusSegment);
      if (kinds.every((k) => k !== null)) return kinds.includes("gpu");
    }
  }
  return classifyReviewFocusSegment(clean) === "gpu";
}

export async function executeApprenticeReview(
  params: { repo?: string; files?: string[]; include_git_diff?: boolean; focus?: string; deep?: boolean; async_job?: boolean },
  opts: { cwd: string; worker: ApprenticeWorker; policy: SessionPolicy; signal?: AbortSignal; allowBurstAutoEnqueue?: boolean },
) {
  const { cwd, worker, policy, signal, allowBurstAutoEnqueue } = opts;
  const repo = resolveInputPath(params.repo || cwd, cwd);
  assertSpecsSafe(params.files, repo);
  policy.syncHostGate();
  const focus = params.focus || "";
  const gpuRequested = policy.effectiveGpuAllowed() && focusRequestsGpu(focus, Boolean(params.deep));
  const t0 = performance.now();
  return withSyncGpuSlot(policy, !params.async_job && gpuRequested && Boolean(allowBurstAutoEnqueue), gpuRequested, signal, async (autoEnqueuedBurst) => {
    const effectiveAsyncJob = Boolean(params.async_job) || autoEnqueuedBurst;
    const timeoutMs = effectiveAsyncJob ? 15_000 : gpuRequested ? policy.syncGpuCallTimeoutMs() : 60_000;
    const resp = await worker.callTool(
      "apprentice_review",
      { repo, files: params.files, include_git_diff: params.include_git_diff ?? true, focus, deep: Boolean(params.deep), async_job: effectiveAsyncJob },
      { signal, timeoutMs },
    );
    const saved = policy.recordWorkerResult(resp);
    const isSub = resp.status === "submitted" && typeof resp.job_id === "string" && Boolean(resp.job_id);
    const unrecognizedFocus = resp.unrecognized_focus === true;
    const verdict = unrecognizedFocus ? "focus-warn" : String(resp.verdict || resp.status || "ok");
    const tier = String(resp.tier || "0-GPU");
    const text = isSub && autoEnqueuedBurst
      ? JSON.stringify({ ...resp, auto_delivery: true, auto_enqueued_burst: true, note: BURST_SUBMIT_NOTE })
      : JSON.stringify(resp);
    const badge = isSub ? submittedBadge(String(resp.job_id), autoEnqueuedBurst) : `apprentice:review · ${tier} · ${verdict}`;
    return {
      text, badge, status: String(resp.status || "ok"), tier,
      ...(isSub ? { submittedJobId: String(resp.job_id), submittedKind: String(resp.kind || "review"), autoEnqueuedBurst } : {}),
      telemetry: extractWorkerTelemetry("apprentice_review", resp, saved, performance.now() - t0, {
        route: isSub ? (autoEnqueuedBurst ? "worker_async_burst" : "worker_async") : undefined,
        mode: unrecognizedFocus ? "cpu" : (focus || "diff"), tier, verdict, out_bytes: Buffer.byteLength(text, "utf8"),
      }),
    };
  });
}

function isJsoncPath(filePath: string): boolean {
  if (JSONC_FILE_RE.test(path.basename(filePath))) return true;
  return filePath.split(/[\\/]+/).some((seg) => JSONC_DIR_SEGMENTS.has(seg.toLowerCase()));
}

/**
 * Proactive silent-when-clean 0-GPU syntax check for `.json` (strict JSON, skipping JSONC)
 * and `.py` (via warm persistent worker RPC, zero subprocess spawns, zero telemetry pollution).
 */
export async function checkEditedFileSyntax(
  rawPath: string,
  opts: { cwd: string; worker?: ApprenticeWorker },
): Promise<string | null> {
  const ext = path.extname(rawPath || "").toLowerCase();
  if (ext !== ".json" && ext !== ".py") return null;

  const sec = inspectPathSecurity(rawPath, opts.cwd);
  if (sec.blocked) return null;
  if (ext === ".json" && isJsoncPath(sec.realPath)) return null;

  let st: fs.Stats;
  try {
    st = fs.statSync(sec.realPath);
  } catch {
    return null;
  }
  if (!st.isFile() || st.size === 0 || st.size > POST_EDIT_MAX_BYTES) return null;

  const rel = isPathWithin(sec.realPath, sec.realCwd)
    ? path.relative(sec.realCwd, sec.realPath).split(path.sep).join("/")
    : path.basename(sec.realPath);

  if (ext === ".json") {
    try {
      const raw = fs.readFileSync(sec.realPath, "utf8");
      JSON.parse(raw.charCodeAt(0) === 0xfeff ? raw.slice(1) : raw);
      return null;
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      return `[apprentice:check] JSON syntax error in ${rel}: ${msg}`;
    }
  }

  if (!opts.worker) return null;
  try {
    const res = await opts.worker.checkSyntax(sec.realPath);
    if (!res.ok) {
      return `[apprentice:check] Python syntax error in ${rel}:${res.line || 0}: ${res.msg || "invalid syntax"}`;
    }
    return null;
  } catch {
    return null; // Fail-open on unavailable/older worker
  }
}
