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

const FAST_READ_SCRATCH = Buffer.allocUnsafe(16_384);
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
  const workerElapsedMs = typeof metrics?.elapsed_s === "number"
    ? Math.round(metrics.elapsed_s * 1000 * 100) / 100
    : Math.round(wallMs * 100) / 100;
  const nativeBase = typeof metrics?.native_baseline_tokens === "number"
    ? metrics.native_baseline_tokens
    : (typeof resp.native_baseline_tokens === "number" ? resp.native_baseline_tokens : undefined);
  const anchored = typeof grounding?.verified_pct === "number"
    ? grounding.verified_pct
    : undefined;
  const out: ApprenticeTelemetry = {
    tool,
    mode: typeof resp.mode === "string" ? resp.mode : extras?.mode,
    tier: typeof resp.tier === "string" ? resp.tier : (extras?.tier || "0-GPU"),
    status: typeof resp.status === "string" ? resp.status : (extras?.status || "ok"),
    net_tokens_saved: savedTokens,
    elapsed_ms: workerElapsedMs,
    ...extras,
  };
  if (nativeBase !== undefined) out.native_baseline_tokens = nativeBase;
  if (anchored !== undefined) out.anchored_pct = anchored;
  return out;
}

export interface SmartReadParams {
  path: string;
  offset?: number;
  limit?: number;
  task?: string;
  mode?: string;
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

function tryBoundedFastSliceFromFd(fd: number, initialBytesRead: number, offset: number, limit: number): string | null {
  if (!Number.isInteger(offset) || offset < 1 || !Number.isInteger(limit) || limit < 1) return null;
  const startLine = offset - 1;
  const endLine = startLine + limit;
  const selected: string[] = [];
  let lineIdx = 0;
  let selectedBytes = 0;
  let carry = "";
  let hasMore = false;
  let bytesRead = initialBytesRead;

  while (bytesRead > 0) {
    const parts = (carry + FAST_READ_SCRATCH.toString("utf8", 0, bytesRead)).split("\n");
    carry = parts.pop() ?? "";
    for (const ln of parts) {
      if (lineIdx >= startLine && lineIdx < endLine) {
        selectedBytes += Buffer.byteLength(ln, "utf8") + (selected.length > 0 ? 1 : 0);
        if (selectedBytes > READ_FLOOR_BYTES) return null;
        selected.push(ln);
      } else if (lineIdx >= endLine) {
        hasMore = true;
        break;
      }
      lineIdx++;
    }
    if (hasMore) break;
    bytesRead = fs.readSync(fd, FAST_READ_SCRATCH, 0, FAST_READ_SCRATCH.length, null);
  }

  if (!hasMore && carry.length > 0) {
    if (lineIdx >= startLine && lineIdx < endLine) {
      if (selectedBytes + Buffer.byteLength(carry, "utf8") + (selected.length > 0 ? 1 : 0) > READ_FLOOR_BYTES) return null;
      selected.push(carry);
    } else if (lineIdx >= endLine) {
      hasMore = true;
    }
    lineIdx++;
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

  const blocks = Array.isArray(resp.blocks) ? (resp.blocks as Array<Record<string, unknown>>) : [];
  for (const blk of blocks) {
    const txt = typeof blk.text === "string" ? blk.text.trimEnd() : "";
    if (!txt) continue;
    const hdr = [blk.file, blk.lines].filter(Boolean).join("#");
    parts.push(hdr ? `--- ${hdr} ---\n${txt}` : txt);
  }

  const items = Array.isArray(resp.items) ? resp.items : [];
  if (items.length > 0 && slices.length === 0) {
    const rendered = items.map((it) => (typeof it === "string" ? it : JSON.stringify(it))).join("\n");
    if (rendered) parts.push(rendered);
  }
  return parts;
}

function chooseDefaultWorkerMode(filePath: string, task: string): string {
  if (task) return "auto";
  const ext = path.extname(filePath).toLowerCase();
  return LOG_EXTENSIONS.has(ext) ? "sieve" : OUTLINE_EXTENSIONS.has(ext) ? "outline" : "extract";
}

export async function executeSmartRead(
  params: SmartReadParams,
  opts: { cwd: string; worker: ApprenticeWorker; policy: SessionPolicy; signal?: AbortSignal },
): Promise<SmartReadOutcome> {
  const { cwd, worker, policy, signal } = opts;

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

  const explicitWorkerReq = Boolean(params.task?.trim() || params.mode?.trim());
  const wantBoundedSlice =
    params.offset !== undefined && !explicitWorkerReq && !policy.isDisabled();

  const fd = fs.openSync(realTarget, "r");
  try {
    const st = fs.fstatSync(fd);
    if (st.isDirectory()) throw new Error(`EISDIR: illegal operation on a directory, read '${params.path}'`);
    const binaryNotice = (): SmartReadOutcome => {
      const text = `[Binary file: ${params.path} (${st.size} bytes) — not decoded as UTF-8 text]`;
      return {
        kind: "text",
        text,
        route: "binary_notice",
        savedTokens: 0,
        telemetry: {
          tool: "read",
          route: "binary_notice",
          tier: "0-GPU",
          status: "ok",
          net_tokens_saved: 0,
          raw_bytes: st.size,
          out_bytes: Buffer.byteLength(text, "utf8"),
          elapsed_ms: Math.round((performance.now() - t0) * 100) / 100,
        },
      };
    };
    if (isBinaryExtension(absolutePath)) return binaryNotice();

    const probeCap = st.size < READ_FLOOR_BYTES || wantBoundedSlice ? FAST_READ_SCRATCH.length : Math.min(512, st.size);
    const bytesRead = probeCap > 0 ? fs.readSync(fd, FAST_READ_SCRATCH, 0, probeCap, 0) : 0;
    const sample = FAST_READ_SCRATCH.subarray(0, bytesRead);
    if (detectImageMagic(sample)) return { kind: "delegate_native_image", absolutePath };
    if (hasBinaryNul(sample)) return binaryNotice();

    if (st.size < READ_FLOOR_BYTES && !explicitWorkerReq) {
      policy.recordFastPath();
      const text = sliceLines(FAST_READ_SCRATCH.toString("utf8", 0, bytesRead), params.offset, params.limit);
      return {
        kind: "text",
        text,
        route: "fast_path",
        savedTokens: 0,
        telemetry: {
          tool: "read",
          route: "fast_path",
          tier: "0-GPU",
          status: "ok",
          net_tokens_saved: 0,
          raw_bytes: st.size,
          out_bytes: Buffer.byteLength(text, "utf8"),
          elapsed_ms: Math.round((performance.now() - t0) * 100) / 100,
        },
      };
    }

    if (wantBoundedSlice && params.offset !== undefined) {
      const fastSlice = tryBoundedFastSliceFromFd(fd, bytesRead, params.offset, params.limit ?? 120);
      if (fastSlice !== null) {
        policy.recordFastPath();
        return {
          kind: "text",
          text: fastSlice,
          route: "fast_slice",
          savedTokens: 0,
          telemetry: {
            tool: "read",
            route: "fast_slice",
            tier: "0-GPU",
            status: "ok",
            net_tokens_saved: 0,
            raw_bytes: st.size,
            out_bytes: Buffer.byteLength(fastSlice, "utf8"),
            elapsed_ms: Math.round((performance.now() - t0) * 100) / 100,
          },
        };
      }
    }
  } finally {
    fs.closeSync(fd);
  }

  if (policy.isDisabled()) {
    const raw = await fsp.readFile(realTarget, "utf8");
    const text = sliceLines(raw, params.offset, params.limit);
    return {
      kind: "text",
      text,
      route: "disabled_native",
      savedTokens: 0,
      telemetry: {
        tool: "read",
        route: "disabled_native",
        tier: "OFF",
        status: "ok",
        net_tokens_saved: 0,
        raw_bytes: Buffer.byteLength(raw, "utf8"),
        out_bytes: Buffer.byteLength(text, "utf8"),
        elapsed_ms: Math.round((performance.now() - t0) * 100) / 100,
      },
    };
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
    signal,
  });
  return { kind: "text", route: "worker", ...out };
}

function isEmptyExtract(resp: Record<string, unknown>): boolean {
  if (resp.status !== "ok" || resp.mode !== "extract") return false;
  const has = (k: string) => Array.isArray(resp[k]) && (resp[k] as unknown[]).length > 0;
  return !has("blocks") && !has("items") && !has("slices") && !has("chunks");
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
  signal?: AbortSignal;
}): Promise<ApprenticeReadOutcome> {
  const { toolName, worker, policy, repo, files, task, explicitMode, fallback0GpuMode, scopeLabel, asyncJob, signal } = opts;
  const t0 = performance.now();
  let mode = opts.mode;
  if (mode === "answer" && !policy.effectiveGpuAllowed()) {
    mode = task ? "extract" : fallback0GpuMode;
  }
  if (policy.effectiveGpuAllowed() && (mode === "auto" || mode === "answer")) {
    await policy.awaitCalibration(12_000, signal);
  }

  const readArgs: Record<string, unknown> = { repo, files, mode, task };
  if (asyncJob) readArgs.async_job = true;
  const isSyncGpuRead = !asyncJob && (mode === "answer" || mode === "auto") && policy.effectiveGpuAllowed();
  const readTimeoutMs = asyncJob ? 15_000 : isSyncGpuRead ? policy.syncGpuCallTimeoutMs() : 30_000;
  let resp = await worker.callTool("apprentice_read", readArgs, { signal, timeoutMs: readTimeoutMs });
  if (asyncJob && resp.status === "submitted" && typeof resp.job_id === "string" && resp.job_id) {
    const jobId = resp.job_id;
    const kind = String(resp.kind || "read");
    const text = JSON.stringify({ status: "submitted", job_id: jobId, kind, auto_delivery: true });
    const tier = String(resp.tier || policy.getStats().backendTier || "GPU");
    return {
      text,
      badge: `apprentice:async · ${jobId}`,
      mode: "async",
      tier,
      savedTokens: 0,
      submittedJobId: jobId,
      submittedKind: kind,
      telemetry: extractWorkerTelemetry(toolName, resp, 0, performance.now() - t0, {
        route: "worker_async",
        mode: "async",
        tier,
        out_bytes: Buffer.byteLength(text, "utf8"),
      }),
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
export async function executeApprenticeRead(
  params: ApprenticeReadParams,
  opts: { cwd: string; worker: ApprenticeWorker; policy: SessionPolicy; signal?: AbortSignal },
): Promise<ApprenticeReadOutcome> {
  const { cwd, worker, policy, signal } = opts;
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
    signal,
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
