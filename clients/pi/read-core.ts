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
import { type SessionPolicy } from "./policy.ts";
import {
  READ_FLOOR_BYTES,
  hasBinaryNul,
  inspectPathSecurity,
  isBinaryExtension,
  isImageExtension,
  isPathWithin,
} from "./security.ts";
import { type ApprenticeWorker } from "./worker.ts";

const FAST_READ_SCRATCH = Buffer.allocUnsafe(16_384);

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
    }
  | { kind: "delegate_native_image"; absolutePath: string };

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
    params.offset !== undefined && params.limit !== undefined && !explicitWorkerReq && !policy.isDisabled();

  const fd = fs.openSync(realTarget, "r");
  try {
    const st = fs.fstatSync(fd);
    if (st.isDirectory()) throw new Error(`EISDIR: illegal operation on a directory, read '${params.path}'`);
    const binaryNotice = (): SmartReadOutcome => ({
      kind: "text",
      text: `[Binary file: ${params.path} (${st.size} bytes) — not decoded as UTF-8 text]`,
      route: "binary_notice",
      savedTokens: 0,
    });
    if (isBinaryExtension(absolutePath)) return binaryNotice();

    const probeCap = st.size < READ_FLOOR_BYTES || wantBoundedSlice ? FAST_READ_SCRATCH.length : Math.min(512, st.size);
    const bytesRead = probeCap > 0 ? fs.readSync(fd, FAST_READ_SCRATCH, 0, probeCap, 0) : 0;
    const sample = FAST_READ_SCRATCH.subarray(0, bytesRead);
    if (detectImageMagic(sample)) return { kind: "delegate_native_image", absolutePath };
    if (hasBinaryNul(sample)) return binaryNotice();

    if (st.size < READ_FLOOR_BYTES && !explicitWorkerReq) {
      policy.recordFastPath();
      return {
        kind: "text",
        text: sliceLines(FAST_READ_SCRATCH.toString("utf8", 0, bytesRead), params.offset, params.limit),
        route: "fast_path",
        savedTokens: 0,
      };
    }

    if (wantBoundedSlice && params.offset !== undefined && params.limit !== undefined) {
      const fastSlice = tryBoundedFastSliceFromFd(fd, bytesRead, params.offset, params.limit);
      if (fastSlice !== null) {
        policy.recordFastPath();
        return { kind: "text", text: fastSlice, route: "fast_slice", savedTokens: 0 };
      }
    }
  } finally {
    fs.closeSync(fd);
  }

  if (policy.isDisabled()) {
    return {
      kind: "text",
      text: sliceLines(await fsp.readFile(realTarget, "utf8"), params.offset, params.limit),
      route: "disabled_native",
      savedTokens: 0,
    };
  }

  policy.syncHostGate();
  const inCwd = isPathWithin(realTarget, realCwd);
  const repo = inCwd ? realCwd : path.dirname(realTarget);
  const relPath = inCwd ? path.relative(realCwd, realTarget).split(path.sep).join("/") : path.basename(realTarget);
  const task = (params.task || "").trim();
  let mode = (params.mode || "").trim().toLowerCase() || chooseDefaultWorkerMode(absolutePath, task);
  let fileSpec = relPath;

  if (params.offset !== undefined) {
    const start = Math.max(1, Math.floor(params.offset));
    const count = params.limit !== undefined ? Math.max(1, Math.floor(params.limit)) : 120;
    fileSpec = `${relPath}#L${start}-${start + count - 1}`;
    if (!params.mode) mode = "slice";
  }
  if (mode === "answer" && !policy.effectiveGpuAllowed()) {
    mode = task ? "extract" : chooseDefaultWorkerMode(absolutePath, "");
  }

  let resp = await worker.callTool("apprentice_read", { repo, files: [fileSpec], mode, task }, { signal });
  if ((resp.status === "handoff_to_cloud" || resp.status === "error") && (mode === "answer" || mode === "auto")) {
    resp = await worker.callTool(
      "apprentice_read",
      { repo, files: [fileSpec], mode: chooseDefaultWorkerMode(absolutePath, ""), task },
      { signal },
    );
  }

  const saved = policy.recordWorkerResult(resp);
  const parts = formatWorkerSections(resp, true);
  if (parts.length === 0) {
    parts.push(String(resp.reason || resp.error || JSON.stringify(resp)));
  }
  const effMode = String(resp.mode || mode);
  const effTier = String(resp.tier || "0-GPU");
  parts.push(`[apprentice:${effMode} | ${effTier} | saved ~${saved} tok | ${relPath} — use read(path, offset, limit) for exact lines]`);
  return { kind: "text", text: parts.join("\n\n"), route: "worker", savedTokens: saved, mode: effMode, tier: effTier };
}
