/**
 * Pure Node smart read router:
 * - <0.1ms secret/CAD/symlink-escape firewall on ALL paths
 * - <4KB files & bounded <=4KB offset+limit slices -> direct Node fs fast-path (<1ms)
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

// Reusable 16KB scratch buffer for single-fd synchronous fast-path reads & bounded slices.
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
  | {
      kind: "delegate_native_image";
      absolutePath: string;
    };

const OUTLINE_EXTENSIONS: ReadonlySet<string> = new Set([
  ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
  ".go", ".rs", ".c", ".h", ".cpp", ".cc", ".hpp",
  ".java", ".cs", ".rb", ".sh", ".bash", ".zsh", ".php", ".kt", ".swift",
  ".md", ".rst", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
]);

const LOG_EXTENSIONS: ReadonlySet<string> = new Set([
  ".log", ".out", ".err", ".trace",
]);

function detectImageMagic(buf: Buffer): boolean {
  if (buf.length < 4) return false;
  // PNG: 89 50 4E 47
  if (buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) return true;
  // JPEG: FF D8 FF
  if (buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) return true;
  // GIF: 47 49 46 38
  if (buf[0] === 0x47 && buf[1] === 0x49 && buf[2] === 0x46 && buf[3] === 0x38) return true;
  // BMP: 42 4D
  if (buf[0] === 0x42 && buf[1] === 0x4d) return true;
  // WEBP: RIFF....WEBP
  if (
    buf.length >= 12 &&
    buf[0] === 0x52 && buf[1] === 0x49 && buf[2] === 0x46 && buf[3] === 0x46 &&
    buf[8] === 0x57 && buf[9] === 0x45 && buf[10] === 0x42 && buf[11] === 0x50
  ) {
    return true;
  }
  return false;
}

function sliceLines(content: string, offset?: number, limit?: number): string {
  const lines = content.split("\n");
  const startLine = offset !== undefined && offset > 0 ? Math.floor(offset) - 1 : 0;
  if (startLine >= lines.length && lines.length > 0) {
    throw new Error(`Offset ${offset} is beyond end of file (${lines.length} lines total)`);
  }
  const endLine = limit !== undefined && limit >= 0 ? Math.min(startLine + Math.floor(limit), lines.length) : lines.length;
  const selected = lines.slice(startLine, endLine).join("\n");
  if (endLine < lines.length) {
    const remaining = lines.length - endLine;
    return `${selected}\n\n[${remaining} more lines in file. Use offset=${endLine + 1} to continue.]`;
  }
  return selected;
}

/**
 * Read a bounded offset+limit slice from an already-open >=4KB fd if the slice fits in <=4KB.
 * Reuses the initial bytes already read into FAST_READ_SCRATCH (zero extra open/stat syscalls).
 * Returns null if the requested slice exceeds READ_FLOOR_BYTES (caller should route to worker).
 */
function tryBoundedFastSliceFromFd(
  fd: number,
  initialBytesRead: number,
  offset: number,
  limit: number,
): string | null {
  if (!Number.isInteger(offset) || offset < 1 || !Number.isInteger(limit) || limit < 1) {
    return null;
  }
  const startLine = offset - 1;
  const endLine = startLine + limit;
  let lineIdx = 0;
  let selectedBytes = 0;
  const selected: string[] = [];
  let carry = "";
  let hasMoreLines = false;
  let bytesRead = initialBytesRead;

  while (bytesRead > 0) {
    const text = carry + FAST_READ_SCRATCH.toString("utf8", 0, bytesRead);
    const parts = text.split("\n");
    carry = parts.pop() ?? "";
    for (const ln of parts) {
      if (lineIdx >= startLine && lineIdx < endLine) {
        const b = Buffer.byteLength(ln, "utf8") + (selected.length > 0 ? 1 : 0);
        selectedBytes += b;
        if (selectedBytes > READ_FLOOR_BYTES) return null;
        selected.push(ln);
      } else if (lineIdx >= endLine) {
        hasMoreLines = true;
        break;
      }
      lineIdx++;
    }
    if (hasMoreLines) break;
    bytesRead = fs.readSync(fd, FAST_READ_SCRATCH, 0, FAST_READ_SCRATCH.length, null);
  }

  if (!hasMoreLines && carry.length > 0) {
    if (lineIdx >= startLine && lineIdx < endLine) {
      const b = Buffer.byteLength(carry, "utf8") + (selected.length > 0 ? 1 : 0);
      if (selectedBytes + b > READ_FLOOR_BYTES) return null;
      selected.push(carry);
    } else if (lineIdx >= endLine) {
      hasMoreLines = true;
    }
    lineIdx++;
  }

  if (startLine >= Math.max(lineIdx, 1) && selected.length === 0) {
    throw new Error(`Offset ${offset} is beyond end of file (${lineIdx} lines total)`);
  }

  const out = selected.join("\n");
  if (hasMoreLines) {
    return `${out}\n\n[More lines remain in file. Use offset=${endLine + 1} to continue.]`;
  }
  return out;
}

export function formatApprenticeReadPayload(
  resp: Record<string, unknown>,
  displayPath: string,
  savedTokens: number,
): string {
  const mode = String(resp.mode || "read");
  const tier = String(resp.tier || "0-GPU");
  const parts: string[] = [];

  if (typeof resp.summary === "string" && resp.summary.trim()) {
    parts.push(resp.summary.trim());
  }

  const slices = Array.isArray(resp.slices) ? (resp.slices as Array<Record<string, unknown>>) : [];
  for (const sl of slices) {
    if (typeof sl.text === "string" && sl.text.trim()) {
      parts.push(sl.text.trimEnd());
    }
  }

  const blocks = Array.isArray(resp.blocks) ? (resp.blocks as Array<Record<string, unknown>>) : [];
  for (const blk of blocks) {
    const hdr = [blk.file, blk.lines].filter(Boolean).join("#");
    const txt = typeof blk.text === "string" ? blk.text.trimEnd() : "";
    if (txt) {
      parts.push(hdr ? `--- ${hdr} ---\n${txt}` : txt);
    }
  }

  const items = Array.isArray(resp.items) ? resp.items : [];
  if (items.length > 0 && slices.length === 0) {
    const rendered = items
      .map((it) => (typeof it === "string" ? it : JSON.stringify(it)))
      .join("\n");
    if (rendered) parts.push(rendered);
  }

  if (parts.length === 0) {
    if (typeof resp.reason === "string" && resp.reason) {
      parts.push(resp.reason);
    } else if (typeof resp.error === "string" && resp.error) {
      parts.push(resp.error);
    } else {
      parts.push(JSON.stringify(resp));
    }
  }

  const footer = `[apprentice:${mode} | ${tier} | saved ~${savedTokens} tok | ${displayPath} — use read(path, offset, limit) for exact lines]`;
  parts.push(footer);
  return parts.join("\n\n");
}

function chooseDefaultWorkerMode(filePath: string, task: string): string {
  if (task) return "auto";
  const ext = path.extname(filePath).toLowerCase();
  if (LOG_EXTENSIONS.has(ext)) return "sieve";
  if (OUTLINE_EXTENSIONS.has(ext)) return "outline";
  return "extract";
}

export async function executeSmartRead(
  params: SmartReadParams,
  opts: {
    cwd: string;
    worker: ApprenticeWorker;
    policy: SessionPolicy;
    signal?: AbortSignal;
  },
): Promise<SmartReadOutcome> {
  const { cwd, worker, policy, signal } = opts;

  // 1. Mandatory pure-TS security firewall BEFORE any file content I/O (both <4KB and >=4KB).
  const sec = inspectPathSecurity(params.path, cwd);
  if (sec.blocked) {
    throw new Error(`[APPRENTICE_SECURITY_BLOCKED] ${sec.blocked}`);
  }

  const absolutePath = sec.unresolved;
  const realTarget = sec.realPath;
  const realCwd = sec.realCwd;

  // 2. Fast extension check for known images & binaries before opening fd.
  if (isImageExtension(absolutePath)) {
    const st = fs.statSync(realTarget);
    if (st.isDirectory()) {
      throw new Error(`EISDIR: illegal operation on a directory, read '${params.path}'`);
    }
    return { kind: "delegate_native_image", absolutePath };
  }

  const explicitWorkerReq = Boolean(params.task?.trim() || params.mode?.trim());
  const wantBoundedSlice =
    params.offset !== undefined && params.limit !== undefined && !explicitWorkerReq && !policy.isDisabled();

  // 3. Single-handle open + fstat + initial read (eliminates redundant stat/open/probe syscalls!).
  const fd = fs.openSync(realTarget, "r");
  let fileSize = 0;
  try {
    const st = fs.fstatSync(fd);
    if (st.isDirectory()) {
      throw new Error(`EISDIR: illegal operation on a directory, read '${params.path}'`);
    }
    fileSize = st.size;

    if (isBinaryExtension(absolutePath)) {
      return {
        kind: "text",
        text: `[Binary file: ${params.path} (${fileSize} bytes) — not decoded as UTF-8 text]`,
        route: "binary_notice",
        savedTokens: 0,
      };
    }

    // Read initial probe/full bytes from the SAME open fd into shared scratch buffer.
    const probeCap = fileSize < READ_FLOOR_BYTES || wantBoundedSlice ? FAST_READ_SCRATCH.length : Math.min(512, fileSize);
    const bytesRead = probeCap > 0 ? fs.readSync(fd, FAST_READ_SCRATCH, 0, probeCap, 0) : 0;
    const sample = FAST_READ_SCRATCH.subarray(0, bytesRead);

    if (detectImageMagic(sample)) {
      return { kind: "delegate_native_image", absolutePath };
    }
    if (hasBinaryNul(sample)) {
      return {
        kind: "text",
        text: `[Binary file: ${params.path} (${fileSize} bytes) — not decoded as UTF-8 text]`,
        route: "binary_notice",
        savedTokens: 0,
      };
    }

    // Fast-path A: <4KB file (already read in full into scratch buffer — zero extra I/O!).
    if (fileSize < READ_FLOOR_BYTES && !explicitWorkerReq) {
      const text = sliceLines(FAST_READ_SCRATCH.toString("utf8", 0, bytesRead), params.offset, params.limit);
      policy.recordFastPath();
      return { kind: "text", text, route: "fast_path", savedTokens: 0 };
    }

    // Fast-path B: bounded offset+limit slice <=4KB on >=4KB file (reuses open fd & initial chunk!).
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

  // 4. If Apprentice is disabled (`action="off"`), serve bounded native read directly.
  if (policy.isDisabled()) {
    const raw = await fsp.readFile(realTarget, "utf8");
    const text = sliceLines(raw, params.offset, params.limit);
    return { kind: "text", text, route: "disabled_native", savedTokens: 0 };
  }

  // 5. Route >=4KB file to warm persistent Python worker (`apprentice_read`).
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

  // Enforce model/session GPU gate cleanly before sending GPU answer requests
  if (mode === "answer" && !policy.effectiveGpuAllowed()) {
    mode = task ? "extract" : chooseDefaultWorkerMode(absolutePath, "");
  }

  let resp = await worker.callTool(
    "apprentice_read",
    { repo, files: [fileSpec], mode, task },
    { signal },
  );

  // Graceful offline/handoff fallback to 0-GPU extract so Pi never stalls or errors when :8080 is down
  if (
    (resp.status === "handoff_to_cloud" || resp.status === "error") &&
    (mode === "answer" || mode === "auto")
  ) {
    const fallbackMode = chooseDefaultWorkerMode(absolutePath, "");
    resp = await worker.callTool(
      "apprentice_read",
      { repo, files: [fileSpec], mode: fallbackMode, task },
      { signal },
    );
  }

  const saved = policy.recordWorkerResult(resp);
  const formatted = formatApprenticeReadPayload(resp, relPath, saved);
  return {
    kind: "text",
    text: formatted,
    route: "worker",
    savedTokens: saved,
    mode: String(resp.mode || mode),
    tier: String(resp.tier || "0-GPU"),
  };
}
