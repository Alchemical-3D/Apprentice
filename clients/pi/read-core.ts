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
  checkPathSecurity,
  hasBinaryNul,
  isBinaryExtension,
  isImageExtension,
  isPathWithin,
  resolveInputPath,
} from "./security.ts";
import { type ApprenticeWorker } from "./worker.ts";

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
 * Read a bounded offset+limit slice from a >=4KB file directly in Node if the slice fits in <=4KB.
 * Returns null if the requested slice exceeds READ_FLOOR_BYTES (caller should route to worker).
 */
async function tryBoundedFastSlice(
  absolutePath: string,
  offset: number,
  limit: number,
): Promise<string | null> {
  if (!Number.isInteger(offset) || offset < 1 || !Number.isInteger(limit) || limit < 1) {
    return null;
  }
  const startLine = offset - 1;
  const endLine = startLine + limit;
  const fh = await fsp.open(absolutePath, "r");
  try {
    const chunk = Buffer.allocUnsafe(16_384);
    let lineIdx = 0;
    let selectedBytes = 0;
    let firstChunkChecked = false;
    const selected: string[] = [];
    let carry = "";
    let hasMoreLines = false;

    while (true) {
      const { bytesRead } = await fh.read(chunk, 0, chunk.length, null);
      if (bytesRead === 0) break;
      const sliceBuf = chunk.subarray(0, bytesRead);
      if (!firstChunkChecked) {
        firstChunkChecked = true;
        if (hasBinaryNul(sliceBuf)) return null;
      }
      const text = carry + sliceBuf.toString("utf8");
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
  } finally {
    await fh.close();
  }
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
  const secErr = checkPathSecurity(params.path, cwd);
  if (secErr) {
    throw new Error(`[APPRENTICE_SECURITY_BLOCKED] ${secErr}`);
  }

  const absolutePath = resolveInputPath(params.path, cwd);
  const st = await fsp.stat(absolutePath);
  if (st.isDirectory()) {
    throw new Error(`EISDIR: illegal operation on a directory, read '${params.path}'`);
  }

  // 2. Native image pass-through (check extension or magic header).
  if (isImageExtension(absolutePath)) {
    return { kind: "delegate_native_image", absolutePath };
  }

  // 3. Fast-path for <4KB files (single read, <1ms).
  const explicitWorkerReq = Boolean(params.task?.trim() || params.mode?.trim());
  if (st.size < READ_FLOOR_BYTES && !explicitWorkerReq) {
    const buf = await fsp.readFile(absolutePath);
    if (detectImageMagic(buf)) {
      return { kind: "delegate_native_image", absolutePath };
    }
    if (isBinaryExtension(absolutePath) || hasBinaryNul(buf)) {
      return {
        kind: "text",
        text: `[Binary file: ${params.path} (${st.size} bytes) — not decoded as UTF-8 text]`,
        route: "binary_notice",
        savedTokens: 0,
      };
    }
    const text = sliceLines(buf.toString("utf8"), params.offset, params.limit);
    policy.recordFastPath();
    return { kind: "text", text, route: "fast_path", savedTokens: 0 };
  }

  // 4. Binary file check for >=4KB before hitting worker (probe first 512 bytes).
  if (isBinaryExtension(absolutePath)) {
    return {
      kind: "text",
      text: `[Binary file: ${params.path} (${st.size} bytes) — not decoded as UTF-8 text]`,
      route: "binary_notice",
      savedTokens: 0,
    };
  }
  {
    const fh = await fsp.open(absolutePath, "r");
    try {
      const head = Buffer.allocUnsafe(Math.min(512, st.size));
      const { bytesRead } = await fh.read(head, 0, head.length, 0);
      const sample = head.subarray(0, bytesRead);
      if (detectImageMagic(sample)) {
        return { kind: "delegate_native_image", absolutePath };
      }
      if (hasBinaryNul(sample)) {
        return {
          kind: "text",
          text: `[Binary file: ${params.path} (${st.size} bytes) — not decoded as UTF-8 text]`,
          route: "binary_notice",
          savedTokens: 0,
        };
      }
    } finally {
      await fh.close();
    }
  }

  // 5. If Apprentice is disabled (`action="off"`), serve bounded native read directly.
  if (policy.isDisabled()) {
    const raw = await fsp.readFile(absolutePath, "utf8");
    const text = sliceLines(raw, params.offset, params.limit);
    return { kind: "text", text, route: "disabled_native", savedTokens: 0 };
  }

  // 6. Bounded offset+limit slice <=4KB fast-path on >=4KB files (zero worker IPC for exact edit slices!).
  if (params.offset !== undefined && params.limit !== undefined && !explicitWorkerReq) {
    const fastSlice = await tryBoundedFastSlice(absolutePath, params.offset, params.limit);
    if (fastSlice !== null) {
      policy.recordFastPath();
      return { kind: "text", text: fastSlice, route: "fast_slice", savedTokens: 0 };
    }
  }

  // 7. Route >=4KB file to warm persistent Python worker (`apprentice_read`).
  policy.syncHostGate();

  let realCwd = path.resolve(cwd);
  let realTarget = absolutePath;
  try {
    realCwd = fs.realpathSync(realCwd);
    realTarget = fs.realpathSync(absolutePath);
  } catch {
    // Keep lexical paths if realpath fails
  }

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
