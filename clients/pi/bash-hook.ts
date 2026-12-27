/**
 * Native Pi `bash` hooks:
 * - `tool_call`: blocks loopback LLM probes & standalone size-check churn.
 * - `tool_result`: spills >=4KB output to `0600` `/tmp/pi-apprentice-<sid>/cmd-<n>.log`
 *   (honoring Pi's `details.fullOutputPath` when >50KB) and sieves via warm 0-GPU worker.
 * - `cleanup()`: deletes the session spill directory on `session_shutdown` and process exit.
 */
import crypto from "node:crypto";
import fs from "node:fs";
import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { type SessionPolicy } from "./policy.ts";
import { type ApprenticeTelemetry, extractWorkerTelemetry, formatWorkerSections } from "./read-core.ts";
import { READ_FLOOR_BYTES, checkBashCommand } from "./security.ts";
import { type ApprenticeWorker } from "./worker.ts";

export interface BashToolResultLike {
  input: Record<string, unknown>;
  content: Array<{ type: string; text?: string }>;
  details?: { fullOutputPath?: string };
  structuredContent?: unknown;
  isError: boolean;
}

export interface BashSieveOutcome {
  content: Array<{ type: "text"; text: string }>;
  structuredContent?: unknown;
  logPath: string;
  rawBytes: number;
  savedTokens: number;
  telemetry: ApprenticeTelemetry;
}

const SIEVE_MAX_DENSE_LINES = 45;
const SIEVE_FORCE_BYTES = 12_288;
const LOCAL_HIGH_CTX_BASH_PASSTHROUGH_BYTES = 24_576;

function countLinesUpTo(text: string, stopAfter: number): number {
  if (!text) return 0;
  const end = text.endsWith("\n") ? text.length - 1 : text.length;
  let count = 1;
  let pos = text.indexOf("\n");
  while (pos !== -1 && pos < end) {
    count++;
    if (count > stopAfter) return count;
    pos = text.indexOf("\n", pos + 1);
  }
  return count;
}

function sanitizeSid(sid?: string): string {
  const clean = (sid || "").replace(/[^a-zA-Z0-9._-]/g, "").slice(0, 32);
  return clean || `${process.pid}-${crypto.randomBytes(4).toString("hex")}`;
}

export class BashHookManager {
  private readonly spillDir: string;
  private dirReady = false;
  private seq = 0;

  constructor(sessionId?: string) {
    let tmpBase = os.tmpdir();
    try { tmpBase = fs.realpathSync(tmpBase); } catch { /* keep os.tmpdir() */ }
    this.spillDir = path.join(tmpBase, `pi-apprentice-${sanitizeSid(sessionId)}`);
  }

  getSpillDir(): string {
    return this.spillDir;
  }

  private ensureSpillDir(): string {
    if (!this.dirReady) {
      fs.mkdirSync(this.spillDir, { recursive: true, mode: 0o700 });
      const lst = fs.lstatSync(this.spillDir);
      if (lst.isSymbolicLink() || !lst.isDirectory()) {
        throw new Error(`Refusing unsafe spill directory: ${this.spillDir}`);
      }
      this.dirReady = true;
    }
    return this.spillDir;
  }

  handleToolCall(command: string): { block: true; reason: string } | undefined {
    const reason = checkBashCommand(command);
    return reason ? { block: true, reason } : undefined;
  }

  async handleToolResult(
    event: BashToolResultLike,
    opts: { worker: ApprenticeWorker; policy: SessionPolicy; signal?: AbortSignal },
  ): Promise<BashSieveOutcome | undefined> {
    if (opts.policy.isDisabled()) return undefined;

    const rawText = event.content
      .filter((b): b is { type: string; text: string } => Boolean(b?.type === "text" && typeof b.text === "string"))
      .map((b) => b.text)
      .join("\n");
    const fullPath = event.details?.fullOutputPath;
    const highCtxLocal = opts.policy.isHighContextLocal();
    if (!fullPath && rawText.length < (highCtxLocal ? 8_192 : 1_365)) return undefined;

    const minSieveBytes = highCtxLocal ? LOCAL_HIGH_CTX_BASH_PASSTHROUGH_BYTES + 1 : READ_FLOOR_BYTES;
    let rawBytes = Buffer.byteLength(rawText, "utf8");
    let useFullPath = false;
    if (fullPath) {
      try {
        const st = await fsp.stat(fullPath);
        if (st.isFile() && st.size >= minSieveBytes) {
          rawBytes = st.size;
          useFullPath = true;
        }
      } catch { /* fall back to inline content */ }
    }
    if (highCtxLocal) {
      if (rawBytes <= LOCAL_HIGH_CTX_BASH_PASSTHROUGH_BYTES) return undefined;
    } else {
      if (rawBytes < READ_FLOOR_BYTES) return undefined;
      // Preserve short, dense structured outputs (e.g. <=45-line rg matches or tables under 12KB) intact.
      if (!useFullPath && rawBytes < SIEVE_FORCE_BYTES && countLinesUpTo(rawText, SIEVE_MAX_DENSE_LINES) <= SIEVE_MAX_DENSE_LINES) {
        return undefined;
      }
    }

    const dir = this.ensureSpillDir();
    const logName = `cmd-${++this.seq}.log`;
    const logPath = path.join(dir, logName);
    if (useFullPath && fullPath) {
      await fsp.copyFile(fullPath, logPath);
      await fsp.chmod(logPath, 0o600);
    } else {
      await fsp.writeFile(logPath, rawText, { encoding: "utf8", mode: 0o600 });
    }

    const t0 = performance.now();
    const cmdHint = typeof event.input?.command === "string" ? event.input.command.slice(0, 120) : "";
    let resp: Record<string, unknown>;
    try {
      resp = await opts.worker.callTool(
        "apprentice_read",
        { repo: dir, files: [logName], mode: "sieve", task: cmdHint },
        { signal: opts.signal, timeoutMs: 15_000 },
      );
    } catch {
      return undefined;
    }
    if (resp.status !== "ok") return undefined;

    const saved = opts.policy.recordWorkerResult(resp, { sieved: true });
    const outParts: string[] = [];
    if (event.isError) {
      const m = rawText.match(/Command (?:exited with code \d+|timed out after [^\n]+|aborted|terminated[^\n]*)\s*$/);
      outParts.push(m ? m[0].trim() : "Command exited with non-zero status");
    }
    outParts.push(
      `[Apprentice sieved large bash stdout (${(rawBytes / 1024).toFixed(1)} KB) to key lines/errors — full output saved to ${logPath}]`,
    );
    outParts.push(...formatWorkerSections(resp, false));
    outParts.push(
      `[apprentice:sieve | 0-GPU | saved ~${saved} tok | full output (${(rawBytes / 1024).toFixed(1)} KB): ${logPath} — use read(path, offset, limit) for exact lines]`,
    );

    const sievedText = outParts.join("\n\n");
    const sc = event.structuredContent;
    const structuredContent =
      sc && typeof sc === "object" && !Array.isArray(sc)
        ? { ...(sc as Record<string, unknown>), output: sievedText, truncated: true, full_output_path: logPath }
        : sc;

    const telemetry = extractWorkerTelemetry("bash_sieve", resp, saved, performance.now() - t0, {
      route: "bash_sieve",
      mode: "sieve",
      tier: "0-GPU",
      raw_bytes: rawBytes,
      out_bytes: Buffer.byteLength(sievedText, "utf8"),
    });

    return { content: [{ type: "text", text: sievedText }], structuredContent, logPath, rawBytes, savedTokens: saved, telemetry };
  }

  cleanup(): void {
    if (!this.dirReady && !fs.existsSync(this.spillDir)) return;
    try { fs.rmSync(this.spillDir, { recursive: true, force: true }); } catch { /* best effort */ }
    this.dirReady = false;
  }
}
