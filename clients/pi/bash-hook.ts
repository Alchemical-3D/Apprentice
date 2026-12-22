/**
 * Native Pi `bash` hooks:
 * - `tool_call`: blocks redundant loopback LLM probes and standalone size-check churn.
 * - `tool_result`: spills >=4KB outputs to `0600` `/tmp/pi-apprentice-<sid>/cmd-<n>.log`
 *   (honoring Pi's `details.fullOutputPath` when >50KB) and sieves via warm 0-GPU worker.
 * - `cleanup()`: deletes the session spill directory on `session_shutdown` and process exit.
 */
import crypto from "node:crypto";
import fs from "node:fs";
import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { type SessionPolicy } from "./policy.ts";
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
}

function sanitizeSid(sid?: string): string {
  const clean = (sid || "").replace(/[^a-zA-Z0-9._-]/g, "").slice(0, 32);
  return clean || `${process.pid}-${crypto.randomBytes(4).toString("hex")}`;
}

function extractExitBanner(rawText: string, isError: boolean): string {
  if (!isError) return "";
  const m = rawText.match(/Command (?:exited with code \d+|timed out after [^\n]+|aborted|terminated[^\n]*)\s*$/);
  return m ? m[0].trim() : "Command exited with non-zero status";
}

export class BashHookManager {
  private spillDir: string;
  private dirReady = false;
  private seq = 0;

  constructor(sessionId?: string) {
    let tmpBase = os.tmpdir();
    try {
      tmpBase = fs.realpathSync(tmpBase);
    } catch {
      // Keep os.tmpdir() if realpath fails
    }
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

    const textParts: string[] = [];
    for (const blk of event.content) {
      if (blk && blk.type === "text" && typeof blk.text === "string") {
        textParts.push(blk.text);
      }
    }
    const rawText = textParts.join("\n");
    const fullPath = event.details?.fullOutputPath;

    // Fast O(1) pass-through for small inline outputs (<1365 UTF-16 units is strictly <4096 UTF-8 bytes)
    if (!fullPath && rawText.length < 1365) {
      return undefined;
    }

    let rawBytes = Buffer.byteLength(rawText, "utf8");
    let useFullPath = false;

    if (fullPath) {
      try {
        const st = await fsp.stat(fullPath);
        if (st.isFile() && st.size >= READ_FLOOR_BYTES) {
          rawBytes = st.size;
          useFullPath = true;
        }
      } catch {
        // Fall back to inline event.content text
      }
    }

    if (rawBytes < READ_FLOOR_BYTES) {
      return undefined;
    }

    const dir = this.ensureSpillDir();
    this.seq++;
    const logName = `cmd-${this.seq}.log`;
    const logPath = path.join(dir, logName);

    if (useFullPath && fullPath) {
      await fsp.copyFile(fullPath, logPath);
      await fsp.chmod(logPath, 0o600);
    } else {
      await fsp.writeFile(logPath, rawText, { encoding: "utf8", mode: 0o600 });
    }

    const cmdStr = typeof event.input?.command === "string" ? event.input.command.slice(0, 120) : "";
    let resp: Record<string, unknown>;
    try {
      resp = await opts.worker.callTool(
        "apprentice_read",
        { repo: dir, files: [logName], mode: "sieve", task: cmdStr },
        { signal: opts.signal, timeoutMs: 15_000 },
      );
    } catch {
      // Fail-open: never break bash result if worker is unavailable
      return undefined;
    }

    if (resp.status !== "ok") {
      return undefined;
    }

    const saved = opts.policy.recordWorkerResult(resp, { sieved: true });
    const exitBanner = extractExitBanner(rawText, event.isError);
    const outParts: string[] = [];
    if (exitBanner) outParts.push(exitBanner);
    if (typeof resp.summary === "string" && resp.summary.trim()) {
      outParts.push(resp.summary.trim());
    }
    const items = Array.isArray(resp.items) ? resp.items : [];
    if (items.length > 0) {
      outParts.push(items.map((x) => (typeof x === "string" ? x : JSON.stringify(x))).join("\n"));
    }
    const blocks = Array.isArray(resp.blocks) ? (resp.blocks as Array<Record<string, unknown>>) : [];
    for (const blk of blocks) {
      if (typeof blk.text === "string" && blk.text.trim()) {
        outParts.push(blk.text.trimEnd());
      }
    }

    const kb = (rawBytes / 1024).toFixed(1);
    outParts.push(
      `[apprentice:sieve | 0-GPU | saved ~${saved} tok | full output (${kb} KB): ${logPath} — use read(path, offset, limit) for exact lines]`,
    );

    const sievedText = outParts.join("\n\n");
    let structuredContent = event.structuredContent;
    if (structuredContent && typeof structuredContent === "object" && !Array.isArray(structuredContent)) {
      structuredContent = {
        ...(structuredContent as Record<string, unknown>),
        output: sievedText,
        truncated: true,
        full_output_path: logPath,
      };
    }

    return {
      content: [{ type: "text", text: sievedText }],
      structuredContent,
      logPath,
      rawBytes,
      savedTokens: saved,
    };
  }

  cleanup(): void {
    if (!this.dirReady && !fs.existsSync(this.spillDir)) return;
    try {
      fs.rmSync(this.spillDir, { recursive: true, force: true });
    } catch {
      // Best-effort cleanup
    }
    this.dirReady = false;
  }
}
