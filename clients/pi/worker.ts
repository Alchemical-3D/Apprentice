/**
 * Persistent warm Python NDJSON JSON-RPC worker client (`python3 -B -m apprentice serve`).
 * Zero external dependencies, isolated APPRENTICE_CACHE_DIR, bounded crash respawn, strict cleanup.
 */
import { spawn, type ChildProcess } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

export interface ApprenticeRuntimeConfig {
  repoRoot: string;
  pythonBin: string;
  cacheDir: string;
  wireCapBytes?: number;
}

export interface WorkerHealth {
  running: boolean;
  pid: number | null;
  restarts: number;
  startupMs: number | null;
  cacheDir: string;
  repoRoot: string;
  pythonBin: string;
}

interface PendingRequest {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
  timer: NodeJS.Timeout | null;
}

export interface CallToolOptions {
  signal?: AbortSignal;
  timeoutMs?: number;
  retryOnCrash?: boolean;
}

const DEFAULT_CALL_TIMEOUT_MS = 60_000;
const MAX_RESTARTS_IN_WINDOW = 4;
const RESTART_WINDOW_MS = 15_000;

function defaultPiCacheDir(): string {
  const xdg = (process.env.XDG_CACHE_HOME || "").trim();
  const base = xdg || path.join(os.homedir(), ".cache");
  return path.join(base, "apprentice-pi");
}

export function resolveRuntimeConfig(extensionDir?: string): ApprenticeRuntimeConfig {
  const baseDir = extensionDir || path.dirname(fileURLToPath(import.meta.url));
  let fileCfg: Record<string, unknown> = {};
  const cfgPath = path.join(baseDir, "runtime-config.json");
  try {
    if (fs.existsSync(cfgPath)) {
      const parsed = JSON.parse(fs.readFileSync(cfgPath, "utf8"));
      if (parsed && typeof parsed === "object") fileCfg = parsed as Record<string, unknown>;
    }
  } catch {
    // Ignore unreadable/invalid optional config; fall back to env/relative repo
  }

  const repoRoot =
    (process.env.APPRENTICE_REPO_ROOT || "").trim() ||
    (typeof fileCfg.repo_root === "string" && fileCfg.repo_root.trim()) ||
    path.resolve(baseDir, "../..");

  const pythonBin =
    (process.env.APPRENTICE_PYTHON || "").trim() ||
    (typeof fileCfg.python_bin === "string" && fileCfg.python_bin.trim()) ||
    "python3";

  const cacheDir = (process.env.APPRENTICE_CACHE_DIR || "").trim() || defaultPiCacheDir();

  const rawCap = (process.env.APPRENTICE_WIRE_CAP_BYTES || "").trim();
  let wireCapBytes: number | undefined;
  if (rawCap && Number.isFinite(Number(rawCap))) {
    wireCapBytes = Number(rawCap);
  } else if (typeof fileCfg.wire_cap_bytes === "number" && Number.isFinite(fileCfg.wire_cap_bytes)) {
    wireCapBytes = fileCfg.wire_cap_bytes;
  }

  return { repoRoot, pythonBin, cacheDir, wireCapBytes };
}

export class ApprenticeWorker {
  readonly config: ApprenticeRuntimeConfig;
  private child: ChildProcess | null = null;
  private nextId = 1;
  private pending = new Map<number, PendingRequest>();
  private readBuf = "";
  private starting: Promise<void> | null = null;
  private stopped = false;
  private restartCount = 0;
  private restartTimes: number[] = [];
  private lastStartupMs: number | null = null;
  private lastStderr = "";

  constructor(config?: Partial<ApprenticeRuntimeConfig>, extensionDir?: string) {
    const resolved = resolveRuntimeConfig(extensionDir);
    this.config = {
      repoRoot: config?.repoRoot || resolved.repoRoot,
      pythonBin: config?.pythonBin || resolved.pythonBin,
      cacheDir: config?.cacheDir || resolved.cacheDir,
      wireCapBytes: config?.wireCapBytes ?? resolved.wireCapBytes,
    };
  }

  health(): WorkerHealth {
    const running = Boolean(this.child && this.child.exitCode === null && !this.child.killed);
    return {
      running,
      pid: running ? (this.child?.pid ?? null) : null,
      restarts: this.restartCount,
      startupMs: this.lastStartupMs,
      cacheDir: this.config.cacheDir,
      repoRoot: this.config.repoRoot,
      pythonBin: this.config.pythonBin,
    };
  }

  private buildWorkerEnv(): NodeJS.ProcessEnv {
    const env: NodeJS.ProcessEnv = {
      PATH: process.env.PATH || "/usr/bin:/bin",
      HOME: process.env.HOME || os.homedir(),
      TMPDIR: process.env.TMPDIR || os.tmpdir(),
      LANG: process.env.LANG || "C.UTF-8",
      LC_ALL: process.env.LC_ALL || "",
      PYTHONDONTWRITEBYTECODE: "1",
      PYTHONUTF8: "1",
      PYTHONUNBUFFERED: "1",
      PYTHONPATH: this.config.repoRoot,
      APPRENTICE_REPO_ROOT: this.config.repoRoot,
      APPRENTICE_CACHE_DIR: this.config.cacheDir,
    };
    for (const key of [
      "APPRENTICE_GPU_GATE",
      "APPRENTICE_API_URL",
      "APPRENTICE_MODEL_ALLOWLIST",
      "APPRENTICE_MODEL_DENYLIST",
      "APPRENTICE_FORBIDDEN_SEGMENTS",
      "XDG_CACHE_HOME",
      "USERPROFILE",
      "SYSTEMROOT",
    ]) {
      const val = process.env[key];
      if (val) env[key] = val;
    }
    if (this.config.wireCapBytes !== undefined) {
      env.APPRENTICE_WIRE_CAP_BYTES = String(this.config.wireCapBytes);
    }
    if (!env.LC_ALL) delete env.LC_ALL;
    return env;
  }

  /** Non-blocking background pre-warm for session_start; swallows startup errors cleanly. */
  warmup(): void {
    if (this.stopped) return;
    if (this.child && this.child.exitCode === null && !this.child.killed) return;
    void this.ensureStarted().catch(() => {
      // Lazy fallback on first actual tool call if pre-warm fails or session shuts down early.
    });
  }

  async ensureStarted(): Promise<void> {
    if (this.stopped) throw new Error("Apprentice worker has been shut down.");
    if (this.child && this.child.exitCode === null && !this.child.killed) return;
    if (this.starting) return this.starting;

    this.starting = this.spawnAndHandshake().finally(() => {
      this.starting = null;
    });
    return this.starting;
  }

  private async spawnAndHandshake(): Promise<void> {
    const now = Date.now();
    this.restartTimes = this.restartTimes.filter((t) => now - t < RESTART_WINDOW_MS);
    if (this.restartTimes.length >= MAX_RESTARTS_IN_WINDOW) {
      throw new Error(
        `Apprentice worker crash loop detected (${MAX_RESTARTS_IN_WINDOW} restarts in ${RESTART_WINDOW_MS / 1000}s). Last stderr: ${this.lastStderr.slice(0, 240)}`,
      );
    }

    const t0 = performance.now();
    fs.mkdirSync(this.config.cacheDir, { recursive: true, mode: 0o700 });

    const proc = spawn(this.config.pythonBin, ["-B", "-m", "apprentice", "mcp"], {
      cwd: this.config.repoRoot,
      stdio: ["pipe", "pipe", "pipe"],
      env: this.buildWorkerEnv(),
    });

    this.child = proc;
    this.readBuf = "";
    this.lastStderr = "";

    proc.stdout?.setEncoding("utf8");
    proc.stdout?.on("data", (chunk: string) => this.onStdoutChunk(chunk));
    proc.stderr?.setEncoding("utf8");
    proc.stderr?.on("data", (chunk: string) => {
      this.lastStderr = (this.lastStderr + chunk).slice(-1024);
    });

    proc.on("error", (err: Error) => {
      this.handleWorkerExit(proc, `spawn error: ${err.message}`);
    });
    proc.on("exit", (code, signal) => {
      this.handleWorkerExit(proc, `exited (code=${code}, signal=${signal})`);
    });

    try {
      await this.sendRpc("ping", {}, { timeoutMs: 10_000 });
      this.lastStartupMs = Math.round((performance.now() - t0) * 100) / 100;
    } catch (err) {
      this.killProcessSync(proc);
      throw err;
    }
  }

  private handleWorkerExit(proc: ChildProcess, reason: string): void {
    if (this.child === proc) {
      this.child = null;
    }
    if (!this.stopped) {
      this.restartCount++;
      this.restartTimes.push(Date.now());
    }
    const err = new Error(`Apprentice worker ${reason}${this.lastStderr ? `: ${this.lastStderr.trim()}` : ""}`);
    for (const [id, req] of this.pending.entries()) {
      if (req.timer) clearTimeout(req.timer);
      this.pending.delete(id);
      req.reject(err);
    }
  }

  private onStdoutChunk(chunk: string): void {
    this.readBuf += chunk;
    let nl = this.readBuf.indexOf("\n");
    while (nl !== -1) {
      const line = this.readBuf.slice(0, nl).trim();
      this.readBuf = this.readBuf.slice(nl + 1);
      if (line) this.dispatchLine(line);
      nl = this.readBuf.indexOf("\n");
    }
  }

  private dispatchLine(line: string): void {
    let msg: Record<string, unknown>;
    try {
      msg = JSON.parse(line) as Record<string, unknown>;
    } catch {
      return;
    }
    const id = msg.id;
    if (typeof id !== "number") return;
    const req = this.pending.get(id);
    if (!req) return;
    this.pending.delete(id);
    if (req.timer) clearTimeout(req.timer);

    if (msg.error && typeof msg.error === "object") {
      const e = msg.error as Record<string, unknown>;
      req.reject(new Error(`JSON-RPC error ${e.code ?? ""}: ${e.message ?? "unknown"}`));
      return;
    }
    req.resolve(msg.result);
  }

  private sendRpc(
    method: string,
    params: Record<string, unknown>,
    opts?: { signal?: AbortSignal; timeoutMs?: number },
  ): Promise<unknown> {
    const proc = this.child;
    if (!proc || !proc.stdin || proc.exitCode !== null || proc.killed) {
      return Promise.reject(new Error("Apprentice worker is not running."));
    }
    if (opts?.signal?.aborted) {
      return Promise.reject(new Error("Operation aborted"));
    }

    const id = this.nextId++;
    const timeoutMs = opts?.timeoutMs ?? DEFAULT_CALL_TIMEOUT_MS;
    const payload = JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n";

    return new Promise((resolve, reject) => {
      const onAbort = () => {
        const entry = this.pending.get(id);
        if (entry) {
          this.pending.delete(id);
          if (entry.timer) clearTimeout(entry.timer);
          reject(new Error("Operation aborted"));
        }
      };

      const timer =
        timeoutMs > 0
          ? setTimeout(() => {
              const entry = this.pending.get(id);
              if (entry) {
                this.pending.delete(id);
                opts?.signal?.removeEventListener("abort", onAbort);
                reject(new Error(`Apprentice worker timed out after ${timeoutMs}ms on ${method}`));
              }
            }, timeoutMs)
          : null;
      timer?.unref();

      opts?.signal?.addEventListener("abort", onAbort, { once: true });

      this.pending.set(id, {
        resolve: (v) => {
          opts?.signal?.removeEventListener("abort", onAbort);
          resolve(v);
        },
        reject: (e) => {
          opts?.signal?.removeEventListener("abort", onAbort);
          reject(e);
        },
        timer,
      });

      proc.stdin!.write(payload, (writeErr) => {
        if (writeErr) {
          const entry = this.pending.get(id);
          if (entry) {
            this.pending.delete(id);
            if (entry.timer) clearTimeout(entry.timer);
            opts?.signal?.removeEventListener("abort", onAbort);
            reject(writeErr);
          }
        }
      });
    });
  }

  async ping(timeoutMs = 5_000): Promise<number> {
    await this.ensureStarted();
    const t0 = performance.now();
    await this.sendRpc("ping", {}, { timeoutMs });
    return performance.now() - t0;
  }

  async callTool(
    name: string,
    args: Record<string, unknown>,
    opts?: CallToolOptions,
  ): Promise<Record<string, unknown>> {
    const retryOnCrash = opts?.retryOnCrash ?? true;
    const runOnce = async (): Promise<Record<string, unknown>> => {
      await this.ensureStarted();
      const raw = (await this.sendRpc(
        "tools/call",
        { name, arguments: args },
        { signal: opts?.signal, timeoutMs: opts?.timeoutMs },
      )) as Record<string, unknown> | undefined;

      const content = Array.isArray(raw?.content) ? (raw.content as Array<Record<string, unknown>>) : [];
      const textBlock = content.find((b) => b && b.type === "text" && typeof b.text === "string");
      if (textBlock && typeof textBlock.text === "string") {
        try {
          const parsed = JSON.parse(textBlock.text);
          if (parsed && typeof parsed === "object") {
            return parsed as Record<string, unknown>;
          }
        } catch {
          return { status: raw?.isError ? "error" : "ok", text: textBlock.text };
        }
      }
      return { status: raw?.isError ? "error" : "ok", raw };
    };

    try {
      const res = await runOnce();
      // Healthy response clears crash-loop counter
      this.restartTimes = [];
      return res;
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      const crashed =
        retryOnCrash &&
        !this.stopped &&
        !opts?.signal?.aborted &&
        (msg.includes("Apprentice worker exited") ||
          msg.includes("Apprentice worker is not running") ||
          msg.includes("EPIPE"));
      if (crashed) {
        return runOnce();
      }
      throw err;
    }
  }

  private killProcessSync(proc: ChildProcess): void {
    try {
      proc.stdin?.end();
    } catch {
      // ignore
    }
    if (proc.exitCode === null && !proc.killed) {
      try {
        proc.kill("SIGTERM");
      } catch {
        // ignore
      }
      try {
        proc.kill("SIGKILL");
      } catch {
        // ignore
      }
    }
  }

  /** Synchronous emergency cleanup for process exit hooks. */
  stopSync(): void {
    this.stopped = true;
    const proc = this.child;
    this.child = null;
    if (proc) this.killProcessSync(proc);
  }

  /** Graceful shutdown: EOF stdin -> wait 250ms -> SIGTERM -> wait 350ms -> SIGKILL. */
  async stop(): Promise<void> {
    this.stopped = true;
    const proc = this.child;
    this.child = null;
    if (!proc || proc.exitCode !== null) return;

    await new Promise<void>((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        clearTimeout(termTimer);
        clearTimeout(killTimer);
        clearTimeout(giveUpTimer);
        resolve();
      };

      proc.once("exit", finish);
      try {
        proc.stdin?.end();
      } catch {
        // ignore
      }

      const termTimer = setTimeout(() => {
        if (proc.exitCode === null) {
          try {
            proc.kill("SIGTERM");
          } catch {
            // ignore
          }
        }
      }, 250);
      termTimer.unref();

      const killTimer = setTimeout(() => {
        if (proc.exitCode === null) {
          try {
            proc.kill("SIGKILL");
          } catch {
            // ignore
          }
        }
      }, 600);
      killTimer.unref();

      const giveUpTimer = setTimeout(finish, 900);
      giveUpTimer.unref();
    });
  }
}
