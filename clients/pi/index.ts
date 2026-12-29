import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { existsSync, readFileSync, realpathSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";
import { Type } from "typebox";
import {
  isBashToolResult,
  isReadToolResult,
  isToolCallEventType,
  type ExtensionAPI,
} from "@earendil-works/pi-coding-agent";

const SECRET_HINT_RE = /(?:PRIVATE KEY|sk-|gh[pousr]_|AKIA|AIza|xox[baprs]-|Bearer\s|api[_-]?key|secret|password|passwd|token)/i;
const SENSITIVE_NAME_RE = /(?:^|[\\/])(?:\.env(?:\..+)?|.*\.(?:pem|key|p12|pfx|jks|keystore)|id_(?:rsa|dsa|ed25519|ecdsa).*|client_secret.*\.json|.*(?:oauth|service.?account|credential).*\.json|(?:secrets|token)\.json|\.netrc|\.npmrc|\.pypirc)$/i;
const SENSITIVE_DIR_RE = /(?:^|[\\/])\.(?:ssh|gnupg|aws)(?:[\\/]|$)/i;

interface PendingReq {
  resolve: (value: Record<string, unknown>) => void;
  reject: (err: Error) => void;
}

class PythonWorker {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private nextId = 1;
  private pending = new Map<number, PendingReq>();
  private readonly repoRoot: string | null;

  constructor(repoRoot: string | null) {
    this.repoRoot = repoRoot;
  }

  private ensureStarted(): ChildProcessWithoutNullStreams {
    if (this.isRunning()) {
      return this.proc!;
    }
    const env: NodeJS.ProcessEnv = { ...process.env };
    if (this.repoRoot) {
      env.PYTHONPATH = env.PYTHONPATH
        ? `${this.repoRoot}${path.delimiter}${env.PYTHONPATH}`
        : this.repoRoot;
    }
    const pyBin = process.env.APPRENTICE_PYTHON || (process.platform === "win32" ? "python" : "python3");
    const child = spawn(pyBin, ["-B", "-m", "apprentice", "worker"], {
      cwd: this.repoRoot || process.cwd(),
      env,
      stdio: ["pipe", "pipe", "pipe"],
    });
    let stderrTail = "";
    child.stderr.on("data", (chunk: Buffer | string) => {
      stderrTail = (stderrTail + String(chunk)).slice(-320);
    });
    child.stdin.on("error", () => {});
    const rl = readline.createInterface({ input: child.stdout });
    rl.on("line", (line) => {
      try {
        const msg = JSON.parse(line) as { id?: number; res?: Record<string, unknown> };
        const entry = typeof msg.id === "number" ? this.pending.get(msg.id) : undefined;
        if (entry) {
          this.pending.delete(msg.id as number);
          entry.resolve(msg.res ?? { ok: false, error: "empty_response" });
        }
      } catch {
        // Ignore non-JSON noise on stdout
      }
    });
    child.on("exit", () => {
      const detail = stderrTail.trim();
      const reason = detail ? `worker_exited: ${detail}` : "worker_exited";
      for (const [, p] of this.pending) p.reject(new Error(reason));
      this.pending.clear();
      this.proc = null;
    });
    this.proc = child;
    return child;
  }

  call(req: Record<string, unknown>, timeoutMs = 25000): Promise<Record<string, unknown>> {
    const child = this.ensureStarted();
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error("worker_timeout"));
      }, timeoutMs);
      this.pending.set(id, {
        resolve: (val) => {
          clearTimeout(timer);
          resolve(val);
        },
        reject: (err) => {
          clearTimeout(timer);
          reject(err);
        },
      });
      child.stdin.write(JSON.stringify({ id, req }) + "\n");
    });
  }

  isRunning(): boolean {
    return Boolean(this.proc && !this.proc.killed && this.proc.exitCode === null);
  }

  stop(): void {
    if (this.proc && !this.proc.killed) {
      this.proc.kill();
    }
    this.proc = null;
  }
}

function hasApprenticePackage(dir: string): boolean {
  return existsSync(path.join(dir, "apprentice", "__init__.py"));
}

export function resolveApprenticeRoot(entryFile?: string): string | null {
  if (process.env.APPRENTICE_REPO_ROOT) {
    return path.resolve(process.env.APPRENTICE_REPO_ROOT);
  }
  const entryPath = entryFile ? path.resolve(entryFile) : fileURLToPath(import.meta.url);
  const here = path.dirname(entryPath);
  const sentinelPath = path.join(here, ".apprentice-managed.json");
  try {
    if (existsSync(sentinelPath)) {
      const meta = JSON.parse(readFileSync(sentinelPath, "utf8")) as { source_repo?: unknown };
      if (typeof meta.source_repo === "string" && meta.source_repo.trim()) {
        const candidate = path.resolve(meta.source_repo);
        if (hasApprenticePackage(candidate)) return candidate;
      }
    }
  } catch {
    // Fall through to realpath / package lookup
  }
  try {
    const repoFromReal = path.resolve(path.dirname(realpathSync(entryPath)), "..", "..");
    if (hasApprenticePackage(repoFromReal)) return repoFromReal;
  } catch {
    // Ignore realpath failures
  }
  const repoFromHere = path.resolve(here, "..", "..");
  if (hasApprenticePackage(repoFromHere)) return repoFromHere;
  return null;
}

const PI_SKILL_REL_RE = /^(?:[^/\\]+[/\\])?skills[/\\]/;

function isAllowedPiSkillPath(targetReal: string): boolean {
  const agentDir = process.env.PI_CODING_AGENT_DIR
    ? path.resolve(process.env.PI_CODING_AGENT_DIR)
    : path.join(os.homedir(), ".pi", "agent");
  try {
    const agentReal = realpathSync(agentDir);
    const rel = path.relative(agentReal, targetReal);
    return !rel.startsWith("..") && !path.isAbsolute(rel) && PI_SKILL_REL_RE.test(rel);
  } catch {
    return false;
  }
}

export function fastCheckPathEscape(cwd: string, targetPath: string): string | null {
  if (targetPath.includes("\0")) {
    return "Blocked invalid null-byte path";
  }
  if (SENSITIVE_NAME_RE.test(targetPath) || SENSITIVE_DIR_RE.test(targetPath)) {
    return `Blocked sensitive path: ${path.basename(targetPath)}`;
  }
  try {
    const rootReal = realpathSync(cwd);
    const absTarget = path.isAbsolute(targetPath) ? targetPath : path.resolve(cwd, targetPath);
    const targetReal = realpathSync(absTarget);
    if (SENSITIVE_NAME_RE.test(targetReal) || SENSITIVE_DIR_RE.test(targetReal)) {
      return `Blocked sensitive symlink target: ${path.basename(targetReal)}`;
    }
    const rel = path.relative(rootReal, targetReal);
    if (rel.startsWith("..") || path.isAbsolute(rel)) {
      if (isAllowedPiSkillPath(targetReal)) return null;
      return `Path escapes workspace root: ${targetPath}`;
    }
  } catch {
    // Non-existent files let built-in read report standard ENOENT unless path itself traverses outside root
    const absNorm = path.resolve(cwd, targetPath);
    const relNorm = path.relative(path.resolve(cwd), absNorm);
    if (relNorm.startsWith("..") || path.isAbsolute(relNorm)) {
      return `Path escapes workspace root: ${targetPath}`;
    }
  }
  return null;
}

function extractTextContent(content: Array<{ type: string; text?: string }>): string {
  return content
    .filter((c) => c.type === "text" && typeof c.text === "string")
    .map((c) => c.text as string)
    .join("\n");
}

const apprenticeReadSchema = Type.Object({
  paths: Type.Array(Type.String()),
  question: Type.Optional(Type.String()),
  diff: Type.Optional(Type.Boolean()),
});

export default function apprenticeV2Extension(pi: ExtensionAPI): void {
  const worker = new PythonWorker(resolveApprenticeRoot());
  let lastUserPrompt = "";
  let turnStartMs = 0;
  let lastTurnMeta: Record<string, unknown> | undefined;

  pi.on("session_start", (_event, ctx) => {
    const gate = (process.env.APPRENTICE_GPU_GATE || "auto").toLowerCase();
    const baseUrl = (ctx.model as { baseUrl?: string } | undefined)?.baseUrl || "";
    const setStatus = (label: string) => {
      if (ctx?.hasUI) ctx.ui.setStatus("apprentice", label);
    };
    if (gate === "off" || gate === "0" || gate === "0gpu" || gate === "false" || gate === "disabled") {
      setStatus("Apprentice v2 · 0-GPU");
      return;
    }
    worker
      .call({ action: "warmup", base_url: baseUrl }, 2000)
      .then((res) => {
        setStatus(res.gpu_allowed ? "Apprentice v2 · GPU auto" : "Apprentice v2 · 0-GPU");
      })
      .catch((err) => {
        const msg = err instanceof Error ? err.message : String(err);
        setStatus("Apprentice v2 · worker error");
        if (ctx?.hasUI) ctx.ui.notify(`Apprentice worker failed to start: ${msg}`, "error");
      });
  });

  pi.on("before_agent_start", (event) => {
    if (event.messageType === "user" && typeof event.prompt === "string") {
      lastUserPrompt = event.prompt.slice(0, 600);
    }
    turnStartMs = Date.now();
  });

  pi.on("turn_start", () => {
    turnStartMs = Date.now();
  });

  pi.on("message_end", (event, ctx) => {
    const msg = event.message as { role?: string; usage?: { input?: number; output?: number } };
    if (msg.role !== "assistant" || !msg.usage || turnStartMs <= 0) return;
    const elapsedS = (Date.now() - turnStartMs) / 1000;
    const baseUrl = (ctx.model as { baseUrl?: string } | undefined)?.baseUrl || "";
    if (elapsedS > 0.05 && (msg.usage.output || 0) > 0) {
      lastTurnMeta = {
        base_url: baseUrl,
        input_tokens: msg.usage.input || 0,
        output_tokens: msg.usage.output || 0,
        elapsed_s: elapsedS,
      };
      if (worker.isRunning()) {
        worker.call({ action: "record_turn", ...lastTurnMeta }, 1000).catch(() => {});
      }
    }
  });

  pi.on("tool_call", (event, ctx) => {
    if (isToolCallEventType("read", event)) {
      const err = fastCheckPathEscape(ctx.cwd, String(event.input.path || ""));
      if (err) return { block: true, reason: err };
    }
    return undefined;
  });

  pi.on("tool_result", async (event, ctx) => {
    const isBash = isBashToolResult(event);
    const isRead = isReadToolResult(event);
    if (!isBash && !isRead) return undefined;

    const rawText = extractTextContent(event.content as Array<{ type: string; text?: string }>);
    const byteLen = Buffer.byteLength(rawText, "utf8");
    const hasSecretHint = SECRET_HINT_RE.test(rawText);

    // Zero-spawn fast passthrough for small clean payloads (0ms overhead on Do-No-Harm controls)
    if (!hasSecretHint && ((isBash && byteLen < 2500) || (isRead && byteLen <= 18000))) {
      return undefined;
    }

    try {
      const res = await worker.call({
        action: "filter_result",
        repo: ctx.cwd,
        tool_name: isBash ? "bash" : "read",
        path: isRead ? String(event.input.path || "") : "",
        offset: isRead ? event.input.offset : undefined,
        limit: isRead ? event.input.limit : undefined,
        host_turn: lastTurnMeta,
        text: rawText,
      });
      const existingDetails =
        event.details && typeof event.details === "object" ? (event.details as Record<string, unknown>) : {};
      const nextDetails = { ...existingDetails, telemetry: res.telemetry };
      if (res.modified && typeof res.text === "string") {
        return { content: [{ type: "text", text: res.text }], details: nextDetails };
      }
      return { details: nextDetails };
    } catch {
      return undefined;
    }
  });

  pi.registerTool({
    name: "apprentice_read",
    label: "Apprentice Read",
    description: "Read files/diff (#L).",
    promptSnippet: "Batch-read (#L)",
    promptGuidelines: [
      "Prefer apprentice_read for 2+ files or diff.",
    ],
    parameters: apprenticeReadSchema,
    async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
      try {
        const res = await worker.call(
          {
            action: "read",
            repo: ctx.cwd,
            paths: params.paths,
            question: params.question || lastUserPrompt,
            diff: Boolean(params.diff),
            host_turn: lastTurnMeta,
          },
          45000,
        );
        return {
          content: [{ type: "text", text: String(res.text || res.error || "") }],
          details: { telemetry: res.telemetry },
          isError: !res.ok,
        };
      } catch (err) {
        return {
          content: [{ type: "text", text: `[apprentice:error] ${err instanceof Error ? err.message : String(err)}` }],
          details: {},
          isError: true,
        };
      }
    },
  });

  pi.on("session_shutdown", () => {
    worker.stop();
  });
}
