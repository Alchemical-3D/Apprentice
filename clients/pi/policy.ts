/**
 * Portable model-aware GPU gate, atomic _host_gate.json sync, session token ledger,
 * and zero-token status bar formatting for Pi.
 */
import fs from "node:fs";
import path from "node:path";

export type HostTier = "local" | "mid_deep" | "light" | "unknown";
export type UserOverride = "on" | "0gpu" | "off" | null;

export interface PiModelLike {
  provider?: string;
  id?: string;
  name?: string;
  baseUrl?: string;
  reasoning?: boolean;
  contextWindow?: number;
}

export interface ModelPolicy {
  modelKey: string;
  hostTier: HostTier;
  gpuAllowed: boolean;
  isLoopback: boolean;
}

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);
const LIGHT_MODEL_RE =
  /(?:^|[^a-z0-9])(?:haiku|flash|mini|nano|lite|helium|hydrogen|orchestrator|sonnet|small)(?:$|[^a-z0-9])/i;
const MID_DEEP_MODEL_RE =
  /(?:^|[^a-z0-9])(?:opus|pro|neon|carbon|argon|fable|o1|o3|o4|gpt-5|r1|reasoner|deep|ultra)(?:$|[^a-z0-9])/i;

const HOST_GATE_REFRESH_MS = 240_000;

export function isLoopbackBaseUrl(baseUrl?: string): boolean {
  if (!baseUrl) return false;
  try {
    const u = new URL(baseUrl);
    return LOOPBACK_HOSTS.has(u.hostname.toLowerCase());
  } catch {
    return false;
  }
}

export function classifyPiModel(model?: PiModelLike | null): ModelPolicy {
  if (!model || (!model.id && !model.provider)) {
    return { modelKey: "none", hostTier: "unknown", gpuAllowed: false, isLoopback: false };
  }
  const provider = String(model.provider || "").trim();
  const id = String(model.id || "").trim();
  const baseUrl = String(model.baseUrl || "").trim();
  const modelKey = `${provider}/${id}@${baseUrl}`;
  const isLoopback = isLoopbackBaseUrl(baseUrl) || provider.toLowerCase().startsWith("local");

  if (isLoopback) {
    return { modelKey, hostTier: "local", gpuAllowed: true, isLoopback: true };
  }

  const probe = `${provider} ${id} ${model.name || ""}`;
  if (LIGHT_MODEL_RE.test(probe)) {
    return { modelKey, hostTier: "light", gpuAllowed: false, isLoopback: false };
  }
  if (MID_DEEP_MODEL_RE.test(probe) || model.reasoning === true) {
    return { modelKey, hostTier: "mid_deep", gpuAllowed: true, isLoopback: false };
  }
  return { modelKey, hostTier: "unknown", gpuAllowed: false, isLoopback: false };
}

export function formatTokenCount(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(Math.max(0, Math.round(n)));
}

export class SessionPolicy {
  private cacheDir: string;
  private modelPolicy: ModelPolicy = {
    modelKey: "none",
    hostTier: "unknown",
    gpuAllowed: false,
    isLoopback: false,
  };
  private userOverride: UserOverride = null;
  private backendTier = "IDLE";
  private backendState = "IDLE";
  private tokensSaved = 0;
  private fastReads = 0;
  private workerCalls = 0;
  private sievedLogs = 0;
  private lastGateWriteKey = "";
  private lastGateWriteAt = 0;

  constructor(cacheDir: string) {
    this.cacheDir = cacheDir;
  }

  getModelPolicy(): ModelPolicy {
    return this.modelPolicy;
  }

  getUserOverride(): UserOverride {
    return this.userOverride;
  }

  isDisabled(): boolean {
    return this.userOverride === "off";
  }

  resolveEnvGpuGate(): "auto" | "ask" | "off" {
    const raw = (process.env.APPRENTICE_GPU_GATE || "").trim().toLowerCase();
    if (!raw || raw === "auto") return "auto";
    if (raw === "off") return "off";
    return "ask";
  }

  effectiveGpuAllowed(): boolean {
    const envGate = this.resolveEnvGpuGate();
    if (envGate === "off") return false;
    if (this.userOverride === "off" || this.userOverride === "0gpu") return false;
    if (this.userOverride === "on") return true;
    if (envGate === "ask") return false;
    return this.modelPolicy.gpuAllowed;
  }

  effectiveGateLabel(): string {
    if (this.userOverride === "off") return "OFF";
    if (this.resolveEnvGpuGate() === "off") return "0-GPU(env)";
    if (this.userOverride === "0gpu") return "0-GPU(user)";
    if (this.userOverride === "on") return "GPU-ON";
    return this.effectiveGpuAllowed() ? "GPU-AUTO" : "0-GPU";
  }

  /** Update cached model policy; returns true if model or GPU gate changed. */
  setModel(model?: PiModelLike | null): boolean {
    const next = classifyPiModel(model);
    if (next.modelKey === this.modelPolicy.modelKey) {
      return false;
    }
    this.modelPolicy = next;
    // Clear non-sticky auto assumptions; explicit userOverride remains until changed.
    this.syncHostGate(true);
    return true;
  }

  setUserOverride(override: UserOverride): void {
    this.userOverride = override;
    if (override === "0gpu" || override === "off") {
      this.backendTier = override === "off" ? "OFF" : "0-GPU";
    }
    this.syncHostGate(true);
  }

  /**
   * Atomically sync `<APPRENTICE_CACHE_DIR>/sessions/_host_gate.json` for Apprentice's
   * `is_session_gpu_allowed(sid, via_mcp=True)`. Cached to avoid disk churn on unchanged state.
   */
  syncHostGate(force = false): void {
    const allowed = this.effectiveGpuAllowed();
    const key = `${this.modelPolicy.hostTier}:${allowed ? "1" : "0"}`;
    const now = Date.now();
    if (!force && key === this.lastGateWriteKey && now - this.lastGateWriteAt < HOST_GATE_REFRESH_MS) {
      return;
    }
    try {
      const sdir = path.join(this.cacheDir, "sessions");
      fs.mkdirSync(sdir, { recursive: true, mode: 0o700 });
      const target = path.join(sdir, "_host_gate.json");
      const tmp = path.join(sdir, `._host_gate.${process.pid}.${now}.tmp`);
      const payload = JSON.stringify({
        host_tier: this.modelPolicy.hostTier,
        gpu_allowed: allowed,
        updated_at: Math.round((now / 1000) * 1000) / 1000,
      });
      fs.writeFileSync(tmp, payload, { mode: 0o600 });
      fs.renameSync(tmp, target);
      this.lastGateWriteKey = key;
      this.lastGateWriteAt = now;
    } catch {
      // Fail-open on read-only cache dirs during tests
    }
  }

  recordFastPath(): void {
    this.fastReads++;
  }

  recordWorkerResult(resp: Record<string, unknown>, opts?: { sieved?: boolean }): number {
    this.workerCalls++;
    if (opts?.sieved) this.sievedLogs++;

    const tier = typeof resp.tier === "string" ? resp.tier : "";
    if (tier && (tier !== "0-GPU" || this.backendTier === "IDLE")) {
      this.backendTier = tier;
    }
    const profile = resp.profile as Record<string, unknown> | undefined;
    if (profile && typeof profile.state === "string") {
      this.backendState = profile.state;
      if (typeof profile.tier === "string" && profile.state === "ONLINE_READY") {
        this.backendTier = profile.tier;
      } else if (profile.state !== "ONLINE_READY") {
        this.backendTier = "0-GPU";
      }
    } else if (resp.status === "ok" && this.backendState === "IDLE") {
      this.backendState = tier && tier !== "0-GPU" ? "ONLINE_READY" : "0-GPU";
    }

    const metrics = resp.metrics as Record<string, unknown> | undefined;
    const saved =
      typeof metrics?.net_tokens_saved === "number" && Number.isFinite(metrics.net_tokens_saved)
        ? Math.max(0, Math.round(metrics.net_tokens_saved))
        : 0;
    this.tokensSaved += saved;
    return saved;
  }

  getStats(): {
    hostTier: HostTier;
    modelKey: string;
    gpuAllowed: boolean;
    gateLabel: string;
    userOverride: UserOverride;
    backendTier: string;
    backendState: string;
    tokensSaved: number;
    fastReads: number;
    workerCalls: number;
    sievedLogs: number;
  } {
    return {
      hostTier: this.modelPolicy.hostTier,
      modelKey: this.modelPolicy.modelKey,
      gpuAllowed: this.effectiveGpuAllowed(),
      gateLabel: this.effectiveGateLabel(),
      userOverride: this.userOverride,
      backendTier: this.backendTier,
      backendState: this.backendState,
      tokensSaved: this.tokensSaved,
      fastReads: this.fastReads,
      workerCalls: this.workerCalls,
      sievedLogs: this.sievedLogs,
    };
  }

  /** Zero-token footer status string for Pi `ctx.ui.setStatus("apprentice", ...)`. */
  formatStatus(): string {
    if (this.userOverride === "off") return "Apprentice [OFF]";
    const tier = this.backendTier === "IDLE" ? (this.effectiveGpuAllowed() ? "READY" : "0-GPU") : this.backendTier;
    const gate = this.effectiveGateLabel();
    const tok = formatTokenCount(this.tokensSaved);
    return `Apprentice [${tier} | ${gate} | ${this.modelPolicy.hostTier}] · saved ${tok} tok`;
  }
}
