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
  baseUrl: string;
  contextWindow: number;
}

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);
const LIGHT_MODEL_RE =
  /(?:^|[^a-z0-9])(?:haiku|flash|mini|nano|lite|helium|hydrogen|orchestrator|sonnet|small)(?:$|[^a-z0-9])/i;
const MID_DEEP_MODEL_RE =
  /(?:^|[^a-z0-9])(?:opus|pro|neon|carbon|argon|fable|o1|o3|o4|gpt-[5-9]|r1|reasoner|deep|ultra)(?:$|[^a-z0-9])/i;
const HOST_GATE_REFRESH_MS = 240_000;

export function isLoopbackBaseUrl(baseUrl?: string): boolean {
  if (!baseUrl) return false;
  try { return LOOPBACK_HOSTS.has(new URL(baseUrl).hostname.toLowerCase()); } catch { return false; }
}

export function normalizeEndpoint(rawUrl?: string | null): string | null {
  try {
    const u = new URL(String(rawUrl || "").trim());
    if ((u.protocol !== "http:" && u.protocol !== "https:") || !u.hostname) return null;
    const rawHost = u.hostname.toLowerCase();
    const host = LOOPBACK_HOSTS.has(rawHost) ? "127.0.0.1" : rawHost;
    return `${host}:${u.port || (u.protocol === "https:" ? "443" : "80")}`;
  } catch { return null; }
}

export function isSplitCompute(modelBaseUrl?: string | null, apprenticeApiUrl?: string | null): boolean {
  const m = normalizeEndpoint(modelBaseUrl);
  const a = normalizeEndpoint(apprenticeApiUrl);
  return Boolean(m && a && m !== a);
}

export function classifyPiModel(model?: PiModelLike | null): ModelPolicy {
  if (!model || (!model.id && !model.provider)) {
    return { modelKey: "none", hostTier: "unknown", gpuAllowed: false, isLoopback: false, baseUrl: "", contextWindow: 0 };
  }
  const provider = String(model.provider || "").trim();
  const id = String(model.id || "").trim();
  const baseUrl = String(model.baseUrl || "").trim();
  const contextWindow =
    typeof model.contextWindow === "number" && Number.isFinite(model.contextWindow) && model.contextWindow > 0
      ? Math.floor(model.contextWindow)
      : 0;
  const modelKey = `${provider}/${id}@${baseUrl}`;
  if (isLoopbackBaseUrl(baseUrl) || provider.toLowerCase().startsWith("local")) {
    return { modelKey, hostTier: "local", gpuAllowed: true, isLoopback: true, baseUrl, contextWindow };
  }
  const probe = `${provider} ${id} ${model.name || ""}`;
  if (LIGHT_MODEL_RE.test(probe)) return { modelKey, hostTier: "light", gpuAllowed: false, isLoopback: false, baseUrl, contextWindow };
  if (MID_DEEP_MODEL_RE.test(probe) || model.reasoning === true) {
    return { modelKey, hostTier: "mid_deep", gpuAllowed: true, isLoopback: false, baseUrl, contextWindow };
  }
  return { modelKey, hostTier: "unknown", gpuAllowed: false, isLoopback: false, baseUrl, contextWindow };
}

export function formatTokenCount(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(Math.max(0, Math.round(n)));
}

export class SessionPolicy {
  private readonly cacheDir: string;
  private modelPolicy: ModelPolicy = { modelKey: "none", hostTier: "unknown", gpuAllowed: false, isLoopback: false, baseUrl: "", contextWindow: 0 };
  private apprenticeApiUrl: string = (process.env.APPRENTICE_API_URL || "").trim();
  private userOverride: UserOverride = null;
  private backendTier = "IDLE";
  private backendState = "IDLE";
  private sidecarEffectiveSlots = 1;
  private tokensSaved = 0;
  private fastReads = 0;
  private workerCalls = 0;
  private sievedLogs = 0;
  private lastGateWriteKey = "";
  private lastGateWriteAt = 0;
  private calibrationWaiter: Promise<void> | null = null;
  private syncTurnBudgetMs: number = (() => {
    const raw = Number(process.env.APPRENTICE_SYNC_BUDGET_S);
    return Number.isFinite(raw) && raw >= 15 ? Math.round(raw * 1000) : 90_000;
  })();

  constructor(cacheDir: string) {
    this.cacheDir = cacheDir;
  }

  setCalibrationWaiter(promise: Promise<void> | null): void {
    if (!promise) {
      this.calibrationWaiter = null;
      return;
    }
    const wrapped = promise.catch(() => { /* best effort */ }).finally(() => {
      if (this.calibrationWaiter === wrapped) this.calibrationWaiter = null;
    });
    this.calibrationWaiter = wrapped;
  }

  async awaitCalibration(timeoutMs = 12_000, signal?: AbortSignal): Promise<void> {
    const waiter = this.calibrationWaiter;
    if (!waiter || !this.effectiveGpuAllowed() || signal?.aborted) return;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let onAbort: (() => void) | undefined;
    try {
      await Promise.race([
        waiter,
        new Promise<void>((resolve) => {
          timer = setTimeout(resolve, Math.max(50, timeoutMs));
          if (typeof (timer as any)?.unref === "function") (timer as any).unref();
          if (signal) {
            onAbort = () => resolve();
            signal.addEventListener("abort", onAbort, { once: true });
          }
        }),
      ]);
    } finally {
      if (timer !== undefined) clearTimeout(timer);
      if (signal && onAbort) signal.removeEventListener("abort", onAbort);
    }
  }

  isDisabled(): boolean {
    return this.userOverride === "off";
  }

  private envGate(): "auto" | "ask" | "off" {
    const raw = (process.env.APPRENTICE_GPU_GATE || "").trim().toLowerCase();
    return !raw || raw === "auto" ? "auto" : (raw === "off" || raw === "0gpu") ? "off" : "ask";
  }

  effectiveGpuAllowed(): boolean {
    const eg = this.envGate();
    if (eg === "off" || this.userOverride === "off" || this.userOverride === "0gpu") return false;
    if (this.userOverride === "on") return true;
    return eg === "auto" && this.modelPolicy.gpuAllowed;
  }

  effectiveGateLabel(): string {
    if (this.userOverride === "off") return "OFF";
    if (this.envGate() === "off") return "0-GPU(env)";
    if (this.userOverride === "0gpu") return "0-GPU(user)";
    if (this.userOverride === "on") return "GPU-ON";
    return this.effectiveGpuAllowed() ? "GPU-AUTO" : "0-GPU";
  }

  setModel(model?: PiModelLike | null): boolean {
    const next = classifyPiModel(model);
    if (next.modelKey === this.modelPolicy.modelKey && next.contextWindow === this.modelPolicy.contextWindow) return false;
    this.modelPolicy = next;
    this.syncHostGate(true);
    return true;
  }

  setUserOverride(override: UserOverride): void {
    this.userOverride = override;
    if (override === "0gpu" || override === "off") this.backendTier = override === "off" ? "OFF" : "0-GPU";
    this.syncHostGate(true);
  }

  syncHostGate(force = false): void {
    const allowed = this.effectiveGpuAllowed();
    const key = `${this.modelPolicy.hostTier}:${allowed ? 1 : 0}`;
    const now = Date.now();
    if (!force && key === this.lastGateWriteKey && now - this.lastGateWriteAt < HOST_GATE_REFRESH_MS) return;
    try {
      const sdir = path.join(this.cacheDir, "sessions");
      fs.mkdirSync(sdir, { recursive: true, mode: 0o700 });
      const tmp = path.join(sdir, `._host_gate.${process.pid}.${now}.tmp`);
      fs.writeFileSync(
        tmp,
        JSON.stringify({ host_tier: this.modelPolicy.hostTier, gpu_allowed: allowed, updated_at: now / 1000 }),
        { mode: 0o600 },
      );
      fs.renameSync(tmp, path.join(sdir, "_host_gate.json"));
      this.lastGateWriteKey = key;
      this.lastGateWriteAt = now;
    } catch { /* fail-open on read-only cache */ }
  }

  recordFastPath(): void {
    this.fastReads++;
  }

  recordWorkerResult(resp: Record<string, unknown>, opts?: { sieved?: boolean }): number {
    this.workerCalls++;
    if (opts?.sieved) this.sievedLogs++;

    const tier = typeof resp.tier === "string" ? resp.tier : "";
    if (tier && (tier !== "0-GPU" || this.backendTier === "IDLE")) this.backendTier = tier;

    const profile = resp.profile as Record<string, unknown> | undefined;
    if (profile && typeof profile.state === "string") {
      this.backendState = profile.state;
      this.backendTier = profile.state === "ONLINE_READY" && typeof profile.tier === "string" ? profile.tier : "0-GPU";
      if (typeof profile.api_url === "string" && profile.api_url.trim()) {
        this.apprenticeApiUrl = profile.api_url.trim();
      }
      const effSlots = Number(profile.effective_slots ?? profile.max_slots ?? 0);
      if (Number.isFinite(effSlots) && effSlots >= 1) this.sidecarEffectiveSlots = Math.floor(effSlots);
    } else if (resp.status === "ok" && this.backendState === "IDLE" && tier && tier !== "0-GPU") {
      this.backendState = "ONLINE_READY";
    } else if (resp.status === "offline") {
      this.backendState = "OFFLINE";
    }
    if (typeof resp.api_url === "string" && resp.api_url.trim()) {
      this.apprenticeApiUrl = resp.api_url.trim();
    }
    if (typeof resp.sync_turn_budget_s === "number" && Number.isFinite(resp.sync_turn_budget_s) && resp.sync_turn_budget_s >= 15) {
      this.syncTurnBudgetMs = Math.round(resp.sync_turn_budget_s * 1000);
    }

    const rawSaved = (resp.metrics as Record<string, unknown> | undefined)?.net_tokens_saved;
    const saved = typeof rawSaved === "number" && Number.isFinite(rawSaved) ? Math.max(0, Math.round(rawSaved)) : 0;
    this.tokensSaved += saved;
    return saved;
  }

  setApprenticeApiUrl(url?: string | null): void {
    const clean = String(url || "").trim();
    if (clean) this.apprenticeApiUrl = clean;
  }

  /** Client RPC timeout for sync GPU calls: always strictly exceeds Apprentice's SYNC_TURN_BUDGET_S so graceful partial returns land before client timeout. */
  syncGpuCallTimeoutMs(): number {
    return Math.max(90_000, this.syncTurnBudgetMs + 30_000);
  }

  isSplitCompute(): boolean {
    return isSplitCompute(this.modelPolicy.baseUrl, this.apprenticeApiUrl);
  }

  sidecarSlots(): number {
    return this.sidecarEffectiveSlots;
  }

  isSingleSlotSplitCompute(): boolean {
    return this.isSplitCompute() && this.sidecarEffectiveSlots <= 1;
  }

  isHighContextLocal(): boolean {
    return this.modelPolicy.hostTier === "local" && (this.modelPolicy.contextWindow ?? 0) >= 128_000;
  }

  getStats() {
    return {
      hostTier: this.modelPolicy.hostTier,
      modelKey: this.modelPolicy.modelKey,
      modelBaseUrl: this.modelPolicy.baseUrl,
      contextWindow: this.modelPolicy.contextWindow,
      highContextLocal: this.isHighContextLocal(),
      apprenticeApiUrl: this.apprenticeApiUrl,
      splitCompute: this.isSplitCompute(),
      sidecarSlots: this.sidecarEffectiveSlots,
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

  formatStatus(extraBadge?: string): string {
    if (this.userOverride === "off") return "Apprentice [OFF]";
    const tier = this.backendTier === "IDLE" ? (this.effectiveGpuAllowed() ? "READY" : "0-GPU") : this.backendTier;
    const suffix = extraBadge ? ` · ${extraBadge}` : "";
    return `Apprentice [${tier} | ${this.effectiveGateLabel()} | ${this.modelPolicy.hostTier}] · saved ${formatTokenCount(this.tokensSaved)} tok${suffix}`;
  }
}
