/**
 * Pi-first async coordinator:
 * - Track 1: Zero-poll push-delivery for explicit `async_job=true` calls (coalesced, 3KB cap, fallback poll).
 * - Track 2: Split-compute speculative code review on debounced edits (silent when clean; non-interruptive alert on verified defects).
 * Never uses steer delivery.
 */
import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { type SessionPolicy } from "./policy.ts";
import { inspectPathSecurity, isPathWithin } from "./security.ts";
import { type ApprenticeWorker, type WorkerNotification } from "./worker.ts";

export const PUSH_PAYLOAD_CAP_BYTES = 3_072;
export const SPECULATIVE_ALERT_CAP_BYTES = 1_200;
export type SpeculativeMode = "debounce" | "off";
export type SafeDeliverAs = "followUp" | "nextTurn";
export type AsyncSendMessageFn = (
  message: { customType: string; content: string; display: boolean; details?: Record<string, unknown> },
  options: { triggerTurn?: boolean; deliverAs: SafeDeliverAs },
) => void;

export const SPECULATIVE_CODE_EXTS: ReadonlySet<string> = new Set([
  ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go", ".rs",
  ".c", ".h", ".cpp", ".cc", ".hpp", ".java", ".cs", ".rb", ".php", ".sh", ".bash", ".swift", ".kt",
]);

export function isSpeculativeCodeFile(filePath: string): boolean {
  return SPECULATIVE_CODE_EXTS.has(path.extname(filePath || "").toLowerCase());
}

export function capPushPayload(text: string, maxBytes = PUSH_PAYLOAD_CAP_BYTES): string {
  const buf = Buffer.from(text, "utf8");
  if (buf.length <= maxBytes) return text;
  const suffix = "\n... [truncated]";
  return buf.subarray(0, Math.max(64, maxBytes - Buffer.byteLength(suffix, "utf8"))).toString("utf8").replace(/\uFFFD+$/, "") + suffix;
}

export function extractSpeculativeDefects(resp: Record<string, unknown>): string[] {
  const status = String(resp.status || "").toLowerCase();
  const verdict = String(resp.verdict || "").toLowerCase();
  if (status === "offline" || status === "unsupported" || status === "skipped") return [];
  if (resp.all_passed === true || verdict === "pass" || verdict === "clean" || verdict === "ok") return [];
  const cr = (resp.compound_results as Record<string, unknown> | undefined) || {};
  const gr = (resp.gpu_review as Record<string, unknown> | undefined) || {};
  const grounding = resp.grounding as Record<string, unknown> | undefined;
  const alerts = Array.isArray(resp.security_alerts) ? resp.security_alerts.map(String).filter(Boolean) : [];
  const raw = Array.isArray(cr.findings) ? cr.findings : Array.isArray(gr.findings) ? gr.findings : Array.isArray(resp.findings) ? resp.findings : [];
  const findings = raw.map((f) => (typeof f === "string" ? f.trim() : f && typeof f === "object" ? JSON.stringify(f) : "")).filter(Boolean);
  if (alerts.length === 0 && findings.length === 0) return [];
  if (alerts.length === 0 && grounding && Number(grounding.verified_count || 0) === 0 && Number(grounding.flagged_count || 0) > 0) return [];
  return [...alerts, ...findings].slice(0, 6);
}

function findGitRoot(filePath: string): string | null {
  let dir = path.dirname(filePath);
  for (let i = 0; i < 12; i++) {
    try { if (fs.existsSync(path.join(dir, ".git"))) return dir; } catch { return null; }
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  return null;
}

function traceAsync(event: string, data: Record<string, unknown>): void {
  const file = process.env.APPRENTICE_ASYNC_TRACE_FILE;
  if (file) try { fs.appendFileSync(file, JSON.stringify({ ts: Date.now(), event, ...data }) + "\n"); } catch { /* ignore */ }
}

function summarizeJob(jobId: string, label: string, res: Record<string, unknown>): string {
  const hdr = `[${jobId}] ${label} (${String(res.status || "ok")})`;
  if (typeof res.summary === "string" && res.summary.trim()) return `${hdr}\n${res.summary.trim()}`;
  if (typeof res.verdict === "string") {
    const cr = res.compound_results as Record<string, unknown> | undefined;
    const findings = Array.isArray(cr?.findings) ? cr.findings.slice(0, 4).map(String) : [];
    return findings.length > 0 ? `${hdr} verdict=${res.verdict}\n- ${findings.join("\n- ")}` : `${hdr} verdict=${res.verdict}`;
  }
  return typeof res.error === "string" && res.error ? `${hdr}: ${res.error}` : `${hdr}\n${JSON.stringify(res)}`;
}

export class AsyncCoordinator {
  private readonly worker: ApprenticeWorker;
  private readonly policy: SessionPolicy;
  private readonly sendMessage: AsyncSendMessageFn;
  private readonly onStatusChange: () => void;
  private readonly speculativeMode: SpeculativeMode;
  private readonly debounceMs: number;
  private readonly coalesceMs: number;
  private readonly fallbackPollMs: number;

  private explicitJobs = new Map<string, string>();
  private speculativeJobs = new Map<string, { filePath: string; relPath: string; gen: number; mtimeMs: number }>();
  private readyExplicitIds = new Set<string>();
  private fileGen = new Map<string, number>();
  private debounceTimers = new Map<string, ReturnType<typeof setTimeout>>();
  private coalesceTimer: ReturnType<typeof setTimeout> | null = null;
  private fallbackTimer: ReturnType<typeof setTimeout> | null = null;
  private unsubNotif: (() => void) | null = null;
  private unsubExit: (() => void) | null = null;
  private agentActive = false;
  private offlineBlocked = false;
  private lastSpecBadge = "";
  private disposed = false;

  constructor(opts: {
    worker: ApprenticeWorker;
    policy: SessionPolicy;
    sendMessage: AsyncSendMessageFn;
    onStatusChange: () => void;
    speculativeMode?: SpeculativeMode;
    debounceMs?: number;
    coalesceMs?: number;
    fallbackPollMs?: number;
  }) {
    this.worker = opts.worker;
    this.policy = opts.policy;
    this.sendMessage = opts.sendMessage;
    this.onStatusChange = opts.onStatusChange;
    const raw = (opts.speculativeMode || process.env.APPRENTICE_SPECULATIVE_MODE || "debounce").trim().toLowerCase();
    this.speculativeMode = raw === "off" || raw === "0" || raw === "false" ? "off" : "debounce";
    this.debounceMs = opts.debounceMs ?? 1_500;
    this.coalesceMs = opts.coalesceMs ?? 120;
    this.fallbackPollMs = opts.fallbackPollMs ?? 4_000;
    this.unsubNotif = this.worker.onNotification((n) => this.handleNotification(n));
    this.unsubExit = this.worker.onExit(() => this.resetPendingState());
  }

  onAgentStart(): void { this.agentActive = true; }
  onAgentEnd(): void { this.agentActive = false; }
  pendingExplicitCount(): number { return this.explicitJobs.size; }
  pendingSpeculativeCount(): number { return this.speculativeJobs.size; }
  statusBadge(): string {
    return this.explicitJobs.size > 0 ? `⏳ ${this.explicitJobs.size} async` : this.speculativeJobs.size > 0 ? "⏳ review" : this.lastSpecBadge;
  }

  trackExplicitJob(jobId: string, kind: string, label: string): void {
    if (this.disposed || !jobId) return;
    this.offlineBlocked = false;
    this.explicitJobs.set(jobId, label);
    traceAsync("explicit_submitted", { jobId, kind, label });
    this.ensureFallbackPoll();
    this.onStatusChange();
  }

  markCollected(jobIds?: string[]): void {
    if (!jobIds?.length) { this.explicitJobs.clear(); this.readyExplicitIds.clear(); }
    else for (const id of jobIds) { this.explicitJobs.delete(id); this.readyExplicitIds.delete(id); }
    if (this.explicitJobs.size === 0 && this.fallbackTimer) { clearTimeout(this.fallbackTimer); this.fallbackTimer = null; }
    this.onStatusChange();
  }

  private canStartSpeculative(): boolean {
    if (this.disposed || this.speculativeMode === "off" || this.offlineBlocked || this.explicitJobs.size > 0) return false;
    if (this.policy.isDisabled() || !this.policy.effectiveGpuAllowed() || !this.policy.isSplitCompute()) return false;
    const state = this.policy.getStats().backendState;
    return state !== "OFFLINE" && state !== "0-GPU";
  }

  onCodeFileEdited(rawPath: string, cwd: string): void {
    if (this.disposed || !rawPath || !isSpeculativeCodeFile(rawPath)) return;
    const sec = inspectPathSecurity(rawPath, cwd);
    if (sec.blocked) return;
    let mtimeMs = 0;
    try { mtimeMs = fs.statSync(sec.realPath).mtimeMs; } catch { return; }

    const gen = (this.fileGen.get(sec.realPath) || 0) + 1;
    this.fileGen.set(sec.realPath, gen);
    const prev = this.debounceTimers.get(sec.realPath);
    if (prev) { clearTimeout(prev); this.debounceTimers.delete(sec.realPath); }
    this.lastSpecBadge = "";
    if (!this.canStartSpeculative()) return;

    const timer = setTimeout(() => {
      this.debounceTimers.delete(sec.realPath);
      void this.launchSpeculativeReview(sec.realPath, gen, mtimeMs);
    }, this.debounceMs);
    timer.unref();
    this.debounceTimers.set(sec.realPath, timer);
  }

  private async launchSpeculativeReview(filePath: string, gen: number, mtimeMs: number): Promise<void> {
    if (!this.canStartSpeculative() || this.fileGen.get(filePath) !== gen) return;
    const repoRoot = findGitRoot(filePath);
    if (!repoRoot || !isPathWithin(filePath, repoRoot)) return;
    const relPath = path.relative(repoRoot, filePath).split(path.sep).join("/");
    const hasDiff = await new Promise<boolean>((r) => {
      execFile("git", ["-C", repoRoot, "diff", "--quiet", "--", relPath], { timeout: 1_500 }, (err) => {
        r(Boolean(err && (err as { code?: number | string }).code === 1));
      });
    });
    if (!hasDiff || !this.canStartSpeculative() || this.fileGen.get(filePath) !== gen) return;

    try {
      this.policy.syncHostGate();
      const resp = await this.worker.callTool(
        "apprentice_review",
        { repo: repoRoot, files: [relPath], include_git_diff: true, focus: "gpu", async_job: true },
        { timeoutMs: 10_000, retryOnCrash: false },
      );
      if (resp.status === "offline" || resp.status === "unsupported") { this.offlineBlocked = true; return; }
      if (resp.status === "submitted" && typeof resp.job_id === "string" && resp.job_id) {
        this.speculativeJobs.set(resp.job_id, { filePath, relPath, gen, mtimeMs });
        traceAsync("speculative_submitted", { jobId: resp.job_id, file: relPath });
        this.onStatusChange();
      }
    } catch { this.offlineBlocked = true; }
  }

  private handleNotification(n: WorkerNotification): void {
    if (this.disposed || n.method !== "notifications/apprentice/job_done") return;
    const jobId = typeof n.params.job_id === "string" ? n.params.job_id : "";
    if (this.explicitJobs.has(jobId)) {
      traceAsync("explicit_done", { jobId, status: n.params.status });
      this.readyExplicitIds.add(jobId);
      if (!this.coalesceTimer) {
        this.coalesceTimer = setTimeout(() => { this.coalesceTimer = null; void this.flushReadyExplicit(); }, this.coalesceMs);
        this.coalesceTimer.unref();
      }
    } else if (this.speculativeJobs.has(jobId)) {
      traceAsync("speculative_done", { jobId, status: n.params.status });
      void this.collectSpeculativeJob(jobId);
    }
  }

  private async collectResults(ids: string[]): Promise<Record<string, Record<string, unknown>> | null> {
    try {
      const resp = await this.worker.callTool("apprentice_runtime", { action: "collect", job_ids: ids, wait_seconds: 0 }, { timeoutMs: 10_000, retryOnCrash: false });
      return (resp.results as Record<string, Record<string, unknown>> | undefined) || {};
    } catch { return null; }
  }

  private async flushReadyExplicit(): Promise<void> {
    if (this.disposed || this.readyExplicitIds.size === 0) return;
    const ids = [...this.readyExplicitIds];
    this.readyExplicitIds.clear();
    const results = await this.collectResults(ids);
    if (!results) return;
    const chunks: string[] = [];
    const deliveredIds: string[] = [];
    for (const id of ids) {
      const res = results[id];
      if (!res) continue;
      const label = this.explicitJobs.get(id) || "async";
      this.explicitJobs.delete(id);
      deliveredIds.push(id);
      this.policy.recordWorkerResult(res);
      chunks.push(summarizeJob(id, label, res));
    }
    if (this.explicitJobs.size === 0 && this.fallbackTimer) { clearTimeout(this.fallbackTimer); this.fallbackTimer = null; }
    this.onStatusChange();
    if (chunks.length === 0) return;

    const body = capPushPayload(chunks.join("\n\n"), PUSH_PAYLOAD_CAP_BYTES);
    traceAsync("explicit_delivered", { jobIds: deliveredIds, bytes: Buffer.byteLength(body, "utf8") });
    this.sendMessage(
      { customType: "apprentice_async", content: `[apprentice:async] ${deliveredIds.length} job(s) ready:\n${body}`, display: true, details: { kind: "explicit", jobIds: deliveredIds, badge: `apprentice:async · ${deliveredIds.length} ready` } },
      { deliverAs: "followUp", triggerTurn: true },
    );
  }

  private async collectSpeculativeJob(jobId: string): Promise<void> {
    const meta = this.speculativeJobs.get(jobId);
    this.speculativeJobs.delete(jobId);
    this.onStatusChange();
    if (!meta || this.disposed) return;

    const results = await this.collectResults([jobId]);
    const res = results?.[jobId];
    if (!res) return;
    let curMtime = -1;
    try { curMtime = fs.statSync(meta.filePath).mtimeMs; } catch { return; }
    if (this.fileGen.get(meta.filePath) !== meta.gen || curMtime !== meta.mtimeMs || this.explicitJobs.size > 0) {
      traceAsync("speculative_discarded_stale", { jobId, file: meta.relPath });
      return;
    }

    const defects = extractSpeculativeDefects(res);
    if (defects.length === 0) {
      traceAsync("speculative_clean", { jobId, file: meta.relPath });
      this.lastSpecBadge = "✓ review";
      this.onStatusChange();
      return;
    }

    this.lastSpecBadge = `⚠ ${defects.length} issue(s)`;
    this.onStatusChange();
    const content = capPushPayload(`[apprentice:review] Verified defect(s) in ${meta.relPath}:\n- ${defects.join("\n- ")}`, SPECULATIVE_ALERT_CAP_BYTES);
    const options = this.agentActive ? { deliverAs: "nextTurn" as const, triggerTurn: false } : { deliverAs: "followUp" as const, triggerTurn: true };
    traceAsync("speculative_alert", { jobId, file: meta.relPath, defectCount: defects.length, deliverAs: options.deliverAs });
    this.sendMessage(
      { customType: "apprentice_async", content, display: true, details: { kind: "speculative", file: meta.relPath, defectCount: defects.length, badge: `apprentice:review · ${defects.length} issue(s)` } },
      options,
    );
  }

  private ensureFallbackPoll(): void {
    if (this.fallbackTimer || this.disposed || this.fallbackPollMs <= 0) return;
    this.fallbackTimer = setTimeout(async () => {
      this.fallbackTimer = null;
      if (this.disposed || this.explicitJobs.size === 0) return;
      for (const id of this.explicitJobs.keys()) this.readyExplicitIds.add(id);
      await this.flushReadyExplicit();
      if (this.explicitJobs.size > 0) this.ensureFallbackPoll();
    }, this.fallbackPollMs);
    this.fallbackTimer.unref();
  }

  resetPendingState(): void {
    for (const t of this.debounceTimers.values()) clearTimeout(t);
    this.debounceTimers.clear();
    if (this.coalesceTimer) { clearTimeout(this.coalesceTimer); this.coalesceTimer = null; }
    if (this.fallbackTimer) { clearTimeout(this.fallbackTimer); this.fallbackTimer = null; }
    this.explicitJobs.clear();
    this.speculativeJobs.clear();
    this.readyExplicitIds.clear();
    this.lastSpecBadge = "";
    this.onStatusChange();
  }

  dispose(): void {
    this.disposed = true;
    this.unsubNotif?.();
    this.unsubExit?.();
    this.unsubNotif = null;
    this.unsubExit = null;
    this.resetPendingState();
  }
}
