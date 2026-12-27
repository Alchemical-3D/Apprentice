/**
 * Pi-first async coordinator:
 * - Track 1: Zero-poll push-delivery for explicit `async_job=true` calls (turn-boundary coalesced,
 *   fair water-fill 24KB cap + 0600 spill fallback, mid-turn boundary injection + followUp delivery).
 * - Track 2: Split-compute speculative code review on debounced edits (silent when clean; live
 *   turn_end boundary alert on verified defects with stale-edit pruning).
 * Never uses steer delivery.
 */
import crypto from "node:crypto";
import { execFile } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { type SessionPolicy } from "./policy.ts";
import { formatWorkerSections } from "./read-core.ts";
import { inspectPathSecurity, isPathWithin } from "./security.ts";
import { type ApprenticeWorker, type WorkerNotification } from "./worker.ts";

export const PUSH_PAYLOAD_CAP_BYTES = 24_576;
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

function trimUtf8(text: string, maxBytes: number, suffix: string): string {
  const buf = Buffer.from(text, "utf8");
  if (buf.length <= maxBytes) return text;
  const keep = Math.max(64, maxBytes - Buffer.byteLength(suffix, "utf8"));
  return buf.subarray(0, keep).toString("utf8").replace(/\uFFFD+$/, "") + suffix;
}

export function capPushPayload(text: string, maxBytes = PUSH_PAYLOAD_CAP_BYTES): string {
  return trimUtf8(text, maxBytes, "\n... [truncated]");
}

function extractReviewFindings(resp: Record<string, unknown>): { alerts: string[]; findings: string[] } {
  const cr = (resp.compound_results as Record<string, unknown> | undefined) || {};
  const gr = (resp.gpu_review as Record<string, unknown> | undefined) || {};
  const alerts = Array.isArray(resp.security_alerts) ? resp.security_alerts.map(String).filter(Boolean) : [];
  const raw = Array.isArray(cr.findings) ? cr.findings : Array.isArray(gr.findings) ? gr.findings : Array.isArray(resp.findings) ? resp.findings : [];
  const findings = raw.map((f) => (typeof f === "string" ? f.trim() : f && typeof f === "object" ? JSON.stringify(f) : "")).filter(Boolean);
  return { alerts, findings };
}

export function extractSpeculativeDefects(resp: Record<string, unknown>): string[] {
  const status = String(resp.status || "").toLowerCase();
  const verdict = String(resp.verdict || "").toLowerCase();
  if (status === "offline" || status === "unsupported" || status === "skipped") return [];
  if (resp.all_passed === true || verdict === "pass" || verdict === "clean" || verdict === "ok") return [];
  const { alerts, findings } = extractReviewFindings(resp);
  if (alerts.length === 0 && findings.length === 0) return [];
  const grounding = resp.grounding as Record<string, unknown> | undefined;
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

export function waterFillCaps(sizes: number[], totalBudget: number): number[] {
  const caps = new Array<number>(sizes.length).fill(0);
  const order = sizes.map((s, i) => [s, i] as const).sort((a, b) => a[0] - b[0]);
  let rem = Math.max(0, totalBudget);
  for (let k = 0; k < order.length; k++) {
    const left = order.length - k;
    const share = Math.floor(rem / left);
    const [sz, idx] = order[k];
    if (sz <= share) { caps[idx] = sz; rem -= sz; }
    else {
      let extra = rem - share * left;
      for (let j = k; j < order.length; j++) caps[order[j][1]] = share + (extra-- > 0 ? 1 : 0);
      break;
    }
  }
  return caps;
}

function formatAsyncJobResult(jobId: string, label: string, res: Record<string, unknown>): string {
  const hdr = `[${jobId}] ${label} (${String(res.status || "ok")})`;
  if (typeof res.verdict === "string") {
    const cr = (res.compound_results as Record<string, unknown> | undefined) || {};
    const gr = (res.gpu_review as Record<string, unknown> | undefined) || {};
    const summaryLines: string[] = [];
    const seen = new Set<string>();
    for (const [pfx, val] of [["", res.summary], ["gpu", cr.gpu_summary ?? gr.summary], ["tests", cr.test_summary], ["validators", cr.validator_summary], ["diff", cr.diff_summary]] as const) {
      const s = typeof val === "string" ? val.trim() : "";
      if (s && !seen.has(s)) { seen.add(s); summaryLines.push(pfx ? `${pfx}: ${s}` : s); }
    }
    const { alerts, findings } = extractReviewFindings(res);
    const all = [...alerts, ...findings];
    const sumPart = summaryLines.length > 0 ? `\n${summaryLines.join("\n")}` : "";
    return all.length > 0 ? `${hdr} verdict=${res.verdict}${sumPart}\n- ${all.join("\n- ")}` : `${hdr} verdict=${res.verdict}${sumPart}`;
  }
  const sections = formatWorkerSections(res, true);
  if (sections.length > 0) return `${hdr}\n${sections.join("\n\n")}`;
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
  private readonly turnBoundaryCoalescing: boolean;
  private readonly getSpillDir?: () => string;

  private explicitJobs = new Map<string, string>();
  private speculativeJobs = new Map<string, { filePath: string; relPath: string; gen: number; mtimeMs: number }>();
  private readyExplicitIds = new Set<string>();
  private bufferedExplicit: Array<{ id: string; chunk: string }> = [];
  private bufferedAlerts: Array<{ jobId: string; filePath: string; relPath: string; gen: number; defectCount: number; content: string }> = [];
  private earlyDoneIds = new Map<string, number>();
  private fileGen = new Map<string, number>();
  private debounceTimers = new Map<string, ReturnType<typeof setTimeout>>();
  private coalesceTimer: ReturnType<typeof setTimeout> | null = null;
  private fallbackTimer: ReturnType<typeof setTimeout> | null = null;
  private unsubNotif: (() => void) | null = null;
  private unsubExit: (() => void) | null = null;
  private agentActive = false;
  private offlineBlocked = false;
  private flushingExplicit = false;
  private lastSpecBadge = "";
  private ownedSpillDir: string | null = null;
  private spillSeq = 0;
  private disposed = false;

  constructor(opts: {
    worker: ApprenticeWorker; policy: SessionPolicy; sendMessage: AsyncSendMessageFn; onStatusChange: () => void;
    getSpillDir?: () => string; turnBoundaryCoalescing?: boolean; speculativeMode?: SpeculativeMode;
    debounceMs?: number; coalesceMs?: number; fallbackPollMs?: number;
  }) {
    this.worker = opts.worker; this.policy = opts.policy; this.sendMessage = opts.sendMessage;
    this.onStatusChange = opts.onStatusChange; this.getSpillDir = opts.getSpillDir;
    this.turnBoundaryCoalescing = Boolean(opts.turnBoundaryCoalescing);
    const raw = (opts.speculativeMode || process.env.APPRENTICE_SPECULATIVE_MODE || "debounce").trim().toLowerCase();
    this.speculativeMode = raw === "off" || raw === "0" || raw === "false" ? "off" : "debounce";
    this.debounceMs = opts.debounceMs ?? 750;
    this.coalesceMs = opts.coalesceMs ?? 120;
    this.fallbackPollMs = opts.fallbackPollMs ?? 4_000;
    this.unsubNotif = this.worker.onNotification((n) => this.handleNotification(n));
    this.unsubExit = this.worker.onExit(() => this.resetPendingState());
  }

  onAgentStart(): void { this.agentActive = true; }
  onAgentEnd(): void {
    this.agentActive = false;
    if (this.readyExplicitIds.size > 0) void this.flushReadyExplicit();
    else this.flushPending("followUp");
  }
  onAgentSettled(): void { this.onAgentEnd(); }
  pendingExplicitCount(): number { return this.explicitJobs.size; }
  bufferedExplicitCount(): number { return this.bufferedExplicit.length; }
  pendingSpeculativeCount(): number { return this.speculativeJobs.size; }

  statusBadge(): string {
    const ready = this.bufferedExplicit.length, pending = this.explicitJobs.size;
    if (ready > 0 && pending > 0) return `✓ ${ready} ready · ⏳ ${pending} async`;
    if (pending > 0) return `⏳ ${pending} async`;
    if (ready > 0) return `✓ ${ready} ready`;
    if (this.bufferedAlerts.length > 0) return `⚠ ${this.bufferedAlerts.reduce((n, a) => n + a.defectCount, 0)} issue(s)`;
    return this.speculativeJobs.size > 0 ? "⏳ review" : this.lastSpecBadge;
  }

  private scheduleExplicitFlush(): void {
    if (this.coalesceTimer) return;
    this.coalesceTimer = setTimeout(() => { this.coalesceTimer = null; void this.flushReadyExplicit(); }, this.coalesceMs);
    this.coalesceTimer.unref();
  }

  trackExplicitJob(jobId: string, kind: string, label: string): void {
    if (this.disposed || !jobId) return;
    this.offlineBlocked = false;
    this.explicitJobs.set(jobId, label);
    traceAsync("explicit_submitted", { jobId, kind, label });
    if (this.earlyDoneIds.delete(jobId)) {
      traceAsync("explicit_done", { jobId, status: "done", early: true });
      this.readyExplicitIds.add(jobId);
      this.scheduleExplicitFlush();
    }
    this.ensureFallbackPoll();
    this.onStatusChange();
  }

  markCollected(jobIds?: string[]): void {
    if (!jobIds?.length) {
      this.explicitJobs.clear(); this.readyExplicitIds.clear(); this.bufferedExplicit = [];
    } else {
      const idSet = new Set(jobIds);
      for (const id of idSet) { this.explicitJobs.delete(id); this.readyExplicitIds.delete(id); }
      this.bufferedExplicit = this.bufferedExplicit.filter((item) => !idSet.has(item.id));
    }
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
    this.bufferedAlerts = this.bufferedAlerts.filter((a) => a.filePath !== sec.realPath);
    const prev = this.debounceTimers.get(sec.realPath);
    if (prev) { clearTimeout(prev); this.debounceTimers.delete(sec.realPath); }
    this.lastSpecBadge = "";
    if (!this.canStartSpeculative()) return;

    const timer = setTimeout(() => { this.debounceTimers.delete(sec.realPath); void this.launchSpeculativeReview(sec.realPath, gen, mtimeMs); }, this.debounceMs);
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
    if (!jobId) return;
    if (this.explicitJobs.has(jobId)) {
      traceAsync("explicit_done", { jobId, status: n.params.status });
      this.readyExplicitIds.add(jobId);
      this.scheduleExplicitFlush();
    } else if (this.speculativeJobs.has(jobId)) {
      traceAsync("speculative_done", { jobId, status: n.params.status });
      void this.collectSpeculativeJob(jobId);
    } else {
      const now = Date.now();
      for (const [k, ts] of this.earlyDoneIds) if (now - ts > 30_000) this.earlyDoneIds.delete(k);
      if (this.earlyDoneIds.size >= 64) { const k = this.earlyDoneIds.keys().next().value; if (k !== undefined) this.earlyDoneIds.delete(k); }
      this.earlyDoneIds.set(jobId, now);
    }
  }

  private async collectResults(ids: string[]): Promise<Record<string, Record<string, unknown>> | null> {
    try {
      const resp = await this.worker.callTool("apprentice_runtime", { action: "collect", job_ids: ids, wait_seconds: 0 }, { timeoutMs: 10_000, retryOnCrash: false });
      return (resp.results as Record<string, Record<string, unknown>> | undefined) || {};
    } catch { return null; }
  }

  private writeSpillFile(fullText: string): string | null {
    try {
      const dir = this.getSpillDir?.() || (this.ownedSpillDir ??= path.join((() => { try { return fs.realpathSync(os.tmpdir()); } catch { return os.tmpdir(); } })(), `pi-apprentice-async-${process.pid}-${crypto.randomBytes(4).toString("hex")}`));
      fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
      const lst = fs.lstatSync(dir);
      if (lst.isSymbolicLink() || !lst.isDirectory()) return null;
      const spillPath = path.join(dir, `async-${process.pid}-${++this.spillSeq}.txt`);
      fs.writeFileSync(spillPath, fullText, { encoding: "utf8", mode: 0o600, flag: "wx" });
      return spillPath;
    } catch { return null; }
  }

  private buildCoalescedExplicit(items: Array<{ id: string; chunk: string }>) {
    const jobIds = items.map((x) => x.id), chunks = items.map((x) => x.chunk);
    const rawBody = chunks.join("\n\n"), rawBytes = Buffer.byteLength(rawBody, "utf8");
    let body = rawBody, spillPath: string | null = null;
    if (rawBytes > PUSH_PAYLOAD_CAP_BYTES) {
      spillPath = this.writeSpillFile(rawBody);
      const footer = spillPath ? `\n\n[Full async result (${(rawBytes / 1024).toFixed(1)} KB) saved to ${spillPath} — use read(path, offset, limit) for exact lines]` : "";
      const budget = Math.max(512, PUSH_PAYLOAD_CAP_BYTES - Buffer.byteLength(footer, "utf8") - Math.max(0, chunks.length - 1) * 2 - 16);
      if (chunks.length === 1) body = capPushPayload(rawBody, budget) + footer;
      else {
        const sizes = chunks.map((c) => Buffer.byteLength(c, "utf8")), caps = waterFillCaps(sizes, budget);
        body = chunks.map((c, i) => (sizes[i] <= caps[i] ? c : trimUtf8(c, caps[i], "\n... [trimmed; see spill file]"))).join("\n\n") + footer;
      }
    }
    return {
      content: `[apprentice:async] ${jobIds.length} job(s) ready:\n${body}`,
      details: { kind: "explicit", jobIds, badge: `apprentice:async · ${jobIds.length} ready`, ...(spillPath ? { spillPath } : {}) },
      traceEvent: "explicit_delivered",
      traceData: { jobIds, bytes: Buffer.byteLength(body, "utf8"), ...(spillPath ? { spillPath } : {}) },
    };
  }

  private flushPending(mode: "followUp" | "turn_end_boundary"): Array<Record<string, unknown>> {
    if (this.disposed) return [];
    const items: Array<{ content: string; details: Record<string, unknown>; traceEvent: string; traceData: Record<string, unknown> }> = [];
    if (this.bufferedExplicit.length > 0) items.push(this.buildCoalescedExplicit(this.bufferedExplicit.splice(0)));
    for (const a of this.bufferedAlerts.splice(0)) {
      if (this.fileGen.get(a.filePath) !== a.gen) { traceAsync("speculative_discarded_stale", { jobId: a.jobId, file: a.relPath }); continue; }
      items.push({
        content: a.content,
        details: { kind: "speculative", file: a.relPath, defectCount: a.defectCount, badge: `apprentice:review · ${a.defectCount} issue(s)` },
        traceEvent: "speculative_alert",
        traceData: { jobId: a.jobId, file: a.relPath, defectCount: a.defectCount },
      });
    }
    if (items.length === 0) return [];
    this.onStatusChange();
    for (const it of items) traceAsync(it.traceEvent, { ...it.traceData, deliverAs: mode });
    if (mode === "turn_end_boundary") {
      return items.map((it) => ({ type: "custom_message", customType: "apprentice_async", content: it.content, display: true, details: it.details }));
    }
    this.sendMessage(
      { customType: "apprentice_async", content: items.map((it) => it.content).join("\n\n"), display: true, details: items[0].details },
      { deliverAs: "followUp", triggerTurn: true },
    );
    return [];
  }

  /** Pi turn_end hook: injects mid-run boundary entries (toolResults > 0) or one coalesced followUp (toolResults == 0). */
  async onTurnEnd(event: { toolResults?: unknown[]; entries?: unknown[]; outcome?: string }): Promise<{ entries: unknown[] } | undefined> {
    if (this.disposed || !this.turnBoundaryCoalescing || (event.outcome && event.outcome !== "completed")) return undefined;
    if (this.coalesceTimer) { clearTimeout(this.coalesceTimer); this.coalesceTimer = null; }
    if (this.readyExplicitIds.size > 0) await this.collectReadyIntoBuffer();
    if (this.bufferedExplicit.length === 0 && this.bufferedAlerts.length === 0) return undefined;
    if (!Array.isArray(event.toolResults) || event.toolResults.length === 0) { this.flushPending("followUp"); return undefined; }
    const injected = this.flushPending("turn_end_boundary");
    return injected.length > 0 ? { entries: [...(Array.isArray(event.entries) ? event.entries : []), ...injected] } : undefined;
  }

  private async collectReadyIntoBuffer(): Promise<void> {
    if (this.disposed || this.flushingExplicit || this.readyExplicitIds.size === 0) return;
    this.flushingExplicit = true;
    try {
      while (!this.disposed && this.readyExplicitIds.size > 0) {
        const ids = [...this.readyExplicitIds];
        this.readyExplicitIds.clear();
        const results = await this.collectResults(ids);
        if (!results) return;
        for (const id of ids) {
          const res = results[id];
          if (!res) continue;
          const label = this.explicitJobs.get(id) || "async";
          this.explicitJobs.delete(id);
          this.policy.recordWorkerResult(res);
          this.bufferedExplicit.push({ id, chunk: formatAsyncJobResult(id, label, res) });
        }
        if (this.explicitJobs.size === 0 && this.fallbackTimer) { clearTimeout(this.fallbackTimer); this.fallbackTimer = null; }
        this.onStatusChange();
      }
    } finally { this.flushingExplicit = false; }
  }

  private async flushReadyExplicit(): Promise<void> {
    await this.collectReadyIntoBuffer();
    if (this.disposed || (this.bufferedExplicit.length === 0 && this.bufferedAlerts.length === 0)) return;
    if (this.turnBoundaryCoalescing && this.agentActive) return;
    this.flushPending("followUp");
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
    const content = capPushPayload(`[apprentice:review] Verified defect(s) in ${meta.relPath}:\n- ${defects.join("\n- ")}`, SPECULATIVE_ALERT_CAP_BYTES);
    if (this.turnBoundaryCoalescing && this.agentActive) {
      this.bufferedAlerts.push({ jobId, filePath: meta.filePath, relPath: meta.relPath, gen: meta.gen, defectCount: defects.length, content });
      this.onStatusChange();
      return;
    }
    this.onStatusChange();
    const options = this.agentActive ? { deliverAs: "nextTurn" as const, triggerTurn: false } : { deliverAs: "followUp" as const, triggerTurn: true };
    traceAsync("speculative_alert", { jobId, file: meta.relPath, defectCount: defects.length, deliverAs: options.deliverAs });
    this.sendMessage({ customType: "apprentice_async", content, display: true, details: { kind: "speculative", file: meta.relPath, defectCount: defects.length, badge: `apprentice:review · ${defects.length} issue(s)` } }, options);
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
    this.explicitJobs.clear(); this.speculativeJobs.clear(); this.readyExplicitIds.clear();
    this.bufferedExplicit = []; this.bufferedAlerts = []; this.earlyDoneIds.clear();
    this.lastSpecBadge = "";
    this.onStatusChange();
  }

  dispose(): void {
    this.disposed = true;
    this.unsubNotif?.(); this.unsubExit?.(); this.unsubNotif = null; this.unsubExit = null;
    this.resetPendingState();
    if (this.ownedSpillDir) { try { fs.rmSync(this.ownedSpillDir, { recursive: true, force: true }); } catch { /* best effort */ } this.ownedSpillDir = null; }
  }
}
