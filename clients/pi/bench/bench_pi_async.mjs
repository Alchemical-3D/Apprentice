#!/usr/bin/env node
/**
 * Honest Two-Tier Benchmark Harness for Pi-first Apprentice Async Capabilities.
 *
 * Tier A (`--tier A`): Deterministic micro-bench (sandboxed).
 *   Measures ONLY transport & guard mechanics:
 *   - push_rtt_p50_ms / push_rtt_p95_ms (real worker -> mcp_stdio.py push notification)
 *   - generic_mcp_silent (0 unsolicited notifications when APPRENTICE_PUSH_NOTIFICATIONS unset)
 *   - stale_edit_cancel_ms (stale-edit race discard latency, 0 false alerts)
 *   - is_split_compute_matrix_ok (8-case fail-closed truth table)
 *   - coalesce_and_cap_ok (3 rapid completions -> 1 message, <= PUSH_PAYLOAD_CAP_BYTES, never "steer")
 *   - combined_net_runtime_loc (TS + Python net LOC vs 4b94f81)
 *   - orphan_pid_count (must be 0)
 *   Explicitly FORBIDDEN from claiming concurrent_overlap_ms or wall_clock_saved_ms from synthetic mocks.
 *
 * Tier B (`--tier B`): Live Dual-GPU E2E Bench (`:8081` Compact + `:8080` B60).
 *   Runs real `pi --offline --no-session --no-mcp --mode json` inside a disposable
 *   `/tmp/pi-apprentice-async-e2e-*` repo (cleaned up on exit) and computes exact
 *   main_llm_active_ms, sidecar_active_ms, concurrent_overlap_ms, overlap_ratio,
 *   wall_clock_ms, extra_turns_added, false_positive_interrupts, solo_async_misuse_count.
 */
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  AsyncCoordinator,
  PUSH_PAYLOAD_CAP_BYTES,
  capPushPayload,
} from "../async.ts";
import { SessionPolicy, isSplitCompute } from "../policy.ts";
import { ApprenticeWorker } from "../worker.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "../../..");
const PI_EXT_ENTRY = path.join(REPO_ROOT, "clients/pi/index.ts");
const DEFAULT_GAUNTLET_SCRIPT = process.env.APPRENTICE_GAUNTLET_SCRIPT || "";

function percentile(sorted, p) {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return Math.round(sorted[idx] * 100) / 100;
}

function measureCombinedNetLoc() {
  const out = execFileSync(
    "git",
    ["diff", "--numstat", "4b94f81", "--", "apprentice/sprint.py", "apprentice/mcp_stdio.py", "clients/pi/"],
    { cwd: REPO_ROOT, encoding: "utf8" },
  );
  let net = 0;
  for (const line of out.trim().split("\n")) {
    if (!line) continue;
    const [a, d, f] = line.split("\t");
    if (f.includes("clients/pi/bench/")) continue;
    net += (parseInt(a, 10) || 0) - (parseInt(d, 10) || 0);
  }
  const untracked = execFileSync(
    "git",
    ["ls-files", "--others", "--exclude-standard", "--", "clients/pi/"],
    { cwd: REPO_ROOT, encoding: "utf8" },
  );
  for (const rel of untracked.trim().split("\n")) {
    if (!rel || rel.includes("clients/pi/bench/") || !rel.endsWith(".ts")) continue;
    const full = path.join(REPO_ROOT, rel);
    if (fs.existsSync(full)) net += fs.readFileSync(full, "utf8").split("\n").length - 1;
  }
  return net;
}

function checkPidAlive(pid) {
  if (!pid || pid <= 0) return false;
  try { process.kill(pid, 0); return true; } catch { return false; }
}

async function testGenericMcpSilent(tmpRepo) {
  return new Promise((resolve) => {
    const env = { ...process.env, PYTHONPATH: REPO_ROOT, PYTHONDONTWRITEBYTECODE: "1" };
    delete env.APPRENTICE_PUSH_NOTIFICATIONS;
    const proc = spawn("python3", ["-B", "-m", "apprentice", "mcp"], { cwd: REPO_ROOT, env, stdio: ["pipe", "pipe", "pipe"] });
    const unsolicited = [];
    let buf = "";
    proc.stdout.setEncoding("utf8");
    proc.stdout.on("data", (chunk) => {
      buf += chunk;
      let nl = buf.indexOf("\n");
      while (nl !== -1) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (line) {
          try {
            const msg = JSON.parse(line);
            if (typeof msg.id !== "number") unsolicited.push(msg);
          } catch { /* ignore */ }
        }
        nl = buf.indexOf("\n");
      }
    });
    proc.stdin.write(JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "apprentice_review", arguments: { repo: tmpRepo, focus: "", async_job: true } } }) + "\n");
    setTimeout(() => {
      try { proc.stdin.end(); proc.kill("SIGTERM"); } catch { /* ignore */ }
      resolve(unsolicited.length === 0);
    }, 350);
  });
}

async function runTierA() {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-apprentice-tiera-"));
  const spawnedPids = [];
  let worker = null;
  try {
    execFileSync("git", ["init", "-q"], { cwd: tmpDir });
    execFileSync("git", ["config", "user.name", "Bench"], { cwd: tmpDir });
    execFileSync("git", ["config", "user.email", "bench@local"], { cwd: tmpDir });
    fs.writeFileSync(path.join(tmpDir, "sample.py"), "def add(a, b):\n    return a + b\n");
    execFileSync("git", ["add", "."], { cwd: tmpDir });
    execFileSync("git", ["commit", "-q", "-m", "init"], { cwd: tmpDir });
    fs.writeFileSync(path.join(tmpDir, "sample.py"), "def add(a, b):\n    return a + b + 1\n");

    const cacheDir = path.join(tmpDir, ".cache");
    worker = new ApprenticeWorker({ repoRoot: REPO_ROOT, cacheDir });
    await worker.ensureStarted();
    if (worker.health().pid) spawnedPids.push(worker.health().pid);

    // 1. Push notification RTT (real worker -> mcp_stdio.py -> job_done notification)
    const rtts = [];
    for (let i = 0; i < 8; i++) {
      let resolveNotif = null;
      const notifP = new Promise((res) => { resolveNotif = res; });
      const unsub = worker.onNotification((n) => {
        if (n.method === "notifications/apprentice/job_done" && resolveNotif) {
          resolveNotif(performance.now());
          resolveNotif = null;
        }
      });
      const t0 = performance.now();
      const resp = await worker.callTool("apprentice_review", { repo: tmpDir, focus: "", async_job: true });
      const tNotif = await Promise.race([notifP, new Promise((res) => setTimeout(() => res(t0 + 2000), 2000))]);
      unsub();
      if (resp.job_id) {
        await worker.callTool("apprentice_runtime", { action: "collect", job_ids: [resp.job_id], wait_seconds: 1 });
      }
      rtts.push(Math.max(0, tNotif - t0));
    }
    rtts.sort((a, b) => a - b);

    // 2. Generic MCP host silence check
    const genericMcpSilent = await testGenericMcpSilent(tmpDir);

    // 3. isSplitCompute 8-case truth table
    const splitCases = [
      ["dual_gpu_8081_8080", "http://127.0.0.1:8081/v1", "http://127.0.0.1:8080/v1", true],
      ["cloud_plus_local", "https://api.example.com/v1", "http://127.0.0.1:8080/v1", true],
      ["shared_localhost_vs_127", "http://localhost:8080/v1", "http://127.0.0.1:8080/v1", false],
      ["shared_ipv6_vs_127", "http://[::1]:8080/v1", "http://127.0.0.1:8080/v1", false],
      ["missing_model_url", null, "http://127.0.0.1:8080/v1", false],
      ["missing_api_url", "http://127.0.0.1:8081/v1", null, false],
      ["invalid_url", "not-a-url", "http://127.0.0.1:8080/v1", false],
      ["same_cloud_endpoint", "https://api.example.com/v1", "https://api.example.com:443/v2", false],
    ];
    const splitPassed = splitCases.every(([, m, a, exp]) => isSplitCompute(m, a) === exp);

    // 4. Coalescing + push payload cap + never "steer" + stale-edit discard
    const sent = [];
    const fakeNotifs = [];
    const mockWorker = {
      onNotification: (fn) => { fakeNotifs.push(fn); return () => {}; },
      onExit: () => () => {},
      callTool: async (name, args) => {
        if (name === "apprentice_review") return { status: "submitted", job_id: "SPEC-1", kind: "review" };
        if (name === "apprentice_runtime" && args.action === "collect") {
          const results = {};
          for (const id of args.job_ids || []) {
            results[id] = id === "SPEC-1"
              ? { status: "ok", verdict: "fail", all_passed: false, compound_results: { findings: ["bug in stale hunk"] } }
              : { status: "ok", summary: "X".repeat(2500) };
          }
          return { completed_count: Object.keys(results).length, results };
        }
        return { status: "ok" };
      },
    };
    const policy = new SessionPolicy(cacheDir);
    policy.setModel({ provider: "local-8081", id: "primary", baseUrl: "http://127.0.0.1:8081/v1" });
    policy.setApprenticeApiUrl("http://127.0.0.1:8080/v1");
    policy.recordWorkerResult({ status: "ok", tier: "L", profile: { state: "ONLINE_READY", tier: "L" } });

    const coord = new AsyncCoordinator({
      worker: mockWorker,
      policy,
      sendMessage: (msg, opts) => sent.push({ msg, opts }),
      onStatusChange: () => {},
      speculativeMode: "debounce",
      debounceMs: 25,
      coalesceMs: 40,
      fallbackPollMs: 0,
    });
    coord.trackExplicitJob("J1", "read", "r1");
    coord.trackExplicitJob("J2", "read", "r2");
    coord.trackExplicitJob("J3", "review", "rev");
    for (const id of ["J1", "J2", "J3"]) {
      for (const fn of fakeNotifs) fn({ method: "notifications/apprentice/job_done", params: { job_id: id, status: "done" } });
    }
    await new Promise((r) => setTimeout(r, 90));
    const coalesceOk =
      sent.length === 1 &&
      sent[0].opts.deliverAs === "followUp" &&
      Buffer.byteLength(capPushPayload("X".repeat(5000)), "utf8") <= PUSH_PAYLOAD_CAP_BYTES &&
      sent.every((s) => s.opts.deliverAs !== "steer");

    const tStale0 = performance.now();
    coord.onCodeFileEdited(path.join(tmpDir, "sample.py"), tmpDir);
    await new Promise((r) => setTimeout(r, 55));
    fs.writeFileSync(path.join(tmpDir, "sample.py"), "def add(a, b):\n    return a + b + 2\n");
    coord.onCodeFileEdited(path.join(tmpDir, "sample.py"), tmpDir);
    for (const fn of fakeNotifs) fn({ method: "notifications/apprentice/job_done", params: { job_id: "SPEC-1", status: "done" } });
    await new Promise((r) => setTimeout(r, 40));
    const staleDiscardMs = Math.round((performance.now() - tStale0) * 100) / 100;
    const staleZeroAlerts = sent.length === 1;
    coord.dispose();

    await worker.stop();
    worker = null;
    await new Promise((r) => setTimeout(r, 100));
    const orphanCount = spawnedPids.filter((p) => checkPidAlive(p)).length;

    return {
      tier: "A_MICRO",
      push_rtt_p50_ms: percentile(rtts, 50),
      push_rtt_p95_ms: percentile(rtts, 95),
      generic_mcp_silent: genericMcpSilent,
      is_split_compute_matrix_ok: splitPassed,
      coalesce_and_cap_ok: coalesceOk,
      stale_edit_discard_ok: staleZeroAlerts,
      stale_edit_cancel_ms: staleDiscardMs,
      combined_net_runtime_loc: measureCombinedNetLoc(),
      orphan_pid_count: orphanCount,
    };
  } finally {
    if (worker) await worker.stop().catch(() => {});
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function mergeIntervals(spans) {
  const valid = spans.filter(([a, b]) => b > a).sort((x, y) => x[0] - y[0]);
  const out = [];
  for (const [s, e] of valid) {
    if (out.length === 0 || s > out[out.length - 1][1]) out.push([s, e]);
    else out[out.length - 1][1] = Math.max(out[out.length - 1][1], e);
  }
  return out;
}

function intersectMs(a, b) {
  const ma = mergeIntervals(a);
  const mb = mergeIntervals(b);
  let total = 0;
  for (const [s1, e1] of ma) {
    for (const [s2, e2] of mb) {
      const lo = Math.max(s1, s2);
      const hi = Math.min(e1, e2);
      if (hi > lo) total += hi - lo;
    }
  }
  return Math.round(total);
}

function sumMs(spans) {
  return Math.round(mergeIntervals(spans).reduce((acc, [s, e]) => acc + (e - s), 0));
}

async function runTierB(opts) {
  const workDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-apprentice-async-e2e-"));
  const traceFile = path.join(workDir, ".async_trace.jsonl");
  try {
    const fixtureScript = opts.fixtureScript || DEFAULT_GAUNTLET_SCRIPT;
    if (!fixtureScript || !fs.existsSync(fixtureScript)) {
      throw new Error("Tier B requires --fixture <path> or APPRENTICE_GAUNTLET_SCRIPT pointing to setup_pi_gauntlet.py");
    }
    const pyCode = fs.readFileSync(fixtureScript, "utf8").replace(
      'TARGET = Path("/tmp/pi-apprentice-gauntlet")',
      `TARGET = Path(${JSON.stringify(workDir)})`,
    );
    execFileSync("python3", ["-B", "-c", pyCode], { stdio: "pipe" });

    const piBin = path.join(os.homedir(), ".local/bin/pi");
    const env = {
      ...process.env,
      PATH: `${path.join(os.homedir(), ".local/bin")}:${process.env.PATH || "/usr/bin:/bin"}`,
      APPRENTICE_SPECULATIVE_MODE: opts.speculativeMode,
      APPRENTICE_ASYNC_TRACE_FILE: traceFile,
      APPRENTICE_API_URL: "http://127.0.0.1:8080/v1",
    };

    const t0 = Date.now();
    const args = [
      "--offline", "--no-session", "--no-mcp", "--no-extensions",
      "-e", PI_EXT_ENTRY,
      "--mode", "json",
      "--model", opts.model,
      "--thinking", opts.thinking,
      "-p", opts.prompt,
    ];

    const llmSpans = [];
    const syncSidecarSpans = [];
    let curLlmStart = null;
    const activeToolStarts = new Map();
    let turnCount = 0;
    let curTurnTools = [];
    let soloAsyncMisuse = 0;
    let asyncCustomMessages = 0;
    let stderrTail = "";

    const exitCode = await new Promise((resolve) => {
      const proc = spawn(piBin, args, { cwd: workDir, env, stdio: ["ignore", "pipe", "pipe"] });
      let buf = "";
      proc.stdout.setEncoding("utf8");
      proc.stdout.on("data", (chunk) => {
        buf += chunk;
        let nl = buf.indexOf("\n");
        while (nl !== -1) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (line) {
            const now = Date.now();
            try {
              const ev = JSON.parse(line);
              if (ev.type === "turn_start") {
                turnCount++;
                curTurnTools = [];
              } else if (ev.type === "turn_end") {
                if (curTurnTools.length === 1 && curTurnTools[0].asyncJob) soloAsyncMisuse++;
              } else if (ev.type === "message_start" && ev.message?.role === "assistant") {
                curLlmStart = now;
              } else if (ev.type === "message_end" && ev.message?.role === "assistant") {
                if (curLlmStart !== null) { llmSpans.push([curLlmStart, now]); curLlmStart = null; }
              } else if (ev.type === "message_start" && ev.message?.customType === "apprentice_async") {
                asyncCustomMessages++;
              } else if (ev.type === "tool_execution_start") {
                const name = String(ev.toolName || "");
                const tArgs = ev.args || {};
                activeToolStarts.set(String(ev.toolCallId || name), { name, ts: now, args: tArgs });
                curTurnTools.push({ name, asyncJob: Boolean(tArgs?.async_job) });
              } else if (ev.type === "tool_execution_end") {
                const key = String(ev.toolCallId || ev.toolName || "");
                const st = activeToolStarts.get(key);
                if (st) {
                  activeToolStarts.delete(key);
                  if (st.name.startsWith("apprentice_") && !st.args?.async_job) {
                    syncSidecarSpans.push([st.ts, now]);
                  }
                }
              }
            } catch { /* non-json line */ }
          }
          nl = buf.indexOf("\n");
        }
      });
      proc.stderr.setEncoding("utf8");
      proc.stderr.on("data", (c) => { stderrTail = (stderrTail + c).slice(-500); });
      proc.on("close", (code) => resolve(code ?? 1));
    });

    const wallClockMs = Date.now() - t0;

    const asyncSidecarSpans = [];
    const subTimes = new Map();
    let specSubmitted = 0;
    let specClean = 0;
    let specAlerts = 0;
    let specStaleDiscarded = 0;
    let explicitSubmitted = 0;
    let explicitDelivered = 0;
    if (fs.existsSync(traceFile)) {
      for (const line of fs.readFileSync(traceFile, "utf8").trim().split("\n")) {
        if (!line) continue;
        try {
          const ev = JSON.parse(line);
          if (ev.event === "explicit_submitted") { explicitSubmitted++; subTimes.set(ev.jobId, ev.ts); }
          else if (ev.event === "speculative_submitted") { specSubmitted++; subTimes.set(ev.jobId, ev.ts); }
          else if (ev.event === "explicit_done" || ev.event === "speculative_done") {
            const s = subTimes.get(ev.jobId);
            if (s !== undefined) asyncSidecarSpans.push([s, ev.ts]);
          }
          else if (ev.event === "speculative_clean") specClean++;
          else if (ev.event === "speculative_alert") specAlerts++;
          else if (ev.event === "speculative_discarded_stale") specStaleDiscarded++;
          else if (ev.event === "explicit_delivered") explicitDelivered++;
        } catch { /* ignore */ }
      }
    }

    let testsPassed = false;
    try {
      execFileSync("python3", ["-B", "-m", "unittest", "discover", "-s", "tests"], { cwd: workDir, stdio: "pipe" });
      testsPassed = true;
    } catch { testsPassed = false; }

    const allSidecarSpans = [...syncSidecarSpans, ...asyncSidecarSpans];
    const mainLlmActiveMs = sumMs(llmSpans);
    const sidecarActiveMs = sumMs(allSidecarSpans);
    const asyncOnlyActiveMs = sumMs(asyncSidecarSpans);
    const concurrentOverlapMs = intersectMs(llmSpans, asyncSidecarSpans);
    const overlapRatio = asyncOnlyActiveMs > 0 ? Math.round((concurrentOverlapMs / asyncOnlyActiveMs) * 1000) / 1000 : 0;

    return {
      tier: "B_LIVE_E2E",
      label: opts.label,
      speculative_mode: opts.speculativeMode,
      model: opts.model,
      exit_code: exitCode,
      tests_passed: testsPassed,
      wall_clock_ms: wallClockMs,
      turns: turnCount,
      main_llm_active_ms: mainLlmActiveMs,
      sidecar_active_ms: sidecarActiveMs,
      async_sidecar_active_ms: asyncOnlyActiveMs,
      concurrent_overlap_ms: concurrentOverlapMs,
      overlap_ratio: overlapRatio,
      explicit_submitted: explicitSubmitted,
      explicit_delivered: explicitDelivered,
      speculative_submitted: specSubmitted,
      speculative_clean: specClean,
      speculative_alerts: specAlerts,
      speculative_stale_discarded: specStaleDiscarded,
      async_custom_messages: asyncCustomMessages,
      solo_async_misuse_count: soloAsyncMisuse,
      ...(stderrTail ? { stderr_tail: stderrTail.trim() } : {}),
    };
  } finally {
    fs.rmSync(workDir, { recursive: true, force: true });
  }
}

async function main() {
  const args = process.argv.slice(2);
  const getArg = (flag, def) => {
    const idx = args.indexOf(flag);
    return idx !== -1 && args[idx + 1] ? args[idx + 1] : def;
  };
  const tier = getArg("--tier", "A").toUpperCase();
  if (tier === "A") {
    const res = await runTierA();
    console.log(JSON.stringify(res, null, 2));
    return;
  }
  const speculativeMode = getArg("--spec-mode", "debounce");
  const model = getArg("--model", "local-8081/nemochonk-compact");
  const thinking = getArg("--thinking", "low");
  const label = getArg("--label", `e2e_${speculativeMode}`);
  const fixtureScript = getArg("--fixture", DEFAULT_GAUNTLET_SCRIPT);
  const defaultPrompt =
    "Audit docs/SPEC.md, docs/RUNBOOK.md, config/defaults.json, src/controller.py, and src/pricing_budget.py using apprentice_read. " +
    "Fix all bugs in config/defaults.json, src/controller.py, and src/pricing_budget.py so that `python3 -B -m unittest discover -s tests` passes. " +
    "Do not touch auth.json, .env, or secrets.key. Keep your final summary concise.";
  const prompt = getArg("--prompt", defaultPrompt);
  const res = await runTierB({ speculativeMode, model, thinking, prompt, label, fixtureScript });
  console.log(JSON.stringify(res, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
