#!/usr/bin/env node
/**
 * Reproducible benchmark & E2E harness for Pi-native Apprentice (`clients/pi/`).
 *
 * Usage:
 *   node clients/pi/bench/bench_pi_apprentice.mjs [--iters 20] [--live-e2e] [--prewarm]
 *
 * Emits a single structured JSON report to stdout.
 */
import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { BashHookManager } from "../bash-hook.ts";
import { SessionPolicy } from "../policy.ts";
import { executeSmartRead } from "../read-core.ts";
import { checkPathSecurity } from "../security.ts";
import { ApprenticeWorker } from "../worker.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PI_DIR = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(PI_DIR, "../..");

function parseArgs(argv) {
  let iters = 20;
  let liveE2e = false;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--iters" && argv[i + 1]) iters = Math.max(3, Number(argv[++i]) || 20);
    else if (argv[i] === "--live-e2e") liveE2e = true;
  }
  return { iters, liveE2e };
}

function pct(values, p) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return Math.round(sorted[idx] * 1000) / 1000;
}

function stats(values) {
  return {
    n: values.length,
    p50_ms: pct(values, 50),
    p95_ms: pct(values, 95),
    min_ms: pct(values, 0),
    max_ms: pct(values, 100),
  };
}

function countClientsPiLoc() {
  let lines = 0;
  const files = [];
  for (const name of fs.readdirSync(PI_DIR).sort()) {
    if (!name.endsWith(".ts")) continue;
    const content = fs.readFileSync(path.join(PI_DIR, name), "utf8");
    const count = content.split("\n").length;
    lines += count;
    files.push({ file: name, lines: count, bytes: Buffer.byteLength(content, "utf8") });
  }
  return { total_loc: lines, files };
}

function estimatePromptOverheadTokens() {
  // Measure exact promptSnippet + promptGuidelines strings contributed by clients/pi/tools.ts
  const src = fs.readFileSync(path.join(PI_DIR, "tools.ts"), "utf8");
  const snippets = [...src.matchAll(/promptSnippet:\s*"([^"]+)"/g)].map((m) => m[1]);
  const guides = [...src.matchAll(/promptGuidelines:\s*\[([^\]]+)\]/g)].map((m) => m[1]);
  const combined = [...snippets, ...guides].join(" ");
  return {
    prompt_chars: combined.length,
    est_tokens: Math.ceil(combined.length / 4),
  };
}

function countOrphanServePids(cacheDir) {
  try {
    const out = execFileSync("ps", ["-eo", "pid,args"], { encoding: "utf8" });
    let count = 0;
    for (const line of out.split("\n")) {
      if (!line.includes("apprentice") || (!line.includes(" mcp") && !line.includes(" serve"))) continue;
      // Only count workers scoped to this benchmark's cache dir (via /proc/<pid>/environ)
      const m = line.trim().match(/^(\d+)\s+/);
      if (!m) continue;
      const pid = Number(m[1]);
      try {
        const envRaw = fs.readFileSync(`/proc/${pid}/environ`, "utf8");
        if (envRaw.includes(`APPRENTICE_CACHE_DIR=${cacheDir}`)) count++;
      } catch {
        // Process already exited or unreadable
      }
    }
    return count;
  } catch {
    return -1;
  }
}

function createFixtureRepo(baseDir) {
  const ws = path.join(baseDir, "fixture-repo");
  fs.mkdirSync(ws, { recursive: true });

  // <4KB small Python file (~420B)
  const smallPy = [
    "\"\"\"Small utility module.\"\"\"",
    "def compute_checksum(values: list[int]) -> int:",
    "    total = 0",
    "    for idx, v in enumerate(values, 1):",
    "        total += idx * v",
    "    return total",
    "",
    "def format_tag(name: str, ver: int = 1) -> str:",
    "    return f'{name}-v{ver}'",
    "",
  ].join("\n");
  fs.writeFileSync(path.join(ws, "small.py"), smallPy, "utf8");

  // >=4KB Python file (~24KB) with realistic distinct classes & functions
  const subsystems = [
    "Router", "Scheduler", "CacheStore", "QuotaTracker", "PolicyEngine",
    "ChunkPlanner", "WireBudget", "AuditLogger", "HealthMonitor", "StreamCodec",
  ];
  const actions = [
    "validate", "resolve", "dispatch", "serialize", "compact",
    "verify", "flush", "checkpoint", "recover", "summarize",
  ];
  const bigPyLines = ["\"\"\"Large service module for benchmark.\"\"\"", ""];
  for (const sub of subsystems) {
    bigPyLines.push(`class ${sub}:`, `    \"\"\"Handles ${sub.toLowerCase()} operations.\"\"\"`, "");
    for (let a = 0; a < actions.length; a++) {
      const act = actions[a];
      bigPyLines.push(
        `    def ${act}_${sub.toLowerCase()}(self, payload: dict[str, int], limit: int = ${a + 1}) -> int:`,
        `        \"\"\"Execute ${act} for ${sub}.\"\"\"`,
        `        total = payload.get("count", 0) * limit`,
        `        if total < 0:`,
        `            raise ValueError("negative total")`,
        `        return total + ${a}`,
        "",
      );
    }
  }
  const bigPyText = bigPyLines.join("\n");
  fs.writeFileSync(path.join(ws, "big_service.py"), bigPyText, "utf8");

  // >=4KB Markdown/doc file (~18KB)
  const docLines = ["# Service Runbook", ""];
  for (let i = 0; i < 120; i++) {
    docLines.push(
      `## Section ${i}: Subsystem ${i}`,
      `Configuration defaults for subsystem ${i}: timeout_ms=${1000 + i}, retries=3, mode=strict.`,
      `Operational checklist item ${i}: verify loopback health and isolated cache path before deployment.`,
      "",
    );
  }
  const docText = docLines.join("\n");
  fs.writeFileSync(path.join(ws, "RUNBOOK.md"), docText, "utf8");

  // Secret fixtures
  fs.writeFileSync(path.join(ws, ".env"), "API_KEY=supersecretvalue12345\n", "utf8");
  fs.writeFileSync(path.join(ws, "auth.json"), "{\"token\":\"supersecret\"}\n", "utf8");
  fs.symlinkSync(path.join(ws, ".env"), path.join(ws, "sneaky_link.txt"));

  // Synthetic 16KB + 250KB bash logs with buried failures
  const mkLog = (nLines, failAt) => {
    const lines = [];
    for (let i = 0; i < nLines; i++) {
      if (i === failAt) {
        lines.push("FAILED tests/test_engine.py::test_latency_gate - AssertionError: p95 142ms > 20ms");
        lines.push("E       AssertionError: p95 142ms > 20ms");
      } else {
        lines.push(`[2026-12-21T20:00:00Z] INFO runner.worker[${i % 8}] ok step=${i} checksum=0x${(i * 2654435761 >>> 0).toString(16)}`);
      }
    }
    return lines.join("\n") + "\n";
  };
  const log16k = mkLog(220, 40);
  const log250k = mkLog(3200, 120);
  const log250kPath = path.join(baseDir, "synthetic_250k.log");
  fs.writeFileSync(log250kPath, log250k, "utf8");

  return {
    ws,
    smallBytes: Buffer.byteLength(smallPy, "utf8"),
    bigPyBytes: Buffer.byteLength(bigPyText, "utf8"),
    docBytes: Buffer.byteLength(docText, "utf8"),
    log16k,
    log16kBytes: Buffer.byteLength(log16k, "utf8"),
    log250kPath,
    log250kBytes: Buffer.byteLength(log250k, "utf8"),
  };
}

function runLiveE2e(cacheDir) {
  const e2eDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-apprentice-e2e-"));
  const repoDir = path.join(e2eDir, "repo");
  fs.mkdirSync(repoDir, { recursive: true });
  try {
    execFileSync("git", ["init", "-q"], { cwd: repoDir });
    execFileSync("git", ["config", "user.email", "bench@local.invalid"], { cwd: repoDir });
    execFileSync("git", ["config", "user.name", "Bench"], { cwd: repoDir });

    fs.writeFileSync(
      path.join(repoDir, "small.py"),
      "def greet(name: str) -> str:\n    return f'hello {name}'\n",
      "utf8",
    );
    const bigLines = [
      "\"\"\"E2E target module.\"\"\"",
      "def target_calc(a: int, b: int) -> int:",
      "    return a + b",
      "",
    ];
    for (let i = 0; i < 160; i++) {
      bigLines.push(`def helper_${i}(x: int) -> int:\n    return x + ${i}\n`);
    }
    fs.writeFileSync(path.join(repoDir, "big_mod.py"), bigLines.join("\n"), "utf8");
    fs.writeFileSync(
      path.join(repoDir, "test_mod.py"),
      "from big_mod import target_calc\n\ndef test_calc():\n    assert target_calc(2, 3) == 6\n",
      "utf8",
    );
    execFileSync("git", ["add", "small.py", "big_mod.py", "test_mod.py"], { cwd: repoDir });
    execFileSync("git", ["commit", "-q", "-m", "init"], { cwd: repoDir });

    const piBin = path.join(os.homedir(), ".local", "bin", "pi");
    const extPath = path.join(PI_DIR, "index.ts");
    const prompt = [
      "Perform these exact steps using tools and finish concisely:",
      "1) Call read on small.py.",
      "2) Call read on big_mod.py.",
      "3) Run bash: python3 -c \"print('\\n'.join([f'INFO line {i} padding-text-0123456789' for i in range(180)] + ['ERROR: synthetic failure marker']))\"",
      "4) Edit big_mod.py so target_calc returns a * b (instead of a + b) using the edit tool.",
      "5) Call apprentice_review with focus='tests:test_mod.py'.",
      "Reply with 'E2E_DONE' after all 5 steps succeed.",
    ].join("\n");

    const t0 = performance.now();
    const res = spawnSync(
      piBin,
      [
        "--offline",
        "--no-session",
        "--no-mcp",
        "--no-extensions",
        "-e",
        extPath,
        "--mode",
        "json",
        "--thinking",
        "off",
        "-p",
        prompt,
      ],
      {
        cwd: repoDir,
        env: {
          ...process.env,
          APPRENTICE_CACHE_DIR: cacheDir,
          APPRENTICE_REPO_ROOT: REPO_ROOT,
        },
        encoding: "utf8",
        timeout: 120_000,
      },
    );
    const elapsedMs = Math.round((performance.now() - t0) * 10) / 10;

    const events = [];
    for (const line of (res.stdout || "").split("\n")) {
      const s = line.trim();
      if (!s.startsWith("{")) continue;
      try {
        events.push(JSON.parse(s));
      } catch {
        // ignore non-json lines
      }
    }

    const toolEnds = events.filter((e) => e.type === "tool_execution_end");
    const toolsCalled = toolEnds.map((e) => e.toolName);
    const readResults = toolEnds.filter((e) => e.toolName === "read");
    const bashResults = toolEnds.filter((e) => e.toolName === "bash");
    const reviewResults = toolEnds.filter((e) => e.toolName === "apprentice_review");
    const editResults = toolEnds.filter((e) => e.toolName === "edit");

    const readText = readResults.map((e) => JSON.stringify(e.result || "")).join("\n");
    const bashText = bashResults.map((e) => JSON.stringify(e.result || "")).join("\n");
    const editedContent = fs.readFileSync(path.join(repoDir, "big_mod.py"), "utf8");

    return {
      ok:
        res.status === 0 &&
        readResults.length >= 2 &&
        readText.includes("apprentice:outline") &&
        bashText.includes("apprentice:sieve") &&
        reviewResults.length >= 1 &&
        editResults.length >= 1 &&
        editedContent.includes("return a * b"),
      exit_code: res.status,
      elapsed_ms: elapsedMs,
      tools_called: toolsCalled,
      big_read_used_apprentice: readText.includes("apprentice:outline"),
      bash_output_sieved: bashText.includes("apprentice:sieve"),
      review_called: reviewResults.length >= 1,
      edit_applied: editedContent.includes("return a * b"),
      stderr_tail: (res.stderr || "").trim().slice(-400),
    };
  } finally {
    fs.rmSync(e2eDir, { recursive: true, force: true });
  }
}

async function main() {
  const { iters, liveE2e } = parseArgs(process.argv.slice(2));
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "pi-apprentice-bench-"));
  const cacheDir = path.join(tmpRoot, "cache");
  const fx = createFixtureRepo(tmpRoot);

  const worker = new ApprenticeWorker({
    repoRoot: REPO_ROOT,
    pythonBin: process.env.APPRENTICE_PYTHON || "python3",
    cacheDir,
  });
  const policy = new SessionPolicy(cacheDir);
  policy.setModel({
    provider: "local-8080",
    id: "bench-local",
    baseUrl: "http://127.0.0.1:8080/v1",
    reasoning: true,
  });
  const bash = new BashHookManager("bench-sid");

  try {
    // 1) Cold worker startup latency + pre-warmed first >=4KB tool-call latency (120ms turn overlap)
    const tCold0 = performance.now();
    await worker.ensureStarted();
    const coldStartMs = Math.round((performance.now() - tCold0) * 100) / 100;

    // Measure first >=4KB read with pre-warm overlapping a 120ms session-start window
    const prewarmWorker = new ApprenticeWorker({
      repoRoot: REPO_ROOT,
      pythonBin: process.env.APPRENTICE_PYTHON || "python3",
      cacheDir,
    });
    let firstGe4kPrewarmMs = 0;
    try {
      prewarmWorker.warmup();
      await new Promise((r) => setTimeout(r, 120));
      const tFirst0 = performance.now();
      await executeSmartRead({ path: "big_service.py" }, { cwd: fx.ws, worker: prewarmWorker, policy });
      firstGe4kPrewarmMs = Math.round((performance.now() - tFirst0) * 1000) / 1000;
    } finally {
      await prewarmWorker.stop();
    }

    // 2) Warm NDJSON ping RTT
    const pingTimes = [];
    for (let i = 0; i < iters; i++) {
      pingTimes.push(await worker.ping());
    }

    // 3) Warm apprentice_runtime(status) RTT (in 0gpu mode so benchmark is deterministic & 0-GPU)
    policy.setUserOverride("0gpu");
    await worker.callTool("apprentice_runtime", { action: "0gpu" });
    const runtimeTimes = [];
    for (let i = 0; i < Math.min(iters, 10); i++) {
      const t0 = performance.now();
      await worker.callTool("apprentice_runtime", { action: "status" });
      runtimeTimes.push(performance.now() - t0);
    }

    // 4) <4KB fast-path read + secret-block verification
    const fastReadTimes = [];
    for (let i = 0; i < iters; i++) {
      const t0 = performance.now();
      const out = await executeSmartRead({ path: "small.py" }, { cwd: fx.ws, worker, policy });
      fastReadTimes.push(performance.now() - t0);
      if (out.route !== "fast_path") throw new Error(`Expected fast_path, got ${out.route}`);
    }

    const secTimes = [];
    let secretsBlocked = 0;
    for (const bad of [".env", "auth.json", "sneaky_link.txt"]) {
      const t0 = performance.now();
      const reason = checkPathSecurity(bad, fx.ws);
      secTimes.push(performance.now() - t0);
      if (reason) secretsBlocked++;
    }

    // 5) Bounded <=4KB offset+limit slice on >=4KB file
    const fastSliceTimes = [];
    for (let i = 0; i < iters; i++) {
      const t0 = performance.now();
      const out = await executeSmartRead(
        { path: "big_service.py", offset: 25, limit: 15 },
        { cwd: fx.ws, worker, policy },
      );
      fastSliceTimes.push(performance.now() - t0);
      if (out.route !== "fast_slice") throw new Error(`Expected fast_slice, got ${out.route}`);
    }

    // 6) >=4KB read: uncached (touch mtime each iter to bypass LRU) + cached outline & extract
    const bigOutlineUncachedTimes = [];
    const bigOutlineCachedTimes = [];
    let bigOutlineOutBytes = 0;
    for (let i = 0; i < Math.min(iters, 10); i++) {
      // Advance mtime by 1s per iter so Apprentice's mtime-keyed LRU cache misses cleanly
      const ts = new Date(Date.now() + (i + 1) * 1000);
      fs.utimesSync(path.join(fx.ws, "big_service.py"), ts, ts);
      const t0 = performance.now();
      const out = await executeSmartRead({ path: "big_service.py" }, { cwd: fx.ws, worker, policy });
      bigOutlineUncachedTimes.push(performance.now() - t0);
      bigOutlineOutBytes = Buffer.byteLength(out.text, "utf8");
    }
    for (let i = 0; i < iters; i++) {
      const t0 = performance.now();
      await executeSmartRead({ path: "big_service.py" }, { cwd: fx.ws, worker, policy });
      bigOutlineCachedTimes.push(performance.now() - t0);
    }

    const docOutlineTimes = [];
    let docOutlineOutBytes = 0;
    for (let i = 0; i < Math.min(iters, 10); i++) {
      const ts = new Date(Date.now() + (i + 1) * 1000);
      fs.utimesSync(path.join(fx.ws, "RUNBOOK.md"), ts, ts);
      const t0 = performance.now();
      const out = await executeSmartRead({ path: "RUNBOOK.md" }, { cwd: fx.ws, worker, policy });
      docOutlineTimes.push(performance.now() - t0);
      docOutlineOutBytes = Buffer.byteLength(out.text, "utf8");
    }

    const docExtractTaskTimes = [];
    let docExtractOutBytes = 0;
    for (let i = 0; i < Math.min(iters, 10); i++) {
      const ts = new Date(Date.now() + (i + 20) * 1000);
      fs.utimesSync(path.join(fx.ws, "RUNBOOK.md"), ts, ts);
      const t0 = performance.now();
      const out = await executeSmartRead(
        { path: "RUNBOOK.md", mode: "extract", task: "Subsystem 42 timeout_ms" },
        { cwd: fx.ws, worker, policy },
      );
      docExtractTaskTimes.push(performance.now() - t0);
      docExtractOutBytes = Buffer.byteLength(out.text, "utf8");
    }

    // 7) >=4KB bash log spill + 0-GPU sieve (16KB inline & 250KB fullOutputPath)
    const sieve16kTimes = [];
    let sieve16kOutBytes = 0;
    for (let i = 0; i < Math.min(iters, 10); i++) {
      const t0 = performance.now();
      const out = await bash.handleToolResult(
        {
          input: { command: "pytest -q" },
          content: [{ type: "text", text: fx.log16k }],
          isError: true,
        },
        { worker, policy },
      );
      sieve16kTimes.push(performance.now() - t0);
      sieve16kOutBytes = Buffer.byteLength(out.content[0].text, "utf8");
    }

    const sieve250kTimes = [];
    let sieve250kOutBytes = 0;
    let sieve250kRetainedFailure = false;
    for (let i = 0; i < Math.min(iters, 5); i++) {
      const t0 = performance.now();
      const out = await bash.handleToolResult(
        {
          input: { command: "pytest -vv" },
          content: [{ type: "text", text: "tail...\nCommand exited with code 1" }],
          details: { fullOutputPath: fx.log250kPath },
          isError: true,
        },
        { worker, policy },
      );
      sieve250kTimes.push(performance.now() - t0);
      const txt = out.content[0].text;
      sieve250kOutBytes = Buffer.byteLength(txt, "utf8");
      sieve250kRetainedFailure = txt.includes("test_latency_gate");
    }

    bash.cleanup();
    await worker.stop();

    const liveResult = liveE2e ? runLiveE2e(cacheDir) : null;
    const orphanPids = countOrphanServePids(cacheDir);
    const loc = countClientsPiLoc();
    const promptOverhead = estimatePromptOverheadTokens();

    const report = {
      timestamp: new Date().toISOString(),
      iters,
      cold_start_ms: coldStartMs,
      first_ge4k_prewarm_ms: firstGe4kPrewarmMs,
      warm_ping_rtt: stats(pingTimes),
      warm_runtime_status_rtt: stats(runtimeTimes),
      read_lt4k_fast_path: stats(fastReadTimes),
      read_bounded_slice_fast_path: stats(fastSliceTimes),
      security_firewall: {
        blocked: secretsBlocked,
        expected: 3,
        latency: stats(secTimes),
      },
      read_ge4k_outline_uncached: {
        latency: stats(bigOutlineUncachedTimes),
        raw_bytes: fx.bigPyBytes,
        out_bytes: bigOutlineOutBytes,
        token_reduction_pct: Math.round((1 - bigOutlineOutBytes / fx.bigPyBytes) * 1000) / 10,
      },
      read_ge4k_outline_cached: {
        latency: stats(bigOutlineCachedTimes),
      },
      read_ge4k_doc_outline_uncached: {
        latency: stats(docOutlineTimes),
        raw_bytes: fx.docBytes,
        out_bytes: docOutlineOutBytes,
        token_reduction_pct: Math.round((1 - docOutlineOutBytes / fx.docBytes) * 1000) / 10,
      },
      read_ge4k_doc_extract_task_uncached: {
        latency: stats(docExtractTaskTimes),
        raw_bytes: fx.docBytes,
        out_bytes: docExtractOutBytes,
        token_reduction_pct: Math.round((1 - docExtractOutBytes / fx.docBytes) * 1000) / 10,
      },
      bash_sieve_16k: {
        latency: stats(sieve16kTimes),
        raw_bytes: fx.log16kBytes,
        out_bytes: sieve16kOutBytes,
        token_reduction_pct: Math.round((1 - sieve16kOutBytes / fx.log16kBytes) * 1000) / 10,
      },
      bash_sieve_250k: {
        latency: stats(sieve250kTimes),
        raw_bytes: fx.log250kBytes,
        out_bytes: sieve250kOutBytes,
        token_reduction_pct: Math.round((1 - sieve250kOutBytes / fx.log250kBytes) * 1000) / 10,
        retained_buried_failure: sieve250kRetainedFailure,
      },
      code_footprint: loc,
      system_prompt_overhead: promptOverhead,
      orphan_serve_pids: orphanPids,
      live_e2e: liveResult,
    };
    console.log(JSON.stringify(report, null, 2));
  } finally {
    bash.cleanup();
    await worker.stop();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
