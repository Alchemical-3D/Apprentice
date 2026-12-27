"""Adversarial Red-Team & Edge-Case Torture Suite for Pi-first Apprentice Async Capabilities."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NODE_BIN = shutil.which("node")


def _run_node(script: str, *, env_extra: dict[str, str] | None = None) -> dict:
    assert NODE_BIN, "node binary required for Pi async tests"
    env = os.environ.copy()
    env.pop("APPRENTICE_PUSH_NOTIFICATIONS", None)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [NODE_BIN, "--input-type=module", "-e", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"node exited {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return json.loads(lines[-1])


class TestPiAsyncAdversarialSuite(unittest.TestCase):
    def test_01_generic_mcp_zero_unsolicited_notifications_and_opt_in_push(self) -> None:
        """Generic MCP hosts (env unset) receive 0 unsolicited notifications; opt-in env receives job_done."""
        with tempfile.TemporaryDirectory(prefix="pi-async-mcp-") as td:
            subprocess.run(["git", "init", "-q"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.name", "T"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.email", "t@local"], cwd=td, check=True)
            (Path(td) / "a.py").write_text("x = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=td, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=td, check=True)
            (Path(td) / "a.py").write_text("x = 2\n", encoding="utf-8")

            def _probe(push_env: bool, cap_init: bool = False) -> list[dict]:
                env = os.environ.copy()
                env["PYTHONPATH"] = str(REPO_ROOT)
                env["PYTHONDONTWRITEBYTECODE"] = "1"
                if push_env:
                    env["APPRENTICE_PUSH_NOTIFICATIONS"] = "1"
                else:
                    env.pop("APPRENTICE_PUSH_NOTIFICATIONS", None)
                reqs = []
                if cap_init:
                    reqs.append({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"capabilities": {"experimental": {"apprenticePush": True}}}})
                reqs.append({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "apprentice_review", "arguments": {"repo": td, "focus": "", "async_job": True}}})
                payload = "\n".join(json.dumps(r) for r in reqs) + "\n"
                with subprocess.Popen(
                    [sys.executable, "-B", "-m", "apprentice", "mcp"],
                    cwd=REPO_ROOT,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                ) as proc:
                    assert proc.stdin and proc.stdout
                    proc.stdin.write(payload)
                    proc.stdin.flush()
                    import time as _time
                    _time.sleep(0.35)
                    proc.stdin.close()
                    out = proc.stdout.read()
                    proc.wait(timeout=15)
                notifs = []
                for ln in out.splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    msg = json.loads(ln)
                    if "id" not in msg:
                        notifs.append(msg)
                return notifs

            self.assertEqual(_probe(push_env=False, cap_init=False), [])
            env_notifs = _probe(push_env=True, cap_init=False)
            self.assertTrue(any(n.get("method") == "notifications/apprentice/job_done" for n in env_notifs))
            cap_notifs = _probe(push_env=False, cap_init=True)
            self.assertTrue(any(n.get("method") == "notifications/apprentice/job_done" for n in cap_notifs))

    def test_02_shared_port_fail_closed_and_split_compute_matrix(self) -> None:
        """isSplitCompute fails closed on shared-port loopback aliases, missing URLs, and invalid URLs."""
        res = _run_node(f"""
import {{ isSplitCompute, SessionPolicy }} from "{(REPO_ROOT / 'clients/pi/policy.ts').as_posix()}";
import {{ AsyncCoordinator }} from "{(REPO_ROOT / 'clients/pi/async.ts').as_posix()}";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const matrix = {{
  dualGpu: isSplitCompute("http://127.0.0.1:8081/v1", "http://127.0.0.1:8080/v1"),
  cloudLocal: isSplitCompute("https://api.example.com/v1", "http://127.0.0.1:8080/v1"),
  localhostSame: isSplitCompute("http://localhost:8080/v1", "http://127.0.0.1:8080/v1"),
  ipv6Same: isSplitCompute("http://[::1]:8080/v1", "http://127.0.0.1:8080/v1"),
  missingModel: isSplitCompute(null, "http://127.0.0.1:8080/v1"),
  missingApi: isSplitCompute("http://127.0.0.1:8081/v1", null),
  invalidUrl: isSplitCompute("not-a-url", "http://127.0.0.1:8080/v1"),
}};

const td = fs.mkdtempSync(path.join(os.tmpdir(), "pi-async-split-"));
let reviewCalls = 0;
try {{
  fs.writeFileSync(path.join(td, "app.py"), "x = 1\\n");
  const policy = new SessionPolicy(path.join(td, ".cache"));
  policy.setModel({{ provider: "local-8080", id: "shared", baseUrl: "http://localhost:8080/v1" }});
  policy.setApprenticeApiUrl("http://127.0.0.1:8080/v1");
  policy.recordWorkerResult({{ status: "ok", tier: "L", profile: {{ state: "ONLINE_READY", tier: "L" }} }});
  const mockWorker = {{ onNotification: () => () => {{}}, onExit: () => () => {{}}, callTool: async () => {{ reviewCalls++; return {{ status: "submitted", job_id: "X" }}; }} }};
  const coord = new AsyncCoordinator({{ worker: mockWorker, policy, sendMessage: () => {{}}, onStatusChange: () => {{}}, debounceMs: 15, fallbackPollMs: 0 }});
  coord.onCodeFileEdited(path.join(td, "app.py"), td);
  await new Promise((r) => setTimeout(r, 60));
  coord.dispose();
}} finally {{
  fs.rmSync(td, {{ recursive: true, force: true }});
}}
console.log(JSON.stringify({{ matrix, reviewCalls }}));
""")
        m = res["matrix"]
        self.assertTrue(m["dualGpu"])
        self.assertTrue(m["cloudLocal"])
        self.assertFalse(m["localhostSame"])
        self.assertFalse(m["ipv6Same"])
        self.assertFalse(m["missingModel"])
        self.assertFalse(m["missingApi"])
        self.assertFalse(m["invalidUrl"])
        self.assertEqual(res["reviewCalls"], 0)

    def test_03_guards_stale_edit_non_interruption_coalescing_and_crash_cleanup(self) -> None:
        """Verify non-code/non-git/busy-slot guards, stale-edit discard, silent-when-clean, active vs idle delivery, coalescing, cap, and crash cleanup."""
        res = _run_node(f"""
import {{ execFileSync }} from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {{ AsyncCoordinator, PUSH_PAYLOAD_CAP_BYTES }} from "{(REPO_ROOT / 'clients/pi/async.ts').as_posix()}";
import {{ SessionPolicy }} from "{(REPO_ROOT / 'clients/pi/policy.ts').as_posix()}";

const td = fs.mkdtempSync(path.join(os.tmpdir(), "pi-async-guards-"));
const nonGit = fs.mkdtempSync(path.join(os.tmpdir(), "pi-async-nongit-"));
try {{
  execFileSync("git", ["init", "-q"], {{ cwd: td }});
  execFileSync("git", ["config", "user.name", "T"], {{ cwd: td }});
  execFileSync("git", ["config", "user.email", "t@local"], {{ cwd: td }});
  fs.writeFileSync(path.join(td, "code.py"), "x = 1\\n");
  fs.writeFileSync(path.join(td, "README.md"), "hello\\n");
  execFileSync("git", ["add", "."], {{ cwd: td }});
  execFileSync("git", ["commit", "-q", "-m", "init"], {{ cwd: td }});
  fs.writeFileSync(path.join(td, "code.py"), "x = 2\\n");
  fs.writeFileSync(path.join(td, "README.md"), "hello2\\n");
  fs.writeFileSync(path.join(nonGit, "lone.py"), "y = 1\\n");
  fs.writeFileSync(path.join(td, "auth.json"), '{{"k":"secret"}}\\n');
  fs.writeFileSync(path.join(td, ".env"), "TOKEN=1\\n");

  const notifs = [];
  const exits = [];
  const sent = [];
  let reviewCalls = 0;
  let nextSpecResult = {{ status: "ok", verdict: "pass", all_passed: true, compound_results: {{ findings: [] }} }};
  let specIdCounter = 0;

  const mockWorker = {{
    onNotification: (fn) => {{ notifs.push(fn); return () => {{}}; }},
    onExit: (fn) => {{ exits.push(fn); return () => {{}}; }},
    callTool: async (name, args) => {{
      if (name === "apprentice_review") {{
        reviewCalls++;
        specIdCounter++;
        return {{ status: "submitted", job_id: `SPEC-${{specIdCounter}}`, kind: "review" }};
      }}
      if (name === "apprentice_runtime" && args.action === "collect") {{
        const results = {{}};
        for (const id of args.job_ids || []) {{
          results[id] = id.startsWith("SPEC-") ? nextSpecResult : {{ status: "ok", summary: "A".repeat(4000) }};
        }}
        return {{ completed_count: Object.keys(results).length, results }};
      }}
      return {{ status: "ok" }};
    }},
  }};

  const policy = new SessionPolicy(path.join(td, ".cache"));
  policy.setModel({{ provider: "local-8081", id: "primary", baseUrl: "http://127.0.0.1:8081/v1" }});
  policy.setApprenticeApiUrl("http://127.0.0.1:8080/v1");
  policy.recordWorkerResult({{ status: "ok", tier: "L", profile: {{ state: "ONLINE_READY", tier: "L" }} }});

  const coord = new AsyncCoordinator({{
    worker: mockWorker,
    policy,
    sendMessage: (msg, opts) => sent.push({{ msg, opts }}),
    onStatusChange: () => {{}},
    debounceMs: 20,
    coalesceMs: 30,
    fallbackPollMs: 0,
  }});

  // 1. Non-code (.md), secret files, and non-git code file -> 0 review calls
  coord.onCodeFileEdited(path.join(td, "README.md"), td);
  coord.onCodeFileEdited(path.join(td, "auth.json"), td);
  coord.onCodeFileEdited(path.join(td, ".env"), td);
  coord.onCodeFileEdited(path.join(nonGit, "lone.py"), nonGit);
  await new Promise((r) => setTimeout(r, 60));
  const afterFiltered = reviewCalls;

  // 2. Busy-slot guard (explicit job active) -> 0 speculative review calls
  coord.trackExplicitJob("EXP-1", "read", "r1");
  coord.onCodeFileEdited(path.join(td, "code.py"), td);
  await new Promise((r) => setTimeout(r, 60));
  const afterBusySlot = reviewCalls;

  // 3. Coalesce 3 explicit jobs into 1 followUp message, payload capped
  coord.trackExplicitJob("EXP-2", "read", "r2");
  coord.trackExplicitJob("EXP-3", "review", "rev");
  for (const id of ["EXP-1", "EXP-2", "EXP-3"]) {{
    for (const fn of notifs) fn({{ method: "notifications/apprentice/job_done", params: {{ job_id: id, status: "done" }} }});
  }}
  await new Promise((r) => setTimeout(r, 70));
  const explicitSentCount = sent.length;
  const explicitDeliverAs = sent[0]?.opts?.deliverAs;
  const explicitBytes = Buffer.byteLength(sent[0]?.msg?.content || "", "utf8");

  // 4. Clean speculative review -> 0 messages injected
  coord.onCodeFileEdited(path.join(td, "code.py"), td);
  await new Promise((r) => setTimeout(r, 55));
  for (const fn of notifs) fn({{ method: "notifications/apprentice/job_done", params: {{ job_id: "SPEC-1", status: "done" }} }});
  await new Promise((r) => setTimeout(r, 30));
  const afterCleanSpec = sent.length;

  // 5. Stale-edit race -> defect discarded silently (0 alerts)
  nextSpecResult = {{ status: "ok", verdict: "fail", all_passed: false, compound_results: {{ findings: ["real bug"] }} }};
  coord.onCodeFileEdited(path.join(td, "code.py"), td);
  await new Promise((r) => setTimeout(r, 55));
  fs.writeFileSync(path.join(td, "code.py"), "x = 3\\n");
  coord.onCodeFileEdited(path.join(td, "code.py"), td);
  for (const fn of notifs) fn({{ method: "notifications/apprentice/job_done", params: {{ job_id: "SPEC-2", status: "done" }} }});
  await new Promise((r) => setTimeout(r, 40));
  const afterStaleSpec = sent.length;

  // 6. Verified defect while agent active -> nextTurn (triggerTurn=false); while idle -> followUp (triggerTurn=true)
  await new Promise((r) => setTimeout(r, 40)); // SPEC-3 submitted for x = 3
  coord.onAgentStart();
  for (const fn of notifs) fn({{ method: "notifications/apprentice/job_done", params: {{ job_id: "SPEC-3", status: "done" }} }});
  await new Promise((r) => setTimeout(r, 30));
  const activeDefectOpt = sent[sent.length - 1]?.opts;

  coord.onAgentEnd();
  fs.writeFileSync(path.join(td, "code.py"), "x = 4\\n");
  coord.onCodeFileEdited(path.join(td, "code.py"), td);
  await new Promise((r) => setTimeout(r, 55));
  for (const fn of notifs) fn({{ method: "notifications/apprentice/job_done", params: {{ job_id: "SPEC-4", status: "done" }} }});
  await new Promise((r) => setTimeout(r, 30));
  const idleDefectOpt = sent[sent.length - 1]?.opts;

  // 7. Worker crash mid-async-job -> pending counts reset cleanly to 0
  coord.trackExplicitJob("CRASH-1", "read", "r");
  for (const fn of exits) fn("exited (code=1)");
  const pendingAfterCrash = coord.pendingExplicitCount() + coord.pendingSpeculativeCount();

  // 8. 0gpu override -> 0 speculative retries
  const before0Gpu = reviewCalls;
  policy.setUserOverride("0gpu");
  fs.writeFileSync(path.join(td, "code.py"), "x = 5\\n");
  coord.onCodeFileEdited(path.join(td, "code.py"), td);
  await new Promise((r) => setTimeout(r, 55));
  const after0Gpu = reviewCalls - before0Gpu;

  const anySteer = sent.some((s) => s.opts?.deliverAs === "steer");
  coord.dispose();
  console.log(JSON.stringify({{
    afterFiltered,
    afterBusySlot,
    explicitSentCount,
    explicitDeliverAs,
    explicitBytesWithinCap: explicitBytes <= PUSH_PAYLOAD_CAP_BYTES + 80,
    afterCleanSpec,
    afterStaleSpec,
    activeDefectOpt,
    idleDefectOpt,
    pendingAfterCrash,
    after0Gpu,
    anySteer,
  }}));
}} finally {{
  fs.rmSync(td, {{ recursive: true, force: true }});
  fs.rmSync(nonGit, {{ recursive: true, force: true }});
}}
""")
        self.assertEqual(res["afterFiltered"], 0)
        self.assertEqual(res["afterBusySlot"], 0)
        self.assertEqual(res["explicitSentCount"], 1)
        self.assertEqual(res["explicitDeliverAs"], "followUp")
        self.assertTrue(res["explicitBytesWithinCap"])
        self.assertEqual(res["afterCleanSpec"], 1)
        self.assertEqual(res["afterStaleSpec"], 1)
        self.assertEqual(res["activeDefectOpt"], {"deliverAs": "nextTurn", "triggerTurn": False})
        self.assertEqual(res["idleDefectOpt"], {"deliverAs": "followUp", "triggerTurn": True})
        self.assertEqual(res["pendingAfterCrash"], 0)
        self.assertEqual(res["after0Gpu"], 0)
        self.assertFalse(res["anySteer"])

    def test_04_secret_firewall_on_async_read_and_portability_hygiene(self) -> None:
        """Async read blocks secrets/symlinks; zero hardcoded workstation/model IDs or 'steer' calls."""
        res = _run_node(f"""
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {{ executeApprenticeRead }} from "{(REPO_ROOT / 'clients/pi/read-core.ts').as_posix()}";
import {{ SessionPolicy }} from "{(REPO_ROOT / 'clients/pi/policy.ts').as_posix()}";

const td = fs.mkdtempSync(path.join(os.tmpdir(), "pi-async-sec-"));
let blocked = [];
try {{
  fs.writeFileSync(path.join(td, "auth.json"), '{{"k":"secret"}}');
  fs.writeFileSync(path.join(td, "models-store.json"), '{{"k":"secret"}}');
  fs.writeFileSync(path.join(td, ".env"), "SECRET=1");
  fs.writeFileSync(path.join(td, "priv.key"), "KEY");
  const policy = new SessionPolicy(path.join(td, ".cache"));
  const mockWorker = {{ callTool: async () => {{ throw new Error("SHOULD_NOT_CALL_WORKER"); }} }};
  for (const f of ["auth.json", "models-store.json", ".env", "priv.key"]) {{
    try {{
      await executeApprenticeRead({{ files: [f], async_job: true }}, {{ cwd: td, worker: mockWorker, policy }});
    }} catch (e) {{
      if (String(e).includes("APPRENTICE_SECURITY_BLOCKED")) blocked.push(f);
    }}
  }}
}} finally {{
  fs.rmSync(td, {{ recursive: true, force: true }});
}}
console.log(JSON.stringify({{ blocked }}));
""")
        self.assertEqual(res["blocked"], ["auth.json", "models-store.json", ".env", "priv.key"])

        forbidden = re.compile(r"(nemochonk|swift-qwen4|homunculus|pi-mcp-adapter|/home/|deliverAs\s*:\s*['\"]steer['\"])", re.I)
        for p in list((REPO_ROOT / "clients/pi").glob("*.ts")) + [REPO_ROOT / "apprentice/sprint.py", REPO_ROOT / "apprentice/mcp_stdio.py"]:
            txt = p.read_text(encoding="utf-8")
            m = forbidden.search(txt)
            self.assertIsNone(m, f"Forbidden token {m.group(0) if m else ''} found in {p.relative_to(REPO_ROOT)}")

    def test_05_lossless_async_delivery_spill_nextturn_and_burst_auto_enqueue(self) -> None:
        """Track-1 async delivers >3KB formatWorkerSections losslessly via nextTurn/followUp, spills >24KB to 0600, and auto-enqueues 1-slot bursts."""
        res = _run_node(f"""
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {{ AsyncCoordinator, PUSH_PAYLOAD_CAP_BYTES }} from "{(REPO_ROOT / 'clients/pi/async.ts').as_posix()}";
import {{ SessionPolicy }} from "{(REPO_ROOT / 'clients/pi/policy.ts').as_posix()}";
import {{ executeApprenticeRead, executeSmartRead }} from "{(REPO_ROOT / 'clients/pi/read-core.ts').as_posix()}";

const td = fs.mkdtempSync(path.join(os.tmpdir(), "pi-async-s2-"));
const spillDir = path.join(td, "spill");
try {{
  const bigCode = Array.from({{ length: 360 }}, (_, i) => `def fn_${{i}}(x): return x + ${{i}}  # padding_abcdef0123456789`).join("\\n") + "\\n";
  for (const name of ["a.py", "b.py", "c.py"]) fs.writeFileSync(path.join(td, name), bigCode);

  const sent = [];
  const notifs = [];
  const block6k = Array.from({{ length: 85 }}, (_, i) => `${{i + 1}}: VALUE_${{i}} = ${{i}}  # verbatim line payload 0123456789abcdef`).join("\\n");
  const block32k = Array.from({{ length: 420 }}, (_, i) => `${{i + 1}}: HUGE_${{i}} = ${{i}}  # wide payload 0123456789abcdef0123456789abcdef`).join("\\n");

  const collectWorker = {{
    onNotification: (fn) => {{ notifs.push(fn); return () => {{}}; }},
    onExit: () => () => {{}},
    callTool: async (name, args) => {{
      if (name === "apprentice_runtime" && args.action === "collect") {{
        const results = {{}};
        for (const id of args.job_ids || []) {{
          if (id === "JOB-6K") {{
            results[id] = {{
              status: "ok", mode: "answer", tier: "L",
              summary: "Multi-file synthesis: a.py and b.py share retry cap.",
              blocks: [{{ file: "a.py", lines: "L1-L85", labels: ["retry ceiling", "guard"], text: block6k }}],
              outline_anchors: ["L1: VALUE_0", "L85: VALUE_84"],
            }};
          }} else if (id === "JOB-32K") {{
            results[id] = {{
              status: "ok", mode: "answer", tier: "L",
              summary: "Large multi-file audit",
              blocks: [{{ file: "b.py", lines: "L1-L420", labels: ["large dump"], text: block32k }}],
            }};
          }} else if (id === "JOB-EARLY") {{
            results[id] = {{
              status: "ok", mode: "slice", tier: "0-GPU",
              summary: "Instant cached slice",
              slices: [{{ file: "a.py", lines: "L1-L2", text: "1: def fn_0(x): return x + 0" }}],
            }};
          }}
        }}
        return {{ completed_count: Object.keys(results).length, results }};
      }}
      return {{ status: "ok" }};
    }},
  }};

  const policy = new SessionPolicy(path.join(td, ".cache"));
  policy.setModel({{ provider: "local-8081", id: "primary", baseUrl: "http://127.0.0.1:8081/v1", contextWindow: 131072 }});
  policy.setApprenticeApiUrl("http://127.0.0.1:8080/v1");
  policy.recordWorkerResult({{ status: "ok", tier: "L", profile: {{ state: "ONLINE_READY", tier: "L", effective_slots: 1, max_slots: 1 }} }});

  const coord = new AsyncCoordinator({{
    worker: collectWorker,
    policy,
    sendMessage: (msg, opts) => sent.push({{ msg, opts }}),
    onStatusChange: () => {{}},
    getSpillDir: () => spillDir,
    coalesceMs: 25,
    fallbackPollMs: 0,
  }});

  // 1) Active agent -> lossless >3KB formatted delivery via followUp (triggerTurn=true; never parked in nextTurn, never steer)
  coord.onAgentStart();
  coord.trackExplicitJob("JOB-6K", "read", "read a.py, b.py");
  for (const fn of notifs) fn({{ method: "notifications/apprentice/job_done", params: {{ job_id: "JOB-6K", status: "done" }} }});
  await new Promise((r) => setTimeout(r, 60));
  const msg6k = sent[0];

  // 2) Idle agent + >24KB result -> spill file (0600) + followUp (triggerTurn=true)
  coord.onAgentEnd();
  coord.trackExplicitJob("JOB-32K", "read", "read b.py");
  for (const fn of notifs) fn({{ method: "notifications/apprentice/job_done", params: {{ job_id: "JOB-32K", status: "done" }} }});
  await new Promise((r) => setTimeout(r, 60));
  const msg32k = sent[1];
  const spillPath = msg32k?.msg?.details?.spillPath || "";
  const spillExists = Boolean(spillPath && fs.existsSync(spillPath));
  const spillMode = spillExists ? (fs.statSync(spillPath).mode & 0o777) : 0;
  const spillSize = spillExists ? fs.statSync(spillPath).size : 0;

  // 2b) Early job_done notification arriving BEFORE trackExplicitJob (instant/cached job race) delivers immediately (<80ms, no 4s stall)
  const sentBeforeEarly = sent.length;
  for (const fn of notifs) fn({{ method: "notifications/apprentice/job_done", params: {{ job_id: "JOB-EARLY", status: "done" }} }});
  coord.trackExplicitJob("JOB-EARLY", "read", "cached a.py");
  await new Promise((r) => setTimeout(r, 60));
  const earlyDelivered = sent.length === sentBeforeEarly + 1 && (sent[sent.length - 1]?.msg?.content || "").includes("Instant cached slice");
  coord.dispose();

  // 3) 1-slot split-compute burst auto-enqueue: call #1 inline, calls #2 & #3 auto-enqueued async
  const recordedCalls = [];
  let releaseFirst;
  const firstHold = new Promise((r) => {{ releaseFirst = r; }});
  let seq = 0;
  const burstWorker = {{
    callTool: async (_name, args) => {{
      const callIdx = ++seq;
      recordedCalls.push({{ files: args.files, async_job: Boolean(args.async_job) }});
      if (args.async_job) return {{ status: "submitted", job_id: `BURST-${{callIdx}}`, kind: "read", tier: "L" }};
      await firstHold;
      return {{ status: "ok", mode: "answer", tier: "L", blocks: [{{ file: "a.py", lines: "L1-L2", text: "1: def fn_0(x): return x + 0" }}], grounding: {{ verified_count: 1, flagged_count: 0, verified_pct: 100 }} }};
    }},
  }};

  const p1 = executeApprenticeRead({{ files: ["a.py"], task: "audit fn_0" }}, {{ cwd: td, worker: burstWorker, policy, allowBurstAutoEnqueue: true }});
  const p2 = executeApprenticeRead({{ files: ["b.py"], task: "audit fn_1" }}, {{ cwd: td, worker: burstWorker, policy, allowBurstAutoEnqueue: true }});
  const p3 = executeApprenticeRead({{ files: ["c.py"], task: "audit fn_2" }}, {{ cwd: td, worker: burstWorker, policy, allowBurstAutoEnqueue: true }});
  const [r2, r3] = await Promise.all([p2, p3]);
  releaseFirst();
  const r1 = await p1;

  // 4) Single-file read(async_job=true) submits cleanly
  const singleAsync = await executeSmartRead({{ path: "a.py", task: "audit fn_0", async_job: true }}, {{ cwd: td, worker: burstWorker, policy, allowBurstAutoEnqueue: true }});

  // 5) 2-slot sidecar keeps concurrent calls inline (no burst auto-enqueue)
  policy.recordWorkerResult({{ status: "ok", tier: "L", profile: {{ state: "ONLINE_READY", tier: "L", effective_slots: 2, max_slots: 2 }} }});
  let releaseMulti;
  const multiHold = new Promise((r) => {{ releaseMulti = r; }});
  const multiAsyncFlags = [];
  const multiWorker = {{
    callTool: async (_name, args) => {{
      multiAsyncFlags.push(Boolean(args.async_job));
      if (multiAsyncFlags.length === 1) await multiHold;
      return {{ status: "ok", mode: "answer", tier: "L", blocks: [{{ file: "a.py", lines: "L1-L1", text: "1: x" }}] }};
    }},
  }};
  const m1 = executeApprenticeRead({{ files: ["a.py"], task: "q1" }}, {{ cwd: td, worker: multiWorker, policy, allowBurstAutoEnqueue: true }});
  const m2 = executeApprenticeRead({{ files: ["b.py"], task: "q2" }}, {{ cwd: td, worker: multiWorker, policy, allowBurstAutoEnqueue: true }});
  await new Promise((r) => setTimeout(r, 15));
  releaseMulti();
  await Promise.all([m1, m2]);

  console.log(JSON.stringify({{
    capBytes: PUSH_PAYLOAD_CAP_BYTES,
    msg6kOpts: msg6k?.opts,
    msg6kLen: Buffer.byteLength(msg6k?.msg?.content || "", "utf8"),
    msg6kContent: msg6k?.msg?.content || "",
    msg32kOpts: msg32k?.opts,
    msg32kBytes: Buffer.byteLength(msg32k?.msg?.content || "", "utf8"),
    msg32kHasSpillRef: (msg32k?.msg?.content || "").includes(spillPath),
    spillExists,
    spillMode,
    spillSize,
    earlyDelivered,
    recordedCalls,
    r1Mode: r1.mode,
    r2Job: r2.submittedJobId,
    r3Job: r3.submittedJobId,
    r2HasBurstNote: r2.text.includes("auto_enqueued_burst"),
    singleAsyncJob: singleAsync.kind === "text" ? singleAsync.submittedJobId : null,
    multiAsyncFlags,
    anySteer: sent.some((s) => s.opts?.deliverAs === "steer"),
  }}));
}} finally {{
  fs.rmSync(td, {{ recursive: true, force: true }});
}}
""")
        self.assertEqual(res["capBytes"], 24_576)
        self.assertEqual(res["msg6kOpts"], {"deliverAs": "followUp", "triggerTurn": True})
        self.assertGreater(res["msg6kLen"], 5_000)
        self.assertIn("Multi-file synthesis: a.py and b.py share retry cap.", res["msg6kContent"])
        self.assertIn("[retry ceiling; guard]", res["msg6kContent"])
        self.assertIn("Outline anchors:\nL1: VALUE_0\nL85: VALUE_84", res["msg6kContent"])
        self.assertIn("85: VALUE_84", res["msg6kContent"])
        self.assertEqual(res["msg32kOpts"], {"deliverAs": "followUp", "triggerTurn": True})
        self.assertLessEqual(res["msg32kBytes"], 24_576 + 120)
        self.assertTrue(res["msg32kHasSpillRef"])
        self.assertTrue(res["spillExists"])
        self.assertEqual(res["spillMode"], 0o600)
        self.assertGreater(res["spillSize"], 28_000)
        self.assertTrue(res["earlyDelivered"])
        self.assertEqual(res["recordedCalls"][:3], [
            {"files": ["a.py"], "async_job": False},
            {"files": ["b.py"], "async_job": True},
            {"files": ["c.py"], "async_job": True},
        ])
        self.assertEqual(res["r1Mode"], "answer")
        self.assertTrue(str(res["r2Job"]).startswith("BURST-"))
        self.assertTrue(str(res["r3Job"]).startswith("BURST-"))
        self.assertTrue(res["r2HasBurstNote"])
        self.assertTrue(str(res["singleAsyncJob"]).startswith("BURST-"))
        self.assertEqual(res["multiAsyncFlags"], [False, False])
        self.assertFalse(res["anySteer"])

    def test_06_turn_boundary_coalescing_midturn_injection_waterfill_and_compound_review(self) -> None:
        """Turn-boundary coalescing injects mid-turn custom_message entries, collapses N follow-ups into 1, uses fair water-fill on >24KB overflow, and formats clean compound reviews."""
        res = _run_node(f"""
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {{ AsyncCoordinator, PUSH_PAYLOAD_CAP_BYTES }} from "{(REPO_ROOT / 'clients/pi/async.ts').as_posix()}";
import {{ SessionPolicy }} from "{(REPO_ROOT / 'clients/pi/policy.ts').as_posix()}";

const td = fs.mkdtempSync(path.join(os.tmpdir(), "pi-async-tb-"));
const spillDir = path.join(td, "spill");
try {{
  const sent = [];
  const notifs = [];
  const makeBlk = (tag, ch, len) => `${{tag}}:\\n` + ch.repeat(len);
  const jobData = {{
    "MID-1": {{ status: "ok", mode: "answer", tier: "L", summary: "Mid-1 summary", blocks: [{{ file: "m1.py", lines: "L1-L2", labels: ["mid1"], text: "1: M1 = 1" }}] }},
    "MID-2": {{ status: "ok", mode: "answer", tier: "L", summary: "Mid-2 summary", blocks: [{{ file: "m2.py", lines: "L1-L2", labels: ["mid2"], text: "1: M2 = 2" }}] }},
    "WF-1": {{ status: "ok", mode: "answer", tier: "L", blocks: [{{ file: "w1.py", lines: "L1-L100", text: makeBlk("W1", "A", 9200) }}] }},
    "WF-2": {{ status: "ok", mode: "answer", tier: "L", blocks: [{{ file: "w2.py", lines: "L1-L100", text: makeBlk("W2", "B", 9200) }}] }},
    "WF-3": {{ status: "ok", mode: "answer", tier: "L", blocks: [{{ file: "w3.py", lines: "L1-L100", text: makeBlk("W3", "C", 9200) }}] }},
    "WF-REV": {{
      status: "ok", verdict: "failed", all_passed: false,
      compound_results: {{
        gpu_summary: "1 concrete bug in core.py",
        test_summary: "FAIL tests/test_x.py (rc=1)",
        findings: ["CRITICAL_DEFECT_CORE_L42"],
      }},
    }},
    "CLEAN-REV": {{
      status: "ok", verdict: "passed", all_passed: true,
      compound_results: {{
        gpu_summary: "No concrete defects found across 3 code file(s).",
        test_summary: "PASS tests/test_pi_async.py (5/5 OK)",
        validator_summary: "All validators passed.",
      }},
    }},
  }};

  const mockWorker = {{
    onNotification: (fn) => {{ notifs.push(fn); return () => {{}}; }},
    onExit: () => () => {{}},
    callTool: async (name, args) => {{
      if (name === "apprentice_runtime" && args.action === "collect") {{
        const results = {{}};
        for (const id of args.job_ids || []) if (jobData[id]) results[id] = jobData[id];
        return {{ completed_count: Object.keys(results).length, results }};
      }}
      return {{ status: "ok" }};
    }},
  }};

  const policy = new SessionPolicy(path.join(td, ".cache"));
  const coord = new AsyncCoordinator({{
    worker: mockWorker,
    policy,
    sendMessage: (msg, opts) => sent.push({{ msg, opts }}),
    onStatusChange: () => {{}},
    getSpillDir: () => spillDir,
    turnBoundaryCoalescing: true,
    coalesceMs: 15,
    fallbackPollMs: 0,
  }});

  // 1) Active run + 2 jobs finish -> buffered (0 premature followUp calls), then injected mid-turn via turn_end(toolResults>0)
  coord.onAgentStart();
  coord.trackExplicitJob("MID-1", "read", "m1.py");
  coord.trackExplicitJob("MID-2", "read", "m2.py");
  for (const id of ["MID-1", "MID-2"]) {{
    for (const fn of notifs) fn({{ method: "notifications/apprentice/job_done", params: {{ job_id: id, status: "done" }} }});
  }}
  await new Promise((r) => setTimeout(r, 40));
  const sentBeforeTurnEnd = sent.length;
  const badgeBuffered = coord.statusBadge();
  const abortedResult = await coord.onTurnEnd({{ toolResults: [{{}}], entries: [], outcome: "aborted" }});
  const midTurnResult = await coord.onTurnEnd({{ toolResults: [{{}}], entries: [{{ type: "existing" }}], outcome: "completed" }});

  // 2) 4 jobs (>27KB total with critical review failure last!) finish during active turn -> 1 single coalesced followUp with fair water-fill + 0600 spill
  for (const id of ["WF-1", "WF-2", "WF-3", "WF-REV"]) {{
    coord.trackExplicitJob(id, id === "WF-REV" ? "review" : "read", id);
    for (const fn of notifs) fn({{ method: "notifications/apprentice/job_done", params: {{ job_id: id, status: "done" }} }});
    await new Promise((r) => setTimeout(r, 25)); // staggered outside coalesceMs!
  }}
  const sentBeforeEndTurn = sent.length;
  await coord.onTurnEnd({{ toolResults: [], entries: [], outcome: "completed" }});
  const wfMsg = sent[sent.length - 1];
  const wfSpill = wfMsg?.msg?.details?.spillPath || "";
  const wfSpillOk = Boolean(wfSpill && fs.existsSync(wfSpill) && (fs.statSync(wfSpill).mode & 0o777) === 0o600 && fs.statSync(wfSpill).size > 27000);

  // 3) Idle agent -> rich clean compound review delivers immediately via followUp
  coord.onAgentSettled();
  coord.trackExplicitJob("CLEAN-REV", "review", "gpu+tests");
  for (const fn of notifs) fn({{ method: "notifications/apprentice/job_done", params: {{ job_id: "CLEAN-REV", status: "done" }} }});
  await new Promise((r) => setTimeout(r, 40));
  const cleanMsg = sent[sent.length - 1];
  coord.dispose();

  console.log(JSON.stringify({{
    sentBeforeTurnEnd,
    badgeBuffered,
    abortedIgnored: abortedResult === undefined,
    midEntriesLen: midTurnResult?.entries?.length || 0,
    midCustomType: midTurnResult?.entries?.[1]?.customType,
    midBadge: midTurnResult?.entries?.[1]?.details?.badge,
    midContent: midTurnResult?.entries?.[1]?.content || "",
    sentBeforeEndTurn,
    totalSentAfterWf: sent.length - 1,
    wfDeliverAs: wfMsg?.opts?.deliverAs,
    wfBadge: wfMsg?.msg?.details?.badge,
    wfBytes: Buffer.byteLength(wfMsg?.msg?.content || "", "utf8"),
    wfRetainsCriticalBug: (wfMsg?.msg?.content || "").includes("CRITICAL_DEFECT_CORE_L42"),
    wfRetainsAll4Headers: ["[WF-1]", "[WF-2]", "[WF-3]", "[WF-REV]"].every((h) => (wfMsg?.msg?.content || "").includes(h)),
    wfSpillOk,
    cleanContent: cleanMsg?.msg?.content || "",
    anySteer: sent.some((s) => s.opts?.deliverAs === "steer"),
  }}));
}} finally {{
  fs.rmSync(td, {{ recursive: true, force: true }});
}}
""")
        self.assertEqual(res["sentBeforeTurnEnd"], 0)
        self.assertEqual(res["badgeBuffered"], "✓ 2 ready")
        self.assertTrue(res["abortedIgnored"])
        self.assertEqual(res["midEntriesLen"], 2)
        self.assertEqual(res["midCustomType"], "apprentice_async")
        self.assertEqual(res["midBadge"], "apprentice:async · 2 ready")
        self.assertIn("Mid-1 summary", res["midContent"])
        self.assertIn("Mid-2 summary", res["midContent"])
        self.assertEqual(res["sentBeforeEndTurn"], 0)
        self.assertEqual(res["totalSentAfterWf"], 1)  # ALL 4 staggered jobs collapsed into 1 single followUp!
        self.assertEqual(res["wfDeliverAs"], "followUp")
        self.assertEqual(res["wfBadge"], "apprentice:async · 4 ready")
        self.assertLessEqual(res["wfBytes"], 24_576 + 120)
        self.assertTrue(res["wfRetainsCriticalBug"])
        self.assertTrue(res["wfRetainsAll4Headers"])
        self.assertTrue(res["wfSpillOk"])
        self.assertIn("No concrete defects found across 3 code file(s).", res["cleanContent"])
        self.assertIn("PASS tests/test_pi_async.py (5/5 OK)", res["cleanContent"])
        self.assertIn("All validators passed.", res["cleanContent"])
        self.assertFalse(res["anySteer"])

    def test_07_mixed_review_burst_and_midrun_track2_boundary_alerts(self) -> None:
        """Mixed read+review 1-slot burst auto-enqueues inline-first, cold-start splits cleanly, and live Track-2 alerts deliver at turn_end with stale pruning."""
        res = _run_node(f"""
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {{ execFileSync }} from "node:child_process";
import {{ AsyncCoordinator, waterFillCaps }} from "{(REPO_ROOT / 'clients/pi/async.ts').as_posix()}";
import {{ SessionPolicy }} from "{(REPO_ROOT / 'clients/pi/policy.ts').as_posix()}";
import {{ executeApprenticeRead, executeApprenticeReview }} from "{(REPO_ROOT / 'clients/pi/read-core.ts').as_posix()}";

const td = fs.mkdtempSync(path.join(os.tmpdir(), "pi-async-t7-"));
try {{
  execFileSync("git", ["init", "-q"], {{ cwd: td }});
  execFileSync("git", ["config", "user.email", "t@t"], {{ cwd: td }});
  execFileSync("git", ["config", "user.name", "t"], {{ cwd: td }});
  fs.writeFileSync(path.join(td, "a.py"), "x = 1\\n".repeat(3200));
  fs.writeFileSync(path.join(td, "b.py"), "y = 2\\n".repeat(3200));
  execFileSync("git", ["add", "a.py", "b.py"], {{ cwd: td }});
  execFileSync("git", ["commit", "-q", "-m", "init"], {{ cwd: td }});

  const SPLIT_PROFILE = {{ state: "ONLINE_READY", tier: "L", api_url: "http://127.0.0.1:8080/v1", effective_slots: 1, context_length: 262144 }};
  const policy = new SessionPolicy();
  policy.setModel({{ provider: "local-8081", id: "primary", baseUrl: "http://127.0.0.1:8081/v1", contextWindow: 524288 }});
  policy.recordWorkerResult({{ status: "ok", tier: "L", profile: SPLIT_PROFILE }});

  // 1) Mixed burst: read + review(gpu+tests) -> inline read first, review auto-enqueued burst
  const callOrder = [];
  const worker = {{
    callTool: async (name, args) => {{
      callOrder.push({{ name, async_job: Boolean(args.async_job) }});
      if (args.async_job) return {{ status: "submitted", job_id: "REV-BURST-1", kind: "review[compound]", tier: "L" }};
      await new Promise((r) => setTimeout(r, 30));
      return name === "apprentice_review"
        ? {{ status: "ok", verdict: "passed", tier: "L" }}
        : {{ status: "ok", mode: "answer", tier: "L", blocks: [{{ file: "a.py", start_line: 1, end_line: 1, text: "1: x = 1" }}] }};
    }},
  }};
  const [readOut, revOut] = await Promise.all([
    executeApprenticeRead({{ repo: td, files: ["a.py"], task: "check a" }}, {{ cwd: td, worker, policy, allowBurstAutoEnqueue: true }}),
    executeApprenticeReview({{ repo: td, files: ["b.py"], focus: "gpu+tests:tests/t.py" }}, {{ cwd: td, worker, policy, allowBurstAutoEnqueue: true }}),
  ]);
  const soloRev = await executeApprenticeReview({{ repo: td, files: ["b.py"], focus: "gpu" }}, {{ cwd: td, worker, policy, allowBurstAutoEnqueue: true }});

  // 2) Cold-start race: review + read launched before calibration settles -> 1 inline, 1 async
  const coldPolicy = new SessionPolicy();
  coldPolicy.setModel({{ provider: "local-8081", id: "primary", baseUrl: "http://127.0.0.1:8081/v1", contextWindow: 524288 }});
  let resolveCal;
  coldPolicy.setCalibrationWaiter(new Promise((r) => {{ resolveCal = r; }}));
  const pColdRev = executeApprenticeReview({{ repo: td, files: ["b.py"], focus: "gpu" }}, {{ cwd: td, worker, policy: coldPolicy, allowBurstAutoEnqueue: true }});
  const pColdRead = executeApprenticeRead({{ repo: td, files: ["a.py"], task: "check" }}, {{ cwd: td, worker, policy: coldPolicy, allowBurstAutoEnqueue: true }});
  await new Promise((r) => setTimeout(r, 15));
  coldPolicy.recordWorkerResult({{ status: "ok", tier: "L", profile: SPLIT_PROFILE }});
  resolveCal();
  const [coldRev, coldRead] = await Promise.all([pColdRev, pColdRead]);

  // 3) Track-2 mid-run defect delivery at turn_end + 0-tool followUp + stale-edit pruning
  const notifs = [], sent = [];
  let seq = 0;
  const t2Worker = {{
    onNotification: (fn) => {{ notifs.push(fn); return () => {{}}; }},
    onExit: () => () => {{}},
    callTool: async (name, args) => {{
      if (name === "apprentice_review") return {{ status: "submitted", job_id: `SPEC-${{++seq}}` }};
      if (name === "apprentice_runtime" && args.action === "collect") {{
        const out = {{}};
        for (const id of (args.job_ids || [])) out[id] = {{ status: "ok", verdict: "failed", gpu_review: {{ findings: ["BUG: null deref at a.py:12"] }} }};
        return {{ status: "ok", results: out }};
      }}
      return {{ status: "ok" }};
    }},
  }};
  const coord = new AsyncCoordinator({{
    worker: t2Worker, policy,
    sendMessage: (msg, opts) => sent.push({{ msg, opts }}),
    onStatusChange: () => {{}},
    turnBoundaryCoalescing: true, debounceMs: 10, coalesceMs: 10, fallbackPollMs: 0,
  }});
  const fA = path.join(td, "a.py");
  coord.onAgentStart();
  fs.writeFileSync(fA, "x = 10\\n".repeat(10));
  coord.onCodeFileEdited(fA, td);
  await new Promise((r) => setTimeout(r, 60));
  for (const fn of notifs) fn({{ method: "notifications/apprentice/job_done", params: {{ job_id: `SPEC-${{seq}}`, status: "done" }} }});
  await new Promise((r) => setTimeout(r, 25));
  const midAlertBadge = coord.statusBadge();
  const midTe = await coord.onTurnEnd({{ toolResults: [{{}}], entries: [], outcome: "completed" }});
  const nextTurnCount = sent.filter((s) => s.opts?.deliverAs === "nextTurn").length;

  // 0-tool turn_end with buffered Track-2 alert -> wakes via followUp
  fs.writeFileSync(fA, "x = 20\\n".repeat(10));
  coord.onCodeFileEdited(fA, td);
  await new Promise((r) => setTimeout(r, 60));
  for (const fn of notifs) fn({{ method: "notifications/apprentice/job_done", params: {{ job_id: `SPEC-${{seq}}`, status: "done" }} }});
  await new Promise((r) => setTimeout(r, 25));
  await coord.onTurnEnd({{ toolResults: [], entries: [], outcome: "completed" }});
  const endAlertMsg = sent[sent.length - 1];

  // Adversarial stale re-edit BEFORE turn_end -> must prune buffered alert
  fs.writeFileSync(fA, "x = 30\\n".repeat(10));
  coord.onCodeFileEdited(fA, td);
  await new Promise((r) => setTimeout(r, 60));
  for (const fn of notifs) fn({{ method: "notifications/apprentice/job_done", params: {{ job_id: `SPEC-${{seq}}`, status: "done" }} }});
  await new Promise((r) => setTimeout(r, 25));
  fs.writeFileSync(fA, "x = 31\\n".repeat(10));
  coord.onCodeFileEdited(fA, td);
  const staleTe = await coord.onTurnEnd({{ toolResults: [{{}}], entries: [], outcome: "completed" }});
  coord.dispose();

  // 4) waterFillCaps sanity check
  const wfCaps = waterFillCaps([1000, 10000, 10000], 11001);

  console.log(JSON.stringify({{
    callOrder: callOrder.slice(0, 2),
    readInline: !readOut.submittedJobId,
    revBurstJob: revOut.submittedJobId || null,
    revAutoBurst: Boolean(revOut.autoEnqueuedBurst),
    revBadge: revOut.badge,
    soloRevInline: !soloRev.submittedJobId,
    coldSplitOk: !coldRev.submittedJobId && Boolean(coldRead.submittedJobId),
    midAlertBadge,
    midAlertDelivered: Boolean(midTe?.entries?.some((e) => String(e.content).includes("null deref"))),
    nextTurnCount,
    endAlertDeliverAs: endAlertMsg?.opts?.deliverAs || null,
    endAlertHasBug: Boolean(endAlertMsg?.msg?.content?.includes("null deref")),
    staleAlertPruned: staleTe === undefined,
    wfCaps,
    anySteer: sent.some((s) => s.opts?.deliverAs === "steer"),
  }}));
}} finally {{
  fs.rmSync(td, {{ recursive: true, force: true }});
}}
""")
        self.assertEqual(res["callOrder"], [
            {"name": "apprentice_read", "async_job": False},
            {"name": "apprentice_review", "async_job": True},
        ])
        self.assertTrue(res["readInline"])
        self.assertEqual(res["revBurstJob"], "REV-BURST-1")
        self.assertTrue(res["revAutoBurst"])
        self.assertIn("apprentice:async(burst)", res["revBadge"])
        self.assertTrue(res["soloRevInline"])
        self.assertTrue(res["coldSplitOk"])
        self.assertEqual(res["midAlertBadge"], "⚠ 1 issue(s)")
        self.assertTrue(res["midAlertDelivered"])
        self.assertEqual(res["nextTurnCount"], 0)
        self.assertEqual(res["endAlertDeliverAs"], "followUp")
        self.assertTrue(res["endAlertHasBug"])
        self.assertTrue(res["staleAlertPruned"])
        self.assertEqual(res["wfCaps"], [1000, 5001, 5000])
        self.assertFalse(res["anySteer"])

    def test_08_local_small_batch_fast_read_and_cloud_isolation(self) -> None:
        """Local high-ctx <=16KB apprentice_read returns verbatim #L lines with 0 worker calls; >16KB, cloud, explicit mode, logs, globs, binaries, and unsliced read() stay guarded."""
        res = _run_node(f"""
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {{ SessionPolicy }} from "{(REPO_ROOT / 'clients/pi/policy.ts').as_posix()}";
import {{ executeApprenticeRead, executeSmartRead }} from "{(REPO_ROOT / 'clients/pi/read-core.ts').as_posix()}";

const td = fs.mkdtempSync(path.join(os.tmpdir(), "pi-fast-batch-"));
try {{
  fs.mkdirSync(path.join(td, "specs"), {{ recursive: true }});
  fs.writeFileSync(path.join(td, "RELEASE_SUMMARY.md"), "Release v2.1\\n".repeat(30));
  fs.writeFileSync(path.join(td, "specs/firmware_defaults.json"), '{{"max_temp": 85}}\\n'.repeat(12));
  fs.writeFileSync(path.join(td, "specs/hardware_spec.md"), "Line spec voltage=24V\\n".repeat(480)); // ~10.6KB
  fs.writeFileSync(path.join(td, "big.py"), "def fn(x): return x + 1  # pad0123456789\\n".repeat(500)); // ~20.5KB
  fs.writeFileSync(path.join(td, "run.log"), "ERROR failure\\n".repeat(100));
  fs.writeFileSync(path.join(td, "bin.dat"), Buffer.from([0x61, 0x00, 0x62, 0x0a]));
  fs.writeFileSync(path.join(td, ".env"), "SECRET=123\\n");

  const localPol = new SessionPolicy(path.join(td, ".cache-l"));
  localPol.setModel({{ provider: "local-8081", id: "primary", baseUrl: "http://127.0.0.1:8081/v1", contextWindow: 524288 }});
  localPol.recordWorkerResult({{ status: "ok", tier: "L", profile: {{ state: "ONLINE_READY", tier: "L", api_url: "http://127.0.0.1:8080/v1", effective_slots: 1 }} }});

  const cloudPol = new SessionPolicy(path.join(td, ".cache-c"));
  cloudPol.setModel({{ provider: "anthropic", id: "claude-opus", baseUrl: "https://api.anthropic.com", contextWindow: 200000 }});

  let workerCalls = 0;
  const worker = {{
    callTool: async (_name, args) => {{
      workerCalls++;
      return {{ status: "ok", mode: args.mode === "outline" ? "outline" : "answer", tier: "L", blocks: [{{ file: String(args.files?.[0] || "f"), lines: "L1-L2", text: "1: ok" }}] }};
    }},
  }};

  const batch = await executeApprenticeRead({{ files: ["RELEASE_SUMMARY.md", "specs/firmware_defaults.json", "specs/hardware_spec.md", "RELEASE_SUMMARY.md"], task: "verify specs" }}, {{ cwd: td, worker, policy: localPol }});
  const afterLocalSmall = workerCalls;

  const big = await executeApprenticeRead({{ files: ["big.py"], task: "audit" }}, {{ cwd: td, worker, policy: localPol }});
  const cloud = await executeApprenticeRead({{ files: ["RELEASE_SUMMARY.md", "specs/firmware_defaults.json", "specs/hardware_spec.md"], task: "verify specs" }}, {{ cwd: td, worker, policy: cloudPol }});
  const unsliced = await executeSmartRead({{ path: "specs/hardware_spec.md" }}, {{ cwd: td, worker, policy: localPol }});
  const expMode = await executeApprenticeRead({{ files: ["RELEASE_SUMMARY.md"], task: "x", mode: "outline" }}, {{ cwd: td, worker, policy: localPol }});
  const logRead = await executeApprenticeRead({{ files: ["run.log"], task: "err" }}, {{ cwd: td, worker, policy: localPol }});
  const binRead = await executeApprenticeRead({{ files: ["bin.dat"], task: "x" }}, {{ cwd: td, worker, policy: localPol }});
  const globRead = await executeApprenticeRead({{ files: ["specs/*.md"], task: "x" }}, {{ cwd: td, worker, policy: localPol }});
  let envBlocked = false;
  try {{ await executeApprenticeRead({{ files: [".env"], task: "x" }}, {{ cwd: td, worker, policy: localPol }}); }}
  catch (e) {{ envBlocked = String(e).includes("APPRENTICE_SECURITY_BLOCKED"); }}

  console.log(JSON.stringify({{
    afterLocalSmall,
    batchMode: batch.mode,
    batchRoute: batch.telemetry?.route,
    batchHeaders: (batch.text.match(/^--- /gm) || []).length,
    batchHasLineNums: batch.text.includes("1: Release v2.1") && batch.text.includes("480: Line spec voltage=24V"),
    bigMode: big.mode,
    cloudMode: cloud.mode,
    unslicedRoute: unsliced.kind === "text" ? unsliced.route : unsliced.kind,
    expMode: expMode.mode,
    logMode: logRead.mode,
    binMode: binRead.mode,
    globMode: globRead.mode,
    totalWorkerCalls: workerCalls,
    envBlocked,
  }}));
}} finally {{
  fs.rmSync(td, {{ recursive: true, force: true }});
}}
""")
        self.assertEqual(res["afterLocalSmall"], 0)
        self.assertEqual(res["batchMode"], "fast_batch")
        self.assertEqual(res["batchRoute"], "fast_batch")
        self.assertEqual(res["batchHeaders"], 3)
        self.assertTrue(res["batchHasLineNums"])
        self.assertNotEqual(res["bigMode"], "fast_batch")
        self.assertNotEqual(res["cloudMode"], "fast_batch")
        self.assertEqual(res["unslicedRoute"], "worker")
        self.assertEqual(res["expMode"], "outline")
        self.assertNotEqual(res["logMode"], "fast_batch")
        self.assertNotEqual(res["binMode"], "fast_batch")
        self.assertNotEqual(res["globMode"], "fast_batch")
        self.assertEqual(res["totalWorkerCalls"], 7)
        self.assertTrue(res["envBlocked"])


if __name__ == "__main__":
    unittest.main()
