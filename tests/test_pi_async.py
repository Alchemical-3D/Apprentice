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


if __name__ == "__main__":
    unittest.main()
