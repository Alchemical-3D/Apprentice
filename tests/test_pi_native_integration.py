"""Unit and integration tests for the Pi-native Apprentice client (`clients/pi/`)."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PI_DIR = REPO_ROOT / "clients" / "pi"


def _load_installer():
    spec = importlib.util.spec_from_file_location("apprentice_installer_pi", REPO_ROOT / "scripts" / "install.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["apprentice_installer_pi"] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_node_script(script: str, *, env: dict[str, str] | None = None, timeout: int = 30) -> dict:
    node_bin = shutil.which("node")
    if not node_bin:
        raise unittest.SkipTest("node binary not available")
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        env=env or os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Node script failed (rc={proc.returncode})\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return json.loads(lines[-1])


class TestPiInstaller(unittest.TestCase):
    def test_pi_install_inspect_sync_uninstall_roundtrip(self) -> None:
        inst = _load_installer()
        self.assertIn("pi", inst.VALID_CLIENTS)

        with tempfile.TemporaryDirectory(prefix="ut_pi_inst_") as td:
            root = Path(td).resolve()
            fake_home = root / "home"
            fake_cwd = root / "cwd"
            fake_home.mkdir()
            fake_cwd.mkdir()
            env = {
                **os.environ,
                "HOME": str(fake_home),
                "USERPROFILE": str(fake_home),
                "APPRENTICE_CACHE_DIR": str(root / "cache"),
                "TMPDIR": str(root),
            }

            # 1) --client all must NOT include pi
            proc_all = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--client", "all", "--bundle"],
                capture_output=True, text=True, env=env, cwd=str(fake_cwd), timeout=15, check=False,
            )
            self.assertEqual(proc_all.returncode, 0, proc_all.stderr)
            all_clients = [b["client"] for b in json.loads(proc_all.stdout)["bundles"]]
            self.assertEqual(all_clients, ["antigravity", "claude", "cursor"])

            # 2) --client pi --bundle builds cleanly without touching disk
            proc_b = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--client", "pi", "--bundle"],
                capture_output=True, text=True, env=env, cwd=str(fake_cwd), timeout=15, check=False,
            )
            self.assertEqual(proc_b.returncode, 0, proc_b.stderr)
            bdata = json.loads(proc_b.stdout)
            self.assertEqual(bdata["client"], "pi")
            self.assertIn("index.ts", bdata["files"])
            self.assertIn("runtime-config.json", bdata["files"])
            self.assertIn("plugin.json", bdata["files"])
            self.assertNotIn("mcp_config.json", bdata["files"])
            dst = inst._default_target("pi", home=fake_home, cwd=fake_cwd)
            self.assertEqual(dst, fake_home / ".pi" / "agent" / "extensions" / "apprentice")
            self.assertFalse(dst.exists())

            # 3) Install + idempotency
            proc_i1 = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--client", "pi"],
                capture_output=True, text=True, env=env, cwd=str(fake_cwd), timeout=15, check=False,
            )
            self.assertEqual(proc_i1.returncode, 0, proc_i1.stderr)
            self.assertTrue(dst.is_dir())
            inode = dst.stat().st_ino
            rt_cfg = json.loads((dst / "runtime-config.json").read_text(encoding="utf-8"))
            self.assertEqual(rt_cfg["repo_root"], REPO_ROOT.resolve().as_posix())

            proc_i2 = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--client", "pi"],
                capture_output=True, text=True, env=env, cwd=str(fake_cwd), timeout=15, check=False,
            )
            self.assertEqual(proc_i2.returncode, 0, proc_i2.stderr)
            self.assertIn("already in sync", proc_i2.stdout)

            # 4) --inspect + drift + --sync-installed preserves inode
            ins = json.loads(subprocess.check_output(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--inspect"],
                text=True, env=env, cwd=str(fake_cwd), timeout=15,
            ))
            self.assertEqual([c["client"] for c in ins["installed_clients"]], ["pi"])
            self.assertTrue(ins["installed_clients"][0]["in_sync"])

            (dst / "index.ts").write_text("// drifted\n", encoding="utf-8")
            (dst / "stale.tmp").write_text("stale\n", encoding="utf-8")
            proc_sync = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--sync-installed"],
                capture_output=True, text=True, env=env, cwd=str(fake_cwd), timeout=15, check=False,
            )
            self.assertEqual(proc_sync.returncode, 0, proc_sync.stderr)
            self.assertEqual(dst.stat().st_ino, inode)
            self.assertFalse((dst / "stale.tmp").exists())

            # 5) Dangerous parent dirs blocked
            for bad_dir in (
                fake_home / ".pi",
                fake_home / ".pi" / "agent",
                fake_home / ".pi" / "agent" / "extensions",
            ):
                with self.assertRaises(inst.InstallSafetyError):
                    inst.validate_target_dir(bad_dir, repo_root=REPO_ROOT, home=fake_home, cwd=fake_cwd)

            # 6) --uninstall removes extension dir cleanly
            proc_u = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--client", "pi", "--uninstall"],
                capture_output=True, text=True, env=env, cwd=str(fake_cwd), timeout=15, check=False,
            )
            self.assertEqual(proc_u.returncode, 0, proc_u.stderr)
            self.assertFalse(dst.exists())

    def test_pi_source_portability_no_hardcoded_host_paths_or_models(self) -> None:
        forbidden_tokens = [
            Path.home().as_posix().lower(),
            "swift-qwen4",
            "homunculus",
            "pi-mcp-adapter",
            "0000:03:00",
        ]
        for ts_file in sorted(PI_DIR.glob("*.ts")):
            text = ts_file.read_text(encoding="utf-8").lower()
            for tok in forbidden_tokens:
                self.assertNotIn(tok, text, f"Portability violation in {ts_file.name}: found {tok!r}")


class TestPiRuntimeAndGuards(unittest.TestCase):
    def test_security_firewall_and_bash_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ut_pi_sec_") as td:
            ws = Path(td).resolve() / "ws"
            outside = Path(td).resolve() / "outside"
            ws.mkdir()
            outside.mkdir()
            (ws / "good.py").write_text("print('ok')\n", encoding="utf-8")
            (ws / ".env").write_text("SECRET=1\n", encoding="utf-8")
            (ws / ".env.local").write_text("SECRET=2\n", encoding="utf-8")
            (ws / "tls.pem").write_text("PEM\n", encoding="utf-8")
            (ws / "tls.key").write_text("KEY\n", encoding="utf-8")
            (ws / "id_ed25519").write_text("SSH\n", encoding="utf-8")
            (ws / "id_rsa").write_text("SSH\n", encoding="utf-8")
            (ws / "client_secret_123.json").write_text("{}\n", encoding="utf-8")
            (ws / "auth.json").write_text("{}\n", encoding="utf-8")
            (ws / "part.step").write_text("ISO-10303\n", encoding="utf-8")
            (outside / "outside.txt").write_text("escape\n", encoding="utf-8")
            (ws / "link_to_env.txt").symlink_to(ws / ".env")
            (ws / "link_escape.txt").symlink_to(outside / "outside.txt")
            (ws / "cyc_a").symlink_to(ws / "cyc_b")
            (ws / "cyc_b").symlink_to(ws / "cyc_a")

            script = f"""
            import {{ checkPathSecurity, checkBashCommand }} from {json.dumps(str(PI_DIR / "security.ts"))};
            const cwd = {json.dumps(str(ws))};
            const blockedPaths = [
              ".env", ".env.local", "tls.pem", "tls.key", "id_ed25519", "id_rsa",
              "client_secret_123.json", "auth.json", "part.step",
              "link_to_env.txt", "link_escape.txt", "cyc_a"
            ];
            const pathResults = Object.fromEntries(blockedPaths.map(p => [p, checkPathSecurity(p, cwd)]));
            const allowedGood = checkPathSecurity("good.py", cwd);
            const bashBlocked = [
              "curl -s http://127.0.0.1:8080/v1/models",
              "http GET http://127.0.0.1:8080/v1/models",
              "wget http://localhost:11434/api/tags",
              "curl http://127.0.0.1:1234/v1/models",
              "wc -c good.py",
              "stat -c %s good.py"
            ].map(c => checkBashCommand(c));
            const bashAllowed = [
              "pytest -q tests/",
              "git diff | wc -l",
              "ls -la",
              "python3 -m unittest",
              "python3 -B -m apprentice compare-models --probe --api-url http://127.0.0.1:8080/v1 --out /tmp/a.json",
              "python3 -B bench.py run --api-url http://127.0.0.1:8080/v1"
            ].map(c => checkBashCommand(c));
            console.log(JSON.stringify({{ pathResults, allowedGood, bashBlocked, bashAllowed }}));
            """
            res = _run_node_script(script)
            for p, reason in res["pathResults"].items():
                self.assertIsNotNone(reason, f"Expected {p} to be blocked")
            self.assertIsNone(res["allowedGood"])
            for idx, reason in enumerate(res["bashBlocked"]):
                self.assertIsNotNone(reason, f"Expected bashBlocked[{idx}] to be blocked")
            for idx, reason in enumerate(res["bashAllowed"]):
                self.assertIsNone(reason, f"Expected bashAllowed[{idx}] to be allowed, got {reason}")

    def test_warm_worker_read_sieve_policy_and_crash_recovery(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ut_pi_rt_") as td:
            root = Path(td).resolve()
            ws = root / "ws"
            cache_dir = root / "pi-cache"
            ws.mkdir()

            # Small (<4KB) file
            (ws / "small.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            # Large (>=4KB) Python file
            big_lines = [f"def fn_{i}(x: int) -> int:\n    return x + {i}\n" for i in range(180)]
            (ws / "big.py").write_text("\n".join(big_lines), encoding="utf-8")
            # Large (>=4KB) secret file (must be blocked BEFORE worker)
            (ws / "auth.json").write_text("{" + '"k": "' + ("x" * 5000) + '"}\n', encoding="utf-8")
            # Binary file
            (ws / "blob.bin").write_bytes(b"\x00\x01\x02\x03" * 2048)
            # Synthetic 250KB log with buried failure near line 50
            log_lines = [f"[INFO] step {i} completed ok" for i in range(6000)]
            log_lines[50] = "FAILED tests/test_core.py::test_buried_bug - AssertionError: expected 42 got 0"
            log_lines[51] = "E       AssertionError: expected 42 got 0"
            big_log = root / "huge_bash.log"
            big_log.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

            script = f"""
            import fs from "node:fs";
            import path from "node:path";
            import {{ ApprenticeWorker }} from {json.dumps(str(PI_DIR / "worker.ts"))};
            import {{ SessionPolicy }} from {json.dumps(str(PI_DIR / "policy.ts"))};
            import {{ executeSmartRead }} from {json.dumps(str(PI_DIR / "read-core.ts"))};
            import {{ BashHookManager }} from {json.dumps(str(PI_DIR / "bash-hook.ts"))};

            const cwd = {json.dumps(str(ws))};
            const cacheDir = {json.dumps(str(cache_dir))};
            const worker = new ApprenticeWorker({{
              repoRoot: {json.dumps(str(REPO_ROOT))},
              pythonBin: {json.dumps(sys.executable)},
              cacheDir,
            }});
            const policy = new SessionPolicy(cacheDir);
            const bash = new BashHookManager("ut-sess-01");

            try {{
              // 1) Model policy switching: local -> light -> mid_deep -> 0gpu
              policy.setModel({{ provider: "local-8080", id: "qwen", baseUrl: "http://127.0.0.1:8080/v1", reasoning: true }});
              const gateLocal = policy.effectiveGpuAllowed();
              const statusLocal = policy.formatStatus();

              policy.setModel({{ provider: "anthropic", id: "claude-haiku-4-5", baseUrl: "https://api.anthropic.com" }});
              const gateLight = policy.effectiveGpuAllowed();
              const hostGateLight = JSON.parse(fs.readFileSync(path.join(cacheDir, "sessions", "_host_gate.json"), "utf8"));

              policy.setModel({{ provider: "anthropic", id: "claude-opus-4-6", baseUrl: "https://api.anthropic.com", reasoning: true }});
              const gateDeep = policy.effectiveGpuAllowed();

              policy.setUserOverride("0gpu");
              const gateUser0gpu = policy.effectiveGpuAllowed();

              // 2) <4KB fast-path read (worker not even spawned yet!)
              const preWorkerRunning = worker.health().running;
              const smallRes = await executeSmartRead({{ path: "small.py" }}, {{ cwd, worker, policy }});
              const postSmallWorkerRunning = worker.health().running;

              // 3) Bounded <=4KB offset+limit slice on >=4KB file (still fast-path!)
              const sliceRes = await executeSmartRead({{ path: "big.py", offset: 1, limit: 6 }}, {{ cwd, worker, policy }});

              // 4) Secret >=4KB file blocked BEFORE worker
              let authErr = "";
              try {{
                await executeSmartRead({{ path: "auth.json" }}, {{ cwd, worker, policy }});
              }} catch (e) {{
                authErr = e.message;
              }}

              // 5) Binary file notice
              const binRes = await executeSmartRead({{ path: "blob.bin" }}, {{ cwd, worker, policy }});

              // 6) >=4KB file routed via warm worker (outline)
              const bigRes = await executeSmartRead({{ path: "big.py" }}, {{ cwd, worker, policy }});
              const pid1 = worker.health().pid;

              // 7) Crash worker mid-session -> verify transparent respawn & recovery
              process.kill(pid1, "SIGKILL");
              await new Promise(r => setTimeout(r, 80));
              const pingAfterCrash = await worker.ping();
              const pid2 = worker.health().pid;

              // 8) 250KB bash output via details.fullOutputPath -> spill 0600 + 0-GPU sieve retains buried failure
              const sieveRes = await bash.handleToolResult(
                {{
                  input: {{ command: "pytest -v" }},
                  content: [{{ type: "text", text: "tail only...\\nCommand exited with code 1" }}],
                  details: {{ fullOutputPath: {json.dumps(str(big_log))} }},
                  structuredContent: {{ output: "tail", truncated: true, exit_code: 1, wall_time_seconds: 1.2 }},
                  isError: true,
                }},
                {{ worker, policy }},
              );
              const spillMode = fs.statSync(sieveRes.logPath).mode & 0o777;
              const spillDir = bash.getSpillDir();
              bash.cleanup();
              const spillCleaned = !fs.existsSync(spillDir);

              // 9) Stop worker and verify PID dead
              await worker.stop();
              let pid2Alive = false;
              try {{ process.kill(pid2, 0); pid2Alive = true; }} catch {{ pid2Alive = false; }}

              console.log(JSON.stringify({{
                gateLocal, statusLocal, gateLight, hostGateLight, gateDeep, gateUser0gpu,
                preWorkerRunning, postSmallWorkerRunning,
                smallRoute: smallRes.route, smallText: smallRes.text,
                sliceRoute: sliceRes.route, sliceHasFn0: sliceRes.text.includes("def fn_0"),
                authErr,
                binRoute: binRes.route,
                bigRoute: bigRes.route, bigSaved: bigRes.savedTokens, bigHasFn0: bigRes.text.includes("fn_0"),
                pid1, pid2, respawned: pid1 !== pid2 && pid2 > 0, pingAfterCrash,
                sieveHasBuried: sieveRes.content[0].text.includes("test_buried_bug"),
                sieveHasPointer: sieveRes.content[0].text.includes("cmd-1.log"),
                sieveHasExit: sieveRes.content[0].text.includes("exited with code 1"),
                spillMode, spillCleaned, pid2Alive,
                cacheExists: fs.existsSync(cacheDir),
              }}));
            }} finally {{
              bash.cleanup();
              await worker.stop();
            }}
            """
            res = _run_node_script(script)
            self.assertTrue(res["gateLocal"])
            self.assertFalse(res["gateLight"])
            self.assertFalse(res["hostGateLight"]["gpu_allowed"])
            self.assertEqual(res["hostGateLight"]["host_tier"], "light")
            self.assertTrue(res["gateDeep"])
            self.assertFalse(res["gateUser0gpu"])
            self.assertFalse(res["preWorkerRunning"])
            self.assertFalse(res["postSmallWorkerRunning"])
            self.assertEqual(res["smallRoute"], "fast_path")
            self.assertIn("def add", res["smallText"])
            self.assertEqual(res["sliceRoute"], "fast_slice")
            self.assertTrue(res["sliceHasFn0"])
            self.assertIn("APPRENTICE_SECURITY_BLOCKED", res["authErr"])
            self.assertEqual(res["binRoute"], "binary_notice")
            self.assertEqual(res["bigRoute"], "worker")
            self.assertGreater(res["bigSaved"], 0)
            self.assertTrue(res["bigHasFn0"])
            self.assertTrue(res["respawned"])
            self.assertTrue(res["sieveHasBuried"])
            self.assertTrue(res["sieveHasPointer"])
            self.assertTrue(res["sieveHasExit"])
            self.assertEqual(res["spillMode"], 0o600)
            self.assertTrue(res["spillCleaned"])
            self.assertFalse(res["pid2Alive"])
            self.assertTrue(res["cacheExists"])

    def test_abcd_badges_line_aware_bash_batch_read_and_post_edit_syntax_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            ws.mkdir()
            (ws / ".vscode").mkdir()
            cache_dir = Path(td) / "pi-cache-abcd"
            telem_cache = Path(td) / "pi-cache-telem"
            off_cache = Path(td) / "pi-cache-off"

            (ws / "small.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
            (ws / "warn.py").write_text('PAT = "\\d+"\n', encoding="utf-8")
            (ws / "bad.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
            (ws / "good.json").write_text('{"ok": true}\n', encoding="utf-8")
            (ws / "bom.json").write_text('\ufeff{"ok": true}\n', encoding="utf-8")
            (ws / "bad.json").write_text('{"broken": }\n', encoding="utf-8")
            (ws / "tsconfig.json").write_text('{\n  // JSONC comment\n  "compilerOptions": { "strict": true, }\n}\n', encoding="utf-8")
            (ws / ".vscode" / "settings.json").write_text('{\n  // editor comment\n  "editor.tabSize": 2,\n}\n', encoding="utf-8")
            (ws / "auth.json").write_text("{ broken secret json\n", encoding="utf-8")
            (ws / "doc_a.md").write_text(
                "# Assembly Guide\n\n## Hardware\nUse 4x brass heatset inserts (OD 5.0mm).\n"
                + ("Assembly filler detail line.\n" * 160),
                encoding="utf-8",
            )
            (ws / "doc_b.md").write_text(
                "# Bill of Materials\n\n## Fasteners\n- 4x heatset inserts (OD 4.6mm)\n"
                + ("BOM filler table row.\n" * 160),
                encoding="utf-8",
            )

            script = f"""
            import fs from "node:fs";
            import {{ ApprenticeWorker }} from {json.dumps(str(PI_DIR / "worker.ts"))};
            import {{ SessionPolicy }} from {json.dumps(str(PI_DIR / "policy.ts"))};
            import {{ checkEditedFileSyntax, executeApprenticeRead, executeSmartRead }} from {json.dumps(str(PI_DIR / "read-core.ts"))};
            import {{ BashHookManager }} from {json.dumps(str(PI_DIR / "bash-hook.ts"))};

            const cwd = {json.dumps(str(ws))};
            const cacheDir = {json.dumps(str(cache_dir))};
            const telemCache = {json.dumps(str(telem_cache))};
            const offCache = {json.dumps(str(off_cache))};
            const worker = new ApprenticeWorker({{ repoRoot: {json.dumps(str(REPO_ROOT))}, pythonBin: {json.dumps(sys.executable)}, cacheDir }});
            const telemWorker = new ApprenticeWorker({{ repoRoot: {json.dumps(str(REPO_ROOT))}, pythonBin: {json.dumps(sys.executable)}, cacheDir: telemCache }});
            const offWorker = new ApprenticeWorker({{ repoRoot: {json.dumps(str(REPO_ROOT))}, pythonBin: {json.dumps(sys.executable)}, cacheDir: offCache }});
            const policy = new SessionPolicy(cacheDir);
            policy.setUserOverride("0gpu");
            const bash = new BashHookManager("abcd-sid");
            try {{
              // A) Collapsed badge presence: undefined on <4KB fast-path, populated on >=4KB worker read & batch read
              const smallRes = await executeSmartRead({{ path: "small.py" }}, {{ cwd, worker, policy }});
              const docARes = await executeSmartRead({{ path: "doc_a.md" }}, {{ cwd, worker, policy }});

              // B) Line-aware bash sieve guard: 45L+NL passes intact, 46L+NL sieves, 14KB 2L force-sieves
              const lines45 = Array.from({{ length: 45 }}, (_, i) => `src/f_${{i}}.py:${{i + 1}}: ` + "x".repeat(100)).join("\\n") + "\\n";
              const lines46 = Array.from({{ length: 46 }}, (_, i) => `src/f_${{i}}.py:${{i + 1}}: ` + "x".repeat(100)).join("\\n") + "\\n";
              const blob14k = "a".repeat(7200) + "\\n" + "b".repeat(7200) + "\\n";
              const b45 = await bash.handleToolResult({{ input: {{ command: "rg x" }}, content: [{{ type: "text", text: lines45 }}], isError: false }}, {{ worker, policy }});
              const b46 = await bash.handleToolResult({{ input: {{ command: "rg x" }}, content: [{{ type: "text", text: lines46 }}], isError: false }}, {{ worker, policy }});
              const b14k = await bash.handleToolResult({{ input: {{ command: "cat min.json" }}, content: [{{ type: "text", text: blob14k }}], isError: false }}, {{ worker, policy }});

              // C) Multi-file batch read + empty-extract outline upgrade + explicit extract + OFF mode + empty/missing errors
              const batchHit = await executeApprenticeRead({{ files: ["doc_a.md", "doc_b.md"], task: "heatset" }}, {{ cwd, worker, policy }});
              const batchAbstract = await executeApprenticeRead({{ files: ["doc_a.md", "doc_b.md"], task: "find contradictions across these docs" }}, {{ cwd, worker, policy }});
              const batchExplicitMiss = await executeApprenticeRead({{ files: ["doc_a.md", "doc_b.md"], mode: "extract", task: "zz_missing_999" }}, {{ cwd, worker, policy }});

              let emptyErr = "";
              try {{ await executeApprenticeRead({{ files: [] }}, {{ cwd, worker, policy }}); }} catch (e) {{ emptyErr = e.message; }}
              let missingErr = "";
              try {{ await executeApprenticeRead({{ files: ["no_such_file_999.md"] }}, {{ cwd, worker, policy }}); }} catch (e) {{ missingErr = e.message; }}

              policy.setUserOverride("off");
              const batchOff = await executeApprenticeRead({{ files: ["doc_a.md"] }}, {{ cwd, worker: offWorker, policy }});
              const offWorkerStarted = offWorker.health().running;
              policy.setUserOverride("0gpu");

              // D) Silent-when-clean post-edit syntax guard (JSON, BOM, JSONC exempt, warm worker RPC .py, 0 telemetry!)
              const dGoodJson = await checkEditedFileSyntax("good.json", {{ cwd, worker }});
              const dBomJson = await checkEditedFileSyntax("bom.json", {{ cwd, worker }});
              const dTsconfig = await checkEditedFileSyntax("tsconfig.json", {{ cwd, worker }});
              const dVscode = await checkEditedFileSyntax(".vscode/settings.json", {{ cwd, worker }});
              const dBadJson = await checkEditedFileSyntax("bad.json", {{ cwd, worker }});
              const dSecretJson = await checkEditedFileSyntax("auth.json", {{ cwd, worker }});
              const dGoodPy = await checkEditedFileSyntax("small.py", {{ cwd, worker: telemWorker }});
              const dWarnPy = await checkEditedFileSyntax("warn.py", {{ cwd, worker: telemWorker }});
              const dBadPy = await checkEditedFileSyntax("bad.py", {{ cwd, worker: telemWorker }});
              const telemFiles = fs.existsSync(telemCache) ? fs.readdirSync(telemCache).filter((f) => f.includes("telemetry")) : [];

              console.log(JSON.stringify({{
                smallBadge: smallRes.badge ?? null,
                docABadge: docARes.badge ?? null,
                b45Sieved: Boolean(b45),
                b46Sieved: Boolean(b46),
                b14kSieved: Boolean(b14k),
                batchHitBadge: batchHit.badge,
                batchHitBoth: batchHit.text.includes("5.0mm") && batchHit.text.includes("4.6mm"),
                batchAbstractMode: batchAbstract.mode,
                batchAbstractHeadings: batchAbstract.text.includes("Hardware") && batchAbstract.text.includes("Fasteners"),
                batchExplicitMode: batchExplicitMiss.mode,
                batchExplicitZero: batchExplicitMiss.text.includes("0 verbatim block"),
                emptyErr, missingErr,
                batchOffMode: batchOff.mode,
                offWorkerStarted,
                dGoodJson, dBomJson, dTsconfig, dVscode, dBadJson, dSecretJson,
                dGoodPy, dWarnPy, dBadPy, telemFiles,
              }}));
            }} finally {{
              bash.cleanup();
              await worker.stop();
              await telemWorker.stop();
              await offWorker.stop();
            }}
            """
            res = _run_node_script(script)
            self.assertIsNone(res["smallBadge"])
            self.assertIn("apprentice:outline", res["docABadge"])
            self.assertFalse(res["b45Sieved"])
            self.assertTrue(res["b46Sieved"])
            self.assertTrue(res["b14kSieved"])
            self.assertIn("apprentice:extract", res["batchHitBadge"])
            self.assertTrue(res["batchHitBoth"])
            self.assertEqual(res["batchAbstractMode"], "outline")
            self.assertTrue(res["batchAbstractHeadings"])
            self.assertEqual(res["batchExplicitMode"], "extract")
            self.assertTrue(res["batchExplicitZero"])
            self.assertIn("non-empty", res["emptyErr"])
            self.assertTrue(bool(res["missingErr"]))
            self.assertEqual(res["batchOffMode"], "off")
            self.assertFalse(res["offWorkerStarted"])
            self.assertIsNone(res["dGoodJson"])
            self.assertIsNone(res["dBomJson"])
            self.assertIsNone(res["dTsconfig"])
            self.assertIsNone(res["dVscode"])
            self.assertIsNone(res["dSecretJson"])
            self.assertIn("[apprentice:check] JSON syntax error in bad.json", res["dBadJson"])
            self.assertIsNone(res["dGoodPy"])
            self.assertIsNone(res["dWarnPy"])
            self.assertIn("[apprentice:check] Python syntax error in bad.py:1:", res["dBadPy"])
            self.assertEqual(res["telemFiles"], [])

    def test_universal_sieve_verdict_jsonc_review_and_answer_header(self) -> None:
        from apprentice.extractors import sieve_log_bytes
        from apprentice.validators import run_deterministic_review_checks

        # 1) Sieve retains passing unittest OK / pytest passed verdicts without matching noisy [INFO] OK
        noisy_pass = (
            "test_01 ... ok\n"
            "Ran 6 tests in 0.001s\n\n"
            "OK\n"
            + ("[INFO] telemetry frame=0001 status=OK\n" * 400)
            + "=== 12 passed in 0.42s ===\n"
        ).encode("utf-8")
        sieved = sieve_log_bytes(noisy_pass, label="pass.log")
        joined = "\n".join(sieved["items"])
        self.assertIn("Ran 6 tests in 0.001s", joined)
        self.assertIn("L4: OK", joined)
        self.assertIn("=== 12 passed in 0.42s ===", joined)
        self.assertEqual(sieved["flagged_lines"], 0)
        self.assertEqual(len(sieved["steps"]), 3)  # Ran 6, OK, === 12 passed === (NOT the 400 [INFO] status=OK lines)

        # 2) Deterministic review checks exempt JSONC configs & BOM JSON while catching broken strict JSON
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".vscode").mkdir()
            ts_p = root / "tsconfig.json"
            vsc_p = root / ".vscode" / "settings.json"
            bom_p = root / "bom.json"
            bad_p = root / "defaults.json"
            ts_p.write_text('{\n  // JSONC comment\n  "compilerOptions": { "noEmit": true, }\n}\n', encoding="utf-8")
            vsc_p.write_text('{\n  // editor comment\n  "editor.tabSize": 2,\n}\n', encoding="utf-8")
            bom_p.write_text('\ufeff{"ok": true}\n', encoding="utf-8")
            bad_p.write_text('{"broken": }\n', encoding="utf-8")

            clean_chk = run_deterministic_review_checks(root, [ts_p, vsc_p, bom_p])
            self.assertTrue(clean_chk["ok"], f"JSONC/BOM should pass: {clean_chk}")
            self.assertEqual(clean_chk["json_errors"], [])

            bad_chk = run_deterministic_review_checks(root, [ts_p, bad_p])
            self.assertFalse(bad_chk["ok"])
            self.assertEqual([e["file"] for e in bad_chk["json_errors"]], ["defaults.json"])


if __name__ == "__main__":
    unittest.main()
