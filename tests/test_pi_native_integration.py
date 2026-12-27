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

    def test_zero_token_details_telemetry_emitted_on_reads_and_bash_sieve(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pi_telem_") as td:
            root = Path(td)
            ws = root / "ws"
            ws.mkdir()
            (ws / "tiny.py").write_text("x = 1\n", encoding="utf-8")
            (ws / "large.py").write_text(
                "\n".join(f"def fn_{i}(v):\n    return v + {i}\n" for i in range(180)) + "\n",
                encoding="utf-8",
            )
            cache_dir = root / "cache"
            script = f"""
import {{ pathToFileURL }} from "node:url";
const {{ ApprenticeWorker }} = await import(pathToFileURL({json.dumps(str(PI_DIR / 'worker.ts'))}).href);
const {{ SessionPolicy }} = await import(pathToFileURL({json.dumps(str(PI_DIR / 'policy.ts'))}).href);
const {{ executeSmartRead, executeApprenticeRead }} = await import(pathToFileURL({json.dumps(str(PI_DIR / 'read-core.ts'))}).href);
const {{ BashHookManager }} = await import(pathToFileURL({json.dumps(str(PI_DIR / 'bash-hook.ts'))}).href);

const worker = new ApprenticeWorker({{ repoRoot: {json.dumps(str(REPO_ROOT))}, pythonBin: {json.dumps(sys.executable)}, cacheDir: {json.dumps(str(cache_dir))} }});
const policy = new SessionPolicy({json.dumps(str(cache_dir))});
policy.setUserOverride("0gpu");
const bash = new BashHookManager("telem-test");
try {{
  const fast = await executeSmartRead({{ path: "tiny.py" }}, {{ cwd: {json.dumps(str(ws))}, worker, policy }});
  const big = await executeSmartRead({{ path: "large.py" }}, {{ cwd: {json.dumps(str(ws))}, worker, policy }});
  const batch = await executeApprenticeRead({{ files: ["large.py"], task: "fn_42" }}, {{ cwd: {json.dumps(str(ws))}, worker, policy }});
  const noisy = Array.from({{ length: 220 }}, (_, i) => `[INFO] step=${{i}} padding-0123456789abcdef`).join("\\n") + "\\nERROR: boom\\n";
  const sieved = await bash.handleToolResult(
    {{ input: {{ command: "pytest" }}, content: [{{ type: "text", text: noisy }}], isError: true }},
    {{ worker, policy }},
  );
  console.log(JSON.stringify({{
    fastBadge: fast.kind === "text" ? (fast.badge ?? null) : "img",
    fastTelemetry: fast.kind === "text" ? fast.telemetry : null,
    bigTelemetry: big.kind === "text" ? big.telemetry : null,
    batchTelemetry: batch.telemetry ?? null,
    sieveTelemetry: sieved?.telemetry ?? null,
  }}));
}} finally {{
  bash.cleanup();
  await worker.stop();
}}
"""
            res = _run_node_script(script)
            self.assertIsNone(res["fastBadge"])
            self.assertEqual(res["fastTelemetry"]["tool"], "read")
            self.assertEqual(res["fastTelemetry"]["route"], "fast_path")
            self.assertEqual(res["fastTelemetry"]["net_tokens_saved"], 0)
            self.assertGreater(res["fastTelemetry"]["raw_bytes"], 0)
            self.assertEqual(res["bigTelemetry"]["tool"], "read")
            self.assertEqual(res["bigTelemetry"]["route"], "worker")
            self.assertGreater(res["bigTelemetry"]["net_tokens_saved"], 100)
            self.assertEqual(res["batchTelemetry"]["tool"], "apprentice_read")
            self.assertGreater(res["batchTelemetry"]["net_tokens_saved"], 100)
            self.assertEqual(res["sieveTelemetry"]["tool"], "bash_sieve")
            self.assertEqual(res["sieveTelemetry"]["mode"], "sieve")
            self.assertGreater(res["sieveTelemetry"]["net_tokens_saved"], 100)
            self.assertGreater(res["sieveTelemetry"]["raw_bytes"], res["sieveTelemetry"]["out_bytes"])

    def test_0gpu_env_alias_and_answer_footer_fail_closed_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pi_gate_ftr_") as td:
            root = Path(td)
            cache_dir = root / "cache"
            script = f"""
import {{ pathToFileURL }} from "node:url";
const {{ SessionPolicy }} = await import(pathToFileURL({json.dumps(str(PI_DIR / 'policy.ts'))}).href);
const {{ executeApprenticeRead }} = await import(pathToFileURL({json.dumps(str(PI_DIR / 'read-core.ts'))}).href);

process.env.APPRENTICE_GPU_GATE = "0gpu";
const p0 = new SessionPolicy({json.dumps(str(cache_dir))});
p0.setModel({{ provider: "local-8081", id: "local-model", baseUrl: "http://127.0.0.1:8081/v1", reasoning: true }});
const gate0gpu = p0.effectiveGpuAllowed();
const label0gpu = p0.effectiveGateLabel();

process.env.APPRENTICE_GPU_GATE = "auto";
const pAuto = new SessionPolicy({json.dumps(str(cache_dir))});
pAuto.setModel({{ provider: "local-8081", id: "local-model", baseUrl: "http://127.0.0.1:8081/v1", reasoning: true }});

const mkFakeWorker = (resp) => ({{
  callTool: async () => resp,
}});

const verifiedOut = await executeApprenticeRead(
  {{ files: ["a.py"], task: "check", mode: "answer" }},
  {{
    cwd: {json.dumps(str(root))},
    policy: pAuto,
    worker: mkFakeWorker({{
      status: "ok", mode: "answer", tier: "L", coverage: "complete",
      blocks: [{{ file: "a.py", lines: "L1-L2", text: "1: x = 1" }}],
      grounding: {{ verified_count: 1, flagged_count: 0, verified_pct: 100 }},
      metrics: {{ net_tokens_saved: 500, elapsed_s: 0.5 }},
    }}),
  }},
);

const partialOut = await executeApprenticeRead(
  {{ files: ["a.py"], task: "check", mode: "answer" }},
  {{
    cwd: {json.dumps(str(root))},
    policy: pAuto,
    worker: mkFakeWorker({{
      status: "ok", mode: "answer", tier: "L", coverage: "partial",
      blocks: [{{ file: "a.py", lines: "L1-L2", text: "1: x = 1" }}],
      grounding: {{ verified_count: 1, flagged_count: 0, verified_pct: 100 }},
      metrics: {{ net_tokens_saved: 500, elapsed_s: 0.5 }},
    }}),
  }},
);

const flaggedOut = await executeApprenticeRead(
  {{ files: ["a.py"], task: "check", mode: "answer" }},
  {{
    cwd: {json.dumps(str(root))},
    policy: pAuto,
    worker: mkFakeWorker({{
      status: "ok", mode: "answer", tier: "L", coverage: "complete",
      blocks: [{{ file: "a.py", lines: "L1-L2", text: "1: x = 1" }}],
      grounding: {{ verified_count: 1, flagged_count: 1, verified_pct: 50 }},
      metrics: {{ net_tokens_saved: 500, elapsed_s: 0.5 }},
    }}),
  }},
);

console.log(JSON.stringify({{
  gate0gpu,
  label0gpu,
  verifiedText: verifiedOut.text,
  partialText: partialOut.text,
  flaggedText: flaggedOut.text,
}}));
"""
            res = _run_node_script(script)
            self.assertFalse(res["gate0gpu"])
            self.assertEqual(res["label0gpu"], "0-GPU(env)")
            self.assertIn("100% line-verified verbatim spans", res["verifiedText"])
            self.assertIn("partial/flagged coverage", res["partialText"])
            self.assertNotIn("100% line-verified", res["partialText"])
            self.assertIn("partial/flagged coverage", res["flaggedText"])
            self.assertNotIn("100% line-verified", res["flaggedText"])

    def test_calibration_waiter_sieve_header_and_tiny_file_full_expand(self) -> None:
        from apprentice.core import _expand_tiny_partial_blocks

        with tempfile.TemporaryDirectory(prefix="pi_rca_fixes_") as td:
            root = Path(td).resolve()
            ws = root / "ws"
            ws.mkdir()
            cache_dir = root / "cache"

            # 1) Tiny file partial block expansion + red-team (large/sliced/binary/secret redaction)
            tiny = ws / "spec.md"
            tiny.write_text("# Spec\nline2\nline3\nline4\n", encoding="utf-8")
            big = ws / "big.py"
            big.write_text("x = 1\n" * 400, encoding="utf-8")
            secret_like = ws / "note.md"
            fake_pat = "ghp_" + "a1b2c3d4" * 4 + "ef12"
            secret_like.write_text(f"# Note\ntoken={fake_pat}\nline3\n", encoding="utf-8")
            bin_file = ws / "data.bin"
            bin_file.write_bytes(b"\x00\x01\x02\xff\xfe")

            hunks = {
                "blocks": [
                    {"file": "spec.md", "lines": "L2-L3", "labels": ["spec-span"], "text": "2: line2\n3: line3"},
                    {"file": "big.py", "lines": "L1-L2", "labels": ["big-span"], "text": "1: x = 1\n2: x = 1"},
                    {"file": "note.md", "lines": "L1-L1", "labels": ["note-span"], "text": "1: # Note"},
                    {"file": "data.bin", "lines": "L1-L1", "labels": ["bin-span"], "text": "1: x"},
                ],
                "used_bytes": 120,
            }
            _expand_tiny_partial_blocks(
                hunks,
                [(tiny, None), (big, None), (secret_like, None), (bin_file, None)],
                ws,
                max_hunk_budget=4800,
            )
            by_file = {b["file"]: b for b in hunks["blocks"]}
            self.assertEqual(by_file["spec.md"]["lines"], "L1-L4")
            self.assertIn("4: line4", by_file["spec.md"]["text"])
            self.assertEqual(by_file["spec.md"]["labels"], ["spec-span"])
            # Large & binary files MUST remain untouched
            self.assertEqual(by_file["big.py"]["lines"], "L1-L2")
            self.assertEqual(by_file["data.bin"]["lines"], "L1-L1")
            # Secret-shaped literal MUST be redacted even during tiny expansion
            self.assertEqual(by_file["note.md"]["lines"], "L1-L3")
            self.assertNotIn(fake_pat, by_file["note.md"]["text"])

            # Explicit slice range on tiny file MUST NOT expand past requested slice
            hunks_sl = {
                "blocks": [{"file": "spec.md", "lines": "L2-L3", "labels": ["s"], "text": "2: line2\n3: line3"}],
                "used_bytes": 30,
            }
            _expand_tiny_partial_blocks(hunks_sl, [(tiny, (2, 3)), (big, None)], ws, max_hunk_budget=4800)
            self.assertEqual(hunks_sl["blocks"][0]["lines"], "L2-L3")

            # 2) Node test: awaitCalibration gate + bash-hook self-explanatory header
            (ws / "a.py").write_text("x = 1\n", encoding="utf-8")
            script = f"""
import {{ pathToFileURL }} from "node:url";
const {{ SessionPolicy }} = await import(pathToFileURL({json.dumps(str(PI_DIR / 'policy.ts'))}).href);
const {{ executeApprenticeRead }} = await import(pathToFileURL({json.dumps(str(PI_DIR / 'read-core.ts'))}).href);
const {{ BashHookManager }} = await import(pathToFileURL({json.dumps(str(PI_DIR / 'bash-hook.ts'))}).href);

delete process.env.APPRENTICE_GPU_GATE;
const p = new SessionPolicy({json.dumps(str(cache_dir))});
p.setModel({{ provider: "openai", id: "gpt-6-astra" }});
const events = [];
let releaseCal;
p.setCalibrationWaiter(new Promise((resolve) => {{
  releaseCal = () => {{ events.push("cal_done"); resolve(); }};
}}));
setTimeout(releaseCal, 80);

const fakeWorker = {{
  callTool: async (name, args) => {{
    events.push(`tool:${{name}}:${{args.mode || ""}}`);
    return {{
      status: "ok", mode: "answer", tier: "L", coverage: "complete",
      blocks: [{{ file: "a.py", lines: "L1-L1", text: "1: x = 1" }}],
      grounding: {{ verified_count: 1, flagged_count: 0, verified_pct: 100 }},
      metrics: {{ net_tokens_saved: 100, elapsed_s: 0.1 }},
    }};
  }},
}};
await executeApprenticeRead({{ files: ["a.py"], task: "check" }}, {{ cwd: {json.dumps(str(ws))}, policy: p, worker: fakeWorker }});

// AbortSignal exits awaitCalibration immediately without hanging
const ac = new AbortController();
let neverRelease;
p.setCalibrationWaiter(new Promise((r) => {{ neverRelease = r; }}));
const t0 = performance.now();
setTimeout(() => ac.abort(), 30);
await p.awaitCalibration(5000, ac.signal);
const abortMs = performance.now() - t0;
p.setCalibrationWaiter(null);
neverRelease();

// BashHookManager emits clear self-explanatory sieve prefix
const bh = new BashHookManager("hdr-sid");
const bigLog = Array.from({{ length: 60 }}, (_, i) => `line ${{i}}: ` + "z".repeat(120)).join("\\n") + "\\n";
const sieved = await bh.handleToolResult(
  {{ input: {{ command: "pytest" }}, content: [{{ type: "text", text: bigLog }}], isError: false }},
  {{
    policy: p,
    worker: {{
      callTool: async () => ({{ status: "ok", mode: "sieve", tier: "0-GPU", summary: "CPU log sieve", metrics: {{ net_tokens_saved: 500 }} }}),
    }},
  }},
);
bh.cleanup();

console.log(JSON.stringify({{
  events,
  abortMs,
  sievedText: sieved?.content?.[0]?.text || "",
}}));
"""
            res = _run_node_script(script)
            self.assertEqual(res["events"], ["cal_done", "tool:apprentice_read:auto"])
            self.assertLess(res["abortMs"], 1000)
            self.assertIn("[Apprentice sieved large bash stdout (", res["sievedText"])

    def test_high_context_local_slice_bash_passthrough_and_format_labels_anchors(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pi_local_hi_") as td:
            root = Path(td)
            ws = root / "ws"
            ws.mkdir()
            cache_dir = root / "cache"
            # ~35 KB Python file (450 lines x ~80 bytes)
            (ws / "big.py").write_text(
                "\n".join(f"LINE_{i:04d} = {i}  # " + ("x" * 58) for i in range(1, 451)) + "\n",
                encoding="utf-8",
            )
            script = f"""
import {{ pathToFileURL }} from "node:url";
const {{ SessionPolicy }} = await import(pathToFileURL({json.dumps(str(PI_DIR / 'policy.ts'))}).href);
const {{ executeSmartRead, formatWorkerSections }} = await import(pathToFileURL({json.dumps(str(PI_DIR / 'read-core.ts'))}).href);
const {{ BashHookManager }} = await import(pathToFileURL({json.dumps(str(PI_DIR / 'bash-hook.ts'))}).href);

const pLocalHi = new SessionPolicy({json.dumps(str(cache_dir))});
pLocalHi.setModel({{ provider: "local-8081", id: "primary", baseUrl: "http://127.0.0.1:8081/v1", contextWindow: 131072 }});
const pLocalLo = new SessionPolicy({json.dumps(str(cache_dir))});
pLocalLo.setModel({{ provider: "local-8081", id: "small", baseUrl: "http://127.0.0.1:8081/v1", contextWindow: 32768 }});
const pCloudHi = new SessionPolicy({json.dumps(str(cache_dir))});
pCloudHi.setModel({{ provider: "google", id: "gemini-pro", baseUrl: "https://api.example.com/v1", contextWindow: 1000000 }});

let workerCallsLocal = 0;
let workerCallsCloud = 0;
const fakeLocalWorker = {{ callTool: async () => {{ workerCallsLocal++; return {{ status: "ok", mode: "slice", slices: [{{ text: "1: fallback" }}] }}; }} }};
const fakeCloudWorker = {{ callTool: async () => {{ workerCallsCloud++; return {{ status: "ok", mode: "slice", slices: [{{ text: "1: fallback" }}] }}; }} }};

// 250 lines (~20 KB): local high-ctx returns fast_slice (0 worker calls); cloud bounces to worker (>4 KB)
const rLocal = await executeSmartRead({{ path: "big.py", offset: 1, limit: 250 }}, {{ cwd: {json.dumps(str(ws))}, policy: pLocalHi, worker: fakeLocalWorker }});
const rCloud = await executeSmartRead({{ path: "big.py", offset: 1, limit: 250 }}, {{ cwd: {json.dumps(str(ws))}, policy: pCloudHi, worker: fakeCloudWorker }});

// BashHookManager: 16 KB passes through on local high-ctx, sieves on cloud; 30 KB sieves on local high-ctx too
const bh = new BashHookManager("hi-ctx-sid");
const out16k = Array.from({{ length: 200 }}, (_, i) => `row_${{i}}: ` + "a".repeat(72)).join("\\n") + "\\n";
const out30k = Array.from({{ length: 380 }}, (_, i) => `row_${{i}}: ` + "b".repeat(72)).join("\\n") + "\\n";
const sieveWorker = {{ callTool: async () => ({{ status: "ok", mode: "sieve", tier: "0-GPU", summary: "sieved", metrics: {{ net_tokens_saved: 900 }} }}) }};
const bLocal16 = await bh.handleToolResult({{ input: {{ command: "rg foo" }}, content: [{{ type: "text", text: out16k }}], isError: false }}, {{ policy: pLocalHi, worker: sieveWorker }});
const bCloud16 = await bh.handleToolResult({{ input: {{ command: "rg foo" }}, content: [{{ type: "text", text: out16k }}], isError: false }}, {{ policy: pCloudHi, worker: sieveWorker }});
const bLocal30 = await bh.handleToolResult({{ input: {{ command: "pytest" }}, content: [{{ type: "text", text: out30k }}], isError: false }}, {{ policy: pLocalHi, worker: sieveWorker }});
bh.cleanup();

// formatWorkerSections renders blk.labels and outline_anchors
const formatted = formatWorkerSections({{
  summary: "Cross-file synthesis",
  blocks: [{{ file: "a.py", lines: "L10-L20", labels: ["rate limit guard", "retry ceiling"], text: "10: LIMIT = 5" }}],
  outline_anchors: ["L1: import os", "L10: LIMIT = 5"],
}}).join("\\n\\n");

console.log(JSON.stringify({{
  hiLocal: pLocalHi.isHighContextLocal(),
  loLocal: pLocalLo.isHighContextLocal(),
  hiCloud: pCloudHi.isHighContextLocal(),
  rLocalRoute: rLocal.route,
  rLocalLen: rLocal.kind === "text" ? rLocal.text.length : 0,
  workerCallsLocal,
  rCloudRoute: rCloud.route,
  workerCallsCloud,
  bLocal16Sieved: Boolean(bLocal16),
  bCloud16Sieved: Boolean(bCloud16),
  bLocal30Sieved: Boolean(bLocal30),
  formatted,
}}));
"""
            res = _run_node_script(script)
            self.assertTrue(res["hiLocal"])
            self.assertFalse(res["loLocal"])
            self.assertFalse(res["hiCloud"])
            self.assertEqual(res["rLocalRoute"], "fast_slice")
            self.assertEqual(res["workerCallsLocal"], 0)
            self.assertGreater(res["rLocalLen"], 15_000)
            self.assertEqual(res["rCloudRoute"], "worker")
            self.assertEqual(res["workerCallsCloud"], 1)
            self.assertFalse(res["bLocal16Sieved"])
            self.assertTrue(res["bCloud16Sieved"])
            self.assertTrue(res["bLocal30Sieved"])
            self.assertIn("[rate limit guard; retry ceiling]", res["formatted"])
            self.assertIn("Outline anchors:\nL1: import os\nL10: LIMIT = 5", res["formatted"])

    def test_fast_slice_eof_non_duplication_and_utf8_chunk_boundary(self) -> None:
        """Low-level pread cursor + StringDecoder regression: no EOF duplication and lossless UTF-8 across 64KB chunks."""
        with tempfile.TemporaryDirectory(prefix="pi_fastslice_io_") as td:
            root = Path(td)
            ws = root / "ws"
            ws.mkdir()
            cache_dir = root / "cache"
            # 1) 402-line (~18 KB) file matching clients/pi/async.ts live repro
            lines_402 = [f"L{i:04d} = {i}  # " + ("a" * 30) for i in range(1, 403)]
            (ws / "f402.ts").write_text("\n".join(lines_402) + "\n", encoding="utf-8")

            # 2) ~96 KB file with 3-byte & 4-byte UTF-8 glyphs spanning the 65,536-byte chunk boundary
            pad_line = "X" * 63  # 64 bytes per line with '\n' -> line 1024 ends at byte 65536
            utf8_lines = [pad_line for _ in range(1022)]
            # Place multi-byte UTF-8 right across byte 65535..65540
            utf8_lines.append("A" * 62 + "—✓⏳🚀_BOUNDARY_OK")
            utf8_lines.extend([f"TAIL_{i:04d}_✓_—_🚀" for i in range(1, 501)])
            (ws / "utf8_big.txt").write_text("\n".join(utf8_lines) + "\n", encoding="utf-8")

            script = f"""
import {{ pathToFileURL }} from "node:url";
const {{ SessionPolicy }} = await import(pathToFileURL({json.dumps(str(PI_DIR / 'policy.ts'))}).href);
const {{ executeSmartRead }} = await import(pathToFileURL({json.dumps(str(PI_DIR / 'read-core.ts'))}).href);

const p = new SessionPolicy({json.dumps(str(cache_dir))});
p.setModel({{ provider: "local-8081", id: "primary", baseUrl: "http://127.0.0.1:8081/v1", contextWindow: 262144 }});
let workerCalls = 0;
const worker = {{ callTool: async () => {{ workerCalls++; return {{ status: "ok" }}; }} }};

// Repro Bug #1: offset=301, limit=300 on 402-line file MUST return exactly 102 lines (L0301..L0402), NO duplication, NO [More lines remain]
const rEof = await executeSmartRead({{ path: "f402.ts", offset: 301, limit: 300 }}, {{ cwd: {json.dumps(str(ws))}, policy: p, worker }});
const eofLines = rEof.kind === "text" ? rEof.text.split("\\n") : [];

// Multi-chunk read crossing 65,536-byte boundary with multi-byte UTF-8 glyphs
const rUtf8 = await executeSmartRead({{ path: "utf8_big.txt", offset: 1020, limit: 60 }}, {{ cwd: {json.dumps(str(ws))}, policy: p, worker }});

// Offset past EOF must throw cleanly
let pastEofErr = "";
try {{
  await executeSmartRead({{ path: "f402.ts", offset: 999, limit: 50 }}, {{ cwd: {json.dumps(str(ws))}, policy: p, worker }});
}} catch (e) {{
  pastEofErr = String(e);
}}

console.log(JSON.stringify({{
  workerCalls,
  eofRoute: rEof.route,
  eofLineCount: eofLines.length,
  eofFirst: eofLines[0],
  eofLast: eofLines[eofLines.length - 1],
  eofHasMoreBanner: rEof.kind === "text" && rEof.text.includes("[More lines remain"),
  eofHasDupLine1: rEof.kind === "text" && rEof.text.includes("L0001 = 1"),
  utf8Route: rUtf8.route,
  utf8HasReplacementChar: rUtf8.kind === "text" && rUtf8.text.includes("\\uFFFD"),
  utf8HasBoundaryGlyphs: rUtf8.kind === "text" && rUtf8.text.includes("—✓⏳🚀_BOUNDARY_OK"),
  utf8HasTailGlyphs: rUtf8.kind === "text" && rUtf8.text.includes("TAIL_0050_✓_—_🚀"),
  pastEofErr,
}}));
"""
            res = _run_node_script(script)
            self.assertEqual(res["workerCalls"], 0)
            self.assertEqual(res["eofRoute"], "fast_slice")
            self.assertEqual(res["eofLineCount"], 102)
            self.assertTrue(res["eofFirst"].startswith("L0301 = 301"))
            self.assertTrue(res["eofLast"].startswith("L0402 = 402"))
            self.assertFalse(res["eofHasMoreBanner"])
            self.assertFalse(res["eofHasDupLine1"])
            self.assertEqual(res["utf8Route"], "fast_slice")
            self.assertFalse(res["utf8HasReplacementChar"])
            self.assertTrue(res["utf8HasBoundaryGlyphs"])
            self.assertTrue(res["utf8HasTailGlyphs"])
            self.assertIn("beyond end of file", res["pastEofErr"])


if __name__ == "__main__":
    unittest.main()
