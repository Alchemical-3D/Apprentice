"""Edge-case torture suite for Pi-native Apprentice (`clients/pi/`)."""
from __future__ import annotations

import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PI_DIR = REPO_ROOT / "clients" / "pi"

# Valid 1x1 transparent PNG (67 bytes)
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_node(script: str, *, env: dict[str, str] | None = None, timeout: int = 30) -> dict:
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
            f"Node torture script failed (rc={proc.returncode})\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return json.loads(lines[-1])


class TestPiEdgeCaseTorture(unittest.TestCase):
    def test_torture_secret_firewall_both_paths_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ut_pi_torture_sec_") as td:
            root = Path(td).resolve()
            ws = root / "ws"
            outside = root / "outside"
            cache_dir = root / "cache"
            ws.mkdir()
            outside.mkdir()

            # Create BOTH <4KB and >=4KB variants of every secret class
            secrets = [
                ".env",
                ".env.local",
                "server.pem",
                "private.key",
                "id_rsa",
                "id_ed25519",
                "client_secret_app.json",
                "auth.json",
                "models-store.json",
            ]
            for name in secrets:
                (ws / name).write_text("SECRET=small\n", encoding="utf-8")
                big_dir = ws / "big"
                big_dir.mkdir(exist_ok=True)
                (big_dir / name).write_text("SECRET=" + ("X" * 5000) + "\n", encoding="utf-8")

            # Symlinks to both small and large secrets + workspace escape + cyclic
            (ws / "link_small_secret.txt").symlink_to(ws / "auth.json")
            (ws / "link_big_secret.txt").symlink_to(ws / "big" / ".env")
            (outside / "external.txt").write_text("outside data\n", encoding="utf-8")
            (ws / "link_escape.txt").symlink_to(outside / "external.txt")
            (ws / "cyc1").symlink_to(ws / "cyc2")
            (ws / "cyc2").symlink_to(ws / "cyc1")

            targets = secrets + [f"big/{n}" for n in secrets] + [
                "link_small_secret.txt",
                "link_big_secret.txt",
                "link_escape.txt",
                "cyc1",
            ]
            script = f"""
            import {{ ApprenticeWorker }} from {json.dumps(str(PI_DIR / "worker.ts"))};
            import {{ SessionPolicy }} from {json.dumps(str(PI_DIR / "policy.ts"))};
            import {{ executeSmartRead }} from {json.dumps(str(PI_DIR / "read-core.ts"))};
            const cwd = {json.dumps(str(ws))};
            const cacheDir = {json.dumps(str(cache_dir))};
            const worker = new ApprenticeWorker({{ repoRoot: {json.dumps(str(REPO_ROOT))}, pythonBin: {json.dumps(sys.executable)}, cacheDir }});
            const policy = new SessionPolicy(cacheDir);
            const results = {{}};
            try {{
              for (const t of {json.dumps(targets)}) {{
                try {{
                  await executeSmartRead({{ path: t }}, {{ cwd, worker, policy }});
                  results[t] = "ALLOWED_BUG";
                }} catch (e) {{
                  results[t] = e.message.includes("APPRENTICE_SECURITY_BLOCKED") ? "BLOCKED" : ("OTHER:" + e.message);
                }}
              }}
              const workerSpawned = worker.health().running;
              console.log(JSON.stringify({{ results, workerSpawned }}));
            }} finally {{
              await worker.stop();
            }}
            """
            res = _run_node(script)
            self.assertFalse(res["workerSpawned"], "Secret reads must be blocked in TS BEFORE spawning worker")
            for target, status in res["results"].items():
                self.assertEqual(status, "BLOCKED", f"Expected {target} to be BLOCKED, got {status}")

    def test_torture_binary_image_and_directory_read(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ut_pi_torture_bin_") as td:
            root = Path(td).resolve()
            ws = root / "ws"
            cache_dir = root / "cache"
            ws.mkdir()
            (ws / "subdir").mkdir()
            (ws / "tiny.png").write_bytes(TINY_PNG)
            # PNG without image extension (detected by magic bytes)
            (ws / "mystery_img_small").write_bytes(TINY_PNG)
            (ws / "mystery_img_big").write_bytes(TINY_PNG + (b"\x00" * 5000))
            # Non-image binary (<4KB and >=4KB)
            (ws / "small_raw").write_bytes(b"HDR\x00\x01\x02\x03binary")
            (ws / "big_raw").write_bytes(b"HDR\x00" + (b"\xff" * 6000))

            script = f"""
            import {{ ApprenticeWorker }} from {json.dumps(str(PI_DIR / "worker.ts"))};
            import {{ SessionPolicy }} from {json.dumps(str(PI_DIR / "policy.ts"))};
            import {{ executeSmartRead }} from {json.dumps(str(PI_DIR / "read-core.ts"))};
            const cwd = {json.dumps(str(ws))};
            const cacheDir = {json.dumps(str(cache_dir))};
            const worker = new ApprenticeWorker({{ repoRoot: {json.dumps(str(REPO_ROOT))}, pythonBin: {json.dumps(sys.executable)}, cacheDir }});
            const policy = new SessionPolicy(cacheDir);
            try {{
              const pngExt = await executeSmartRead({{ path: "tiny.png" }}, {{ cwd, worker, policy }});
              const pngMagicSmall = await executeSmartRead({{ path: "mystery_img_small" }}, {{ cwd, worker, policy }});
              const pngMagicBig = await executeSmartRead({{ path: "mystery_img_big" }}, {{ cwd, worker, policy }});
              const binSmall = await executeSmartRead({{ path: "small_raw" }}, {{ cwd, worker, policy }});
              const binBig = await executeSmartRead({{ path: "big_raw" }}, {{ cwd, worker, policy }});
              let dirErr = "";
              try {{ await executeSmartRead({{ path: "subdir" }}, {{ cwd, worker, policy }}); }} catch (e) {{ dirErr = e.message; }}
              console.log(JSON.stringify({{
                pngExt: pngExt.kind,
                pngMagicSmall: pngMagicSmall.kind,
                pngMagicBig: pngMagicBig.kind,
                binSmall: binSmall.route,
                binBig: binBig.route,
                dirErr,
                workerSpawned: worker.health().running,
              }}));
            }} finally {{
              await worker.stop();
            }}
            """
            res = _run_node(script)
            self.assertEqual(res["pngExt"], "delegate_native_image")
            self.assertEqual(res["pngMagicSmall"], "delegate_native_image")
            self.assertEqual(res["pngMagicBig"], "delegate_native_image")
            self.assertEqual(res["binSmall"], "binary_notice")
            self.assertEqual(res["binBig"], "binary_notice")
            self.assertIn("EISDIR", res["dirErr"])
            self.assertFalse(res["workerSpawned"])

    def test_torture_mid_session_model_switch_offline_degrade_crash_and_cleanup(self) -> None:
        dead_port = _unused_loopback_port()
        with tempfile.TemporaryDirectory(prefix="ut_pi_torture_live_") as td:
            root = Path(td).resolve()
            ws = root / "ws"
            cache_dir = root / "cache"
            ws.mkdir()

            big_py = "\n".join(
                f"def worker_fn_{i}(val: int) -> int:\n    return val + {i}\n" for i in range(180)
            )
            (ws / "service.py").write_text(big_py, encoding="utf-8")

            # 250KB synthetic test log with buried failure at line 80
            log_lines = [f"[INFO] tick={i:05d} status=ok payload=0x{(i * 31337) & 0xffffffff:08x}" for i in range(3600)]
            log_lines[80] = "FAILED tests/test_billing.py::test_zero_leak - RuntimeError: buried sentinel failure"
            log_lines[81] = "E       RuntimeError: buried sentinel failure"
            huge_log = root / "pi_truncated_250k.log"
            huge_log.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

            env = {
                **os.environ,
                "APPRENTICE_API_URL": f"http://127.0.0.1:{dead_port}/v1",
                "APPRENTICE_CACHE_DIR": str(cache_dir),
            }
            script = f"""
            import fs from "node:fs";
            import {{ ApprenticeWorker }} from {json.dumps(str(PI_DIR / "worker.ts"))};
            import {{ SessionPolicy }} from {json.dumps(str(PI_DIR / "policy.ts"))};
            import {{ executeSmartRead }} from {json.dumps(str(PI_DIR / "read-core.ts"))};
            import {{ BashHookManager }} from {json.dumps(str(PI_DIR / "bash-hook.ts"))};

            const cwd = {json.dumps(str(ws))};
            const cacheDir = {json.dumps(str(cache_dir))};
            const worker = new ApprenticeWorker({{ repoRoot: {json.dumps(str(REPO_ROOT))}, pythonBin: {json.dumps(sys.executable)}, cacheDir }});
            const policy = new SessionPolicy(cacheDir);
            const bash = new BashHookManager("torture-sid-99");
            try {{
              // 1) Start with local-8080 -> status shows local + GPU-AUTO
              policy.setModel({{ provider: "local-8080", id: "local-test-model", baseUrl: "http://127.0.0.1:8080/v1", reasoning: true }});
              const sLocal = policy.formatStatus();
              const rtLocal = await worker.callTool("apprentice_runtime", {{ action: "status" }});

              // 2) Switch mid-session to light cloud model -> Python worker is_session_gpu_allowed flips False!
              policy.setModel({{ provider: "anthropic", id: "claude-haiku-4-5", baseUrl: "https://api.anthropic.com" }});
              const sLight = policy.formatStatus();
              const rtLight = await worker.callTool("apprentice_runtime", {{ action: "status" }});

              // 3) Switch back to local-8080 -> Python worker is_session_gpu_allowed flips True again!
              policy.setModel({{ provider: "local-8080", id: "local-test-model", baseUrl: "http://127.0.0.1:8080/v1", reasoning: true }});
              const rtBackLocal = await worker.callTool("apprentice_runtime", {{ action: "status" }});

              // 4) Offline dead backend port graceful degradation on explicit mode="answer" (must NOT hang/crash)
              const tOff0 = performance.now();
              const offRead = await executeSmartRead(
                {{ path: "service.py", mode: "answer", task: "find worker_fn_42" }},
                {{ cwd, worker, policy }},
              );
              const offElapsedMs = performance.now() - tOff0;

              // 5) Crash worker mid-session -> callTool transparently respawns & succeeds!
              const pidBeforeCrash = worker.health().pid;
              process.kill(pidBeforeCrash, "SIGKILL");
              await new Promise((r) => setTimeout(r, 80));
              const afterCrashRead = await executeSmartRead({{ path: "service.py" }}, {{ cwd, worker, policy }});
              const pidAfterCrash = worker.health().pid;

              // 6) 250KB bash log with buried failure -> lossless sieve + 0600 spill + cleanup
              const bashRes = await bash.handleToolResult(
                {{
                  input: {{ command: "pytest tests/test_billing.py" }},
                  content: [{{ type: "text", text: "tail snippet...\\nCommand exited with code 1" }}],
                  details: {{ fullOutputPath: {json.dumps(str(huge_log))} }},
                  structuredContent: {{ output: "tail", truncated: true, exit_code: 1, wall_time_seconds: 2.0 }},
                  isError: true,
                }},
                {{ worker, policy }},
              );
              const spillDir = bash.getSpillDir();
              const spillMode = fs.statSync(bashRes.logPath).mode & 0o777;
              bash.cleanup();
              const spillDirRemoved = !fs.existsSync(spillDir);

              // 7) Early warmup+stop race leaves zero orphans
              const earlyW = new ApprenticeWorker({{ repoRoot: {json.dumps(str(REPO_ROOT))}, pythonBin: {json.dumps(sys.executable)}, cacheDir }});
              earlyW.warmup();
              await new Promise((r) => setTimeout(r, 15));
              await earlyW.stop();

              await worker.stop();
              let pidAlive = false;
              try {{ process.kill(pidAfterCrash, 0); pidAlive = true; }} catch {{ pidAlive = false; }}

              console.log(JSON.stringify({{
                sLocal, sLight,
                rtLocalGpu: rtLocal.gpu_enabled,
                rtLocalTier: rtLocal.tier,
                rtLightGpu: rtLight.gpu_enabled,
                rtBackLocalGpu: rtBackLocal.gpu_enabled,
                offReadRoute: offRead.route,
                offReadTier: offRead.tier,
                offReadHasFn: offRead.text.includes("worker_fn_42") || offRead.text.includes("service.py"),
                offElapsedMs: Math.round(offElapsedMs * 10) / 10,
                respawned: pidBeforeCrash !== pidAfterCrash && pidAfterCrash > 0,
                afterCrashOk: afterCrashRead.text.includes("apprentice:outline"),
                bashBuriedOk: bashRes.content[0].text.includes("test_zero_leak"),
                bashPointerOk: bashRes.content[0].text.includes("cmd-1.log"),
                bashStructuredPathOk: bashRes.structuredContent.full_output_path === bashRes.logPath,
                spillMode, spillDirRemoved, pidAlive,
              }}));
            }} finally {{
              bash.cleanup();
              await worker.stop();
            }}
            """
            res = _run_node(script, env=env)
            self.assertIn("local", res["sLocal"])
            self.assertIn("GPU-AUTO", res["sLocal"])
            self.assertIn("light", res["sLight"])
            self.assertIn("0-GPU", res["sLight"])
            self.assertTrue(res["rtLocalGpu"])
            self.assertEqual(res["rtLocalTier"], "0-GPU")  # dead port degrades cleanly to 0-GPU
            self.assertFalse(res["rtLightGpu"])
            self.assertTrue(res["rtBackLocalGpu"])
            self.assertEqual(res["offReadRoute"], "worker")
            self.assertEqual(res["offReadTier"], "0-GPU")
            self.assertTrue(res["offReadHasFn"])
            self.assertLess(res["offElapsedMs"], 5000.0)
            self.assertTrue(res["respawned"])
            self.assertTrue(res["afterCrashOk"])
            self.assertTrue(res["bashBuriedOk"])
            self.assertTrue(res["bashPointerOk"])
            self.assertTrue(res["bashStructuredPathOk"])
            self.assertEqual(res["spillMode"], 0o600)
            self.assertTrue(res["spillDirRemoved"])
            self.assertFalse(res["pidAlive"])

    def test_torture_redteam_glob_dir_slice_secret_bypass_and_offline_batch_degrade(self) -> None:
        from apprentice.mcp_stdio import handle_jsonrpc_message

        with tempfile.TemporaryDirectory() as td:
            outside = Path(td) / "outside_dir"
            outside.mkdir()
            (outside / "leak.txt").write_text("OUTSIDE_SECRET_CONTENT\n", encoding="utf-8")

            ws = Path(td) / "ws"
            ws.mkdir()
            (ws / ".ssh").mkdir()
            (ws / ".ssh" / "id_ed25519").write_text("PRIVATE KEY\n", encoding="utf-8")
            (ws / "auth.json").write_text('{"api_key":"SUPER_SECRET_TOKEN_XYZ"}\n', encoding="utf-8")
            (ws / "models-store.json").write_text('{"token":"MODEL_CRED_999"}\n', encoding="utf-8")
            (ws / "escape_dir").symlink_to(outside)
            (ws / "ok.py").write_text("def clean():\n    return 42\n", encoding="utf-8")
            (ws / "broken.py").write_text("def bad(:\n    pass\n", encoding="utf-8")
            (ws / "doc1.md").write_text("# Architecture\n\n## Core\n" + ("Line detail.\n" * 160), encoding="utf-8")
            (ws / "doc2.md").write_text("# Operations\n\n## Runbook\n" + ("Runbook detail.\n" * 160), encoding="utf-8")

            # Direct Python JSON-RPC check_syntax security + AST verification
            rpc_ok = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "apprentice/check_syntax", "params": {"path": str(ws / "ok.py")}})
            rpc_bad = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "apprentice/check_syntax", "params": {"path": str(ws / "broken.py")}})
            rpc_sec = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 3, "method": "apprentice/check_syntax", "params": {"path": str(ws / "auth.json")}})
            self.assertTrue(rpc_ok["result"]["ok"])
            self.assertFalse(rpc_bad["result"]["ok"])
            self.assertEqual(rpc_bad["result"]["line"], 1)
            self.assertTrue(rpc_sec["result"].get("skipped"))

            cache_dir = Path(td) / "pi-cache-rt"
            dead_port = _unused_loopback_port()
            env = {**os.environ, "APPRENTICE_API_URL": f"http://127.0.0.1:{dead_port}/v1"}
            script = f"""
            import path from "node:path";
            import {{ ApprenticeWorker }} from {json.dumps(str(PI_DIR / "worker.ts"))};
            import {{ SessionPolicy }} from {json.dumps(str(PI_DIR / "policy.ts"))};
            import {{ assertSpecsSafe, executeApprenticeRead }} from {json.dumps(str(PI_DIR / "read-core.ts"))};

            const cwd = {json.dumps(str(ws))};
            const cacheDir = {json.dumps(str(cache_dir))};
            const worker = new ApprenticeWorker({{ repoRoot: {json.dumps(str(REPO_ROOT))}, pythonBin: {json.dumps(sys.executable)}, cacheDir }});
            const policy = new SessionPolicy(cacheDir);
            policy.setModel({{ provider: "anthropic", id: "claude-opus-4-6", baseUrl: "https://api.anthropic.com", reasoning: true }});
            try {{
              // 1) Glob & dir expansion MUST NEVER leak auth.json or models-store.json
              const rGlob = await executeApprenticeRead({{ files: ["*.json"], task: "SUPER_SECRET_TOKEN_XYZ" }}, {{ cwd, worker, policy }});
              const rDir = await executeApprenticeRead({{ files: ["."], task: "MODEL_CRED_999" }}, {{ cwd, worker, policy }});

              // 2) TS assertSpecsSafe blocks secret globs, slices, symlink-escaped prefix, and forbidden repo
              const attacks = [
                ["**/auth.json"], ["**/.env*"], ["**/*.pem"], [".ssh/*"],
                ["auth.json#L1-L5"], ["auth.json:1-5"], ["escape_dir/*"],
              ];
              const blocked = [];
              for (const specs of attacks) {{
                try {{ assertSpecsSafe(specs, cwd); blocked.push(false); }}
                catch (e) {{ blocked.push(String(e.message).includes("APPRENTICE_SECURITY_BLOCKED")); }}
              }}
              let repoBlocked = false;
              try {{ assertSpecsSafe(["*"], path.join(cwd, ".ssh")); }}
              catch (e) {{ repoBlocked = String(e.message).includes("APPRENTICE_SECURITY_BLOCKED"); }}

              // 3) Offline dead backend GPU-AUTO batch read degrades cleanly:
              //    - matching keywords -> 0-GPU extract
              //    - abstract non-keyword query -> empty extract auto-upgrades to 0-GPU outline
              const t0 = performance.now();
              const rOffHit = await executeApprenticeRead({{ files: ["doc1.md", "doc2.md"], task: "compare architecture and runbook" }}, {{ cwd, worker, policy }});
              const rOffAbs = await executeApprenticeRead({{ files: ["doc1.md", "doc2.md"], task: "find contradictions across these files" }}, {{ cwd, worker, policy }});
              const offMs = performance.now() - t0;

              console.log(JSON.stringify({{
                globLeaked: rGlob.text.includes("SUPER_SECRET_TOKEN_XYZ") || rGlob.text.includes("auth.json"),
                dirLeaked: rDir.text.includes("MODEL_CRED_999") || rDir.text.includes("models-store.json") || rDir.text.includes("auth.json"),
                allAttacksBlocked: blocked.every(Boolean),
                repoBlocked,
                offHitTier: rOffHit.tier,
                offHitMode: rOffHit.mode,
                offAbsTier: rOffAbs.tier,
                offAbsMode: rOffAbs.mode,
                offHasHeadings: rOffAbs.text.includes("Core") && rOffAbs.text.includes("Runbook"),
                offMs,
              }}));
            }} finally {{
              await worker.stop();
            }}
            """
            res = _run_node(script, env=env)
            self.assertFalse(res["globLeaked"])
            self.assertFalse(res["dirLeaked"])
            self.assertTrue(res["allAttacksBlocked"])
            self.assertTrue(res["repoBlocked"])
            self.assertEqual(res["offHitTier"], "0-GPU")
            self.assertEqual(res["offHitMode"], "extract")
            self.assertEqual(res["offAbsTier"], "0-GPU")
            self.assertEqual(res["offAbsMode"], "outline")
            self.assertTrue(res["offHasHeadings"])
            self.assertLess(res["offMs"], 5000.0)


if __name__ == "__main__":
    unittest.main()
