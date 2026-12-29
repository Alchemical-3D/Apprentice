"""Red-team security, containment, redaction, binary, and fail-closed installer tests."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from apprentice.adapters.eval_compat import EvalCompatBridge
from apprentice.core.extract import collect_git_diff, expand_target_paths
from apprentice.core.router import RuntimeState, decide_and_execute
from apprentice.core.safety import (
    ContainmentError,
    is_binary_bytes,
    read_safe_text,
    redact_secrets,
    resolve_contained_path,
)
from apprentice.core.sieve import sieve_text
from scripts.install import OwnershipError, install_pi_extension, uninstall_pi_extension


class TestSafetyAndRedTeam(unittest.TestCase):
    def test_blocks_path_escape_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as outer, tempfile.TemporaryDirectory() as repo:
            outer_file = Path(outer) / "secret_note.txt"
            outer_file.write_text("outside", encoding="utf-8")
            repo_p = Path(repo)
            ok_file = repo_p / "src.py"
            ok_file.write_text("x = 1\n", encoding="utf-8")

            self.assertEqual(resolve_contained_path(repo_p, "src.py"), ok_file.resolve())
            with self.assertRaises(ContainmentError):
                resolve_contained_path(repo_p, "../outside.txt")
            with self.assertRaises(ContainmentError):
                resolve_contained_path(repo_p, str(outer_file))

            escape_link = repo_p / "escape.txt"
            try:
                escape_link.symlink_to(outer_file)
            except OSError:
                return
            with self.assertRaises(ContainmentError):
                resolve_contained_path(repo_p, "escape.txt")

    def test_blocks_sensitive_files_and_sensitive_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as repo:
            repo_p = Path(repo)
            for name in (".env", ".env.production", "private.pem", "server.key", "client_secret_123.json", "id_ed25519"):
                (repo_p / name).write_text("SECRET=1", encoding="utf-8")
                with self.assertRaises(ContainmentError, msg=f"Should block {name}"):
                    resolve_contained_path(repo_p, name)

            ssh_dir = repo_p / ".ssh"
            ssh_dir.mkdir()
            (ssh_dir / "config").write_text("Host *", encoding="utf-8")
            with self.assertRaises(ContainmentError):
                resolve_contained_path(repo_p, ".ssh/config")

            alias = repo_p / "harmless.txt"
            try:
                alias.symlink_to(repo_p / ".env")
            except OSError:
                return
            with self.assertRaises(ContainmentError):
                resolve_contained_path(repo_p, "harmless.txt")

    def test_redacts_secrets_and_preserves_clean_code(self) -> None:
        tok_openai = "sk-" + "live-" + "AbCdEf1234567890GhIjKlMn"
        tok_gh = "ghp_" + "1234567890abcdef1234567890"
        tok_aws = "AKIA" + "IOSFODNN7EXAMPLE"
        tok_bearer = "Bearer " + "eyJ" + "fakeTokenPayloadForRedTeam0123456"
        inline_pw = "pass" + "word" + " = 'supersecretvalue'"
        pem = (
            "-----" + "BEGIN RSA PRIVATE KEY" + "-----\n"
            + "MIIEowIBAAKCAQEA\n"
            + "-----" + "END RSA PRIVATE KEY" + "-----"
        )
        raw = f"a={tok_openai}\nb={tok_gh}\nc={tok_aws}\nAuthorization: {tok_bearer}\n{inline_pw}\n{pem}\n"
        clean, count = redact_secrets(raw)
        self.assertGreaterEqual(count, 6)
        for leak in (tok_openai, tok_gh, tok_aws, "supersecretvalue", "MIIEowIBAAKCAQEA"):
            self.assertNotIn(leak, clean)

        code = "def add(a: int, b: int) -> int:\n    return a + b\n"
        out, n = redact_secrets(code)
        self.assertEqual(out, code)
        self.assertEqual(n, 0)

    def test_binary_detection_and_size_cap(self) -> None:
        self.assertTrue(is_binary_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00IHDR"))
        self.assertFalse(is_binary_bytes("Hello UTF-8 — αβγ 🚀\n".encode("utf-8")))
        with tempfile.TemporaryDirectory() as repo:
            p = Path(repo) / "blob.bin"
            p.write_bytes(b"\x00\x01\x02\x03" * 20)
            with self.assertRaises(ValueError):
                read_safe_text(repo, "blob.bin")

            big = Path(repo) / "big.txt"
            big.write_text("line\n" * 1000, encoding="utf-8")
            _, text, _ = read_safe_text(repo, "big.txt", max_bytes=200)
            self.assertIn("TRUNCATED", text)

    def test_installer_fail_closed_ownership_guards(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # 1) Fresh copy install + re-install + uninstall
            target = base / "ext_apprentice"
            r1 = install_pi_extension(repo_root=repo_root, target_dir=target, mode="copy")
            self.assertTrue(r1["ok"])
            self.assertTrue((target / "index.ts").is_file())
            self.assertTrue((target / ".apprentice-managed.json").is_file())

            r2 = install_pi_extension(repo_root=repo_root, target_dir=target, mode="copy")
            self.assertEqual(r2["state"], "owned_dir")

            u1 = uninstall_pi_extension(repo_root=repo_root, target_dir=target)
            self.assertTrue(u1["removed"])
            self.assertFalse(target.exists())

            # 2) Foreign unmanaged directory must fail closed on install AND uninstall
            foreign = base / "foreign_ext"
            foreign.mkdir()
            (foreign / "index.ts").write_text("// user custom extension\n", encoding="utf-8")
            with self.assertRaises(OwnershipError):
                install_pi_extension(repo_root=repo_root, target_dir=foreign, mode="copy")
            with self.assertRaises(OwnershipError):
                uninstall_pi_extension(repo_root=repo_root, target_dir=foreign)
            self.assertTrue((foreign / "index.ts").is_file())

            # 3) Foreign symlink must fail closed
            other_dir = base / "other"
            other_dir.mkdir()
            foreign_link = base / "foreign_link"
            try:
                foreign_link.symlink_to(other_dir)
            except OSError:
                return
            with self.assertRaises(OwnershipError):
                install_pi_extension(repo_root=repo_root, target_dir=foreign_link, mode="symlink")

            # 4) Regular file and corrupt/foreign manifest must fail closed
            reg_file = base / "regular_file"
            reg_file.write_text("not a dir", encoding="utf-8")
            with self.assertRaises(OwnershipError):
                install_pi_extension(repo_root=repo_root, target_dir=reg_file, mode="copy")

            bad_manifest = base / "bad_manifest_dir"
            bad_manifest.mkdir()
            (bad_manifest / ".apprentice-managed.json").write_text("{corrupt-json", encoding="utf-8")
            with self.assertRaises(OwnershipError):
                install_pi_extension(repo_root=repo_root, target_dir=bad_manifest, mode="copy")

            wrong_owner = base / "wrong_owner_dir"
            wrong_owner.mkdir()
            (wrong_owner / ".apprentice-managed.json").write_text('{"owner": "other-tool"}', encoding="utf-8")
            with self.assertRaises(OwnershipError):
                uninstall_pi_extension(repo_root=repo_root, target_dir=wrong_owner)

            # 5) Dry-run + symlink install/uninstall roundtrip
            sym_target = base / "sym_apprentice"
            dry = install_pi_extension(repo_root=repo_root, target_dir=sym_target, mode="symlink", dry_run=True)
            self.assertTrue(dry["ok"])
            self.assertFalse(sym_target.exists())
            r_sym = install_pi_extension(repo_root=repo_root, target_dir=sym_target, mode="symlink")
            self.assertTrue(r_sym["ok"])
            self.assertTrue(sym_target.is_symlink())
            u_sym = uninstall_pi_extension(repo_root=repo_root, target_dir=sym_target)
            self.assertTrue(u_sym["removed"])
            self.assertFalse(sym_target.is_symlink())

    def test_redteam_secrets_redacted_across_git_diff_bash_read_and_eval_tests(self) -> None:
        tok_openai = "sk-" + "live-" + "RedTeamSecretToken0123456789"
        tok_slack = "xoxb-" + "1234567890-abcdef1234567890"
        tok_aws = "AKIA" + "REDTEAMEXAMPLE01"
        rt = RuntimeState(gpu_gate="off")

        r_bash = decide_and_execute(
            {"action": "filter_result", "tool_name": "bash", "text": f"key={tok_openai}\nslack={tok_slack}\n"},
            rt,
        )
        self.assertTrue(r_bash["modified"])
        self.assertNotIn(tok_openai, r_bash["text"])
        self.assertNotIn(tok_slack, r_bash["text"])

        r_read = decide_and_execute(
            {"action": "filter_result", "tool_name": "read", "path": "cfg.py", "text": f"AWS = '{tok_aws}'\n"},
            rt,
        )
        self.assertTrue(r_read["modified"])
        self.assertNotIn(tok_aws, r_read["text"])

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "init", "-q"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.email", "rt@example.com"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.name", "RedTeam"], cwd=td, check=True)
            (repo / "app.py").write_text("TOKEN = 'placeholder'\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=td, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=td, check=True)

            # Unstaged secret in git diff MUST be redacted by collect_git_diff and apprentice_read(diff=True)
            (repo / "app.py").write_text(f"TOKEN = '{tok_openai}'\n", encoding="utf-8")
            diff_txt, _ = collect_git_diff(repo)
            self.assertNotIn(tok_openai, diff_txt)
            self.assertIn("[REDACTED:OPENAI_KEY]", diff_txt)

            r_diff = decide_and_execute({"action": "read", "repo": td, "paths": ["app.py"], "diff": True}, rt)
            self.assertTrue(r_diff["ok"])
            self.assertNotIn(tok_openai, r_diff["text"])

            # EvalCompatBridge test stdout leaking a secret MUST be redacted
            (repo / "test_leak.py").write_text(
                "import unittest\n"
                "class T(unittest.TestCase):\n"
                f"    def test_echo(self): print('LEAK=' + {tok_aws!r})\n",
                encoding="utf-8",
            )
            compat = EvalCompatBridge(rt)
            try:
                rev = compat.handle_review({"repo": td, "focus": "tests:test_leak.py", "include_git_diff": False})
                self.assertTrue(rev["ok"])
                self.assertNotIn(tok_aws, rev["text"])
                self.assertIn("[REDACTED:AWS_ACCESS_KEY]", rev["text"])
            finally:
                compat.shutdown()

    def test_redteam_null_bytes_broken_symlinks_and_escaping_globs(self) -> None:
        with tempfile.TemporaryDirectory() as outer, tempfile.TemporaryDirectory() as repo:
            repo_p = Path(repo)
            (repo_p / "ok.py").write_text("x = 1\n", encoding="utf-8")
            with self.assertRaises(ContainmentError):
                resolve_contained_path(repo_p, "ok.py\x00.txt")
            with self.assertRaises(ContainmentError):
                expand_target_paths(repo_p, ["../*.py"])
            with self.assertRaises(ContainmentError):
                expand_target_paths(repo_p, ["/etc/*"])

            broken_out = repo_p / "broken_out.txt"
            broken_env = repo_p / "broken_env.txt"
            try:
                broken_out.symlink_to(Path(outer) / "does_not_exist.txt")
                broken_env.symlink_to(repo_p / ".env")
            except OSError:
                return
            with self.assertRaises(ContainmentError):
                resolve_contained_path(repo_p, "broken_out.txt")
            with self.assertRaises(ContainmentError):
                resolve_contained_path(repo_p, "broken_env.txt")

    def test_redteam_100k_log_stress_and_non_nul_binary_blob(self) -> None:
        non_nul_bin = bytes([0x01, 0x02, 0x03, 0x7F, 0xFE, 0xFF]) * 200
        self.assertTrue(is_binary_bytes(non_nul_bin))
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "corrupt.dat").write_bytes(non_nul_bin)
            with self.assertRaises(ValueError):
                read_safe_text(td, "corrupt.dat")

        lines = [f"2026-12-28T10:00:{i % 60:02d}Z [INFO] worker_{i % 8} heartbeat ok ms={i % 40}" for i in range(99_990)]
        lines.append("2026-12-28T11:59:59Z [FATAL] CRITICAL_SENTINEL_99990 memory corruption detected")
        lines.extend([f"2026-12-28T12:00:0{j}Z [INFO] shutdown step {j}" for j in range(9)])
        huge_log = "\n".join(lines)
        t0 = time.monotonic()
        out, folded, stats = sieve_text(huge_log)
        elapsed = time.monotonic() - t0
        self.assertTrue(folded)
        self.assertLess(elapsed, 2.0, f"100k-line sieve took {elapsed:.3f}s")
        self.assertLess(len(out), len(huge_log) * 0.02)
        self.assertGreater(stats["folded_lines"], 99_900)
        self.assertIn("CRITICAL_SENTINEL_99990", out)

    def test_redteam_concurrent_router_and_eval_compat_thread_safety(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "a.py").write_text("VAL = 42\n", encoding="utf-8")
            (Path(td) / "test_ok.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_1(self): self.assertTrue(True)\n",
                encoding="utf-8",
            )
            rt = RuntimeState(gpu_gate="off")
            errors: list[Exception] = []

            def _worker(idx: int) -> None:
                try:
                    for step in range(10):
                        r1 = decide_and_execute({"action": "read", "repo": td, "paths": ["a.py"]}, rt)
                        r2 = decide_and_execute({"action": "record_turn", "output_tokens": 50 + idx, "elapsed_s": 1.2}, rt)
                        r3 = decide_and_execute({"action": "status"}, rt)
                        if not (r1["ok"] and r2["ok"] and r3["ok"]):
                            raise AssertionError(f"Failed at {idx}:{step}")
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
            self.assertEqual(errors, [])

            compat = EvalCompatBridge(rt)
            try:
                job_ids = [
                    compat.handle_review({"repo": td, "focus": "tests:test_ok.py", "include_git_diff": False, "async_job": True})[
                        "job_id"
                    ]
                    for _ in range(4)
                ]
                col = compat.handle_runtime({"action": "collect", "job_ids": job_ids, "wait_seconds": 10})
                self.assertTrue(col["ok"])
                for jid in job_ids:
                    self.assertTrue(col["results"][jid]["ok"])
            finally:
                compat.shutdown()

    def test_copy_install_root_resolution_and_pi_skill_allowlist(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            copy_dir = base / "pi_ext" / "apprentice"
            res = install_pi_extension(repo_root=repo_root, target_dir=copy_dir, mode="copy")
            self.assertTrue(res["ok"])
            manifest = json.loads((copy_dir / ".apprentice-managed.json").read_text(encoding="utf-8"))
            self.assertEqual(Path(manifest["source_repo"]).resolve(), repo_root.resolve())

            # Pure-Python check: spawning worker from manifest source_repo with APPRENTICE_REPO_ROOT unset
            clean_env = {k: v for k, v in os.environ.items() if k not in ("APPRENTICE_REPO_ROOT", "PYTHONPATH")}
            clean_env["PYTHONPATH"] = manifest["source_repo"]
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "apprentice", "worker"],
                input='{"id": 1, "req": {"action": "status"}}\n',
                text=True,
                capture_output=True,
                env=clean_env,
                timeout=10,
                check=True,
            )
            reply = json.loads(proc.stdout.strip().splitlines()[0])
            self.assertTrue(reply["res"]["ok"])

            # Node TS verification (when Node >= 22.6 is available) exercising actual copied index.ts helpers
            node_bin = shutil.which("node")
            if node_bin:
                ver_out = subprocess.run([node_bin, "-v"], text=True, capture_output=True, check=False).stdout.strip()
                major = int(ver_out.lstrip("v").split(".")[0]) if ver_out.startswith("v") else 0
                if major >= 22:
                    ws = base / "workspace"
                    ws.mkdir()
                    (ws / "in_ws.txt").write_text("ok\n", encoding="utf-8")
                    outside = base / "outside.txt"
                    outside.write_text("nope\n", encoding="utf-8")

                    pi_agent = base / "pi_agent"
                    pack_skill = pi_agent / "homunculus" / "skills" / "cad" / "SKILL.md"
                    pack_skill.parent.mkdir(parents=True)
                    pack_skill.write_text("# skill\n", encoding="utf-8")
                    top_skill = pi_agent / "skills" / "voice" / "SKILL.md"
                    top_skill.parent.mkdir(parents=True)
                    top_skill.write_text("# voice\n", encoding="utf-8")
                    auth_file = pi_agent / "auth.json"
                    auth_file.write_text("{}\n", encoding="utf-8")
                    sess_file = pi_agent / "sessions" / "s1.jsonl"
                    sess_file.parent.mkdir(parents=True)
                    sess_file.write_text("{}\n", encoding="utf-8")
                    evil_env = pi_agent / "skills" / "voice" / ".env"
                    evil_env.write_text("SECRET=1\n", encoding="utf-8")
                    sym_escape = pi_agent / "skills" / "voice" / "escape.md"
                    sym_escape.symlink_to(outside)

                    # Strip external Pi/TypeBox imports into a sibling helper harness to test exact TS logic offline
                    raw_ts = (copy_dir / "index.ts").read_text(encoding="utf-8")
                    cut_idx = raw_ts.index("function extractTextContent")
                    header_lines = [
                        ln
                        for ln in raw_ts[:cut_idx].splitlines()
                        if not ln.startswith("import { Type }")
                        and "@earendil-works/pi-coding-agent" not in ln
                        and not ln.strip().startswith(("isBashToolResult", "isReadToolResult", "isToolCallEventType", "type ExtensionAPI", "} from"))
                        and not ln.strip() == "import {"
                    ]
                    helper_ts = copy_dir / "_test_helpers.ts"
                    helper_ts.write_text("\n".join(header_lines) + "\n", encoding="utf-8")
                    node_script = (
                        f"import {{ resolveApprenticeRoot, fastCheckPathEscape }} from {json.dumps(helper_ts.as_uri())};\n"
                        f"const out = {{\n"
                        f"  root: resolveApprenticeRoot({json.dumps(str(copy_dir / 'index.ts'))}),\n"
                        f"  inWs: fastCheckPathEscape({json.dumps(str(ws))}, 'in_ws.txt'),\n"
                        f"  packSkill: fastCheckPathEscape({json.dumps(str(ws))}, {json.dumps(str(pack_skill))}),\n"
                        f"  topSkill: fastCheckPathEscape({json.dumps(str(ws))}, {json.dumps(str(top_skill))}),\n"
                        f"  authFile: fastCheckPathEscape({json.dumps(str(ws))}, {json.dumps(str(auth_file))}),\n"
                        f"  sessFile: fastCheckPathEscape({json.dumps(str(ws))}, {json.dumps(str(sess_file))}),\n"
                        f"  evilEnv: fastCheckPathEscape({json.dumps(str(ws))}, {json.dumps(str(evil_env))}),\n"
                        f"  symEscape: fastCheckPathEscape({json.dumps(str(ws))}, {json.dumps(str(sym_escape))}),\n"
                        f"  outside: fastCheckPathEscape({json.dumps(str(ws))}, {json.dumps(str(outside))}),\n"
                        f"}};\n"
                        f"console.log(JSON.stringify(out));\n"
                    )
                    n_env = {k: v for k, v in os.environ.items() if k != "APPRENTICE_REPO_ROOT"}
                    n_env["PI_CODING_AGENT_DIR"] = str(pi_agent)
                    n_res = subprocess.run(
                        [node_bin, "--input-type=module", "-e", node_script],
                        text=True,
                        capture_output=True,
                        env=n_env,
                        timeout=10,
                        check=True,
                    )
                    parsed = json.loads(n_res.stdout.strip())
                    self.assertEqual(Path(parsed["root"]).resolve(), repo_root.resolve())
                    self.assertIsNone(parsed["inWs"])
                    self.assertIsNone(parsed["packSkill"])
                    self.assertIsNone(parsed["topSkill"])
                    self.assertIsNotNone(parsed["authFile"])
                    self.assertIsNotNone(parsed["sessFile"])
                    self.assertIsNotNone(parsed["evilEnv"])
                    self.assertIsNotNone(parsed["symEscape"])
                    self.assertIsNotNone(parsed["outside"])

                    # Python containment & load_files parity against the exact same Pi skills tree
                    from apprentice.core.extract import load_files

                    old_agent_env = os.environ.get("PI_CODING_AGENT_DIR")
                    os.environ["PI_CODING_AGENT_DIR"] = str(pi_agent)
                    try:
                        self.assertEqual(resolve_contained_path(ws, str(pack_skill)), pack_skill.resolve())
                        self.assertEqual(resolve_contained_path(ws, str(top_skill)), top_skill.resolve())
                        loaded_sk, sk_warns = load_files(ws, [str(pack_skill), str(top_skill)])
                        self.assertEqual(len(loaded_sk), 2)
                        self.assertEqual(sk_warns, [])
                        self.assertTrue(all(lf.rel_path.startswith(".pi/agent/") for lf in loaded_sk))
                        for blocked_p in (auth_file, sess_file, evil_env, sym_escape, outside):
                            with self.assertRaises(ContainmentError):
                                resolve_contained_path(ws, str(blocked_p))
                    finally:
                        if old_agent_env is None:
                            os.environ.pop("PI_CODING_AGENT_DIR", None)
                        else:
                            os.environ["PI_CODING_AGENT_DIR"] = old_agent_env


if __name__ == "__main__":
    unittest.main()
