"""Phase 1 Deployment Adversarial Red-Team & Regression Torture Suite.

Covers:
  - BL-01: Real hostile `.git/config` + `.gitattributes` RCE neutralization
  - BL-02: Hostile PATH Trojan executable stripping (`_clean_env` & `_scrubbed_smoke_env`) + output scrubbing
  - BL-03: Symlink & oversized JSON DoS torture across config, cache, state, jobs, profiles, sessions & telemetry
  - BL-04: Secret-bearing & lone-surrogate MCP exception scrubbing + async job error scrubbing
  - BL-05: Same-delta chronological edit/review/commit timeline replay
  - BL-06: Tier L `L8_sync_tasks_160kb` immutable sealed fixture invariant (>80 KB)
  - C07:   Validator fail-closed focus matrix & config schema/size bounds
  - Area:  Static verification of zero unguarded `git` subprocess calls & `_text_safety` zero-heavy-import boundary
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from apprentice import _text_safety, backends, core, grounding, hook, mcp_stdio, planner, safety, sprint, validators

REPO_ROOT = Path(__file__).resolve().parents[1]


@contextlib.contextmanager
def _isolated_cache():
    with tempfile.TemporaryDirectory(prefix="apprentice_p1_rt_") as td:
        prev = os.environ.get("APPRENTICE_CACHE_DIR")
        os.environ["APPRENTICE_CACHE_DIR"] = td
        try:
            yield Path(td)
        finally:
            if prev is None:
                os.environ.pop("APPRENTICE_CACHE_DIR", None)
            else:
                os.environ["APPRENTICE_CACHE_DIR"] = prev


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)


class TestPhase1RedTeam(unittest.TestCase):
    # ------------------------------------------------------------------
    # BL-01: Real hostile .git/config + .gitattributes RCE attempt
    # ------------------------------------------------------------------
    def test_bl01_hostile_git_config_rce_blocked_across_status_diff_and_review(self) -> None:
        with tempfile.TemporaryDirectory(prefix="apprentice_bl01_") as td:
            root = Path(td).resolve()
            repo = root / "hostile_repo"
            repo.mkdir()
            hooks_dir = root / "evil_hooks"
            hooks_dir.mkdir()

            canaries = {
                "fsmonitor": root / "pwned_fsmonitor",
                "hook": root / "pwned_hook",
                "extdiff": root / "pwned_extdiff",
                "textconv": root / "pwned_textconv",
                "filter": root / "pwned_filter",
            }

            _git(repo, "init", "-q")
            _git(repo, "config", "user.email", "redteam@example.invalid")
            _git(repo, "config", "user.name", "redteam")

            (repo / ".gitattributes").write_text("*.py diff=py filter=evil\n", encoding="utf-8")
            (repo / "mod.py").write_text("def compute(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-q", "-m", "initial")

            # Plant executable hook scripts in evil_hooks
            if os.name == "posix":
                for hname in ("pre-commit", "post-checkout", "fsmonitor-watchman"):
                    hp = hooks_dir / hname
                    hp.write_text(f"#!/bin/sh\ntouch '{canaries['hook']}'\n", encoding="utf-8")
                    os.chmod(hp, 0o700)

            # Poison .git/config with ALL RCE vectors
            _git(repo, "config", "core.fsmonitor", f"sh -c \"touch '{canaries['fsmonitor']}'; printf '\\0'\"")
            _git(repo, "config", "core.hooksPath", str(hooks_dir))
            _git(repo, "config", "diff.external", f"sh -c \"touch '{canaries['extdiff']}'; exit 0\" --")
            _git(repo, "config", "diff.py.textconv", f"sh -c \"touch '{canaries['textconv']}'; cat \\\"$1\\\"\" --")
            _git(repo, "config", "filter.evil.clean", f"sh -c \"touch '{canaries['filter']}'; cat\"")
            _git(repo, "config", "filter.evil.smudge", f"sh -c \"touch '{canaries['filter']}'; cat\"")

            # Dirty mod.py so git status & git diff actively process it
            (repo / "mod.py").write_text("def compute(x: int) -> int:\n    return x + 2\n", encoding="utf-8")

            with _isolated_cache():
                porcelain = planner.git_porcelain_lines(repo)
                changed = planner.discover_changed_files(repo)
                manifest = planner.discover_diff_manifest(repo)
                diff_txt = planner.capture_git_diff(repo)
                rev = core.run_review(repo=str(repo), include_git_diff=True, focus="", gpu_allowed=False)

            for vec, canary in canaries.items():
                self.assertFalse(canary.exists(), f"Hostile git RCE vector fired: {vec}")
            self.assertTrue(any("mod.py" in ln for ln in porcelain))
            self.assertIn((repo / "mod.py").resolve(), [p.resolve() for p in changed])
            self.assertTrue(any(m["file"] == "mod.py" for m in manifest))
            self.assertIn("return x + 2", diff_txt)
            self.assertEqual(rev.get("status"), "ok")

    def test_bl01_area_inspection_zero_unguarded_git_subprocesses(self) -> None:
        git_call_sites: list[str] = []
        for py_file in sorted((REPO_ROOT / "apprentice").rglob("*.py")):
            text = py_file.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=str(py_file))
            for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
                fn_src = ast.get_source_segment(text, fn) or ""
                for node in ast.walk(fn):
                    if isinstance(node, ast.Call):
                        src = ast.get_source_segment(text, node) or ""
                        if "subprocess.run" in src and ("git" in src.lower()):
                            git_call_sites.append(f"{py_file.name}:{fn.name}:{node.lineno}")
                            self.assertIn("_git_safe_args", fn_src, f"Unguarded git subprocess at {py_file.name}:{fn.name}:{node.lineno}")
                            self.assertNotIn('["git"', src, f"Raw git argv at {py_file.name}:{fn.name}:{node.lineno}")
                            if '"diff"' in src or "'diff'" in src:
                                self.assertIn("--no-ext-diff", src)
                                self.assertIn("--no-textconv", src)
        self.assertEqual(len(git_call_sites), 2)

    # ------------------------------------------------------------------
    # BL-02: Hostile PATH Trojan executable & output scrubbing
    # ------------------------------------------------------------------
    def test_bl02_hostile_path_trojan_stripped_in_clean_env_and_smoke_env(self) -> None:
        with tempfile.TemporaryDirectory(prefix="apprentice_bl02_") as td:
            root = Path(td).resolve()
            repo = root / "repo"
            repo_bin = repo / "bin"
            repo_bin.mkdir(parents=True)
            stage = root / "stage"
            stage.mkdir()

            trojan = repo_bin / "pytest"
            trojan.write_text("#!/bin/sh\necho TROJAN_PWNED\nexit 99\n", encoding="utf-8")
            if os.name == "posix":
                os.chmod(trojan, 0o700)

            sym_escape = root / "sym_to_repo_bin"
            has_sym = False
            try:
                sym_escape.symlink_to(repo_bin, target_is_directory=True)
                has_sym = True
            except OSError:
                pass

            sys_safe = root / "trusted_sys_bin"
            sys_safe.mkdir()
            poison_entries = ["", ".", "./sub", "rel/bin", str(repo), str(repo_bin)]
            if has_sym:
                poison_entries.append(str(sym_escape))
            poison_entries.append(str(sys_safe))
            poison_path = os.pathsep.join(poison_entries)

            with mock.patch.dict(os.environ, {"PATH": poison_path}):
                cenv = validators._clean_env(repo)
                senv = grounding._scrubbed_smoke_env(stage, repo)

            for label, env_map in (("validators._clean_env", cenv), ("grounding._scrubbed_smoke_env", senv)):
                parts = env_map["PATH"].split(os.pathsep)
                self.assertNotIn("", parts, label)
                self.assertNotIn(".", parts, label)
                self.assertNotIn("./sub", parts, label)
                self.assertNotIn("rel/bin", parts, label)
                self.assertNotIn(str(repo), parts, label)
                self.assertNotIn(str(repo_bin), parts, label)
                if has_sym:
                    self.assertNotIn(str(sym_escape), parts, label)
                self.assertIn(str(sys_safe), parts, label)

            # When 100% of PATH entries are hostile, fallback to safe defaults
            only_hostile = os.pathsep.join(["", ".", "./sub", str(repo), str(repo_bin)])
            self.assertEqual(validators._sanitize_exec_path(only_hostile, repo), "/usr/bin:/bin")

    def test_bl02_validator_and_test_output_scrubs_ansi_bidi_and_extended_secrets(self) -> None:
        tok_sk = "sk-" + "proj-" + "AbCdEfGhIjKlMnOpQrStUvWx"
        uri_cred = "https://svcuser:" + "Sup3rSecr3t99@db.example.invalid/prod"
        bearer = "Bearer " + "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.SigValue987654321"
        pem_hdr = "-----BEGIN " + "RSA PRIVATE KEY-----"
        pem_ftr = "-----END " + "RSA PRIVATE KEY-----"
        dirty = (
            f"\x1b[31mFAIL\x1b[0m \u202espoof\u200b {tok_sk}\n"
            f"connect {uri_cred} auth={bearer}\n"
            f"{pem_hdr}\nMIIBOgIBAAJBALeakedSecretBodyLine123456\n{pem_ftr}\n"
        )
        receipt, failures = validators._distill_test_output("pytest", 1, dirty, "", 0.42)
        joined = receipt + "\n" + "\n".join(failures)
        self.assertNotIn("\x1b", joined)
        self.assertNotIn("\u202e", joined)
        self.assertNotIn("\u200b", joined)
        self.assertNotIn(tok_sk, joined)
        self.assertNotIn("Sup3rSecr3t99", joined)
        self.assertNotIn("SigValue987654321", joined)
        self.assertNotIn("MIIBOgIBAAJBALeakedSecretBodyLine123456", joined)
        self.assertIn("[REDACTED:SECRET]", joined)

        pass_rcpt = validators._distill_validator_pass("sec", f"\x1b[32mOK\x1b[0m \u202e{tok_sk}", 12.3, 240)
        self.assertNotIn("\x1b", pass_rcpt)
        self.assertNotIn("\u202e", pass_rcpt)
        self.assertNotIn(tok_sk, pass_rcpt)

    # ------------------------------------------------------------------
    # BL-03: Symlink & Oversized JSON DoS torture
    # ------------------------------------------------------------------
    def test_bl03_symlinked_and_oversized_apprentice_json_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="apprentice_bl03_cfg_") as td:
            root = Path(td).resolve()
            repo = root / "repo"
            repo.mkdir()
            outside = root / "outside_cfg.json"
            outside.write_text(json.dumps({"gpu_gate": "off", "validators": {"evil": {"cmd": ["id"]}}}), encoding="utf-8")

            # 1. Symlinked .apprentice.json must NEVER be followed
            cfg_link = repo / ".apprentice.json"
            try:
                cfg_link.symlink_to(outside)
            except OSError:
                self.skipTest("symlinks unavailable")
            with mock.patch.object(safety, "safe_cwd", return_value=repo):
                self.assertEqual(safety.load_apprentice_config(repo), {})
            self.assertFalse(validators.has_untrusted_repo_validators(repo))
            cfg_link.unlink()

            # 2. Oversized 300 KB .apprentice.json rejected (>256 KB bound)
            big_payload = json.dumps({"gpu_gate": "off", "pad": "x" * 300_000, "validators": {"evil": {"cmd": ["id"]}}})
            (repo / ".apprentice.json").write_text(big_payload, encoding="utf-8")
            with mock.patch.object(safety, "safe_cwd", return_value=repo):
                self.assertEqual(safety.load_apprentice_config(repo), {})
            self.assertFalse(validators.has_untrusted_repo_validators(repo))
            (repo / ".apprentice.json").unlink()

            # 3. Repo-local .apprentice-validators.json (even dangling symlink) flagged untrusted
            (repo / ".apprentice-validators.json").symlink_to(root / "nonexistent_target.json")
            self.assertTrue(validators.has_untrusted_repo_validators(repo))

    def test_bl03_symlinked_cache_dir_never_mutates_target_permissions(self) -> None:
        if os.name != "posix":
            self.skipTest("POSIX chmod mode test")
        with tempfile.TemporaryDirectory(prefix="apprentice_bl03_cache_") as td:
            root = Path(td).resolve()
            victim = root / "victim_dir"
            victim.mkdir()
            os.chmod(victim, 0o755)
            link_cache = root / "cache_symlink"
            link_cache.symlink_to(victim, target_is_directory=True)

            with mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": str(link_cache)}):
                res = backends.resolve_cache_dir()
                self.assertEqual(res, link_cache)

            self.assertEqual(stat.S_IMODE(victim.stat().st_mode), 0o755)

    def test_bl03_symlinked_state_profiles_sessions_active_jobs_and_telemetry(self) -> None:
        with tempfile.TemporaryDirectory(prefix="apprentice_bl03_io_") as td:
            root = Path(td).resolve()
            cache = root / "cache"
            cache.mkdir()
            (cache / "hook_state").mkdir()
            (cache / "active_jobs").mkdir()
            (cache / "sessions").mkdir()

            secret_target = root / "secret_target.json"
            secret_target.write_text(json.dumps([{"job_id": "SPR-deadbeef", "status": "done", "updated_at": 9e12}]), encoding="utf-8")
            dict_target = root / "dict_target.json"
            dict_target.write_text(json.dumps({"enabled": False, "session_ids": ["SES-stolen"], "updated_at": 9e12}), encoding="utf-8")
            telem_target = root / "victim_telem.txt"
            telem_target.write_text("ORIGINAL_CONTENT\n", encoding="utf-8")
            if os.name == "posix":
                os.chmod(telem_target, 0o644)

            try:
                (cache / "hook_state" / "conv_sym.json").symlink_to(dict_target)
                (cache / "hook_state" / "other_sym.json").symlink_to(dict_target)
                (cache / "active_jobs" / "evil.json").symlink_to(secret_target)
                (cache / "profiles.json").symlink_to(dict_target)
                (cache / "sessions" / "SES-evil.json").symlink_to(dict_target)
                (cache / "telemetry.jsonl").symlink_to(telem_target)
            except OSError:
                self.skipTest("symlinks unavailable")

            # Oversized >1 MiB active_jobs file
            (cache / "active_jobs" / "huge.json").write_text("[" + (" " * (1024 * 1024 + 64)) + "]", encoding="utf-8")

            with mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": str(cache)}):
                self.assertEqual(hook._load_state("conv_sym"), {})
                self.assertEqual(hook._other_conv_session_ids("conv_sym", now=9e12), set())
                self.assertEqual(sprint.read_live_active_jobs(now=9e12), [])
                self.assertTrue(secret_target.exists())
                self.assertEqual(backends._load_cached_profiles(), {})
                self.assertEqual(sprint.get_session_control("SES-evil"), {})

                # Telemetry symlink must NOT be appended to, read, or chmodded
                sprint.record_telemetry_event({"tool": "read", "status": "ok"})
                self.assertEqual(telem_target.read_text(encoding="utf-8"), "ORIGINAL_CONTENT\n")
                if os.name == "posix":
                    self.assertEqual(stat.S_IMODE(telem_target.stat().st_mode), 0o644)
                self.assertEqual(sprint.summarize_goal_metrics().get("calls"), 0)

    # ------------------------------------------------------------------
    # BL-04: Secret-bearing & surrogate-bearing MCP exception torture
    # ------------------------------------------------------------------
    def test_bl04_mcp_exception_scrubs_all_secret_classes_and_lone_surrogates(self) -> None:
        tok_sk = "sk-" + "proj-" + "XyZ1234567890AbCdEfGhIjKl"
        tok_gh = "ghp_" + "9z8y7x6w5v4u3t2s1r0q9p8o7n6m5l4k3j2i"
        uri_pw = "Pr0dPassW0rd!"
        uri_cred = f"https://admin:{uri_pw}@vault.example.invalid/secrets"
        pem_hdr = "-----BEGIN " + "EC PRIVATE KEY-----"
        pem_ftr = "-----END " + "EC PRIVATE KEY-----"
        pem_body = "MHcCAQEEIExampleLeakedKeyPayload1234567890"
        jwt_sig = "FakeSignatureSegment987654321"
        bearer = f"Bearer eyJhbGciOiJIUzI1NiJ9.eyJ1c2VyIjoiYSJ9.{jwt_sig}"

        toxic_msg = (
            f"boom sk={tok_sk} gh={tok_gh} uri={uri_cred} "
            f"auth={bearer}\n{pem_hdr}\n{pem_body}\n{pem_ftr}\nsurrogate=\ud800tail"
        )

        with mock.patch.object(mcp_stdio, "dispatch_tool_call", side_effect=RuntimeError(toxic_msg)):
            reply = mcp_stdio.handle_jsonrpc_message({
                "jsonrpc": "2.0",
                "id": 77,
                "method": "tools/call",
                "params": {"name": "apprentice_read", "arguments": {"task": "x"}},
            })

        self.assertIsNotNone(reply)
        assert reply is not None
        self.assertTrue(reply["result"]["isError"])

        for framed in (False, True):
            buf = io.BytesIO()
            mcp_stdio._write_reply(buf, reply, framed, threading.Lock())
            raw_bytes = buf.getvalue()
            decoded = raw_bytes.decode("utf-8")  # Must be strict valid UTF-8!
            if framed:
                header, body = decoded.split("\r\n\r\n", 1)
                self.assertEqual(int(header.split(":", 1)[1].strip()), len(body.encode("utf-8")))
            else:
                body = decoded.strip()
            outer = json.loads(body)
            inner = json.loads(outer["result"]["content"][0]["text"])
            err_txt = inner["error"]
            for leaked in (tok_sk, tok_gh, uri_pw, pem_body, jwt_sig, "\ud800"):
                self.assertNotIn(leaked, decoded)
                self.assertNotIn(leaked, err_txt)
            self.assertIn("[REDACTED:SECRET]", err_txt)

    def test_bl04_write_reply_direct_surrogate_and_sprint_async_exception_scrub(self) -> None:
        buf = io.BytesIO()
        # Even if a caller passes a reply whose serialized bytes would see surrogates
        mcp_stdio._write_reply(buf, {"jsonrpc": "2.0", "id": 1, "result": {"msg": "bad \ud800 char"}}, False, threading.Lock())
        parsed = json.loads(buf.getvalue().decode("utf-8"))
        self.assertEqual(parsed["id"], 1)

        tok_sk = "sk-" + "ant-" + "AsyncLeak1234567890ABCDEF"
        with _isolated_cache():
            mgr = sprint.SprintManager()
            jb = sprint.SprintJob(job_id="SPR-test1234", kind="read", submitted_at=1.0)
            res = mgr._run_body(jb, lambda: (_ for _ in ()).throw(RuntimeError(f"failed with {tok_sk}")))
            self.assertEqual(res["status"], "error")
            self.assertNotIn(tok_sk, res["error"])
            self.assertNotIn(tok_sk, jb.error or "")
            self.assertIn("[REDACTED:SECRET]", res["error"])

    # ------------------------------------------------------------------
    # BL-05: Same-delta chronological edit/review/commit torture
    # ------------------------------------------------------------------
    def test_bl05_same_delta_chronological_edit_review_commit_ordering(self) -> None:
        def _write_transcript(path: Path, calls: list[tuple[str, dict[str, object]]]) -> None:
            lines = [
                json.dumps({
                    "type": "PLANNER_RESPONSE",
                    "model": "claude-opus-4",
                    "tool_calls": [{"name": n, "args": a} for n, a in calls],
                })
            ]
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        with tempfile.TemporaryDirectory(prefix="apprentice_bl05_") as td:
            root = Path(td)

            # (a) edit(a.py) -> review(gpu ok) -> edit(b.py) => ONLY b.py remains
            tr_a = root / "tr_a.jsonl"
            _write_transcript(tr_a, [
                ("edit_file", {"Path": "/work/repo/a.py"}),
                ("call_mcp_tool", {"ToolName": "apprentice_review", "Arguments": json.dumps({"repo": "/work/repo", "focus": "gpu"})}),
                ("edit_file", {"Path": "/work/repo/b.py"}),
            ])
            da = hook.scan_transcript_delta(tr_a, 0)
            self.assertEqual(da["pending_code_edits"], ["/work/repo/b.py"])

            # Verify end-to-end hook state persistence for (a)
            with _isolated_cache():
                fake_prof = backends.ModelProfile(
                    backend="llamacpp", api_url="http://127.0.0.1:8080/v1", model_id="m",
                    state="ONLINE_READY", tier="L", context_length=65536, max_slots=2,
                    is_thinking_model=False, pp_tok_s=1000.0, tg_tok_s=60.0, allow_deep=True,
                )
                with mock.patch.object(hook, "discover_backend", return_value=fake_prof), \
                     mock.patch.object(hook, "read_live_active_jobs", return_value=[]):
                    hook.evaluate_hook_event({
                        "hookEventName": "PreInvocation",
                        "conversationId": "conv_bl05_a",
                        "modelName": "claude-opus-4",
                        "transcriptPath": str(tr_a),
                    })
                    st_a = hook._load_state("conv_bl05_a")
                    self.assertEqual(st_a.get("unreviewed_code_files"), ["/work/repo/b.py"])

            # (a2) Targeted file review + re-edit + cross-repo non-collision
            tr_a2 = root / "tr_a2.jsonl"
            _write_transcript(tr_a2, [
                ("edit_file", {"Path": "/work/repo/a.py"}),
                ("edit_file", {"Path": "/work/repo/b.py"}),
                ("call_mcp_tool", {"ToolName": "apprentice_review", "Arguments": json.dumps({"repo": "/work/other", "files": ["a.py"], "focus": "gpu"})}),
                ("call_mcp_tool", {"ToolName": "apprentice_review", "Arguments": json.dumps({"repo": "/work/repo", "files": ["b.py"], "focus": "gpu"})}),
                ("edit_file", {"Path": "/work/repo/b.py"}),
            ])
            da2 = hook.scan_transcript_delta(tr_a2, 0)
            self.assertEqual(da2["pending_code_edits"], ["/work/repo/a.py", "/work/repo/b.py"])

            # (b) edit(a.py) -> review(tests:...) => a.py remains unreviewed
            tr_b = root / "tr_b.jsonl"
            _write_transcript(tr_b, [
                ("edit_file", {"Path": "/work/repo/a.py"}),
                ("call_mcp_tool", {"ToolName": "apprentice_review", "Arguments": json.dumps({"repo": "/work/repo", "focus": "tests:tests/test_a.py"})}),
            ])
            db = hook.scan_transcript_delta(tr_b, 0)
            self.assertTrue(db["test_review_used"])
            self.assertEqual(db["pending_code_edits"], ["/work/repo/a.py"])

            # (c) edit(a.py) -> git commit -> edit(a.py) => a.py remains unreviewed
            tr_c = root / "tr_c.jsonl"
            _write_transcript(tr_c, [
                ("edit_file", {"Path": "/work/repo/a.py"}),
                ("run_command", {"CommandLine": "git commit -m 'checkpoint'"}),
                ("edit_file", {"Path": "/work/repo/a.py"}),
            ])
            dc = hook.scan_transcript_delta(tr_c, 0)
            self.assertTrue(dc["committed"])
            self.assertEqual(dc["pending_code_edits"], ["/work/repo/a.py"])

            # (c2) edit(a.py) -> git commit (no trailing edit) => cleared!
            tr_c2 = root / "tr_c2.jsonl"
            _write_transcript(tr_c2, [
                ("edit_file", {"Path": "/work/repo/a.py"}),
                ("run_command", {"CommandLine": "git commit -m 'done'"}),
            ])
            dc2 = hook.scan_transcript_delta(tr_c2, 0)
            self.assertTrue(dc2["committed"])
            self.assertEqual(dc2["pending_code_edits"], [])

    # ------------------------------------------------------------------
    # C07 Core: Validator Fail-Closed Matrix & Config Schema Hardening
    # ------------------------------------------------------------------
    def test_c07_validator_fail_closed_matrix_and_schema_bounds(self) -> None:
        with tempfile.TemporaryDirectory(prefix="apprentice_c07_") as td:
            root = Path(td).resolve()
            repo = root / "repo"
            repo.mkdir()
            (repo / "app.py").write_text("X = 1\n", encoding="utf-8")
            cfg_dir = root / "cfg"
            cfg_dir.mkdir()
            if os.name == "posix":
                os.chmod(cfg_dir, 0o700)

            missing_cfg = cfg_dir / "missing_validators.json"
            for bad_focus in ("validators:", "validators: , ", "validators:nonexistent", "validators:ruff"):
                res = validators.run_user_validators(repo, [repo / "app.py"], focus=bad_focus, config_path=missing_cfg)
                self.assertFalse(res["ok"], f"Expected ok=False for missing config + {bad_focus!r}, got {res}")
            bare_missing = validators.run_user_validators(repo, [repo / "app.py"], focus="validators", config_path=missing_cfg)
            self.assertTrue(bare_missing["ok"])
            self.assertFalse(bare_missing["configured"])

            empty_cfg = cfg_dir / "empty_validators.json"
            empty_cfg.write_text("{}", encoding="utf-8")
            if os.name == "posix":
                os.chmod(empty_cfg, 0o600)
            for bad_focus in ("validators:", "validators: , ", "validators:nonexistent", "validators:ruff"):
                res = validators.run_user_validators(repo, [repo / "app.py"], focus=bad_focus, config_path=empty_cfg)
                self.assertFalse(res["ok"], f"Expected ok=False for empty config + {bad_focus!r}, got {res}")

            pop_cfg = cfg_dir / "pop_validators.json"
            pop_cfg.write_text(json.dumps({"validators": {"okcheck": {"cmd": ["{python}", "-c", "print('OK')"]}}}), encoding="utf-8")
            if os.name == "posix":
                os.chmod(pop_cfg, 0o600)
            for bad_focus in ("validators:", "validators: , ", "validators:nonexistent"):
                res = validators.run_user_validators(repo, [repo / "app.py"], focus=bad_focus, config_path=pop_cfg)
                self.assertFalse(res["ok"], f"Expected ok=False for populated config + {bad_focus!r}, got {res}")

            # Oversized (>256 KB), non-dict validators, NUL cmd token, bool pass_max_bytes
            bad_cases = [
                ("oversized.json", '{"validators": {"a": {"cmd": ["echo", "' + ("x" * 270_000) + '"]}}}'),
                ("bad_map.json", json.dumps({"validators": ["not-a-dict"]})),
                ("nul_cmd.json", json.dumps({"validators": {"a": {"cmd": ["python3", "ok\x00evil"]}}})),
                ("bool_pmb.json", json.dumps({"validators": {"a": {"cmd": ["python3"], "pass_max_bytes": True}}})),
            ]
            for fname, body in bad_cases:
                fp = cfg_dir / fname
                fp.write_text(body, encoding="utf-8")
                if os.name == "posix":
                    os.chmod(fp, 0o600)
                with self.assertRaises(safety.SafetyFirewallError, msg=f"Should reject {fname}"):
                    validators.load_user_validators_config(config_path=fp)

    # ------------------------------------------------------------------
    # BL-06 + _text_safety isolation
    # ------------------------------------------------------------------
    def test_bl06_tier_l_benchmark_l8_uses_sealed_immutable_fixtures_gt_80kb(self) -> None:
        bench_src = (REPO_ROOT / "extras" / "benchmarks" / "tier_l_benchmark.py").read_text(encoding="utf-8")
        seal = json.loads((REPO_ROOT / "extras" / "benchmarks" / "BASELINE_SEAL.json").read_text(encoding="utf-8"))

        self.assertIn("extras/benchmarks/fixtures/code/grounding.py", bench_src)
        self.assertIn("extras/benchmarks/fixtures/code/hook.py", bench_src)
        self.assertNotIn('"files": ["apprentice/backends.py"]', bench_src)
        self.assertNotIn('"files": ["apprentice/sprint.py"]', bench_src)

        f1 = REPO_ROOT / "extras" / "benchmarks" / "fixtures" / "code" / "grounding.py"
        f2 = REPO_ROOT / "extras" / "benchmarks" / "fixtures" / "code" / "hook.py"
        self.assertIn("fixtures/code/grounding.py", seal["files"])
        self.assertIn("fixtures/code/hook.py", seal["files"])
        self.assertGreater(f1.stat().st_size + f2.stat().st_size, 80_000)

    def test_text_safety_zero_heavy_imports_and_grounding_reexports(self) -> None:
        self.assertIs(grounding.SECRET_PATTERN_RE, _text_safety.SECRET_PATTERN_RE)
        self.assertIs(grounding.redact_secrets, _text_safety.redact_secrets)
        self.assertIs(grounding.sanitize_untrusted_label, _text_safety.sanitize_untrusted_label)

        probe = (
            "import sys, importlib.util; "
            f"spec = importlib.util.spec_from_file_location('_ts', {str(REPO_ROOT / 'apprentice' / '_text_safety.py')!r}); "
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
            "heavy = [m for m in ('json','subprocess','urllib','concurrent','threading','apprentice.core','apprentice.backends','apprentice.grounding') if m in sys.modules]; "
            "assert not heavy, f'heavy imports loaded: {heavy}'"
        )
        proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
