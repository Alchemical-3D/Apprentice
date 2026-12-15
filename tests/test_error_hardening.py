"""Pass 3 error-handling, fail-closed, and cross-OS resilience tests."""
from __future__ import annotations

import contextlib
import io
import subprocess
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import apprentice.backends as backends
import apprentice.draft_engine as draft_engine
import apprentice.planner as planner
import apprentice.validators as validators
from apprentice.backends import ModelProfile


class _FakeResp(io.BytesIO):
    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class TestErrorHardening(unittest.TestCase):
    def test_item3_1_http_json_fail_closed_invalid_and_non_dict_json(self) -> None:
        url = "http://127.0.0.1:8080/v1/models"

        # 1. Valid dict & empty body succeed
        with mock.patch.object(backends._LOOPBACK_OPENER, "open", return_value=_FakeResp(b'{"ok": true}')):
            self.assertEqual(backends.http_json(url), {"ok": True})
        with mock.patch.object(backends._LOOPBACK_OPENER, "open", return_value=_FakeResp(b"   ")):
            self.assertEqual(backends.http_json(url), {})

        # 2. Malformed JSON (e.g. HTML 200 error page) raises Invalid JSON, NOT Connection failed
        with mock.patch.object(backends._LOOPBACK_OPENER, "open", return_value=_FakeResp(b"<html>502</html>")):
            with self.assertRaises(RuntimeError) as ctx:
                backends.http_json(url)
            self.assertIn("Invalid JSON", str(ctx.exception))
            self.assertNotIn("Connection failed", str(ctx.exception))

        # 3. Non-dict valid JSON (e.g. array/scalar) fails closed with Invalid JSON object
        for payload in (b"[1, 2, 3]", b'"hello"', b"42"):
            with mock.patch.object(backends._LOOPBACK_OPENER, "open", return_value=_FakeResp(payload)):
                with self.assertRaises(RuntimeError) as ctx:
                    backends.http_json(url)
                self.assertIn("Invalid JSON object", str(ctx.exception))

    def test_item3_2_draft_engine_timeout_and_outline_oserror(self) -> None:
        class _FakeMgr:
            def active_slots(self) -> int:
                return 1

            @contextlib.contextmanager
            def gpu_slot(self, **kw: object):
                yield True, None

        prof = ModelProfile(
            backend="llama_cpp", api_url="http://127.0.0.1:8080/v1", state="ONLINE_READY",
            model_id="mock-M", context_length=49152, tier="M", is_thinking_model=False,
            pp_tok_s=1500.0, tg_tok_s=68.0, max_slots=2, allow_deep=False, effective_slots=2,
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plan = types.SimpleNamespace(raw_input_bytes=0, chunks=[])
            prepared = {
                "target_file": "scratch/demo.py", "safe_name": "demo.py", "prompt": "write demo",
                "repo_root": root, "stage_root": root / "stage", "plan": plan,
                "in_tok": 64, "draft_max_out": 1024, "eff_ctx": 24576, "eff_slots": 2, "need_exclusive": False,
            }
            # 1. Both TimeoutError and RuntimeError('Read timeout') classify as status='timeout'
            for exc in (TimeoutError("socket wait"), RuntimeError("Read timeout from backend")):
                with mock.patch.object(draft_engine, "record_telemetry_event"):
                    res = draft_engine.execute_bounded_draft(
                        prof=prof, prepared=prepared, wave="3B", smoke_cmd=None, apply_on_ok=False,
                        is_async=False, turn_budget_s=60.0, chat_fn=mock.Mock(side_effect=exc),
                        mgr=_FakeMgr(), t0=time.perf_counter(),
                    )
                self.assertEqual(res["status"], "timeout")

            # 2. OSError during post-draft build_code_outline degrades gracefully without crashing
            ok_comp = {"content": "```python\nx = 1\n```", "completion_tokens": 10, "prompt_tokens": 20, "finish_reason": "stop", "elapsed_s": 0.1}
            with mock.patch.object(draft_engine, "record_telemetry_event"), \
                 mock.patch.object(draft_engine, "build_code_outline", side_effect=OSError("gone")):
                res_ok = draft_engine.execute_bounded_draft(
                    prof=prof, prepared=prepared, wave="3B", smoke_cmd=None, apply_on_ok=False,
                    is_async=False, turn_budget_s=60.0, chat_fn=mock.Mock(return_value=ok_comp),
                    mgr=_FakeMgr(), t0=time.perf_counter(),
                )
            self.assertEqual(res_ok["status"], "ok")
            self.assertNotIn("outline", res_ok)

    def test_item3_3_planner_git_helpers_narrow_excepts_and_utf8_replace(self) -> None:
        from apprentice import git_diff
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".git").mkdir()
            # 1. Subprocess/OS failures degrade cleanly to [] / ""
            for exc in (OSError("git missing"), subprocess.TimeoutExpired(["git"], 10)):
                with mock.patch.object(git_diff.subprocess, "run", side_effect=exc):
                    self.assertEqual(git_diff.git_porcelain_lines(root), [])
                    self.assertEqual(git_diff._run_git_diff_fallback(root, [], []), "")

            # 2. Non-subprocess programming bugs (e.g. TypeError) are NOT silently swallowed
            with mock.patch.object(git_diff.subprocess, "run", side_effect=TypeError("bad arg")):
                with self.assertRaises(TypeError):
                    git_diff.git_porcelain_lines(root)
                with self.assertRaises(TypeError):
                    git_diff._run_git_diff_fallback(root, [], [])

            # 3. encoding='utf-8' + errors='replace' passed explicitly
            fake_proc = types.SimpleNamespace(returncode=0, stdout=" M a.py\n")
            with mock.patch.object(git_diff.subprocess, "run", return_value=fake_proc) as m_run:
                self.assertEqual(git_diff.git_porcelain_lines(root), [" M a.py"])
                _, kw = m_run.call_args
                self.assertEqual(kw.get("encoding"), "utf-8")
                self.assertEqual(kw.get("errors"), "replace")

    def test_item3_4_installer_atomic_write_cleanup_and_corrupt_manifest_uninstall(self) -> None:
        import importlib.util
        inst_path = Path(__file__).resolve().parents[1] / "scripts" / "install.py"
        spec = importlib.util.spec_from_file_location("apprentice_install_test", inst_path)
        assert spec and spec.loader
        inst = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(inst)

        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            home.mkdir()
            dst = home / ".gemini" / "config" / "plugins" / "apprentice"
            # 1. Normal atomic install leaves zero .tmp files behind
            res = inst.install_bundle("antigravity", dst, home=home, cwd=home)
            self.assertEqual(res["status"], "installed")
            self.assertEqual(list(dst.rglob("*.tmp")), [])

            # 2. Simulated failure during os.replace cleans up orphan .tmp file and preserves existing hooks.json
            orig_hooks = (dst / "hooks.json").read_bytes()
            (dst / "hooks.json").write_bytes(orig_hooks + b" ")  # force out-of-sync
            with mock.patch.object(inst.os, "replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    inst.install_bundle("antigravity", dst, home=home, cwd=home)
            self.assertEqual(list(dst.rglob("*.tmp")), [])

            # 3. Corrupt .apprentice-manifest.json falls back cleanly on uninstall_bundle
            (dst / inst.MANIFEST_NAME).write_text("{corrupt json", encoding="utf-8")
            ures = inst.uninstall_bundle(dst, home=home, cwd=home)
            self.assertEqual(ures["status"], "uninstalled")
            self.assertFalse(dst.exists())

    def test_item3_5_validators_non_utf8_subprocess_output_does_not_crash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tfile = root / "test_bin_out.py"
            tfile.write_text(
                "import sys, unittest\n"
                "class T(unittest.TestCase):\n"
                "    def test_non_utf8(self):\n"
                "        sys.stdout.buffer.write(b'bad:\\xff\\xfe\\n')\n"
                "        sys.stdout.buffer.flush()\n",
                encoding="utf-8",
            )
            res = validators.run_test_distiller(root, focus="tests:test_bin_out.py", timeout_s=15.0)
            self.assertTrue(res["ok"], f"Expected PASS on non-UTF-8 test stdout, got: {res}")
            self.assertIn("PASS", res["receipt"])


if __name__ == "__main__":
    unittest.main()
