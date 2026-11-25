"""Wave 2 Brick 2B tests: runtime.lifecycle safety, secret redaction, exclusive cross-process GPU gate,
lean post-action backend snapshot, CLI/MCP parity, and strict Wave 0/1 negative locks."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import apprentice.capabilities as capabilities
import apprentice.mcp_stdio as mcp_stdio
from apprentice.backends import ModelProfile, run_lifecycle_action
from apprentice.core import run_read, run_runtime
from apprentice.sprint import SprintManager, summarize_goal_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent


def _prof(*, state: str = "ONLINE_READY", tier: str = "M", model_id: str = "gemma-4-26b-a4b-it") -> ModelProfile:
    return ModelProfile(
        backend="lmstudio", api_url="http://127.0.0.1:1234/v1", state=state, model_id=model_id,
        context_length=49152, tier=tier, is_thinking_model=False, pp_tok_s=3500.0, tg_tok_s=75.0,
        max_slots=2, allow_deep=False, effective_slots=2,
    )


class TestWave2Brick2BLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        self._old_wave = os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        self._old_cmds = {k: os.environ.pop(k, None) for k in ("APPRENTICE_CMD_START", "APPRENTICE_CMD_LOAD", "APPRENTICE_CMD_UNLOAD", "APPRENTICE_CMD_STOP")}
        os.environ["APPRENTICE_CACHE_DIR"] = str(Path(self._tmp.name) / "cache")

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        if self._old_wave is None:
            os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        else:
            os.environ["APPRENTICE_WAVE_OVERRIDE"] = self._old_wave
        for k, v in self._old_cmds.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def test_wave0_and_wave1_rollback_block_lifecycle_direct_rpc_and_cli_with_zero_probes(self) -> None:
        self.assertEqual(capabilities.ENABLED_WAVE, "3B")
        os.environ["APPRENTICE_CMD_START"] = f"{sys.executable} -c 'print(1)'"
        for wave_env in ({"APPRENTICE_WAVE_OVERRIDE": "0"}, {"APPRENTICE_WAVE_OVERRIDE": "1"}):
            with mock.patch.dict(os.environ, wave_env), \
                 mock.patch("apprentice.core.discover_backend") as m_disc, \
                 mock.patch("apprentice.backends.subprocess.run") as m_sub:
                for act in ("start", "load", "unload", "stop"):
                    r = run_runtime(action=act, user_confirmed=True)
                    self.assertEqual((r["status"], r["capability"], r["required_wave"]), ("wave_disabled", "runtime.lifecycle", "2"))
                    rpc = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": act, "user_confirmed": True})
                    self.assertEqual(rpc["status"], "wave_disabled")
                m_disc.assert_not_called()
                m_sub.assert_not_called()

        for ov in ("0", "1"):
            env = {**os.environ, "APPRENTICE_WAVE_OVERRIDE": ov, "PYTHONPATH": str(REPO_ROOT)}
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "apprentice", "lifecycle", "start", "--confirm"],
                capture_output=True, text=True, env=env, timeout=10, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["status"], "wave_disabled")

    def test_confirmation_not_configured_profile_firewall_and_repo_config_isolation(self) -> None:
        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2"}), \
             mock.patch("apprentice.core.discover_backend") as m_disc, \
             mock.patch("apprentice.backends.subprocess.run") as m_sub:
            # 1) user_confirmed=False fails closed with 0 probes & 0 subprocesses
            for act in ("start", "load", "unload", "stop"):
                r = run_runtime(action=act, user_confirmed=False)
                self.assertEqual((r["status"], r["ok"], r["confirmation_required"], r["wave"]), ("confirmation_required", False, True, "2"))
                self.assertNotIn("profile", r)
                self.assertNotIn("backend", r)

            # 2) Unconfigured env var returns status='not_configured' with 0 probes & 0 subprocesses
            r_nc = run_runtime(action="load", profile_name="qwen3:8b", user_confirmed=True)
            self.assertEqual((r_nc["status"], r_nc["ok"], r_nc["env_var"]), ("not_configured", False, "APPRENTICE_CMD_LOAD"))
            self.assertNotIn("backend", r_nc)

            # 3) Adversarial profile names rejected fail-closed (incl. '..' traversal & '/' & shell metachars)
            os.environ["APPRENTICE_CMD_LOAD"] = f"{sys.executable} -c 'print(1)' {{profile}}"
            for bad in ("--evil", "-x", "foo --bar", "a..b", "../etc/passwd", "org/model", "a;rm -rf /", "$(id)", "x" * 65, ".hidden"):
                r_bad = run_runtime(action="load", profile_name=bad, user_confirmed=True)
                self.assertEqual((r_bad["status"], r_bad["ok"]), ("error", False), f"Accepted unsafe profile {bad!r}: {r_bad}")
                self.assertIn("INVALID_PROFILE", r_bad["error"])

            # 4) Bad shlex syntax fails closed cleanly
            os.environ["APPRENTICE_CMD_STOP"] = "echo 'unterminated"
            r_sh = run_runtime(action="stop", user_confirmed=True)
            self.assertEqual((r_sh["status"], r_sh["ok"]), ("error", False))
            self.assertIn("syntax", r_sh["error"].lower())

            # 5) Repo .apprentice.json CANNOT inject APPRENTICE_CMD_* lifecycle commands
            repo_dir = Path(self._tmp.name) / "untrusted_repo"
            repo_dir.mkdir()
            (repo_dir / ".apprentice.json").write_text(json.dumps({"APPRENTICE_CMD_UNLOAD": "echo pwned", "lifecycle": {"unload": "echo pwned"}}), encoding="utf-8")
            old_cwd = os.getcwd()
            try:
                os.chdir(repo_dir)
                r_iso = run_runtime(action="unload", user_confirmed=True)
                self.assertEqual(r_iso["status"], "not_configured")
            finally:
                os.chdir(old_cwd)

            m_disc.assert_not_called()
            m_sub.assert_not_called()

    def test_secret_redaction_stdin_devnull_safe_cwd_lean_backend_and_zero_quota_pollution(self) -> None:
        helper = Path(self._tmp.name) / "lc_echo.py"
        helper.write_text(
            "import os, sys\n"
            "fake_ant = 'sk-' + 'ant-api03-' + 'A' * 24\n"
            "fake_ghp = 'gh' + 'p_' + 'a' * 38\n"
            "print(f'loaded={sys.argv[1]} cwd={os.getcwd()} key={fake_ant}')\n"
            "print(f'warn token={fake_ghp}', file=sys.stderr)\n"
            "sys.exit(int(sys.argv[2]))\n",
            encoding="utf-8",
        )
        # Valid tags/aliases including ':' and '.'
        os.environ["APPRENTICE_CMD_LOAD"] = f"{sys.executable} -B {helper} {{profile}} 0"
        os.environ["APPRENTICE_CMD_STOP"] = f"{sys.executable} -B {helper} {{profile}} 2"
        pm = _prof()

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2"}), \
             mock.patch("apprentice.core.discover_backend", return_value=pm):
            r_ok = mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "load", "profile": "qwen3:8b", "user_confirmed": True})
            self.assertEqual((r_ok["status"], r_ok["ok"], r_ok["returncode"], r_ok["wave"]), ("ok", True, 0, "2"))
            self.assertIn("loaded=qwen3:8b", r_ok["stdout"])
            self.assertIn("[REDACTED:SECRET]", r_ok["stdout"])
            self.assertNotIn("sk-" + "ant-", r_ok["stdout"])
            self.assertIn("[REDACTED:SECRET]", r_ok["stderr"])
            self.assertNotIn("gh" + "p_", r_ok["stderr"])
            # Compact backend snapshot ONLY (no raw 24-field ModelProfile dump!)
            self.assertNotIn("profile", r_ok)
            self.assertEqual(set(r_ok["backend"].keys()), {"state", "backend", "model_id", "tier", "context_length", "max_slots", "vram_regime"})
            self.assertEqual(r_ok["backend"]["model_id"], "gemma-4-26b-a4b-it")
            self.assertNotIn("ledger", r_ok)

            # Nonzero return code -> status='error', ok=False, still redacted
            r_fail = run_runtime(action="stop", profile_name="", user_confirmed=True)
            self.assertEqual((r_fail["status"], r_fail["ok"], r_fail["returncode"]), ("error", False, 2))
            self.assertIn("loaded=default", r_fail["stdout"])
            self.assertNotIn("sk-" + "ant-", r_fail["stdout"])

            # TimeoutExpired & OSError redact secrets and return canonical error
            fake_aws = "AK" + "IA" + "IOSFODNN7EXAMPLE"
            with mock.patch("apprentice.backends.subprocess.run", side_effect=subprocess.TimeoutExpired(["cmd", fake_aws], 60)):
                r_to = run_lifecycle_action("load", profile_name="tier-s", user_confirmed=True)
                self.assertEqual((r_to["status"], r_to["ok"]), ("error", False))
                self.assertIn("[REDACTED:SECRET]", r_to["error"])
                self.assertNotIn(fake_aws, r_to["error"])

            # Verify stdin=DEVNULL is explicitly passed so subprocess cannot hijack MCP stdin
            with mock.patch("apprentice.backends.subprocess.run", return_value=subprocess.CompletedProcess(["ok"], 0, "ok", "")) as m_run:
                run_lifecycle_action("load", profile_name="tier-s", user_confirmed=True)
                self.assertIs(m_run.call_args.kwargs["stdin"], subprocess.DEVNULL)

            # Lifecycle calls NEVER pollute quota/read/review telemetry counters
            gm = summarize_goal_metrics()
            self.assertEqual((gm["calls"], gm["ok_calls"], gm["error_calls"]), (0, 0, 0))

        # Live CLI parity under APPRENTICE_WAVE_OVERRIDE=2
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "APPRENTICE_WAVE_OVERRIDE": "2"}
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "apprentice", "lifecycle", "load", "--profile", "tier-s.1", "--confirm", "--api-url", "http://127.0.0.1:1"],
            capture_output=True, text=True, env=env, timeout=10, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cli_out = json.loads(proc.stdout)
        self.assertEqual((cli_out["status"], cli_out["ok"]), ("ok", True))
        self.assertIn("loaded=tier-s.1", cli_out["stdout"])
        self.assertNotIn("sk-ant-", cli_out["stdout"])

    def test_exclusive_gpu_gate_blocks_lifecycle_during_inproc_async_and_external_process(self) -> None:
        pm = _prof()
        mgr = SprintManager()
        repo = Path(self._tmp.name) / "repo"
        repo.mkdir()
        (repo / "mod.py").write_text("def target(x): return x + 1\n" + "def p(x): return x\n" * 300, encoding="utf-8")
        os.environ["APPRENTICE_CMD_UNLOAD"] = f"{sys.executable} -B -c \"print('unloaded')\""

        # 1) In-process active Brick 2A async GPU job -> unload MUST fail closed with status='busy'!
        started, release = threading.Event(), threading.Event()
        def _slow_chat(_prof, **_kw):
            started.set()
            release.wait(timeout=3.0)
            return {
                "content": json.dumps({"summary": "ok", "items": [{"start_line": 1, "end_line": 1, "quote": "def target(x): return x + 1", "finding": "fn"}]}),
                "finish_reason": "stop", "prompt_tokens": 500, "completion_tokens": 30, "elapsed_s": 0.1,
                "saw_thinking": False, "context_truncated_by_server": False,
            }

        with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2"}), \
             mock.patch("apprentice.core.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.core.discover_backend", return_value=pm), \
             mock.patch("apprentice.core.chat_completion", side_effect=_slow_chat):
            sub = run_read(task="find target", mode="answer", files=["mod.py"], repo=str(repo), async_job=True)
            self.assertTrue(started.wait(timeout=2.0))
            r_busy = run_runtime(action="unload", user_confirmed=True)
            self.assertEqual((r_busy["status"], r_busy["ok"], r_busy["owner"]), ("busy", False, "standard"))
            self.assertEqual([j["job_id"] for j in r_busy["active_jobs"]], [sub["job_id"]])

            release.set()
            col = run_runtime(action="collect", job_ids=[sub["job_id"]], wait_seconds=3.0)
            self.assertEqual(col["completed_count"], 1)

            # Once collected, unload acquires exclusive gate, runs cleanly, and releases gate!
            r_ok = run_runtime(action="unload", user_confirmed=True)
            self.assertEqual((r_ok["status"], r_ok["ok"], r_ok["stdout"], mgr.active_slots()), ("ok", True, "unloaded", 0))

        # 2) External OS process holding gpu_gate.lock -> lifecycle returns status='busy', owner='external_process'!
        ready_flag = Path(self._tmp.name) / "ext_lock.flag"
        env_ext = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "APPRENTICE_CACHE_DIR": os.environ["APPRENTICE_CACHE_DIR"]}
        holder = subprocess.Popen(
            [
                sys.executable, "-B", "-c",
                (
                    "import pathlib, time; from apprentice.sprint import SprintManager; "
                    "m = SprintManager(); ok, _ = m.acquire_gpu_batch(timeout_s=2.0); "
                    f"assert ok; pathlib.Path({str(ready_flag)!r}).write_text('1'); time.sleep(5.0)"
                ),
            ],
            env=env_ext,
        )
        try:
            t_wait = time.monotonic() + 3.0
            while not ready_flag.is_file() and time.monotonic() < t_wait:
                time.sleep(0.02)
            self.assertTrue(ready_flag.is_file())
            with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "2"}), \
                 mock.patch("apprentice.core.get_sprint_manager", return_value=SprintManager()), \
                 mock.patch("apprentice.core.discover_backend", return_value=pm):
                r_ext = run_runtime(action="unload", user_confirmed=True)
                self.assertEqual((r_ext["status"], r_ext["ok"], r_ext["owner"]), ("busy", False, "external_process"))
        finally:
            if holder.poll() is None:
                holder.kill()
                holder.wait(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
