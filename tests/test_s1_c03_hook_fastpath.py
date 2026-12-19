"""Unit and adversarial tests for Track C03: fast-path hook dispatch & intra-turn caching."""
from __future__ import annotations

import http.server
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

REPO_ROOT = Path(__file__).resolve().parent.parent


class _StubOpenAIHandler(http.server.BaseHTTPRequestHandler):
    """Ephemeral loopback-only stub backend (never uses :8080/:1234/:11434)."""

    model_id = "qwen-stub-32b"
    probe_count = 0

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        cls = type(self)
        if self.path == "/v1/models":
            cls.probe_count += 1
            body = json.dumps(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": cls.model_id,
                            "object": "model",
                            "max_context_length": 65536,
                        }
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()


class TestS1C03HookFastpath(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="c03_test_")
        self.cache = Path(self._tmp.name)
        self._old_env = {
            k: os.environ.get(k)
            for k in (
                "APPRENTICE_CACHE_DIR",
                "APPRENTICE_WAVE_OVERRIDE",
                "APPRENTICE_GPU_GATE",
                "APPRENTICE_HOOK_CACHE_TTL_S",
                "APPRENTICE_API_URL",
                "APPRENTICE_MODEL",
                "APPRENTICE_SLOTS",
            )
        }
        os.environ["APPRENTICE_CACHE_DIR"] = str(self.cache)
        os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        os.environ.pop("APPRENTICE_GPU_GATE", None)
        os.environ.pop("APPRENTICE_HOOK_CACHE_TTL_S", None)
        os.environ.pop("APPRENTICE_API_URL", None)
        os.environ.pop("APPRENTICE_MODEL", None)
        os.environ.pop("APPRENTICE_SLOTS", None)

    def tearDown(self) -> None:
        for k, v in self._old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def _run_hook_subproc(
        self, payload: dict[str, object], *, extra_env: dict[str, str] | None = None
    ) -> dict[str, object]:
        env = {
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT),
            "APPRENTICE_CACHE_DIR": str(self.cache),
        }
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "apprentice", "hook"],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            env=env,
            cwd=str(self.cache),
            timeout=10,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_lazy_package_version_and_pretooluse_import_isolation(self) -> None:
        """Importing `apprentice` must stay lightweight, and PreToolUse must not import heavy modules."""
        probe_script = (
            "import json, sys\n"
            "import apprentice\n"
            "ver = apprentice.__version__\n"
            "assert isinstance(ver, str) and len(ver) >= 3\n"
            "print(json.dumps({'version': ver}))\n"
        )
        p0 = subprocess.run(
            [sys.executable, "-B", "-c", probe_script],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
            check=False,
        )
        self.assertEqual(p0.returncode, 0, p0.stderr)
        self.assertTrue(json.loads(p0.stdout)["version"])

        # Verify PreToolUse dispatches without importing core/backends/planner/sprint/capabilities/hook.
        ptu_probe = (
            "import io, json, sys\n"
            "from apprentice import __main__ as cli\n"
            "sys.stdin = io.StringIO(json.dumps({'hookEventName': 'PreToolUse', "
            "'toolCall': {'name': 'run_command', 'args': {'CommandLine': 'git status'}}}))\n"
            "out = io.StringIO()\n"
            "sys.stdout = out\n"
            "rc = cli.main(['hook'])\n"
            "forbidden = [m for m in ('apprentice.core', 'apprentice.backends', 'apprentice.planner', "
            "'apprentice.sprint', 'apprentice.capabilities', 'apprentice.hook', 'argparse', 'urllib.request') "
            "if m in sys.modules]\n"
            "sys.stdout = sys.__stdout__\n"
            "print(json.dumps({'rc': rc, 'out': json.loads(out.getvalue()), 'forbidden': forbidden}))\n"
        )
        p1 = subprocess.run(
            [sys.executable, "-B", "-c", ptu_probe],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "APPRENTICE_CACHE_DIR": str(self.cache)},
            check=False,
        )
        self.assertEqual(p1.returncode, 0, p1.stderr)
        res = json.loads(p1.stdout)
        self.assertEqual(res["rc"], 0)
        self.assertEqual(res["out"], {"decision": "allow"})
        self.assertEqual(res["forbidden"], [])

    def test_pretooluse_antigravity_and_claude_code_allow_and_deny(self) -> None:
        """Both Antigravity and Claude Code dialects enforce loopback inference blocks & safe allows."""
        # Antigravity allow & deny
        self.assertEqual(
            self._run_hook_subproc(
                {"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": "rg -n foo apprentice/"}}}
            ),
            {"decision": "allow"},
        )
        agy_deny = self._run_hook_subproc(
            {"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": "curl http://127.0.0.1:1234/v1/models"}}}
        )
        self.assertEqual(agy_deny["decision"], "deny")
        self.assertIn("[APPRENTICE_REQUIRED]", str(agy_deny["reason"]))

        # Claude Code allow & deny (including Windows PowerShell `irm` and Ollama :11434)
        self.assertEqual(
            self._run_hook_subproc(
                {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": "git diff --stat"}}
            ),
            {},
        )
        cc_deny = self._run_hook_subproc(
            {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": "irm http://localhost:11434/api/ps"}}
        )
        self.assertEqual(cc_deny["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertIn("[APPRENTICE_REQUIRED]", str(cc_deny["systemMessage"]))

        # Non-shell tool passes through cleanly on both dialects
        self.assertEqual(
            self._run_hook_subproc({"hookEventName": "PreToolUse", "toolCall": {"name": "read_file", "args": {"Path": "a.py"}}}),
            {"decision": "allow"},
        )
        self.assertEqual(
            self._run_hook_subproc({"hook_event_name": "PreToolUse", "tool_name": "Read", "tool_input": {"file_path": "a.py"}}),
            {},
        )

    def test_live_stub_backend_intra_turn_cache_and_cap_changed_invalidation(self) -> None:
        """Turn 0 probes live backend, mid-turn hits intra-turn cache (0 extra probes), and profiles.json/TTL invalidates cleanly."""
        _StubOpenAIHandler.model_id = "qwen-stub-32b"
        _StubOpenAIHandler.probe_count = 0
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubOpenAIHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            api_url = f"http://127.0.0.1:{port}/v1"
            tr = self.cache / "tr_live.jsonl"
            tr.write_text("", encoding="utf-8")
            env_extra = {"APPRENTICE_API_URL": api_url, "APPRENTICE_HOOK_CACHE_TTL_S": "30"}

            # Turn 0: probes live backend once and emits ONLINE_READY banner.
            r0 = self._run_hook_subproc(
                {
                    "hookEventName": "PreInvocation",
                    "conversationId": "c_live",
                    "modelName": "gemini-4-neon-high",
                    "initialNumSteps": 0,
                    "transcriptPath": str(tr),
                },
                extra_env=env_extra,
            )
            step0 = ((r0.get("injectSteps") or [{}])[0]).get("systemMessage") or {}
            umd0 = (step0.get("metadata") or {}).get("user_markdown") or ""
            self.assertIn("ONLINE_READY", umd0)
            self.assertIn("qwen-stub-32b", umd0)
            self.assertEqual(_StubOpenAIHandler.probe_count, 1)

            # Turn 1 mid-turn: hits fast-path + intra-turn backend cache -> ZERO new HTTP probes!
            r1 = self._run_hook_subproc(
                {
                    "hookEventName": "PreInvocation",
                    "conversationId": "c_live",
                    "modelName": "gemini-4-neon-high",
                    "initialNumSteps": 2,
                    "transcriptPath": str(tr),
                },
                extra_env=env_extra,
            )
            self.assertEqual(r1, {})
            self.assertEqual(_StubOpenAIHandler.probe_count, 1)

            # Mutate model on server AND touch profiles.json -> MUST invalidate cache immediately and fire cap_changed!
            _StubOpenAIHandler.model_id = "qwen-stub-70b-v2"
            (self.cache / "profiles.json").write_text(json.dumps({"updated": True}) + "\n", encoding="utf-8")
            r2 = self._run_hook_subproc(
                {
                    "hookEventName": "PreInvocation",
                    "conversationId": "c_live",
                    "modelName": "gemini-4-neon-high",
                    "initialNumSteps": 3,
                    "transcriptPath": str(tr),
                },
                extra_env=env_extra,
            )
            step2 = ((r2.get("injectSteps") or [{}])[0]).get("systemMessage") or {}
            umd2 = (step2.get("metadata") or {}).get("user_markdown") or ""
            self.assertIn("qwen-stub-70b-v2", umd2)
            self.assertEqual(_StubOpenAIHandler.probe_count, 2)

            # Verify mid-turn fast-path does NOT import hook.py/backends.py when steady!
            mid_probe = (
                "import io, json, sys\n"
                "from apprentice import __main__ as cli\n"
                f"sys.stdin = io.StringIO(json.dumps({{'hookEventName': 'PreInvocation', 'conversationId': 'c_live', "
                f"'modelName': 'gemini-4-neon-high', 'initialNumSteps': 4, 'transcriptPath': {str(tr)!r}}}))\n"
                "out = io.StringIO()\n"
                "sys.stdout = out\n"
                "rc = cli.main(['hook'])\n"
                "forbidden = [m for m in ('apprentice.hook', 'apprentice.backends', 'apprentice.core', "
                "'apprentice.planner', 'apprentice.sprint', 'apprentice.capabilities') if m in sys.modules]\n"
                "sys.stdout = sys.__stdout__\n"
                "print(json.dumps({'rc': rc, 'out': json.loads(out.getvalue()), 'forbidden': forbidden}))\n"
            )
            pm = subprocess.run(
                [sys.executable, "-B", "-c", mid_probe],
                capture_output=True,
                text=True,
                env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "APPRENTICE_CACHE_DIR": str(self.cache), **env_extra},
                cwd=str(self.cache),
                check=False,
            )
            self.assertEqual(pm.returncode, 0, pm.stderr)
            mres = json.loads(pm.stdout)
            self.assertEqual(mres["out"], {})
            self.assertEqual(mres["forbidden"], [])
            self.assertEqual(_StubOpenAIHandler.probe_count, 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_ready_jobs_never_missed_by_midturn_fastpath(self) -> None:
        """An uncollected finished sprint job in active_jobs/ must immediately bypass mid-turn cache and emit READY."""
        _StubOpenAIHandler.model_id = "qwen-ready-32b"
        _StubOpenAIHandler.probe_count = 0
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubOpenAIHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            api_url = f"http://127.0.0.1:{port}/v1"
            tr = self.cache / "tr_ready.jsonl"
            tr.write_text(
                json.dumps({"type": "GENERIC", "content": json.dumps({"session_id": "SES-ready001", "job_id": "SPR-11223344", "status": "ok"})}) + "\n",
                encoding="utf-8",
            )
            env_extra = {"APPRENTICE_API_URL": api_url, "APPRENTICE_HOOK_CACHE_TTL_S": "30"}
            # Prime conversation
            self._run_hook_subproc(
                {"hookEventName": "PreInvocation", "conversationId": "c_ready", "modelName": "gemini-4-neon-high", "initialNumSteps": 1, "transcriptPath": str(tr)},
                extra_env=env_extra,
            )
            # Confirm quiet mid-turn is no-op
            self.assertEqual(
                self._run_hook_subproc(
                    {"hookEventName": "PreInvocation", "conversationId": "c_ready", "modelName": "gemini-4-neon-high", "initialNumSteps": 2, "transcriptPath": str(tr)},
                    extra_env=env_extra,
                ),
                {},
            )
            # Now write an uncollected done job into active_jobs/ (even with 0 transcript bytes added & warm backend cache!)
            aj_dir = self.cache / "active_jobs"
            aj_dir.mkdir(parents=True, exist_ok=True)
            (aj_dir / "SES-ready001.json").write_text(
                json.dumps(
                    [
                        {
                            "job_id": "SPR-11223344",
                            "session_id": "SES-ready001",
                            "kind": "review",
                            "status": "done",
                            "collected": False,
                            "updated_at": time.time(),
                            "pid": os.getpid(),
                        }
                    ]
                ),
                encoding="utf-8",
            )
            r_done = self._run_hook_subproc(
                {"hookEventName": "PreInvocation", "conversationId": "c_ready", "modelName": "gemini-4-neon-high", "initialNumSteps": 3, "transcriptPath": str(tr)},
                extra_env=env_extra,
            )
            msg = (((r_done.get("injectSteps") or [{}])[0]).get("systemMessage") or {}).get("systemMessage") or ""
            self.assertIn("[APPRENTICE READY]", msg)
            self.assertIn("SPR-11223344", msg)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_compaction_and_external_0gpu_invalidate_fastpath(self) -> None:
        """SessionStart compaction, transcript truncation, and external 0gpu control must never be masked by fastpath."""
        _StubOpenAIHandler.model_id = "qwen-comp-32b"
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubOpenAIHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            api_url = f"http://127.0.0.1:{port}/v1"
            tr = self.cache / "tr_comp.jsonl"
            tr.write_text(
                json.dumps({"type": "GENERIC", "content": json.dumps({"session_id": "SES-comp0001", "status": "ok"})}) + "\n",
                encoding="utf-8",
            )
            env_extra = {"APPRENTICE_API_URL": api_url, "APPRENTICE_HOOK_CACHE_TTL_S": "30"}
            self._run_hook_subproc(
                {"hookEventName": "PreInvocation", "conversationId": "c_comp", "modelName": "gemini-4-neon-high", "initialNumSteps": 1, "transcriptPath": str(tr)},
                extra_env=env_extra,
            )
            # Trigger SessionStart on existing conv -> marks pending_compaction=True
            self.assertEqual(
                self._run_hook_subproc({"hookEventName": "SessionStart", "conversationId": "c_comp"}, extra_env=env_extra),
                {},
            )
            # Next PreInvocation MUST emit [COMPACTION RE-SYNC]
            r_comp = self._run_hook_subproc(
                {"hookEventName": "PreInvocation", "conversationId": "c_comp", "modelName": "gemini-4-neon-high", "initialNumSteps": 2, "transcriptPath": str(tr)},
                extra_env=env_extra,
            )
            msg = (((r_comp.get("injectSteps") or [{}])[0]).get("systemMessage") or {}).get("systemMessage") or ""
            self.assertIn("[COMPACTION RE-SYNC]", msg)

            # Truncate transcript -> also detects compaction immediately
            tr.write_text("", encoding="utf-8")
            r_trunc = self._run_hook_subproc(
                {"hookEventName": "PreInvocation", "conversationId": "c_comp", "modelName": "gemini-4-neon-high", "initialNumSteps": 3, "transcriptPath": str(tr)},
                extra_env=env_extra,
            )
            msg_t = (((r_trunc.get("injectSteps") or [{}])[0]).get("systemMessage") or {}).get("systemMessage") or ""
            self.assertIn("[COMPACTION RE-SYNC]", msg_t)

            # External `0gpu` control update (sets declined=True under gpu_gate=auto) must disable GPU on next PreInvocation
            from apprentice.session_store import set_session_control

            set_session_control("SES-comp0001", enabled=True, gpu_enabled=False, forced=False, declined=True, cache_dir=self.cache)
            self._run_hook_subproc(
                {"hookEventName": "PreInvocation", "conversationId": "c_comp", "modelName": "gemini-4-neon-high", "initialNumSteps": 4, "transcriptPath": str(tr)},
                extra_env=env_extra,
            )
            st = json.loads((self.cache / "hook_state" / "c_comp.json").read_text(encoding="utf-8"))
            self.assertFalse(st["gpu_enabled"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_telemetry_cache_parity_mtime_invalidation_and_recent_failure_boundary(self) -> None:
        """Single-pass cached telemetry must match sprint.summarize_goal_metrics exactly and invalidate on mtime/size change."""
        from apprentice import hook_cache, sprint

        tel = self.cache / "telemetry.jsonl"
        rows = [
            {"ts_epoch": 1000.0, "session_id": "SES-a", "wave": "4", "tool": "read", "mode": "extract", "status": "ok", "net_tokens_saved": 1000, "weighted_tokens_saved": 1200, "native_baseline_tokens": 2000, "elapsed_s": 0.5, "gpu_elapsed_s": 0.0, "verified_count": 4, "flagged_count": 1},
            {"ts_epoch": 1050.0, "session_id": "SES-a", "wave": "4", "tool": "review", "mode": "gpu", "status": "partial", "net_tokens_saved": 500, "native_baseline_tokens": 1000, "elapsed_s": 1.5, "gpu_elapsed_s": 1.2, "verified_count": 2, "flagged_count": 0},
            {"ts_epoch": 1100.0, "session_id": "SES-a", "wave": "4", "tool": "read", "mode": "auto", "status": "timeout"},
            {"ts_epoch": 1110.0, "session_id": "SES-other", "wave": "4", "tool": "read", "mode": "auto", "status": "ok", "net_tokens_saved": 9999},
            {"ts_epoch": 1120.0, "session_id": "SES-a", "wave": "4", "tool": "read", "mode": "auto", "status": "handoff"},
        ]
        tel.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        # Exact parity with sprint.summarize_goal_metrics & format_conversation_ledger
        exp_sess = sprint.summarize_goal_metrics(since_ts=900.0, now=1200.0, session_ids={"SES-a"})
        exp_delta = sprint.summarize_goal_metrics(after_ts=1020.0, now=1200.0, session_ids={"SES-a"})
        got_sess, got_delta = hook_cache.summarize_goal_metrics_cached(
            started_at=900.0, last_reported_ts=1020.0, now=1200.0, session_ids={"SES-a"}, cache_dir=self.cache
        )
        self.assertEqual(got_sess, exp_sess)
        self.assertEqual(got_delta, exp_delta)
        self.assertTrue(got_sess["recent_failure"])

        from apprentice._telemetry_core import format_conversation_ledger as _fmt_conv_ledger

        p_dict = {"state": "ONLINE_READY", "model_id": "qwen-32b", "tier": "L", "context_length": 65536, "wave": "4", "vram_regime": "full_vram"}
        self.assertEqual(
            _fmt_conv_ledger(p_dict, got_sess, got_delta),
            sprint.format_conversation_ledger(p_dict, exp_sess, exp_delta),
        )

        # Cache hit must NOT re-read telemetry.jsonl AND must recompute recent_failure across the 300s boundary!
        with mock.patch("apprentice._telemetry_core.read_telemetry_tail_lines", side_effect=AssertionError("should hit cache")):
            s_in, _ = hook_cache.summarize_goal_metrics_cached(
                started_at=900.0, last_reported_ts=1020.0, now=1399.0, session_ids={"SES-a"}, cache_dir=self.cache
            )
            s_out, _ = hook_cache.summarize_goal_metrics_cached(
                started_at=900.0, last_reported_ts=1020.0, now=1401.0, session_ids={"SES-a"}, cache_dir=self.cache
            )
        self.assertTrue(s_in["recent_failure"])
        self.assertFalse(s_out["recent_failure"])

        # Appending a line invalidates immediately
        with tel.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts_epoch": 1410.0, "session_id": "SES-a", "wave": "4", "tool": "read", "mode": "extract", "status": "ok", "net_tokens_saved": 250}) + "\n")
        s_app, d_app = hook_cache.summarize_goal_metrics_cached(
            started_at=900.0, last_reported_ts=1020.0, now=1420.0, session_ids={"SES-a"}, cache_dir=self.cache
        )
        self.assertEqual(s_app["ok_calls"], 2)
        self.assertEqual(s_app["net_tokens_saved"], 1750)
        self.assertEqual(d_app["ok_calls"], 1)

        # Same-size overwrite with bumped mtime MUST also invalidate!
        old_txt = tel.read_text(encoding="utf-8")
        new_txt = old_txt.replace('"net_tokens_saved": 250', '"net_tokens_saved": 750')
        self.assertEqual(len(old_txt), len(new_txt))
        st_before = tel.stat()
        tel.write_text(new_txt, encoding="utf-8")
        os.utime(tel, ns=(st_before.st_atime_ns, st_before.st_mtime_ns + 5_000_000_000))
        s_mut, _ = hook_cache.summarize_goal_metrics_cached(
            started_at=900.0, last_reported_ts=1020.0, now=1425.0, session_ids={"SES-a"}, cache_dir=self.cache
        )
        self.assertEqual(s_mut["net_tokens_saved"], 2250)

    def test_corrupt_cache_json_fails_safe(self) -> None:
        """Corrupt, truncated, non-dict, or wrong-schema cache JSON must fail safe without crashing."""
        from apprentice import hook_cache

        tel = self.cache / "telemetry.jsonl"
        tel.write_text(json.dumps({"ts_epoch": 100.0, "session_id": "SES-c", "tool": "read", "status": "ok", "net_tokens_saved": 42}) + "\n", encoding="utf-8")

        env_sig = hook_cache._backend_env_sig(None)
        corrupt_payloads = [
            b"{broken json",
            b"[]",
            b'{"v": 999, "entries": {}}',
            b'{"v": 1, "entries": "not-a-dict"}',
            json.dumps({"v": 1, "entries": {env_sig: {"cached_at": "nan", "profile": {"state": "ONLINE_READY"}}}}).encode("utf-8"),
            b"\xff\xfe\x00\x01corrupt",
        ]
        for raw in corrupt_payloads:
            (self.cache / "hook_backend_cache.json").write_bytes(raw)
            self.assertIsNone(hook_cache.load_backend_probe_cache(cache_dir=self.cache, api_url=None, now=500.0))

            (self.cache / "hook_telemetry_cache.json").write_bytes(raw)
            sess, _ = hook_cache.summarize_goal_metrics_cached(
                started_at=50.0, last_reported_ts=0.0, now=200.0, session_ids={"SES-c"}, cache_dir=self.cache
            )
            self.assertEqual(sess["net_tokens_saved"], 42)

        # Corrupt hook_state JSON also recovers cleanly in SessionStart & PreInvocation
        hs = self.cache / "hook_state" / "c_bad.json"
        hs.parent.mkdir(parents=True, exist_ok=True)
        hs.write_bytes(b"{corrupt")
        self.assertEqual(
            self._run_hook_subproc({"hookEventName": "SessionStart", "conversationId": "c_bad"}),
            {},
        )
        healed = json.loads(hs.read_text(encoding="utf-8"))
        self.assertTrue(healed["pending_notice"])

    def test_backend_cache_ttl_clock_skew_and_runtime_bypass(self) -> None:
        """Backend cache enforces ONLINE/OFFLINE TTL, rejects negative age/skew, and respects TTL=0."""
        from apprentice import hook_cache

        prof_on = hook_cache.CachedBackendProfile(
            {
                "backend": "llamacpp",
                "api_url": "http://127.0.0.1:8080/v1",
                "state": "ONLINE_READY",
                "model_id": "qwen-35b",
                "context_length": 65536,
                "tier": "L",
                "max_slots": 2,
                "vram_regime": "full_vram",
            }
        )
        hook_cache.save_backend_probe_cache(cache_dir=self.cache, api_url=None, now=1000.0, prof=prof_on)
        # Valid hit at +10s
        hit = hook_cache.load_backend_probe_cache(cache_dir=self.cache, api_url=None, now=1010.0)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.model_id, "qwen-35b")
        # Expired at +16s (> 15s default)
        self.assertIsNone(hook_cache.load_backend_probe_cache(cache_dir=self.cache, api_url=None, now=1016.0))
        # Clock skew backwards (now < cached_at) -> cache miss
        self.assertIsNone(hook_cache.load_backend_probe_cache(cache_dir=self.cache, api_url=None, now=999.0))
        # Env disable (`APPRENTICE_HOOK_CACHE_TTL_S=0`) -> cache miss
        with mock.patch.dict(os.environ, {"APPRENTICE_HOOK_CACHE_TTL_S": "0"}):
            self.assertIsNone(hook_cache.load_backend_probe_cache(cache_dir=self.cache, api_url=None, now=1001.0))

        # OFFLINE state uses shorter 5s cap
        prof_off = hook_cache.CachedBackendProfile(
            {
                "backend": "llamacpp",
                "api_url": "http://127.0.0.1:1/v1",
                "state": "OFFLINE",
                "model_id": "none",
                "context_length": 8192,
                "tier": "S",
                "max_slots": 1,
            }
        )
        hook_cache.save_backend_probe_cache(cache_dir=self.cache, api_url="http://127.0.0.1:1/v1", now=2000.0, prof=prof_off)
        self.assertIsNotNone(hook_cache.load_backend_probe_cache(cache_dir=self.cache, api_url="http://127.0.0.1:1/v1", now=2004.0))
        self.assertIsNone(hook_cache.load_backend_probe_cache(cache_dir=self.cache, api_url="http://127.0.0.1:1/v1", now=2006.0))

    def test_concurrent_atomic_cache_writes(self) -> None:
        """Concurrent threads writing backend & telemetry caches must produce valid JSON with zero leftover .tmp files."""
        from apprentice import hook_cache

        tel = self.cache / "telemetry.jsonl"
        tel.write_text(json.dumps({"ts_epoch": 500.0, "session_id": "SES-mt", "tool": "read", "status": "ok", "net_tokens_saved": 100}) + "\n", encoding="utf-8")
        prof = hook_cache.CachedBackendProfile(
            {
                "backend": "llamacpp",
                "api_url": "http://127.0.0.1:1/v1",
                "state": "ONLINE_READY",
                "model_id": "qwen-mt",
                "context_length": 32768,
                "tier": "M",
                "max_slots": 2,
            }
        )
        errors: list[Exception] = []

        def worker(idx: int) -> None:
            try:
                for step in range(15):
                    hook_cache.save_backend_probe_cache(
                        cache_dir=self.cache, api_url=f"http://127.0.0.1:{1000 + (idx % 3)}/v1", now=1000.0 + step, prof=prof
                    )
                    hook_cache.load_backend_probe_cache(
                        cache_dir=self.cache, api_url=f"http://127.0.0.1:{1000 + (idx % 3)}/v1", now=1000.0 + step,
                    )
                    hook_cache.summarize_goal_metrics_cached(
                        started_at=400.0 + idx, last_reported_ts=0.0, now=1000.0 + step, session_ids={"SES-mt"}, cache_dir=self.cache
                    )
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        self.assertEqual(errors, [])
        self.assertEqual(list(self.cache.glob("*.tmp")), [])
        b_obj = json.loads((self.cache / "hook_backend_cache.json").read_text(encoding="utf-8"))
        t_obj = json.loads((self.cache / "hook_telemetry_cache.json").read_text(encoding="utf-8"))
        self.assertEqual(b_obj["v"], 1)
        self.assertEqual(t_obj["v"], 1)
        self.assertLessEqual(len(b_obj["entries"]), 4)
        self.assertLessEqual(len(t_obj["entries"]), 8)

    def test_windows_and_posix_paths_and_claude_prompt_dialect(self) -> None:
        """Cross-OS path normalization and Claude Code UserPromptSubmit dialect work identically."""
        from apprentice.foundation import strip_context_slice, strip_dot_slash
        from apprentice.hook_fastpath import safe_conv_id

        self.assertEqual(strip_dot_slash(r".\src\app\main.py"), "src/app/main.py")
        self.assertEqual(strip_dot_slash(".github/workflows/ci.yml"), ".github/workflows/ci.yml")
        self.assertEqual(strip_context_slice(r"C:\Work\repo\a.py:10-40"), r"C:\Work\repo\a.py")
        self.assertEqual(strip_context_slice("src/a.py#L5-L12"), "src/a.py")
        self.assertEqual(strip_context_slice(r"C:\Work\repo\a.py"), r"C:\Work\repo\a.py")
        self.assertNotIn("/", safe_conv_id("../../escape/conv:1"))
        self.assertNotIn("\\", safe_conv_id(r"..\..\escape\conv"))

        # Claude Code UserPromptSubmit emits `systemMessage` (not `injectSteps`)
        cc_res = self._run_hook_subproc(
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "cc-sess-1",
                "model": "claude-opus-4",
                "prompt": "Audit hook.py",
            },
            extra_env={"APPRENTICE_API_URL": "http://127.0.0.1:1"},
        )
        self.assertIn("systemMessage", cc_res)
        self.assertNotIn("injectSteps", cc_res)
        self.assertIn("APPRENTICE=OFFLINE", str(cc_res["systemMessage"]))

    def test_runtime_call_in_transcript_bypasses_backend_cache_and_malformed_step_fails_safe(self) -> None:
        """Transcript `apprentice_runtime` call must bypass intra-turn backend cache immediately; malformed step fails safe."""
        _StubOpenAIHandler.model_id = "qwen-rt-v1"
        _StubOpenAIHandler.probe_count = 0
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubOpenAIHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            api_url = f"http://127.0.0.1:{port}/v1"
            tr = self.cache / "tr_rt.jsonl"
            tr.write_text("", encoding="utf-8")
            env_extra = {"APPRENTICE_API_URL": api_url, "APPRENTICE_HOOK_CACHE_TTL_S": "60"}

            # Turn 0 primes cache with qwen-rt-v1
            self._run_hook_subproc(
                {"hookEventName": "PreInvocation", "conversationId": "c_rt", "modelName": "gemini-4-neon-high", "initialNumSteps": 0, "transcriptPath": str(tr)},
                extra_env=env_extra,
            )
            self.assertEqual(_StubOpenAIHandler.probe_count, 1)

            # Swap model on server WITHOUT touching profiles.json, and append an apprentice_runtime call to transcript
            _StubOpenAIHandler.model_id = "qwen-rt-v2"
            tr.write_text(
                json.dumps(
                    {
                        "type": "PLANNER_RESPONSE",
                        "model": "gemini-4-neon-high",
                        "tool_calls": [
                            {
                                "name": "call_mcp_tool",
                                "args": {"ToolName": "apprentice_runtime", "Arguments": {"action": "load", "profile": "v2"}},
                            }
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            r_sw = self._run_hook_subproc(
                {"hookEventName": "PreInvocation", "conversationId": "c_rt", "modelName": "gemini-4-neon-high", "initialNumSteps": 2, "transcriptPath": str(tr)},
                extra_env=env_extra,
            )
            step_sw = ((r_sw.get("injectSteps") or [{}])[0]).get("systemMessage") or {}
            umd_sw = (step_sw.get("metadata") or {}).get("user_markdown") or ""
            self.assertIn("qwen-rt-v2", umd_sw)
            self.assertEqual(_StubOpenAIHandler.probe_count, 2)

            # Malformed initialNumSteps string fails safe without crashing
            r_bad = self._run_hook_subproc(
                {"hookEventName": "PreInvocation", "conversationId": "c_rt", "modelName": "gemini-4-neon-high", "initialNumSteps": "not-an-int", "transcriptPath": str(tr)},
                extra_env=env_extra,
            )
            self.assertIsInstance(r_bad, dict)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
