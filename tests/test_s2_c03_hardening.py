"""Stage 2 adversarial red-teaming & hardening tests for Track C03.

Covers:
  1. 8-process concurrent hook invocations writing cache/state simultaneously
     (0 JSONDecodeError, 0 truncated files, 0 leftover .tmp files, atomic rename).
  2. Rapid server crash/restart + `profiles.json` Tier L <-> Tier M swap
     immediate backend cache invalidation.
  3. `active_jobs/` file added 1 ms after previous `PreInvocation` (10/10 trials,
     0% missed wakeups).
  4. Extension seam: `PostToolUse`, `Stop`, unknown events, and
     `register_fast_event_handler` route cleanly without eager `core`/`backends`/`hook`
     imports; `pending_post_tool` / `unreviewed_code_files` in `hook_state` are NEVER
     swallowed by `try_fast_midturn_noop`.
  5. Binary-corrupt / NUL / truncated UTF-8 / `NaN` / type-confused `hook_state`,
     `telemetry.jsonl`, and `hook_backend_cache.json` fail safe without crashing.
  6. Architectural deduplication verification: shared `_hook_io` & `_telemetry_core`
     primitives across `backends`, `safety`, `capabilities`, `sprint`, `hook`.
"""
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

REPO_ROOT = Path(__file__).resolve().parent.parent


class _HardeningStubHandler(http.server.BaseHTTPRequestHandler):
    """Ephemeral loopback-only stub backend (never uses :8080/:1234/:11434)."""

    model_id = "qwen-s2-tier-l"
    ctx_len = 65536
    probe_count = 0
    offline = False

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        cls = type(self)
        if cls.offline:
            self.send_response(503)
            self.end_headers()
            return
        if self.path == "/v1/models":
            cls.probe_count += 1
            body = json.dumps(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": cls.model_id,
                            "object": "model",
                            "max_context_length": cls.ctx_len,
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


class TestS2C03Hardening(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="c03_s2_hard_")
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
        for k in ("APPRENTICE_WAVE_OVERRIDE", "APPRENTICE_GPU_GATE", "APPRENTICE_HOOK_CACHE_TTL_S", "APPRENTICE_API_URL", "APPRENTICE_MODEL", "APPRENTICE_SLOTS"):
            os.environ.pop(k, None)

    def tearDown(self) -> None:
        for k, v in self._old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def _run_hook(self, payload: dict[str, object], *, extra_env: dict[str, str] | None = None) -> dict[str, object]:
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "APPRENTICE_CACHE_DIR": str(self.cache)}
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "apprentice", "hook"],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            env=env,
            cwd=str(self.cache),
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_01_eight_process_concurrent_hook_writes_atomic_zero_corruption(self) -> None:
        """8 concurrent OS processes hitting hook state, backend cache, and telemetry cache produce 0 JSONDecodeError & 0 .tmp files."""
        _HardeningStubHandler.model_id = "qwen-s2-mp"
        _HardeningStubHandler.ctx_len = 65536
        _HardeningStubHandler.offline = False
        _HardeningStubHandler.probe_count = 0
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HardeningStubHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            api_url = f"http://127.0.0.1:{port}/v1"
            tel = self.cache / "telemetry.jsonl"
            tel.write_text(
                "\n".join(
                    json.dumps({"ts_epoch": 1000.0 + i, "session_id": "SES-mp", "tool": "read", "status": "ok", "net_tokens_saved": 100})
                    for i in range(25)
                ) + "\n",
                encoding="utf-8",
            )
            tr = self.cache / "tr_mp.jsonl"
            tr.write_text("", encoding="utf-8")

            worker_code = (
                "import json, os, sys, time\n"
                "from pathlib import Path\n"
                "from apprentice import hook, hook_cache, hook_fastpath\n"
                "wid = int(sys.argv[1])\n"
                "cdir = Path(os.environ['APPRENTICE_CACHE_DIR'])\n"
                "tr = sys.argv[2]\n"
                "for step in range(8):\n"
                "    p = {'hookEventName': 'PreInvocation', 'conversationId': 'c_shared', 'modelName': 'gemini-4-neon-high', 'initialNumSteps': step, 'transcriptPath': tr}\n"
                "    res = hook_fastpath.try_fast_midturn_noop(p, cache_dir=cdir)\n"
                "    if res is None:\n"
                "        res = hook.evaluate_hook_event(p)\n"
                "    assert isinstance(res, dict)\n"
                "    hook_cache.summarize_goal_metrics_cached(started_at=900.0, last_reported_ts=0.0, now=time.time(), session_ids={'SES-mp'}, cache_dir=cdir)\n"
                "    for fname in ('hook_backend_cache.json', 'hook_telemetry_cache.json', 'hook_state/c_shared.json'):\n"
                "        fp = cdir / fname\n"
                "        if fp.is_file():\n"
                "            obj = json.loads(fp.read_text(encoding='utf-8'))\n"
                "            assert isinstance(obj, dict), f'non-dict in {fname}'\n"
                "print('OK')\n"
            )
            env = {
                **os.environ,
                "PYTHONPATH": str(REPO_ROOT),
                "APPRENTICE_CACHE_DIR": str(self.cache),
                "APPRENTICE_API_URL": api_url,
                "APPRENTICE_HOOK_CACHE_TTL_S": "15",
            }
            procs = [
                subprocess.Popen(
                    [sys.executable, "-B", "-c", worker_code, str(i), str(tr)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                    cwd=str(self.cache),
                )
                for i in range(8)
            ]
            for idx, p in enumerate(procs):
                out, err = p.communicate(timeout=30)
                self.assertEqual(p.returncode, 0, f"worker {idx} failed:\nSTDOUT: {out}\nSTDERR: {err}")
                self.assertEqual(out.strip(), "OK")

            # Verify zero leftover .tmp files anywhere in cache tree and every JSON file parses cleanly
            tmp_files = list(self.cache.rglob("*.tmp"))
            self.assertEqual(tmp_files, [], f"Leftover temp files: {tmp_files}")
            for jf in self.cache.rglob("*.json"):
                parsed = json.loads(jf.read_text(encoding="utf-8"))
                self.assertIsInstance(parsed, dict)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_02_rapid_server_crash_restart_and_profiles_swap_invalidates_immediately(self) -> None:
        """Rapid server crash/restart + profiles.json Tier L <-> Tier M swap immediately invalidates backend cache."""
        _HardeningStubHandler.model_id = "qwen-tier-l-64k"
        _HardeningStubHandler.ctx_len = 65536
        _HardeningStubHandler.offline = False
        _HardeningStubHandler.probe_count = 0
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HardeningStubHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            api_url = f"http://127.0.0.1:{port}/v1"
            tr = self.cache / "tr_crash.jsonl"
            tr.write_text("", encoding="utf-8")
            env_extra = {"APPRENTICE_API_URL": api_url, "APPRENTICE_HOOK_CACHE_TTL_S": "60"}

            # Turn 0 primes Tier L
            r0 = self._run_hook(
                {"hookEventName": "PreInvocation", "conversationId": "c_crash", "modelName": "gemini-4-neon-high", "initialNumSteps": 0, "transcriptPath": str(tr)},
                extra_env=env_extra,
            )
            step0 = ((r0.get("injectSteps") or [{}])[0]).get("systemMessage") or {}
            umd0 = (step0.get("metadata") or {}).get("user_markdown") or ""
            self.assertIn("qwen-tier-l-64k", umd0)
            self.assertEqual(_HardeningStubHandler.probe_count, 1)

            # Rapid profiles.json swap Tier L -> Tier M invalidates immediately even under 60s TTL!
            _HardeningStubHandler.model_id = "qwen-tier-m-32k"
            _HardeningStubHandler.ctx_len = 32768
            prof_file = self.cache / "profiles.json"
            prof_file.write_text(json.dumps({"model": "tier-m"}) + "\n", encoding="utf-8")
            r1 = self._run_hook(
                {"hookEventName": "PreInvocation", "conversationId": "c_crash", "modelName": "gemini-4-neon-high", "initialNumSteps": 1, "transcriptPath": str(tr)},
                extra_env=env_extra,
            )
            step1 = ((r1.get("injectSteps") or [{}])[0]).get("systemMessage") or {}
            umd1 = (step1.get("metadata") or {}).get("user_markdown") or ""
            self.assertIn("qwen-tier-m-32k", umd1)
            self.assertEqual(_HardeningStubHandler.probe_count, 2)

            # Rapid server crash (503) + profiles.json touch -> immediately reports OFFLINE/UNLOADED
            _HardeningStubHandler.offline = True
            prof_file.write_text(json.dumps({"model": "crashed"}) + "\n", encoding="utf-8")
            st = prof_file.stat()
            os.utime(prof_file, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
            r2 = self._run_hook(
                {"hookEventName": "PreInvocation", "conversationId": "c_crash", "modelName": "gemini-4-neon-high", "initialNumSteps": 2, "transcriptPath": str(tr)},
                extra_env=env_extra,
            )
            msg2 = (((r2.get("injectSteps") or [{}])[0]).get("systemMessage") or {}).get("systemMessage") or ""
            self.assertTrue("OFFLINE" in msg2 or "UNLOADED" in msg2, msg2)

            # Rapid server restart + profiles.json swap back to Tier L -> immediate ONLINE_READY
            _HardeningStubHandler.offline = False
            _HardeningStubHandler.model_id = "qwen-tier-l-restored"
            _HardeningStubHandler.ctx_len = 65536
            prof_file.write_text(json.dumps({"model": "tier-l-restored"}) + "\n", encoding="utf-8")
            st2 = prof_file.stat()
            os.utime(prof_file, ns=(st2.st_atime_ns, st2.st_mtime_ns + 4_000_000_000))
            r3 = self._run_hook(
                {"hookEventName": "PreInvocation", "conversationId": "c_crash", "modelName": "gemini-4-neon-high", "initialNumSteps": 3, "transcriptPath": str(tr)},
                extra_env=env_extra,
            )
            step3 = ((r3.get("injectSteps") or [{}])[0]).get("systemMessage") or {}
            umd3 = (step3.get("metadata") or {}).get("user_markdown") or ""
            self.assertIn("ONLINE_READY", umd3)
            self.assertIn("qwen-tier-l-restored", umd3)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_03_active_jobs_added_1ms_after_preinvocation_zero_missed_wakeups(self) -> None:
        """A job file appearing in active_jobs/ 1 ms after a quiet PreInvocation MUST bypass fastpath (10/10, 0% missed)."""
        _HardeningStubHandler.model_id = "qwen-s2-wake"
        _HardeningStubHandler.ctx_len = 65536
        _HardeningStubHandler.offline = False
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HardeningStubHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            api_url = f"http://127.0.0.1:{port}/v1"
            env_extra = {"APPRENTICE_API_URL": api_url, "APPRENTICE_HOOK_CACHE_TTL_S": "60"}
            aj_dir = self.cache / "active_jobs"
            aj_dir.mkdir(parents=True, exist_ok=True)
            tr = self.cache / "tr_wake.jsonl"
            tr.write_text("", encoding="utf-8")

            # Prime Turn 0
            self._run_hook(
                {"hookEventName": "PreInvocation", "conversationId": "c_wake", "modelName": "gemini-4-neon-high", "initialNumSteps": 0, "transcriptPath": str(tr)},
                extra_env=env_extra,
            )

            missed = 0
            for trial in range(10):
                # 1. Confirm steady quiet mid-turn fast-path returns {}
                r_quiet = self._run_hook(
                    {"hookEventName": "PreInvocation", "conversationId": "c_wake", "modelName": "gemini-4-neon-high", "initialNumSteps": trial * 2 + 1, "transcriptPath": str(tr)},
                    extra_env=env_extra,
                )
                self.assertEqual(r_quiet, {})

                # 2. Wait 1 ms, then atomically drop a newly completed job file into active_jobs/
                time.sleep(0.001)
                jid = f"SPR-{trial:08x}"
                job_file = aj_dir / f"SES-wake{trial:02d}.json"
                tmp_file = aj_dir / f".tmp_{trial}.json"
                tmp_file.write_text(
                    json.dumps([{"job_id": jid, "kind": "review", "status": "done", "collected": False, "updated_at": time.time(), "pid": os.getpid()}]),
                    encoding="utf-8",
                )
                tmp_file.replace(job_file)

                # 3. Immediate PreInvocation MUST bypass fastpath and announce [APPRENTICE READY]
                r_wake = self._run_hook(
                    {"hookEventName": "PreInvocation", "conversationId": "c_wake", "modelName": "gemini-4-neon-high", "initialNumSteps": trial * 2 + 2, "transcriptPath": str(tr)},
                    extra_env=env_extra,
                )
                msg = (((r_wake.get("injectSteps") or [{}])[0]).get("systemMessage") or {}).get("systemMessage") or ""
                if ("[APPRENTICE READY]" not in msg) or (jid not in msg):
                    missed += 1
                job_file.unlink()
            self.assertEqual(missed, 0, f"Missed {missed}/10 1ms active_jobs wakeups!")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_04_stage3_extensibility_posttooluse_stop_isolation_and_state_bypass(self) -> None:
        """PostToolUse/Stop/unknown events route with zero heavy imports; pending extension state bypasses midturn noop."""
        # 1. PostToolUse, Stop, and unknown future events run with zero heavy imports (not even hook.py or _hook_io.py!)
        for ev_payload in (
            {"hookEventName": "PostToolUse", "toolCall": {"name": "edit_file", "args": {"Path": "a.py"}}},
            {"hook_event_name": "PostToolUse", "tool_name": "Edit", "tool_input": {"file_path": "a.py"}},
            {"hookEventName": "Stop", "conversationId": "c_ext"},
            {"hook_event_name": "Stop", "session_id": "cc_ext"},
            {"hookEventName": "FutureHostLifecycleEvent", "conversationId": "c_ext"},
        ):
            probe = (
                "import io, json, sys\n"
                "from apprentice import __main__ as cli\n"
                f"sys.stdin = io.StringIO({json.dumps(json.dumps(ev_payload))})\n"
                "out = io.StringIO()\n"
                "sys.stdout = out\n"
                "rc = cli.main(['hook'])\n"
                "forbidden = [m for m in ('apprentice.hook', 'apprentice.core', 'apprentice.backends', "
                "'apprentice.planner', 'apprentice.sprint', 'apprentice.capabilities', 'apprentice._hook_io', "
                "'apprentice._telemetry_core', 'argparse', 'urllib.request') if m in sys.modules]\n"
                "sys.stdout = sys.__stdout__\n"
                "print(json.dumps({'rc': rc, 'out': json.loads(out.getvalue()), 'forbidden': forbidden}))\n"
            )
            p = subprocess.run(
                [sys.executable, "-B", "-c", probe],
                capture_output=True,
                text=True,
                env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "APPRENTICE_CACHE_DIR": str(self.cache)},
                check=False,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            res = json.loads(p.stdout)
            self.assertEqual(res["rc"], 0)
            self.assertEqual(res["out"], {})
            self.assertEqual(res["forbidden"], [], f"Heavy import leaked for {ev_payload}: {res['forbidden']}")

        # 2. Extension registry seam (`register_fast_event_handler`) handles future PostToolUse/Stop cleanly
        from apprentice import _hook_state, hook_fastpath

        seen: list[str] = []

        def _custom_post(pl: dict[str, object]) -> dict[str, object]:
            seen.append(str(pl.get("hookEventName") or ""))
            return {"decision": "allow", "custom": True}

        _hook_state.register_fast_event_handler("PostToolUse", _custom_post)
        try:
            res_ext = hook_fastpath.try_fast_extension_or_unknown({"hookEventName": "PostToolUse", "toolCall": {"name": "edit_file"}})
            self.assertEqual(res_ext, {"decision": "allow", "custom": True})
            self.assertEqual(seen, ["PostToolUse"])
        finally:
            _hook_state.register_fast_event_handler("PostToolUse", None)

        # 3. `try_fast_midturn_noop` MUST return None (never swallow) when hook_state carries pending extension/nudge flags
        from apprentice import hook_cache

        prof = hook_cache.CachedBackendProfile(
            {"backend": "llamacpp", "api_url": "http://127.0.0.1:1/v1", "state": "ONLINE_READY", "model_id": "qwen-s2", "context_length": 65536, "tier": "L", "max_slots": 2, "vram_regime": "full_vram"}
        )
        now = 2000.0
        hook_cache.save_backend_probe_cache(cache_dir=self.cache, api_url=None, now=now, prof=prof)
        tr = self.cache / "tr_ext.jsonl"
        tr.write_text("", encoding="utf-8")
        base_state: dict[str, object] = {
            "enabled": True,
            "gpu_enabled": True,
            "pending_notice": False,
            "pending_compaction": False,
            "state": "ONLINE_READY",
            "model_id": "qwen-s2",
            "tier": "L",
            "ctx": 65536,
            "slots": 2,
            "vram_regime": "full_vram",
            "host_tier": "mid_deep",
            "host_model": "gemini-4-neon-high",
            "transcript_offset": 0,
            "last_notified_at": now - 5.0,
            "last_notified_step": 0,
            "invocations_since_notice": 1,
        }
        hs = self.cache / "hook_state" / "c_post_state.json"
        hs.parent.mkdir(parents=True, exist_ok=True)
        payload = {"hookEventName": "PreInvocation", "conversationId": "c_post_state", "modelName": "gemini-4-neon-high", "initialNumSteps": 2, "transcriptPath": str(tr)}

        # Baseline clean state hits fast-path ({})
        hs.write_text(json.dumps(base_state), encoding="utf-8")
        self.assertEqual(hook_fastpath.try_fast_midturn_noop(payload, now_override=now + 1.0, cache_dir=self.cache), {})

        # Pending extension / nudge state markers MUST bypass fast-path (return None)
        for key, val in (
            ("pending_post_tool", True),
            ("unreviewed_code_files", ["apprentice/hook.py", "apprentice/core.py"]),
        ):
            hs.write_text(json.dumps({**base_state, key: val}), encoding="utf-8")
            self.assertIsNone(
                hook_fastpath.try_fast_midturn_noop(payload, now_override=now + 1.0, cache_dir=self.cache),
                f"try_fast_midturn_noop swallowed state key {key!r}!",
            )

    def test_05_binary_nul_truncated_and_type_confused_corruption_fails_safe(self) -> None:
        """Binary/NUL/truncated UTF-8 and type-confused JSON in hook_state, telemetry.jsonl, and backend_cache never crash."""
        from apprentice import _telemetry_core, hook_cache

        env_sig = hook_cache._backend_env_sig(None)
        corrupt_blobs = [
            b"",
            b"\x00\x00\x00\x00",
            b"\xff\xfe\xfd\x80\x00truncated",
            b'{"enabled": true, "state": "ONLINE_READY", "truncated',
            (
                '{"v": 1, "entries": {'
                + json.dumps(env_sig)
                + ': {"cached_at": NaN, "profile": {"state": "ONLINE_READY", "backend": "x", "api_url": "y", "model_id": "z", "context_length": 1, "tier": "L", "max_slots": 2}}}}'
            ).encode("utf-8"),
            (
                '{"v": 1, "entries": {'
                + json.dumps(env_sig)
                + ': {"cached_at": true, "profile": {"state": "ONLINE_READY", "backend": "x", "api_url": "y", "model_id": "z", "context_length": true, "tier": "L", "max_slots": true}}}}'
            ).encode("utf-8"),
            b'{"enabled": true, "gpu_enabled": true, "pending_notice": false, "pending_compaction": false, "state": "ONLINE_READY", "host_tier": "mid_deep", "host_model": "gemini-4-neon-high", "transcript_offset": "not-int", "last_notified_at": "bad-float", "session_ids": "not-list", "slots": "two"}',
        ]
        hs = self.cache / "hook_state" / "c_corrupt.json"
        hs.parent.mkdir(parents=True, exist_ok=True)
        tel = self.cache / "telemetry.jsonl"
        bc = self.cache / "hook_backend_cache.json"

        for idx, blob in enumerate(corrupt_blobs):
            hs.write_bytes(blob)
            bc.write_bytes(blob)
            # Mix corrupt binary/NUL lines with one valid row in telemetry.jsonl
            tel.write_bytes(
                blob + b"\n"
                + b"[1, 2, 3]\n"
                + b'{"ts_epoch": "bad", "net_tokens_saved": "nan", "status": "ok"}\n'
                + json.dumps({"ts_epoch": 1500.0, "session_id": "SES-ok", "tool": "read", "status": "ok", "net_tokens_saved": 77}).encode("utf-8")
                + b"\n"
            )

            self.assertIsNone(hook_cache.load_backend_probe_cache(cache_dir=self.cache, api_url=None, now=2000.0))
            s_direct = _telemetry_core.summarize_goal_metrics(since_ts=1000.0, now=1600.0, session_ids={"SES-ok"}, cache_dir=self.cache)
            s_cached, _ = hook_cache.summarize_goal_metrics_cached(started_at=1000.0, last_reported_ts=0.0, now=1600.0, session_ids={"SES-ok"}, cache_dir=self.cache)
            self.assertEqual(s_direct["net_tokens_saved"], 77, f"blob {idx}")
            self.assertEqual(s_cached, s_direct, f"blob {idx}")

            # End-to-end hook CLI MUST NEVER crash (exit 0 + valid JSON dict)
            r_ss = self._run_hook({"hookEventName": "SessionStart", "conversationId": "c_corrupt"})
            self.assertIsInstance(r_ss, dict)
            hs.write_bytes(blob)
            r_pi = self._run_hook(
                {"hookEventName": "PreInvocation", "conversationId": "c_corrupt", "modelName": "gemini-4-neon-high", "initialNumSteps": 1},
                extra_env={"APPRENTICE_API_URL": "http://127.0.0.1:1"},
            )
            self.assertIsInstance(r_pi, dict)

    def test_06_deduplicated_primitives_single_source_of_truth(self) -> None:
        """backends, safety, capabilities, sprint, and hook all share _hook_io and _telemetry_core primitives."""
        from apprentice import _fs_io, _hook_io, _telemetry_core, backends, capabilities, core, hook, safety, sprint

        self.assertIs(backends.resolve_cache_dir, _hook_io.resolve_cache_dir)
        self.assertIs(hook.resolve_cache_dir, _hook_io.resolve_cache_dir)
        self.assertIs(safety.resolve_cache_base, _hook_io.resolve_cache_base)
        self.assertIs(safety.strip_dot_slash, _hook_io.strip_dot_slash)
        self.assertIs(core.strip_context_slice, _fs_io.strip_context_slice)
        self.assertIs(safety.load_apprentice_config, _hook_io.load_apprentice_config)
        self.assertIs(capabilities.wave0_profile_dict, _hook_io.wave0_profile_dict)
        self.assertIs(sprint.is_pid_alive, _hook_io.is_pid_alive)
        self.assertIs(hook.is_pid_alive, _hook_io.is_pid_alive)
        self.assertIs(sprint.format_conversation_ledger, _telemetry_core.format_conversation_ledger)
        self.assertIs(sprint.format_ledger_status_line, _telemetry_core.format_ledger_status_line)
        self.assertIs(sprint.format_conv_summary_clause, _telemetry_core.format_conv_summary_clause)
        self.assertIs(backends._parse_utc_iso, _telemetry_core.parse_utc_iso)


if __name__ == "__main__":
    unittest.main()
