"""Phase 0 regression tests for all 18 verified defects (B1-B18)."""
from __future__ import annotations

import io
import json
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]

from apprentice import backends, capabilities, cli_batch, cli_digest, cli_headless, core, extractors, gpu_probe, grounding, hook, hook_fastpath, mcp_stdio, planner, post_tool_sieve, safety, sprint, validators
from apprentice.backends import ModelProfile


def _make_profile(tier: str = "M", *, ctx: int = 49152, slots: int = 2, pp: float = 3000.0) -> ModelProfile:
    return ModelProfile(
        backend="llamacpp",
        api_url="http://127.0.0.1:8080/v1",
        state="ONLINE_READY",
        model_id=f"mock-{tier.lower()}",
        context_length=ctx,
        tier=tier,
        allow_deep=(tier == "L"),
        pp_tok_s=pp,
        tg_tok_s=70.0,
        max_slots=slots,
        is_thinking_model=False,
        effective_slots=slots,
        kv_is_unified=True,
        bytes_per_token=2.8,
    )


class TestPhase0BugFixes(unittest.TestCase):
    def test_b01_sprint_future_set_before_done_status_and_locked_collect(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": td}):
            mgr = sprint.SprintManager()
            for i in range(25):
                sub = mgr.submit_cpu("read", lambda i=i: {"status": "ok", "n": i})
                jid = sub["job_id"]
                notified = False
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    notes = mgr.pop_ready_notifications()
                    if any(n["job_id"] == jid for n in notes):
                        notified = True
                        col = mgr.collect([jid], wait_seconds=0.0)
                        self.assertEqual(col["completed_count"], 1, f"Lost-notification race on iter {i}: {col}")
                        self.assertEqual(col["pending_count"], 0)
                        self.assertEqual(col["results"][jid]["n"], i)
                        break
                    time.sleep(0.001)
                self.assertTrue(notified, f"Job {jid} did not publish ready notification in time")

    def test_b02_sprint_proc_lock_releasing_guard_and_deep_release_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": td}):
            mgr = sprint.SprintManager()
            with mgr._gate_cond:
                mgr._proc_lock_releasing = True
                self.assertFalse(mgr._can_grant_locked((0, 1, 1, False), 2))
                mgr._proc_lock_releasing = False

            ok, owner = mgr.acquire_gpu_batch(is_deep=True, timeout_s=1.0, max_slots=1)
            self.assertTrue(ok, owner)
            # A stray standard release must NOT clear _deep_active
            mgr.release_gpu_batch(slots=1, is_deep=False)
            self.assertTrue(mgr._deep_active)
            mgr.release_gpu_batch(slots=1, is_deep=True)
            self.assertFalse(mgr._deep_active)

    def test_b03_repo_apprentice_json_firewall_enforced_cross_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td).resolve()
            repo = base / "repo"
            other_cwd = base / "elsewhere"
            repo.mkdir()
            other_cwd.mkdir()
            (repo / ".apprentice.json").write_text(
                json.dumps({"forbidden_segments": ["topsecret_client"]}), encoding="utf-8"
            )
            secret_dir = repo / "topsecret_client"
            secret_dir.mkdir()
            (secret_dir / "notes.txt").write_text("CONFIDENTIAL", encoding="utf-8")
            (repo / "ok.py").write_text("X = 1\n", encoding="utf-8")

            staged = base / "staged_target.py"
            staged.write_text("Y = 2\n", encoding="utf-8")
            mirror = base / "mirror"
            mirror.mkdir()

            old_cwd = os.getcwd()
            try:
                os.chdir(other_cwd)
                dst = grounding._populate_smoke_mirror(repo, mirror, "staged_target.py", staged, readonly_copy=True)
                self.assertIsNotNone(dst)
                self.assertTrue((mirror / "ok.py").exists())
                self.assertFalse((mirror / "topsecret_client").exists())

                bad_stage = base / "topsecret_client" / "stage"
                from apprentice.draft_validation import resolve_staging_dir
                with self.assertRaises(safety.SafetyFirewallError):
                    resolve_staging_dir(bad_stage, repo_root=repo)
            finally:
                os.chdir(old_cwd)

    def test_b04_windows_hook_command_routes_to_fastpath(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        try:
            import install as install_mod
        finally:
            sys.path.pop(0)
        cmd = install_mod._build_hook_command(REPO_ROOT, r"C:\Python312\python.exe", target_os="windows")
        self.assertIn("apprentice.hook_fastpath", cmd)
        self.assertIn("run_hook_cli_fast", cmd)
        self.assertNotIn("apprentice.hook import run_hook_cli", cmd)

    def test_b05_installer_shims_do_not_force_python_override(self) -> None:
        sh_txt = (REPO_ROOT / "install.sh").read_text(encoding="utf-8")
        self.assertNotIn('--python "${PYTHON_BIN}"', sh_txt)
        ps1_txt = (REPO_ROOT / "install.ps1").read_text(encoding="utf-8")
        self.assertIn('if ($PythonBin) { $ArgsList += @("--python", $PyExe) }', ps1_txt)

    def test_b06_review_diff_not_double_numbered_via_preformatted_sections(self) -> None:
        prof = _make_profile("M")
        sec_lines = ["=== FILE: app/mod.py (git diff) ===", "# @@ -10,2 +10,2 @@", "10: -old = 1", "10: +new = 2"]
        plan = planner.build_execution_plan(
            prof,
            prompt="Review diff",
            context_items=[],
            repo_root=REPO_ROOT,
            include_git_diff=False,
            preformatted_sections=[("app/mod.py", sec_lines, 64, ".py", True)],
            single_shot=True,
            max_chunks=1,
        )
        self.assertTrue(plan.allowed, plan.handoff_reason)
        self.assertEqual(len(plan.chunks), 1)
        txt = plan.chunks[0].text
        self.assertNotIn("working_tree.patch", txt)
        self.assertNotIn("1: === FILE:", txt)
        self.assertIn("10: +new = 2", txt)

    def test_b07_single_shot_multislot_kv_cap_and_tier_slot_clamp(self) -> None:
        prof_m = _make_profile("M", ctx=32768, slots=2, pp=5000.0)
        cap_1 = planner.compute_effective_chunk_cap(prof_m, input_budget=25000, deep=False, single_shot=True, multi_slot=False)
        cap_2 = planner.compute_effective_chunk_cap(prof_m, input_budget=25000, deep=False, single_shot=True, multi_slot=True)
        self.assertLess(cap_2, cap_1)

        # Tier S has max_slots=1 even if server reports 2 slots: build_execution_plan must NOT auto-enable multi_slot!
        prof_s_2slot = _make_profile("S", ctx=16384, slots=2, pp=5000.0)
        with tempfile.TemporaryDirectory() as td:
            big = Path(td) / "big.py"
            big.write_text("\n".join(f"def fn_{i}(x): return x + {i}" for i in range(800)), encoding="utf-8")
            with mock.patch.object(planner, "compute_effective_chunk_cap", wraps=planner.compute_effective_chunk_cap) as m_cap:
                planner.build_execution_plan(prof_s_2slot, prompt="find fn_1", context_items=[(big, None)], repo_root=Path(td))
            self.assertTrue(all(not kw.get("multi_slot") for _, kw in m_cap.call_args_list))

    def test_b08_tier_s_benchmark_reads_results_jid_and_isolates_env(self) -> None:
        txt = (REPO_ROOT / "extras" / "benchmarks" / "tier_s_benchmark.py").read_text(encoding="utf-8")
        common_txt = (REPO_ROOT / "extras" / "benchmarks" / "_tier_bench_common.py").read_text(encoding="utf-8")
        self.assertIn('col.get("results")', txt)
        self.assertNotIn('col.get("jobs")', txt)
        self.assertIn("isolated_bench_env", txt)
        self.assertIn("APPRENTICE_CACHE_DIR", common_txt)
        self.assertIn("finally:", common_txt)

    def test_b09_lpt_rank_controls_budget_skip_not_chunk_idx(self) -> None:
        prof = _make_profile("M", slots=2)
        strat = capabilities.get_tier_strategy("M")
        # Chunk 1 is much larger than chunk 0 -> LPT executes chunk 1 at rank 0, chunk 0 at rank 1
        ch0 = planner.ContextChunk(1, "=== FILE: a.py ===\n1: x = 1", 200, 100, ["a.py#L1-L1"])
        ch1 = planner.ContextChunk(2, "=== FILE: b.py ===\n1: y = 2", 2000, 1000, ["b.py#L1-L1"])
        called: list[str] = []

        def fake_chat(*_a, **kw):
            called.append(kw["user_prompt"])
            time.sleep(0.05)
            return {"content": '{"items":[]}', "elapsed_s": 0.05, "prompt_tokens": 100, "completion_tokens": 5}

        with mock.patch.object(core, "chat_completion", side_effect=fake_chat):
            res = core._exec_arch_c_chunk_batch(
                prof=prof,
                strat=strat,
                task="find x and y",
                active_chunks=[ch0, ch1],
                context_items=[(Path("a.py"), None), (Path("b.py"), None)],
                wave="4",
                route_reason="explicit:answer",
                use_parallel=True,
                chunk_workers=1,
                req_workers=1,
                gate_max_slots=1,
                gate_wait_s=1.0,
                turn_budget_s=0.01,
                is_async=False,
                t0=time.perf_counter(),
                mgr=None,
                emit_telemetry=False,
            )
        # Only rank 0 (ch1) should execute; ch0 (rank 1) must be budget_skipped!
        self.assertEqual(len(called), 1)
        self.assertIn("b.py", called[0])
        self.assertEqual(res["chunks_failed"], 1)

    def test_b10_cli_digest_acquires_gpu_slot_and_strips_punctuation(self) -> None:
        out = cli_digest._deterministic_0gpu_digest("INFO ok\nERROR timeout occurred\n", "check (timeout), please!")
        self.assertIn("1 task-matched line(s)", out)

        prof = _make_profile("M", slots=1)
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": td}):
            mgr = sprint.SprintManager()
            ok, _ = mgr.acquire_gpu_batch(is_deep=True, timeout_s=1.0, max_slots=1)
            self.assertTrue(ok)
            try:
                with mock.patch("apprentice.backends.discover_backend", return_value=prof), \
                     mock.patch("apprentice.sprint.get_sprint_manager", return_value=mgr):
                    res = cli_digest.run_digest(
                        task="summarize errors",
                        input_path="-",
                        gpu_policy="auto",
                        timeout_s=0.05,
                        stdin_text="ERROR boom\n",
                    )
                self.assertEqual(res["status"], "ok")
                self.assertEqual(res["tier"], "0-GPU")
                self.assertIn("gpu_busy", str(res.get("fallback_reason") or ""))
            finally:
                mgr.release_gpu_batch(slots=1, is_deep=True)

    def test_b11_cli_headless_var_symlink_utf8_sig_and_bool_guard(self) -> None:
        self.assertIn("/var", cli_headless._SYSTEM_SYMLINK_DIRS)
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "bom.txt"
            f.write_bytes(b"\xef\xbb\xbfhello bom\n")
            txt, err = cli_headless.read_cli_text_input(str(f), max_bytes=1024)
            self.assertIsNone(err)
            self.assertEqual(txt, "hello bom\n")

        summary = cli_headless.format_cli_output(
            "status", {"status": "ok", "metrics": {"elapsed_s": True}}, fmt="summary", exit_code=0
        )
        self.assertNotIn("elapsed=1.00s", summary)

    def test_b12_mcp_stdio_framing_notifications_and_wait_seconds(self) -> None:
        # JSON-RPC 2.0 notification without "id" returns None even if method != notifications/*
        self.assertIsNone(mcp_stdio.handle_jsonrpc_message({"jsonrpc": "2.0", "method": "custom/ping"}))
        # Content-Type before Content-Length works + ensure_ascii=False preserved
        body = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}).encode("utf-8")
        framed = (
            b"Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n"
            + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
            + body
        )
        in_buf, out_buf = io.BytesIO(framed), io.BytesIO()

        class _Wrap:
            def __init__(self, b: io.BytesIO) -> None:
                self.buffer = b

        with mock.patch.object(sys, "stdin", _Wrap(in_buf)), mock.patch.object(sys, "stdout", _Wrap(out_buf)):
            rc = mcp_stdio.serve_stdio()
        self.assertEqual(rc, 0)
        self.assertIn(b"Content-Length:", out_buf.getvalue())
        reply = json.loads(out_buf.getvalue().split(b"\r\n\r\n", 1)[1].decode("utf-8"))
        self.assertEqual(reply["id"], 9)

        # Invalid wait_seconds does not crash dispatch_tool_call
        with mock.patch.object(mcp_stdio, "run_runtime", return_value={"status": "ok"}) as m_rt:
            mcp_stdio.dispatch_tool_call("apprentice_runtime", {"action": "collect", "wait_seconds": "NaN"})
            self.assertEqual(m_rt.call_args.kwargs["wait_seconds"], 50.0)

    def test_b13_hook_fastpath_ro_session_start_nudged_second_eyes_and_compact(self) -> None:
        # Read-only / OSError in try_fast_session_start returns {} instead of raising
        with mock.patch("apprentice._hook_io.resolve_cache_dir", side_effect=PermissionError("read-only")):
            self.assertEqual(hook_fastpath.try_fast_session_start({"hookEventName": "SessionStart", "conversationId": "c1"}), {})

        # Empty payload aligned in evaluate_hook_event
        self.assertEqual(hook.evaluate_hook_event({}), {})

        # Mid-turn noop stays fast when unreviewed files were already nudged & compact already advised
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            sdir = cdir / "hook_state"
            sdir.mkdir(parents=True)
            tr = cdir / "tr.jsonl"
            tr.write_text("", encoding="utf-8")
            (sdir / "c_fast.json").write_text(
                json.dumps({
                    "enabled": True, "gpu_enabled": True, "pending_notice": False, "pending_compaction": False,
                    "state": "ONLINE_READY", "host_tier": "mid_deep", "host_model": "gemini-4-neon-high",
                    "model_id": "mock-m", "tier": "M", "ctx": 49152, "slots": 2, "vram_regime": "full_vram",
                    "transcript_offset": 0, "last_notified_step": 1, "last_notified_at": 1000.0,
                    "invocations_since_notice": 1, "unreviewed_code_files": ["a.py", "b.py"],
                    "second_eyes_nudged_count": 2, "last_ctx_tokens": 320_000, "compact_advised_at_ctx": 320_000,
                    "updated_at": 1005.0,
                }),
                encoding="utf-8",
            )
            fake_prof = _make_profile("M", ctx=49152, slots=2)
            with mock.patch("apprentice.hook_cache.load_backend_probe_cache", return_value=fake_prof), \
                 mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "4"}, clear=False):
                res = hook_fastpath.try_fast_midturn_noop(
                    {"hookEventName": "PreInvocation", "conversationId": "c_fast", "modelName": "gemini-4-neon-high", "initialNumSteps": 2, "transcriptPath": str(tr)},
                    now_override=1010.0,
                    cache_dir=cdir,
                )
            self.assertEqual(res, {})

    def test_b14_gpu_probe_xe_continues_to_fallback_node(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            card = Path(td) / "card0"
            (card / "device" / "drm" / "renderD128").mkdir(parents=True)
            opened: list[str] = []

            def fake_open(path: str, _flags: int) -> int:
                opened.append(path)
                return len(opened)

            class _FakeFcntl:
                def ioctl(self, fd: int, _req: int, buf: bytearray, _mut: bool) -> int:
                    if fd == 1:
                        raise OSError("renderD128 denied")
                    # Second node (card0): return valid 1-region VRAM payload
                    q_sz = struct.unpack("<QIIQ2Q", buf)[2]
                    if q_sz == 0:
                        struct.pack_into("<I", buf, 12, 8 + 88)
                        return 0
                    ptr = struct.unpack("<QIIQ2Q", buf)[3]
                    import ctypes
                    payload = struct.pack("<II", 1, 0) + struct.pack("<HHIQQ", gpu_probe._XE_MEM_VRAM, 0, 0, 16 * 1024**3, 2 * 1024**3) + b"\x00" * (88 - 24)
                    ctypes.memmove(ptr, payload, len(payload))
                    return 0

            res = gpu_probe.query_xe_vram_bytes(card, fcntl_mod=_FakeFcntl(), open_fn=fake_open, close_fn=lambda _fd: None)
            self.assertEqual(len(opened), 2)
            self.assertEqual(res, (16 * 1024**3, 2 * 1024**3))

    def test_b15_sieve_log_text_redacts_extended_secrets_and_pem_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "app.log"
            pem_head = "-----" + "BEGIN RSA " + "PRIVATE KEY-----"
            pem_tail = "-----" + "END RSA " + "PRIVATE KEY-----"
            log.write_text(
                "ERROR Authorization: " + "Bearer " + "supersecret_token_999999\n"
                "ERROR db=postgres://admin:" + "hunter2pass" + "@db.local/prod\n"
                "ERROR PASS" + "WORD=" + "my_super_secret_pw_123\n"
                + pem_head + "\n"
                "MIIEpAIBAAKCAQEASECRETBODYLINE1234567890\n"
                + pem_tail + "\n",
                encoding="utf-8",
            )
            res = extractors.sieve_log_text(log)
            joined = "\n".join(res["items"])
            self.assertNotIn("supersecret_token_999999", joined)
            self.assertNotIn("hunter2pass", joined)
            self.assertNotIn("my_super_secret_pw_123", joined)
            self.assertNotIn("MIIEpAIBAAKCAQEASECRETBODYLINE", joined)

    def test_b16_wave4_contract_rules_restored_under_1180b_and_dynamic_slots(self) -> None:
        for w, t in (("3B", "M"), ("4", "M"), ("4", "L")):
            contract = capabilities.build_inline_contract(wave=w, tier=t)
            raw = json.dumps(contract, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            self.assertLessEqual(len(raw), 1180, f"Wave {w} Tier {t} contract exceeded 1180 B: {len(raw)} B")
            blob = json.dumps(contract)
            self.assertIn("never pre-read", blob)
            self.assertIn("context_files internally", blob)
            self.assertIn("user_confirmed=True", blob)

    def test_b17_trim_before_quota_real_tier_telemetry_and_tasks_deep(self) -> None:
        recorded: list[dict] = []
        with mock.patch.object(core, "record_telemetry_event", side_effect=recorded.append):
            core._finalize_wave0_response(
                {"status": "handoff_to_cloud", "items": []},
                tool="review", mode="gpu", status="handoff_to_cloud", wave="4", tier="M",
                raw_bytes=1000, elapsed_s=0.01, verified_count=0, emit_telemetry=True,
            )
        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0]["tier"], "M")

        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "a.py"
            f.write_text("X = 1\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"APPRENTICE_WAVE_OVERRIDE": "4"}):
                with self.assertRaises(ValueError):
                    core.run_read(tasks=[{"files": ["a.py"], "repo": td, "task": "x", "deep": True}], repo=td)

    def test_b18_precision_fixes_utf8_distill_read_map_batch_and_sieve_space(self) -> None:
        # UTF-8 byte cap on multibyte output
        s = validators._distill_validator_pass("v1", "ok " + ("é" * 50), 1.2, max_bytes=30)
        self.assertLessEqual(len(s.encode("utf-8")), 30)

        # read.map fail-closed on Wave 4
        ok, rej = capabilities.check_allowed("read.map", tier="L", wave="4")
        self.assertFalse(ok)
        self.assertEqual((rej or {}).get("status"), "wave_disabled")

        # stable_fit_bpt normalizes lowercase tier
        p_low = _make_profile("s")
        self.assertIn(planner.stable_fit_bpt(p_low), (2.30, 2.60, 3.00))

        # post_tool_sieve head+tail window has space after comma
        dig = post_tool_sieve.build_post_tool_digest(
            dialect="agy", body_bytes=b"ERROR head\n", tail_bytes=b"ERROR tail\n",
            total_bytes=10000, tail_truncated=True, failed=True, exit_code=1, cmd="pytest",
        )
        self.assertIn("head+tail window, ", dig)
        self.assertNotIn("head+tail window,1", dig)
        self.assertNotIn("head+tail window,2", dig)

        # cli_batch isolates unexpected RuntimeError identically in sequential mode
        with mock.patch("apprentice.core.run_runtime", side_effect=RuntimeError("boom")):
            res = cli_batch.run_batch(
                manifest_path="-",
                stdin_text=json.dumps([{"id": "j1", "cmd": "status"}]),
                max_workers=1,
            )
        self.assertEqual(res["counts"]["error"], 1)
        self.assertEqual(res["results"][0]["status"], "error")


if __name__ == "__main__":
    unittest.main()
