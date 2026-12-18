"""Wave 2.1 regression & red-team tests:
- L1-2400: GPU-fair per_wire budget in read.tasks (mixed CPU+GPU and 4-6 GPU fan-outs; RT-22 3500B parity)
- L2: Budget-scoped GPU read cache key (prevents cross-budget cache poisoning)
- L3: Per-task [MISSING_FILE] isolation in multi-task batches while keeping [REPO_BOUNDARY]/[SAFETY_FIREWALL] fail-closed
- L4a: Async >80KB stall advisory on submitted receipt
- L5: hook.py local research-subagent nudge (Antigravity + Claude Code precision/recall, exemptions & Tier/slot gates)
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from apprentice import backends, core, hook, safety


def _fake_tier_m_profile() -> backends.ModelProfile:
    return backends.ModelProfile(
        backend="llamacpp", api_url="http://127.0.0.1:8080/v1", state="ONLINE_READY",
        model_id="gemma-4-26b-a4b-it-ud", context_length=49152, tier="M",
        is_thinking_model=True, pp_tok_s=1480.0, tg_tok_s=68.0, max_slots=2,
        allow_deep=False, samples=3, vram_regime="full_vram", effective_slots=2,
    )


class TestWave21TasksHardening(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="w21_test_")
        self.repo = Path(self._td.name) / "repo"
        self.repo.mkdir()
        (self.repo / "a.py").write_text("def alpha(x):\n    return x + 1\n" * 40, encoding="utf-8")
        (self.repo / "b.py").write_text("def beta(y):\n    return y * 2\n" * 40, encoding="utf-8")
        (self.repo / "c.py").write_text("def gamma(z):\n    return z - 3\n" * 40, encoding="utf-8")
        (self.repo / "d.py").write_text("def delta(w):\n    return w // 2\n" * 40, encoding="utf-8")
        (self.repo / "prod.env").write_text("API_KEY=sk-live-secret123456\n", encoding="utf-8")
        self._cache = tempfile.TemporaryDirectory(prefix="w21_cache_")
        self._env_patch = mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": self._cache.name})
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._cache.cleanup()
        self._td.cleanup()

    def test_l1_gpu_fair_wire_budgets_across_mixed_and_pure_batches(self) -> None:
        seen_budgets: list[int] = []

        def fake_arch_c(**kw):
            seen_budgets.append(int(kw.get("max_hunk_budget", 0)))
            return {"status": "ok", "mode": "answer", "blocks": [], "grounding": {"verified_count": 1, "flagged_count": 0}, "metrics": {"raw_input_bytes": 1000}}

        prof = _fake_tier_m_profile()
        with mock.patch.object(core, "discover_backend", return_value=prof), mock.patch.object(core, "_execute_wave1_arch_c_read", side_effect=fake_arch_c):
            # 1) Mixed 2CPU + 2GPU -> GPU tasks get 7000 B (14_000 // 2 on Tier M, not 1800 B!)
            seen_budgets.clear()
            r_mix2 = core.run_read(
                tasks=[
                    {"files": ["a.py"], "mode": "outline", "task": ""},
                    {"files": ["b.py"], "mode": "outline", "task": ""},
                    {"files": ["c.py"], "mode": "answer", "task": "Explain gamma"},
                    {"files": ["d.py"], "mode": "answer", "task": "Explain delta"},
                ],
                repo=str(self.repo), async_job=False, gpu_allowed=True,
            )
            self.assertEqual(r_mix2["status"], "ok")
            self.assertEqual(sorted(seen_budgets), [7000, 7000])

            # 2) Mixed 3CPU + 1GPU -> single GPU task gets 4800 B!
            seen_budgets.clear()
            r_mix1 = core.run_read(
                tasks=[
                    {"files": ["a.py"], "mode": "outline", "task": ""},
                    {"files": ["b.py"], "mode": "outline", "task": ""},
                    {"files": ["c.py"], "mode": "outline", "task": ""},
                    {"files": ["d.py"], "mode": "answer", "task": "Explain delta"},
                ],
                repo=str(self.repo), async_job=False, gpu_allowed=True,
            )
            self.assertEqual(r_mix1["status"], "ok")
            self.assertEqual(seen_budgets, [4800])

            # 3) 4-GPU async -> GPU tasks get 3500 B (14_000 // 4 on Tier M, above 2400 B floor!)
            seen_budgets.clear()
            sub4 = core.run_read(
                tasks=[{"files": [f], "mode": "answer", "task": f"Explain {f}"} for f in ("a.py", "b.py", "c.py", "d.py")],
                repo=str(self.repo), async_job=True, gpu_allowed=True,
            )
            col4 = core.get_sprint_manager().collect([sub4["job_id"]], wait_seconds=10.0)
            self.assertEqual(col4["results"][sub4["job_id"]]["status"], "ok")
            self.assertEqual(seen_budgets, [3500, 3500, 3500, 3500])

    def test_l2_budget_scoped_gpu_cache_key_prevents_cross_budget_poisoning(self) -> None:
        keys_seen: list[str] = []
        orig_key_fn = core._read_cache_key

        def spy_key(*args, **kwargs):
            k = orig_key_fn(*args, **kwargs)
            keys_seen.append(k)
            return k

        # Store a clipped 2400B result in cache, then confirm 4800B uses a distinct key
        prof = _fake_tier_m_profile()
        ctx = safety.resolve_context_items(["a.py"], repo_root=self.repo, require_exists=True)
        bkey = f"ONLINE:{prof.tier}:{prof.model_id}:{prof.context_length}"
        k2400 = orig_key_fn("3B", "answer:2400", "Explain alpha", ctx, self.repo, include_git_diff=False, diff_sha="", backend_key=bkey)
        k4800 = orig_key_fn("3B", "answer", "Explain alpha", ctx, self.repo, include_git_diff=False, diff_sha="", backend_key=bkey)
        self.assertNotEqual(k2400, k4800)

        core._cache_put(k2400, {"status": "ok", "mode": "answer", "coverage": "partial", "blocks": [], "grounding": {"verified_count": 1, "flagged_count": 0}})
        with mock.patch.object(core, "_read_cache_key", side_effect=spy_key):
            # Calling at max_hunk_budget=2400 hits cache
            r24 = core._execute_wave1_arch_c_read(
                task="Explain alpha", context_items=ctx, repo_root=self.repo, wave="3B",
                api_url=None, routed_from=None, route_reason="explicit:answer",
                pre_prof=prof, max_hunk_budget=2400, emit_telemetry=False,
            )
            self.assertTrue(r24.get("cached"))
            # Calling at max_hunk_budget=4800 MUST NOT hit the 2400 cache entry
            with mock.patch.object(core, "build_execution_plan", return_value=mock.Mock(allowed=False, handoff_reason="stop_after_cache_miss", chunks=[])):
                r48 = core._execute_wave1_arch_c_read(
                    task="Explain alpha", context_items=ctx, repo_root=self.repo, wave="3B",
                    api_url=None, routed_from=None, route_reason="explicit:answer",
                    pre_prof=prof, max_hunk_budget=4800, emit_telemetry=False,
                )
            self.assertEqual(r48.get("status"), "handoff_to_cloud")
            self.assertEqual(r48.get("reason"), "stop_after_cache_miss")

    def test_l3_missing_file_isolated_while_security_tags_fail_closed(self) -> None:
        # 1) 1 missing among 3 tasks -> partial (ok=2, fail=1)
        r_part = core.run_read(
            tasks=[
                {"files": ["a.py"], "mode": "outline", "task": ""},
                {"files": ["does_not_exist.py"], "mode": "outline", "task": ""},
                {"files": ["b.py"], "mode": "outline", "task": ""},
            ],
            repo=str(self.repo), async_job=False, gpu_allowed=False,
        )
        self.assertEqual(r_part["status"], "partial")
        self.assertEqual(r_part["ok_count"], 2)
        self.assertEqual(r_part["failed_count"], 1)
        self.assertIn("[MISSING_FILE]", r_part["results"][1]["error"])

        # 2) All tasks missing in len>=2 batch -> clean status=error, no crash
        r_all_miss = core.run_read(
            tasks=[
                {"files": ["missing1.py"], "mode": "outline", "task": ""},
                {"files": ["missing2.py"], "mode": "outline", "task": ""},
            ],
            repo=str(self.repo), async_job=False, gpu_allowed=False,
        )
        self.assertEqual(r_all_miss["status"], "error")
        self.assertEqual(r_all_miss["ok_count"], 0)
        self.assertEqual(r_all_miss["failed_count"], 2)

        # 3) Single-task missing file MUST still raise [MISSING_FILE]
        with self.assertRaises(safety.SafetyFirewallError) as cm_single:
            core.run_read(tasks=[{"files": ["nope.py"], "mode": "outline", "task": ""}], repo=str(self.repo), async_job=False, gpu_allowed=False)
        self.assertIn("[MISSING_FILE]", str(cm_single.exception))

        # 4) [REPO_BOUNDARY] MUST fail closed whole batch
        with self.assertRaises(safety.SafetyFirewallError) as cm_trav:
            core.run_read(
                tasks=[
                    {"files": ["a.py"], "mode": "outline", "task": ""},
                    {"files": ["../../etc/passwd"], "mode": "extract", "task": "root"},
                ],
                repo=str(self.repo), async_job=False, gpu_allowed=False,
            )
        self.assertIn("[REPO_BOUNDARY]", str(cm_trav.exception))

        # 5) [SAFETY_FIREWALL] (.env secret) MUST fail closed whole batch
        with self.assertRaises(safety.SafetyFirewallError) as cm_env:
            core.run_read(
                tasks=[
                    {"files": ["a.py"], "mode": "outline", "task": ""},
                    {"files": ["prod.env"], "mode": "extract", "task": "API_KEY"},
                ],
                repo=str(self.repo), async_job=False, gpu_allowed=False,
            )
        self.assertIn("[SAFETY_FIREWALL]", str(cm_env.exception))

    def test_l4a_async_stall_advisory_only_over_80kb(self) -> None:
        (self.repo / "big1.py").write_text("x = 1\n" * 10000, encoding="utf-8")  # ~60KB
        (self.repo / "big2.py").write_text("y = 2\n" * 10000, encoding="utf-8")  # ~60KB
        prof = _fake_tier_m_profile()

        def fake_arch_c(**_kw):
            return {"status": "ok", "mode": "answer", "blocks": [], "grounding": {"verified_count": 1, "flagged_count": 0}, "metrics": {"raw_input_bytes": 100}}

        with mock.patch.object(core, "discover_backend", return_value=prof), mock.patch.object(core, "_execute_wave1_arch_c_read", side_effect=fake_arch_c):
            sub_big = core.run_read(
                tasks=[
                    {"files": ["big1.py"], "mode": "answer", "task": "Explain big1"},
                    {"files": ["big2.py"], "mode": "answer", "task": "Explain big2"},
                ],
                repo=str(self.repo), async_job=True, gpu_allowed=True,
            )
            self.assertEqual(sub_big["status"], "submitted")
            self.assertGreater(sub_big.get("raw_input_bytes", 0), 80_000)
            self.assertIn("#L slices", sub_big.get("hint", ""))
            core.get_sprint_manager().collect([sub_big["job_id"]], wait_seconds=5.0)

            sub_small = core.run_read(
                tasks=[
                    {"files": ["a.py"], "mode": "answer", "task": "Explain a"},
                    {"files": ["b.py"], "mode": "answer", "task": "Explain b"},
                ],
                repo=str(self.repo), async_job=True, gpu_allowed=True,
            )
            self.assertEqual(sub_small["status"], "submitted")
            self.assertNotIn("hint", sub_small)
            core.get_sprint_manager().collect([sub_small["job_id"]], wait_seconds=5.0)


class TestWave21HookResearchSubagentNudge(unittest.TestCase):
    def test_l5_12_case_adversarial_precision_recall(self) -> None:
        cases = [
            ("agy_local_research", {"type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high", "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "research", "Prompt": "Audit apprentice/core.py and sprint.py"}}]}, 1),
            ("claude_explore", {"type": "assistant", "message": {"model": "claude-opus-4-6", "content": [{"type": "tool_use", "name": "Agent", "input": {"subagent_type": "Explore", "prompt": "Find how collect() works in sprint.py"}}]}}, 1),
            ("agy_cross_repo", {"type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high", "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "research", "Prompt": "Compare hook.py and SKILL.md across repos"}}]}, 1),
            ("claude_research", {"type": "assistant", "message": {"model": "claude-sonnet-4-6", "content": [{"type": "tool_use", "name": "Task", "input": {"subagent_type": "research", "prompt": "Read validators.py and extractors.py"}}]}}, 1),
            ("exempt_web_search", {"type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high", "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "research", "Prompt": "Use search_web to check Intel Arc driver docs"}}]}, 0),
            ("exempt_url", {"type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high", "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "research", "Prompt": "Fetch https://docs.python.org/3/library/ast.html"}}]}, 0),
            ("exempt_teach_me_self", {"type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high", "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "self", "Prompt": "Execute /teach-me Brief+ authoring"}}]}, 0),
            ("exempt_branch_ws", {"type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high", "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "research", "Workspace": "branch", "Prompt": "Evaluate patch in isolated branch"}}]}, 0),
            ("exempt_image_gen", {"type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high", "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "image-generator", "Prompt": "Render diagram"}}]}, 0),
            ("exempt_release_notes", {"type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high", "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "research", "Prompt": "Check Vulkan release notes for B60"}}]}, 0),
            ("exempt_blind_discovery", {"type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high", "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "research", "Prompt": "Blind discovery of an unknown repo layout"}}]}, 0),
            ("exempt_general_purpose", {"type": "assistant", "message": {"model": "claude-opus-4-6", "content": [{"type": "tool_use", "name": "Agent", "input": {"subagent_type": "general-purpose", "prompt": "Refactor module"}}]}}, 0),
        ]
        with tempfile.TemporaryDirectory(prefix="w21_hook_cases_") as td:
            for name, ev, expected in cases:
                tp = Path(td) / f"{name}.jsonl"
                tp.write_text(json.dumps(ev) + "\n", encoding="utf-8")
                delta = hook.scan_transcript_delta(tp, 0)
                self.assertEqual(delta.get("local_research_subagents"), expected, f"Failed case {name}")

    def test_l5_handle_hook_emits_on_tier_m_and_suppresses_on_tier_s_or_cooldown(self) -> None:
        with tempfile.TemporaryDirectory(prefix="w21_hook_e2e_") as td, mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": td}):
            tp = Path(td) / "tx.jsonl"
            ev = {"type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high", "tool_calls": [{"name": "invoke_subagent", "args": {"TypeName": "research", "Prompt": "Inspect apprentice/core.py and hook.py"}}]}
            tp.write_text(json.dumps(ev) + "\n", encoding="utf-8")

            prof_m = _fake_tier_m_profile()
            prof_s = backends.ModelProfile(
                backend="llamacpp", api_url="http://127.0.0.1:8080/v1", state="ONLINE_READY",
                model_id="qwen-7b", context_length=16384, tier="S",
                is_thinking_model=False, pp_tok_s=1000.0, tg_tok_s=80.0, max_slots=1,
                allow_deep=False, samples=3, vram_regime="full_vram", effective_slots=1,
            )
            prev_ready = {
                "state": "ONLINE_READY", "model_id": prof_m.model_id, "tier": "M", "ctx": 49152,
                "slots": 2, "vram_regime": "full_vram", "pending_notice": False,
                "last_notified_at": 1e12, "invocations_since_notice": 1, "invocations_since_nudge": 1,
                "invocations_since_parallel_hint": 15, "transcript_offset": 0, "gpu_enabled": True,
                "host_model": "gemini-4-neon-high",
            }
            payload = {"hookEventName": "PreInvocation", "conversationId": "conv-w21-m", "transcriptPath": str(tp)}

            # 1) Tier M 2-slot -> emits [APPRENTICE RESEARCH HINT]
            with mock.patch.object(hook, "_load_state", return_value=dict(prev_ready)), \
                 mock.patch.object(hook, "_save_state"), \
                 mock.patch.object(hook, "discover_backend", return_value=prof_m), \
                 mock.patch.object(hook, "read_live_active_jobs", return_value=[]):
                out_m = hook.evaluate_hook_event(payload)
            self.assertIn("[APPRENTICE RESEARCH HINT]", str(out_m))

            # 2) Cooldown (par_inv=2 < 10) -> suppressed
            prev_cd = {**prev_ready, "invocations_since_parallel_hint": 2}
            with mock.patch.object(hook, "_load_state", return_value=prev_cd), \
                 mock.patch.object(hook, "_save_state"), \
                 mock.patch.object(hook, "discover_backend", return_value=prof_m), \
                 mock.patch.object(hook, "read_live_active_jobs", return_value=[]):
                out_cd = hook.evaluate_hook_event(payload)
            self.assertNotIn("[APPRENTICE RESEARCH HINT]", str(out_cd))

            # 3) Tier S 1-slot -> suppressed
            prev_s = {**prev_ready, "model_id": prof_s.model_id, "tier": "S", "ctx": 16384, "slots": 1}
            with mock.patch.object(hook, "_load_state", return_value=prev_s), \
                 mock.patch.object(hook, "_save_state"), \
                 mock.patch.object(hook, "discover_backend", return_value=prof_s), \
                 mock.patch.object(hook, "read_live_active_jobs", return_value=[]):
                out_s = hook.evaluate_hook_event(payload)
            self.assertNotIn("[APPRENTICE RESEARCH HINT]", str(out_s))


class TestWave22MarkdownExtraction(unittest.TestCase):
    def test_w22a_raw_markdown_with_inner_fences_preserved_and_chatty_code_unwrapped(self) -> None:
        from apprentice.grounding import extract_fenced_code

        # Raw Markdown with 1 inner code fence -> MUST keep headings and prose
        m1 = "# Guide\n\nIntro.\n\n```bash\npython3 run.py\n```\n\n## Safety\n24V max.\n"
        out1 = extract_fenced_code(m1)
        self.assertIn("# Guide", out1)
        self.assertIn("python3 run.py", out1)
        self.assertIn("## Safety", out1)

        # Raw Markdown with 2 inner code fences -> MUST NOT return inverted frankenstein fragment
        m2 = "# Handoff\n```bash\ngit status\n```\nMiddle.\n```python\nassert 1\n```\n## Next\nDone.\n"
        out2 = extract_fenced_code(m2)
        self.assertIn("# Handoff", out2)
        self.assertIn("Middle.", out2)
        self.assertIn("## Next", out2)

        # Outer 3-tick & 4-tick wrapped Markdown -> MUST unwrap outer fence cleanly
        m3 = "```markdown\n# Wrapped\n```python\nx = 1\n```\n## End\n```\n"
        self.assertTrue(extract_fenced_code(m3).startswith("# Wrapped"))
        m4 = "````markdown\n# Wrapped4\n```python\nx = 1\n```\n## End\n````\n"
        self.assertTrue(extract_fenced_code(m4).startswith("# Wrapped4"))

        # Chatty prose before & after a Python code block -> MUST still unwrap pure Python!
        m8 = "Here is the script:\n```python\ndef f():\n    return 1\n```\nHope this helps!\n"
        out8 = extract_fenced_code(m8)
        self.assertEqual(out8, "def f():\n    return 1\n")


class TestWave23FailureBundlePreTriage(unittest.TestCase):
    def test_w23a_json_list_of_dict_and_value_match_pre_triage(self) -> None:
        with tempfile.TemporaryDirectory(prefix="w23_ut_") as td, mock.patch.dict(os.environ, {"APPRENTICE_CACHE_DIR": td}):
            bdir = Path(td) / "bundle"
            bdir.mkdir()
            rep = {
                "verdict": "FAIL",
                "failure_taxonomy": ["LOGIC_DEFECT"],
                "mount_table": [{"src": f"/lib/{i}", "ro": True} for i in range(150)],
                "commands": [{"cmd": "unittest", "returncode": 1, "failures": ["test_quota_honest"]}],
            }
            audit = {
                "status": "FAILED",
                "finding_count": 60,
                "findings": [
                    {"severity": "CRITICAL", "rule": "SECRET_TOKEN", "file": "scripts/deploy.py", "line": 42},
                    {"severity": "HIGH", "rule": "PRIVATE_BOUNDARY", "file": "docs/notes.md", "line": 17},
                ] + [{"severity": "LOW", "rule": "PATH_HINT", "file": f"logs/r_{i}.txt", "line": i} for i in range(58)],
            }
            (bdir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
            (bdir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

            r_rep = core.run_read(files=["report.json"], repo=str(bdir), mode="extract", task="failure_taxonomy failures", gpu_allowed=False)
            self.assertEqual(r_rep["status"], "ok")
            blob_rep = json.dumps(r_rep)
            self.assertIn("LOGIC_DEFECT", blob_rep)
            self.assertIn("test_quota_honest", blob_rep)
            self.assertLess(len(blob_rep), 2500)

            r_aud = core.run_read(files=["audit.json"], repo=str(bdir), mode="extract", task="CRITICAL HIGH", gpu_allowed=False)
            self.assertEqual(r_aud["status"], "ok")
            blob_aud = json.dumps(r_aud)
            self.assertIn("scripts/deploy.py", blob_aud)
            self.assertIn("docs/notes.md", blob_aud)
            self.assertNotIn("logs/r_50.txt", blob_aud)
            self.assertLess(len(blob_aud), 2500)


if __name__ == "__main__":
    unittest.main()
