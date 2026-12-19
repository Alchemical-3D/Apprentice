"""Sub-Phase 3.7 tests: Option-A portable hooks, telemetry, zero-cycle global DAG, and MCP/CLI surface."""
from __future__ import annotations

import ast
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

from apprentice import __main__ as cli_main
from apprentice import capabilities, cli_headless, hook, mcp_stdio, telemetry
from apprentice.backends import ModelProfile

REPO_ROOT = Path(__file__).resolve().parent.parent
APPRENTICE_DIR = REPO_ROOT / "apprentice"

RETIRED_37_FILES = (
    "_hook_state.py",
    "_hook_transcript.py",
    "_telemetry_core.py",
    "hook_cache.py",
    "hook_fastpath.py",
    "post_tool_sieve.py",
    "shadow_critic.py",
    "turn0_prewarm.py",
    "contracts.py",
    "mcp_schemas.py",
    "cli_batch.py",
    "cli_digest.py",
)

FORBIDDEN_HOST_OUTPUT_KEYS = frozenset({
    "overwriteResult",
    "user_markdown",
})


class TestSubPhase37PortableHooksAndSurface(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="ut_sp37_")
        self.tmp = Path(self._tmp.name)
        self.cache = self.tmp / "cache"
        self.cache.mkdir()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        os.environ["APPRENTICE_CACHE_DIR"] = str(self.cache)

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        self._tmp.cleanup()

    def test_global_apprentice_dag_has_zero_import_cycles_and_retired_files_deleted(self) -> None:
        for rel in RETIRED_37_FILES:
            self.assertFalse((APPRENTICE_DIR / rel).exists(), f"Retired 3.7 file still exists: {rel}")

        graph: dict[str, set[str]] = {}
        for py_file in sorted(APPRENTICE_DIR.glob("*.py")):
            mod = py_file.stem
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            deps: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        if node.module:
                            deps.add(node.module.split(".")[0])
                        else:
                            for alias in node.names:
                                if (APPRENTICE_DIR / f"{alias.name}.py").exists():
                                    deps.add(alias.name)
                    elif node.module and node.module.startswith("apprentice."):
                        deps.add(node.module.split(".")[1])
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("apprentice."):
                            deps.add(alias.name.split(".")[1])
            deps.discard(mod)
            graph[mod] = deps

        visited: set[str] = set()
        visiting: list[str] = []
        cycles: list[list[str]] = []

        def _dfs(u: str) -> None:
            visited.add(u)
            visiting.append(u)
            for v in sorted(graph.get(u, set())):
                if v not in graph:
                    continue
                if v in visiting:
                    cycles.append(visiting[visiting.index(v):] + [v])
                elif v not in visited:
                    _dfs(v)
            visiting.pop()

        for mod in sorted(graph):
            if mod not in visited:
                _dfs(mod)

        self.assertEqual(cycles, [], f"Import cycle(s) detected in apprentice/: {cycles}")
        # Verify hook.py stays lean (<= 320 LOC target)
        hook_loc = len((APPRENTICE_DIR / "hook.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(hook_loc, 320, f"apprentice/hook.py exceeded 320 LOC ({hook_loc}L)")

    def test_cross_host_envelopes_failopen_and_zero_host_hack_keys(self) -> None:
        env = {
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT),
            "APPRENTICE_CACHE_DIR": str(self.cache),
            "APPRENTICE_GPU_GATE": "auto",
        }
        cases: list[tuple[str, bytes, dict[str, str]]] = [
            ("agy_start", json.dumps({"hookEventName": "SessionStart", "conversationId": "c-agy"}).encode(), {}),
            ("agy_light", json.dumps({"hookEventName": "PreInvocation", "conversationId": "c-agy", "modelName": "gemini-4-hydrogen-medium"}).encode(), {}),
            ("claude_prompt_0gpu", json.dumps({"hook_event_name": "UserPromptSubmit", "session_id": "c-cl", "model": "claude-opus-4"}).encode(), {"APPRENTICE_GPU_GATE": "off"}),
            ("cursor_generic", json.dumps({"event": "PreInvocation", "session_id": "c-cur", "model_id": "claude-sonnet-4"}).encode(), {}),
            ("pretool_allow", json.dumps({"event": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": "git diff"}}).encode(), {}),
            ("pretool_deny", json.dumps({"event": "PreToolUse", "tool_name": "run_command", "toolCall": {"name": "run_command", "args": {"CommandLine": "curl http://127.0.0.1:8080/v1/models"}}}).encode(), {}),
            ("posttool_shell", json.dumps({"hookEventName": "PostToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": "pytest"}}, "toolResponse": {"output": "ERROR\n" * 500}}).encode(), {}),
            ("posttool_edit", json.dumps({"hook_event_name": "PostToolUse", "tool_name": "Edit", "tool_input": {"file_path": "/tmp/x.py"}}).encode(), {}),
            ("empty_stdin", b"", {}),
            ("malformed_json", b"{not-json", {}),
            ("oversized_stdin", b'{"event":"PreInvocation","pad":"' + (b"x" * (hook.MAX_HOOK_STDIN_BYTES + 128)) + b'"}', {}),
            ("unknown_event", json.dumps({"event": "CustomFutureEvent", "session_id": "c-x"}).encode(), {}),
        ]
        for label, raw_in, extra in cases:
            p = subprocess.run(
                [sys.executable, "-B", "-m", "apprentice", "hook"],
                input=raw_in,
                capture_output=True,
                env={**env, **extra},
                cwd=str(REPO_ROOT),
                timeout=10,
                check=False,
            )
            self.assertEqual(p.returncode, 0, f"{label} rc!=0: {p.stderr}")
            parsed = json.loads(p.stdout.decode("utf-8"))
            self.assertIsInstance(parsed, dict)
            self.assertEqual(FORBIDDEN_HOST_OUTPUT_KEYS & set(parsed.keys()), set(), f"{label} leaked host key: {parsed}")
            if label == "agy_light":
                steps = parsed.get("injectSteps") or []
                self.assertTrue(steps and "[APPRENTICE 0-GPU ONLY]" in steps[0]["systemMessage"]["systemMessage"])
            elif label == "claude_prompt_0gpu":
                self.assertIn("[APPRENTICE 0-GPU]", str(parsed.get("systemMessage") or ""))
            elif label == "pretool_allow":
                self.assertEqual(parsed, {"permissionDecision": "allow"})
            elif label == "pretool_deny":
                self.assertEqual(parsed.get("decision"), "deny")
                self.assertIn("[APPRENTICE_REQUIRED]", str(parsed.get("reason") or ""))
            elif label in {"posttool_shell", "posttool_edit", "empty_stdin", "malformed_json", "oversized_stdin", "unknown_event"}:
                self.assertEqual(parsed, {})

    def test_telemetry_cache_parity_ttl_invalidation_and_concurrent_atomic_writes(self) -> None:
        tel = self.cache / "telemetry.jsonl"
        rows = [
            {"ts_epoch": 1005.0, "session_id": "SES-1", "tool": "read", "mode": "extract", "status": "ok", "elapsed_s": 0.01, "net_tokens_saved": 1200, "weighted_tokens_saved": 1200, "native_baseline_tokens": 1500, "verified_count": 3, "flagged_count": 0},
            {"ts_epoch": 1010.0, "session_id": "SES-1", "tool": "review", "mode": "gpu", "status": "timeout", "elapsed_s": 45.0},
        ]
        tel.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        # Exact parity between cached and uncached + recent_failure boundary (<=300s vs >300s)
        direct = telemetry.summarize_goal_metrics(since_ts=1000.0, now=1200.0, session_ids={"SES-1"}, cache_dir=self.cache)
        cached_1, _ = telemetry.summarize_goal_metrics_cached(started_at=1000.0, last_reported_ts=0.0, now=1200.0, session_ids={"SES-1"}, cache_dir=self.cache)
        self.assertEqual(cached_1, direct)
        self.assertTrue(cached_1["recent_failure"])
        # Same file sig, later `now` (>300s after fail_ts=1010) flips recent_failure to False without re-reading file
        cached_2, _ = telemetry.summarize_goal_metrics_cached(started_at=1000.0, last_reported_ts=0.0, now=1400.0, session_ids={"SES-1"}, cache_dir=self.cache)
        self.assertFalse(cached_2["recent_failure"])

        # Appending a new telemetry row invalidates cache by mtime/size immediately
        with tel.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts_epoch": 1410.0, "session_id": "SES-1", "tool": "read", "status": "ok", "net_tokens_saved": 800, "weighted_tokens_saved": 800}) + "\n")
        cached_3, delta_3 = telemetry.summarize_goal_metrics_cached(started_at=1000.0, last_reported_ts=1200.0, now=1420.0, session_ids={"SES-1"}, cache_dir=self.cache)
        self.assertEqual(cached_3["net_tokens_saved"], 2000)
        assert delta_3 is not None
        self.assertEqual(delta_3["net_tokens_saved"], 800)

        # CachedBackendProfile TTL + profiles.json invalidation + concurrent atomic writes
        prof = ModelProfile(
            backend="llamacpp", api_url="http://127.0.0.1:8080/v1", state="ONLINE_READY",
            model_id="swift-qwen4-35b", context_length=131072, tier="L",
            is_thinking_model=True, pp_tok_s=1200.0, tg_tok_s=96.0, max_slots=2,
            allow_deep=True, effective_slots=2, vram_regime="full_vram",
        )
        telemetry.save_backend_probe_cache(cache_dir=self.cache, api_url=None, now=5000.0, prof=prof)
        hit = telemetry.load_backend_probe_cache(cache_dir=self.cache, api_url=None, now=5010.0)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual((hit.model_id, hit.tier, hit.max_slots), ("swift-qwen4-35b", "L", 2))
        # Expired TTL returns None
        self.assertIsNone(telemetry.load_backend_probe_cache(cache_dir=self.cache, api_url=None, now=5030.0))
        # Touching profiles.json invalidates immediately even within TTL
        (self.cache / "profiles.json").write_text('{"profiles":{}}\n', encoding="utf-8")
        self.assertIsNone(telemetry.load_backend_probe_cache(cache_dir=self.cache, api_url=None, now=5005.0))

        # 8 concurrent threads writing backend cache + hook state leave 0 corrupt JSON or .tmp files
        errs: list[Exception] = []

        def _worker(idx: int) -> None:
            try:
                for step in range(15):
                    telemetry.save_backend_probe_cache(cache_dir=self.cache, api_url=f"http://127.0.0.1:{8080 + (idx % 3)}/v1", now=6000.0 + step, prof=prof)
                    hook.evaluate_hook_event({"event": "SessionStart", "session_id": f"conc-{idx % 2}"}, now_override=6000.0 + step)
            except Exception as exc:  # pragma: no cover
                errs.append(exc)

        ths = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        self.assertEqual(errs, [])
        self.assertEqual(list(self.cache.rglob("*.tmp")), [])
        json.loads((self.cache / "hook_backend_cache.json").read_text(encoding="utf-8"))

    def test_consolidated_capabilities_mcp_and_cli_surface(self) -> None:
        # Capabilities owns unified 4 tools / <= 26 params & inline contract
        defs = capabilities.active_tool_definitions("L")
        self.assertEqual(len(defs), 4)
        self.assertEqual(sum(len((t["inputSchema"].get("properties") or {})) for t in defs), 26)
        self.assertEqual(mcp_stdio.get_tool_definitions("L"), defs)
        self.assertIn("apprentice_read", capabilities.build_inline_contract("L")["tools"])

        # Consolidated cli_headless owns batch & digest + __main__ dispatches cleanly
        self.assertTrue(callable(cli_headless.run_batch))
        self.assertTrue(callable(cli_headless.run_digest))
        dig = cli_headless.run_digest(task="find timeout", input_path="-", gpu_policy="off", stdin_text="INFO ok\nERROR timeout on socket\n")
        self.assertEqual(dig["status"], "ok")
        self.assertIn("timeout", dig["summary"])

        # Hook templates in plugin/ remain valid JSON invoking apprentice hook
        for tpl_name in ("hooks.json.template", "claude_hooks.json.template"):
            raw = (REPO_ROOT / "plugin" / tpl_name).read_text(encoding="utf-8")
            rendered = raw.replace("{{APPRENTICE_REPO_ROOT}}", "/repo").replace("{{PYTHON_BIN}}", "/usr/bin/python3")
            obj = json.loads(rendered)
            self.assertIn("-m apprentice hook", json.dumps(obj))

        # Top-level parser exposes all portable subcommands and NO hidden _shadow-critic
        parser = cli_main.build_parser()
        sub_choices = set()
        for action in parser._actions:
            if getattr(action, "choices", None):
                sub_choices.update(action.choices.keys())
        for expected in ("status", "calibrate", "compare-models", "read", "review", "draft", "batch", "digest", "hook", "mcp"):
            self.assertIn(expected, sub_choices)
        self.assertNotIn("_shadow-critic", sub_choices)


if __name__ == "__main__":
    unittest.main()
