"""Sub-Phase 3.3 Module-2 consolidation, acyclicity, and empirical dynamic-budget invariants."""
from __future__ import annotations

import ast
import os
import tempfile
import time
import unittest
from pathlib import Path

from apprentice import backends, capabilities, gpu_probe, planner, sprint, tiers

REPO_ROOT = Path(__file__).resolve().parent.parent
APPRENTICE_DIR = REPO_ROOT / "apprentice"

RETIRED_MODULE2_PATHS = (
    "_profile_schema.py",
    "backend_probes.py",
    "lifecycle.py",
    "runtime_engine.py",
    "tiers",
)

MODULE2_ALLOWED_DEPS: dict[str, set[str]] = {
    "gpu_probe": {"foundation"},
    "tiers": set(),
    "capabilities": {"tiers", "contracts", "mcp_schemas"},
    "backends": {"foundation", "safety", "_telemetry_core", "gpu_probe", "tiers", "hook_cache"},
    "planner": {"foundation", "safety", "git_diff", "tiers", "backends", "chunking", "extractors"},
    "sprint": {"foundation", "safety", "session_store", "_telemetry_core", "backends", "capabilities", "validators"},
}


def _internal_imports(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("apprentice."):
                    deps.add(alias.name.split(".")[1])
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                if node.module:
                    deps.add(node.module.split(".", 1)[0])
                else:
                    for alias in node.names:
                        deps.add(alias.name)
            elif node.module and node.module.startswith("apprentice."):
                deps.add(node.module.split(".")[1])
    return deps


def _mk_prof(
    tier: str, *, ctx: int, pp: float, tg: float, slots: int, bpt: float = 3.1, kv_unified: bool = True,
) -> backends.ModelProfile:
    return backends.ModelProfile(
        backend="llamacpp", api_url="http://127.0.0.1:8080/v1", state="ONLINE_READY",
        model_id=f"model-{tier.lower()}", context_length=ctx, tier=tier,
        is_thinking_model=(tier == "L"), pp_tok_s=pp, tg_tok_s=tg,
        max_slots=slots, allow_deep=(tier == "L"), effective_slots=slots,
        bytes_per_token=bpt, kv_is_unified=kv_unified,
    )


class TestModule2RuntimeConsolidation(unittest.TestCase):
    def test_retired_files_removed_and_strict_acyclic_dag(self) -> None:
        for rel in RETIRED_MODULE2_PATHS:
            self.assertFalse((APPRENTICE_DIR / rel).exists(), f"Retired Module-2 path still exists: {rel}")

        for mod_name, allowed in MODULE2_ALLOWED_DEPS.items():
            py_path = APPRENTICE_DIR / f"{mod_name}.py"
            self.assertTrue(py_path.is_file(), f"Missing consolidated Module-2 file: {mod_name}.py")
            actual = _internal_imports(py_path)
            self.assertTrue(
                actual.issubset(allowed),
                f"Module-2 DAG violation in {mod_name}.py: actual={sorted(actual)} allowed={sorted(allowed)}",
            )

        # Strict cycle check across the entire Layer-0 + Layer-1 + Layer-2 runtime DAG
        dag_mods = {
            "foundation", "session_store", "safety", "git_diff", "_telemetry_core", "hook_cache",
            "gpu_probe", "tiers", "contracts", "mcp_schemas", "capabilities",
            "backends", "validators", "chunking", "extractors", "planner", "sprint",
        }
        all_mods = {m: _internal_imports(APPRENTICE_DIR / f"{m}.py") for m in sorted(dag_mods)}
        visited: set[str] = set()
        visiting: set[str] = set()

        def _dfs(node: str) -> None:
            self.assertNotIn(node, visiting, f"Circular import detected involving {node}")
            if node in visited:
                return
            visiting.add(node)
            for dep in all_mods.get(node, set()):
                if dep in all_mods:
                    _dfs(dep)
            visiting.remove(node)
            visited.add(node)

        for mod in all_mods:
            _dfs(mod)

    def test_soft_target_1_dynamic_sync_tasks_eta_and_kv_gate(self) -> None:
        # Slow Tier S (pp=250, tg=20): 20 KB exceeds sync ETA (legacy static 80KB wrongly allowed it)
        p_s_slow = _mk_prof("S", ctx=12288, pp=250.0, tg=20.0, slots=1)
        v_s = planner.evaluate_sync_tasks_budget(p_s_slow, total_bytes=20_000, n_gpu_tasks=1, sync_turn_budget_s=90.0)
        self.assertFalse(v_s["allowed_sync"])
        self.assertGreater(v_s["pred_eta_s"], v_s["eta_limit_s"])

        # Mid Tier M (pp=900, tg=55, 32K): 80 KB exceeds budget; 40 KB passes
        p_m_mid = _mk_prof("M", ctx=32768, pp=900.0, tg=55.0, slots=2)
        self.assertFalse(planner.evaluate_sync_tasks_budget(p_m_mid, total_bytes=80_000, n_gpu_tasks=2)["allowed_sync"])
        self.assertTrue(planner.evaluate_sync_tasks_budget(p_m_mid, total_bytes=40_000, n_gpu_tasks=2)["allowed_sync"])

        # Fast Tier L (pp=1650, tg=90, 262K, bpt=3.1): 160 KB & 165 KB pass sync; 240 KB routes async
        p_l_fast = _mk_prof("L", ctx=262144, pp=1650.0, tg=90.0, slots=3, bpt=3.1)
        self.assertTrue(planner.evaluate_sync_tasks_budget(p_l_fast, total_bytes=160_000, n_gpu_tasks=2)["allowed_sync"])
        self.assertTrue(planner.evaluate_sync_tasks_budget(p_l_fast, total_bytes=165_000, n_gpu_tasks=3)["allowed_sync"])
        v_l_240 = planner.evaluate_sync_tasks_budget(p_l_fast, total_bytes=240_000, n_gpu_tasks=3)
        self.assertFalse(v_l_240["allowed_sync"])
        self.assertGreater(v_l_240["pred_eta_s"], v_l_240["eta_limit_s"])

    def test_soft_target_2_workload_aware_concurrency_and_kv_slot_scaling(self) -> None:
        p_l = _mk_prof("L", ctx=262144, pp=1650.0, tg=90.0, slots=3, kv_unified=True)
        # Never oversubscribes past max_slots=3 even with 4 chunks
        self.assertLessEqual(planner.recommended_concurrency_slots(p_l, [5000, 5000, 5000, 5000]), 3)
        # Decode-meaningful / small-medium workloads retain full 3 slots
        self.assertEqual(planner.recommended_concurrency_slots(p_l, [5000, 5000, 5000], est_out_tokens=300.0), 3)
        # Heavy prefill-bound short-decode unified-KV burst (>=3 items, avg >=12K tok, pf >=3x dec) serializes to 1
        self.assertEqual(planner.recommended_concurrency_slots(p_l, [16000, 16000, 16000, 16000], est_out_tokens=150.0), 1)
        # 2-task parallel fan-out preserves 2 slots
        self.assertEqual(planner.recommended_concurrency_slots(p_l, [16000, 16000], est_out_tokens=200.0), 2)

        # Unified-KV autoscaling invariant (65K/2s -> 2, 131K/3s -> 3)
        spec_l = tiers.get_tier_profile("L")
        p_65k = _mk_prof("L", ctx=65536, pp=1250.0, tg=95.0, slots=2)
        p_131k = _mk_prof("L", ctx=131072, pp=1400.0, tg=95.0, slots=3)
        self.assertEqual(backends.tier_effective_slots(p_65k, spec_l.max_slots), 2)
        self.assertEqual(backends.tier_effective_slots(p_131k, spec_l.max_slots), 3)

    def test_soft_target_3_dynamic_timeout_rails_and_600s_cooldown(self) -> None:
        p_l = _mk_prof("L", ctx=262144, pp=1700.0, tg=90.0, slots=3)
        p_s_slow = _mk_prof("S", ctx=12288, pp=200.0, tg=18.0, slots=1)

        # Light 4KB on fast Tier L cuts dead-socket hang cleanly vs legacy 55s
        to_light = planner.compute_call_timeout_s(p_l, in_tokens=1700, max_output_tokens=512, expected_out_tokens=120)
        self.assertGreaterEqual(to_light, 20.0)
        self.assertLessEqual(to_light, 26.0)

        # Slow Tier S 32KB gets full 90s sync / 180s async headroom (legacy 55s prematurely killed it)
        to_s_sync = planner.compute_call_timeout_s(p_s_slow, in_tokens=10300, max_output_tokens=512, expected_out_tokens=450, is_async=False)
        to_s_async = planner.compute_call_timeout_s(p_s_slow, in_tokens=10300, max_output_tokens=512, expected_out_tokens=450, is_async=True)
        self.assertEqual(to_s_sync, 90.0)
        self.assertEqual(to_s_async, 180.0)

        # Deep mode bounded in [60.0, 300.0]
        to_deep = planner.compute_call_timeout_s(p_l, in_tokens=8000, max_output_tokens=4096, is_async=True, deep=True)
        self.assertGreaterEqual(to_deep, 60.0)
        self.assertLessEqual(to_deep, 300.0)

        # Step-down & timeout_ceiling cooldown unified at STEPDOWN_COOLDOWN_S == 600.0
        self.assertEqual(backends.STEPDOWN_COOLDOWN_S, 600.0)
        now_t = 5000.0
        p_step = _mk_prof("L", ctx=131072, pp=1600.0, tg=90.0, slots=3)
        p_step.effective_slots = 2
        p_step.slot_stepdown_at = now_t - 590.0
        self.assertEqual(backends.get_effective_slots(p_step, now=now_t), 2)
        self.assertEqual(backends.get_effective_slots(p_step, now=now_t + 15.0), 3)

    def test_unified_sprint_execute_runtime_and_gpu_probe_exports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            old = os.environ.get("APPRENTICE_CACHE_DIR")
            os.environ["APPRENTICE_CACHE_DIR"] = td
            try:
                res_0g = sprint.execute_runtime(action="0gpu", session_id="SES-m2test")
                self.assertEqual(res_0g["status"], "ok")
                self.assertEqual(res_0g["tier"], "0-GPU")
                res_lc = sprint.execute_runtime(action="unload", user_confirmed=False)
                self.assertEqual(res_lc["status"], "confirmation_required")
            finally:
                if old is None:
                    os.environ.pop("APPRENTICE_CACHE_DIR", None)
                else:
                    os.environ["APPRENTICE_CACHE_DIR"] = old
        self.assertTrue(callable(gpu_probe.probe_local_gpus))
        self.assertTrue(callable(gpu_probe.select_active_gpu))
        self.assertIs(capabilities.check_allowed, tiers.check_allowed)
        self.assertIs(capabilities.TIER_PROFILES, tiers.TIER_PROFILES)


if __name__ == "__main__":
    unittest.main()
