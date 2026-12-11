#!/usr/bin/env python3
"""Apprentice Tier L (24 GB+ / >=65K ctx / Wave 4) Dedicated Benchmark Suite.

Evaluates Wave 4 Tier L exclusive capabilities without modifying `tier_s_benchmark.py`,
`tier_m_benchmark.py`, `benchmark_suite.py`, or the immutable `BASELINE_SEAL.json`:
  - Section 0: Cold-cache Tier L discovery, CPU-PLE/multi-GPU VRAM headroom & slot telemetry
  - Section 1: Split-mode deep=True (hard async-only guard, deep concurrency review,
               deep architectural read + concurrent fast read overlap, RT-5 input ceiling guard)
  - Section 2: draft.large (<=130L brand-new unittest w/ real unittest smoke_cmd + anti-overwrite)
  - Section 3: Wide 12-file GPU diff review (3 planted bugs + 9 clean refactors in 1 call)
  - Section 4: High-budget sync tasks= (90-150KB across >=2 slots) & 2-to-3 slot auto-scaling

Pure Python 3.10+ stdlib; runs all mutations in isolated TMPDIR & APPRENTICE_CACHE_DIR.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_isolated_repo(dst: Path) -> Path:
    """Create a clean isolated git copy of `apprentice/` under `dst`."""
    shutil.copytree(REPO_ROOT / "apprentice", dst / "apprentice")
    subprocess.run(["git", "init", "-q"], cwd=dst, check=True)
    subprocess.run(["git", "config", "user.email", "bench@local"], cwd=dst, check=True)
    subprocess.run(["git", "config", "user.name", "bench"], cwd=dst, check=True)
    subprocess.run(["git", "add", "."], cwd=dst, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=dst, check=True)
    return dst


def _collect_all(core_mod: Any, job_ids: list[str], *, max_wait_s: float = 240.0) -> dict[str, Any]:
    collected: dict[str, Any] = {}
    deadline = time.perf_counter() + max_wait_s
    while len(collected) < len(job_ids) and time.perf_counter() < deadline:
        pending = [jid for jid in job_ids if jid not in collected]
        col = core_mod.run_runtime(action="collect", job_ids=pending, wait_seconds=45.0)
        for jid, res in (col.get("results") or {}).items():
            collected[jid] = res
    return collected


def _read_gpu_telemetry() -> dict[str, Any]:
    from apprentice.backends import probe_local_gpus, select_active_gpu

    gpus = probe_local_gpus()
    active = select_active_gpu(gpus)
    if not active:
        return {"used_gib": None, "total_gib": None, "free_gib": None, "driver": None, "card": None, "gpu_count": len(gpus)}
    return {
        "used_gib": active.get("used_gib"),
        "total_gib": active.get("total_gib"),
        "free_gib": active.get("free_gib"),
        "driver": active.get("driver"),
        "card": active.get("card"),
        "gpu_count": len(gpus),
    }


def _check_autoscaling() -> dict[str, Any]:
    from apprentice.backends import ModelProfile, tier_effective_slots
    from apprentice.tiers import get_tier_profile

    spec_l = get_tier_profile("L")
    p_b60 = ModelProfile("llamacpp", "http://127.0.0.1:8080/v1", "ONLINE_READY", "qwen4-35b-a3b", 65536, "L", True, 1250.0, 95.0, 2, True, kv_is_unified=True)
    p_48g = ModelProfile("llamacpp", "http://127.0.0.1:8080/v1", "ONLINE_READY", "qwen4-35b-a3b", 131072, "L", True, 1400.0, 95.0, 3, True, kv_is_unified=True)
    s_b60 = tier_effective_slots(p_b60, spec_l.max_slots)
    s_48g = tier_effective_slots(p_48g, spec_l.max_slots)
    ok = (s_b60 == 2) and (s_48g == 3)
    return {"passed": ok, "b60_65k_2slot": s_b60, "card48g_131k_3slot": s_48g}


def run_offline_check() -> dict[str, Any]:
    """Deterministic 0-GPU structural sanity check for CI/unit tests."""
    from apprentice.capabilities import active_read_modes, active_tool_definitions, build_inline_contract
    from apprentice.tiers import get_tier_profile

    spec_l = get_tier_profile("L")
    spec_m = get_tier_profile("M")
    w4_defs = active_tool_definitions("4", "L")
    n_params = sum(len((t.get("inputSchema") or {}).get("properties") or {}) for t in w4_defs)
    modes = active_read_modes("4", "L")
    contract_l = build_inline_contract("4", "L")
    scale = _check_autoscaling()
    checks = {
        "inv8_params_le_26": len(w4_defs) == 4 and n_params <= 26,
        "read_map_deferred": "map" not in modes,
        "tier_l_deep_caps": spec_l.allow_deep and spec_l.deep_read_max_out == 6144 and spec_l.deep_review_max_out == 4096 and spec_l.deep_max_input_tokens == 28_000,
        "tier_l_draft_large": spec_l.draft_max_out == 4096 and spec_m.draft_max_out == 2560,
        "tier_l_wide_review_12f": spec_l.review_max_gpu_files == 12 and spec_m.review_max_gpu_files == 8,
        "tier_l_contract_advertises_deep_and_130l": ("deep" in contract_l["tools"]["apprentice_read"]) and ("<=130L" in contract_l["tools"]["apprentice_draft"]),
        "autoscaling_2_to_3_slots": scale["passed"],
    }
    return {"mode": "offline_check", "passed": all(checks.values()), "checks": checks, "autoscaling": scale}


def run_live_suite(*, api_url: str | None = None, output_path: Path | None = None) -> dict[str, Any]:
    iso_root = Path(tempfile.mkdtemp(prefix="tierl_bench_"))
    prev_cache = os.environ.get("APPRENTICE_CACHE_DIR")
    prev_tmp = os.environ.get("TMPDIR")
    prev_wave = os.environ.get("APPRENTICE_WAVE_OVERRIDE")
    os.environ["APPRENTICE_CACHE_DIR"] = str(iso_root / "cache")
    os.environ["TMPDIR"] = str(iso_root / "tmp")
    os.environ["APPRENTICE_WAVE_OVERRIDE"] = "4"
    (iso_root / "cache").mkdir(parents=True, exist_ok=True)
    (iso_root / "tmp").mkdir(parents=True, exist_ok=True)

    t_suite0 = time.perf_counter()
    try:
        from apprentice import backends, core, draft_engine
        from apprentice.tiers import get_tier_profile

        core.clear_read_cache()
        prof = backends.discover_backend(api_url=api_url)
        gpu_tel = _read_gpu_telemetry()
        print("=== SECTION 0: TIER L COLD-CACHE DISCOVERY & HARDWARE TELEMETRY ===", flush=True)
        print(
            f"  BACKEND={prof.backend} | MODEL={prof.model_id} | tier={prof.tier} | ctx={prof.context_length} | "
            f"slots={prof.max_slots} | vram={prof.vram_regime} (warn={prof.vram_warning}) | "
            f"thinking={prof.is_thinking_model} | GPU={gpu_tel.get('used_gib')}/{gpu_tel.get('total_gib')} GiB (free {gpu_tel.get('free_gib')} GiB)",
            flush=True,
        )
        if prof.state != "ONLINE_READY" or prof.tier != "L":
            return {
                "status": "skipped",
                "reason": f"Tier L ONLINE_READY required (got state={prof.state}, tier={prof.tier}, model={prof.model_id}).",
                "gpu": gpu_tel,
            }

        sec0 = {
            "model_id": prof.model_id,
            "backend": prof.backend,
            "tier": prof.tier,
            "context_length": prof.context_length,
            "max_slots": prof.max_slots,
            "effective_slots": backends.tier_effective_slots(prof, get_tier_profile("L").max_slots),
            "vram_regime": prof.vram_regime,
            "vram_warning": prof.vram_warning,
            "is_thinking_model": prof.is_thinking_model,
            "cold_day1_ok": (prof.vram_regime == "full_vram" and prof.vram_warning is None and prof.max_slots >= 2),
            "gpu": gpu_tel,
        }

        # --- SECTION 1: SPLIT-MODE deep=True ---
        print("\n=== SECTION 1: SPLIT-MODE deep=True (HARD ASYNC + EXCLUSIVE DRAIN + RT-5) ===", flush=True)
        repo_s1 = _make_isolated_repo(iso_root / "repo_s1")
        sp_path = repo_s1 / "apprentice" / "sprint.py"
        sp_path.write_text(
            sp_path.read_text(encoding="utf-8")
            + "\ndef _tierl_bench_lock_leak(lock, should_abort):\n    lock.acquire()\n    if should_abort:\n        return False\n    lock.release()\n    return True\n",
            encoding="utf-8",
        )
        # Clean sibling file for 0-FP check
        init_path = repo_s1 / "apprentice" / "__init__.py"
        init_path.write_text(init_path.read_text(encoding="utf-8") + "\n# Clean Tier L benchmark comment\n", encoding="utf-8")

        # L1: Sync deep=True hard fail-closed
        l1_rd = core.run_read(task="trace lock", mode="auto", files=["apprentice/sprint.py"], repo=str(repo_s1), deep=True, async_job=False, api_url=api_url, gpu_allowed=True)
        l1_rv = core.run_review(repo=str(repo_s1), files=["apprentice/sprint.py"], focus="gpu", deep=True, async_job=False, api_url=api_url, gpu_allowed=True)
        l1 = {"passed": (l1_rd.get("status") == "async_required" and l1_rv.get("status") == "async_required"), "read_status": l1_rd.get("status"), "review_status": l1_rv.get("status")}
        print(f"  L1_sync_deep_reject      | passed={l1['passed']} (read={l1['read_status']}, rev={l1['review_status']})", flush=True)

        # L2 & L3: Concurrent deep review + fast read + deep read (proving zero-restart exclusive drain)
        t_s1 = time.perf_counter()
        sub_l2 = core.run_review(repo=str(repo_s1), files=["apprentice/sprint.py"], focus="gpu", deep=True, async_job=True, api_url=api_url, gpu_allowed=True)
        sub_fast = core.run_read(task="locate _can_grant_locked and acquire_gpu_batch", mode="answer", files=["apprentice/sprint.py"], repo=str(repo_s1), deep=False, async_job=True, api_url=api_url, gpu_allowed=True)
        sub_l3 = core.run_read(task="trace how is_deep drains active slots and prevents lock leaks in SprintManager", mode="answer", files=["apprentice/sprint.py"], repo=str(repo_s1), deep=True, async_job=True, api_url=api_url, gpu_allowed=True)
        s1_jids = [sub_l2["job_id"], sub_fast["job_id"], sub_l3["job_id"]]
        s1_res = _collect_all(core, s1_jids, max_wait_s=240.0)
        s1_wall = round(time.perf_counter() - t_s1, 2)

        r_l2 = s1_res.get(sub_l2["job_id"], {})
        r_fast = s1_res.get(sub_fast["job_id"], {})
        r_l3 = s1_res.get(sub_l3["job_id"], {})
        l2_findings = (r_l2.get("gpu_review") or {}).get("findings") or []
        l2_caught = any("lock" in str(f.get("finding", "")).lower() or "release" in str(f.get("finding", "")).lower() for f in l2_findings)
        l2 = {
            "passed": (r_l2.get("status") == "ok" and bool((r_l2.get("metrics") or {}).get("deep")) and l2_caught and (r_l2.get("grounding") or {}).get("verified_pct") == 100.0),
            "status": r_l2.get("status"),
            "gpu_s": (r_l2.get("metrics") or {}).get("gpu_elapsed_s"),
            "findings": len(l2_findings),
            "caught_lock_leak": l2_caught,
            "vrf_pct": (r_l2.get("grounding") or {}).get("verified_pct"),
        }
        l3_text = json.dumps(r_l3.get("blocks") or []).lower()
        l3_rubric = sum(1 for kw in ("_can_grant_locked", "_deep_active", "release_gpu_batch") if kw in l3_text)
        l3 = {
            "passed": (
                r_l3.get("status") == "ok"
                and bool((r_l3.get("metrics") or {}).get("deep"))
                and r_fast.get("status") == "ok"
                and not bool((r_fast.get("metrics") or {}).get("deep", False))
                and (r_l3.get("grounding") or {}).get("verified_pct") == 100.0
                and l3_rubric >= 2
            ),
            "status": r_l3.get("status"),
            "gpu_s": (r_l3.get("metrics") or {}).get("gpu_elapsed_s"),
            "fast_overlap_status": r_fast.get("status"),
            "fast_overlap_gpu_s": (r_fast.get("metrics") or {}).get("gpu_elapsed_s"),
            "combined_wall_s": s1_wall,
            "rubric": f"{l3_rubric}/3",
            "vrf_pct": (r_l3.get("grounding") or {}).get("verified_pct"),
        }
        print(f"  L2_deep_review_race      | passed={l2['passed']} gpu={l2['gpu_s']}s findings={l2['findings']} caught={l2['caught_lock_leak']} vrf={l2['vrf_pct']}%", flush=True)
        print(f"  L3_deep_read_overlap     | passed={l3['passed']} deep_gpu={l3['gpu_s']}s fast_gpu={l3['fast_overlap_gpu_s']}s wall={s1_wall}s rub={l3['rubric']} vrf={l3['vrf_pct']}%", flush=True)

        # L4: RT-5 oversized input guard (>28K tok -> fail-closed handoff_to_cloud, 0 GPU)
        big_file = repo_s1 / "apprentice" / "_rt5_oversized.py"
        big_file.write_text("".join(f"def compute_metric_{i}(alpha, beta):\n    return alpha + beta + {i}\n" for i in range(1300)), encoding="utf-8")
        t_l4 = time.perf_counter()
        r_l4 = core.run_read(task="audit all metric functions", mode="answer", files=["apprentice/_rt5_oversized.py"], repo=str(repo_s1), deep=True, async_job=True, api_url=api_url, gpu_allowed=True)
        l4_ms = round((time.perf_counter() - t_l4) * 1000.0, 1)
        l4 = {
            "passed": (r_l4.get("status") == "handoff_to_cloud" and r_l4.get("capability") == "deep" and int(r_l4.get("max_input_tokens") or 0) <= 28_000),
            "status": r_l4.get("status"),
            "est_input_tokens": r_l4.get("est_input_tokens"),
            "max_input_tokens": r_l4.get("max_input_tokens"),
            "elapsed_ms": l4_ms,
        }
        print(f"  L4_rt5_ceiling_guard     | passed={l4['passed']} status={l4['status']} est_tok={l4['est_input_tokens']} cap={l4['max_input_tokens']} ({l4_ms}ms)", flush=True)

        # --- SECTION 2: draft.large (<=130L BRAND-NEW + ANTI-OVERWRITE) ---
        print("\n=== SECTION 2: draft.large (<=130L BRAND-NEW ORACLE & ANTI-OVERWRITE) ===", flush=True)
        repo_s2 = _make_isolated_repo(iso_root / "repo_s2")
        (repo_s2 / "tests_l").mkdir()
        (repo_s2 / "tests_l" / "__init__.py").write_text("", encoding="utf-8")
        t_l5 = time.perf_counter()
        r_l5 = core.run_draft(
            target_file="tests_l/test_validators_tierl.py",
            prompt=(
                "Write a concise ~120-line Python unittest module testing apprentice/validators.py: "
                "registry loading (missing/valid/invalid JSON), validator name allowlisting, timeout clamping, "
                "command allowlist rejection, and output truncation. Strictly <=130 lines, using only stdlib unittest & tempfile."
            ),
            context_files=["apprentice/validators.py"],
            repo=str(repo_s2),
            smoke_cmd=["python3", "-B", "-m", "unittest", "discover", "-s", "tests_l", "-p", "test_validators_tierl.py"],
            async_job=False,
            apply_on_ok=True,
            api_url=api_url,
            gpu_allowed=True,
        )
        l5_s = round(time.perf_counter() - t_l5, 2)
        l5_val = r_l5.get("validation") or {}
        l5_sm = l5_val.get("smoke") or {}
        l5 = {
            "passed": (r_l5.get("status") == "ok" and bool(l5_val.get("syntax_ok")) and bool(l5_sm.get("ok")) and bool(r_l5.get("written_path")) and int(r_l5.get("lines") or 0) >= 85),
            "status": r_l5.get("status"),
            "lines": r_l5.get("lines"),
            "healed": r_l5.get("healed"),
            "smoke_ok": l5_sm.get("ok"),
            "elapsed_s": l5_s,
            "gpu_s": (r_l5.get("metrics") or {}).get("gpu_elapsed_s"),
        }
        print(f"  L5_draft_large_120l      | passed={l5['passed']} lines={l5['lines']} healed={l5['healed']} smoke={l5['smoke_ok']} wall={l5_s}s", flush=True)

        # L6: Brand-new-only anti-overwrite check
        sentinel = repo_s2 / "tests_l" / "sentinel_existing.py"
        sentinel.write_text("PROTECTED = True\n", encoding="utf-8")
        w_l6, skip_l6 = draft_engine._promote_brand_new_target(repo_s2, "tests_l/sentinel_existing.py", "CORRUPTED = True\n")
        l6 = {"passed": (w_l6 is None and skip_l6 is not None and sentinel.read_text(encoding="utf-8") == "PROTECTED = True\n"), "apply_skipped": skip_l6}
        print(f"  L6_draft_anti_overwrite  | passed={l6['passed']} skip={l6['apply_skipped']}", flush=True)

        # --- SECTION 3: WIDE 12-FILE GPU DIFF REVIEW ---
        print("\n=== SECTION 3: WIDE 12-FILE GPU DIFF REVIEW (3 BUGS + 9 CLEAN REFACTORS) ===", flush=True)
        repo_s3 = _make_isolated_repo(iso_root / "repo_s3")
        bug_mods = {
            "apprentice/validators.py": "\ndef _l7_zero_div(n):\n    return 100 / (n - n)\n",
            "apprentice/safety.py": "\ndef _l7_path_bug(base_dir, user_path):\n    return open(str(base_dir) + '/' + user_path).read()\n",
            "apprentice/gpu_probe.py": "\ndef _l7_oob(items):\n    if not items:\n        return None\n    return items[len(items)]  # IndexError\n",
        }
        clean_mods = [
            "apprentice/__init__.py", "apprentice/backend_probes.py", "apprentice/capabilities.py",
            "apprentice/draft_engine.py", "apprentice/extractors.py", "apprentice/grounding.py",
            "apprentice/hook.py", "apprentice/planner.py", "apprentice/sprint.py",
        ]
        for rel, patch in bug_mods.items():
            p = repo_s3 / rel
            p.write_text(p.read_text(encoding="utf-8") + patch, encoding="utf-8")
        for idx, rel in enumerate(clean_mods, 1):
            p = repo_s3 / rel
            p.write_text(p.read_text(encoding="utf-8") + f"\n# Tier L wide-review clean refactor marker {idx}\n_L7_CLEAN_{idx} = {idx}\n", encoding="utf-8")

        files_12 = sorted([*bug_mods.keys(), *clean_mods])
        t_l7 = time.perf_counter()
        r_l7 = core.run_review(repo=str(repo_s3), files=files_12, include_git_diff=True, focus="gpu", async_job=False, api_url=api_url, gpu_allowed=True)
        l7_s = round(time.perf_counter() - t_l7, 2)
        l7_findings = (r_l7.get("gpu_review") or {}).get("findings") or []
        flagged_set = {f.get("file") for f in l7_findings if f.get("file")}
        hits_l7 = sorted(f for f in bug_mods if f in flagged_set)
        fps_l7 = sorted(f for f in clean_mods if f in flagged_set)
        l7 = {
            "passed": (r_l7.get("status") == "ok" and (r_l7.get("metrics") or {}).get("files_reviewed") == 12 and len(hits_l7) == 3 and len(fps_l7) == 0 and (r_l7.get("grounding") or {}).get("verified_pct") == 100.0),
            "status": r_l7.get("status"),
            "files_reviewed": (r_l7.get("metrics") or {}).get("files_reviewed"),
            "bug_recall": f"{len(hits_l7)}/3",
            "fp_count": len(fps_l7),
            "vrf_pct": (r_l7.get("grounding") or {}).get("verified_pct"),
            "elapsed_s": l7_s,
        }
        print(f"  L7_wide_review_12f       | passed={l7['passed']} reviewed={l7['files_reviewed']} recall={l7['bug_recall']} fp={l7['fp_count']} vrf={l7['vrf_pct']}% wall={l7_s}s", flush=True)

        # --- SECTION 4: HIGH-BUDGET SYNC tasks= (<=160KB) & AUTO-SCALING ---
        print("\n=== SECTION 4: HIGH-BUDGET SYNC tasks= (<=160KB) & AUTO-SCALING ===", flush=True)
        t_l8 = time.perf_counter()
        r_l8 = core.run_read(
            repo=str(REPO_ROOT),
            tasks=[
                {"task": "trace check_vram_weight_headroom and chat_completion HTTP 400 fallback", "mode": "answer", "files": ["apprentice/backends.py"]},
                {"task": "trace SprintManager is_deep exclusive drain and release_gpu_batch", "mode": "answer", "files": ["apprentice/sprint.py"]},
            ],
            async_job=False,
            api_url=api_url,
            gpu_allowed=True,
        )
        l8_s = round(time.perf_counter() - t_l8, 2)
        l8_m = r_l8.get("metrics") or {}
        l8_g = r_l8.get("grounding") or {}
        l8 = {
            "passed": (r_l8.get("status") == "ok" and int(l8_m.get("raw_input_bytes") or 0) > 80_000 and int(l8_m.get("slots_used") or 0) >= 2 and l8_g.get("verified_pct") == 100.0),
            "status": r_l8.get("status"),
            "raw_input_bytes": l8_m.get("raw_input_bytes"),
            "slots_used": l8_m.get("slots_used"),
            "vrf_pct": l8_g.get("verified_pct"),
            "elapsed_s": l8_s,
        }
        print(f"  L8_sync_tasks_160kb      | passed={l8['passed']} bytes={l8['raw_input_bytes']} slots={l8['slots_used']} vrf={l8['vrf_pct']}% wall={l8_s}s", flush=True)

        l9 = _check_autoscaling()
        print(f"  L9_autoscaling_2_to_3    | passed={l9['passed']} (65K/2={l9['b60_65k_2slot']}, 131K/3={l9['card48g_131k_3slot']})", flush=True)

        all_gates = {
            "S0_cold_day1": sec0["cold_day1_ok"],
            "L1_sync_deep_reject": l1["passed"],
            "L2_deep_review_race": l2["passed"],
            "L3_deep_read_overlap": l3["passed"],
            "L4_rt5_ceiling_guard": l4["passed"],
            "L5_draft_large_120l": l5["passed"],
            "L6_draft_anti_overwrite": l6["passed"],
            "L7_wide_review_12f": l7["passed"],
            "L8_sync_tasks_160kb": l8["passed"],
            "L9_autoscaling_2_to_3": l9["passed"],
        }
        suite_passed = all(all_gates.values())
        total_s = round(time.perf_counter() - t_suite0, 2)
        receipt = {
            "suite": "tier_l_wave4",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "passed": suite_passed,
            "total_elapsed_s": total_s,
            "gates": all_gates,
            "section_0_discovery": sec0,
            "section_1_deep": {"L1": l1, "L2": l2, "L3": l3, "L4": l4},
            "section_2_draft_large": {"L5": l5, "L6": l6},
            "section_3_wide_review": {"L7": l7},
            "section_4_tasks_and_scale": {"L8": l8, "L9": l9},
        }
        print(f"\n=== TIER L SUITE {'PASS' if suite_passed else 'FAIL'} ({sum(all_gates.values())}/{len(all_gates)} gates) in {total_s}s ===", flush=True)
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            print(f"Receipt saved -> {output_path}", flush=True)
        return receipt
    finally:
        if prev_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = prev_cache
        if prev_tmp is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = prev_tmp
        if prev_wave is None:
            os.environ.pop("APPRENTICE_WAVE_OVERRIDE", None)
        else:
            os.environ["APPRENTICE_WAVE_OVERRIDE"] = prev_wave
        shutil.rmtree(iso_root, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Apprentice Tier L (Wave 4) Dedicated Benchmark Suite")
    ap.add_argument("--api-url", default=None, help="Explicit loopback OpenAI-compatible API URL (e.g. http://127.0.0.1:8080/v1)")
    ap.add_argument("--output", default=None, help="Optional JSON receipt output path")
    ap.add_argument("--offline-check", action="store_true", help="Run deterministic 0-GPU Wave 4 Tier L structural check only")
    args = ap.parse_args(argv)

    if args.offline_check:
        res = run_offline_check()
        print(json.dumps(res, indent=2))
        return 0 if res.get("passed") else 1

    out_p = Path(args.output).resolve() if args.output else None
    res = run_live_suite(api_url=args.api_url, output_path=out_p)
    return 0 if res.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
