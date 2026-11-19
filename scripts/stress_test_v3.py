#!/usr/bin/env python3
"""Goal-aligned live stress-test & benchmark runner for Apprentice v3.0.

Runs 5 real workloads (T1 calibrate, T2 single read, T3 3-task parallel Agile
sprint, T4 isolated draft + smoke check, T5 fast STANDARD Second-Eyes review)
against whichever local model is currently loaded on loopback, using an
isolated temporary APPRENTICE_CACHE_DIR so production telemetry stays clean.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="apprentice_v3_stress_") as td:
        cache_dir = Path(td) / "cache"
        stage_dir = Path(td) / "stage"
        os.environ["APPRENTICE_CACHE_DIR"] = str(cache_dir)

        from apprentice.core import run_draft, run_read, run_review, run_runtime

        report: dict[str, object] = {"repo": str(REPO_ROOT)}
        t_all = time.perf_counter()

        # T1: Auto-discovery & 1-shot speed calibration
        st = run_runtime(action="status")
        report["t1_status"] = st
        if st.get("profile", {}).get("state") != "ONLINE_READY":
            print(json.dumps({"ok": False, "error": "Backend not ONLINE_READY", "report": report}, indent=2))
            return 2
        cal = run_runtime(action="calibrate")
        report["t1_calibrate"] = {"ok": cal.get("ok"), "elapsed_s": cal.get("elapsed_s"), "profile": cal.get("profile")}

        # T2: Single-file >= 4KB map ("Map Locally, Zoom Natively")
        r_single = run_read(
            task="List the top 4 functions in planner.py that enforce dynamic context ceilings and Tier S guardrails.",
            files=["apprentice/planner.py"],
            repo=str(REPO_ROOT),
            deep=False,
            async_job=False,
        )
        report["t2_single_read"] = {
            "status": r_single.get("status"),
            "grounding": r_single.get("grounding"),
            "metrics": r_single.get("metrics"),
            "items_count": len(r_single.get("items") or []),
            "flagged": [it for it in (r_single.get("items") or []) if not it.get("verified")],
        }

        # T3: 1-Turn Agile-Sprint Parallel Fan-Out (3 files concurrently)
        sprint_tasks = [
            {"task": "Extract loopback and CAD firewall rules.", "files": ["apprentice/safety.py"]},
            {"task": "Extract Tier S/M/L classification rules.", "files": ["apprentice/backends.py"]},
            {"task": "Extract deterministic quote-snap verification rules.", "files": ["apprentice/grounding.py"]},
        ]
        r_sprint = run_read(tasks=sprint_tasks, repo=str(REPO_ROOT), deep=False, async_job=False)
        report["t3_agile_sprint"] = {
            "status": r_sprint.get("status"),
            "sprint_count": r_sprint.get("sprint_count"),
            "parallel_slots": r_sprint.get("parallel_slots"),
            "elapsed_s": r_sprint.get("elapsed_s"),
            "per_task": [
                {"grounding": x.get("grounding"), "metrics": x.get("metrics")}
                for x in (r_sprint.get("results") or [])
            ],
        }

        # T4: Simple isolated script draft + smoke execution
        r_draft = run_draft(
            target_file="byte_budget_check.py",
            prompt=(
                "Write a pure-stdlib Python script with a function `check_cap(text: str, max_bytes: int) -> bool` "
                "that returns True iff UTF-8 byte length <= max_bytes, and a `--self-test` CLI flag that "
                "asserts 3 edge cases (ASCII, UTF-8 multibyte, exact boundary) and prints PASS."
            ),
            repo=str(REPO_ROOT),
            staging_dir=str(stage_dir),
            smoke_cmd=["--self-test"],
        )
        report["t4_draft_smoke"] = {
            "status": r_draft.get("status"),
            "healed": r_draft.get("healed"),
            "validation": r_draft.get("validation"),
            "metrics": r_draft.get("metrics"),
        }

        # T5: Fast STANDARD Second-Eyes review (async + collect)
        sub_rev = run_review(
            repo=str(REPO_ROOT),
            files=["apprentice/safety.py", "apprentice/hook.py"],
            include_git_diff=False,
            focus="Check for safety firewall bypasses or overly broad PreToolUse false-positives.",
            deep=False,
            async_job=True,
        )
        col_rev = run_runtime(action="collect", job_ids=[sub_rev["job_id"]], wait_seconds=90.0)
        rev_res = (col_rev.get("results") or {}).get(sub_rev["job_id"], {})
        report["t5_fast_review"] = {
            "status": rev_res.get("status"),
            "cpu_checks_ok": (rev_res.get("cpu_checks") or {}).get("ok"),
            "cpu_ms": (rev_res.get("cpu_checks") or {}).get("elapsed_ms"),
            "grounding": rev_res.get("grounding"),
            "metrics": rev_res.get("metrics"),
            "findings_count": len(rev_res.get("findings") or []),
            "flagged": [it for it in (rev_res.get("findings") or []) if not it.get("verified")],
        }

        final_st = run_runtime(action="status")
        report["final_goal_metrics"] = final_st.get("goal_metrics")
        report["final_ledger_line"] = final_st.get("ledger_line")
        report["total_wall_s"] = round(time.perf_counter() - t_all, 2)

        print(json.dumps({"ok": True, "report": report}, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
