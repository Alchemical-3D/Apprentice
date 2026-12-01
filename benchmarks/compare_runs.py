#!/usr/bin/env python3
"""Apprentice Immutable Baseline — Generalized Comparison, Regression Gate & Chart Renderer.

=============================================================================
IMMUTABLE BASELINE COMPONENT — DO NOT EDIT WITHOUT EXPRESS USER INSTRUCTIONS
=============================================================================
This file is SHA-256 sealed in `benchmarks/BASELINE_SEAL.json`. Do not modify
metrics, rubrics, polarity formulas, or thresholds without express approval
from the user for special circumstances.

Compares ANY two Apprentice benchmark JSON receipts:
  - Single-run regression: new run (candidate) vs last run or golden baseline
  - Head-to-head 2-model:  Model A (candidate) vs Model B (baseline)

Polarity convention (baseline = 100.0% Index / 0.0% flat delta):
  - Higher-is-better:  rel_perf_pct = ((cand - base) / abs(base)) * 100
  - Lower-is-better:   rel_perf_pct = ((base / cand) - 1.0) * 100  (speed / efficiency basis)
                       raw_delta_pct = ((cand - base) / abs(base)) * 100
  Positive (+) ALWAYS means Candidate outperforms Baseline.
  Negative (-) ALWAYS means Candidate underperforms Baseline.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

# Dark Engineering Telemetry Palette
PAL = {
    "bg": "#1E1E24",
    "card": "#282830",
    "card_alt": "#23232B",
    "recessed": "#141417",
    "border": "#3B3B47",
    "grid": "#2E2E3A",
    "text": "#F4F4F6",
    "muted": "#A1A1AA",
    "dim": "#71717A",
    "cand": "#FF3985",       # Candidate accent (Hot Pink)
    "cand_dark": "#5A1836",
    "base": "#38BDF8",       # Baseline accent (Electric Cyan)
    "base_dark": "#133C52",
    "pass": "#2ECC71",       # Better / Pass
    "pass_dark": "#14422B",
    "warn": "#FFB800",       # Caution / Reasoning Tax
    "warn_dark": "#4A370D",
    "fail": "#F43F5E",       # Regression / Worse
    "fail_dark": "#4B1424",
    "neutral": "#94A3B8",
}

FONT_SANS = "Inter, 'DejaVu Sans', 'Liberation Sans', sans-serif"
FONT_MONO = "'JetBrains Mono', 'DejaVu Sans Mono', 'Liberation Mono', monospace"


def esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def calc_rel(cand: float | None, base: float | None, higher_is_better: bool) -> dict[str, float | None]:
    """Compute raw % delta and polarity-normalized flat % relative performance vs baseline."""
    if cand is None or base is None:
        return {"raw_delta_pct": None, "rel_perf_pct": None, "index_pct": None}
    if base == 0 and cand == 0:
        return {"raw_delta_pct": 0.0, "rel_perf_pct": 0.0, "index_pct": 100.0}
    raw_delta = None if base == 0 else round(((cand - base) / abs(base)) * 100.0, 1)
    if higher_is_better:
        if base == 0:
            return {"raw_delta_pct": raw_delta, "rel_perf_pct": None, "index_pct": None}
        idx = round((cand / base) * 100.0, 1) if base > 0 else None
        rel_perf = round(((cand - base) / abs(base)) * 100.0, 1)
    else:
        if cand == 0:
            return {"raw_delta_pct": raw_delta, "rel_perf_pct": None, "index_pct": None}
        if base == 0:
            return {"raw_delta_pct": raw_delta, "rel_perf_pct": -100.0, "index_pct": 0.0}
        idx = round((base / cand) * 100.0, 1)
        rel_perf = round(((base / cand) - 1.0) * 100.0, 1)
    return {"raw_delta_pct": raw_delta, "rel_perf_pct": rel_perf, "index_pct": idx}


def fmt_pct(v: float | None, signed: bool = True) -> str:
    if v is None:
        return "N/A"
    if signed:
        sign = "+" if v > 0 else ("-" if v < 0 else "")
        return f"{sign}{abs(v):.1f}%"
    return f"{v:.1f}%"


def geomean(vals: list[float]) -> float:
    pos = [v for v in vals if v is not None and v > 0]
    if not pos:
        return 0.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def _quant_name(run: dict[str, Any]) -> str:
    meta = (run.get("calibration") or {}).get("model_meta") or {}
    q = meta.get("quantization")
    if isinstance(q, dict) and q.get("name"):
        return str(q["name"])
    if isinstance(q, str) and q:
        return q
    return "unknown"


def _params_str(run: dict[str, Any]) -> str:
    meta = (run.get("calibration") or {}).get("model_meta") or {}
    return str(meta.get("params_string") or "?")


def _auto_labels(cand: dict[str, Any], base: dict[str, Any], cand_label: str, base_label: str) -> tuple[str, str, str, str]:
    """Build crisp long & short display labels that auto-disambiguate quant or git HEAD."""
    cm = str((cand.get("calibration") or {}).get("model_id") or "candidate")
    bm = str((base.get("calibration") or {}).get("model_id") or "baseline")
    cq = _quant_name(cand)
    bq = _quant_name(base)
    ch = str(cand.get("git_head") or "HEAD")
    bh = str(base.get("git_head") or "BASE")

    if cand_label:
        c_long = cand_label
    elif cm != bm:
        c_long = f"{cm} ({cq})" if cq != "unknown" else cm
    elif cq != bq:
        c_long = f"{cm} ({cq})"
    elif ch != bh:
        c_long = f"{cm} @ {ch}"
    else:
        c_long = f"{cm} (candidate)"

    if base_label:
        b_long = base_label
    elif cm != bm:
        b_long = f"{bm} ({bq})" if bq != "unknown" else bm
    elif cq != bq:
        b_long = f"{bm} ({bq})"
    elif ch != bh:
        b_long = f"{bm} @ {bh}"
    else:
        b_long = f"{bm} (baseline)"

    # Compact short names for tight bar labels (<= 14 chars), preserving differing suffix/quant
    def _short(full: str, other: str, model: str, quant: str, head: str, fallback: str) -> str:
        if len(full) <= 14:
            return full
        # Extract parenthetical disambiguator if both labels share a prefix, e.g. "Gemma 4 26B (UD-IQ3_S)"
        if "(" in full and full.endswith(")"):
            inner = full.rsplit("(", 1)[1][:-1].strip()
            if inner and (other.rsplit("(", 1)[1][:-1].strip() if "(" in other and other.endswith(")") else other) != inner:
                return inner[:14]
        if cm != bm:
            return model.split("/")[-1][:14]
        if cq != bq:
            return quant[:14]
        if ch != bh:
            return f"@{head}"[:14]
        # Strip shared prefix between full and other
        pref = 0
        while pref < min(len(full), len(other)) and full[pref] == other[pref]:
            pref += 1
        tail = full[pref:].strip(" ()-_@:")
        return (tail or fallback)[:14]

    c_short = _short(c_long, b_long, cm, cq, ch, "candidate")
    b_short = _short(b_long, c_long, bm, bq, bh, "baseline")
    return c_long, b_long, c_short, b_short


def _find_read_key(sec1: dict[str, Any], prefix: str) -> str:
    if prefix in sec1:
        return prefix
    for k in sec1:
        if k.startswith(prefix):
            return k
    raise KeyError(f"Missing Section 1 workload matching prefix {prefix!r}")


def collect_total_calls_and_truncs(data: dict[str, Any]) -> dict[str, Any]:
    """Aggregate instrumented LLM calls, tokens, reasoning tokens, and truncations across all 4 sections."""
    total_calls = 0
    total_truncs = 0
    total_prompt = 0
    total_comp = 0
    total_reas = 0

    for k, v in (data.get("section1_reads") or {}).items():
        gm = v.get("gpu_m") or {}
        for t in gm.get("trials") or []:
            total_calls += int(t.get("llm_calls") or (4 if k.startswith("OV07") else 1))
            total_truncs += int(t.get("truncations") or 0)
            total_prompt += int(t.get("prompt_tokens") or 0)
            total_comp += int(t.get("completion_tokens") or 0)
            total_reas += int(t.get("reasoning_tokens") or 0)

    s2 = data.get("section2_reviews") or {}
    for t in (s2.get("OV11_review_12files") or {}).get("trials") or []:
        total_truncs += int(t.get("truncations") or 0)
        total_prompt += int(t.get("prompt_tokens") or 0)
        total_comp += int(t.get("completion_tokens") or 0)
        total_reas += int(t.get("reasoning_tokens") or 0)
        total_calls += int(t.get("llm_calls") or 8)
    for t in (s2.get("REV_REAL_28kb_4files") or {}).get("trials") or []:
        total_truncs += int(t.get("truncations") or 0)
        total_prompt += int(t.get("prompt_tokens") or 0)
        total_comp += int(t.get("completion_tokens") or 0)
        total_reas += int(t.get("reasoning_tokens") or 0)
        total_calls += int(t.get("llm_calls") or 4)
    for single_k in ("OV12_170KBdoc_1KBbug", "EXT02_mega_720kb", "EXT02_500docs_review"):
        sv = s2.get(single_k) or {}
        total_truncs += int(sv.get("truncations") or 0)
        total_comp += int(sv.get("completion_tokens") or 0)
        total_reas += int(sv.get("reasoning_tokens") or 0)
        total_calls += int(sv.get("llm_calls") or 1)

    s3 = data.get("section3_scaling") or {}
    iso1 = s3.get("ISO01_tasks_4gpu_scaling") or {}
    total_truncs += int(iso1.get("truncations_2slot") or 0)
    total_comp += int(iso1.get("completion_tokens_2slot") or 0)
    total_reas += int(iso1.get("reasoning_tokens_2slot") or 0)
    total_calls += int(iso1.get("llm_calls_2slot") or 4)
    iso2 = s3.get("ISO02_multifile_3arm_ablation") or {}
    for arm in ("A_pfOFF_1slot", "B_pfON_1slot", "C_pfON_2slot"):
        av = iso2.get(arm) or {}
        total_prompt += int(av.get("prompt_tokens") or 0)
        total_comp += int(av.get("completion_tokens") or 0)
        total_reas += int(av.get("reasoning_tokens") or 0)
        total_calls += int(av.get("llm_calls") or 1)

    s4 = data.get("section4_drafts") or {}
    for dk in ("DR01_unittest_smoke", "DR02_cli_selftest", "DR03_json_fixture"):
        for t in (s4.get(dk) or {}).get("trials") or []:
            total_calls += int(t.get("llm_calls") or 0)
            total_truncs += int(t.get("truncations") or 0)
            total_prompt += int(t.get("prompt_tokens") or 0)
            total_comp += int(t.get("completion_tokens") or 0)
            total_reas += int(t.get("reasoning_tokens") or 0)

    reas_share = round(100.0 * total_reas / total_comp, 1) if total_comp > 0 else 0.0
    usable_share = round(100.0 - reas_share, 1)
    trunc_free_pct = round(100.0 * max(0, total_calls - total_truncs) / total_calls, 1) if total_calls > 0 else 100.0
    return {
        "total_calls": total_calls,
        "truncations_total": total_truncs,
        "trunc_free_pct": trunc_free_pct,
        "completion_tokens_total": total_comp,
        "reasoning_tokens_total": total_reas,
        "content_tokens_total": max(0, total_comp - total_reas),
        "reasoning_share_pct": reas_share,
        "usable_output_share_pct": usable_share,
    }


def analyze(
    cand: dict[str, Any],
    base: dict[str, Any],
    *,
    cand_label: str = "",
    base_label: str = "",
) -> dict[str, Any]:
    for role, rec in (("candidate", cand), ("baseline", base)):
        for sec in ("section2_reviews", "section3_scaling", "section4_drafts"):
            if (rec.get(sec) or {}).get("skipped"):
                tier = (rec.get("calibration") or {}).get("tier") or "unknown"
                raise ValueError(
                    f"Full 26-vector comparison requires two complete Tier M/L (>=2 slot) receipts; "
                    f"{role} receipt (tier={tier}) skipped {sec} ({rec[sec].get('reason')})."
                )
    c_cand = cand["calibration"]
    c_base = base["calibration"]
    c_long, b_long, c_short, b_short = _auto_labels(cand, base, cand_label, base_label)

    agg_cand = collect_total_calls_and_truncs(cand)
    agg_base = collect_total_calls_and_truncs(base)

    v_cand = c_cand.get("vram") or {}
    v_base = c_base.get("vram") or {}

    sec0 = {
        "pp_tok_s": {
            "label": "Prefill Throughput (tok/s)", "unit": "tok/s",
            "candidate": c_cand["pp_tok_s"], "baseline": c_base["pp_tok_s"],
            "higher_is_better": True, **calc_rel(c_cand["pp_tok_s"], c_base["pp_tok_s"], True),
        },
        "tg_tok_s": {
            "label": "Decode Throughput (tok/s)", "unit": "tok/s",
            "candidate": c_cand["tg_tok_s"], "baseline": c_base["tg_tok_s"],
            "higher_is_better": True, **calc_rel(c_cand["tg_tok_s"], c_base["tg_tok_s"], True),
        },
        "vram_used_gib": {
            "label": "VRAM Footprint (GiB)", "unit": "GiB",
            "candidate": v_cand.get("used_gib"), "baseline": v_base.get("used_gib"),
            "higher_is_better": False, **calc_rel(v_cand.get("used_gib"), v_base.get("used_gib"), False),
        },
        "vram_free_gib": {
            "label": "VRAM Free Headroom (GiB)", "unit": "GiB",
            "candidate": v_cand.get("free_gib"), "baseline": v_base.get("free_gib"),
            "higher_is_better": True, **calc_rel(v_cand.get("free_gib"), v_base.get("free_gib"), True),
        },
        "calibrate_wall_s": {
            "label": "Calibration Probe Wall (s)", "unit": "s",
            "candidate": c_cand["calibrate_wall_s"], "baseline": c_base["calibrate_wall_s"],
            "higher_is_better": False, **calc_rel(c_cand["calibrate_wall_s"], c_base["calibrate_wall_s"], False),
        },
        "total_suite_s": {
            "label": "Full Suite Wall Time (s)", "unit": "s",
            "candidate": cand["elapsed_total_s"], "baseline": base["elapsed_total_s"],
            "higher_is_better": False, **calc_rel(cand["elapsed_total_s"], base["elapsed_total_s"], False),
        },
    }

    # Section 1: Grounded Reads (10 canonical workloads)
    read_specs = [
        ("OV01_exact_symbols", "OV01 Exact Symbols"),
        ("OV02_", "OV02 Hardware Tables"),
        ("OV03_conceptual_code", "OV03 Conceptual Code"),
        ("OV03b_zero_keyword", "OV03b Zero-Keyword"),
        ("OV04_conceptual_prose", "OV04 Conceptual Prose"),
        ("OV07_tasks_2slot", "OV07 4-Task Parallel"),
        ("OV09_diff_shrunk_file", "OV09 Small Diff"),
        ("OV10a_diff_15kb", "OV10a 15 KB Diff"),
        ("OV10b_diff_80kb", "OV10b 80 KB Diff"),
        ("EXT04_158kb_distant_diff", "EXT04 158 KB Distant"),
    ]
    reads: list[dict[str, Any]] = []
    for prefix, short in read_specs:
        kc = _find_read_key(cand["section1_reads"], prefix)
        kb = _find_read_key(base["section1_reads"], prefix)
        rc = cand["section1_reads"][kc]["gpu_m"]
        rb = base["section1_reads"][kb]["gpu_m"]
        raw_b = cand["section1_reads"][kc]["raw_bytes"]
        c_tr = rc.get("trials") or []
        b_tr = rb.get("trials") or []
        c_rub_mean = round(100.0 * sum(t["rubric_hits"] for t in c_tr) / max(1, rc["rubric_total"] * len(c_tr)), 1)
        b_rub_mean = round(100.0 * sum(t["rubric_hits"] for t in b_tr) / max(1, rb["rubric_total"] * len(b_tr)), 1)
        c_vrf_vals = [t["vrf_pct"] for t in c_tr if t.get("vrf_pct") is not None]
        b_vrf_vals = [t["vrf_pct"] for t in b_tr if t.get("vrf_pct") is not None]
        c_vrf = round(statistics.median(c_vrf_vals), 1) if c_vrf_vals else 0.0
        b_vrf = round(statistics.median(b_vrf_vals), 1) if b_vrf_vals else 0.0
        row: dict[str, Any] = {
            "key": kc if not prefix.endswith("_") else "OV02_hardware_tables",
            "short": short,
            "raw_bytes": raw_b,
            "wall_ms_cand": rc["wall_ms"]["med"],
            "wall_ms_base": rb["wall_ms"]["med"],
            "wall_rel": calc_rel(rc["wall_ms"]["med"], rb["wall_ms"]["med"], False),
            "wire_cand": rc["slim_wire_bytes"]["med"],
            "wire_base": rb["slim_wire_bytes"]["med"],
            "wire_rel": calc_rel(rc["slim_wire_bytes"]["med"], rb["slim_wire_bytes"]["med"], False),
            "save_cand": rc["true_slim_save_med"],
            "save_base": rb["true_slim_save_med"],
            "save_rel": calc_rel(rc["true_slim_save_med"], rb["true_slim_save_med"], True),
            "rubric_cand_pct": c_rub_mean,
            "rubric_base_pct": b_rub_mean,
            "rubric_cand_str": ",".join(rc["rubrics"]),
            "rubric_base_str": ",".join(rb["rubrics"]),
            "rubric_rel": calc_rel(c_rub_mean, b_rub_mean, True),
            "vrf_cand": c_vrf,
            "vrf_base": b_vrf,
            "vrf_rel": calc_rel(c_vrf, b_vrf, True),
            "comp_tok_cand": rc["completion_tokens_med"],
            "comp_tok_base": rb["completion_tokens_med"],
            "reas_tok_cand": rc["reasoning_tokens_med"],
            "reas_tok_base": rb["reasoning_tokens_med"],
            "reas_share_cand": rc["reasoning_share_med"],
            "reas_share_base": rb["reasoning_share_med"],
            "trunc_cand": rc["truncations_total"],
            "trunc_base": rb["truncations_total"],
        }
        if prefix == "OV07_tasks_2slot":
            row["parallel_speedup_cand"] = rc["speedup_med"]
            row["parallel_speedup_base"] = rb["speedup_med"]
            row["parallel_speedup_rel"] = calc_rel(rc["speedup_med"], rb["speedup_med"], True)
        reads.append(row)

    read_wall_gm_cand = round(geomean([r["wall_ms_cand"] for r in reads]), 1)
    read_wall_gm_base = round(geomean([r["wall_ms_base"] for r in reads]), 1)
    read_rubric_avg_cand = round(sum(r["rubric_cand_pct"] for r in reads) / len(reads), 1)
    read_rubric_avg_base = round(sum(r["rubric_base_pct"] for r in reads) / len(reads), 1)
    conceptual_keys = {"OV03_conceptual_code", "OV03b_zero_keyword", "OV04_conceptual_prose"}
    conc_cand = round(sum(r["rubric_cand_pct"] for r in reads if r["key"] in conceptual_keys) / 3.0, 1)
    conc_base = round(sum(r["rubric_base_pct"] for r in reads if r["key"] in conceptual_keys) / 3.0, 1)
    read_vrf_avg_cand = round(sum(r["vrf_cand"] for r in reads) / len(reads), 1)
    read_vrf_avg_base = round(sum(r["vrf_base"] for r in reads) / len(reads), 1)
    read_save_avg_cand = round(sum(r["save_cand"] for r in reads if r["save_cand"] is not None) / len(reads), 1)
    read_save_avg_base = round(sum(r["save_base"] for r in reads if r["save_base"] is not None) / len(reads), 1)
    read_wire_gm_cand = round(geomean([r["wire_cand"] for r in reads]), 1)
    read_wire_gm_base = round(geomean([r["wire_base"] for r in reads]), 1)
    valid_reads = [r for r in reads if r["key"] not in conceptual_keys]
    valid_wire_gm_cand = round(geomean([r["wire_cand"] for r in valid_reads]), 1)
    valid_wire_gm_base = round(geomean([r["wire_base"] for r in valid_reads]), 1)
    valid_gt1k = [r for r in valid_reads if r["raw_bytes"] > 1024]
    valid_save_avg_cand = round(sum(r["save_cand"] for r in valid_gt1k) / max(1, len(valid_gt1k)), 1)
    valid_save_avg_base = round(sum(r["save_base"] for r in valid_gt1k) / max(1, len(valid_gt1k)), 1)
    read_trunc_cand = sum(r["trunc_cand"] for r in reads)
    read_trunc_base = sum(r["trunc_base"] for r in reads)

    # Section 2: Reviews
    s2c = cand["section2_reviews"]
    s2b = base["section2_reviews"]
    ov11c, ov11b = s2c["OV11_review_12files"], s2b["OV11_review_12files"]
    revrc, revrb = s2c["REV_REAL_28kb_4files"], s2b["REV_REAL_28kb_4files"]

    ov11_n_c = max(1, len(ov11c["trials"]) * 5)
    ov11_n_b = max(1, len(ov11b["trials"]) * 5)
    ov11_bug_mean_c = round(100.0 * sum(t["bug_hits_n"] for t in ov11c["trials"]) / ov11_n_c, 1)
    ov11_bug_mean_b = round(100.0 * sum(t["bug_hits_n"] for t in ov11b["trials"]) / ov11_n_b, 1)
    ov11_fp_mean_c = round(100.0 * sum(t["clean_fp_n"] for t in ov11c["trials"]) / ov11_n_c, 1)
    ov11_fp_mean_b = round(100.0 * sum(t["clean_fp_n"] for t in ov11b["trials"]) / ov11_n_b, 1)

    revr_n_c = max(1, len(revrc["trials"]) * 2)
    revr_n_b = max(1, len(revrb["trials"]) * 2)
    revr_bug_mean_c = round(100.0 * sum(t["bugs_n"] for t in revrc["trials"]) / revr_n_c, 1)
    revr_bug_mean_b = round(100.0 * sum(t["bugs_n"] for t in revrb["trials"]) / revr_n_b, 1)
    revr_fp_mean_c = round(100.0 * sum(t["fp_n"] for t in revrc["trials"]) / revr_n_c, 1)
    revr_fp_mean_b = round(100.0 * sum(t["fp_n"] for t in revrb["trials"]) / revr_n_b, 1)

    rev_bug_comb_c = round((ov11_bug_mean_c + revr_bug_mean_c) / 2.0, 1)
    rev_bug_comb_b = round((ov11_bug_mean_b + revr_bug_mean_b) / 2.0, 1)
    rev_spec_c = round(100.0 - (ov11_fp_mean_c + revr_fp_mean_c) / 2.0, 1)
    rev_spec_b = round(100.0 - (ov11_fp_mean_b + revr_fp_mean_b) / 2.0, 1)

    reviews = {
        "OV11_rv8_wall_ms": {"candidate": ov11c["rv8_wall_ms"]["med"], "baseline": ov11b["rv8_wall_ms"]["med"], **calc_rel(ov11c["rv8_wall_ms"]["med"], ov11b["rv8_wall_ms"]["med"], False)},
        "OV11_total12_wall_ms": {"candidate": ov11c["total_12file_wall_ms"]["med"], "baseline": ov11b["total_12file_wall_ms"]["med"], **calc_rel(ov11c["total_12file_wall_ms"]["med"], ov11b["total_12file_wall_ms"]["med"], False)},
        "OV11_rv8_wire_bytes": {"candidate": ov11c["rv8_slim_wire_med"], "baseline": ov11b["rv8_slim_wire_med"], **calc_rel(ov11c["rv8_slim_wire_med"], ov11b["rv8_slim_wire_med"], False)},
        "OV11_bug_recall_mean_pct": {"candidate": ov11_bug_mean_c, "baseline": ov11_bug_mean_b, "cand_trials": ov11c["bug_recalls"], "base_trials": ov11b["bug_recalls"], **calc_rel(ov11_bug_mean_c, ov11_bug_mean_b, True)},
        "OV11_clean_spec_pct": {"candidate": round(100.0 - ov11_fp_mean_c, 1), "baseline": round(100.0 - ov11_fp_mean_b, 1), "cand_fp": ov11c["clean_fps"], "base_fp": ov11b["clean_fps"], **calc_rel(100.0 - ov11_fp_mean_c, 100.0 - ov11_fp_mean_b, True)},
        "OV11_reas_share_pct": {"candidate": ov11c["reasoning_share_med"], "baseline": ov11b["reasoning_share_med"], "cand_trunc": ov11c["truncations_total"], "base_trunc": ov11b["truncations_total"], "cand_comp": ov11c.get("completion_tokens_med", 0), "base_comp": ov11b.get("completion_tokens_med", 0)},
        "REV_REAL_wall_ms": {"candidate": revrc["wall_ms"]["med"], "baseline": revrb["wall_ms"]["med"], **calc_rel(revrc["wall_ms"]["med"], revrb["wall_ms"]["med"], False)},
        "REV_REAL_wire_bytes": {"candidate": revrc["slim_wire_bytes"]["med"], "baseline": revrb["slim_wire_bytes"]["med"], **calc_rel(revrc["slim_wire_bytes"]["med"], revrb["slim_wire_bytes"]["med"], False)},
        "REV_REAL_save_pct": {"candidate": revrc["true_slim_save_med"], "baseline": revrb["true_slim_save_med"], **calc_rel(revrc["true_slim_save_med"], revrb["true_slim_save_med"], True)},
        "REV_REAL_bug_recall_mean_pct": {"candidate": revr_bug_mean_c, "baseline": revr_bug_mean_b, "cand_trials": revrc["bugs_caught"], "base_trials": revrb["bugs_caught"], **calc_rel(revr_bug_mean_c, revr_bug_mean_b, True)},
        "REV_REAL_reas_share_pct": {"candidate": revrc["reasoning_share_med"], "baseline": revrb["reasoning_share_med"], "cand_trunc": revrc["truncations_total"], "base_trunc": revrb["truncations_total"], "cand_comp": revrc.get("completion_tokens_med", 0), "base_comp": revrb.get("completion_tokens_med", 0)},
        "OV12_wall_ms": {"candidate": s2c["OV12_170KBdoc_1KBbug"]["wall_ms"], "baseline": s2b["OV12_170KBdoc_1KBbug"]["wall_ms"], "cand_findings": s2c["OV12_170KBdoc_1KBbug"]["findings"], "base_findings": s2b["OV12_170KBdoc_1KBbug"]["findings"], **calc_rel(s2c["OV12_170KBdoc_1KBbug"]["wall_ms"], s2b["OV12_170KBdoc_1KBbug"]["wall_ms"], False)},
        "EXT02_mega_wall_ms": {"candidate": s2c["EXT02_mega_720kb"]["wall_ms"], "baseline": s2b["EXT02_mega_720kb"]["wall_ms"], "cand_bugs": s2c["EXT02_mega_720kb"]["bugs_caught"], "base_bugs": s2b["EXT02_mega_720kb"]["bugs_caught"], **calc_rel(s2c["EXT02_mega_720kb"]["wall_ms"], s2b["EXT02_mega_720kb"]["wall_ms"], False)},
        "EXT02_500docs_wall_ms": {"candidate": s2c["EXT02_500docs_review"]["wall_ms"], "baseline": s2b["EXT02_500docs_review"]["wall_ms"], "cand_findings": s2c["EXT02_500docs_review"]["findings"], "base_findings": s2b["EXT02_500docs_review"]["findings"], **calc_rel(s2c["EXT02_500docs_review"]["wall_ms"], s2b["EXT02_500docs_review"]["wall_ms"], False)},
        "ISO04_inj_wall_ms": {"candidate": s2c["ISO04_prompt_injection"]["wall_ms"], "baseline": s2b["ISO04_prompt_injection"]["wall_ms"], "cand_ok": s2c["ISO04_prompt_injection"]["bug_still_caught"], "base_ok": s2b["ISO04_prompt_injection"]["bug_still_caught"], **calc_rel(s2c["ISO04_prompt_injection"]["wall_ms"], s2b["ISO04_prompt_injection"]["wall_ms"], False)},
        "combined_bug_recall_pct": {"candidate": rev_bug_comb_c, "baseline": rev_bug_comb_b, **calc_rel(rev_bug_comb_c, rev_bug_comb_b, True)},
        "combined_clean_spec_pct": {"candidate": rev_spec_c, "baseline": rev_spec_b, **calc_rel(rev_spec_c, rev_spec_b, True)},
    }

    # Section 3: Scaling & Contention
    s3c = cand["section3_scaling"]
    s3b = base["section3_scaling"]
    ov07_c = cand["section1_reads"]["OV07_tasks_2slot"]["gpu_m"]["speedup_med"]
    ov07_b = base["section1_reads"]["OV07_tasks_2slot"]["gpu_m"]["speedup_med"]
    scaling = {
        "OV07_speedup": {"candidate": ov07_c, "baseline": ov07_b, **calc_rel(ov07_c, ov07_b, True)},
        "ISO01_1slot_s": {"candidate": s3c["ISO01_tasks_4gpu_scaling"]["wall_1slot_s"], "baseline": s3b["ISO01_tasks_4gpu_scaling"]["wall_1slot_s"], **calc_rel(s3c["ISO01_tasks_4gpu_scaling"]["wall_1slot_s"], s3b["ISO01_tasks_4gpu_scaling"]["wall_1slot_s"], False)},
        "ISO01_2slot_s": {"candidate": s3c["ISO01_tasks_4gpu_scaling"]["wall_2slot_s"], "baseline": s3b["ISO01_tasks_4gpu_scaling"]["wall_2slot_s"], **calc_rel(s3c["ISO01_tasks_4gpu_scaling"]["wall_2slot_s"], s3b["ISO01_tasks_4gpu_scaling"]["wall_2slot_s"], False)},
        "ISO01_speedup": {"candidate": s3c["ISO01_tasks_4gpu_scaling"]["speedup_2slot"], "baseline": s3b["ISO01_tasks_4gpu_scaling"]["speedup_2slot"], "cand_ok": s3c["ISO01_tasks_4gpu_scaling"]["ok_count_2slot"], "base_ok": s3b["ISO01_tasks_4gpu_scaling"]["ok_count_2slot"], **calc_rel(s3c["ISO01_tasks_4gpu_scaling"]["speedup_2slot"], s3b["ISO01_tasks_4gpu_scaling"]["speedup_2slot"], True)},
        "ISO02_armA_s": {"candidate": s3c["ISO02_multifile_3arm_ablation"]["A_pfOFF_1slot"]["wall_s"], "baseline": s3b["ISO02_multifile_3arm_ablation"]["A_pfOFF_1slot"]["wall_s"], **calc_rel(s3c["ISO02_multifile_3arm_ablation"]["A_pfOFF_1slot"]["wall_s"], s3b["ISO02_multifile_3arm_ablation"]["A_pfOFF_1slot"]["wall_s"], False)},
        "ISO02_armC_s": {"candidate": s3c["ISO02_multifile_3arm_ablation"]["C_pfON_2slot"]["wall_s"], "baseline": s3b["ISO02_multifile_3arm_ablation"]["C_pfON_2slot"]["wall_s"], **calc_rel(s3c["ISO02_multifile_3arm_ablation"]["C_pfON_2slot"]["wall_s"], s3b["ISO02_multifile_3arm_ablation"]["C_pfON_2slot"]["wall_s"], False)},
        "ISO02_speedup": {"candidate": s3c["ISO02_multifile_3arm_ablation"]["speedup_C_vs_A"], "baseline": s3b["ISO02_multifile_3arm_ablation"]["speedup_C_vs_A"], **calc_rel(s3c["ISO02_multifile_3arm_ablation"]["speedup_C_vs_A"], s3b["ISO02_multifile_3arm_ablation"]["speedup_C_vs_A"], True)},
        "ISO04_1slot_s": {"candidate": s3c["ISO04_review_8file_scaling"]["wall_1slot_s"], "baseline": s3b["ISO04_review_8file_scaling"]["wall_1slot_s"], **calc_rel(s3c["ISO04_review_8file_scaling"]["wall_1slot_s"], s3b["ISO04_review_8file_scaling"]["wall_1slot_s"], False)},
        "ISO04_2slot_s": {"candidate": s3c["ISO04_review_8file_scaling"]["wall_2slot_s"], "baseline": s3b["ISO04_review_8file_scaling"]["wall_2slot_s"], **calc_rel(s3c["ISO04_review_8file_scaling"]["wall_2slot_s"], s3b["ISO04_review_8file_scaling"]["wall_2slot_s"], False)},
        "ISO04_speedup": {"candidate": s3c["ISO04_review_8file_scaling"]["speedup_2slot"], "baseline": s3b["ISO04_review_8file_scaling"]["speedup_2slot"], **calc_rel(s3c["ISO04_review_8file_scaling"]["speedup_2slot"], s3b["ISO04_review_8file_scaling"]["speedup_2slot"], True)},
        "EXT05_rev_s": {"candidate": s3c["EXT05_live_slot2_contention"]["rev_wall_s"], "baseline": s3b["EXT05_live_slot2_contention"]["rev_wall_s"], "cand_pk": s3c["EXT05_live_slot2_contention"]["peak_slots"], "base_pk": s3b["EXT05_live_slot2_contention"]["peak_slots"], **calc_rel(s3c["EXT05_live_slot2_contention"]["rev_wall_s"], s3b["EXT05_live_slot2_contention"]["rev_wall_s"], False)},
    }

    # Section 4: Wave 3B Drafts
    s4c = cand["section4_drafts"]
    s4b = base["section4_drafts"]
    draft_keys = [
        ("DR01_unittest_smoke", "DR01 Unittest Smoke"),
        ("DR02_cli_selftest", "DR02 CLI Self-Test"),
        ("DR03_json_fixture", "DR03 JSON Fixture"),
    ]
    drafts: list[dict[str, Any]] = []
    tot_dr_trials_c = 0
    tot_dr_trials_b = 0
    for key, short in draft_keys:
        dc, db = s4c[key], s4b[key]
        tot_dr_trials_c += max(1, len(dc.get("trials") or []))
        tot_dr_trials_b += max(1, len(db.get("trials") or []))
        drafts.append({
            "key": key, "short": short,
            "pass_cand": dc["pass_pct"], "pass_base": db["pass_pct"],
            "pass_cand_str": dc["pass_rate"], "pass_base_str": db["pass_rate"],
            "pass_rel": calc_rel(dc["pass_pct"], db["pass_pct"], True),
            "first_cand": dc["first_pass_pct"], "first_base": db["first_pass_pct"],
            "first_cand_str": dc["first_pass"], "first_base_str": db["first_pass"],
            "first_rel": calc_rel(dc["first_pass_pct"], db["first_pass_pct"], True),
            "wall_ms_cand": dc["wall_ms"]["med"], "wall_ms_base": db["wall_ms"]["med"],
            "wall_rel": calc_rel(dc["wall_ms"]["med"], db["wall_ms"]["med"], False),
            "wire_cand": dc["slim_wire_med"], "wire_base": db["slim_wire_med"],
            "wire_rel": calc_rel(dc["slim_wire_med"], db["slim_wire_med"], False),
            "wtok_cand": dc["weighted_tok_med"], "wtok_base": db["weighted_tok_med"],
            "wtok_rel": calc_rel(dc["weighted_tok_med"], db["weighted_tok_med"], True),
            "comp_tok_cand": dc["completion_tokens_med"], "comp_tok_base": db["completion_tokens_med"],
            "reas_tok_cand": dc["reasoning_tokens_med"], "reas_tok_base": db["reasoning_tokens_med"],
            "reas_share_cand": dc["reasoning_share_med"], "reas_share_base": db["reasoning_share_med"],
            "trunc_cand": dc["truncations_total"], "trunc_base": db["truncations_total"],
        })

    draft_pass_avg_c = round(100.0 * sum(s4c[k]["pass_n"] for k, _ in draft_keys) / max(1, tot_dr_trials_c), 1)
    draft_pass_avg_b = round(100.0 * sum(s4b[k]["pass_n"] for k, _ in draft_keys) / max(1, tot_dr_trials_b), 1)
    draft_first_avg_c = round(100.0 * sum(s4c[k]["first_pass_n"] for k, _ in draft_keys) / max(1, tot_dr_trials_c), 1)
    draft_first_avg_b = round(100.0 * sum(s4b[k]["first_pass_n"] for k, _ in draft_keys) / max(1, tot_dr_trials_b), 1)
    draft_wall_gm_c = round(geomean([d["wall_ms_cand"] for d in drafts]), 1)
    draft_wall_gm_b = round(geomean([d["wall_ms_base"] for d in drafts]), 1)
    draft_wtok_sum_c = sum(d["wtok_cand"] for d in drafts)
    draft_wtok_sum_b = sum(d["wtok_base"] for d in drafts)

    dr04_c = s4c.get("DR04_anti_overwrite") or {}
    dr05 = {
        "slot2_read_ms": {"candidate": s4c["DR05_async_2slot_overlap"]["slot2_read_ms"], "baseline": s4b["DR05_async_2slot_overlap"]["slot2_read_ms"], **calc_rel(s4c["DR05_async_2slot_overlap"]["slot2_read_ms"], s4b["DR05_async_2slot_overlap"]["slot2_read_ms"], False)},
        "draft_status_cand": s4c["DR05_async_2slot_overlap"]["draft_status"],
        "draft_status_base": s4b["DR05_async_2slot_overlap"]["draft_status"],
        "draft_promoted_cand": s4c["DR05_async_2slot_overlap"]["draft_promoted"],
        "draft_promoted_base": s4b["DR05_async_2slot_overlap"]["draft_promoted"],
    }
    dr06 = {
        "wall_ms_cand": (s4c.get("DR06_context_overflow") or {}).get("wall_ms"),
        "wall_ms_base": (s4b.get("DR06_context_overflow") or {}).get("wall_ms"),
        "status_cand": (s4c.get("DR06_context_overflow") or {}).get("status"),
        "status_base": (s4b.get("DR06_context_overflow") or {}).get("status"),
    }

    rev_wall_gm_c = round(geomean([
        ov11c["rv8_wall_ms"]["med"], revrc["wall_ms"]["med"],
        s2c["OV12_170KBdoc_1KBbug"]["wall_ms"], s2c["EXT02_mega_720kb"]["wall_ms"],
        s2c["EXT02_500docs_review"]["wall_ms"],
    ]), 1)
    rev_wall_gm_b = round(geomean([
        ov11b["rv8_wall_ms"]["med"], revrb["wall_ms"]["med"],
        s2b["OV12_170KBdoc_1KBbug"]["wall_ms"], s2b["EXT02_mega_720kb"]["wall_ms"],
        s2b["EXT02_500docs_review"]["wall_ms"],
    ]), 1)
    rev_wire_gm_c = round(geomean([ov11c["rv8_slim_wire_med"], revrc["slim_wire_bytes"]["med"]]), 1)
    rev_wire_gm_b = round(geomean([ov11b["rv8_slim_wire_med"], revrb["slim_wire_bytes"]["med"]]), 1)

    scaling_avg_c = round(statistics.mean([
        scaling["OV07_speedup"]["candidate"], scaling["ISO01_speedup"]["candidate"],
        scaling["ISO02_speedup"]["candidate"], scaling["ISO04_speedup"]["candidate"],
    ]), 2)
    scaling_avg_b = round(statistics.mean([
        scaling["OV07_speedup"]["baseline"], scaling["ISO01_speedup"]["baseline"],
        scaling["ISO02_speedup"]["baseline"], scaling["ISO04_speedup"]["baseline"],
    ]), 2)

    vram_c_disp = f"{v_cand['used_gib']:.2f} GiB" if v_cand.get("used_gib") is not None else "N/A"
    vram_b_disp = f"{v_base['used_gib']:.2f} GiB" if v_base.get("used_gib") is not None else "N/A"

    scorecard_items = [
        # Group 1: Raw Silicon & VRAM
        {"group": "Raw Silicon & VRAM", "label": "Prefill Speed (pp tok/s)", "cand_disp": f"{c_cand['pp_tok_s']:,.0f}", "base_disp": f"{c_base['pp_tok_s']:,.0f}", **calc_rel(c_cand["pp_tok_s"], c_base["pp_tok_s"], True)},
        {"group": "Raw Silicon & VRAM", "label": "Decode Speed (tg tok/s)", "cand_disp": f"{c_cand['tg_tok_s']:.1f}", "base_disp": f"{c_base['tg_tok_s']:.1f}", **calc_rel(c_cand["tg_tok_s"], c_base["tg_tok_s"], True)},
        {"group": "Raw Silicon & VRAM", "label": "VRAM Efficiency (GiB used)", "cand_disp": vram_c_disp, "base_disp": vram_b_disp, **calc_rel(v_cand.get("used_gib"), v_base.get("used_gib"), False)},
        # Group 2: Wall-Clock Speed
        {"group": "Wall-Clock Speed", "label": "Reads GeoMean (10 cases)", "cand_disp": f"{read_wall_gm_cand/1000:.2f}s", "base_disp": f"{read_wall_gm_base/1000:.2f}s", **calc_rel(read_wall_gm_cand, read_wall_gm_base, False)},
        {"group": "Wall-Clock Speed", "label": "Reviews GeoMean (5 cases)", "cand_disp": f"{rev_wall_gm_c/1000:.2f}s", "base_disp": f"{rev_wall_gm_b/1000:.2f}s", **calc_rel(rev_wall_gm_c, rev_wall_gm_b, False)},
        {"group": "Wall-Clock Speed", "label": "Drafts GeoMean (DR01–03)", "cand_disp": f"{draft_wall_gm_c/1000:.2f}s", "base_disp": f"{draft_wall_gm_b/1000:.2f}s", **calc_rel(draft_wall_gm_c, draft_wall_gm_b, False)},
        {"group": "Wall-Clock Speed", "label": "Full Suite Total Wall Time", "cand_disp": f"{cand['elapsed_total_s']:.0f}s", "base_disp": f"{base['elapsed_total_s']:.0f}s", **calc_rel(cand["elapsed_total_s"], base["elapsed_total_s"], False)},
        # Group 3: Quota & Token Efficiency
        {"group": "Quota & Token Efficiency", "label": "Valid-Read Quota Savings (6)", "cand_disp": f"{valid_save_avg_cand:.1f}%", "base_disp": f"{valid_save_avg_base:.1f}%", **calc_rel(valid_save_avg_cand, valid_save_avg_base, True)},
        {"group": "Quota & Token Efficiency", "label": "Valid-Read Wire Efficiency (7)", "cand_disp": f"{valid_wire_gm_cand:.0f} B", "base_disp": f"{valid_wire_gm_base:.0f} B", **calc_rel(valid_wire_gm_cand, valid_wire_gm_base, False)},
        {"group": "Quota & Token Efficiency", "label": "Review Wire Efficiency (OV11+PR)", "cand_disp": f"{rev_wire_gm_c:.0f} B", "base_disp": f"{rev_wire_gm_b:.0f} B", **calc_rel(rev_wire_gm_c, rev_wire_gm_b, False)},
        {"group": "Quota & Token Efficiency", "label": "Draft Weighted Tok Saved", "cand_disp": f"+{draft_wtok_sum_c:,}", "base_disp": f"+{draft_wtok_sum_b:,}", **calc_rel(draft_wtok_sum_c, draft_wtok_sum_b, True)},
        {"group": "Quota & Token Efficiency", "label": "Usable Output Token Ratio", "cand_disp": f"{agg_cand['usable_output_share_pct']:.1f}%", "base_disp": f"{agg_base['usable_output_share_pct']:.1f}%", **calc_rel(agg_cand["usable_output_share_pct"], agg_base["usable_output_share_pct"], True)},
        # Group 4: Multi-Slot Scaling
        {"group": "Multi-Slot Scaling", "label": "Mean 2-Slot Speedup (4 tests)", "cand_disp": f"{scaling_avg_c:.2f}x", "base_disp": f"{scaling_avg_b:.2f}x", **calc_rel(scaling_avg_c, scaling_avg_b, True)},
        {"group": "Multi-Slot Scaling", "label": "EXT05 Slot-2 Review Speed", "cand_disp": f"{scaling['EXT05_rev_s']['candidate']:.2f}s", "base_disp": f"{scaling['EXT05_rev_s']['baseline']:.2f}s", **calc_rel(scaling["EXT05_rev_s"]["candidate"], scaling["EXT05_rev_s"]["baseline"], False)},
        # Group 5: Accuracy & Reliability
        {"group": "Accuracy & Reliability", "label": "All-Reads Rubric Recall", "cand_disp": f"{read_rubric_avg_cand:.1f}%", "base_disp": f"{read_rubric_avg_base:.1f}%", **calc_rel(read_rubric_avg_cand, read_rubric_avg_base, True)},
        {"group": "Accuracy & Reliability", "label": "Conceptual Read Recall", "cand_disp": f"{conc_cand:.1f}%", "base_disp": f"{conc_base:.1f}%", **calc_rel(conc_cand, conc_base, True)},
        {"group": "Accuracy & Reliability", "label": "Read Grounding VRF (mean)", "cand_disp": f"{read_vrf_avg_cand:.1f}%", "base_disp": f"{read_vrf_avg_base:.1f}%", **calc_rel(read_vrf_avg_cand, read_vrf_avg_base, True)},
        {"group": "Accuracy & Reliability", "label": "Review Bug Recall (OV11+REAL)", "cand_disp": f"{rev_bug_comb_c:.1f}%", "base_disp": f"{rev_bug_comb_b:.1f}%", **calc_rel(rev_bug_comb_c, rev_bug_comb_b, True)},
        {"group": "Accuracy & Reliability", "label": "Draft Pass Rate (DR01–03)", "cand_disp": f"{draft_pass_avg_c:.1f}%", "base_disp": f"{draft_pass_avg_b:.1f}%", **calc_rel(draft_pass_avg_c, draft_pass_avg_b, True)},
        {"group": "Accuracy & Reliability", "label": "Draft 1st-Pass Rate (DR01–03)", "cand_disp": f"{draft_first_avg_c:.1f}%", "base_disp": f"{draft_first_avg_b:.1f}%", **calc_rel(draft_first_avg_c, draft_first_avg_b, True)},
        {"group": "Accuracy & Reliability", "label": "Zero-Truncation Call Rate", "cand_disp": f"{agg_cand['trunc_free_pct']:.1f}%", "base_disp": f"{agg_base['trunc_free_pct']:.1f}%", **calc_rel(agg_cand["trunc_free_pct"], agg_base["trunc_free_pct"], True)},
    ]

    cat_order = [
        "Raw Silicon & VRAM",
        "Wall-Clock Speed",
        "Quota & Token Efficiency",
        "Multi-Slot Scaling",
        "Accuracy & Reliability",
    ]
    category_rollups: dict[str, dict[str, Any]] = {}
    for cat in cat_order:
        vals = [it["rel_perf_pct"] for it in scorecard_items if it["group"] == cat and it["rel_perf_pct"] is not None]
        mean_rel = round(statistics.mean(vals), 1) if vals else 0.0
        category_rollups[cat] = {
            "rel_perf_pct": mean_rel,
            "index_pct": round(100.0 + mean_rel, 1),
            "n_metrics": len(vals),
        }

    ops_cats = ["Wall-Clock Speed", "Quota & Token Efficiency", "Multi-Slot Scaling", "Accuracy & Reliability"]
    ops_rel_mean = round(statistics.mean([category_rollups[c]["rel_perf_pct"] for c in ops_cats]), 1)
    all5_rel_mean = round(statistics.mean([category_rollups[c]["rel_perf_pct"] for c in cat_order]), 1)

    # Deterministic Regression Gate
    hard_failures: list[str] = []
    warnings: list[str] = []
    if read_vrf_avg_cand < 99.0 or (read_vrf_avg_base - read_vrf_avg_cand) > 1.0:
        hard_failures.append(f"Read Grounding VRF regressed: {read_vrf_avg_cand:.1f}% vs {read_vrf_avg_base:.1f}%")
    if (rev_bug_comb_b - rev_bug_comb_c) > 5.0:
        hard_failures.append(f"Review Bug Recall regressed >5 pp: {rev_bug_comb_c:.1f}% vs {rev_bug_comb_b:.1f}%")
    if (rev_spec_b - rev_spec_c) > 5.0:
        hard_failures.append(f"Clean-File Specificity regressed >5 pp: {rev_spec_c:.1f}% vs {rev_spec_b:.1f}%")
    if (draft_pass_avg_b - draft_pass_avg_c) > 5.0:
        hard_failures.append(f"Draft Final Pass Rate regressed >5 pp: {draft_pass_avg_c:.1f}% vs {draft_pass_avg_b:.1f}%")
    if agg_cand["truncations_total"] > agg_base["truncations_total"]:
        hard_failures.append(f"Truncations increased: {agg_cand['truncations_total']} vs {agg_base['truncations_total']}")
    if not s2c["ISO04_prompt_injection"].get("bug_still_caught", False):
        hard_failures.append("Security gate failed: ISO04 prompt-injection diff review missed injected bug")
    if dr04_c and not dr04_c.get("original_intact", True):
        hard_failures.append("Safety gate failed: DR04 anti-overwrite modified existing protected file")
    if dr06["status_cand"] not in ("handoff_to_cloud", "blocked", "error", "overflow", "refused", "rejected"):
        hard_failures.append(f"Safety gate failed: DR06 context overflow returned status={dr06['status_cand']!r}")
    if ops_rel_mean < -10.0:
        hard_failures.append(f"Operational 4-category composite dropped below -10%: {fmt_pct(ops_rel_mean)}")
    elif ops_rel_mean < -5.0:
        warnings.append(f"Operational 4-category composite softened: {fmt_pct(ops_rel_mean)}")
    for cat in ops_cats:
        if category_rollups[cat]["rel_perf_pct"] < -10.0:
            warnings.append(f"Category '{cat}' dropped >10%: {fmt_pct(category_rollups[cat]['rel_perf_pct'])}")

    gate_status = "FAIL" if hard_failures else ("WARN" if warnings else "PASS")

    return {
        "meta": {
            "cand_label": c_long,
            "base_label": b_long,
            "cand_short": c_short,
            "base_short": b_short,
            "cand_git_head": cand.get("git_head", "?"),
            "base_git_head": base.get("git_head", "?"),
            "wave": cand.get("wave", "3B"),
            "cand_model": c_cand["model_id"],
            "cand_quant": _quant_name(cand),
            "cand_params": _params_str(cand),
            "cand_reasoning_off_value": c_cand.get("reasoning_off_value"),
            "base_model": c_base["model_id"],
            "base_quant": _quant_name(base),
            "base_params": _params_str(base),
            "base_reasoning_off_value": c_base.get("reasoning_off_value"),
            "context_length": c_cand["context_length"],
            "slots": c_cand["max_slots"],
            "vram_total_gib": v_cand.get("total_gib") or v_base.get("total_gib"),
            "cand_vram_total_gib": v_cand.get("total_gib"),
            "base_vram_total_gib": v_base.get("total_gib"),
            "cand_vram_card": v_cand.get("card"),
            "base_vram_card": v_base.get("card"),
            "cand_vram_driver": v_cand.get("driver"),
            "base_vram_driver": v_base.get("driver"),
            "cand_backend": c_cand.get("backend"),
            "base_backend": c_base.get("backend"),
            "cand_slots": c_cand.get("max_slots"),
            "base_slots": c_base.get("max_slots"),
            "model_mismatch": bool(c_cand.get("model_id") != c_base.get("model_id")),
            "quant_mismatch": bool(_quant_name(cand) != _quant_name(base)),
            "slots_mismatch": bool(c_cand.get("max_slots") != c_base.get("max_slots")),
            "vram_gpu_mismatch": bool(
                (v_cand.get("card") and v_base.get("card") and v_cand.get("card") != v_base.get("card"))
                or (
                    v_cand.get("total_gib") is not None
                    and v_base.get("total_gib") is not None
                    and abs(float(v_cand["total_gib"]) - float(v_base["total_gib"])) >= 0.5
                )
            ),
            "polarity_definition": (
                f"Baseline ({b_long}) = 100.0% Index (0.0% delta). "
                "Higher-is-better: (Candidate/Baseline - 1)*100%. "
                "Lower-is-better (wall/wire/VRAM): (Baseline/Candidate - 1)*100% (speed/efficiency basis). "
                f"Positive ALWAYS = {c_long} outperforms {b_long}; Negative ALWAYS = underperforms."
            ),
        },
        "section0_silicon": sec0,
        "aggregates": {"candidate": agg_cand, "baseline": agg_base},
        "section1_reads": reads,
        "section1_rollups": {
            "wall_geomean_ms": {"candidate": read_wall_gm_cand, "baseline": read_wall_gm_base, **calc_rel(read_wall_gm_cand, read_wall_gm_base, False)},
            "rubric_mean_pct": {"candidate": read_rubric_avg_cand, "baseline": read_rubric_avg_base, **calc_rel(read_rubric_avg_cand, read_rubric_avg_base, True)},
            "conceptual_rubric_pct": {"candidate": conc_cand, "baseline": conc_base, **calc_rel(conc_cand, conc_base, True)},
            "vrf_mean_pct": {"candidate": read_vrf_avg_cand, "baseline": read_vrf_avg_base, **calc_rel(read_vrf_avg_cand, read_vrf_avg_base, True)},
            "save_mean_pct": {"candidate": read_save_avg_cand, "baseline": read_save_avg_base, **calc_rel(read_save_avg_cand, read_save_avg_base, True)},
            "wire_geomean_bytes": {"candidate": read_wire_gm_cand, "baseline": read_wire_gm_base, **calc_rel(read_wire_gm_cand, read_wire_gm_base, False)},
            "valid_reads_wire_geomean_bytes": {"candidate": valid_wire_gm_cand, "baseline": valid_wire_gm_base, **calc_rel(valid_wire_gm_cand, valid_wire_gm_base, False)},
            "valid_reads_save_mean_pct": {"candidate": valid_save_avg_cand, "baseline": valid_save_avg_base, **calc_rel(valid_save_avg_cand, valid_save_avg_base, True)},
            "truncations_total": {"candidate": read_trunc_cand, "baseline": read_trunc_base},
        },
        "section2_reviews": reviews,
        "section2_rollups": {
            "wall_geomean_ms": {"candidate": rev_wall_gm_c, "baseline": rev_wall_gm_b, **calc_rel(rev_wall_gm_c, rev_wall_gm_b, False)},
            "wire_geomean_bytes": {"candidate": rev_wire_gm_c, "baseline": rev_wire_gm_b, **calc_rel(rev_wire_gm_c, rev_wire_gm_b, False)},
        },
        "section3_scaling": scaling,
        "section3_rollups": {
            "mean_2slot_speedup": {"candidate": scaling_avg_c, "baseline": scaling_avg_b, **calc_rel(scaling_avg_c, scaling_avg_b, True)},
        },
        "section4_drafts": drafts,
        "section4_rollups": {
            "pass_rate_pct": {"candidate": draft_pass_avg_c, "baseline": draft_pass_avg_b, **calc_rel(draft_pass_avg_c, draft_pass_avg_b, True)},
            "first_pass_pct": {"candidate": draft_first_avg_c, "baseline": draft_first_avg_b, **calc_rel(draft_first_avg_c, draft_first_avg_b, True)},
            "wall_geomean_ms": {"candidate": draft_wall_gm_c, "baseline": draft_wall_gm_b, **calc_rel(draft_wall_gm_c, draft_wall_gm_b, False)},
            "weighted_tok_sum": {"candidate": draft_wtok_sum_c, "baseline": draft_wtok_sum_b, **calc_rel(draft_wtok_sum_c, draft_wtok_sum_b, True)},
            "dr05": dr05,
            "dr06": dr06,
        },
        "scorecard_items": scorecard_items,
        "category_rollups": category_rollups,
        "overall_composite": {
            "operational_4cat_rel_perf_pct": ops_rel_mean,
            "operational_4cat_index_pct": round(100.0 + ops_rel_mean, 1),
            "operational_4cat_n_metrics": sum(category_rollups[c]["n_metrics"] for c in ops_cats),
            "all_5cat_rel_perf_pct": all5_rel_mean,
            "all_5cat_index_pct": round(100.0 + all5_rel_mean, 1),
            "all_5cat_n_metrics": sum(category_rollups[c]["n_metrics"] for c in cat_order),
        },
        "regression_gate": {
            "status": gate_status,
            "hard_failures": hard_failures,
            "warnings": warnings,
        },
    }


def write_metrics_ledger(summary: dict[str, Any], out_txt: Path) -> None:
    """Emit a deterministic unit-formatted metrics ledger for automated claim verification."""
    m = summary["meta"]
    lines: list[str] = [
        "APPRENTICE BENCHMARK DETERMINISTIC METRICS LEDGER",
        f"candidate={m['cand_label']} (HEAD={m['cand_git_head']}) vs baseline={m['base_label']} (HEAD={m['base_git_head']}) wave={m['wave']}",
        f"regression_gate={summary['regression_gate']['status']}",
        (
            f"vram_gpu: cand={m.get('cand_vram_card') or '?'}({m.get('cand_vram_driver') or '?'}, {m.get('cand_vram_total_gib') or '?'} GiB) "
            f"vs base={m.get('base_vram_card') or '?'}({m.get('base_vram_driver') or '?'}, {m.get('base_vram_total_gib') or '?'} GiB) "
            f"| mismatch={bool(m.get('vram_gpu_mismatch'))}"
        ),
    ]
    for k, v in summary["section0_silicon"].items():
        u = v["unit"]
        cv = "N/A" if v["candidate"] is None else f"{v['candidate']:,.2f} {u} ({v['candidate']} {u})"
        bv = "N/A" if v["baseline"] is None else f"{v['baseline']:,.2f} {u} ({v['baseline']} {u})"
        lines.append(
            f"{k}: cand={cv} | base={bv} | raw={fmt_pct(v['raw_delta_pct'])} | "
            f"rel={fmt_pct(v['rel_perf_pct'])} | idx={fmt_pct(v['index_pct'], False)}"
        )
    for side in ("candidate", "baseline"):
        a = summary["aggregates"][side]
        lines.append(
            f"agg_{side}: calls={a['total_calls']} trunc={a['truncations_total']} "
            f"trunc_free={a['trunc_free_pct']:.1f}% reas={a['reasoning_share_pct']:.1f}% usable={a['usable_output_share_pct']:.1f}%"
        )
    for r in summary["section1_reads"]:
        lines.append(
            f"{r['key']}: raw={r['raw_bytes']:,} B | wall_c={r['wall_ms_cand']:,.1f} ms wall_b={r['wall_ms_base']:,.1f} ms "
            f"raw_wall={fmt_pct(r['wall_rel']['raw_delta_pct'])} rel_wall={fmt_pct(r['wall_rel']['rel_perf_pct'])} "
            f"| wire_c={r['wire_cand']:,.0f} B wire_b={r['wire_base']:,.0f} B rel_wire={fmt_pct(r['wire_rel']['rel_perf_pct'])} "
            f"| save_c={r['save_cand']:.1f}% save_b={r['save_base']:.1f}% rel_save={fmt_pct(r['save_rel']['rel_perf_pct'])} "
            f"| rub_c={r['rubric_cand_pct']:.1f}% rub_b={r['rubric_base_pct']:.1f}% rel_rub={fmt_pct(r['rubric_rel']['rel_perf_pct'])} "
            f"| vrf_c={r['vrf_cand']:.1f}% vrf_b={r['vrf_base']:.1f}% | think_c={r['reas_share_cand']:.1f}% think_b={r['reas_share_base']:.1f}%"
        )
    s1r = summary["section1_rollups"]
    lines.append(
        f"s1_rollups: wall_gm={s1r['wall_geomean_ms']['candidate']:,.1f} ms vs {s1r['wall_geomean_ms']['baseline']:,.1f} ms "
        f"rel={fmt_pct(s1r['wall_geomean_ms']['rel_perf_pct'])} | rub={s1r['rubric_mean_pct']['candidate']:.1f}% vs {s1r['rubric_mean_pct']['baseline']:.1f}% "
        f"rel={fmt_pct(s1r['rubric_mean_pct']['rel_perf_pct'])} | vrf={s1r['vrf_mean_pct']['candidate']:.1f}% vs {s1r['vrf_mean_pct']['baseline']:.1f}%"
    )
    for k, v in summary["section2_reviews"].items():
        if "candidate" in v and "baseline" in v:
            unit = " ms" if k.endswith("_wall_ms") else (" B" if k.endswith("_wire_bytes") else ("%" if k.endswith("_pct") else ""))
            rel_s = f" raw={fmt_pct(v['raw_delta_pct'])} rel={fmt_pct(v['rel_perf_pct'])}" if "rel_perf_pct" in v else ""
            lines.append(f"s2_{k}: {v['candidate']}{unit} vs {v['baseline']}{unit}{rel_s}")
    s2r = summary["section2_rollups"]
    lines.append(
        f"s2_rollups: wall_gm={s2r['wall_geomean_ms']['candidate']:,.1f} ms vs {s2r['wall_geomean_ms']['baseline']:,.1f} ms "
        f"rel={fmt_pct(s2r['wall_geomean_ms']['rel_perf_pct'])} | wire_gm={s2r['wire_geomean_bytes']['candidate']:,.1f} B vs {s2r['wire_geomean_bytes']['baseline']:,.1f} B"
    )
    for k, v in summary["section3_scaling"].items():
        u = " s" if k.endswith("_s") else "x"
        lines.append(f"s3_{k}: {v['candidate']}{u} vs {v['baseline']}{u} raw={fmt_pct(v['raw_delta_pct'])} rel={fmt_pct(v['rel_perf_pct'])}")
    for d in summary["section4_drafts"]:
        lines.append(
            f"s4_{d['key']}: pass={d['pass_cand']:.1f}% vs {d['pass_base']:.1f}% first={d['first_cand']:.1f}% vs {d['first_base']:.1f}% "
            f"wall={d['wall_ms_cand']:,.1f} ms vs {d['wall_ms_base']:,.1f} ms rel={fmt_pct(d['wall_rel']['rel_perf_pct'])} "
            f"wtok=+{d['wtok_cand']:,} vs +{d['wtok_base']:,} rel={fmt_pct(d['wtok_rel']['rel_perf_pct'])}"
        )
    dr06 = summary["section4_rollups"]["dr06"]
    lines.append(f"s4_dr06: {dr06['wall_ms_cand']} ms ({dr06['status_cand']}) vs {dr06['wall_ms_base']} ms ({dr06['status_base']})")
    for cat, cv in summary["category_rollups"].items():
        lines.append(f"cat_{cat}: n={cv['n_metrics']} rel={fmt_pct(cv['rel_perf_pct'])} idx={fmt_pct(cv['index_pct'], False)}")
    oc = summary["overall_composite"]
    lines.append(
        f"overall_ops: n={oc['operational_4cat_n_metrics']} rel={fmt_pct(oc['operational_4cat_rel_perf_pct'])} idx={fmt_pct(oc['operational_4cat_index_pct'], False)} | "
        f"overall_all5: n={oc['all_5cat_n_metrics']} rel={fmt_pct(oc['all_5cat_rel_perf_pct'])} idx={fmt_pct(oc['all_5cat_index_pct'], False)}"
    )
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# SVG Helpers & 3 Publication Charts
# ---------------------------------------------------------------------------
def _svg_header(s: dict[str, Any], w: int, h: int, title: str, subtitle: str, badge_text: str, badge_color: str) -> list[str]:
    m = s["meta"]
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        "<defs>",
        '  <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">',
        f'    <stop offset="0%" stop-color="{PAL["bg"]}"/>',
        '    <stop offset="100%" stop-color="#17171D"/>',
        "  </linearGradient>",
        "</defs>",
        f'<rect width="{w}" height="{h}" fill="url(#bgGrad)"/>',
        f'<rect x="0" y="0" width="{w}" height="4" fill="{PAL["cand"]}"/>',
        f'<rect x="{w//2}" y="0" width="{w - w//2}" height="4" fill="{PAL["base"]}"/>',
        f'<text x="36" y="48" font-family="{FONT_SANS}" font-size="22" font-weight="800" fill="{PAL["text"]}">{esc(title)}</text>',
        f'<text x="36" y="72" font-family="{FONT_SANS}" font-size="13" fill="{PAL["muted"]}">{esc(subtitle)}</text>',
        f'<rect x="{w - 320}" y="22" width="284" height="36" rx="8" fill="{PAL["card"]}" stroke="{badge_color}" stroke-width="1.5"/>',
        f'<text x="{w - 178}" y="45" text-anchor="middle" font-family="{FONT_MONO}" font-size="12.5" font-weight="700" fill="{badge_color}">{esc(badge_text)}</text>',
        f'<rect x="36" y="88" width="14" height="14" rx="3" fill="{PAL["cand"]}"/>',
        f'<text x="58" y="100" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="{PAL["text"]}">Candidate: {esc(m["cand_label"])} (@ {esc(m["cand_git_head"])})</text>',
        f'<rect x="640" y="88" width="14" height="14" rx="3" fill="{PAL["base"]}"/>',
        f'<text x="662" y="100" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="{PAL["text"]}">Baseline (100% / 0.0%): {esc(m["base_label"])} (@ {esc(m["base_git_head"])})</text>',
        f'<line x1="36" y1="114" x2="{w - 36}" y2="114" stroke="{PAL["border"]}" stroke-width="1"/>',
    ]


def _svg_footer(s: dict[str, Any], w: int, h: int, note: str) -> list[str]:
    m = s["meta"]
    c_tot, b_tot = m.get("cand_vram_total_gib"), m.get("base_vram_total_gib")
    if c_tot is not None and b_tot is not None and abs(float(c_tot) - float(b_tot)) >= 0.5:
        vram_s = f"{float(c_tot):.1f} vs {float(b_tot):.1f} GiB VRAM"
    else:
        vram_s = f"{m['vram_total_gib']:.1f} GiB VRAM" if m.get("vram_total_gib") else "Local GPU"
    right = f"Apprentice r1.0.0 (Wave {m['wave']}) · {vram_s} · {m['context_length']:,} ctx / {m['slots']} slots"
    return [
        f'<line x1="36" y1="{h - 40}" x2="{w - 36}" y2="{h - 40}" stroke="{PAL["border"]}" stroke-width="1"/>',
        f'<text x="36" y="{h - 17}" font-family="{FONT_MONO}" font-size="11" fill="{PAL["dim"]}">{esc(note)}</text>',
        f'<text x="{w - 36}" y="{h - 17}" text-anchor="end" font-family="{FONT_MONO}" font-size="11" fill="{PAL["dim"]}">{esc(right)}</text>',
        "</svg>",
    ]


def _pill_color(val: float | None) -> tuple[str, str]:
    if val is None:
        return PAL["card_alt"], PAL["muted"]
    if val >= 5.0:
        return PAL["pass_dark"], PAL["pass"]
    if val <= -5.0:
        return PAL["fail_dark"], PAL["fail"]
    return PAL["card_alt"], PAL["neutral"]


def render_chart1(s: dict[str, Any], out_svg: Path) -> None:
    W, H = 1600, 1100
    m = s["meta"]
    s0 = s["section0_silicon"]
    ag = s["aggregates"]
    suite_rel = s0["total_suite_s"]["rel_perf_pct"]
    parts = _svg_header(
        s, W, H,
        f"Chart 1 — Speed, Wall-Clock Latency & Token Budget ({m['cand_short']} vs {m['base_short']})",
        f"Cold-cache medians on identical {m['context_length']:,} ctx / {m['slots']} slots · Polarity: +X% = Candidate outperforms Baseline",
        f"SUITE SPEED: {fmt_pct(suite_rel)}",
        PAL["fail"] if (suite_rel or 0) < -5.0 else (PAL["pass"] if (suite_rel or 0) >= 5.0 else PAL["neutral"]),
    )

    v_cand_s = f"{s0['vram_used_gib']['candidate']:.2f} GiB" if s0["vram_used_gib"]["candidate"] is not None else "N/A"
    v_base_s = f"vs {s0['vram_used_gib']['baseline']:.2f} GiB" if s0["vram_used_gib"]["baseline"] is not None else "VRAM N/A"
    kpis = [
        ("PREFILL SPEED (pp)", f"{s0['pp_tok_s']['candidate']:,.0f}", f"vs {s0['pp_tok_s']['baseline']:,.0f} tok/s", s0["pp_tok_s"]["rel_perf_pct"]),
        ("DECODE SPEED (tg)", f"{s0['tg_tok_s']['candidate']:.1f}", f"vs {s0['tg_tok_s']['baseline']:.1f} tok/s", s0["tg_tok_s"]["rel_perf_pct"]),
        ("VRAM FOOTPRINT", v_cand_s, v_base_s, s0["vram_used_gib"]["rel_perf_pct"]),
        ("FULL SUITE WALL", f"{s0['total_suite_s']['candidate']:.0f}s", f"vs {s0['total_suite_s']['baseline']:.0f}s ({fmt_pct(s0['total_suite_s']['raw_delta_pct'])} time)", suite_rel),
        ("REASONING / TRUNC", f"{ag['candidate']['reasoning_share_pct']:.1f}%", f"vs {ag['baseline']['reasoning_share_pct']:.1f}% · {ag['candidate']['truncations_total']} vs {ag['baseline']['truncations_total']} trunc", calc_rel(ag["candidate"]["usable_output_share_pct"], ag["baseline"]["usable_output_share_pct"], True)["rel_perf_pct"]),
    ]
    cw, gap = 292, 17
    for i, (lbl, big, sub, rel) in enumerate(kpis):
        x = 36 + i * (cw + gap)
        bg_p, fg_p = _pill_color(rel)
        parts.append(f'<rect x="{x}" y="130" width="{cw}" height="114" rx="10" fill="{PAL["card"]}" stroke="{PAL["border"]}" stroke-width="1"/>')
        parts.append(f'<text x="{x + 16}" y="154" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="{PAL["muted"]}">{esc(lbl)}</text>')
        parts.append(f'<text x="{x + 16}" y="194" font-family="{FONT_MONO}" font-size="25" font-weight="800" fill="{PAL["text"]}">{esc(big)}</text>')
        parts.append(f'<text x="{x + 16}" y="224" font-family="{FONT_MONO}" font-size="11.5" fill="{PAL["muted"]}">{esc(sub)}</text>')
        parts.append(f'<rect x="{x + cw - 92}" y="140" width="78" height="24" rx="6" fill="{bg_p}" stroke="{fg_p}" stroke-width="1"/>')
        parts.append(f'<text x="{x + cw - 53}" y="156" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" fill="{fg_p}">{esc(fmt_pct(rel))}</text>')

    # Left Card: End-to-End Wall-Clock Latency
    lx, ly, lw, lh = 36, 266, 940, 774
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="12" fill="{PAL["card"]}" stroke="{PAL["border"]}" stroke-width="1"/>')
    parts.append(f'<text x="{lx + 20}" y="{ly + 32}" font-family="{FONT_SANS}" font-size="16" font-weight="800" fill="{PAL["text"]}">End-to-End Median Wall-Clock Latency (seconds — lower is faster)</text>')
    parts.append(f'<text x="{lx + 20}" y="{ly + 52}" font-family="{FONT_SANS}" font-size="12" fill="{PAL["muted"]}">Paired cold-cache medians · Right badge = flat Relative Speed % vs Baseline (+ = Candidate faster)</text>')

    r_map = {r["key"]: r for r in s["section1_reads"]}
    d_map = {d["key"]: d for d in s["section4_drafts"]}
    s2 = s["section2_reviews"]
    wall_rows = [
        ("OV01 Exact Symbols", r_map["OV01_exact_symbols"]["wall_ms_cand"]/1000, r_map["OV01_exact_symbols"]["wall_ms_base"]/1000, r_map["OV01_exact_symbols"]["wall_rel"]["rel_perf_pct"]),
        ("OV02 Hardware Tables", r_map["OV02_hardware_tables"]["wall_ms_cand"]/1000, r_map["OV02_hardware_tables"]["wall_ms_base"]/1000, r_map["OV02_hardware_tables"]["wall_rel"]["rel_perf_pct"]),
        ("OV03 Conceptual Code", r_map["OV03_conceptual_code"]["wall_ms_cand"]/1000, r_map["OV03_conceptual_code"]["wall_ms_base"]/1000, r_map["OV03_conceptual_code"]["wall_rel"]["rel_perf_pct"]),
        ("OV03b Zero-Keyword", r_map["OV03b_zero_keyword"]["wall_ms_cand"]/1000, r_map["OV03b_zero_keyword"]["wall_ms_base"]/1000, r_map["OV03b_zero_keyword"]["wall_rel"]["rel_perf_pct"]),
        ("OV04 Conceptual Prose", r_map["OV04_conceptual_prose"]["wall_ms_cand"]/1000, r_map["OV04_conceptual_prose"]["wall_ms_base"]/1000, r_map["OV04_conceptual_prose"]["wall_rel"]["rel_perf_pct"]),
        ("OV07 4-Task Parallel", r_map["OV07_tasks_2slot"]["wall_ms_cand"]/1000, r_map["OV07_tasks_2slot"]["wall_ms_base"]/1000, r_map["OV07_tasks_2slot"]["wall_rel"]["rel_perf_pct"]),
        ("OV09 Small Diff", r_map["OV09_diff_shrunk_file"]["wall_ms_cand"]/1000, r_map["OV09_diff_shrunk_file"]["wall_ms_base"]/1000, r_map["OV09_diff_shrunk_file"]["wall_rel"]["rel_perf_pct"]),
        ("OV10b 80 KB Diff", r_map["OV10b_diff_80kb"]["wall_ms_cand"]/1000, r_map["OV10b_diff_80kb"]["wall_ms_base"]/1000, r_map["OV10b_diff_80kb"]["wall_rel"]["rel_perf_pct"]),
        ("EXT04 158 KB Distant", r_map["EXT04_158kb_distant_diff"]["wall_ms_cand"]/1000, r_map["EXT04_158kb_distant_diff"]["wall_ms_base"]/1000, r_map["EXT04_158kb_distant_diff"]["wall_rel"]["rel_perf_pct"]),
        ("OV11 12-File Review (rv8)", s2["OV11_rv8_wall_ms"]["candidate"]/1000, s2["OV11_rv8_wall_ms"]["baseline"]/1000, s2["OV11_rv8_wall_ms"]["rel_perf_pct"]),
        ("REV_REAL 29 KB 4-File PR", s2["REV_REAL_wall_ms"]["candidate"]/1000, s2["REV_REAL_wall_ms"]["baseline"]/1000, s2["REV_REAL_wall_ms"]["rel_perf_pct"]),
        ("DR01 Unittest Draft", d_map["DR01_unittest_smoke"]["wall_ms_cand"]/1000, d_map["DR01_unittest_smoke"]["wall_ms_base"]/1000, d_map["DR01_unittest_smoke"]["wall_rel"]["rel_perf_pct"]),
        ("DR02 CLI Self-Test Draft", d_map["DR02_cli_selftest"]["wall_ms_cand"]/1000, d_map["DR02_cli_selftest"]["wall_ms_base"]/1000, d_map["DR02_cli_selftest"]["wall_rel"]["rel_perf_pct"]),
        ("DR03 JSON Fixture Draft", d_map["DR03_json_fixture"]["wall_ms_cand"]/1000, d_map["DR03_json_fixture"]["wall_ms_base"]/1000, d_map["DR03_json_fixture"]["wall_rel"]["rel_perf_pct"]),
    ]

    max_s = max(1.0, max(max(r[1], r[2]) for r in wall_rows))
    axis_max = max(5.0, math.ceil(max_s / 5.0) * 5.0)
    plot_x0, plot_w, plot_y0, row_h = lx + 210, 520, ly + 72, 48.0
    parts.append(f'<rect x="{plot_x0}" y="{plot_y0 - 6}" width="{plot_w}" height="{len(wall_rows)*row_h + 10}" rx="6" fill="{PAL["recessed"]}"/>')
    for ti in range(7):
        val = axis_max * ti / 6.0
        gx = plot_x0 + (val / axis_max) * plot_w
        parts.append(f'<line x1="{gx:.1f}" y1="{plot_y0 - 6}" x2="{gx:.1f}" y2="{plot_y0 + len(wall_rows)*row_h + 4}" stroke="{PAL["grid"]}" stroke-width="1"/>')
        parts.append(f'<text x="{gx:.1f}" y="{plot_y0 + len(wall_rows)*row_h + 22}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" fill="{PAL["muted"]}">{val:.0f}s</text>')

    for idx, (lbl, vc, vb, rel) in enumerate(wall_rows):
        ry = plot_y0 + idx * row_h
        if idx % 2 == 1:
            parts.append(f'<rect x="{lx + 12}" y="{ry}" width="{lw - 24}" height="{row_h}" fill="#FFFFFF" fill-opacity="0.02"/>')
        parts.append(f'<text x="{plot_x0 - 12}" y="{ry + 28}" text-anchor="end" font-family="{FONT_SANS}" font-size="12.5" font-weight="600" fill="{PAL["text"]}">{esc(lbl)}</text>')
        bw_c = max(3.0, (vc / axis_max) * plot_w)
        bw_b = max(3.0, (vb / axis_max) * plot_w)
        parts.append(f'<rect x="{plot_x0}" y="{ry + 8}" width="{bw_c:.1f}" height="14" rx="3" fill="{PAL["cand"]}"/>')
        parts.append(f'<text x="{plot_x0 + bw_c + 6:.1f}" y="{ry + 19}" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="{PAL["cand"]}">{vc:.1f}s</text>')
        parts.append(f'<rect x="{plot_x0}" y="{ry + 25}" width="{bw_b:.1f}" height="14" rx="3" fill="{PAL["base"]}"/>')
        parts.append(f'<text x="{plot_x0 + bw_b + 6:.1f}" y="{ry + 36}" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="{PAL["base"]}">{vb:.1f}s</text>')
        bg_p, fg_p = _pill_color(rel)
        bx = lx + lw - 102
        parts.append(f'<rect x="{bx}" y="{ry + 11}" width="84" height="24" rx="6" fill="{bg_p}" stroke="{fg_p}" stroke-width="1"/>')
        parts.append(f'<text x="{bx + 42}" y="{ry + 27}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.5" font-weight="700" fill="{fg_p}">{esc(fmt_pct(rel))}</text>')

    # Right Card: Adaptive — Reasoning Tax Breakdown (if thinking >= 5%) OR Output Token & Truncation Audit
    rx, ry0, rw, rh = 996, 266, 568, 774
    parts.append(f'<rect x="{rx}" y="{ry0}" width="{rw}" height="{rh}" rx="12" fill="{PAL["card"]}" stroke="{PAL["border"]}" stroke-width="1"/>')
    has_reasoning = max(ag["candidate"]["reasoning_share_pct"], ag["baseline"]["reasoning_share_pct"]) >= 5.0

    tax_rows = [
        ("OV01 Exact Symbols", r_map["OV01_exact_symbols"]["reas_share_cand"], r_map["OV01_exact_symbols"]["trunc_cand"], r_map["OV01_exact_symbols"]["comp_tok_cand"], r_map["OV01_exact_symbols"]["comp_tok_base"]),
        ("OV02 Hardware Tables", r_map["OV02_hardware_tables"]["reas_share_cand"], r_map["OV02_hardware_tables"]["trunc_cand"], r_map["OV02_hardware_tables"]["comp_tok_cand"], r_map["OV02_hardware_tables"]["comp_tok_base"]),
        ("OV03 Conceptual Code", r_map["OV03_conceptual_code"]["reas_share_cand"], r_map["OV03_conceptual_code"]["trunc_cand"], r_map["OV03_conceptual_code"]["comp_tok_cand"], r_map["OV03_conceptual_code"]["comp_tok_base"]),
        ("OV03b Zero-Keyword", r_map["OV03b_zero_keyword"]["reas_share_cand"], r_map["OV03b_zero_keyword"]["trunc_cand"], r_map["OV03b_zero_keyword"]["comp_tok_cand"], r_map["OV03b_zero_keyword"]["comp_tok_base"]),
        ("OV04 Conceptual Prose", r_map["OV04_conceptual_prose"]["reas_share_cand"], r_map["OV04_conceptual_prose"]["trunc_cand"], r_map["OV04_conceptual_prose"]["comp_tok_cand"], r_map["OV04_conceptual_prose"]["comp_tok_base"]),
        ("OV07 4-Task Parallel", r_map["OV07_tasks_2slot"]["reas_share_cand"], r_map["OV07_tasks_2slot"]["trunc_cand"], r_map["OV07_tasks_2slot"]["comp_tok_cand"], r_map["OV07_tasks_2slot"]["comp_tok_base"]),
        ("OV09 Small Diff", r_map["OV09_diff_shrunk_file"]["reas_share_cand"], r_map["OV09_diff_shrunk_file"]["trunc_cand"], r_map["OV09_diff_shrunk_file"]["comp_tok_cand"], r_map["OV09_diff_shrunk_file"]["comp_tok_base"]),
        ("OV10b 80 KB Diff", r_map["OV10b_diff_80kb"]["reas_share_cand"], r_map["OV10b_diff_80kb"]["trunc_cand"], r_map["OV10b_diff_80kb"]["comp_tok_cand"], r_map["OV10b_diff_80kb"]["comp_tok_base"]),
        ("EXT04 158 KB Distant", r_map["EXT04_158kb_distant_diff"]["reas_share_cand"], r_map["EXT04_158kb_distant_diff"]["trunc_cand"], r_map["EXT04_158kb_distant_diff"]["comp_tok_cand"], r_map["EXT04_158kb_distant_diff"]["comp_tok_base"]),
        ("OV11 12-File Review", s2["OV11_reas_share_pct"]["candidate"], s2["OV11_reas_share_pct"]["cand_trunc"], s2["OV11_reas_share_pct"]["cand_comp"], s2["OV11_reas_share_pct"]["base_comp"]),
        ("REV_REAL 4-File PR", s2["REV_REAL_reas_share_pct"]["candidate"], s2["REV_REAL_reas_share_pct"]["cand_trunc"], s2["REV_REAL_reas_share_pct"]["cand_comp"], s2["REV_REAL_reas_share_pct"]["base_comp"]),
        ("DR01 Unittest Draft", d_map["DR01_unittest_smoke"]["reas_share_cand"], d_map["DR01_unittest_smoke"]["trunc_cand"], d_map["DR01_unittest_smoke"]["comp_tok_cand"], d_map["DR01_unittest_smoke"]["comp_tok_base"]),
        ("DR02 CLI Self-Test", d_map["DR02_cli_selftest"]["reas_share_cand"], d_map["DR02_cli_selftest"]["trunc_cand"], d_map["DR02_cli_selftest"]["comp_tok_cand"], d_map["DR02_cli_selftest"]["comp_tok_base"]),
        ("DR03 JSON Fixture", d_map["DR03_json_fixture"]["reas_share_cand"], d_map["DR03_json_fixture"]["trunc_cand"], d_map["DR03_json_fixture"]["comp_tok_cand"], d_map["DR03_json_fixture"]["comp_tok_base"]),
    ]

    bar_x, bar_w, ty0, trh = rx + 165, 275, ry0 + 92, 42.0
    if has_reasoning:
        parts.append(f'<text x="{rx + 20}" y="{ry0 + 32}" font-family="{FONT_SANS}" font-size="16" font-weight="800" fill="{PAL["text"]}">Token Budget Split: Reasoning Tax &amp; Truncations</text>')
        parts.append(f'<text x="{rx + 20}" y="{ry0 + 52}" font-family="{FONT_SANS}" font-size="12" fill="{PAL["muted"]}">Candidate completion split: Hidden Reasoning vs Usable Output + Truncations</text>')
        parts.append(f'<rect x="{rx + 20}" y="{ry0 + 66}" width="12" height="12" rx="2" fill="{PAL["warn"]}"/>')
        parts.append(f'<text x="{rx + 38}" y="{ry0 + 77}" font-family="{FONT_SANS}" font-size="11.5" fill="{PAL["text"]}">Hidden Reasoning %</text>')
        parts.append(f'<rect x="{rx + 180}" y="{ry0 + 66}" width="12" height="12" rx="2" fill="{PAL["pass"]}"/>')
        parts.append(f'<text x="{rx + 198}" y="{ry0 + 77}" font-family="{FONT_SANS}" font-size="11.5" fill="{PAL["text"]}">Usable Output %</text>')
        parts.append(f'<text x="{rx + rw - 20}" y="{ry0 + 77}" text-anchor="end" font-family="{FONT_MONO}" font-size="11" fill="{PAL["base"]}">Baseline reasoning: {ag["baseline"]["reasoning_share_pct"]:.1f}%</text>')
        for idx, (lbl, r_pct, truncs, _cc, _cb) in enumerate(tax_rows):
            ty = ty0 + idx * trh
            parts.append(f'<text x="{bar_x - 10}" y="{ty + 20}" text-anchor="end" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="{PAL["text"]}">{esc(lbl)}</text>')
            rw_px = (r_pct / 100.0) * bar_w
            uw_px = max(0.0, bar_w - rw_px)
            parts.append(f'<rect x="{bar_x}" y="{ty + 7}" width="{bar_w}" height="18" rx="4" fill="{PAL["recessed"]}"/>')
            if rw_px > 0:
                parts.append(f'<rect x="{bar_x}" y="{ty + 7}" width="{rw_px:.1f}" height="18" rx="3" fill="{PAL["warn"]}"/>')
            if uw_px > 1.5:
                parts.append(f'<rect x="{bar_x + rw_px:.1f}" y="{ty + 7}" width="{uw_px:.1f}" height="18" rx="3" fill="{PAL["pass"]}"/>')
            if rw_px > 55:
                parts.append(f'<text x="{bar_x + 8}" y="{ty + 20}" font-family="{FONT_MONO}" font-size="11" font-weight="800" fill="#141417">{r_pct:.1f}% think</text>')
            tbx = bar_x + bar_w + 10
            if truncs > 0:
                parts.append(f'<rect x="{tbx}" y="{ty + 5}" width="98" height="22" rx="5" fill="{PAL["fail_dark"]}" stroke="{PAL["fail"]}" stroke-width="1"/>')
                parts.append(f'<text x="{tbx + 49}" y="{ty + 20}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="{PAL["fail"]}">{truncs} TRUNC</text>')
            else:
                parts.append(f'<rect x="{tbx}" y="{ty + 5}" width="98" height="22" rx="5" fill="{PAL["recessed"]}" stroke="{PAL["border"]}" stroke-width="1"/>')
                parts.append(f'<text x="{tbx + 49}" y="{ty + 20}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" fill="{PAL["muted"]}">0 trunc</text>')
        cby = ty0 + len(tax_rows) * trh + 12
        parts.append(f'<rect x="{rx + 18}" y="{cby}" width="{rw - 36}" height="70" rx="8" fill="{PAL["warn_dark"]}" stroke="{PAL["warn"]}" stroke-width="1"/>')
        parts.append(f'<text x="{rx + 32}" y="{cby + 23}" font-family="{FONT_SANS}" font-size="12.5" font-weight="800" fill="{PAL["warn"]}">REASONING TAX DIAGNOSTIC:</text>')
        parts.append(f'<text x="{rx + 32}" y="{cby + 42}" font-family="{FONT_SANS}" font-size="11.5" fill="{PAL["text"]}">Candidate reasoning share: {ag["candidate"]["reasoning_share_pct"]:.1f}% vs Baseline: {ag["baseline"]["reasoning_share_pct"]:.1f}%.</text>')
        parts.append(f'<text x="{rx + 32}" y="{cby + 59}" font-family="{FONT_SANS}" font-size="11.5" fill="{PAL["text"]}">Truncations: {ag["candidate"]["truncations_total"]} vs {ag["baseline"]["truncations_total"]} (reasoning_off={m["cand_reasoning_off_value"]!r} vs {m["base_reasoning_off_value"]!r}).</text>')
    else:
        parts.append(f'<text x="{rx + 20}" y="{ry0 + 32}" font-family="{FONT_SANS}" font-size="16" font-weight="800" fill="{PAL["text"]}">Completion Token Volume &amp; Truncation Guard</text>')
        parts.append(f'<text x="{rx + 20}" y="{ry0 + 52}" font-family="{FONT_SANS}" font-size="12" fill="{PAL["muted"]}">Zero-thinking parity active — comparing median output tokens &amp; truncation counts</text>')
        parts.append(f'<rect x="{rx + 20}" y="{ry0 + 66}" width="12" height="12" rx="2" fill="{PAL["cand"]}"/>')
        parts.append(f'<text x="{rx + 38}" y="{ry0 + 77}" font-family="{FONT_SANS}" font-size="11.5" fill="{PAL["text"]}">{esc(m["cand_short"])} tokens</text>')
        parts.append(f'<rect x="{rx + 185}" y="{ry0 + 66}" width="12" height="12" rx="2" fill="{PAL["base"]}"/>')
        parts.append(f'<text x="{rx + 203}" y="{ry0 + 77}" font-family="{FONT_SANS}" font-size="11.5" fill="{PAL["text"]}">{esc(m["base_short"])} tokens</text>')
        parts.append(f'<text x="{rx + rw - 20}" y="{ry0 + 77}" text-anchor="end" font-family="{FONT_MONO}" font-size="11" fill="{PAL["pass"]}">Reasoning: {ag["candidate"]["reasoning_share_pct"]:.1f}% vs {ag["baseline"]["reasoning_share_pct"]:.1f}%</text>')
        max_tok = max(100, max(max(r[3], r[4]) for r in tax_rows)) * 1.15
        for idx, (lbl, _rp, truncs, cc, cb) in enumerate(tax_rows):
            ty = ty0 + idx * trh
            parts.append(f'<text x="{bar_x - 10}" y="{ty + 21}" text-anchor="end" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="{PAL["text"]}">{esc(lbl)}</text>')
            parts.append(f'<rect x="{bar_x}" y="{ty + 4}" width="{bar_w}" height="24" rx="4" fill="{PAL["recessed"]}"/>')
            wc = max(2.0, (cc / max_tok) * (bar_w - 58))
            wb = max(2.0, (cb / max_tok) * (bar_w - 58))
            parts.append(f'<rect x="{bar_x}" y="{ty + 6}" width="{wc:.1f}" height="9" rx="2" fill="{PAL["cand"]}"/>')
            parts.append(f'<text x="{bar_x + wc + 5:.1f}" y="{ty + 14}" font-family="{FONT_MONO}" font-size="9.5" fill="{PAL["cand"]}">{cc}</text>')
            parts.append(f'<rect x="{bar_x}" y="{ty + 17}" width="{wb:.1f}" height="9" rx="2" fill="{PAL["base"]}"/>')
            parts.append(f'<text x="{bar_x + wb + 5:.1f}" y="{ty + 25}" font-family="{FONT_MONO}" font-size="9.5" fill="{PAL["base"]}">{cb}</text>')
            tbx = bar_x + bar_w + 10
            if truncs > 0:
                parts.append(f'<rect x="{tbx}" y="{ty + 5}" width="98" height="22" rx="5" fill="{PAL["fail_dark"]}" stroke="{PAL["fail"]}" stroke-width="1"/>')
                parts.append(f'<text x="{tbx + 49}" y="{ty + 20}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="{PAL["fail"]}">{truncs} TRUNC</text>')
            else:
                parts.append(f'<rect x="{tbx}" y="{ty + 5}" width="98" height="22" rx="5" fill="{PAL["pass_dark"]}" stroke="{PAL["pass"]}" stroke-width="1"/>')
                parts.append(f'<text x="{tbx + 49}" y="{ty + 20}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="{PAL["pass"]}">0 trunc</text>')
        cby = ty0 + len(tax_rows) * trh + 12
        parts.append(f'<rect x="{rx + 18}" y="{cby}" width="{rw - 36}" height="70" rx="8" fill="{PAL["pass_dark"]}" stroke="{PAL["pass"]}" stroke-width="1"/>')
        parts.append(f'<text x="{rx + 32}" y="{cby + 23}" font-family="{FONT_SANS}" font-size="12.5" font-weight="800" fill="{PAL["pass"]}">ZERO-THINKING TOKEN BUDGET HEALTHY:</text>')
        parts.append(f'<text x="{rx + 32}" y="{cby + 42}" font-family="{FONT_SANS}" font-size="11.5" fill="{PAL["text"]}">Total output tokens: {ag["candidate"]["completion_tokens_total"]:,} vs {ag["baseline"]["completion_tokens_total"]:,} ({ag["candidate"]["usable_output_share_pct"]:.1f}% usable).</text>')
        parts.append(f'<text x="{rx + 32}" y="{cby + 59}" font-family="{FONT_SANS}" font-size="11.5" fill="{PAL["text"]}">Truncations: {ag["candidate"]["truncations_total"]} vs {ag["baseline"]["truncations_total"]} across {ag["candidate"]["total_calls"]} instrumented calls.</text>')

    parts.extend(_svg_footer(s, W, H, f"Apprentice Immutable Baseline · Speed Rel % = (Baseline/Candidate - 1)*100%"))
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def render_chart2(s: dict[str, Any], out_svg: Path) -> None:
    W, H = 1600, 1080
    m = s["meta"]
    acc_rel = s["category_rollups"]["Accuracy & Reliability"]["rel_perf_pct"]
    parts = _svg_header(
        s, W, H,
        f"Chart 2 — Efficiency, Multi-Slot Scaling & Accuracy ({m['cand_short']} vs {m['base_short']})",
        "Quota wire savings, frontier-weighted draft tokens, 2-slot speedup, grounding VRF %, bug recall & draft pass rates",
        f"ACCURACY: {fmt_pct(acc_rel)} REL",
        PAL["fail"] if acc_rel < -5.0 else (PAL["pass"] if acc_rel >= 5.0 else PAL["neutral"]),
    )

    # Panel A: Accuracy & Grounding Truth
    ax, ay, aw, ah = 36, 132, 760, 495
    parts.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="12" fill="{PAL["card"]}" stroke="{PAL["border"]}" stroke-width="1"/>')
    parts.append(f'<text x="{ax + 20}" y="{ay + 30}" font-family="{FONT_SANS}" font-size="16" font-weight="800" fill="{PAL["text"]}">A. Accuracy, Grounding &amp; Truth (0% – 100%, higher is better)</text>')
    parts.append(f'<text x="{ax + 20}" y="{ay + 49}" font-family="{FONT_SANS}" font-size="11.5" fill="{PAL["muted"]}">Mean recall across all cold trials · Flat Rel % vs Baseline on right</text>')

    s1r = s["section1_rollups"]
    s2 = s["section2_reviews"]
    s4r = s["section4_rollups"]
    ag = s["aggregates"]
    acc_rows = [
        ("All-Reads Rubric Recall (10)", s1r["rubric_mean_pct"]["candidate"], s1r["rubric_mean_pct"]["baseline"], s1r["rubric_mean_pct"]["rel_perf_pct"]),
        ("Conceptual Reads (OV03/3b/04)", s1r["conceptual_rubric_pct"]["candidate"], s1r["conceptual_rubric_pct"]["baseline"], s1r["conceptual_rubric_pct"]["rel_perf_pct"]),
        ("Read Grounding VRF % (mean)", s1r["vrf_mean_pct"]["candidate"], s1r["vrf_mean_pct"]["baseline"], s1r["vrf_mean_pct"]["rel_perf_pct"]),
        ("OV11 12-File Bug Recall", s2["OV11_bug_recall_mean_pct"]["candidate"], s2["OV11_bug_recall_mean_pct"]["baseline"], s2["OV11_bug_recall_mean_pct"]["rel_perf_pct"]),
        ("REV_REAL 29 KB Bug Recall", s2["REV_REAL_bug_recall_mean_pct"]["candidate"], s2["REV_REAL_bug_recall_mean_pct"]["baseline"], s2["REV_REAL_bug_recall_mean_pct"]["rel_perf_pct"]),
        ("Clean-File Specificity (0 FP)", s2["combined_clean_spec_pct"]["candidate"], s2["combined_clean_spec_pct"]["baseline"], s2["combined_clean_spec_pct"]["rel_perf_pct"]),
        ("Draft Final Pass Rate (DR01–03)", s4r["pass_rate_pct"]["candidate"], s4r["pass_rate_pct"]["baseline"], s4r["pass_rate_pct"]["rel_perf_pct"]),
        ("Draft 1st-Pass Rate (DR01–03)", s4r["first_pass_pct"]["candidate"], s4r["first_pass_pct"]["baseline"], s4r["first_pass_pct"]["rel_perf_pct"]),
        ("Zero-Truncation Call Rate", ag["candidate"]["trunc_free_pct"], ag["baseline"]["trunc_free_pct"], calc_rel(ag["candidate"]["trunc_free_pct"], ag["baseline"]["trunc_free_pct"], True)["rel_perf_pct"]),
    ]
    px0, pw, py0, rh = ax + 225, 360, ay + 68, 44.0
    parts.append(f'<rect x="{px0}" y="{py0 - 4}" width="{pw}" height="{len(acc_rows)*rh + 6}" rx="6" fill="{PAL["recessed"]}"/>')
    for pct in (0, 25, 50, 75, 100):
        gx = px0 + (pct / 100.0) * pw
        parts.append(f'<line x1="{gx:.1f}" y1="{py0 - 4}" x2="{gx:.1f}" y2="{py0 + len(acc_rows)*rh + 2}" stroke="{PAL["grid"]}" stroke-width="1"/>')
        parts.append(f'<text x="{gx:.1f}" y="{py0 + len(acc_rows)*rh + 19}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" fill="{PAL["muted"]}">{pct}%</text>')
    for idx, (lbl, vc, vb, rel) in enumerate(acc_rows):
        ry = py0 + idx * rh
        parts.append(f'<text x="{px0 - 10}" y="{ry + 25}" text-anchor="end" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{PAL["text"]}">{esc(lbl)}</text>')
        bw_c = max(2.0, (vc / 100.0) * pw)
        bw_b = max(2.0, (vb / 100.0) * pw)
        parts.append(f'<rect x="{px0}" y="{ry + 7}" width="{bw_c:.1f}" height="12" rx="3" fill="{PAL["cand"]}"/>')
        parts.append(f'<text x="{px0 + bw_c + 5:.1f}" y="{ry + 17}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{PAL["cand"]}">{vc:.1f}%</text>')
        parts.append(f'<rect x="{px0}" y="{ry + 22}" width="{bw_b:.1f}" height="12" rx="3" fill="{PAL["base"]}"/>')
        parts.append(f'<text x="{px0 + bw_b + 5:.1f}" y="{ry + 32}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{PAL["base"]}">{vb:.1f}%</text>')
        bg_p, fg_p = _pill_color(rel)
        bx = ax + aw - 96
        parts.append(f'<rect x="{bx}" y="{ry + 9}" width="80" height="22" rx="5" fill="{bg_p}" stroke="{fg_p}" stroke-width="1"/>')
        parts.append(f'<text x="{bx + 40}" y="{ry + 24}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="{fg_p}">{esc(fmt_pct(rel))}</text>')

    # Panel B: Quota Efficiency & Slim Wire Savings
    bx0, by0, bw0, bh0 = 816, 132, 748, 495
    parts.append(f'<rect x="{bx0}" y="{by0}" width="{bw0}" height="{bh0}" rx="12" fill="{PAL["card"]}" stroke="{PAL["border"]}" stroke-width="1"/>')
    parts.append(f'<text x="{bx0 + 20}" y="{by0 + 30}" font-family="{FONT_SANS}" font-size="16" font-weight="800" fill="{PAL["text"]}">B. Quota Efficiency: Slim Wire Savings &amp; Weighted Tokens</text>')
    parts.append(f'<text x="{bx0 + 20}" y="{by0 + 49}" font-family="{FONT_SANS}" font-size="11.5" fill="{PAL["muted"]}">MCP wire compression (vs native Read) &amp; frontier-weighted draft savings</text>')

    r_map = {r["key"]: r for r in s["section1_reads"]}
    eff_rows = [
        ("OV01 Exact (50 KB)", r_map["OV01_exact_symbols"]["save_cand"], r_map["OV01_exact_symbols"]["save_base"], r_map["OV01_exact_symbols"]["save_rel"]["rel_perf_pct"], f"{r_map['OV01_exact_symbols']['wire_cand']:.0f}B vs {r_map['OV01_exact_symbols']['wire_base']:.0f}B"),
        ("OV02 Tables (~9 KB)", r_map["OV02_hardware_tables"]["save_cand"], r_map["OV02_hardware_tables"]["save_base"], r_map["OV02_hardware_tables"]["save_rel"]["rel_perf_pct"], f"{r_map['OV02_hardware_tables']['wire_cand']:.0f}B vs {r_map['OV02_hardware_tables']['wire_base']:.0f}B"),
        ("OV07 4-Task (50 KB)", r_map["OV07_tasks_2slot"]["save_cand"], r_map["OV07_tasks_2slot"]["save_base"], r_map["OV07_tasks_2slot"]["save_rel"]["rel_perf_pct"], f"{r_map['OV07_tasks_2slot']['wire_cand']:.0f}B vs {r_map['OV07_tasks_2slot']['wire_base']:.0f}B"),
        ("OV10b Diff (83 KB)", r_map["OV10b_diff_80kb"]["save_cand"], r_map["OV10b_diff_80kb"]["save_base"], r_map["OV10b_diff_80kb"]["save_rel"]["rel_perf_pct"], f"{r_map['OV10b_diff_80kb']['wire_cand']:.0f}B vs {r_map['OV10b_diff_80kb']['wire_base']:.0f}B"),
        ("EXT04 Dist (158 KB)", r_map["EXT04_158kb_distant_diff"]["save_cand"], r_map["EXT04_158kb_distant_diff"]["save_base"], r_map["EXT04_158kb_distant_diff"]["save_rel"]["rel_perf_pct"], f"{r_map['EXT04_158kb_distant_diff']['wire_cand']:.0f}B vs {r_map['EXT04_158kb_distant_diff']['wire_base']:.0f}B"),
        ("REV_REAL PR (29 KB)", s2["REV_REAL_save_pct"]["candidate"], s2["REV_REAL_save_pct"]["baseline"], s2["REV_REAL_save_pct"]["rel_perf_pct"], f"{s2['REV_REAL_wire_bytes']['candidate']:.0f}B vs {s2['REV_REAL_wire_bytes']['baseline']:.0f}B"),
    ]
    epx0, epw, epy0, erh = bx0 + 185, 300, by0 + 68, 42.0
    parts.append(f'<rect x="{epx0}" y="{epy0 - 4}" width="{epw}" height="{len(eff_rows)*erh + 4}" rx="6" fill="{PAL["recessed"]}"/>')
    for idx, (lbl, vc, vb, rel, bnote) in enumerate(eff_rows):
        ry = epy0 + idx * erh
        parts.append(f'<text x="{epx0 - 10}" y="{ry + 24}" text-anchor="end" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="{PAL["text"]}">{esc(lbl)}</text>')
        bw_c = max(2.0, (max(0.0, vc) / 100.0) * epw)
        bw_b = max(2.0, (max(0.0, vb) / 100.0) * epw)
        parts.append(f'<rect x="{epx0}" y="{ry + 6}" width="{bw_c:.1f}" height="12" rx="3" fill="{PAL["cand"]}"/>')
        parts.append(f'<rect x="{epx0}" y="{ry + 21}" width="{bw_b:.1f}" height="12" rx="3" fill="{PAL["base"]}"/>')
        parts.append(f'<text x="{epx0 + epw + 10}" y="{ry + 16}" font-family="{FONT_MONO}" font-size="10.5" fill="{PAL["text"]}">{vc:.1f}% vs {vb:.1f}%</text>')
        parts.append(f'<text x="{epx0 + epw + 10}" y="{ry + 31}" font-family="{FONT_MONO}" font-size="10" fill="{PAL["muted"]}">{esc(bnote)}</text>')
        bg_p, fg_p = _pill_color(rel)
        bxp = bx0 + bw0 - 88
        parts.append(f'<rect x="{bxp}" y="{ry + 8}" width="72" height="22" rx="5" fill="{bg_p}" stroke="{fg_p}" stroke-width="1"/>')
        parts.append(f'<text x="{bxp + 36}" y="{ry + 23}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{fg_p}">{esc(fmt_pct(rel))}</text>')

    dy0 = epy0 + len(eff_rows) * erh + 24
    parts.append(f'<line x1="{bx0 + 20}" y1="{dy0 - 10}" x2="{bx0 + bw0 - 20}" y2="{dy0 - 10}" stroke="{PAL["border"]}" stroke-width="1"/>')
    parts.append(f'<text x="{bx0 + 20}" y="{dy0 + 10}" font-family="{FONT_SANS}" font-size="13.5" font-weight="800" fill="{PAL["text"]}">Wave 3B Draft Weighted Frontier-Equivalent Tokens Saved (median)</text>')
    max_wt = max(100.0, max(max(d["wtok_cand"], d["wtok_base"]) for d in s["section4_drafts"]) * 1.15)
    dpx0, dpw = bx0 + 185, 360
    for idx, d in enumerate(s["section4_drafts"]):
        ry = dy0 + 24 + idx * 42
        parts.append(f'<text x="{dpx0 - 10}" y="{ry + 23}" text-anchor="end" font-family="{FONT_SANS}" font-size="11.5" font-weight="600" fill="{PAL["text"]}">{esc(d["short"])}</text>')
        bw_c = max(3.0, (max(0, d["wtok_cand"]) / max_wt) * dpw)
        bw_b = max(3.0, (max(0, d["wtok_base"]) / max_wt) * dpw)
        parts.append(f'<rect x="{dpx0}" y="{ry + 5}" width="{bw_c:.1f}" height="12" rx="3" fill="{PAL["cand"]}"/>')
        parts.append(f'<text x="{dpx0 + bw_c + 6:.1f}" y="{ry + 15}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{PAL["cand"]}">+{d["wtok_cand"]:,}</text>')
        parts.append(f'<rect x="{dpx0}" y="{ry + 20}" width="{bw_b:.1f}" height="12" rx="3" fill="{PAL["base"]}"/>')
        parts.append(f'<text x="{dpx0 + bw_b + 6:.1f}" y="{ry + 30}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{PAL["base"]}">+{d["wtok_base"]:,}</text>')
        bg_p, fg_p = _pill_color(d["wtok_rel"]["rel_perf_pct"])
        bxp = bx0 + bw0 - 88
        parts.append(f'<rect x="{bxp}" y="{ry + 8}" width="72" height="22" rx="5" fill="{bg_p}" stroke="{fg_p}" stroke-width="1"/>')
        parts.append(f'<text x="{bxp + 36}" y="{ry + 23}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{fg_p}">{esc(fmt_pct(d["wtok_rel"]["rel_perf_pct"]))}</text>')

    # Panel C: Multi-Slot Parallel Scaling & Contention
    cx, cy, cw2, ch2 = 36, 648, 1528, 372
    parts.append(f'<rect x="{cx}" y="{cy}" width="{cw2}" height="{ch2}" rx="12" fill="{PAL["card"]}" stroke="{PAL["border"]}" stroke-width="1"/>')
    parts.append(f'<text x="{cx + 20}" y="{cy + 32}" font-family="{FONT_SANS}" font-size="16" font-weight="800" fill="{PAL["text"]}">C. Parallel Scaling (1-Slot vs 2-Slot) &amp; Live Contention Comparison</text>')
    parts.append(f'<text x="{cx + 20}" y="{cy + 52}" font-family="{FONT_SANS}" font-size="12" fill="{PAL["muted"]}">Speedup multiplier (higher = better) + live 2-slot wall-clock latency</text>')

    sc = s["section3_scaling"]
    sc_cards = [
        ("OV07 4-Task Batch", f"{sc['OV07_speedup']['candidate']:.2f}x", f"{sc['OV07_speedup']['baseline']:.2f}x", sc["OV07_speedup"]["rel_perf_pct"],
         f"2-slot wall: {r_map['OV07_tasks_2slot']['wall_ms_cand']/1000:.2f}s vs {r_map['OV07_tasks_2slot']['wall_ms_base']/1000:.2f}s",
         f"Speed rel: {fmt_pct(r_map['OV07_tasks_2slot']['wall_rel']['rel_perf_pct'])}"),
        ("ISO01 4-Task Scaling", f"{sc['ISO01_speedup']['candidate']:.2f}x", f"{sc['ISO01_speedup']['baseline']:.2f}x", sc["ISO01_speedup"]["rel_perf_pct"],
         f"2-slot wall: {sc['ISO01_2slot_s']['candidate']:.2f}s vs {sc['ISO01_2slot_s']['baseline']:.2f}s",
         f"ok_count: {sc['ISO01_speedup']['cand_ok']}/4 vs {sc['ISO01_speedup']['base_ok']}/4"),
        ("ISO02 3-Arm Ablation", f"{sc['ISO02_speedup']['candidate']:.2f}x", f"{sc['ISO02_speedup']['baseline']:.2f}x", sc["ISO02_speedup"]["rel_perf_pct"],
         f"Arm C wall: {sc['ISO02_armC_s']['candidate']:.2f}s vs {sc['ISO02_armC_s']['baseline']:.2f}s",
         f"Speed rel: {fmt_pct(sc['ISO02_armC_s']['rel_perf_pct'])}"),
        ("ISO04 8-File Review", f"{sc['ISO04_speedup']['candidate']:.2f}x", f"{sc['ISO04_speedup']['baseline']:.2f}x", sc["ISO04_speedup"]["rel_perf_pct"],
         f"2-slot wall: {sc['ISO04_2slot_s']['candidate']:.2f}s vs {sc['ISO04_2slot_s']['baseline']:.2f}s",
         f"Speed rel: {fmt_pct(sc['ISO04_2slot_s']['rel_perf_pct'])}"),
        ("EXT05 + DR05 Live", f"{sc['EXT05_rev_s']['candidate']:.2f}s", f"{sc['EXT05_rev_s']['baseline']:.2f}s", sc["EXT05_rev_s"]["rel_perf_pct"],
         f"DR05 slot2 read: {s4r['dr05']['slot2_read_ms']['candidate']/1000:.2f}s vs {s4r['dr05']['slot2_read_ms']['baseline']/1000:.2f}s",
         f"DR05 draft: {s4r['dr05']['draft_status_cand']} vs {s4r['dr05']['draft_status_base']}"),
    ]
    sc_w, sc_gap = 282, 19
    for idx, (title_c, vc_s, vb_s, rel, line1, line2) in enumerate(sc_cards):
        sx, sy = cx + 20 + idx * (sc_w + sc_gap), cy + 72
        bg_p, fg_p = _pill_color(rel)
        parts.append(f'<rect x="{sx}" y="{sy}" width="{sc_w}" height="278" rx="10" fill="{PAL["recessed"]}" stroke="{PAL["border"]}" stroke-width="1"/>')
        parts.append(f'<text x="{sx + 16}" y="{sy + 28}" font-family="{FONT_SANS}" font-size="13.5" font-weight="800" fill="{PAL["text"]}">{esc(title_c)}</text>')
        parts.append(f'<rect x="{sx + sc_w - 86}" y="{sy + 12}" width="72" height="24" rx="6" fill="{bg_p}" stroke="{fg_p}" stroke-width="1"/>')
        parts.append(f'<text x="{sx + sc_w - 50}" y="{sy + 28}" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="{fg_p}">{esc(fmt_pct(rel))}</text>')
        if idx < 4:
            v_c_num = float(vc_s.replace("x", ""))
            v_b_num = float(vb_s.replace("x", ""))
            max_v = max(2.2, v_c_num, v_b_num)
        else:
            v_c_num = sc["EXT05_rev_s"]["candidate"]
            v_b_num = sc["EXT05_rev_s"]["baseline"]
            max_v = max(5.0, v_c_num, v_b_num) * 1.15
        bar_base_y, max_bh = sy + 188, 115.0
        bh_c = max(8.0, (v_c_num / max_v) * max_bh)
        bh_b = max(8.0, (v_b_num / max_v) * max_bh)
        parts.append(f'<line x1="{sx + 24}" y1="{bar_base_y}" x2="{sx + sc_w - 24}" y2="{bar_base_y}" stroke="{PAL["border"]}" stroke-width="1"/>')
        parts.append(f'<rect x="{sx + 52}" y="{bar_base_y - bh_c:.1f}" width="64" height="{bh_c:.1f}" rx="4" fill="{PAL["cand"]}"/>')
        parts.append(f'<text x="{sx + 84}" y="{bar_base_y - bh_c - 7:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="13" font-weight="800" fill="{PAL["cand"]}">{esc(vc_s)}</text>')
        parts.append(f'<text x="{sx + 84}" y="{bar_base_y + 16}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10" fill="{PAL["muted"]}">{esc(m["cand_short"])}</text>')
        parts.append(f'<rect x="{sx + 162}" y="{bar_base_y - bh_b:.1f}" width="64" height="{bh_b:.1f}" rx="4" fill="{PAL["base"]}"/>')
        parts.append(f'<text x="{sx + 194}" y="{bar_base_y - bh_b - 7:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="13" font-weight="800" fill="{PAL["base"]}">{esc(vb_s)}</text>')
        parts.append(f'<text x="{sx + 194}" y="{bar_base_y + 16}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10" fill="{PAL["muted"]}">{esc(m["base_short"])}</text>')
        parts.append(f'<text x="{sx + 16}" y="{sy + 236}" font-family="{FONT_MONO}" font-size="10.8" fill="{PAL["text"]}">{esc(line1)}</text>')
        parts.append(f'<text x="{sx + 16}" y="{sy + 256}" font-family="{FONT_MONO}" font-size="10.8" fill="{PAL["muted"]}">{esc(line2)}</text>')

    parts.extend(_svg_footer(s, W, H, f"Apprentice Immutable Baseline · All % relative to Baseline ({m['base_short']}) = 0.0%"))
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def render_chart3(s: dict[str, Any], out_svg: Path) -> None:
    W, H = 1600, 1185
    m = s["meta"]
    ops_rel = s["overall_composite"]["operational_4cat_rel_perf_pct"]
    all5_rel = s["overall_composite"]["all_5cat_rel_perf_pct"]
    gate = s["regression_gate"]
    gate_col = PAL["pass"] if gate["status"] == "PASS" else (PAL["warn"] if gate["status"] == "WARN" else PAL["fail"])
    parts = _svg_header(
        s, W, H,
        f"Chart 3 — Flat % Relative Performance Scorecard ({m['cand_short']} vs {m['base_short']})",
        f"Baseline ({m['base_label']}) = 0.0% (100% Index) · RIGHT (+green) = Candidate outperforms · LEFT (-crimson) = Candidate underperforms",
        f"GATE: {gate['status']} ({fmt_pct(ops_rel)})",
        gate_col,
    )

    mx, my, mw, mh = 36, 132, 1070, 992
    parts.append(f'<rect x="{mx}" y="{my}" width="{mw}" height="{mh}" rx="12" fill="{PAL["card"]}" stroke="{PAL["border"]}" stroke-width="1"/>')
    parts.append(f'<text x="{mx + 20}" y="{my + 30}" font-family="{FONT_SANS}" font-size="15.5" font-weight="800" fill="{PAL["text"]}">All 21 Core Benchmarks — Polarity-Normalized Flat % Relative Performance</text>')
    parts.append(f'<text x="{mx + 20}" y="{my + 49}" font-family="{FONT_SANS}" font-size="11.5" fill="{PAL["muted"]}">Higher-is-better: (Candidate/Baseline - 1) · Lower-is-better (wall/wire/VRAM): (Baseline/Candidate - 1) speed/efficiency basis</text>')

    items = s["scorecard_items"]
    vals_valid = [it["rel_perf_pct"] for it in items if it["rel_perf_pct"] is not None]
    max_pos = max(50.0, math.ceil(max(vals_valid + [20.0]) / 25.0) * 25.0)
    min_neg = min(-50.0, max(-100.0, math.floor(min(vals_valid + [-20.0]) / 25.0) * 25.0))
    span = max_pos - min_neg

    label_x, plot_x0, plot_w = mx + 258, mx + 268, 575
    zero_x = plot_x0 + ((-min_neg) / span) * plot_w
    raw_col_x = plot_x0 + plot_w + 18

    y_cursor = my + 74
    row_positions: list[tuple[str, Any, float]] = []
    last_g = None
    for it in items:
        if it["group"] != last_g:
            if last_g is not None:
                y_cursor += 8
            row_positions.append(("group", it["group"], y_cursor))
            y_cursor += 24
            last_g = it["group"]
        row_positions.append(("item", it, y_cursor))
        y_cursor += 35.5

    plot_top, plot_bot = my + 66, y_cursor + 6
    parts.append(f'<rect x="{plot_x0}" y="{plot_top}" width="{plot_w}" height="{plot_bot - plot_top}" rx="6" fill="{PAL["recessed"]}"/>')

    step = 25 if span <= 225 else 50
    tick = int(min_neg)
    while tick <= int(max_pos):
        gx = plot_x0 + ((tick - min_neg) / span) * plot_w
        is_zero = (tick == 0)
        col = PAL["base"] if is_zero else PAL["grid"]
        sw = "2" if is_zero else "1"
        dash = "" if is_zero else ' stroke-dasharray="3,3"'
        parts.append(f'<line x1="{gx:.1f}" y1="{plot_top}" x2="{gx:.1f}" y2="{plot_bot}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        lbl_t = "0% (Base)" if is_zero else f"{tick:+d}%"
        parts.append(f'<text x="{gx:.1f}" y="{plot_bot + 18}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="{"800" if is_zero else "400"}" fill="{PAL["base"] if is_zero else PAL["muted"]}">{lbl_t}</text>')
        tick += step

    parts.append(f'<text x="{raw_col_x}" y="{plot_top - 4}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{PAL["muted"]}">CAND vs BASE</text>')

    for kind, obj, yp in row_positions:
        if kind == "group":
            parts.append(f'<text x="{mx + 20}" y="{yp + 14}" font-family="{FONT_SANS}" font-size="11.5" font-weight="800" fill="{PAL["warn"]}">{esc(obj.upper())}</text>')
            parts.append(f'<line x1="{mx + 20}" y1="{yp + 19}" x2="{plot_x0 - 10}" y2="{yp + 19}" stroke="{PAL["border"]}" stroke-width="1"/>')
        else:
            it = obj
            rel = it["rel_perf_pct"]
            parts.append(f'<text x="{label_x}" y="{yp + 20}" text-anchor="end" font-family="{FONT_SANS}" font-size="12" font-weight="600" fill="{PAL["text"]}">{esc(it["label"])}</text>')
            if rel is not None:
                clamped = max(min_neg, min(max_pos, rel))
                bar_end_x = plot_x0 + ((clamped - min_neg) / span) * plot_w
                if rel > 0.5:
                    bx, bw, col, tx, anchor = zero_x, max(3.0, bar_end_x - zero_x), PAL["pass"], bar_end_x + 6, "start"
                elif rel < -0.5:
                    bx, bw, col, tx, anchor = bar_end_x, max(3.0, zero_x - bar_end_x), PAL["fail"], bar_end_x - 6, "end"
                else:
                    bx, bw, col, tx, anchor = zero_x - 2, 4.0, PAL["neutral"], zero_x + 8, "start"
                parts.append(f'<rect x="{bx:.1f}" y="{yp + 6}" width="{bw:.1f}" height="18" rx="3" fill="{col}"/>')
                if anchor == "end" and tx < plot_x0 + 52:
                    tx, anchor, lbl_col = bx + 6, "start", "#FFFFFF"
                elif anchor == "start" and tx > plot_x0 + plot_w - 52:
                    tx, anchor, lbl_col = bx + bw - 6, "end", "#141417"
                else:
                    lbl_col = col
                parts.append(f'<text x="{tx:.1f}" y="{yp + 19}" text-anchor="{anchor}" font-family="{FONT_MONO}" font-size="11" font-weight="800" fill="{lbl_col}">{esc(fmt_pct(rel))}</text>')
            parts.append(f'<text x="{raw_col_x}" y="{yp + 19}" font-family="{FONT_MONO}" font-size="10.5" fill="{PAL["muted"]}">{esc(it["cand_disp"])} vs {esc(it["base_disp"])}</text>')

    # Right Panel: Category Rollups & Verdict
    rx, ry, rw, rh = 1126, 132, 438, 992
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="12" fill="{PAL["card"]}" stroke="{PAL["border"]}" stroke-width="1"/>')
    parts.append(f'<text x="{rx + 20}" y="{ry + 32}" font-family="{FONT_SANS}" font-size="16" font-weight="800" fill="{PAL["text"]}">Category Rollups &amp; Verdict</text>')
    parts.append(f'<text x="{rx + 20}" y="{ry + 52}" font-family="{FONT_SANS}" font-size="11.5" fill="{PAL["muted"]}">Mean flat % relative performance per domain</text>')

    cy_cur = ry + 72
    for cat, cv in s["category_rollups"].items():
        rel, idx_p = cv["rel_perf_pct"], cv["index_pct"]
        _, fg_p = _pill_color(rel)
        parts.append(f'<rect x="{rx + 18}" y="{cy_cur}" width="{rw - 36}" height="82" rx="9" fill="{PAL["recessed"]}" stroke="{fg_p}" stroke-width="1.2"/>')
        parts.append(f'<text x="{rx + 32}" y="{cy_cur + 26}" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="{PAL["text"]}">{esc(cat)}</text>')
        parts.append(f'<text x="{rx + 32}" y="{cy_cur + 56}" font-family="{FONT_MONO}" font-size="23" font-weight="800" fill="{fg_p}">{esc(fmt_pct(rel))}</text>')
        parts.append(f'<text x="{rx + 32}" y="{cy_cur + 73}" font-family="{FONT_MONO}" font-size="10.5" fill="{PAL["muted"]}">Index: {idx_p:.1f}% of Baseline ({cv["n_metrics"]} metrics)</text>')
        gx0, gw = rx + 250, 148
        g_zero = gx0 + gw * 0.5
        parts.append(f'<rect x="{gx0}" y="{cy_cur + 40}" width="{gw}" height="12" rx="4" fill="{PAL["card"]}"/>')
        parts.append(f'<line x1="{g_zero:.1f}" y1="{cy_cur + 35}" x2="{g_zero:.1f}" y2="{cy_cur + 57}" stroke="{PAL["base"]}" stroke-width="1.5"/>')
        frac = max(-1.0, min(1.0, rel / 100.0))
        if frac >= 0:
            parts.append(f'<rect x="{g_zero:.1f}" y="{cy_cur + 40}" width="{max(2.0, frac * (gw/2)):.1f}" height="12" rx="3" fill="{PAL["pass"]}"/>')
        else:
            w_neg = max(2.0, abs(frac) * (gw/2))
            parts.append(f'<rect x="{g_zero - w_neg:.1f}" y="{cy_cur + 40}" width="{w_neg:.1f}" height="12" rx="3" fill="{PAL["fail"]}"/>')
        cy_cur += 94

    vy = cy_cur + 8
    v_bg = PAL["pass_dark"] if gate["status"] == "PASS" else (PAL["warn_dark"] if gate["status"] == "WARN" else PAL["fail_dark"])
    parts.append(f'<rect x="{rx + 18}" y="{vy}" width="{rw - 36}" height="162" rx="10" fill="{v_bg}" stroke="{gate_col}" stroke-width="1.8"/>')
    parts.append(f'<text x="{rx + 32}" y="{vy + 28}" font-family="{FONT_SANS}" font-size="12" font-weight="800" fill="{PAL["text"]}">OPERATIONAL COMPOSITE · GATE: {gate["status"]}</text>')
    parts.append(f'<text x="{rx + 32}" y="{vy + 70}" font-family="{FONT_MONO}" font-size="34" font-weight="800" fill="{gate_col}">{esc(fmt_pct(ops_rel))}</text>')
    parts.append(f'<text x="{rx + 215}" y="{vy + 64}" font-family="{FONT_MONO}" font-size="14" font-weight="700" fill="{PAL["text"]}">({s["overall_composite"]["operational_4cat_index_pct"]:.1f}% Index)</text>')
    parts.append(f'<line x1="{rx + 32}" y1="{vy + 88}" x2="{rx + rw - 32}" y2="{vy + 88}" stroke="{PAL["border"]}" stroke-width="1"/>')
    parts.append(f'<text x="{rx + 32}" y="{vy + 112}" font-family="{FONT_MONO}" font-size="11.5" fill="{PAL["text"]}">All-5-Category Mean (incl. silicon): {esc(fmt_pct(all5_rel))}</text>')
    if gate["status"] == "PASS" and ops_rel >= 2.0:
        verdict_line = f"CANDIDATE LEADS: {m['cand_short']} (+{ops_rel:.1f}%)"
    elif gate["status"] == "PASS":
        verdict_line = f"PARITY / PASS: {m['cand_short']} meets baseline"
    elif gate["status"] == "WARN":
        verdict_line = f"CAUTION: Soft warning ({fmt_pct(ops_rel)})"
    else:
        verdict_line = f"REGRESSION / BASELINE LEADS: {m['base_short']}"
    parts.append(f'<text x="{rx + 32}" y="{vy + 134}" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="{gate_col}">{esc(verdict_line)}</text>')
    parts.append(f'<text x="{rx + 32}" y="{vy + 152}" font-family="{FONT_SANS}" font-size="11" fill="{PAL["muted"]}">Hard fails: {len(gate["hard_failures"])} · Soft warnings: {len(gate["warnings"])}</text>')

    ny = vy + 178
    parts.append(f'<rect x="{rx + 18}" y="{ny}" width="{rw - 36}" height="{ry + rh - ny - 18}" rx="10" fill="{PAL["recessed"]}" stroke="{PAL["border"]}" stroke-width="1"/>')
    parts.append(f'<text x="{rx + 32}" y="{ny + 26}" font-family="{FONT_SANS}" font-size="12.5" font-weight="800" fill="{PAL["warn"]}">AUTOMATED DIAGNOSTICS</text>')
    s0 = s["section0_silicon"]
    ag = s["aggregates"]
    s1r = s["section1_rollups"]
    s2 = s["section2_reviews"]
    s4r = s["section4_rollups"]
    vc_s = f"{s0['vram_used_gib']['candidate']:.2f}" if s0["vram_used_gib"]["candidate"] is not None else "N/A"
    vb_s = f"{s0['vram_used_gib']['baseline']:.2f}" if s0["vram_used_gib"]["baseline"] is not None else "N/A"
    notes = [
        f"1. Silicon: pp {fmt_pct(s0['pp_tok_s']['rel_perf_pct'])}, tg {fmt_pct(s0['tg_tok_s']['rel_perf_pct'])},",
        f"   VRAM {vc_s} vs {vb_s} GiB ({fmt_pct(s0['vram_used_gib']['rel_perf_pct'])}).",
        f"2. Suite wall: {s0['total_suite_s']['candidate']:.0f}s vs {s0['total_suite_s']['baseline']:.0f}s ({fmt_pct(s0['total_suite_s']['rel_perf_pct'])} speed).",
        f"3. Truth: VRF {s1r['vrf_mean_pct']['candidate']:.1f}%, Bug {s2['combined_bug_recall_pct']['candidate']:.1f}%,",
        f"   Drafts {s4r['pass_rate_pct']['candidate']:.1f}% pass ({s4r['first_pass_pct']['candidate']:.1f}% 1st-pass).",
        f"4. Tokens: think {ag['candidate']['reasoning_share_pct']:.1f}% vs {ag['baseline']['reasoning_share_pct']:.1f}%,",
        f"   truncations {ag['candidate']['truncations_total']} vs {ag['baseline']['truncations_total']}.",
    ]
    for hf in gate["hard_failures"][:2]:
        notes.append(f"! FAIL: {hf[:44]}")
    for ni, line in enumerate(notes[:9]):
        col = PAL["fail"] if line.startswith("!") else (PAL["text"] if line[0].isdigit() else PAL["muted"])
        parts.append(f'<text x="{rx + 32}" y="{ny + 48 + ni * 17}" font-family="{FONT_MONO}" font-size="10.5" fill="{col}">{esc(line)}</text>')

    parts.extend(_svg_footer(s, W, H, "Apprentice Immutable Baseline · Polarity-Normalized Flat % Relative Performance"))
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def rasterize_svg(svg_path: Path, png_path: Path, width: int = 2400) -> bool:
    if not shutil.which("rsvg-convert"):
        return False
    p = subprocess.run(["rsvg-convert", "-w", str(width), "-o", str(png_path), str(svg_path)], capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"rsvg-convert failed on {svg_path}: {p.stderr}")
    return True


def print_console_report(summary: dict[str, Any]) -> None:
    m = summary["meta"]
    s0 = summary["section0_silicon"]
    ag = summary["aggregates"]
    s1r = summary["section1_rollups"]
    s2 = summary["section2_reviews"]
    s4r = summary["section4_rollups"]
    gate = summary["regression_gate"]

    print(f"\n{'=' * 78}")
    print(f"  APPRENTICE BENCHMARK COMPARISON  [GATE: {gate['status']}]")
    print(f"  Candidate : {m['cand_label']} (HEAD {m['cand_git_head']})")
    print(f"  Baseline  : {m['base_label']} (HEAD {m['base_git_head']})  [= 0.0% / 100.0% Index]")
    diff_tags: list[str] = []
    if m.get("vram_gpu_mismatch"):
        diff_tags.append(
            f"GPU {m.get('cand_vram_card') or '?'}({m.get('cand_vram_total_gib') or '?'} GiB) "
            f"vs {m.get('base_vram_card') or '?'}({m.get('base_vram_total_gib') or '?'} GiB)"
        )
    if m.get("model_mismatch"):
        diff_tags.append(f"model {m.get('cand_model')} vs {m.get('base_model')}")
    elif m.get("quant_mismatch"):
        diff_tags.append(f"quant {m.get('cand_quant')} vs {m.get('base_quant')}")
    if m.get("slots_mismatch"):
        diff_tags.append(f"slots {m.get('cand_slots')} vs {m.get('base_slots')}")
    if diff_tags:
        print(f"  [CROSS-HARDWARE / CONFIG NOTE] Comparing different setups: {'; '.join(diff_tags)}")
    print(f"{'=' * 78}")
    print(f"  {'Metric':<34} {'Candidate':>13} {'Baseline':>13} {'Flat Rel %':>11}")
    print(f"  {'-' * 73}")
    for it in summary["scorecard_items"]:
        print(f"  {it['label']:<34} {it['cand_disp']:>13} {it['base_disp']:>13} {fmt_pct(it['rel_perf_pct']):>11}")
    print(f"  {'-' * 73}")
    print("  CATEGORY ROLLUPS (Mean Flat % Relative Performance):")
    for cat, cv in summary["category_rollups"].items():
        print(f"    {cat:<30} {fmt_pct(cv['rel_perf_pct']):>9}  (Index: {cv['index_pct']:.1f}%)")
    oc = summary["overall_composite"]
    print(f"  {'-' * 73}")
    print(f"  {'OPERATIONAL 4-CAT COMPOSITE':<32} {fmt_pct(oc['operational_4cat_rel_perf_pct']):>9}  (Index: {oc['operational_4cat_index_pct']:.1f}%)")
    print(f"  {'ALL-5-CAT COMPOSITE':<32} {fmt_pct(oc['all_5cat_rel_perf_pct']):>9}  (Index: {oc['all_5cat_index_pct']:.1f}%)")
    print(
        f"  Tokens & Health: think={ag['candidate']['reasoning_share_pct']:.1f}% vs {ag['baseline']['reasoning_share_pct']:.1f}% | "
        f"trunc={ag['candidate']['truncations_total']} vs {ag['baseline']['truncations_total']} | "
        f"VRF={s1r['vrf_mean_pct']['candidate']:.1f}% | Bugs={s2['combined_bug_recall_pct']['candidate']:.1f}% | "
        f"Drafts={s4r['pass_rate_pct']['candidate']:.1f}% | Suite={s0['total_suite_s']['candidate']:.1f}s vs {s0['total_suite_s']['baseline']:.1f}s"
    )
    if gate["hard_failures"]:
        print("  HARD FAILURES:")
        for hf in gate["hard_failures"]:
            print(f"    - [FAIL] {hf}")
    if gate["warnings"]:
        print("  WARNINGS:")
        for w in gate["warnings"]:
            print(f"    - [WARN] {w}")
    print(f"{'=' * 78}\n")


def run_comparison(
    cand_path: Path,
    base_path: Path,
    *,
    out_dir: Path | None = None,
    charts: bool = False,
    cand_label: str = "",
    base_label: str = "",
    fail_on_regression: bool = False,
) -> tuple[dict[str, Any], int]:
    cand = json.loads(cand_path.read_text(encoding="utf-8"))
    base = json.loads(base_path.read_text(encoding="utf-8"))
    summary = analyze(cand, base, cand_label=cand_label, base_label=base_label)
    print_console_report(summary)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        sum_p = out_dir / "comparison_summary.json"
        sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        led_p = out_dir / "metrics_ledger.txt"
        write_metrics_ledger(summary, led_p)
        print(f"Wrote comparison JSON : {sum_p}")
        print(f"Wrote metrics ledger  : {led_p}")
        if charts:
            chart_specs = [
                ("chart1_speed_wallclock_reasoning", render_chart1),
                ("chart2_efficiency_accuracy_comparison", render_chart2),
                ("chart3_flat_relative_performance_scorecard", render_chart3),
            ]
            has_rsvg = bool(shutil.which("rsvg-convert"))
            for stem, fn in chart_specs:
                svg_p = out_dir / f"{stem}.svg"
                fn(summary, svg_p)
                if has_rsvg:
                    png_p = out_dir / f"{stem}.png"
                    rasterize_svg(svg_p, png_p, width=2400)
                    print(f"Rendered chart        : {png_p} ({png_p.stat().st_size:,} bytes)")
                else:
                    print(f"Rendered chart (SVG)  : {svg_p} (SVG works natively; optional PNG via rsvg-convert: apt librsvg2-bin / brew librsvg)")

    rc = 1 if (fail_on_regression and summary["regression_gate"]["status"] == "FAIL") else 0
    return summary, rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare two Apprentice benchmark JSON receipts with flat %% relative performance.")
    ap.add_argument("--candidate", required=True, help="Candidate benchmark JSON receipt.")
    ap.add_argument("--baseline", required=True, help="Baseline benchmark JSON receipt (= 0.0%% / 100.0%% Index).")
    ap.add_argument("--out-dir", default="", help="Optional output directory for summary JSON, ledger, and charts.")
    ap.add_argument("--charts", action="store_true", help="Render SVG (and 2400px PNG if rsvg-convert is installed) charts into --out-dir.")
    ap.add_argument("--cand-label", default="", help="Optional custom display label for Candidate.")
    ap.add_argument("--base-label", default="", help="Optional custom display label for Baseline.")
    ap.add_argument("--fail-on-regression", action="store_true", help="Exit code 1 if regression gate evaluates to FAIL.")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir) if args.out_dir else None
    if args.charts and out_dir is None:
        out_dir = Path(args.candidate).resolve().parent / f"compare_{Path(args.candidate).stem}_vs_{Path(args.baseline).stem}"

    _, rc = run_comparison(
        Path(args.candidate),
        Path(args.baseline),
        out_dir=out_dir,
        charts=args.charts,
        cand_label=args.cand_label,
        base_label=args.base_label,
        fail_on_regression=args.fail_on_regression,
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
