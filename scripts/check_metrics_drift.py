#!/usr/bin/env python3
"""Verify README, docs, and SVG charts stay synced with benchmarks/PUBLISHED_METRICS.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "benchmarks" / "PUBLISHED_METRICS.json"
TARGETS = [
    REPO / "README.md",
    REPO / "APPRENTICE_START_HERE.md",
    REPO / "APPRENTICE_GPU_OPTIMIZATION_GUIDE.md",
    REPO / "benchmarks" / "README.md",
    REPO / "docs" / "FAQ.md",
    REPO / "docs" / "Quick_Start_and_Setup_Guide.md",
    REPO / "docs" / "Benchmarks_and_Savings_Explained.md",
    REPO / "docs" / "images" / "apprentice_hero_card.svg",
    REPO / "docs" / "images" / "chart_quota_shrinkage.svg",
    REPO / "docs" / "images" / "chart_zero_gpu_vs_local_gpu.svg",
    REPO / "docs" / "images" / "chart_time_and_parallel_savings.svg",
    REPO / "docs" / "images" / "chart_real_world_proof_dashboard.svg",
]


def main() -> int:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    stale = list(data.get("superseded_stale_tokens") or [])
    hits: list[str] = []
    for path in TARGETS:
        if not path.exists():
            hits.append(f"MISSING: {path.relative_to(REPO)}")
            continue
        text = path.read_text(encoding="utf-8")
        for tok in stale:
            if tok in text:
                hits.append(f"STALE {tok!r} in {path.relative_to(REPO)}")
    if hits:
        print("METRICS DRIFT DETECTED:")
        for h in hits:
            print(f"  - {h}")
        return 1
    print(f"OK: {len(TARGETS)} published files free of {len(stale)} superseded metric tokens ({data['release']}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
