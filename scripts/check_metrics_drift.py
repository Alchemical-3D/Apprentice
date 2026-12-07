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
    # Verify version parity between plugin/plugin.json and server.json (if present)
    plugin_json = REPO / "plugin" / "plugin.json"
    server_json = REPO / "server.json"
    if plugin_json.exists() and server_json.exists():
        p_ver = str(json.loads(plugin_json.read_text(encoding="utf-8")).get("version") or "").strip()
        s_data = json.loads(server_json.read_text(encoding="utf-8"))
        def _ver_ok(v: str) -> bool:
            return v == p_ver or v.startswith(f"{p_ver}.post")
        s_ver = str(s_data.get("version") or "").strip()
        if not _ver_ok(s_ver):
            hits.append(f"VERSION DRIFT: server.json version={s_ver!r} != plugin.json {p_ver!r}")
        s_desc = str(s_data.get("description") or "")
        if len(s_desc) > 100:
            hits.append(f"SCHEMA LIMIT: server.json description length={len(s_desc)} > 100")
        for idx, pkg in enumerate(s_data.get("packages") or []):
            pv = str(pkg.get("version") or "").strip()
            if not _ver_ok(pv):
                hits.append(f"VERSION DRIFT: server.json packages[{idx}].version={pv!r} != plugin.json {p_ver!r}")

    if hits:
        print("METRICS DRIFT DETECTED:")
        for h in hits:
            print(f"  - {h}")
        return 1
    print(f"OK: {len(TARGETS)} published files free of {len(stale)} superseded metric tokens ({data['release']}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
