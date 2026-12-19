#!/usr/bin/env python3
"""Verify README, docs, and SVG charts stay synced with extras/benchmarks/PUBLISHED_METRICS.json."""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "extras" / "benchmarks" / "PUBLISHED_METRICS.json"
TARGETS = [
    REPO / "README.md",
    REPO / "APPRENTICE_START_HERE.md",
    REPO / "APPRENTICE_UPDATE.md",
    REPO / "APPRENTICE_GPU_OPTIMIZATION_GUIDE.md",
    REPO / "ARCHITECTURE.md",
    REPO / "TIER_CAPABILITY_MATRIX.md",
    REPO / "extras" / "benchmarks" / "README.md",
    REPO / "docs" / "FAQ.md",
    REPO / "docs" / "Quick_Start_and_Setup_Guide.md",
    REPO / "docs" / "Modularity_and_Customization_Guide.md",
    REPO / "docs" / "Benchmarks_and_Savings_Explained.md",
    REPO / "docs" / "CLI_and_Headless_Automation_Guide.md",
    REPO / "plugin" / "rules" / "AGENTS.md",
    REPO / "plugin" / "skills" / "apprentice" / "SKILL.md",
    REPO / "docs" / "images" / "apprentice_hero_card.svg",
    REPO / "docs" / "images" / "chart_quota_shrinkage.svg",
    REPO / "docs" / "images" / "chart_zero_gpu_vs_local_gpu.svg",
    REPO / "docs" / "images" / "chart_time_and_parallel_savings.svg",
    REPO / "docs" / "images" / "chart_real_world_proof_dashboard.svg",
    REPO / "docs" / "images" / "diagram_how_apprentice_works.svg",
]
_INTERNAL_TAG_RE = re.compile(r"(\[CALC:|\[TBD:|VRF-[0-9a-f]{6,})")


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
        if path.suffix == ".md":
            m_leak = _INTERNAL_TAG_RE.search(text)
            if m_leak:
                hits.append(f"INTERNAL TAG LEAK {m_leak.group(1)!r} in {path.relative_to(REPO)}")
    # Verify version parity across plugin.json, server.json, pyproject.toml, __init__.py & SKILL.md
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
        pyproject = REPO / "pyproject.toml"
        if pyproject.exists():
            m_py = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), re.M)
            if m_py and not _ver_ok(m_py.group(1)):
                hits.append(f"VERSION DRIFT: pyproject.toml version={m_py.group(1)!r} != plugin.json {p_ver!r}")
        init_py = REPO / "apprentice" / "__init__.py"
        if init_py.exists():
            m_init = re.search(r'^_FALLBACK_VERSION\s*=\s*"([^"]+)"', init_py.read_text(encoding="utf-8"), re.M)
            if m_init and m_init.group(1) != p_ver:
                hits.append(f"VERSION DRIFT: apprentice/__init__.py _FALLBACK_VERSION={m_init.group(1)!r} != plugin.json {p_ver!r}")
        install_py = REPO / "scripts" / "install.py"
        if install_py.exists():
            m_inst = re.search(r'^_FALLBACK_VERSION\s*=\s*"([^"]+)"', install_py.read_text(encoding="utf-8"), re.M)
            if not m_inst:
                hits.append("VERSION DRIFT: scripts/install.py missing _FALLBACK_VERSION constant")
            elif m_inst.group(1) != p_ver:
                hits.append(f"VERSION DRIFT: scripts/install.py _FALLBACK_VERSION={m_inst.group(1)!r} != plugin.json {p_ver!r}")
        changelog_md = REPO / "CHANGELOG.md"
        if changelog_md.exists():
            ch_txt = changelog_md.read_text(encoding="utf-8")
            m_ch_leak = _INTERNAL_TAG_RE.search(ch_txt)
            if m_ch_leak:
                hits.append(f"INTERNAL TAG LEAK {m_ch_leak.group(1)!r} in CHANGELOG.md")
            if f"r{p_ver}" not in ch_txt:
                hits.append(f"VERSION DRIFT: CHANGELOG.md missing release heading for r{p_ver}")
        skill_md = REPO / "plugin" / "skills" / "apprentice" / "SKILL.md"
        if skill_md.exists() and f"# Apprentice r{p_ver}" not in skill_md.read_text(encoding="utf-8"):
            hits.append(f"VERSION DRIFT: SKILL.md header missing '# Apprentice r{p_ver}'")
        release_tag = f"r{p_ver}"
        pinned_clone_flag = f"--branch {release_tag}"
        for clone_doc in (REPO / "README.md", REPO / "docs" / "Quick_Start_and_Setup_Guide.md"):
            if clone_doc.exists() and pinned_clone_flag not in clone_doc.read_text(encoding="utf-8"):
                hits.append(f"MISSING pinned release clone {pinned_clone_flag!r} in {clone_doc.relative_to(REPO)}")
        start_here = REPO / "APPRENTICE_START_HERE.md"
        if start_here.exists() and "Phase 0" not in start_here.read_text(encoding="utf-8"):
            hits.append("MISSING 'Phase 0' release-acquisition guard in APPRENTICE_START_HERE.md")

    # Verify PUBLISHED_METRICS.json unit_tests.offline_count matches live unittest discovery
    pub_tests = int((data.get("unit_tests") or {}).get("offline_count") or 0)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    loader = unittest.TestLoader()
    live_tests = loader.discover(str(REPO / "tests")).countTestCases()
    if loader.errors:
        hits.append(f"UNIT TEST DISCOVERY ERRORS: {len(loader.errors)} module(s) failed to import")
    elif pub_tests != live_tests:
        hits.append(f"UNIT TEST COUNT DRIFT: PUBLISHED_METRICS.json offline_count={pub_tests} != live discovered {live_tests}")

    if not (REPO / "LICENSE").exists():
        hits.append("MISSING: canonical plain LICENSE file (required for GitHub Apache-2.0 detection)")

    if hits:
        print("METRICS DRIFT DETECTED:")
        for h in hits:
            print(f"  - {h}")
        return 1
    print(f"OK: {len(TARGETS)} published files free of {len(stale)} superseded metric tokens ({data['release']}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
