"""Sub-Phase 3.8 tests: proactive host-agnostic plugin/ surface, pruned PostToolUse templates,
and isolated cross-host installer verification across antigravity, claude, cursor, and generic."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from apprentice import capabilities
from apprentice.tiers import get_tier_strategy

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_DIR = REPO_ROOT / "plugin"

FORBIDDEN_PLUGIN_TOKENS = (
    "Wave 0",
    "Wave 1",
    "Wave 2",
    "Wave 3",
    "Wave 4",
    "Wave-4",
    "PRE-WARM",
    "SHADOW CRITIC",
    "overwriteResult",
    "/brain/",
    "auto-sieved",
    "call_mcp_tool(ServerName=",
    "output.txt",
    ">100L",
    'mode="map"',
    "mode='map'",
)

DELETED_MODULE_TOKENS = (
    "_wave",
    "hook_fastpath",
    "post_tool_sieve",
    "shadow_critic",
    "turn0_prewarm",
    "_hook_transcript",
    "APPRENTICE_WAVE_OVERRIDE",
    "extras/benchmarks",
)

PASSIVE_HEDGING_PATTERNS = (
    re.compile(r"\bconsider\b", re.I),
    re.compile(r"\bmaybe\b", re.I),
    re.compile(r"\bif helpful\b", re.I),
)


def _load_installer():
    spec = importlib.util.spec_from_file_location("apprentice_installer_38", REPO_ROOT / "scripts" / "install.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["apprentice_installer_38"] = mod
    spec.loader.exec_module(mod)
    return mod


inst = _load_installer()


class TestSubPhase38PluginAndInstaller(unittest.TestCase):
    def test_proactive_agents_and_skill_portability_and_param_parity(self) -> None:
        agents_p = PLUGIN_DIR / "rules" / "AGENTS.md"
        skill_p = PLUGIN_DIR / "skills" / "apprentice" / "SKILL.md"
        plugin_meta = json.loads((PLUGIN_DIR / "plugin.json").read_text(encoding="utf-8"))
        ver = str(plugin_meta["version"])

        agents_txt = agents_p.read_text(encoding="utf-8")
        skill_txt = skill_p.read_text(encoding="utf-8")

        # Empirically swept C2_proactive_structured sweet spot (<= 3,500 B each)
        self.assertLessEqual(len(agents_txt.encode("utf-8")), 3500)
        self.assertLessEqual(len(skill_txt.encode("utf-8")), 3500)
        self.assertIn(f"# Apprentice r{ver}", skill_txt)

        # Zero retired Wave/host-hack/stale tokens and zero passive hedging
        for label, txt in (("AGENTS.md", agents_txt), ("SKILL.md", skill_txt)):
            for tok in FORBIDDEN_PLUGIN_TOKENS:
                self.assertNotIn(tok, txt, f"{label} leaked forbidden token {tok!r}")
            for pat in PASSIVE_HEDGING_PATTERNS:
                self.assertIsNone(pat.search(txt), f"{label} contains passive hedging matching {pat.pattern!r}")
            self.assertIn("Portability > Efficiency > Speed", txt, f"{label} missing priority hierarchy")
            self.assertIn("APPRENTICE_WIRE_CAP_BYTES", txt, f"{label} missing dynamic wire cap env var")

        # 100% tool, parameter, read-mode, and runtime-action parity against capabilities.py
        defs = capabilities.active_tool_definitions("L")
        self.assertEqual(len(defs), 4)
        self.assertEqual(sum(len((d["inputSchema"].get("properties") or {})) for d in defs), 26)
        for tool_def in defs:
            tname = tool_def["name"]
            self.assertIn(tname, agents_txt, f"AGENTS.md missing tool {tname!r}")
            self.assertIn(tname, skill_txt, f"SKILL.md missing tool {tname!r}")
            for pname in (tool_def["inputSchema"].get("properties") or {}):
                self.assertIn(pname, agents_txt, f"AGENTS.md missing param {tname}.{pname!r}")
                self.assertIn(pname, skill_txt, f"SKILL.md missing param {tname}.{pname!r}")
        for mode in capabilities.active_read_modes("L"):
            self.assertIn(mode, agents_txt, f"AGENTS.md missing read mode {mode!r}")
            self.assertIn(mode, skill_txt, f"SKILL.md missing read mode {mode!r}")
        for act in capabilities.active_runtime_actions():
            self.assertIn(act, agents_txt, f"AGENTS.md missing runtime action {act!r}")
            self.assertIn(act, skill_txt, f"SKILL.md missing runtime action {act!r}")

        # Headless CLI reference present in SKILL.md
        for cmd in ("compare-models", "digest", "batch", "calibrate", "status"):
            self.assertIn(cmd, skill_txt, f"SKILL.md missing CLI subcommand {cmd!r}")

        # Routing hints in tiers.py & capabilities.py aligned with 3.6-3.8 (no rigid >100L; compound advertised)
        for tier_k in ("0-GPU", "S", "M", "L"):
            hint = get_tier_strategy(tier_k).build_routing_hint(kb=40, eff_slots=2)
            self.assertNotIn(">100L", hint, f"Tier {tier_k} routing hint kept rigid >100L")
        self.assertIn("gpu+tests+validators", get_tier_strategy("L").build_routing_hint(kb=40, eff_slots=2))
        self.assertIn("gpu+tests+validators", capabilities.build_inline_contract("L")["tools"]["apprentice_review"])

    def test_pruned_post_tool_use_templates_across_both_hook_hosts(self) -> None:
        ag_tpl = json.loads((PLUGIN_DIR / "hooks.json.template").read_text(encoding="utf-8"))
        cl_tpl = json.loads((PLUGIN_DIR / "claude_hooks.json.template").read_text(encoding="utf-8"))

        ag_events = ag_tpl["apprentice-guard"]
        self.assertEqual(set(ag_events.keys()), {"SessionStart", "PreInvocation", "PreToolUse"})
        self.assertNotIn("PostToolUse", ag_events)
        self.assertIn("-m apprentice hook", json.dumps(ag_events))

        cl_events = cl_tpl["hooks"]
        self.assertEqual(set(cl_events.keys()), {"SessionStart", "UserPromptSubmit", "PreToolUse"})
        self.assertNotIn("PostToolUse", cl_events)
        self.assertIn("-m apprentice hook", json.dumps(cl_events))

    def test_cross_host_installer_isolated_roundtrip_all_four_hosts(self) -> None:
        expected_files_by_host = {
            "antigravity": {
                ".apprentice-manifest.json",
                "hooks.json",
                "mcp_config.json",
                "plugin.json",
                "rules/AGENTS.md",
                "skills/apprentice/SKILL.md",
            },
            "claude": {
                ".apprentice-manifest.json",
                "hooks.json",
                "mcp_config.json",
                "plugin.json",
                "rules/AGENTS.md",
                "skills/apprentice/SKILL.md",
            },
            "cursor": {
                ".apprentice-manifest.json",
                "mcp_config.json",
                "plugin.json",
                "rules/AGENTS.md",
                "rules/apprentice.mdc",
                "skills/apprentice/SKILL.md",
            },
            "generic": {
                ".apprentice-manifest.json",
                "mcp_config.json",
                "plugin.json",
                "rules/AGENTS.md",
                "skills/apprentice/SKILL.md",
            },
        }

        with tempfile.TemporaryDirectory(prefix="ut_sp38_inst_") as td:
            root = Path(td).resolve()
            fake_home = root / "home"
            fake_cwd = root / "cwd"
            fake_home.mkdir()
            fake_cwd.mkdir()

            env = {
                **os.environ,
                "HOME": str(fake_home),
                "USERPROFILE": str(fake_home),
                "APPRENTICE_CACHE_DIR": str(root / "cache"),
                "TMPDIR": str(root),
            }

            # 1) Read-only --bundle via --host works for all 4 hosts without creating files
            for host, exp_files in expected_files_by_host.items():
                proc_b = subprocess.run(
                    [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--host", host, "--bundle"],
                    capture_output=True, text=True, env=env, cwd=str(fake_cwd), timeout=15, check=False,
                )
                self.assertEqual(proc_b.returncode, 0, f"--host {host} --bundle failed: {proc_b.stderr}")
                bdata = json.loads(proc_b.stdout)
                self.assertEqual(bdata["client"], host)
                self.assertEqual(set(bdata["files"].keys()), exp_files)
                self.assertFalse(inst._default_target(host, home=fake_home, cwd=fake_cwd).exists())

            # 2) Install all 4 hosts into isolated fake_home / fake_cwd using --host
            inodes: dict[str, int] = {}
            for host, exp_files in expected_files_by_host.items():
                proc_i = subprocess.run(
                    [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--host", host],
                    capture_output=True, text=True, env=env, cwd=str(fake_cwd), timeout=15, check=False,
                )
                self.assertEqual(proc_i.returncode, 0, f"install --host {host} failed: {proc_i.stderr}")
                dst = inst._default_target(host, home=fake_home, cwd=fake_cwd)
                self.assertTrue(dst.is_dir(), f"Expected install dir for {host}: {dst}")
                inodes[host] = dst.stat().st_ino

                actual_files = {p.relative_to(dst).as_posix() for p in dst.rglob("*") if p.is_file()}
                self.assertEqual(actual_files, exp_files, f"Unexpected payload for {host}")

                # Audit every installed file for zero benchmarks/deleted-module/PostToolUse leakage
                for rel in sorted(actual_files):
                    raw = (dst / rel).read_bytes()
                    self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM found in {host}/{rel}")
                    txt = raw.decode("utf-8")
                    for bad in DELETED_MODULE_TOKENS:
                        self.assertNotIn(bad, txt, f"{host}/{rel} leaked retired reference {bad!r}")
                    if rel == "hooks.json":
                        hobj = json.loads(txt)
                        self.assertNotIn("PostToolUse", json.dumps(hobj))

            # 3) --inspect reports all 4 installed hosts in_sync=True
            proc_ins = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--inspect"],
                capture_output=True, text=True, env=env, cwd=str(fake_cwd), timeout=15, check=False,
            )
            self.assertEqual(proc_ins.returncode, 0, proc_ins.stderr)
            ins = json.loads(proc_ins.stdout)
            self.assertEqual([c["client"] for c in ins["installed_clients"]], ["antigravity", "claude", "cursor", "generic"])
            self.assertTrue(all(c["in_sync"] for c in ins["installed_clients"]))

            # 4) Drift one file per host + plant stale artifact -> --inspect detects drift -> --sync-installed repairs preserving inode
            for host in expected_files_by_host:
                dst = inst._default_target(host, home=fake_home, cwd=fake_cwd)
                (dst / "rules" / "AGENTS.md").write_text("# drifted\n", encoding="utf-8")
                (dst / "stale_removed.txt").write_text("stale\n", encoding="utf-8")

            ins_drift = json.loads(subprocess.check_output(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--inspect"],
                text=True, env=env, cwd=str(fake_cwd), timeout=15,
            ))
            self.assertTrue(all(not c["in_sync"] for c in ins_drift["installed_clients"]))

            proc_sync = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--sync-installed"],
                capture_output=True, text=True, env=env, cwd=str(fake_cwd), timeout=15, check=False,
            )
            self.assertEqual(proc_sync.returncode, 0, proc_sync.stderr)
            for host in expected_files_by_host:
                dst = inst._default_target(host, home=fake_home, cwd=fake_cwd)
                self.assertEqual(dst.stat().st_ino, inodes[host], f"Inode changed during --sync-installed for {host}")
                self.assertFalse((dst / "stale_removed.txt").exists())

            ins_after = json.loads(subprocess.check_output(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--inspect"],
                text=True, env=env, cwd=str(fake_cwd), timeout=15,
            ))
            self.assertTrue(all(c["in_sync"] for c in ins_after["installed_clients"]))

            # 5) --uninstall cleanly removes every host install
            for host in expected_files_by_host:
                proc_u = subprocess.run(
                    [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--host", host, "--uninstall"],
                    capture_output=True, text=True, env=env, cwd=str(fake_cwd), timeout=15, check=False,
                )
                self.assertEqual(proc_u.returncode, 0, f"uninstall --host {host} failed: {proc_u.stderr}")
                self.assertFalse(inst._default_target(host, home=fake_home, cwd=fake_cwd).exists())

            # 6) Flag conflict validation for --bundle
            self.assertEqual(inst.main(["--bundle", "--inspect"]), 2)
            self.assertEqual(inst.main(["--bundle", "--uninstall"]), 2)
            self.assertEqual(inst.main(["--bundle", "--sync-installed"]), 2)

            # 7) Windows hook command renders cleanly without PostToolUse and imports apprentice.hook.run_hook_cli
            win_bundle = inst.build_bundle(
                "antigravity", repo_root=REPO_ROOT, python_bin=r"C:\Python312\python.exe", target_os="windows"
            )
            win_hooks = json.loads(win_bundle["hooks.json"].decode("utf-8"))
            self.assertNotIn("PostToolUse", win_hooks["apprentice-guard"])
            self.assertIn("from apprentice.hook import run_hook_cli", win_hooks["apprentice-guard"]["PreInvocation"][0]["command"])

    def test_portable_wire_cap_flag_persists_across_sync_and_clears_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ut_wire_cap_inst_") as td:
            root = Path(td).resolve()
            fake_home = root / "home"
            fake_cwd = root / "cwd"
            fake_home.mkdir()
            fake_cwd.mkdir()
            env = {
                **os.environ,
                "HOME": str(fake_home),
                "USERPROFILE": str(fake_home),
                "APPRENTICE_CACHE_DIR": str(root / "cache"),
                "TMPDIR": str(root),
            }

            # Reject out-of-range caps fail-closed
            for bad in ("512", "999999", "-1"):
                rc = inst.main(["--host", "antigravity", "--bundle", "--wire-cap", bad])
                self.assertEqual(rc, 1)

            # Install with --wire-cap 9600
            proc = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--host", "antigravity", "--wire-cap", "9600"],
                capture_output=True, text=True, env=env, cwd=str(fake_cwd), timeout=15, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            dst = inst._default_target("antigravity", home=fake_home, cwd=fake_cwd)
            mcp_cfg = json.loads((dst / "mcp_config.json").read_text(encoding="utf-8"))
            self.assertEqual(mcp_cfg["mcpServers"]["sidecar"]["env"]["APPRENTICE_WIRE_CAP_BYTES"], "9600")
            mf = json.loads((dst / inst.MANIFEST_NAME).read_text(encoding="utf-8"))
            self.assertEqual(mf["wire_cap_bytes"], 9600)

            # --inspect sees in_sync=True and installed_wire_cap_bytes=9600
            ins = json.loads(subprocess.check_output(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--inspect"],
                text=True, env=env, cwd=str(fake_cwd), timeout=15,
            ))
            c0 = ins["installed_clients"][0]
            self.assertTrue(c0["in_sync"])
            self.assertEqual(c0["installed_wire_cap_bytes"], 9600)

            # Subsequent --sync-installed without --wire-cap preserves 9600
            (dst / "rules" / "AGENTS.md").write_text("# drift\n", encoding="utf-8")
            proc_s = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--sync-installed"],
                capture_output=True, text=True, env=env, cwd=str(fake_cwd), timeout=15, check=False,
            )
            self.assertEqual(proc_s.returncode, 0, proc_s.stderr)
            mcp_after = json.loads((dst / "mcp_config.json").read_text(encoding="utf-8"))
            self.assertEqual(mcp_after["mcpServers"]["sidecar"]["env"]["APPRENTICE_WIRE_CAP_BYTES"], "9600")

            # --sync-installed --wire-cap 0 clears override cleanly
            proc_c = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / "install.py"), "--sync-installed", "--wire-cap", "0"],
                capture_output=True, text=True, env=env, cwd=str(fake_cwd), timeout=15, check=False,
            )
            self.assertEqual(proc_c.returncode, 0, proc_c.stderr)
            mcp_cleared = json.loads((dst / "mcp_config.json").read_text(encoding="utf-8"))
            self.assertNotIn("APPRENTICE_WIRE_CAP_BYTES", mcp_cleared["mcpServers"]["sidecar"]["env"])
            mf_cleared = json.loads((dst / inst.MANIFEST_NAME).read_text(encoding="utf-8"))
            self.assertNotIn("wire_cap_bytes", mf_cleared)


if __name__ == "__main__":
    unittest.main()
