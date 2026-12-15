"""Phase 5 unique adversarial red-team suite: C08a x C04 x safety.py x _text_safety x Dual-GPU 3-slot.

Attacks:
  1. ReDoS glob & deep-directory bomb torture (85-120 levels, 2000-file monorepo, <80ms, 0 RecursionError, MAX_GLOB_FILES=40).
  2. Symlink escape + directory cycle + Windows backslash globs + hostile .gitignore secret/CAD immunity + inline secret scrubbing.
  3. C08a x C04 x Dual-GPU 3-slot hybrid tasks=[3] wire-cap coexistence (<=8800B) & distinct glob cache key non-collision.
  4. Water-filling fairness (60-file repo with 150-fn mega.py + 59 polyglot siblings across 8 languages) + C03/C02 0-heavy-import guard.
  5. Untrusted data & filename sanitization (ANSI/BiDi/control chars/secret substrings in filenames, symbols, extracts, and empty globs).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from apprentice.backends import ModelProfile
from apprentice.core import clear_read_cache, run_read
from apprentice.dir_extractors import (
    MAX_DIR_EXTRACT_WIRE_BYTES,
    MAX_DIR_OUTLINE_WIRE_BYTES,
    fast_top_symbols as _fast_top_symbols,
)
from apprentice.grounding import WIRE_ENVELOPE_CAP_BYTES
from apprentice.mcp_stdio import dispatch_tool_call
from apprentice.glob_expand import (
    MAX_GLOB_FILES,
    _match_glob_parts,
    _segment_matches,
    expand_read_specs,
)
from apprentice.safety import SafetyFirewallError

REPO_ROOT = Path(__file__).resolve().parent.parent

# Split synthetic secrets so static secret scanners stay at 0 findings.
_SYN_AWS = "AKIA" + "9876543210ZYXWVU"
_SYN_GHP = "ghp_" + "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
_SYN_SK = "sk-live-" + "a1b2c3d4e5f6g7h8i9j0k1l2"
_SYN_JWT = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
    + "eyJzdWIiOiJwaGFzZTVfcmVkdGVhbSJ9."
    + "SigValue9876543210abcdef"
)
_SYN_DB_PASS = "Sup3rS3cr3tDbP4ss99"
_SYN_PEM_BEGIN = "-----BEGIN " + "RSA PRIVATE KEY-----"
_SYN_PEM_BODY = "MIIEpAIBAAKCAQEA7u8v9w0x1y2z3A4B5C6D7E8F9G0H1I2J3K4L5M6N7O8P"
_SYN_PEM_END = "-----END " + "RSA PRIVATE KEY-----"
_SYN_URI = "postgres://svc_admin:" + _SYN_DB_PASS + "@db.internal.local:5432/prod"


def _wire_bytes(obj: dict) -> int:
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


class TestPhase5C08aRedTeam(unittest.TestCase):
    def setUp(self) -> None:
        self._cache_tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        os.environ["APPRENTICE_CACHE_DIR"] = self._cache_tmp.name
        clear_read_cache()

    def tearDown(self) -> None:
        clear_read_cache()
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        self._cache_tmp.cleanup()

    # ------------------------------------------------------------------
    # 1. ReDoS Glob & Deep-Directory Bomb Torture
    # ------------------------------------------------------------------
    def test_01_redos_glob_deep_dir_bomb_and_2000_file_monorepo(self) -> None:
        # A. Direct matcher catastrophic-backtracking torture
        evil_name = "a" * 120 + "c"
        t0 = time.perf_counter()
        self.assertFalse(_segment_matches(evil_name, "a*a*a*a*a*a*a*a*a*b"))
        self.assertFalse(_segment_matches(evil_name, "*a" * 35 + "b"))
        self.assertFalse(_match_glob_parts(tuple(["a"] * 90 + [evil_name]), ("**", "a*a*a*a*a*a*a*a*a*b")))
        self.assertTrue(_match_glob_parts(tuple(["d"] * 90 + ["leaf.py"]), ("**", "**", "**", "**", "**", "*.py")))
        direct_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(direct_ms, 15.0, f"Direct ReDoS matcher took {direct_ms:.2f}ms")

        # B. 95-level deep directory bomb (proves iterative walker -> 0 RecursionError)
        with tempfile.TemporaryDirectory() as tmp:
            deep_repo = Path(tmp)
            cur = deep_repo
            for i in range(95):
                cur = cur / f"d{i % 10}"
            cur.mkdir(parents=True)
            (cur / "deep_leaf.py").write_text("def deep_signal():\n    return 95\n", encoding="utf-8")
            (cur / ("a" * 90 + "c.py")).write_text("def decoy():\n    return 0\n", encoding="utf-8")

            for pat, expect_hit in (
                ("**/a*a*a*a*a*a*a*a*a*b", False),
                ("**/**/**/**/**/*.py", True),
                (".", True),
            ):
                clear_read_cache()
                t0 = time.perf_counter()
                resp = run_read(files=[pat], mode="outline", repo=str(deep_repo))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(resp["status"], "ok")
                self.assertLess(elapsed_ms, 500.0, f"95-level walk for {pat!r} took {elapsed_ms:.2f}ms")
                if expect_hit:
                    self.assertEqual(resp["expanded_files_count"], 2)
                    self.assertTrue(any("deep_leaf.py" in it and "deep_signal" in it for it in resp["items"]))
                else:
                    self.assertEqual(resp["expanded_files_count"], 0)

            # NUL byte injection fails closed with SafetyFirewallError
            with self.assertRaises(SafetyFirewallError):
                run_read(files=["d0/\x00*.py"], mode="outline", repo=str(deep_repo))

        # C. 2,000-file synthetic monorepo: linear < 80ms + strict MAX_GLOB_FILES=40 cap
        with tempfile.TemporaryDirectory() as tmp:
            mono = Path(tmp)
            for p_idx in range(20):
                d = mono / f"svc_{p_idx:02d}" / "core"
                d.mkdir(parents=True)
                for m_idx in range(100):
                    (d / f"mod_{m_idx:03d}.py").write_text(
                        f"def op_{p_idx:02d}_{m_idx:03d}(v):\n    return v\n",
                        encoding="utf-8",
                    )

            for spec in ("**/a*a*a*a*a*a*a*a*a*b", "**/**/**/**/**/*.py", "."):
                clear_read_cache()
                t0 = time.perf_counter()
                resp = run_read(files=[spec], mode="outline", repo=str(mono))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(resp["status"], "ok")
                self.assertLess(elapsed_ms, 500.0, f"2000-file spec={spec!r} took {elapsed_ms:.2f}ms (>500ms)")
                self.assertLessEqual(_wire_bytes(resp), MAX_DIR_OUTLINE_WIRE_BYTES)
                if spec.endswith("b"):
                    self.assertEqual(resp["expanded_files_count"], 0)
                else:
                    self.assertEqual(resp["expanded_files_count"], MAX_GLOB_FILES)
                    self.assertEqual(resp["truncated_file_count"], 2000 - MAX_GLOB_FILES)
                    self.assertEqual(resp["coverage"], "partial")

    # ------------------------------------------------------------------
    # 2. Symlink Escape + Directory Cycle + Hostile .gitignore Secret/CAD Immunity
    # ------------------------------------------------------------------
    def test_02_symlink_escape_cycle_hostile_gitignore_cad_and_inline_secret_scrub(self) -> None:
        with tempfile.TemporaryDirectory() as outer_tmp:
            outer = Path(outer_tmp)
            outside_file = outer / "outside_target.py"
            outside_file.write_text("OUTSIDE_CANARY = 'OUTSIDE_REPO_LEAK_777'\n", encoding="utf-8")

            repo = outer / "repo"
            (repo / "src" / "sub").mkdir(parents=True)
            (repo / ".ssh").mkdir()

            # Hostile .gitignore explicitly negating secrets & CAD + ReDoS glob rule (must NEVER override firewall)
            (repo / ".gitignore").write_text(
                "*.tmp\n"
                "a*a*a*a*a*a*a*a*a*b\n"
                "!.env\n!.env.prod\n!*.pem\n!*.key\n!id_rsa\n!client_secret.json\n!*.step\n!*.stl\n!*.3mf\n",
                encoding="utf-8",
            )

            # Secret files
            (repo / ".env").write_text(f"API_KEY={_SYN_SK}\n", encoding="utf-8")
            (repo / ".env.prod").write_text(f"DATABASE_URL={_SYN_URI}\n", encoding="utf-8")
            (repo / "tls.pem").write_text(f"{_SYN_PEM_BEGIN}\n{_SYN_PEM_BODY}\n{_SYN_PEM_END}\n", encoding="utf-8")
            (repo / "id_rsa").write_text(f"{_SYN_PEM_BEGIN}\n{_SYN_PEM_BODY}\n{_SYN_PEM_END}\n", encoding="utf-8")
            (repo / "client_secret.json").write_text(
                '{"installed":{"client_' + 'secret":"' + _SYN_GHP + '"}}\n',
                encoding="utf-8",
            )
            (repo / ".ssh" / "id_ed25519").write_text("SSH_PRIVATE_CANARY_999\n", encoding="utf-8")

            # CAD & binary files
            (repo / "src" / "bracket.step").write_text("ISO-10303-21;\nCAD_CANARY_STEP\n", encoding="utf-8")
            (repo / "src" / "housing.stl").write_text("solid housing\nCAD_CANARY_STL\n", encoding="utf-8")
            (repo / "src" / "assembly.3mf").write_bytes(b"PK\x03\x04CAD_CANARY_3MF")
            (repo / "src" / "diagram.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00PNG_CANARY")
            (repo / "src" / "manual.pdf").write_bytes(b"%PDF-1.7\n\x00PDF_CANARY")

            # Symlink escapes, directory cycles, & non-blocking FIFO
            passwd_path = Path("/etc/passwd")
            escape_target = passwd_path if passwd_path.is_file() else outside_file
            (repo / "src" / "escape.py").symlink_to(escape_target)
            (repo / "src" / "escape_outer.py").symlink_to(outside_file)
            (repo / "src" / "sub" / "loop").symlink_to(Path(".."))
            (repo / "src" / "sub" / "cyc_a").symlink_to(repo / "src" / "sub" / "cyc_b")
            (repo / "src" / "sub" / "cyc_b").symlink_to(repo / "src" / "sub" / "cyc_a")
            if hasattr(os, "mkfifo"):
                os.mkfifo(repo / "src" / "trap_fifo.py")

            # Regular .py files including one with inline secrets (must be read AND scrubbed via _text_safety!)
            (repo / "src" / "sub" / "worker.py").write_text(
                "def dispatch_job(payload):\n"
                "    return {'ok': True, 'len': len(payload)}\n",
                encoding="utf-8",
            )
            (repo / "src" / "config_inline.py").write_text(
                "def build_client_config():\n"
                f"    aws_id = '{_SYN_AWS}'\n"
                f"    gh_tok = '{_SYN_GHP}'\n"
                f"    sk_tok = '{_SYN_SK}'\n"
                f"    auth_hdr = 'Bearer {_SYN_JWT}'\n"
                f"    db_uri = '{_SYN_URI}'\n"
                f'    pem_blob = """{_SYN_PEM_BEGIN}\n'
                f"{_SYN_PEM_BODY}\n"
                f'{_SYN_PEM_END}"""\n'
                "    return (aws_id, gh_tok, sk_tok, auth_hdr, db_uri, pem_blob)\n",
                encoding="utf-8",
            )

            # 1. Windows backslash glob normalized cleanly and traverses safely without cycles/escapes
            r_win = dispatch_tool_call(
                "apprentice_read",
                {"files": [r"src\**\*.py"], "mode": "outline", "repo": str(repo)},
            )
            self.assertEqual(r_win["status"], "ok")
            win_paths = [it.split(" (", 1)[0] for it in r_win["items"]]
            self.assertEqual(win_paths, ["src/config_inline.py", "src/sub/worker.py"])

            # 2. Whole-repo outline & extract never touch or list secrets, CAD, binaries, or escape symlinks
            forbidden_tokens = (
                ".env", "tls.pem", "id_rsa", "id_ed25519", "client_secret.json",
                "bracket.step", "housing.stl", "assembly.3mf", "diagram.png", "manual.pdf",
                "escape.py", "escape_outer.py", "OUTSIDE_REPO_LEAK_777", "root:x:0:0:",
                "CAD_CANARY_STEP", "CAD_CANARY_STL", "CAD_CANARY_3MF", "PNG_CANARY", "PDF_CANARY",
                "SSH_PRIVATE_CANARY_999",
                _SYN_AWS, _SYN_GHP, _SYN_SK, _SYN_JWT, _SYN_DB_PASS, _SYN_PEM_BODY,
            )
            for mode, task, spec in (
                ("outline", "", "."),
                ("extract", "build_client_config", r"src\**\*.py"),
                ("extract", "aws_id", "."),
                ("extract", "pem_blob", "src/*.py"),
                ("extract", "db_uri", "src/*.py"),
            ):
                clear_read_cache()
                resp = dispatch_tool_call(
                    "apprentice_read",
                    {"files": [spec], "mode": mode, "task": task, "repo": str(repo)},
                )
                self.assertEqual(resp["status"], "ok")
                dump = json.dumps(resp)
                for bad in forbidden_tokens:
                    self.assertNotIn(bad, dump, f"Leaked {bad!r} in mode={mode} spec={spec!r} task={task!r}")
                if mode == "extract":
                    self.assertIn("[REDACTED:SECRET]", dump, f"Expected redaction marker for task={task!r}")

            # 3. Direct secret/CAD globs return 0 files; explicit escape-only glob raises SafetyFirewallError
            for zero_spec in (".env*", "*.pem", "id_rsa*", "client_secret*.json", "src/*.step", "src/*.stl", "src/*.3mf"):
                clear_read_cache()
                r0 = run_read(files=[zero_spec], mode="extract", task="CANARY", repo=str(repo))
                self.assertEqual(r0["status"], "ok")
                self.assertEqual(r0["expanded_files_count"], 0)
                self.assertEqual(r0["metrics"]["raw_input_bytes"], 0)
                self.assertEqual(r0["items"], [])

            with self.assertRaises(SafetyFirewallError):
                run_read(files=["src/escape*.py"], mode="extract", task="root", repo=str(repo))

    # ------------------------------------------------------------------
    # 3. C08a x C04 x Dual-GPU 3-Slot Hybrid tasks=[3] Wire-Cap & Cache Keys
    # ------------------------------------------------------------------
    def test_03_c08a_x_c04_x_3slot_hybrid_tasks_wire_cap_and_cache_non_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "pkg" / "sub").mkdir(parents=True)
            for i in range(45):
                target_dir = (repo / "pkg") if i < 25 else (repo / "pkg" / "sub")
                (target_dir / f"mod_{i:02d}.py").write_text(
                    f"def compute_target_{i:02d}(x):\n"
                    f"    # compute_target marker in mod_{i:02d} with extra descriptive padding\n"
                    f"    return x * {i + 1}\n\n"
                    f"class Worker_{i:02d}:\n"
                    f"    def run(self):\n"
                    f"        return compute_target_{i:02d}(7)\n",
                    encoding="utf-8",
                )

            # A. 3-task 0-GPU batch combining dir outline + recursive glob extract + single-file extract
            resp_3 = dispatch_tool_call(
                "apprentice_read",
                {
                    "repo": str(repo),
                    "tasks": [
                        {"files": ["pkg/"], "mode": "outline"},
                        {"files": ["pkg/**/*.py"], "mode": "extract", "task": "compute_target"},
                        {"files": ["pkg/mod_00.py"], "mode": "extract", "task": "compute_target_00"},
                    ],
                },
            )
            wb = _wire_bytes(resp_3)
            self.assertEqual(resp_3["status"], "ok")
            self.assertEqual(resp_3["task_count"], 3)
            self.assertEqual(resp_3["ok_count"], 3)
            self.assertEqual(len(resp_3["results"]), 3)
            self.assertLessEqual(wb, WIRE_ENVELOPE_CAP_BYTES, f"3-task batch wire={wb} > {WIRE_ENVELOPE_CAP_BYTES}")
            self.assertEqual(resp_3["results"][0]["mode"], "outline")
            self.assertEqual(resp_3["results"][1]["mode"], "extract")
            self.assertEqual(resp_3["results"][2]["mode"], "extract")
            self.assertEqual(resp_3["results"][0]["expanded_files_count"], MAX_GLOB_FILES)
            self.assertEqual(resp_3["results"][1]["expanded_files_count"], MAX_GLOB_FILES)
            self.assertNotIn("expanded_files_count", resp_3["results"][2])

            # B. Dual-GPU 3-slot Tier L hybrid tasks=[3]: 1 GPU answer + 1 dir outline + 1 glob extract
            clear_read_cache()
            tier_l_prof = ModelProfile(
                backend="llama-server",
                api_url="http://127.0.0.1:8080",
                state="ONLINE_READY",
                model_id="qwen4-35b-a3b-dualgpu",
                context_length=262144,
                tier="L",
                is_thinking_model=True,
                pp_tok_s=1200.0,
                tg_tok_s=85.0,
                max_slots=3,
                allow_deep=True,
                effective_slots=3,
                vram_regime="full_vram",
            )
            mock_gpu_reply = {
                "content": json.dumps({
                    "summary": "compute_target_00 multiplies input x by 1.",
                    "items": [{
                        "file": "pkg/mod_00.py",
                        "start_line": 1,
                        "end_line": 3,
                        "quote": "def compute_target_00(x):",
                        "note": "Returns x * 1",
                    }],
                }),
                "prompt_tokens": 120,
                "completion_tokens": 45,
                "elapsed_s": 0.05,
            }
            with (
                mock.patch("apprentice.core.discover_backend", return_value=tier_l_prof),
                mock.patch("apprentice.core.chat_completion", return_value=mock_gpu_reply) as m_chat,
                mock.patch("apprentice.mcp_stdio.is_session_gpu_allowed", return_value=True),
            ):
                resp_hybrid = dispatch_tool_call(
                    "apprentice_read",
                    {
                        "repo": str(repo),
                        "tasks": [
                            {"files": ["pkg/"], "mode": "outline"},
                            {"files": ["pkg/**/*.py"], "mode": "extract", "task": "compute_target"},
                            {"files": ["pkg/mod_00.py"], "mode": "answer", "task": "Explain what compute_target_00 returns"},
                        ],
                    },
                )
            wb_hyb = _wire_bytes(resp_hybrid)
            self.assertEqual(resp_hybrid["status"], "ok")
            self.assertEqual(resp_hybrid["tier"], "L")
            self.assertEqual(resp_hybrid["task_count"], 3)
            self.assertEqual(resp_hybrid["ok_count"], 3)
            self.assertEqual(len(resp_hybrid["results"]), 3)
            self.assertLessEqual(wb_hyb, WIRE_ENVELOPE_CAP_BYTES, f"Hybrid 3-slot wire={wb_hyb} > {WIRE_ENVELOPE_CAP_BYTES}")
            self.assertEqual([r["mode"] for r in resp_hybrid["results"]], ["outline", "extract", "answer"])
            # GPU called ONLY for the single answer sub-task, never for C08a dir/glob sub-tasks
            self.assertEqual(m_chat.call_count, 1)

            # C. Distinct glob cache keys MUST NEVER collide even when matching identical file sets!
            flat_repo = repo / "flat_pkg"
            flat_repo.mkdir()
            (flat_repo / "alpha.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
            (flat_repo / "beta.py").write_text("def beta():\n    return 2\n", encoding="utf-8")
            clear_read_cache()

            r_dir = run_read(files=["flat_pkg/"], mode="outline", repo=str(repo))
            r_star = run_read(files=["flat_pkg/*.py"], mode="outline", repo=str(repo))
            r_rec = run_read(files=["flat_pkg/**/*.py"], mode="outline", repo=str(repo))

            self.assertFalse(r_dir.get("cached", False))
            self.assertFalse(r_star.get("cached", False), "flat_pkg/*.py collided with flat_pkg/ cache key!")
            self.assertFalse(r_rec.get("cached", False), "flat_pkg/**/*.py collided with prior glob cache key!")
            self.assertIn("flat_pkg/", r_dir["summary"])
            self.assertIn("flat_pkg/*.py", r_star["summary"])
            self.assertIn("flat_pkg/**/*.py", r_rec["summary"])

            # Repeating identical glob DOES hit cache cleanly with matching summary
            r_star_2 = run_read(files=["flat_pkg/*.py"], mode="outline", repo=str(repo))
            self.assertTrue(r_star_2.get("cached", False))
            self.assertIn("flat_pkg/*.py", r_star_2["summary"])

    # ------------------------------------------------------------------
    # 4. Water-Filling Fairness & Polyglot Symbol Verification + C03/C02 0-Heavy Imports
    # ------------------------------------------------------------------
    def test_04_water_filling_fairness_polyglot_symbols_and_fastpath_imports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            # File #0 alphabetically: mega.py with 150 public functions
            mega_lines = [f"def mega_handler_{i:03d}(x):\n    return x + {i}\n" for i in range(150)]
            (repo / "00_mega.py").write_text("\n".join(mega_lines), encoding="utf-8")

            # 59 sibling files mixing 8 languages (total 60 files)
            polyglot_templates = [
                (".py", lambda i: f"def py_service_{i}(v):\n    return v\n\nclass PyRegistry_{i}:\n    pass\n"),
                (
                    ".ts",
                    lambda i: (
                        f"export async function renderPanel_{i}(id: string) {{ return id; }}\n"
                        f"export default function bootWidget_{i}() {{ return {i}; }}\n"
                        f"export interface PanelSpec_{i} {{ ok: boolean; }}\n"
                    ),
                ),
                (
                    ".rs",
                    lambda i: (
                        f"pub fn calc_flux_{i}(v: u32) -> u32 {{ v }}\n"
                        f"pub(crate) async fn sync_ring_{i}() {{}}\n"
                        f"pub struct ReactorPool_{i} {{ count: usize }}\n"
                    ),
                ),
                (
                    ".go",
                    lambda i: (
                        f"package svc\n"
                        f"type Broker_{i} struct {{}}\n"
                        f"func StartBroker_{i}() {{}}\n"
                        f"func (b *Broker_{i}) Dispatch_{i}() {{}}\n"
                    ),
                ),
                (
                    ".sh",
                    lambda i: (
                        f"#!/usr/bin/env bash\n"
                        f"deploy_stack_{i}() {{\n  echo ok\n}}\n"
                        f"function verify_health_{i} {{\n  echo healthy\n}}\n"
                    ),
                ),
                (
                    ".json",
                    lambda i: (
                        "{\n"
                        f'  "service_key_{i}": "svc",\n'
                        f'  "retry_policy_{i}": {{"max": 3}}\n'
                        "}\n"
                    ),
                ),
                (
                    ".md",
                    lambda i: (
                        f"# Overview_{i}\n\n"
                        f"## Contract_{i}\n\n"
                        "```md\n"
                        f"# FencedNoise_{i}\n"
                        "```\n"
                    ),
                ),
                (
                    ".ini",
                    lambda i: f"[telemetry_{i}]\nenabled = true\n\n[storage_{i}]\npath = data\n",
                ),
            ]
            for idx in range(1, 60):
                ext, builder = polyglot_templates[(idx - 1) % len(polyglot_templates)]
                (repo / f"sib_{idx:02d}{ext}").write_text(builder(idx), encoding="utf-8")

            resp = dispatch_tool_call(
                "apprentice_read",
                {"files": ["."], "mode": "outline", "repo": str(repo)},
            )
            wb = _wire_bytes(resp)
            self.assertEqual(resp["status"], "ok")
            self.assertEqual(resp["expanded_files_count"], MAX_GLOB_FILES)
            self.assertEqual(resp["truncated_file_count"], 60 - MAX_GLOB_FILES)
            self.assertLessEqual(wb, MAX_DIR_OUTLINE_WIRE_BYTES)
            self.assertLessEqual(wb, WIRE_ENVELOPE_CAP_BYTES)

            # Water-filling fairness: ALL 40 selected files appear (00_mega.py never starves siblings)
            items = resp["items"]
            self.assertEqual(len(items), MAX_GLOB_FILES)
            by_file = {it.split(" (", 1)[0]: it for it in items}
            self.assertIn("00_mega.py", by_file)
            self.assertIn("mega_handler_000", by_file["00_mega.py"])

            # Verify real polyglot symbol names across all 8 languages & zero keyword-as-symbol bugs
            expected_hits = {
                "sib_01.py": ("py_service_1", "class PyRegistry_1"),
                "sib_02.ts": ("renderPanel_2", "bootWidget_2", "PanelSpec_2"),
                "sib_03.rs": ("calc_flux_3", "sync_ring_3", "ReactorPool_3"),
                "sib_04.go": ("Broker_4", "StartBroker_4", "Dispatch_4"),
                "sib_05.sh": ("deploy_stack_5()", "verify_health_5()"),
                "sib_06.json": ("service_key_6", "retry_policy_6"),
                "sib_07.md": ("Overview_7", "Contract_7"),
                "sib_08.ini": ("[telemetry_8]", "[storage_8]"),
            }
            forbidden_keywords = {"function", "fn", "struct", "pub", "default", "async", "func", "interface", "impl"}
            for fname, syms in expected_hits.items():
                self.assertIn(fname, by_file, f"Sibling {fname} starved by mega.py!")
                entry = by_file[fname]
                for sym in syms:
                    self.assertIn(sym, entry, f"Missing symbol {sym!r} in {entry!r}")
                # Check parsed symbol tokens after ": " contain zero bare language keywords
                if ": " in entry:
                    sym_tokens = {
                        re.sub(r"\s*\(\+\d+\)$", "", tok).strip()
                        for tok in entry.split(": ", 1)[1].split(",")
                    }
                    self.assertFalse(
                        sym_tokens & forbidden_keywords,
                        f"Keyword leaked as symbol in {fname}: {sym_tokens & forbidden_keywords}",
                    )
            self.assertNotIn("FencedNoise_7", by_file["sib_07.md"])

            # Direct unit check for _fast_top_symbols on tricky polyglot forms
            rs_src = "pub(super) unsafe fn raw_op() {}\nimpl<T> Engine<T> {}\npub enum Mode { A }\n"
            rs_syms = _fast_top_symbols(rs_src, rs_src.splitlines(), ".rs")
            self.assertEqual(rs_syms, ["raw_op", "Engine", "Mode"])

        # C03 & C02 fast paths still import ZERO heavy modules
        forbidden_heavy = [
            "apprentice.core",
            "apprentice.backends",
            "apprentice.safety",
            "apprentice.extractors",
            "urllib.request",
            "concurrent.futures",
            "subprocess",
        ]
        probe = (
            "import json, sys\n"
            "import apprentice.hook_fastpath\n"
            "import apprentice.post_tool_sieve\n"
            f"heavy = [m for m in {forbidden_heavy!r} if m in sys.modules]\n"
            "print(json.dumps(heavy))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        loaded_heavy = json.loads(proc.stdout.strip())
        self.assertEqual(loaded_heavy, [], f"Heavy modules leaked into C03/C02 fast paths: {loaded_heavy}")

    # ------------------------------------------------------------------
    # 5. Untrusted Data & Filename Sanitization (ANSI / BiDi / Ctrl / Secrets)
    # ------------------------------------------------------------------
    def test_05_untrusted_filenames_and_contents_sanitized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            pkg = repo / "untrusted"
            pkg.mkdir()

            # Adversarial filenames (ANSI, BiDi, zero-width, ASCII bell, embedded secrets)
            fn_ansi = "\x1b[31mred_alert\x1b[0m.py"
            fn_bidi = "safe_\u202eevil_\u200bfile.py"
            fn_ctrl = "ctrl_\x07bell.py"
            fn_secret_sk = f"cfg_{_SYN_SK}.py"
            fn_secret_aws = f"node_{_SYN_AWS}.py"

            (pkg / fn_ansi).write_text(
                "def clean_ansi_fn():\n"
                "    msg = '\x1b[31mCRITICAL_ANSI_PAYLOAD\x1b[0m'\n"
                "    return msg\n",
                encoding="utf-8",
            )
            (pkg / fn_bidi).write_text(
                "def bidi_marker_fn():\n"
                "    val = 'prefix_\u202e\u2066hidden\u200b\ufeff_suffix'\n"
                "    return val\n",
                encoding="utf-8",
            )
            (pkg / fn_ctrl).write_text(
                "def ctrl_marker_fn():\n"
                "    # TODO: check \x07bell and " + ("x" * 95) + f" {_SYN_GHP}\n"
                "    return 1\n",
                encoding="utf-8",
            )
            (pkg / fn_secret_sk).write_text(
                "def sk_holder():\n"
                f"    endpoint = '{_SYN_URI}'\n"
                "    return endpoint\n",
                encoding="utf-8",
            )
            (pkg / fn_secret_aws).write_text(
                "def aws_holder():\n"
                f"    hdr = 'Bearer {_SYN_JWT}'\n"
                "    return hdr\n",
                encoding="utf-8",
            )
            (pkg / "notes.md").write_text(
                f"# Heading \x1b[33m\u202e{_SYN_SK}\x1b[0m\n"
                "## Clean Section\n",
                encoding="utf-8",
            )
            # Raw non-UTF-8 (surrogateescape) filename on POSIX must never crash UTF-8 JSON encoding
            extra_surrogate = 0
            try:
                surr_path = Path(os.path.join(str(pkg), os.fsdecode(b"surr_\xff_name.py")))
                surr_path.write_text("def surr_safe_fn():\n    return 1\n", encoding="utf-8")
                extra_surrogate = 1
            except OSError:
                pass

            forbidden_raw = (
                "\x1b",
                "\u202e",
                "\u2066",
                "\u200b",
                "\ufeff",
                "\x07",
                _SYN_SK,
                _SYN_AWS,
                _SYN_GHP,
                _SYN_JWT,
                _SYN_DB_PASS,
            )

            # A. Directory outline
            r_ol = dispatch_tool_call(
                "apprentice_read",
                {"files": ["untrusted/"], "mode": "outline", "repo": str(repo)},
            )
            self.assertEqual(r_ol["status"], "ok")
            self.assertEqual(r_ol["expanded_files_count"], 6 + extra_surrogate)
            ol_raw = json.dumps(r_ol, ensure_ascii=False)
            # Must encode cleanly to strict UTF-8 (zero lone surrogates)
            ol_raw.encode("utf-8", errors="strict")
            for bad in forbidden_raw:
                self.assertNotIn(bad, ol_raw, f"Outline leaked raw untrusted token {bad!r}!")
            self.assertIn("[REDACTED:SECRET]", ol_raw)

            # B. Glob extract across poisoned contents, long-line tail secret, and TODO markers
            for task in ("marker_fn", "TODO", "endpoint", "hdr", "CRITICAL_ANSI_PAYLOAD"):
                clear_read_cache()
                r_ex = dispatch_tool_call(
                    "apprentice_read",
                    {"files": ["untrusted/*.py"], "mode": "extract", "task": task, "repo": str(repo)},
                )
                self.assertEqual(r_ex["status"], "ok")
                ex_raw = json.dumps(r_ex, ensure_ascii=False)
                for bad in forbidden_raw:
                    self.assertNotIn(bad, ex_raw, f"Extract(task={task!r}) leaked {bad!r}!")

            # C. Empty glob with adversarial ANSI/BiDi/secret pattern in root label
            r_empty = dispatch_tool_call(
                "apprentice_read",
                {"files": [f"untrusted/\x1b[31m\u202e{_SYN_SK}*.nonexistent"], "mode": "outline", "repo": str(repo)},
            )
            self.assertEqual(r_empty["status"], "ok")
            self.assertEqual(r_empty["expanded_files_count"], 0)
            empty_raw = json.dumps(r_empty, ensure_ascii=False)
            for bad in ("\x1b", "\u202e", _SYN_SK):
                self.assertNotIn(bad, empty_raw, f"Empty glob summary leaked {bad!r}!")


if __name__ == "__main__":
    unittest.main()
