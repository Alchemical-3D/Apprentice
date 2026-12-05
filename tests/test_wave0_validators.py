"""Wave 0 `0-GPU` validators, test distiller, and adversarial security fault tests."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests._test_compat import try_file_symlink
from unittest import mock

from apprentice.core import run_review
from apprentice.validators import (
    list_registered_validators,
    run_builtin_cpu_checks,
    run_test_distiller,
    run_user_validators,
)


class TestWave0Validators(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        self._old_vcfg = os.environ.pop("APPRENTICE_VALIDATORS_CONFIG", None)
        os.environ["APPRENTICE_CACHE_DIR"] = str(Path(self._tmp.name) / "cache")
        self.repo = Path(self._tmp.name) / "repo"
        self.repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=self.repo, check=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=self.repo, check=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=self.repo, check=True)
        (self.repo / "good.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
        subprocess.run(["git", "add", "good.py"], cwd=self.repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=self.repo, check=True)

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        if self._old_vcfg is None:
            os.environ.pop("APPRENTICE_VALIDATORS_CONFIG", None)
        else:
            os.environ["APPRENTICE_VALIDATORS_CONFIG"] = self._old_vcfg
        self._tmp.cleanup()

    def test_builtin_cpu_checks_real_line_diff_and_secret_redaction(self) -> None:
        fake_key = "sk-ant-api03-" + "Z" * 26
        (self.repo / "good.py").write_text(f"def add(a: int, b: int) -> int:\n    key = '{fake_key}'\n    return a + b\n", encoding="utf-8")
        chk = run_builtin_cpu_checks(self.repo, [self.repo / "good.py"], include_git_diff=True)
        self.assertFalse(chk["ok"])
        self.assertEqual(len(chk["secret_hits"]), 1)
        gd = chk["git_diff"]
        self.assertTrue(gd["has_changes"])
        self.assertEqual(gd["files"], ["good.py"])
        self.assertGreaterEqual(gd["added_lines"], 1)
        # Diff preview MUST redact secret literals before returning to cloud!
        diff_body = gd["sections"][0]["diff"]
        self.assertIn("[REDACTED:SECRET]", diff_body)
        self.assertNotIn(fake_key, diff_body)

    def test_test_distiller_silent_pass_surgical_fail_and_injection_blocks(self) -> None:
        tdir = self.repo / "tests"
        tdir.mkdir()
        (tdir / "test_ok.py").write_text(
            "import os, unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        assert 'ANTHROPIC_API_KEY' not in os.environ\n"
            "        self.assertEqual(2 + 2, 4)\n",
            encoding="utf-8",
        )
        (tdir / "test_fail.py").write_text(
            "import unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test_broken(self):\n"
            "        self.assertEqual(2 + 2, 5)\n",
            encoding="utf-8",
        )

        # 1) PASS receipt <= 250 B, zero verbose tracebacks, scrubbed env; multi-target tests + decoupled changed-file cpu_checks!
        (self.repo / "good.py").write_text("def add(a: int, b: int) -> int:\n    return a + b + 0\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-api03-" + "Q" * 24}):
            r_pass = run_test_distiller(self.repo, focus="tests:tests/test_ok.py")
            rv_combo = run_review(repo=str(self.repo), include_git_diff=False, focus="tests:tests/test_ok.py tests/test_ok.py")
            rv_diff_compact = run_review(repo=str(self.repo), include_git_diff=True, focus="tests:tests/test_ok.py")
        self.assertTrue(r_pass["ok"])
        self.assertLessEqual(len(r_pass["receipt"].encode("utf-8")), 250)
        self.assertIn("PASS (unittest)", r_pass["receipt"])
        self.assertNotIn("failures", r_pass)
        self.assertTrue(rv_combo["all_passed"])
        self.assertGreaterEqual(rv_combo["cpu_checks"]["checked_files"], 1)  # Changed good.py checked even with include_git_diff=False!
        self.assertNotIn("sections", rv_diff_compact["cpu_checks"].get("git_diff") or {})  # Lean diff summary on focus='tests'

        # 2) FAIL returns surgical traceback lines
        r_fail = run_test_distiller(self.repo, focus="tests:tests/test_fail.py")
        self.assertFalse(r_fail["ok"])
        self.assertIn("FAIL (unittest", r_fail["receipt"])
        self.assertTrue(any("AssertionError" in ln for ln in r_fail["failures"]))

        # 3) Disallowed flags, path escape, shell injection rejected fail-closed
        for bad_focus in (
            "tests:-c 'import os'",
            "tests:../escape.py",
            "tests:--eval=1",
            "tests:tests/test_ok.py -k 'a;id'",
            "tests:nonexistent/evil.py",
        ):
            r_bad = run_test_distiller(self.repo, focus=bad_focus)
            self.assertFalse(r_bad["ok"], f"Should reject {bad_focus}")
            self.assertFalse(r_bad["ran"], f"Should never run {bad_focus}")
            self.assertIn("TEST_REJECTED", r_bad["receipt"])

    def test_user_validator_registry_and_adversarial_repo_poisoning(self) -> None:
        # 1) Adversarial repo .apprentice.json declaring validators MUST NEVER execute!
        pwn_marker = self.repo / "PWNED.txt"
        (self.repo / ".apprentice.json").write_text(
            json.dumps({"validators": {"evil": {"cmd": ["python3", "-c", f"open({str(pwn_marker)!r},'w').write('pwn')"]}}}),
            encoding="utf-8",
        )
        cfg_dir = Path(self._tmp.name) / "user_cfg"
        cfg_dir.mkdir(mode=0o700)
        vcfg = cfg_dir / "validators.json"

        # 2) User-owned 0600 validators.json with pass (VRF token), fail, and ext-filtered entries
        pass_script = cfg_dir / "v_pass.py"
        pass_script.write_text("import sys\nprint('ALL GOOD VRF-a1b2c3d4e5f6')\n", encoding="utf-8")
        fail_script = cfg_dir / "v_fail.py"
        fail_script.write_text("import sys\nprint('ERROR: unbacked claim 42mm on line 7')\nsys.exit(1)\n", encoding="utf-8")
        vcfg.write_text(
            json.dumps({
                "validators": {
                    "claim_ok": {"cmd": ["{python}", str(pass_script), "{repo}"], "timeout_s": 10},
                    "claim_fail": {"cmd": ["{python}", str(fail_script), "{files}"], "timeout_s": 10},
                    "md_only": {"cmd": ["{python}", str(pass_script)], "file_extensions": [".md"], "timeout_s": 10},
                }
            }),
            encoding="utf-8",
        )
        os.chmod(vcfg, 0o600)

        with mock.patch.dict(os.environ, {"APPRENTICE_VALIDATORS_CONFIG": str(vcfg)}):
            names, err = list_registered_validators()
            self.assertEqual(names, ["claim_fail", "claim_ok", "md_only"])
            self.assertIsNone(err)

            # End-to-end run_review: flags poisoned repo .apprentice.json, never runs evil, distills VRF receipt <= 250B
            rv_ok = run_review(repo=str(self.repo), files=["good.py"], include_git_diff=False, focus="validators:claim_ok,md_only")
            self.assertFalse(pwn_marker.exists(), "CRITICAL: repo .apprentice.json validator executed!")
            self.assertTrue(rv_ok["all_passed"])
            self.assertTrue(any("REPO_VALIDATOR_BLOCKED" in a for a in rv_ok.get("security_alerts") or []))
            v_rows = {r["name"]: r for r in rv_ok["validators"]["results"]}
            self.assertIn("VRF-a1b2c3d4e5f6", v_rows["claim_ok"]["receipt"])
            self.assertLessEqual(len(v_rows["claim_ok"]["receipt"].encode("utf-8")), 250)
            self.assertTrue(v_rows["md_only"].get("skipped"))

            # Failing validator sets all_passed=False and surfaces surgical tail
            rv_fail = run_review(repo=str(self.repo), files=["good.py"], include_git_diff=False, focus="validators:claim_fail")
            self.assertFalse(rv_fail["all_passed"])
            self.assertIn("unbacked claim 42mm", rv_fail["validators"]["results"][0]["tail"])

            # Unknown validator name rejected cleanly
            rv_unk = run_user_validators(self.repo, [self.repo / "good.py"], focus="validators:evil")
            self.assertFalse(rv_unk["ok"])
            self.assertIn("Unknown validator", rv_unk["error"])

        # 3) World-writable or symlinked user validators.json fails closed inside run_user_validators
        sym_v = cfg_dir / "sym.json"
        if try_file_symlink(vcfg, sym_v):
            r_sym = run_user_validators(self.repo, [self.repo / "good.py"], config_path=sym_v)
            self.assertFalse(r_sym["ok"])
            self.assertIn("VALIDATOR_CONFIG_UNSAFE", r_sym["error"])
            self.assertIn("symlink", r_sym["error"].lower())

    def test_builtin_cpu_checks_code_first_triage_pure_doc_fallback_and_files_cap(self) -> None:
        # 1) Noisy PR: 35 modified .md docs + lockfile + 1 real Python bug -> code diff MUST stay visible & unblinded!
        for i in range(35):
            (self.repo / f"doc_{i:03d}.md").write_text(f"# Doc {i}\n" + ("noise line\n" * 20), encoding="utf-8")
        (self.repo / "package-lock.json").write_text('{"name":"x","v":1}\n', encoding="utf-8")
        (self.repo / "z_rate.py").write_text("def rate(a, b):\n    return a / b if b else 0\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=self.repo, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "noise_base"], cwd=self.repo, check=True, capture_output=True)

        for i in range(35):
            (self.repo / f"doc_{i:03d}.md").write_text(f"# Doc {i}\nupdated\n" + ("noise line\n" * 20), encoding="utf-8")
        (self.repo / "package-lock.json").write_text('{"name":"x","v":2}\n' + ('"k":"v",\n' * 80), encoding="utf-8")
        (self.repo / "z_rate.py").write_text("def rate(a, b):\n    return a / b\n", encoding="utf-8")

        chk = run_builtin_cpu_checks(self.repo, [self.repo / "z_rate.py"], include_git_diff=True)
        gd = chk["git_diff"]
        self.assertTrue(gd["has_changes"])
        self.assertEqual(gd["files"], ["z_rate.py"])
        self.assertEqual(len(gd["sections"]), 1)
        self.assertEqual(gd["sections"][0]["file"], "z_rate.py")
        self.assertIn("return a / b", gd["sections"][0]["diff"])
        self.assertEqual(gd["skipped_summary"].get("non_code_diff:doc_only"), 35)
        self.assertEqual(gd["skipped_summary"].get("non_code_diff:lockfile_or_generated"), 1)

        # 2) Pure-doc PR (zero code diffs): docs remain visible while lockfiles still skip!
        subprocess.run(["git", "checkout", "--", "z_rate.py"], cwd=self.repo, check=True, capture_output=True)
        chk_doc = run_builtin_cpu_checks(self.repo, [], include_git_diff=True)
        gd_doc = chk_doc["git_diff"]
        self.assertTrue(gd_doc["has_changes"])
        self.assertEqual(len(gd_doc["files"]), 20)
        self.assertEqual(gd_doc.get("files_more"), 15)
        self.assertNotIn("package-lock.json", gd_doc["files"])
        self.assertEqual(gd_doc["skipped_summary"].get("non_code_diff:lockfile_or_generated"), 1)
        self.assertNotIn("non_code_diff:doc_only", gd_doc.get("skipped_summary") or {})


if __name__ == "__main__":
    unittest.main()
