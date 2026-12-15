"""Slice 2 Headless Batch Worker tests + 8-vector Red-Team & Concurrency suite."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from apprentice.backends import ModelProfile
from apprentice.cli_batch import (
    MAX_BATCH_JOBS,
    MAX_BATCH_MANIFEST_BYTES,
    load_batch_manifest,
    run_batch,
)
from apprentice.cli_headless import EXIT_ERROR, EXIT_FINDINGS, EXIT_OK, format_cli_output

REPO_ROOT = Path(__file__).resolve().parent.parent


def _mk_profile(state: str = "ONLINE_READY", vram_regime: str = "full_vram") -> ModelProfile:
    return ModelProfile(
        backend="llama.cpp",
        api_url="http://127.0.0.1:8080/v1",
        state=state,
        model_id="test-model",
        context_length=65536,
        tier="L",
        is_thinking_model=False,
        pp_tok_s=1000.0,
        tg_tok_s=50.0,
        max_slots=2,
        allow_deep=True,
        vram_regime=vram_regime,
    )


class TestBatchManifestAndPolicyRedTeam(unittest.TestCase):
    """Vectors 1–4: Manifest parsing, caps, command injection, policy escalation, and path attacks."""

    def test_parses_json_object_json_list_and_jsonl_with_comments(self) -> None:
        j_obj = json.dumps({"jobs": [{"id": "j1", "cmd": "status", "check": True}]})
        jobs, err, fmt = load_batch_manifest("-", batch_gpu_policy="off", stdin_text=j_obj)
        self.assertIsNone(err)
        self.assertEqual(fmt, "json")
        self.assertEqual(len(jobs or []), 1)

        j_list = json.dumps([{"cmd": "status"}, {"cmd": "read", "files": ["apprentice/__init__.py"], "mode": "outline"}])
        jobs2, err2, fmt2 = load_batch_manifest("-", batch_gpu_policy="off", stdin_text=j_list)
        self.assertIsNone(err2)
        self.assertEqual(fmt2, "json")
        self.assertEqual([j["id"] for j in (jobs2 or [])], ["job_1", "job_2"])

        jsonl = (
            "# Nightly batch manifest\n"
            "\n"
            '{"id": "s1", "cmd": "status"}\n'
            '{"id": "r1", "cmd": "read", "mode": "outline", "files": ["apprentice/__init__.py"]}\n'
        )
        jobs3, err3, fmt3 = load_batch_manifest("-", batch_gpu_policy="off", stdin_text=jsonl)
        self.assertIsNone(err3)
        self.assertEqual(fmt3, "jsonl")
        self.assertEqual([j["id"] for j in (jobs3 or [])], ["s1", "r1"])

    def test_rejects_malformed_empty_oversized_and_too_many_jobs(self) -> None:
        for bad in ("", "   \n# comment only\n", "{bad json", '{"jobs": []}', '{"not_jobs": []}', "[]", "[123]"):
            jobs, err, _ = load_batch_manifest("-", batch_gpu_policy="off", stdin_text=bad)
            self.assertIsNone(jobs)
            self.assertIsNotNone(err)

        # >64 jobs rejected
        too_many = json.dumps({"jobs": [{"cmd": "status"} for _ in range(MAX_BATCH_JOBS + 1)]})
        jobs, err, _ = load_batch_manifest("-", batch_gpu_policy="off", stdin_text=too_many)
        self.assertIsNone(jobs)
        self.assertIn("maximum", (err or "").lower())

        # >256 KiB manifest rejected
        oversized = " " * (MAX_BATCH_MANIFEST_BYTES + 10)
        jobs, err, _ = load_batch_manifest("-", batch_gpu_policy="off", stdin_text=oversized)
        self.assertIsNone(jobs)
        self.assertIn("byte cap", (err or "").lower())

        # Duplicate and unsafe IDs rejected
        dup = json.dumps({"jobs": [{"id": "a", "cmd": "status"}, {"id": "a", "cmd": "status"}]})
        self.assertIsNone(load_batch_manifest("-", batch_gpu_policy="off", stdin_text=dup)[0])
        bad_id = json.dumps({"jobs": [{"id": "bad id; rm", "cmd": "status"}]})
        self.assertIsNone(load_batch_manifest("-", batch_gpu_policy="off", stdin_text=bad_id)[0])

    def test_rejects_disallowed_commands_and_gpu_policy_escalation(self) -> None:
        for bad_cmd in ("draft", "lifecycle", "mcp", "hook", "on", "0gpu", "off", "calibrate", "; rm -rf /"):
            manifest = json.dumps({"jobs": [{"cmd": bad_cmd}]})
            jobs, err, _ = load_batch_manifest("-", batch_gpu_policy="off", stdin_text=manifest)
            self.assertIsNone(jobs, f"cmd={bad_cmd} must be rejected")
            self.assertIn("disallowed", (err or "").lower())

        # Escalation: batch=off -> job=auto or require MUST fail
        for esc in ("auto", "require"):
            m = json.dumps({"jobs": [{"cmd": "status", "gpu_policy": esc}]})
            jobs, err, _ = load_batch_manifest("-", batch_gpu_policy="off", stdin_text=m)
            self.assertIsNone(jobs)
            self.assertIn("escalation", (err or "").lower())

        # Escalation: batch=auto -> job=require MUST fail
        m2 = json.dumps({"jobs": [{"cmd": "status", "gpu_policy": "require"}]})
        self.assertIsNone(load_batch_manifest("-", batch_gpu_policy="auto", stdin_text=m2)[0])

        # Restriction: batch=require -> job=off MUST be allowed
        m3 = json.dumps({"jobs": [{"cmd": "status", "gpu_policy": "off"}]})
        jobs3, err3, _ = load_batch_manifest("-", batch_gpu_policy="require", stdin_text=m3)
        self.assertIsNone(err3)
        self.assertEqual((jobs3 or [])[0]["gpu_policy"], "off")

    def test_manifest_path_symlink_forbidden_dir_and_control_chars_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            real = base / "jobs.json"
            real.write_text('{"jobs": [{"cmd": "status"}]}\n', encoding="utf-8")

            sym = base / "sym.json"
            sym.symlink_to(real)
            self.assertIsNone(load_batch_manifest(str(sym), batch_gpu_policy="off")[0])

            real_dir = base / "d"
            real_dir.mkdir()
            (real_dir / "j.json").write_text('{"jobs": [{"cmd": "status"}]}\n', encoding="utf-8")
            sym_dir = base / "sym_d"
            sym_dir.symlink_to(real_dir)
            self.assertIsNone(load_batch_manifest(str(sym_dir / "j.json"), batch_gpu_policy="off")[0])

            ssh_dir = base / ".ssh"
            ssh_dir.mkdir()
            (ssh_dir / "j.json").write_text('{"jobs": [{"cmd": "status"}]}\n', encoding="utf-8")
            self.assertIsNone(load_batch_manifest(str(ssh_dir / "j.json"), batch_gpu_policy="off")[0])

            self.assertIsNone(load_batch_manifest(str(base), batch_gpu_policy="off")[0])
            self.assertIsNone(load_batch_manifest(str(base / "missing.json"), batch_gpu_policy="off")[0])
            self.assertIsNone(load_batch_manifest(str(base / "bad\x00.json"), batch_gpu_policy="off")[0])


class TestBatchExecutionConcurrencyAndRedTeam(unittest.TestCase):
    """Vectors 5–8: Concurrency ordering, partial/fail-fast rollup, redaction, and subprocess E2E."""

    def test_16_parallel_0gpu_jobs_preserve_deterministic_order(self) -> None:
        target_files = [
            "apprentice/__init__.py",
            "apprentice/__main__.py",
            "apprentice/cli_headless.py",
            "apprentice/cli_batch.py",
            "apprentice/capabilities.py",
            "apprentice/gpu_probe.py",
            "apprentice/mcp_stdio.py",
            "apprentice/_text_safety.py",
        ]
        jobs = []
        for i, fp in enumerate(target_files):
            jobs.append({"id": f"rd_{i:02d}", "cmd": "read", "mode": "outline", "files": [fp]})
            jobs.append({"id": f"rv_{i:02d}", "cmd": "review", "files": [fp], "include_git_diff": False, "focus": ""})
        manifest_text = json.dumps({"jobs": jobs})

        res_par = run_batch(
            manifest_path="-",
            gpu_policy="off",
            max_workers=4,
            default_repo=str(REPO_ROOT),
            stdin_text=manifest_text,
        )
        self.assertEqual(res_par["exit_code"], EXIT_OK, res_par)
        self.assertEqual(res_par["status"], "ok")
        self.assertEqual(res_par["jobs_total"], 16)
        self.assertEqual(res_par["counts"], {"ok": 16, "findings": 0, "error": 0, "skipped": 0})
        self.assertEqual([r["index"] for r in res_par["results"]], list(range(16)))
        self.assertEqual([r["id"] for r in res_par["results"]], [j["id"] for j in jobs])

    def test_partial_failure_rollup_and_fail_fast_skip(self) -> None:
        manifest = json.dumps({
            "jobs": [
                {"id": "ok_job", "cmd": "read", "mode": "outline", "files": ["apprentice/__init__.py"]},
                {"id": "find_job", "cmd": "review", "repo": str(REPO_ROOT), "files": ["apprentice/__init__.py"], "include_git_diff": False},
                {"id": "tail_job", "cmd": "read", "mode": "outline", "files": ["apprentice/__init__.py"]},
            ]
        })

        # 1) Findings in job 2 without fail-fast -> job 3 still runs, aggregate rc=1
        with mock.patch("apprentice.core.run_review", return_value={"status": "ok", "all_passed": False}):
            res = run_batch(manifest_path="-", gpu_policy="off", max_workers=2, default_repo=str(REPO_ROOT), stdin_text=manifest)
        self.assertEqual(res["exit_code"], EXIT_FINDINGS)
        self.assertEqual(res["status"], "partial")
        self.assertEqual(res["counts"], {"ok": 2, "findings": 1, "error": 0, "skipped": 0})

        # 2) Same manifest with --fail-fast -> job 3 is skipped, aggregate rc=1
        with mock.patch("apprentice.core.run_review", return_value={"status": "ok", "all_passed": False}):
            res_ff = run_batch(
                manifest_path="-", gpu_policy="off", max_workers=4, fail_fast=True,
                default_repo=str(REPO_ROOT), stdin_text=manifest,
            )
        self.assertTrue(res_ff["fail_fast_aborted"])
        self.assertEqual(res_ff["exit_code"], EXIT_FINDINGS)
        self.assertEqual(res_ff["counts"], {"ok": 1, "findings": 1, "error": 0, "skipped": 1})
        self.assertEqual(res_ff["results"][2]["status"], "skipped")

        # 3) Batch --gpu-policy require with offline backend fails fast before running any job
        with mock.patch("apprentice.backends.discover_backend", return_value=_mk_profile("OFFLINE")), \
             mock.patch("apprentice.core.run_read") as m_read:
            res_off = run_batch(manifest_path="-", gpu_policy="require", default_repo=str(REPO_ROOT), stdin_text=manifest)
        self.assertEqual(res_off["exit_code"], EXIT_ERROR)
        self.assertEqual(res_off["status"], "unavailable")
        self.assertEqual(res_off["results"], [])
        m_read.assert_not_called()

    def test_batch_secret_redaction_and_formatters(self) -> None:
        fake_tok = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4J3i2"
        manifest = json.dumps({"jobs": [{"id": "j1", "cmd": "read", "mode": "outline", "files": ["a.py"]}]})
        with mock.patch("apprentice.core.run_read", return_value={"status": "ok", "summary": f"token={fake_tok}"}):
            res = run_batch(manifest_path="-", gpu_policy="off", default_repo=str(REPO_ROOT), stdin_text=manifest)
        for fmt in ("json", "summary", "markdown"):
            txt = format_cli_output("batch", res, fmt=fmt, exit_code=res["exit_code"])
            self.assertNotIn(fake_tok, txt)
            if fmt == "markdown":
                self.assertIn("| `j1` | `read` | `ok` | `0` |", txt)

    def test_subprocess_batch_jsonl_stdin_markdown_output_and_hook_zero_import(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        jsonl = (
            '{"id": "init_outline", "cmd": "read", "mode": "outline", "files": ["apprentice/__init__.py"]}\n'
            '{"id": "init_review", "cmd": "review", "files": ["apprentice/__init__.py"], "include_git_diff": false}\n'
        )
        with tempfile.TemporaryDirectory() as td:
            out_md = Path(td) / "daily_batch.md"
            p = subprocess.run(
                [
                    sys.executable, "-B", "-m", "apprentice", "batch",
                    "--manifest", "-", "--repo", str(REPO_ROOT),
                    "--gpu-policy", "off", "--max-workers", "2",
                    "--format", "markdown", "--output", str(out_md), "--quiet",
                ],
                input=jsonl, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(p.returncode, EXIT_OK, p.stderr)
            self.assertEqual(p.stdout.strip(), "")
            md = out_md.read_text(encoding="utf-8")
            self.assertIn("## Apprentice `batch` Report", md)
            self.assertIn("| `init_outline` | `read` | `ok` | `0` |", md)
            self.assertIn("| `init_review` | `review` | `ok` | `0` |", md)

        # Hook fast-path must NOT import cli_batch
        probe = (
            "import json, sys; "
            "from apprentice.__main__ import main; "
            "rc = main(['hook']); "
            "sys.stderr.write(json.dumps({'rc': rc, 'has_batch': 'apprentice.cli_batch' in sys.modules}))"
        )
        p_hook = subprocess.run(
            [sys.executable, "-B", "-c", probe],
            input="{}", cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False,
        )
        self.assertEqual(p_hook.returncode, 0, p_hook.stderr)
        self.assertFalse(json.loads(p_hook.stderr.strip().splitlines()[-1])["has_batch"])


if __name__ == "__main__":
    unittest.main()
