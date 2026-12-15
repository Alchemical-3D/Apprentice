"""Deep adversarial Red-Team sweep across Headless CLI, Batch, and Digest (14 vectors)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import apprentice.__main__ as main_mod
from apprentice.backends import ModelProfile
from apprentice.cli_batch import load_batch_manifest, run_batch
from apprentice.cli_digest import run_digest
from apprentice.cli_headless import (
    EXIT_ERROR,
    EXIT_FINDINGS,
    EXIT_OK,
    classify_exit_code,
    format_cli_output,
    should_use_strict_exit,
    validate_safe_cli_path,
    write_cli_output,
)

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


class TestDeepRedTeamSweep(unittest.TestCase):
    """Adversarial attack vectors targeting special files, type traps, SSRF, traversal, and formatting."""

    def test_v01_fifo_and_char_device_blocked_fail_closed(self) -> None:
        """Attack: Point --manifest, --input, or --output at a FIFO or /dev/zero to hang/OOM."""
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            if hasattr(os, "mkfifo"):
                fifo = base / "trap.fifo"
                os.mkfifo(str(fifo))
                self.assertIsNone(validate_safe_cli_path(str(fifo), must_exist=True, label="Manifest")[0])
                self.assertIsNone(load_batch_manifest(str(fifo), batch_gpu_policy="off")[0])
                self.assertEqual(run_digest(task="summarize", input_path=str(fifo), gpu_policy="off")["exit_code"], EXIT_ERROR)
                self.assertFalse(write_cli_output(str(fifo), "data")[0])

            if Path("/dev/zero").exists():
                self.assertIsNone(validate_safe_cli_path("/dev/zero", must_exist=True, label="Input")[0])
                self.assertEqual(run_digest(task="summarize", input_path="/dev/zero", gpu_policy="off")["exit_code"], EXIT_ERROR)
                self.assertIsNone(load_batch_manifest("/dev/zero", batch_gpu_policy="off")[0])

    def test_v02_bool_as_int_fail_open_traps_blocked(self) -> None:
        """Attack: Python bool is subclass of int (False==0, True==1) — must not bypass exit codes or caps."""
        self.assertEqual(classify_exit_code("batch", {"status": "error", "exit_code": False}), EXIT_ERROR)
        self.assertEqual(classify_exit_code("digest", {"status": "error", "exit_code": False}), EXIT_ERROR)
        self.assertEqual(classify_exit_code("batch", {"status": "error", "exit_code": True}), EXIT_ERROR)

        # Boolean max_workers must be rejected, not coerced to 1 or 0
        m = json.dumps({"jobs": [{"cmd": "status"}]})
        r_bool_w = run_batch(manifest_path="-", gpu_policy="off", max_workers=True, stdin_text=m)  # type: ignore[arg-type]
        self.assertEqual(r_bool_w["exit_code"], EXIT_ERROR)

        # Boolean max_tokens / timeout must be rejected
        r_bool_t = run_digest(task="summarize", stdin_text="hello", gpu_policy="off", max_tokens=True)  # type: ignore[arg-type]
        self.assertEqual(r_bool_t["exit_code"], EXIT_ERROR)

    def test_v03_nan_and_inf_timeout_rejected_fail_closed(self) -> None:
        """Attack: NaN / +Inf / -Inf timeout must fail closed instead of silently clamping."""
        for bad_to in (float("nan"), float("inf"), float("-inf"), -10.0, 0.0):
            res = run_digest(task="summarize", stdin_text="hello", gpu_policy="off", timeout_s=bad_to)
            self.assertEqual(res["exit_code"], EXIT_ERROR, f"timeout={bad_to} must fail closed")

    def test_v04_degraded_offload_fallback_reason_accurate(self) -> None:
        """Truth check: auto fallback on ONLINE_READY + degraded_offload must report degraded_offload, not online_ready."""
        with mock.patch("apprentice.backends.discover_backend", return_value=_mk_profile("ONLINE_READY", "degraded_offload")):
            res = run_digest(task="find error", gpu_policy="auto", stdin_text="ERROR test\n")
        self.assertEqual(res["exit_code"], EXIT_OK)
        self.assertEqual(res["tier"], "0-GPU")
        self.assertEqual(res["fallback_reason"], "backend_degraded_offload")

    def test_v05_batch_manifest_per_job_ssrf_api_url_rejected_at_load_time(self) -> None:
        """Attack: Per-job non-loopback api_url (cloud metadata / LAN SSRF) must be rejected before running."""
        for bad_url in (
            "http://169.254.169.254/latest/meta-data",
            "http://0.0.0.0:8080/v1",
            "http://192.168.1.10:8080/v1",
            "file:///etc/passwd",
        ):
            m = json.dumps({"jobs": [{"id": "ssrf", "cmd": "status", "api_url": bad_url}]})
            jobs, err, _ = load_batch_manifest("-", batch_gpu_policy="auto", stdin_text=m)
            self.assertIsNone(jobs, f"SSRF api_url={bad_url} must be rejected at manifest load")
            self.assertIsNotNone(err)

    def test_v06_traversal_into_forbidden_dir_and_windows_ads_rejected(self) -> None:
        """Attack: Dot-dot traversal landing in .ssh, whitespace-padded CON, and Windows ADS colon."""
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ssh = base / ".ssh"
            ssh.mkdir()
            safe = base / "safe"
            safe.mkdir()

            # Traversal via .. into .ssh
            trav = str(safe / ".." / ".ssh" / "evil.md")
            self.assertIsNone(validate_safe_cli_path(trav, must_exist=False, label="Output")[0])

            # Whitespace-padded reserved names & Windows ADS colon in filename
            for bad_name in (" CON .txt", "nul.md", "report.md:stream"):
                self.assertIsNone(
                    validate_safe_cli_path(str(safe / bad_name), must_exist=False, label="Output")[0],
                    f"Filename {bad_name!r} must be rejected",
                )

    def test_v07_binary_and_invalid_utf8_payloads_fail_closed(self) -> None:
        """Attack: Binary ELF header / invalid UTF-8 bytes fed to manifest or digest."""
        with tempfile.TemporaryDirectory() as td:
            bad_bin = Path(td) / "bin.dat"
            bad_bin.write_bytes(b"\x7fELF\xff\xfe\x00\x01invalid_utf8")
            self.assertEqual(run_digest(task="summarize", input_path=str(bad_bin), gpu_policy="off")["exit_code"], EXIT_ERROR)
            self.assertIsNone(load_batch_manifest(str(bad_bin), batch_gpu_policy="off")[0])

    def test_v08_non_json_serializable_and_secret_dict_keys_safe(self) -> None:
        """Attack: Non-JSON object (Path/set) or secret embedded in a dict key must not crash or leak."""
        fake_key = "ghp_" + "M1n2B3v4C5x6Z7l8K9j0H1g2F3d4S5a6P7o8"
        weird = {
            "status": "ok",
            f"key_{fake_key}": Path("/some/path"),
            "tags": {"a", "b"},
        }
        out = format_cli_output("read", weird, fmt="json", exit_code=EXIT_OK)
        self.assertNotIn(fake_key, out)
        parsed = json.loads(out)
        self.assertEqual(parsed["status"], "ok")

    def test_v09_markdown_table_injection_sanitized(self) -> None:
        """Attack: Pipe/newline characters in status/summary/job fields must not break GFM tables."""
        res = {
            "status": "ok",
            "exit_code": EXIT_OK,
            "jobs_total": 1,
            "counts": {"ok": 1, "findings": 0, "error": 0, "skipped": 0},
            "results": [{"id": "j1", "cmd": "read", "status": "ok|evil\n|injected|", "exit_code": 0, "elapsed_s": 0.01}],
        }
        md = format_cli_output("batch", res, fmt="markdown", exit_code=EXIT_OK)
        self.assertNotIn("\n|injected|", md)

    def test_v10_strict_exit_env_var_malformed_values_safe(self) -> None:
        """Attack: Garbage/false env values must not accidentally enable strict exit."""
        args = main_mod.build_parser().parse_args(["read", "--file", "a.py"])
        for val in ("", "0", "false", "no", "off", "garbage", "2"):
            with mock.patch.dict(os.environ, {"APPRENTICE_CLI_STRICT_EXIT": val}):
                self.assertFalse(should_use_strict_exit(args), f"env={val!r} should not enable strict exit")
        for val in ("1", "true", "TRUE", "yes", "on"):
            with mock.patch.dict(os.environ, {"APPRENTICE_CLI_STRICT_EXIT": val}):
                self.assertTrue(should_use_strict_exit(args), f"env={val!r} should enable strict exit")

    def test_v11_digest_non_dict_or_empty_llm_response_fails_closed(self) -> None:
        """Attack: Backend returns None, non-dict, or empty content -> must fail closed (rc=2)."""
        for bad_llm in (None, "raw_string", {"content": ""}, {"content": "   \n"}):
            with mock.patch("apprentice.backends.discover_backend", return_value=_mk_profile()), \
                 mock.patch("apprentice.backends.chat_completion", return_value=bad_llm):
                res = run_digest(task="summarize", gpu_policy="require", stdin_text="hello world")
            self.assertEqual(res["exit_code"], EXIT_ERROR, f"bad_llm={bad_llm!r} must fail closed")

    def test_v12_jsonl_unicode_bom_and_crlf_portable(self) -> None:
        """Portability: Windows CRLF and UTF-8 BOM in JSONL manifests must parse cleanly."""
        jsonl_bom = '\ufeff{"id": "w1", "cmd": "status"}\r\n{"id": "w2", "cmd": "status"}\r\n'
        jobs, err, fmt = load_batch_manifest("-", batch_gpu_policy="off", stdin_text=jsonl_bom)
        self.assertIsNone(err, f"BOM+CRLF failed: {err}")
        self.assertEqual(fmt, "jsonl")
        self.assertEqual([j["id"] for j in (jobs or [])], ["w1", "w2"])


if __name__ == "__main__":
    unittest.main()
