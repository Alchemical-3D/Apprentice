"""Unit & adversarial red-team tests for 0-GPU PostToolUse Command Retry Loop Breaker."""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from apprentice.post_tool_sieve import (
    LOOP_BREAKER_TTL_S,
    POST_TOOL_MAX_DIGEST_BYTES,
    _record_cmd_failure_streak,
    evaluate_post_tool_use,
)


def _claude_payload(conv_id: str, cmd: str, output: str, exit_code: int) -> dict:
    return {
        "hook_event_name": "PostToolUse",
        "session_id": conv_id,
        "tool_name": "Bash",
        "tool_input": {"command": cmd},
        "tool_response": {"stdout": output, "exitCode": exit_code},
    }


def _agy_payload(art_dir: Path, step: int, conv_id: str, cmd: str, output: str, exit_code: int) -> dict:
    out_p = art_dir / ".system_generated" / "steps" / str(step) / "output.txt"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(f"Command exited with code {exit_code}.\n\nCommand output:\n{output}\n", encoding="utf-8")
    return {
        "hookEventName": "PostToolUse",
        "conversationId": conv_id,
        "artifactDirectoryPath": str(art_dir),
        "stepIdx": step,
        "error": exit_code != 0,
        "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}},
    }


class TestPostToolLoopBreaker(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_cache = os.environ.get("APPRENTICE_CACHE_DIR")
        os.environ["APPRENTICE_CACHE_DIR"] = self._tmp.name

    def tearDown(self) -> None:
        if self._old_cache is None:
            os.environ.pop("APPRENTICE_CACHE_DIR", None)
        else:
            os.environ["APPRENTICE_CACHE_DIR"] = self._old_cache
        self._tmp.cleanup()

    def test_progress_with_changing_errors_or_counts_never_triggers_loop_breaker(self) -> None:
        # Different exception types
        errs = [
            "Traceback:\n  File 'a.py', line 10\nImportError: No module named foo\n",
            "Traceback:\n  File 'a.py', line 22\nKeyError: 'missing_key'\n",
            "Traceback:\n  File 'a.py', line 35\nAssertionError: 1 != 2\n",
        ]
        for err in errs:
            res = evaluate_post_tool_use(_claude_payload("conv-prog1", "pytest tests/test_a.py", err, 1), dialect="claude")
            self.assertNotIn("[APPRENTICE LOOP-BREAKER]", res["hookSpecificOutput"]["additionalContext"])

        # Shrinking numerical failure counts & changing HTTP status codes represent real progress!
        num_errs = [
            "FAILED (failures=3) AssertionError: 1 != 10\n",
            "FAILED (failures=2) AssertionError: 5 != 10\n",
            "FAILED (failures=1) AssertionError: 9 != 10\n",
        ]
        for err in num_errs:
            res = evaluate_post_tool_use(_claude_payload("conv-prog2", "pytest tests/test_a.py", err, 1), dialect="claude")
            self.assertNotIn("[APPRENTICE LOOP-BREAKER]", res["hookSpecificOutput"]["additionalContext"])

        http_errs = ["HTTP 401 Unauthorized\n", "HTTP 404 Not Found\n", "HTTP 500 Server Error\n"]
        for err in http_errs:
            res = evaluate_post_tool_use(_claude_payload("conv-prog3", "curl https://api.example/v1", err, 22), dialect="claude")
            self.assertNotIn("[APPRENTICE LOOP-BREAKER]", res["hookSpecificOutput"]["additionalContext"])

    def test_identical_error_with_volatile_noise_flag_variations_and_interleaved_passes_triggers_at_x3(self) -> None:
        art = Path(self._tmp.name) / "art"
        cmds = [
            "pytest -q tests/test_a.py",
            "pytest -vv tests/test_a.py",
            "pytest --tb=short tests/test_a.py",
            "pytest tests/test_a.py",
            "pytest -x tests/test_a.py",
            "pytest tests/test_a.py",
        ]
        for i, cmd in enumerate(cmds, start=1):
            err = (
                f"2026-12-16T18:00:0{i}Z pid={1000+i} obj=0xdead000{i} tmp=/tmp/run_{i}/x.py in 0.{i}2s\n"
                f"  File 'a.py', line {10+i}, in run\n"
                "ModuleNotFoundError: No module named 'bogus_pkg'\n"
            )
            res = evaluate_post_tool_use(_agy_payload(art, i * 2, "conv-loop", cmd, err, 1), dialect="agy")
            digest = res["overwriteResult"]
            self.assertLessEqual(len(json.dumps(res).encode("utf-8")), POST_TOOL_MAX_DIGEST_BYTES)
            if i in (3, 6):
                self.assertIn(f"[APPRENTICE LOOP-BREAKER] Identical failure x{i}", digest)
            else:
                self.assertNotIn("[APPRENTICE LOOP-BREAKER]", digest)
            # Interleaved passing commands for DIFFERENT targets must NOT reset test_a.py's streak!
            ok_other = evaluate_post_tool_use(
                _agy_payload(art, i * 2 + 1, "conv-loop", "pytest tests/test_b.py", "1 passed", 0), dialect="agy",
            )
            self.assertEqual(ok_other, {})

    def test_same_command_passing_resets_streak_and_deletes_state_file(self) -> None:
        err = "AssertionError: expected True\n"
        for _ in range(2):
            evaluate_post_tool_use(_claude_payload("conv-rst", "python3 -B -m unittest tests.test_x", err, 1), dialect="claude")
        ok_res = evaluate_post_tool_use(_claude_payload("conv-rst", "python3 -B -m unittest tests.test_x", "OK", 0), dialect="claude")
        self.assertEqual(ok_res, {})
        streak_file = Path(self._tmp.name) / "hook_state" / "cmd_streaks_conv-rst.json"
        self.assertFalse(streak_file.exists())
        r3 = evaluate_post_tool_use(_claude_payload("conv-rst", "python3 -B -m unittest tests.test_x", err, 1), dialect="claude")
        self.assertNotIn("[APPRENTICE LOOP-BREAKER]", r3["hookSpecificOutput"]["additionalContext"])

    def test_ttl_expiry_resets_stale_streak(self) -> None:
        t0 = 1_700_000_000.0
        self.assertEqual(_record_cmd_failure_streak("conv-ttl", "pytest tests/a.py", 1, ["L1: BoomError"], now=t0), 0)
        self.assertEqual(_record_cmd_failure_streak("conv-ttl", "pytest tests/a.py", 1, ["L1: BoomError"], now=t0 + 10.0), 0)
        # After TTL expires, count resets to 1 (does not trigger x3)
        self.assertEqual(
            _record_cmd_failure_streak("conv-ttl", "pytest tests/a.py", 1, ["L1: BoomError"], now=t0 + LOOP_BREAKER_TTL_S + 20.0),
            0,
        )

    def test_privacy_zero_plaintext_secrets_on_disk_and_zero_io_on_healthy_passing_runs(self) -> None:
        t0 = time.perf_counter()
        for _ in range(50):
            res = evaluate_post_tool_use(_claude_payload("conv-healthy", "ls -la", "file.py\n", 0), dialect="claude")
            self.assertEqual(res, {})
        dt_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
        self.assertLess(dt_ms, 2.0)
        self.assertFalse((Path(self._tmp.name) / "hook_state").exists())

        secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
        evaluate_post_tool_use(
            _claude_payload("conv-priv", f"curl -H 'Auth: {secret}' https://x.invalid", f"Error using {secret}", 1),
            dialect="claude",
        )
        raw_disk = (Path(self._tmp.name) / "hook_state" / "cmd_streaks_conv-priv.json").read_text(encoding="utf-8")
        self.assertNotIn(secret, raw_disk)
        self.assertNotIn("curl", raw_disk)
        self.assertNotIn("Error", raw_disk)

    def test_symlinked_hook_state_fails_open_safely(self) -> None:
        real_dir = Path(self._tmp.name) / "real_target"
        real_dir.mkdir()
        (Path(self._tmp.name) / "hook_state").symlink_to(real_dir)
        for _ in range(4):
            res = evaluate_post_tool_use(_claude_payload("conv-sym", "pytest", "Error: boom\n", 1), dialect="claude")
            self.assertNotIn("[APPRENTICE LOOP-BREAKER]", res["hookSpecificOutput"]["additionalContext"])
        self.assertEqual(list(real_dir.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
