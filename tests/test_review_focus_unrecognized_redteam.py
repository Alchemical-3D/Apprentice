"""RCA & Red-Team tests for unrecognized `apprentice_review(focus=...)` handling (Python + Pi TS)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from apprentice.backends import ModelProfile
from apprentice.core import run_review
from apprentice.mcp_stdio import dispatch_tool_call
from apprentice.review_engine import parse_review_focus
from apprentice.sprint import SprintManager

REPO_ROOT = Path(__file__).resolve().parents[1]
PI_READ_CORE = REPO_ROOT / "clients" / "pi" / "read-core.ts"
PI_TOOLS_TS = REPO_ROOT / "clients" / "pi" / "tools.ts"


def _mock_prof(tier: str = "L", ctx: int = 131072) -> ModelProfile:
    return ModelProfile(
        backend="llamacpp",
        api_url="http://127.0.0.1:8080/v1",
        state="ONLINE_READY",
        model_id="qwen4-35b-a3b-compact",
        context_length=ctx,
        tier=tier,
        is_thinking_model=True,
        pp_tok_s=3000.0,
        tg_tok_s=120.0,
        max_slots=1,
        allow_deep=(tier == "L"),
        vram_regime="full_vram",
    )


class TestReviewFocusUnrecognizedRCA(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.repo = Path(self._td.name) / "repo"
        self.repo.mkdir()
        (self.repo / "README.md").write_text("# Demo\n\nInitial line.\n", encoding="utf-8")
        (self.repo / "app.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
        (self.repo / "tests").mkdir()
        (self.repo / "tests" / "test_ok.py").write_text(
            "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertEqual(1, 1)\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "init", "-q"], cwd=str(self.repo), check=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(self.repo), check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=str(self.repo), check=True)
        subprocess.run(["git", "add", "."], cwd=str(self.repo), check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(self.repo), check=True)
        (self.repo / "README.md").write_text("# Demo\n\nUpdated line.\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_parse_review_focus_unrecognized_flag_truth_table(self) -> None:
        # Recognized forms MUST NOT set unrecognized_focus
        for valid in (
            "",
            "   ",
            "diff",
            "gpu",
            "gpu:check docs",
            "critic",
            "critic:no stubs",
            "second-eyes",
            "second_eyes",
            "tests",
            "tests:tests/test_ok.py",
            "validators",
            "validators:v1,v2",
            "gpu+tests:tests/test_ok.py",
            "gpu+tests:tests/test_ok.py+validators:v1+diff",
        ):
            parsed = parse_review_focus(valid)
            self.assertFalse(parsed.unrecognized_focus, f"Valid focus flagged unrecognized: {valid!r}")

        # Unrecognized standalone AND non-prefixed partial-compound forms MUST set unrecognized_focus
        for bad in (
            "homunculus_docs",
            "docs",
            "gpu+homunculus_docs",
            "bogus+tests:tests/test_ok.py",
            "unknown+validators:v1",
            "fix a+b+c",
            "++",
            "gpu\x00+tests:tests/test_ok.py",
            "diff + check error handling",
        ):
            parsed = parse_review_focus(bad)
            self.assertTrue(parsed.unrecognized_focus, f"Unrecognized focus missed: {bad!r}")
            self.assertFalse(parsed.wants_gpu, f"Unrecognized focus MUST NOT trigger GPU: {bad!r}")
            self.assertFalse(parsed.is_compound, f"Unrecognized focus MUST NOT parse as compound: {bad!r}")

        # Prefixed `tests:`/`validators:` with bogus `+...` stay scoped to their runner (fail closed at runtime)
        p_t_bogus = parse_review_focus("tests:tests/test_ok.py+bogus")
        self.assertTrue(p_t_bogus.wants_tests)
        self.assertFalse(p_t_bogus.wants_gpu)
        p_v_bogus = parse_review_focus("validators:v1+unknown")
        self.assertTrue(p_v_bogus.wants_validators)
        self.assertFalse(p_v_bogus.wants_gpu)

    def test_repro_homunculus_docs_sync_async_and_mcp_emit_explicit_warning(self) -> None:
        mgr = SprintManager()
        with mock.patch("apprentice.core.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.mcp_stdio.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.mcp_stdio.is_session_gpu_allowed", return_value=True), \
             mock.patch("apprentice.core.discover_backend", return_value=_mock_prof()) as m_disc:
            # 1) Direct sync call (exact NemoChonk bug reproduction)
            res = run_review(repo=str(self.repo), files=["README.md"], focus="homunculus_docs", gpu_allowed=True)
            self.assertEqual((res["status"], res["tier"], res["all_passed"]), ("ok", "0-GPU", True))
            self.assertIs(res.get("unrecognized_focus"), True)
            self.assertIs(res.get("gpu_reviewed"), False)
            self.assertIn("Unrecognized review focus 'homunculus_docs'", res.get("focus_warning", ""))
            self.assertIn("NO GPU diff critic", res.get("focus_warning", ""))
            self.assertIn("gpu[:constraint]", res.get("focus_warning", ""))
            m_disc.assert_not_called()

            # 2) Partial compound ('gpu+homunculus_docs') MUST warn instead of silently dropping gpu
            res_partial = run_review(repo=str(self.repo), files=["README.md"], focus="gpu+homunculus_docs", gpu_allowed=True)
            self.assertIs(res_partial.get("unrecognized_focus"), True)
            self.assertIs(res_partial.get("gpu_reviewed"), False)
            self.assertIn("gpu+homunculus_docs", res_partial.get("focus_warning", ""))
            m_disc.assert_not_called()

            # 2b) Prefixed `tests:...+bogus` and `validators:...+unknown` fail closed (all_passed=False, 0 GPU calls)
            r_tb = run_review(repo=str(self.repo), files=["README.md"], focus="tests:tests/test_ok.py+bogus", gpu_allowed=True)
            self.assertFalse(r_tb["all_passed"])
            self.assertIn("TEST_REJECTED", r_tb["tests"]["receipt"])
            r_vb = run_review(repo=str(self.repo), files=["README.md"], focus="validators:v1+unknown", gpu_allowed=True)
            self.assertFalse(r_vb["all_passed"])
            m_disc.assert_not_called()

            # 3) MCP dispatch preserves warning fields through slim_wire_dict + wire cap
            mcp_res = dispatch_tool_call("apprentice_review", {
                "repo": str(self.repo), "files": ["README.md"], "focus": "homunculus_docs",
            })
            self.assertIs(mcp_res.get("unrecognized_focus"), True)
            self.assertIs(mcp_res.get("gpu_reviewed"), False)
            self.assertIn("Unrecognized review focus 'homunculus_docs'", mcp_res.get("focus_warning", ""))

            # 4) Async submission surfaces warning immediately AND in collected result
            sub = run_review(repo=str(self.repo), files=["README.md"], focus="homunculus_docs", async_job=True, gpu_allowed=True)
            self.assertEqual(sub["status"], "submitted")
            self.assertEqual(sub["focus"], "cpu")
            self.assertIs(sub.get("unrecognized_focus"), True)
            self.assertIs(sub.get("gpu_reviewed"), False)
            self.assertIn("Unrecognized review focus 'homunculus_docs'", sub.get("focus_warning", ""))
            col = mgr.collect([sub["job_id"]], wait_seconds=10.0)
            job_res = col["results"][sub["job_id"]]
            self.assertIs(job_res.get("unrecognized_focus"), True)
            self.assertIn("Unrecognized review focus 'homunculus_docs'", job_res.get("focus_warning", ""))

            # 5) Valid empty & diff focuses emit NO warning fields
            for ok_focus in ("", "diff"):
                ok_res = run_review(repo=str(self.repo), files=["README.md"], focus=ok_focus, gpu_allowed=True)
                self.assertNotIn("unrecognized_focus", ok_res)
                self.assertNotIn("focus_warning", ok_res)

    def test_redteam_adversarial_focus_sanitization_and_wire_cap_survival(self) -> None:
        mgr = SprintManager()
        # Inflate README diff so wire trimmer is forced to compact aggressively
        big_lines = "\n".join(f"line {i:04d}: " + ("x" * 90) for i in range(180))
        (self.repo / "README.md").write_text("# Demo\n" + big_lines + "\n", encoding="utf-8")

        fake_aws = "AKIA" + "IOSFODNN7EXAMPLE"
        fake_gh = "ghp_" + ("a1B2c3D4" * 5)
        adversarial = [
            f"review {fake_aws} now",
            f"check {fake_gh}",
            "gpu\x00+tests:tests/test_ok.py",
            "\x1b[31mINJECT\x1b[0m\nsecond_line",
            "bad_\ud800_focus",
            ("a" * 70) + f" {fake_aws} tail",
            "Z" * 8000,
        ]
        with mock.patch("apprentice.core.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.mcp_stdio.get_sprint_manager", return_value=mgr), \
             mock.patch("apprentice.mcp_stdio.is_session_gpu_allowed", return_value=True), \
             mock.patch("apprentice.core.discover_backend", return_value=_mock_prof()) as m_disc, \
             mock.patch.dict(os.environ, {"APPRENTICE_WIRE_CAP_BYTES": "4096"}):
            for bad in adversarial:
                out = dispatch_tool_call("apprentice_review", {
                    "repo": str(self.repo), "files": ["README.md"], "focus": bad,
                })
                raw_wire = json.dumps(out, separators=(",", ":"), ensure_ascii=False)
                raw_wire.encode("utf-8")
                self.assertLessEqual(len(raw_wire.encode("utf-8")), 4096, f"Wire cap exceeded for {bad[:30]!r}")
                self.assertIs(out.get("unrecognized_focus"), True)
                self.assertIs(out.get("gpu_reviewed"), False)
                warn = str(out.get("focus_warning") or "")
                self.assertTrue(warn.startswith("Unrecognized review focus "), f"Missing warning for {bad[:30]!r}")
                self.assertNotIn(fake_aws, raw_wire)
                self.assertNotIn(fake_gh, raw_wire)
                self.assertNotIn("\x00", warn)
                self.assertNotIn("\x1b", warn)
                self.assertNotIn("\n", warn)

            # deep=True + async_job=True + adversarial secret/ANSI unrecognized focus MUST sanitize & flag
            r_deep = dispatch_tool_call("apprentice_review", {
                "repo": str(self.repo),
                "files": ["README.md"],
                "focus": f"bad_{fake_aws}\x1b[31m\n" + ("Z" * 200),
                "deep": True,
                "async_job": True,
            })
            raw_deep = json.dumps(r_deep, separators=(",", ":"), ensure_ascii=False)
            self.assertEqual(r_deep.get("status"), "invalid_request")
            self.assertIs(r_deep.get("unrecognized_focus"), True)
            self.assertIn("focus_warning", r_deep)
            self.assertLessEqual(len(str(r_deep.get("focus") or "")), 80)
            self.assertNotIn(fake_aws, raw_deep)
            self.assertNotIn("\x1b", str(r_deep.get("focus") or ""))
            self.assertNotIn("\x1b", str(r_deep.get("reason") or ""))

            # Broken syntax + unrecognized focus MUST preserve all_passed=False AND warning under 4096B wire cap
            (self.repo / "app.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
            r_broken = dispatch_tool_call("apprentice_review", {
                "repo": str(self.repo), "focus": "homunculus_docs",
            })
            self.assertIs(r_broken.get("all_passed"), False)
            self.assertIs(r_broken.get("unrecognized_focus"), True)
            self.assertIs(r_broken.get("gpu_reviewed"), False)
            self.assertIn("Unrecognized review focus 'homunculus_docs'", str(r_broken.get("focus_warning") or ""))
            m_disc.assert_not_called()

    def test_pi_ts_focus_parity_and_schema_description(self) -> None:
        tools_src = PI_TOOLS_TS.read_text(encoding="utf-8")
        self.assertIn("gpu[:constraint]", tools_src)
        self.assertIn("validators[:name]", tools_src)
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node not installed")

        script = f"""
import {{ focusRequestsGpu, executeApprenticeReview }} from {json.dumps(PI_READ_CORE.as_uri())};

const cases = [
  ["", false, false],
  ["", true, true],
  ["diff", false, false],
  ["homunculus_docs", false, false],
  ["fix gpu bug", false, false],
  ["gpu+homunculus_docs", false, false],
  ["gpu\\x00+tests:a.py", false, false],
  ["gpu", false, true],
  ["GPU:no stubs", false, true],
  ["gpu:check a+b", false, true],
  ["gpu:\\"a+b\\"+tests:tests/test_a.py", false, true],
  ["gpu+", false, true],
  ["+gpu", false, true],
  ["++", false, false],
  ["diff+homunculus_docs", false, false],
  ["critic", false, true],
  ["second-eyes:check", false, true],
  ["second_eyes", false, true],
  ["gpu+tests:tests/test_a.py", false, true],
  ["tests:tests/test_a.py+critic", false, true],
  ["tests:tests/test_a.py+validators:v1", false, false],
];
for (const [focus, deep, expected] of cases) {{
  const got = focusRequestsGpu(focus, deep);
  if (got !== expected) {{
    console.error("MISMATCH", JSON.stringify({{ focus, deep, expected, got }}));
    process.exit(1);
  }}
}}

const fakePolicy = {{
  syncHostGate() {{}},
  effectiveGpuAllowed() {{ return true; }},
  syncGpuCallTimeoutMs() {{ return 45000; }},
  recordWorkerResult() {{ return 0; }},
}};
const fakeWorker = {{
  async callTool() {{
    return {{
      status: "ok",
      tier: "0-GPU",
      all_passed: true,
      unrecognized_focus: true,
      gpu_reviewed: false,
      focus_warning: "Unrecognized review focus 'homunculus_docs': ran 0-GPU CPU checks only.",
    }};
  }},
}};
const res = await executeApprenticeReview(
  {{ repo: {json.dumps(str(self.repo))}, files: ["README.md"], focus: "homunculus_docs" }},
  {{ cwd: {json.dumps(str(self.repo))}, worker: fakeWorker, policy: fakePolicy }},
);
if (res.badge !== "apprentice:review · 0-GPU · focus-warn") {{
  console.error("BAD_BADGE", res.badge);
  process.exit(2);
}}
if (res.telemetry?.mode !== "cpu") {{
  console.error("BAD_MODE", res.telemetry?.mode);
  process.exit(3);
}}
console.log("PI_TS_PARITY_OK");
"""
        proc = subprocess.run(
            [node_bin, "--experimental-strip-types", "--input-type=module", "-e", script],
            capture_output=True, text=True, timeout=20, check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Node TS parity test failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
        self.assertIn("PI_TS_PARITY_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
