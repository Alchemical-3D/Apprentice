"""Mock OpenAI sidecar tests: CPU #L grounding verification, fallback, offline speed, single-flight semaphore."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from apprentice.core.gpu import SidecarClient, verify_and_hydrate_citations
from apprentice.core.router import RuntimeState, decide_and_execute


class _MockSidecarServer:
    def __init__(
        self,
        reply_text: str,
        delay_s: float = 0.0,
        *,
        status_code: int = 200,
        raw_body: bytes | None = None,
        finish_reason: str = "stop",
    ) -> None:
        self.reply_text = reply_text
        self.delay_s = delay_s
        self.status_code = status_code
        self.raw_body = raw_body
        self.finish_reason = finish_reason
        self.calls = 0
        self.last_request_body: dict[str, object] = {}
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                if self.path.endswith("/models"):
                    body = json.dumps({"data": [{"id": "mock-local-sidecar"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_req = self.rfile.read(length)
                try:
                    parent.last_request_body = json.loads(raw_req.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    parent.last_request_body = {}
                parent.calls += 1
                if parent.delay_s > 0:
                    time.sleep(parent.delay_s)
                if parent.raw_body is not None:
                    body = parent.raw_body
                else:
                    body = json.dumps(
                        {
                            "choices": [
                                {
                                    "message": {"role": "assistant", "content": parent.reply_text},
                                    "finish_reason": parent.finish_reason,
                                }
                            ],
                            "usage": {"prompt_tokens": 2400, "completion_tokens": 120},
                        }
                    ).encode("utf-8")
                try:
                    self.send_response(parent.status_code)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_MockSidecarServer":
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.server.shutdown()
        self.server.server_close()


def _make_large_repo(td: str) -> list[str]:
    repo = Path(td)
    for name in ("mod_a.py", "mod_b.py"):
        body = "\n".join(
            [f"def fn_{name[:5]}_{i}(v: int) -> int:\n    '''Helper function {i}.'''\n    return v + {i}\n" for i in range(1, 110)]
        )
        (repo / name).write_text(body + "\nTARGET_LIMIT = 420\n", encoding="utf-8")
    return ["mod_a.py", "mod_b.py"]


class TestGpuAndVerifier(unittest.TestCase):
    def test_gpu_valid_citations_hydrated_verbatim(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = _make_large_repo(td)
            reply = "Found TARGET_LIMIT = 420 in mod_a.py#L430-L438 and mod_b.py#L430-L438."
            with _MockSidecarServer(reply) as srv:
                with mock.patch.dict(os.environ, {"APPRENTICE_SIDECAR_URL": srv.url}):
                    rt = RuntimeState(gpu_gate="auto")
                    res = decide_and_execute(
                        {"action": "read", "repo": td, "paths": paths, "question": "Where is TARGET_LIMIT defined?"},
                        rt,
                    )
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["telemetry"]["route"], "gpu_synthesis")
                    self.assertEqual(res["telemetry"]["tier"], "L")
                    self.assertEqual(res["telemetry"]["anchored_pct"], 100.0)
                    self.assertGreaterEqual(res["telemetry"]["gpu_elapsed_s"], 0.0)
                    self.assertIn("TARGET_LIMIT = 420", res["text"])
                    self.assertIn("=== mod_a.py#L", res["text"])
                    self.assertEqual(srv.calls, 1)

    def test_gpu_hallucinated_citations_fallback_cleanly_to_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = _make_large_repo(td)
            bad_reply = "TARGET_LIMIT is in phantom.py#L9999-L10010."
            with _MockSidecarServer(bad_reply) as srv:
                with mock.patch.dict(os.environ, {"APPRENTICE_SIDECAR_URL": srv.url}):
                    rt = RuntimeState(gpu_gate="auto")
                    res = decide_and_execute(
                        {"action": "read", "repo": td, "paths": paths, "question": "Where is TARGET_LIMIT defined?"},
                        rt,
                    )
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["telemetry"]["route"], "cpu_extract")
                    self.assertEqual(res["telemetry"]["tier"], "0-GPU")
                    self.assertIn("TARGET_LIMIT = 420", res["text"])

    def test_single_flight_semaphore_prevents_parallel_gpu_queuing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = _make_large_repo(td)
            reply = "Verified at mod_a.py#L430-L438."
            with _MockSidecarServer(reply, delay_s=0.35) as srv:
                with mock.patch.dict(os.environ, {"APPRENTICE_SIDECAR_URL": srv.url}):
                    rt = RuntimeState(gpu_gate="auto")
                    rt.sidecar.probe(force=True)
                    results: list[dict[str, object]] = []

                    def _call() -> None:
                        results.append(
                            decide_and_execute(
                                {"action": "read", "repo": td, "paths": paths, "question": "Check TARGET_LIMIT"},
                                rt,
                            )
                        )

                    t1 = threading.Thread(target=_call)
                    t2 = threading.Thread(target=_call)
                    t1.start()
                    time.sleep(0.05)
                    t2.start()
                    t1.join(timeout=5.0)
                    t2.join(timeout=5.0)

                    self.assertEqual(len(results), 2)
                    routes = sorted(str(r["telemetry"]["route"]) for r in results)
                    self.assertEqual(routes, ["cpu_extract", "gpu_synthesis"])
                    self.assertEqual(srv.calls, 1)

    def test_offline_sidecar_fails_fast_and_falls_back(self) -> None:
        with mock.patch.dict(os.environ, {"APPRENTICE_SIDECAR_URL": "http://127.0.0.1:1/v1"}):
            client = SidecarClient()
            t0 = time.monotonic()
            st = client.probe(force=True, timeout_s=0.15)
            elapsed = time.monotonic() - t0
            self.assertFalse(st.available)
            self.assertLess(elapsed, 1.0)

    def test_verifier_rejects_uncited_answer(self) -> None:
        self.assertIsNone(verify_and_hydrate_citations("No citations here at all.", []))

    def test_redteam_degraded_http500_malformed_json_and_secret_echo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = _make_large_repo(td)
            cases = [
                {"status_code": 500, "raw_body": b'{"error": "boom"}'},
                {"status_code": 200, "raw_body": b"{not-valid-json"},
                {"status_code": 200, "raw_body": b'{"choices": [{"message": "wrong-type"}], "usage": "bad"}'},
            ]
            for cfg in cases:
                with _MockSidecarServer("", **cfg) as srv:
                    with mock.patch.dict(os.environ, {"APPRENTICE_SIDECAR_URL": srv.url}):
                        rt = RuntimeState(gpu_gate="auto")
                        res = decide_and_execute(
                            {"action": "read", "repo": td, "paths": paths, "question": "Where is TARGET_LIMIT?"},
                            rt,
                        )
                        self.assertTrue(res["ok"])
                        self.assertEqual(res["telemetry"]["route"], "cpu_extract")
                        self.assertIn("TARGET_LIMIT = 420", res["text"])

            # Sidecar echoing a secret MUST be redacted before reaching the primary model
            leaked = "sk-" + "live-" + "SidecarEchoSecret9876543210"
            reply = f"TARGET_LIMIT at mod_a.py#L430-L438 with leaked={leaked}"
            with _MockSidecarServer(reply) as srv:
                with mock.patch.dict(os.environ, {"APPRENTICE_SIDECAR_URL": srv.url}):
                    rt = RuntimeState(gpu_gate="auto")
                    res = decide_and_execute(
                        {"action": "read", "repo": td, "paths": paths, "question": "Where is TARGET_LIMIT?"},
                        rt,
                    )
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["telemetry"]["route"], "gpu_synthesis")
                    self.assertNotIn(leaked, res["text"])
                    self.assertIn("[REDACTED:OPENAI_KEY]", res["text"])

    def test_redteam_sidecar_blocks_file_scheme_ssrf_and_recovers_after_timeout(self) -> None:
        with mock.patch.dict(os.environ, {"APPRENTICE_SIDECAR_URL": "file:///etc/passwd"}):
            client = SidecarClient()
            self.assertEqual(client.candidate_urls(), [])
            st = client.probe(force=True)
            self.assertFalse(st.available)

        with tempfile.TemporaryDirectory() as td:
            paths = _make_large_repo(td)
            from apprentice.core.extract import load_files

            loaded, _ = load_files(Path(td), paths)
            with _MockSidecarServer("mod_a.py#L430-L438", delay_s=0.35) as srv:
                with mock.patch.dict(os.environ, {"APPRENTICE_SIDECAR_URL": srv.url}):
                    client = SidecarClient()
                    timed_out = client.synthesize_grounded(files=loaded, question="TARGET_LIMIT?", timeout_s=0.05)
                    self.assertIsNone(timed_out)
                    # Semaphore MUST be released after timeout so the next call succeeds
                    recovered = client.synthesize_grounded(files=loaded, question="TARGET_LIMIT?", timeout_s=3.0)
                    self.assertIsNotNone(recovered)

    def test_gpu_dynamic_ceiling_scales_and_rejects_length_truncation(self) -> None:
        from apprentice.core.gpu import compute_gpu_max_tokens

        self.assertEqual(compute_gpu_max_tokens(1500, 2), 800)
        self.assertGreater(compute_gpu_max_tokens(6000, 5), 2400)
        self.assertEqual(compute_gpu_max_tokens(20000, 6), 3600)

        with tempfile.TemporaryDirectory() as td:
            paths = _make_large_repo(td)
            # 1) Truncated sidecar reply (finish_reason == "length") MUST be rejected and fall back cleanly to 0-GPU
            chopped = "Found partial issue at mod_a.py#L430-L438\n\n**"
            with _MockSidecarServer(chopped, finish_reason="length") as srv:
                with mock.patch.dict(os.environ, {"APPRENTICE_SIDECAR_URL": srv.url}):
                    rt = RuntimeState(gpu_gate="auto")
                    res = decide_and_execute(
                        {"action": "read", "repo": td, "paths": paths, "question": "Audit all limits"},
                        rt,
                    )
                    self.assertTrue(res["ok"])
                    self.assertEqual(srv.calls, 1)
                    self.assertGreaterEqual(int(srv.last_request_body.get("max_tokens", 0)), 600)
                    self.assertNotEqual(res["telemetry"]["route"], "gpu_synthesis")
                    self.assertNotIn("\n\n**", res["text"])
                    self.assertIn("TARGET_LIMIT = 420", res["text"])

            # 2) Broad 6-file bundle scales max_tokens and max_excerpts > 8
            six_paths = []
            cites = []
            for idx in range(6):
                fp = Path(td) / f"pkg_{idx}.py"
                body = "\n".join(f"def fn_{idx}_{j}(x: int) -> int:\n    return x + {j}" for j in range(60))
                fp.write_text(body + "\n", encoding="utf-8")
                six_paths.append(fp.name)
                cites.append(f"{fp.name}#L1-L2 and {fp.name}#L61-L62")
            full_reply = "Findings across all 6 files: " + "; ".join(cites)
            with _MockSidecarServer(full_reply, finish_reason="stop") as srv:
                with mock.patch.dict(os.environ, {"APPRENTICE_SIDECAR_URL": srv.url}):
                    rt = RuntimeState(gpu_gate="auto")
                    res = decide_and_execute(
                        {"action": "read", "repo": td, "paths": six_paths, "question": "Audit all 6 files"},
                        rt,
                    )
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["telemetry"]["route"], "gpu_synthesis")
                    self.assertGreater(int(srv.last_request_body.get("max_tokens", 0)), 900)
                    self.assertIn("spans=12", res["text"])


            # 3) Deep multi-file length cap with >=4 clean spans trims trailing stub (including dangling backtick)
            partial_reply = (
                "- Issue 1 in pkg_0.py#L1-L2.\n"
                "- Issue 2 in pkg_1.py#L1-L2.\n"
                "- Issue 3 in pkg_2.py#L1-L2.\n"
                "- Issue 4 in pkg_3.py#L1-L2.\n"
                "- `pkg_4.py#L1` says `Pneuma_201 - Vacuum_Pump.stl`"
            )
            with _MockSidecarServer(partial_reply, finish_reason="length") as srv:
                with mock.patch.dict(os.environ, {"APPRENTICE_SIDECAR_URL": srv.url}):
                    rt = RuntimeState(gpu_gate="auto")
                    res = decide_and_execute(
                        {"action": "read", "repo": td, "paths": six_paths, "question": "Audit all 6 files"},
                        rt,
                    )
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["telemetry"]["route"], "gpu_synthesis")
                    self.assertIn("[apprentice:gpu_partial spans=4 covered=4/6 uncovered=pkg_4.py,pkg_5.py]", res["text"])
                    self.assertNotIn("Vacuum_Pump.stl", res["text"])

            # 4) Round-robin hydration guarantees all cited files receive excerpts even when file 0 has many spans
            from apprentice.core.extract import load_files

            loaded_six, _ = load_files(Path(td), six_paths)
            skewed_answer = "\n".join(
                [
                    "- f0 a pkg_0.py#L1-L2.",
                    "- f0 b pkg_0.py#L10-L11.",
                    "- f0 c pkg_0.py#L20-L21.",
                    "- f0 d pkg_0.py#L30-L31.",
                    "- f0 e pkg_0.py#L40-L41.",
                    "- f0 f pkg_0.py#L50-L51.",
                    "- f1 pkg_1.py#L1-L2.",
                    "- f2 pkg_2.py#L1-L2.",
                    "- f3 pkg_3.py#L1-L2.",
                    "- f4 pkg_4.py#L1-L2.",
                ]
            )
            rr = verify_and_hydrate_citations(skewed_answer, loaded_six, max_excerpts=6)
            self.assertIsNotNone(rr)
            assert rr is not None
            for idx in range(5):
                self.assertIn(f"=== pkg_{idx}.py#", rr["text"])

    def test_special_filename_citations_partial_precision_and_duplicate_basenames(self) -> None:
        from apprentice.core.extract import load_files

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            amp = p / "docs" / "ALPHA_&_DIRECTION.md"
            amp.parent.mkdir(parents=True)
            amp.write_text("\n".join(f"alpha line {i}" for i in range(1, 50)) + "\n", encoding="utf-8")
            s1 = p / "a" / "SKILL.md"
            s2 = p / "b" / "SKILL.md"
            for sf, tag in ((s1, "alpha"), (s2, "beta")):
                sf.parent.mkdir(parents=True)
                sf.write_text("\n".join(f"{tag} line {i}" for i in range(1, 50)) + "\n", encoding="utf-8")
            loaded, warns = load_files(p, ["docs/ALPHA_&_DIRECTION.md", "a/SKILL.md", "b/SKILL.md"])
            self.assertEqual(len(loaded), 3)
            self.assertEqual(warns, [])

            good_partial = (
                "- Note 1 (`ALPHA_&_DIRECTION.md#L5-L8`).\n"
                "- Note 2 (`docs/ALPHA_&_DIRECTION.md#L20-L24`).\n"
                "- Note 3 (`a/SKILL.md#L10-L12`).\n"
                "- Note 4 (`b/SKILL.md#L15-L18`).\n"
                "- Minor stray (`NONEXISTENT.md#L9`).\n"
            )
            ok = verify_and_hydrate_citations(good_partial, loaded, max_excerpts=8, partial=True)
            self.assertIsNotNone(ok)
            assert ok is not None
            self.assertIn("ALPHA_&_DIRECTION.md#L", ok["text"])
            self.assertIn("a/SKILL.md#L", ok["text"])
            self.assertIn("b/SKILL.md#L", ok["text"])

            # >20% invalid citations on partial MUST still fail closed
            bad_partial = good_partial + "- Extra bad (`FAKE2.md#L4`).\n"
            self.assertIsNone(verify_and_hydrate_citations(bad_partial, loaded, max_excerpts=8, partial=True))
            # Ambiguous bare basename across duplicate SKILL.md MUST NOT randomly match
            self.assertIsNone(verify_and_hydrate_citations("- Ambiguous (`SKILL.md#L10`).", loaded))


if __name__ == "__main__":
    unittest.main()
