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
    def __init__(self, reply_text: str, delay_s: float = 0.0) -> None:
        self.reply_text = reply_text
        self.delay_s = delay_s
        self.calls = 0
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
                _ = self.rfile.read(length)
                parent.calls += 1
                if parent.delay_s > 0:
                    time.sleep(parent.delay_s)
                body = json.dumps(
                    {
                        "choices": [{"message": {"role": "assistant", "content": parent.reply_text}}],
                        "usage": {"prompt_tokens": 2400, "completion_tokens": 120},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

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


if __name__ == "__main__":
    unittest.main()
