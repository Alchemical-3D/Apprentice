"""Pass 3 error-handling, fail-closed, and cross-OS resilience tests."""
from __future__ import annotations

import io
import unittest
from unittest import mock

import apprentice.backends as backends


class _FakeResp(io.BytesIO):
    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class TestErrorHardening(unittest.TestCase):
    def test_item3_1_http_json_fail_closed_invalid_and_non_dict_json(self) -> None:
        url = "http://127.0.0.1:8080/v1/models"

        # 1. Valid dict & empty body succeed
        with mock.patch.object(backends._LOOPBACK_OPENER, "open", return_value=_FakeResp(b'{"ok": true}')):
            self.assertEqual(backends.http_json(url), {"ok": True})
        with mock.patch.object(backends._LOOPBACK_OPENER, "open", return_value=_FakeResp(b"   ")):
            self.assertEqual(backends.http_json(url), {})

        # 2. Malformed JSON (e.g. HTML 200 error page) raises Invalid JSON, NOT Connection failed
        with mock.patch.object(backends._LOOPBACK_OPENER, "open", return_value=_FakeResp(b"<html>502</html>")):
            with self.assertRaises(RuntimeError) as ctx:
                backends.http_json(url)
            self.assertIn("Invalid JSON", str(ctx.exception))
            self.assertNotIn("Connection failed", str(ctx.exception))

        # 3. Non-dict valid JSON (e.g. array/scalar) fails closed with Invalid JSON object
        for payload in (b"[1, 2, 3]", b'"hello"', b"42"):
            with mock.patch.object(backends._LOOPBACK_OPENER, "open", return_value=_FakeResp(payload)):
                with self.assertRaises(RuntimeError) as ctx:
                    backends.http_json(url)
                self.assertIn("Invalid JSON object", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
