"""Test-package bootstrap: isolate APPRENTICE_CACHE_DIR automatically (PRIN-09 zero live telemetry drift)."""
from __future__ import annotations

import atexit
import os
import shutil
import tempfile

if not os.environ.get("APPRENTICE_CACHE_DIR"):
    _ISOLATED_TEST_CACHE_DIR = tempfile.mkdtemp(prefix="apprentice_test_cache_")
    os.environ["APPRENTICE_CACHE_DIR"] = _ISOLATED_TEST_CACHE_DIR
    atexit.register(shutil.rmtree, _ISOLATED_TEST_CACHE_DIR, True)
