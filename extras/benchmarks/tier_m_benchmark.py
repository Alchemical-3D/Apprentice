#!/usr/bin/env python3
"""Apprentice Tier M (12-24 GB / 2-slot) Benchmark Suite Entrypoint.

Thin continuity wrapper delegating directly to the SHA-256 sealed
`extras/benchmarks/benchmark_suite.py` so `extras/benchmarks/BASELINE_SEAL.json` remains
100% immutable while providing uniform `tier_s_benchmark.py`, `tier_m_benchmark.py`,
and `tier_l_benchmark.py` naming.
"""
from __future__ import annotations

import sys
from pathlib import Path

_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from benchmark_suite import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
