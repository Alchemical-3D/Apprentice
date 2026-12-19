"""Phase 2 Deployment Adversarial Red-Team & Dual-GPU Torture Suite.

Covers:
  1. Dual-GPU (`262K`, `3` slots, 24 GiB `xe` + 16 GiB `amdgpu`) probe cache round-trip,
     server swap (`65K/2-slot` -> `262K/3-slot`) invalidation (profiles.json, env overrides,
     transcript runtime call, lifecycle action), HW fingerprint split isolation, secondary-card
     critical VRAM tightness (`<0.5 GiB` free), and `evaluate_vram_regime` 3-slot recovery.
  2. Hostile cache poisoning: `Infinity`, `-Infinity`, `NaN`, `bool`-as-`int`, out-of-range
     numeric values, wrong-type fields, 2 MiB oversized JSON, truncated UTF-8, and symlinks
     across `hook_backend_cache.json`, `hook_telemetry_cache.json`, `hook_state/*.json`,
     `sessions/*.json`, `telemetry.jsonl`, and `profiles.json`.
  3. Concurrent 10-worker thread/subprocess race between `PreInvocation` fast-path, live
     `runtime(action="0gpu"|"off"|"on")`, and workspace `.apprentice.json` toggle (`L6-02`).
  4. Loopback bypass torture on `try_fast_pretooluse`: IPv6 `[::1]:8080/v1/chat/completions`,
     uppercase `CURL`, `Invoke-RestMethod`, `wget http://localhost:11434`, and zero false
     positives on `curl http://127.0.0.1:8080/healthz` or non-inference ports (`:3000`).
  5. Real subprocess `sys.modules` audit (`0` heavy imports) + CLI `p50` latency benchmark (`N=11`)
     across `PreToolUse`, `SessionStart`, and warm `PreInvocation`.
"""
from __future__ import annotations

import http.server
import json
import os
import stat
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from apprentice import _telemetry_core, backend_probes, backends, foundation, hook, hook_cache, hook_fastpath, session_store

REPO_ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_HEAVY_MODULES = (
    "apprentice.hook",
    "apprentice.core",
    "apprentice.backends",
    "apprentice.planner",
    "apprentice.sprint",
    "apprentice.capabilities",
    "apprentice.extractors",
    "apprentice.grounding",
    "apprentice.safety",
    "ast",
    "subprocess",
    "urllib.request",
)


class _DualGpuStubHandler(http.server.BaseHTTPRequestHandler):
    """Ephemeral loopback llama.cpp stub supporting `/props` + `/v1/models` swap simulation."""

    model_id = "qwen4-35b-a3b-65k"
    n_ctx = 65536
    total_slots = 2
    model_size_bytes = int(21.5 * (1024 ** 3))
    probe_count = 0

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send_json(self, obj: dict[str, object]) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        cls = type(self)
        if self.path.startswith("/props"):
            self._send_json(
                {
                    "default_generation_settings": {"n_ctx": cls.n_ctx, "kv_unified": True},
                    "total_slots": cls.total_slots,
                    "kv_unified": True,
                    "build_info": "b5100-dualgpu",
                }
            )
            return
        if self.path == "/v1/models":
            cls.probe_count += 1
            self._send_json(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": cls.model_id,
                            "object": "model",
                            "loaded_context_length": cls.n_ctx,
                            "meta": {"n_ctx": cls.n_ctx, "size": cls.model_size_bytes},
                        }
                    ],
                }
            )
            return
        self.send_response(404)
        self.end_headers()


class TestPhase2RedTeam(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="p2_redteam_")
        self.cache = Path(self._tmp.name)
        self._env_keys = (
            "APPRENTICE_CACHE_DIR",
            "APPRENTICE_WAVE_OVERRIDE",
            "APPRENTICE_GPU_GATE",
            "APPRENTICE_HOOK_CACHE_TTL_S",
            "APPRENTICE_API_URL",
            "APPRENTICE_MODEL",
            "APPRENTICE_CTX",
            "APPRENTICE_SLOTS",
            "APPRENTICE_TIER",
            "APPRENTICE_BACKEND",
            "APPRENTICE_BENCH_GPU",
            "APPRENTICE_CMD_LOAD",
        )
        self._old_env = {k: os.environ.get(k) for k in self._env_keys}
        os.environ["APPRENTICE_CACHE_DIR"] = str(self.cache)
        for k in self._env_keys[1:]:
            os.environ.pop(k, None)

    def tearDown(self) -> None:
        for k, v in self._old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def _run_hook_cli(
        self, payload: dict[str, object], *, extra_env: dict[str, str] | None = None, cwd: Path | None = None
    ) -> dict[str, object]:
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "APPRENTICE_CACHE_DIR": str(self.cache)}
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "apprentice", "hook"],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            env=env,
            cwd=str(cwd or self.cache),
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    # ------------------------------------------------------------------
    # 1. Dual-GPU (262K, 3-slot, 24 GiB xe + 16 GiB amdgpu) Audit Tests
    # ------------------------------------------------------------------
    def test_01_dual_gpu_262k_3slot_cache_roundtrip_and_server_swap_invalidation(self) -> None:
        """3-slot/262K Tier L caches cleanly and invalidates immediately across 65K/2-slot -> 262K/3-slot swaps."""
        _DualGpuStubHandler.model_id = "qwen4-35b-a3b-65k"
        _DualGpuStubHandler.n_ctx = 65536
        _DualGpuStubHandler.total_slots = 2
        _DualGpuStubHandler.probe_count = 0
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DualGpuStubHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            api_url = f"http://127.0.0.1:{port}/v1"
            tr = self.cache / "tr_dualgpu.jsonl"
            tr.write_text("", encoding="utf-8")
            env_extra = {
                "APPRENTICE_API_URL": api_url,
                "APPRENTICE_BACKEND": "llamacpp",
                "APPRENTICE_HOOK_CACHE_TTL_S": "60",
            }

            # Step A: Turn 0 discovers 65K / 2-slot Tier L and primes hook_backend_cache.json
            r0 = self._run_hook_cli(
                {"hookEventName": "PreInvocation", "conversationId": "c_dg", "modelName": "gemini-4-neon-high", "initialNumSteps": 0, "transcriptPath": str(tr)},
                extra_env=env_extra,
            )
            step0 = ((r0.get("injectSteps") or [{}])[0]).get("systemMessage") or {}
            msg0 = step0.get("systemMessage") or ""
            umd0 = (step0.get("metadata") or {}).get("user_markdown") or ""
            self.assertIn("qwen4-35b-a3b-65k", umd0)
            self.assertIn("ctx=65536", umd0)
            self.assertIn("2 slots", msg0)
            self.assertNotIn("Conv:", msg0)
            self.assertEqual(_DualGpuStubHandler.probe_count, 1)

            # Warm mid-turn hits cache (0 extra probes)
            self.assertEqual(
                self._run_hook_cli(
                    {"hookEventName": "PreInvocation", "conversationId": "c_dg", "modelName": "gemini-4-neon-high", "initialNumSteps": 1, "transcriptPath": str(tr)},
                    extra_env=env_extra,
                ),
                {},
            )
            self.assertEqual(_DualGpuStubHandler.probe_count, 1)

            # Step B: Server swaps to Dual-GPU 262K / 3-slot + lifecycle action invalidates probe cache!
            _DualGpuStubHandler.model_id = "qwen4-35b-a3b-dualgpu"
            _DualGpuStubHandler.n_ctx = 262144
            _DualGpuStubHandler.total_slots = 3
            with mock.patch.dict(os.environ, {"APPRENTICE_CMD_LOAD": f"{sys.executable} -c pass"}):
                lc_res = backends.run_lifecycle_action("load", profile_name="dualgpu", user_confirmed=True)
            self.assertTrue(lc_res["ok"])
            self.assertFalse((self.cache / "hook_backend_cache.json").exists())

            # Next PreInvocation immediately detects cap_changed (65K/2-slot -> 262K/3-slot)!
            r1 = self._run_hook_cli(
                {"hookEventName": "PreInvocation", "conversationId": "c_dg", "modelName": "gemini-4-neon-high", "initialNumSteps": 2, "transcriptPath": str(tr)},
                extra_env=env_extra,
            )
            step1 = ((r1.get("injectSteps") or [{}])[0]).get("systemMessage") or {}
            msg1 = step1.get("systemMessage") or ""
            umd1 = (step1.get("metadata") or {}).get("user_markdown") or ""
            self.assertIn("qwen4-35b-a3b-dualgpu", umd1)
            self.assertIn("ctx=262144", umd1)
            self.assertIn("3 slots", msg1)
            self.assertEqual(_DualGpuStubHandler.probe_count, 2)

            # Verify cached profile preserves 3 slots / 262144 ctx / tier="L" accurately
            with mock.patch.dict(os.environ, env_extra):
                cached = hook_cache.load_backend_probe_cache(cache_dir=self.cache, api_url=None, now=time.time())
            self.assertIsNotNone(cached)
            assert cached is not None
            self.assertEqual(cached.model_id, "qwen4-35b-a3b-dualgpu")
            self.assertEqual(cached.context_length, 262144)
            self.assertEqual(cached.max_slots, 3)
            self.assertEqual(cached.effective_slots, 3)
            self.assertEqual(cached.tier, "L")
            self.assertEqual(cached.to_dict()["tier"], "L")

            # Step C: Env alias / tier / GPU override invalidates cache immediately without waiting for TTL!
            for env_key, env_val in (
                ("APPRENTICE_MODEL", "qwen4-other-alias"),
                ("APPRENTICE_TIER", "M"),
                ("APPRENTICE_BENCH_GPU", "card2"),
                ("APPRENTICE_SLOTS", "2"),
            ):
                with mock.patch.dict(os.environ, {**env_extra, env_key: env_val}):
                    self.assertIsNone(
                        hook_cache.load_backend_probe_cache(cache_dir=self.cache, api_url=None, now=time.time()),
                        f"{env_key}={env_val!r} returned stale backend cache!",
                    )
        finally:
            srv.shutdown()
            srv.server_close()

    def test_02_dual_gpu_secondary_card_pressure_split_fingerprint_and_3slot_regime(self) -> None:
        """Secondary-card <0.5 GiB pressure triggers warning even when primary has 4.8 GiB free; split hw fingerprint isolates."""
        card1_healthy = {"card": "card1", "driver": "xe", "vendor": "0x8086", "device": "0xe211", "pci_slot": "0000:11:00.0", "total_gib": 23.91, "used_gib": 19.11, "free_gib": 4.80}
        card2_healthy = {"card": "card2", "driver": "amdgpu", "vendor": "0x1002", "device": "0x7550", "pci_slot": "0000:0e:00.0", "total_gib": 15.92, "used_gib": 13.46, "free_gib": 2.46}
        card2_tight = {"card": "card2", "driver": "amdgpu", "vendor": "0x1002", "device": "0x7550", "pci_slot": "0000:0e:00.0", "total_gib": 15.92, "used_gib": 15.65, "free_gib": 0.27}
        card2_idle = {"card": "card2", "driver": "amdgpu", "vendor": "0x1002", "device": "0x7550", "pci_slot": "0000:0e:00.0", "total_gib": 15.92, "used_gib": 0.80, "free_gib": 15.12}

        meta_22g = {"model_size_bytes": int(22.0 * (1024 ** 3))}
        meta_30g = {"model_size_bytes": int(29.8 * (1024 ** 3))}
        meta_42g = {"model_size_bytes": int(42.0 * (1024 ** 3))}

        # 1. Healthy Dual-GPU split (4.80 GiB + 2.46 GiB free) -> cleared for both 22 GiB and 30 GiB weights
        self.assertIsNone(backend_probes.check_vram_weight_headroom(meta_22g, card1_healthy, all_gpus=[card1_healthy, card2_healthy]))
        self.assertIsNone(backend_probes.check_vram_weight_headroom(meta_30g, card1_healthy, all_gpus=[card1_healthy, card2_healthy]))

        # 2. Secondary card critically tight (<0.5 GiB free) while primary has 4.8 GiB free -> MUST warn for BOTH 22 GiB and 30 GiB!
        w_22 = backend_probes.check_vram_weight_headroom(meta_22g, card1_healthy, all_gpus=[card1_healthy, card2_tight])
        w_30 = backend_probes.check_vram_weight_headroom(meta_30g, card1_healthy, all_gpus=[card1_healthy, card2_tight])
        self.assertIsNotNone(w_22)
        self.assertIsNotNone(w_30)
        assert w_22 is not None and w_30 is not None
        self.assertIn("card2", w_22)
        self.assertIn("0.27", w_22)
        self.assertIn("card2", w_30)

        # 3. Combined weights exceeding 96% of combined 39.83 GiB with tight cards -> MUST warn
        card1_sub1g = {**card1_healthy, "used_gib": 23.10, "free_gib": 0.81}
        card2_sub1g = {**card2_healthy, "used_gib": 15.10, "free_gib": 0.82}
        self.assertIsNotNone(backend_probes.check_vram_weight_headroom(meta_42g, card1_sub1g, all_gpus=[card1_sub1g, card2_sub1g]))

        # 4. Day-1 discover_backend on tight secondary card stamps degraded_offload & locks effective_slots=1
        probe_res = {
            "reachable": True,
            "api_url": "http://127.0.0.1:8080/v1",
            "loaded": [("qwen4-35b-a3b-dualgpu", 262144)],
            "meta": {"qwen4-35b-a3b-dualgpu": {"kv_is_unified": True, "server_slots": 3, "model_size_bytes": meta_22g["model_size_bytes"]}},
        }
        with mock.patch("apprentice.backends._probe_single_endpoint", return_value=probe_res), \
             mock.patch("apprentice.backends.probe_local_gpus", return_value=[card1_healthy, card2_tight]):
            p_tight = backends.discover_backend(api_url="http://127.0.0.1:8080/v1", backend="llamacpp")
        self.assertEqual(p_tight.tier, "L")
        self.assertEqual(p_tight.max_slots, 3)
        self.assertEqual(p_tight.vram_regime, "degraded_offload")
        self.assertEqual(p_tight.effective_slots, 1)
        self.assertIn("card2", str(p_tight.vram_warning))

        # 5. evaluate_vram_regime recovers 3-slot Dual-GPU profile cleanly (clearing slot_stepdown_at)
        p_tight.samples = 2
        p_tight.slot_stepdown_at = time.time() - 10.0
        p_tight.pp_tok_s = 1350.0
        p_tight.tg_tok_s = 72.0
        self.assertEqual(backends.evaluate_vram_regime(p_tight), "full_vram")
        self.assertEqual(p_tight.effective_slots, 3)
        self.assertEqual(p_tight.slot_stepdown_at, 0.0)
        self.assertEqual(backends.get_effective_slots(p_tight), 3)

        # 6. Dual-GPU _detect_hw_fingerprint isolates split (card1+card2) from single-card B60 & survives cardN reorder
        old_hw = backends._HW_FINGERPRINT_CACHE
        try:
            backends._HW_FINGERPRINT_CACHE = None
            with mock.patch("apprentice.backends.probe_local_gpus", return_value=[card1_healthy, card2_idle]):
                hw_single = backends._detect_hw_fingerprint()
            with mock.patch("apprentice.backends.probe_local_gpus", return_value=[card1_healthy, card2_healthy]):
                hw_split_1 = backends._detect_hw_fingerprint()
            reordered = [
                {**card2_healthy, "card": "card0"},
                {**card1_healthy, "card": "card3"},
            ]
            with mock.patch("apprentice.backends.probe_local_gpus", return_value=reordered):
                hw_split_2 = backends._detect_hw_fingerprint()
            self.assertNotEqual(hw_single, hw_split_1)
            self.assertEqual(hw_split_1, hw_split_2)
        finally:
            backends._HW_FINGERPRINT_CACHE = old_hw

    def test_02b_unprobed_drm_gpu_guards_sandbox_without_masking_igpu_or_pegged_spillover(self) -> None:
        """Unprobed discrete DRM GPU (e.g. xe without /dev/dri) clears idle secondary card without hiding iGPU/pegged faults."""
        from apprentice import gpu_probe

        card2_idle = {"card": "card2", "driver": "amdgpu", "total_gib": 15.92, "used_gib": 0.96, "free_gib": 14.96}
        card2_pegged = {"card": "card2", "driver": "amdgpu", "total_gib": 15.92, "used_gib": 15.65, "free_gib": 0.27}
        gpu_unknown = {"card": "metal0", "driver": "metal", "total_gib": 16.0, "used_gib": None, "free_gib": None}
        meta_21g = {"model_size_bytes": int(21.5 * (1024 ** 3))}
        meta_17g = {"model_size_bytes": int(17.0 * (1024 ** 3))}

        with tempfile.TemporaryDirectory(prefix="p5_drm_") as td:
            drm = Path(td)
            for drv in ("xe", "amdgpu", "nvidia"):
                (drm / "drivers" / drv).mkdir(parents=True)

            # A) Unprobed Intel xe card1 + probed AMD card2 -> detected as unprobed
            (drm / "card1" / "device").mkdir(parents=True)
            (drm / "card1" / "device" / "driver").symlink_to(drm / "drivers" / "xe")
            (drm / "card2" / "device").mkdir(parents=True)
            (drm / "card2" / "device" / "driver").symlink_to(drm / "drivers" / "amdgpu")
            (drm / "card2" / "device" / "mem_info_vram_total").write_text(str(int(15.92 * (1024 ** 3))), encoding="utf-8")
            self.assertTrue(gpu_probe.has_unprobed_drm_gpu([card2_idle], drm_root=drm))
            self.assertFalse(gpu_probe.has_unprobed_drm_gpu([{"card": "card1", "driver": "xe"}, card2_idle], drm_root=drm))

            # B) Readable <3.5 GiB AMD iGPU (card0, 512 MiB) MUST NOT count as unprobed!
            drm_igpu = drm / "igpu_only"
            (drm_igpu / "card0" / "device").mkdir(parents=True)
            (drm_igpu / "card0" / "device" / "driver").symlink_to(drm / "drivers" / "amdgpu")
            (drm_igpu / "card0" / "device" / "mem_info_vram_total").write_text(str(512 * 1024 * 1024), encoding="utf-8")
            (drm_igpu / "card1" / "device").mkdir(parents=True)
            (drm_igpu / "card1" / "device" / "driver").symlink_to(drm / "drivers" / "amdgpu")
            (drm_igpu / "card1" / "device" / "mem_info_vram_total").write_text(str(int(15.92 * (1024 ** 3))), encoding="utf-8")
            self.assertFalse(gpu_probe.has_unprobed_drm_gpu([{"card": "card1", "driver": "amdgpu"}], drm_root=drm_igpu))

            # C) NVIDIA card already probed via nvidia-smi (named nvidia0) MUST NOT count as unprobed!
            drm_nv = drm / "nv_only"
            (drm_nv / "card0" / "device").mkdir(parents=True)
            (drm_nv / "card0" / "device" / "driver").symlink_to(drm / "drivers" / "nvidia")
            self.assertFalse(gpu_probe.has_unprobed_drm_gpu([{"card": "nvidia0", "driver": "nvidia"}], drm_root=drm_nv))
            self.assertTrue(gpu_probe.has_unprobed_drm_gpu([card2_idle], drm_root=drm_nv))

        # D) Headroom guard matrix
        self.assertIsNone(backend_probes.check_vram_weight_headroom(meta_21g, card2_idle, all_gpus=[card2_idle], unprobed_gpu_present=True))
        self.assertIsNotNone(backend_probes.check_vram_weight_headroom(meta_17g, card2_pegged, all_gpus=[card2_pegged], unprobed_gpu_present=True))
        self.assertIsNotNone(backend_probes.check_vram_weight_headroom(meta_17g, card2_idle, all_gpus=[card2_idle], unprobed_gpu_present=False))
        self.assertIsNotNone(backend_probes.check_vram_weight_headroom(meta_21g, gpu_unknown, all_gpus=[gpu_unknown], unprobed_gpu_present=True))

    # ------------------------------------------------------------------
    # 2. Hostile Cache Poisoning & Symlink Torture
    # ------------------------------------------------------------------
    def test_03_hostile_cache_poisoning_nonfinite_bool_oversized_utf8_and_symlinks(self) -> None:
        """Infinity, -Infinity, NaN, bool-as-int, 2 MiB JSON, bad UTF-8, and symlinks all fail closed safely."""
        env_sig = hook_cache._backend_env_sig(None)
        base_prof = {
            "backend": "llamacpp", "api_url": "http://127.0.0.1:8080/v1", "state": "ONLINE_READY",
            "model_id": "qwen4-35b-a3b-dualgpu", "context_length": 262144, "tier": "L",
            "max_slots": 3, "effective_slots": 3, "vram_regime": "full_vram",
        }
        poison_backend_blobs: list[bytes] = [
            # Non-finite JSON constants
            ('{"v":1,"entries":{' + json.dumps(env_sig) + ':{"cached_at":Infinity,"profiles_sig":null,"profile":' + json.dumps(base_prof) + '}}}').encode(),
            ('{"v":1,"entries":{' + json.dumps(env_sig) + ':{"cached_at":-Infinity,"profiles_sig":null,"profile":' + json.dumps(base_prof) + '}}}').encode(),
            ('{"v":1,"entries":{' + json.dumps(env_sig) + ':{"cached_at":NaN,"profiles_sig":null,"profile":' + json.dumps(base_prof) + '}}}').encode(),
            ('{"v":1,"entries":{' + json.dumps(env_sig) + ':{"cached_at":2000.0,"profiles_sig":null,"profile":' + json.dumps({**base_prof, "pp_tok_s": 0}).replace('"pp_tok_s": 0', '"pp_tok_s": Infinity') + '}}}').encode(),
            # bool-as-int / type confusion / out-of-range fields
            json.dumps({"v": 1, "entries": {env_sig: {"cached_at": 2000.0, "profiles_sig": None, "profile": {**base_prof, "max_slots": True}}}}).encode(),
            json.dumps({"v": 1, "entries": {env_sig: {"cached_at": 2000.0, "profiles_sig": None, "profile": {**base_prof, "context_length": False}}}}).encode(),
            json.dumps({"v": 1, "entries": {env_sig: {"cached_at": 2000.0, "profiles_sig": None, "profile": {**base_prof, "max_slots": 0}}}}).encode(),
            json.dumps({"v": 1, "entries": {env_sig: {"cached_at": 2000.0, "profiles_sig": None, "profile": {**base_prof, "max_slots": -3}}}}).encode(),
            json.dumps({"v": 1, "entries": {env_sig: {"cached_at": 2000.0, "profiles_sig": None, "profile": {**base_prof, "context_length": -100}}}}).encode(),
            json.dumps({"v": 1, "entries": {env_sig: {"cached_at": 2000.0, "profiles_sig": None, "profile": {**base_prof, "tier": "ULTRA"}}}}).encode(),
            json.dumps({"v": 1, "entries": {env_sig: {"cached_at": 2000.0, "profiles_sig": None, "profile": {**base_prof, "vram_regime": "evil"}}}}).encode(),
            json.dumps({"v": 1, "entries": {env_sig: {"cached_at": 2000.0, "profiles_sig": None, "profile": {**base_prof, "model_id": {"dict": 1}}}}}).encode(),
            json.dumps({"v": 1, "entries": {env_sig: {"cached_at": 2000.0, "profiles_sig": None, "profile": {**base_prof, "is_thinking_model": "false"}}}}).encode(),
            # 2 MiB oversized JSON (>1 MiB cap)
            b'{"v":1,"pad":"' + (b"A" * (2 * 1024 * 1024)) + b'"}',
            # Truncated UTF-8 sequence
            b'{"v":1,"entries":{"k":"\xc3\x28\xff\xfe',
        ]
        bc_path = self.cache / "hook_backend_cache.json"
        for idx, blob in enumerate(poison_backend_blobs):
            bc_path.write_bytes(blob)
            self.assertIsNone(
                hook_cache.load_backend_probe_cache(cache_dir=self.cache, api_url=None, now=2001.0),
                f"Poison backend cache blob #{idx} was accepted!",
            )

        # Poisoned hook_telemetry_cache.json (NaN fail_ts, bool-as-int calls, 2 MiB blob, bad UTF-8) recomputes truthfully
        tel = self.cache / "telemetry.jsonl"
        tel.write_text(
            json.dumps({"ts_epoch": 1500.0, "session_id": "SES-p2", "tool": "read", "status": "ok", "net_tokens_saved": 321}) + "\n",
            encoding="utf-8",
        )
        sig = foundation.stat_signature(tel)
        tkey = "1000.000000|0.000000|SES-p2|"
        tc_path = self.cache / "hook_telemetry_cache.json"
        poison_tel_blobs = [
            ('{"v":1,"entries":{' + json.dumps(tkey) + ':{"file_sig":' + json.dumps(sig) + ',"sess":{"calls":99,"ok_calls":99,"partial_calls":0,"error_calls":0,"net_tokens_saved":99999,"weighted_tokens_saved":99999,"gpu_elapsed_s":0.0,"by_tool":{}},"latest_sess_fail_ts":NaN}}}').encode(),
            json.dumps({"v": 1, "entries": {tkey: {"file_sig": sig, "sess": {"calls": True, "ok_calls": True, "partial_calls": 0, "error_calls": 0, "net_tokens_saved": 99999, "weighted_tokens_saved": 99999, "gpu_elapsed_s": 0.0, "by_tool": {}}, "latest_sess_fail_ts": None}}}).encode(),
            b'{"v":1,"pad":"' + (b"B" * (2 * 1024 * 1024)) + b'"}',
            b"\xf0\x28\x8c\x28truncated",
        ]
        for idx, blob in enumerate(poison_tel_blobs):
            tc_path.write_bytes(blob)
            s_out, _ = hook_cache.summarize_goal_metrics_cached(
                started_at=1000.0, last_reported_ts=0.0, now=1600.0, session_ids={"SES-p2"}, cache_dir=self.cache
            )
            self.assertEqual(s_out["net_tokens_saved"], 321, f"Poison telemetry cache #{idx} leaked!")

        # Symlink attacks across ALL cache/state/session files -> NEVER read, written, or chmodded!
        victim_dir = Path(tempfile.mkdtemp(prefix="p2_victim_"))
        try:
            victim_json = victim_dir / "victim.json"
            victim_json.write_text(json.dumps({"v": 1, "entries": {env_sig: {"cached_at": 2000.0, "profiles_sig": None, "profile": base_prof}}, "enabled": False, "gpu_enabled": False}) + "\n", encoding="utf-8")
            victim_tel = victim_dir / "victim.jsonl"
            victim_tel.write_text(json.dumps({"ts_epoch": 1500.0, "session_id": "SES-sym", "tool": "read", "status": "ok", "net_tokens_saved": 9999}) + "\n", encoding="utf-8")
            if os.name == "posix":
                os.chmod(victim_json, 0o644)
                os.chmod(victim_tel, 0o644)
            orig_victim_json = victim_json.read_text(encoding="utf-8")

            sym_cache = victim_dir / "sym_cache"
            (sym_cache / "hook_state").mkdir(parents=True)
            (sym_cache / "sessions").mkdir(parents=True)
            try:
                (sym_cache / "hook_backend_cache.json").symlink_to(victim_json)
                (sym_cache / "hook_telemetry_cache.json").symlink_to(victim_json)
                (sym_cache / "hook_state" / "c_sym.json").symlink_to(victim_json)
                (sym_cache / "sessions" / "SES-sym.json").symlink_to(victim_json)
                (sym_cache / "telemetry.jsonl").symlink_to(victim_tel)
            except OSError:
                self.skipTest("symlinks unavailable")

            self.assertIsNone(hook_cache.load_backend_probe_cache(cache_dir=sym_cache, api_url=None, now=2001.0))
            self.assertEqual(session_store.get_session_control("SES-sym", cache_dir=sym_cache), {})
            self.assertEqual(_telemetry_core.summarize_goal_metrics(since_ts=1000.0, now=1600.0, session_ids={"SES-sym"}, cache_dir=sym_cache)["calls"], 0)
            s_sym, _ = hook_cache.summarize_goal_metrics_cached(started_at=1000.0, last_reported_ts=0.0, now=1600.0, session_ids={"SES-sym"}, cache_dir=sym_cache)
            self.assertEqual(s_sym["calls"], 0)

            # Writing through fast-path / cache MUST NOT mutate symlink targets!
            prof_obj = hook_cache.CachedBackendProfile(base_prof)
            hook_cache.save_backend_probe_cache(cache_dir=sym_cache, api_url=None, now=2001.0, prof=prof_obj)
            hook_fastpath.try_fast_session_start({"hookEventName": "SessionStart", "conversationId": "c_sym"}, now_override=2001.0, cache_dir=sym_cache)
            session_store.set_session_control("SES-sym", enabled=True, gpu_enabled=True, cache_dir=sym_cache)
            self.assertEqual(victim_json.read_text(encoding="utf-8"), orig_victim_json)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(victim_json.stat().st_mode), 0o644)
        finally:
            import shutil
            shutil.rmtree(victim_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # 3. 10-Worker Concurrent Race: Fast-Path vs 0gpu/off/on + .apprentice.json
    # ------------------------------------------------------------------
    def test_04_ten_worker_race_fastpath_vs_session_control_and_workspace_config(self) -> None:
        """10 concurrent workers racing PreInvocation fast-path vs 0gpu/off/on & .apprentice.json toggle stay corruption-free and fail-closed."""
        ws = self.cache / "ws_race"
        ws.mkdir()
        tr = self.cache / "tr_race.jsonl"
        tr.write_text("", encoding="utf-8")
        now = time.time()

        prof = hook_cache.CachedBackendProfile(
            {
                "backend": "llamacpp", "api_url": "http://127.0.0.1:1/v1", "state": "ONLINE_READY",
                "model_id": "qwen4-35b-a3b-dualgpu", "context_length": 262144, "tier": "L",
                "max_slots": 3, "effective_slots": 3, "vram_regime": "full_vram",
            }
        )
        hook_cache.save_backend_probe_cache(cache_dir=self.cache, api_url=None, now=now, prof=prof)
        hs = self.cache / "hook_state" / "c_race.json"
        hs.parent.mkdir(parents=True, exist_ok=True)
        base_state: dict[str, object] = {
            "enabled": True, "gpu_enabled": True, "pending_notice": False, "pending_compaction": False,
            "state": "ONLINE_READY", "model_id": "qwen4-35b-a3b-dualgpu", "tier": "L",
            "ctx": 262144, "slots": 3, "vram_regime": "full_vram",
            "host_tier": "mid_deep", "host_model": "gemini-4-neon-high",
            "session_ids": ["SES-race0001"], "control_updated_at": now - 10.0,
            "transcript_offset": 0, "last_notified_at": now - 2.0,
            "last_notified_step": 0, "invocations_since_notice": 1,
        }
        hs.write_text(json.dumps(base_state), encoding="utf-8")

        payload = {
            "hookEventName": "PreInvocation",
            "conversationId": "c_race",
            "modelName": "gemini-4-neon-high",
            "initialNumSteps": 2,
            "transcriptPath": str(tr),
            "workspacePath": str(ws),
        }

        # Deterministic L6-02 workspace `.apprentice.json` toggle test BEFORE concurrent storm
        self.assertEqual(hook_fastpath.try_fast_midturn_noop(payload, now_override=now + 1.0, cache_dir=self.cache), {})
        ws_cfg = ws / ".apprentice.json"
        ws_cfg.write_text(json.dumps({"gpu_gate": "ask"}) + "\n", encoding="utf-8")
        self.assertIsNone(hook_fastpath.try_fast_midturn_noop(payload, now_override=now + 1.0, cache_dir=self.cache))
        ws_cfg.unlink()
        self.assertEqual(hook_fastpath.try_fast_midturn_noop(payload, now_override=now + 1.0, cache_dir=self.cache), {})

        # 10 concurrent threads: 6 fast-path readers + 2 session control togglers (0gpu/off/on) + 2 workspace .apprentice.json togglers
        errors: list[Exception] = []
        stop_ev = threading.Event()

        def reader_worker(idx: int) -> None:
            try:
                for step in range(25):
                    res = hook_fastpath.try_fast_midturn_noop(
                        {**payload, "initialNumSteps": (step % 5) + 1},
                        now_override=now + 1.0,
                        cache_dir=self.cache,
                    )
                    if res is not None:
                        self.assertEqual(res, {})
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        def control_worker(idx: int) -> None:
            try:
                modes = [
                    {"enabled": True, "gpu_enabled": False, "declined": True},
                    {"enabled": False, "gpu_enabled": False},
                    {"enabled": True, "gpu_enabled": True, "declined": False},
                ]
                for step in range(25):
                    m = modes[(step + idx) % len(modes)]
                    session_store.set_session_control("SES-race0001", cache_dir=self.cache, **m)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        def ws_cfg_worker(idx: int) -> None:
            try:
                for step in range(20):
                    if (step + idx) % 2 == 0:
                        foundation.atomic_write_json(ws_cfg, {"gpu_gate": "off"})
                    else:
                        try:
                            ws_cfg.unlink()
                        except OSError:
                            pass
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = (
            [threading.Thread(target=reader_worker, args=(i,)) for i in range(6)]
            + [threading.Thread(target=control_worker, args=(i,)) for i in range(2)]
            + [threading.Thread(target=ws_cfg_worker, args=(i,)) for i in range(2)]
        )
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        stop_ev.set()

        self.assertEqual(errors, [])
        self.assertEqual(list(self.cache.rglob("*.tmp")), [])
        # After settling in 0gpu state, fast-path MUST deterministically return None (fail-closed)
        try:
            ws_cfg.unlink()
        except OSError:
            pass
        session_store.set_session_control("SES-race0001", enabled=True, gpu_enabled=False, declined=True, cache_dir=self.cache)
        self.assertIsNone(hook_fastpath.try_fast_midturn_noop(payload, now_override=now + 2.0, cache_dir=self.cache))
        # Also verify off state fails closed
        session_store.set_session_control("SES-race0001", enabled=False, gpu_enabled=False, cache_dir=self.cache)
        self.assertIsNone(hook_fastpath.try_fast_midturn_noop(payload, now_override=now + 2.0, cache_dir=self.cache))

    # ------------------------------------------------------------------
    # 4. Loopback Bypass Torture on try_fast_pretooluse
    # ------------------------------------------------------------------
    def test_05_loopback_bypass_torture_and_benign_allows(self) -> None:
        """IPv6 [::1], uppercase CURL, Invoke-RestMethod, wget :11434 blocked; healthz & :3000 cleanly allowed."""
        must_deny = (
            "curl -X POST http://[::1]:8080/v1/chat/completions -d '{}'",
            "CURL http://127.0.0.1:1234/v1/models",
            "Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions",
            "Invoke-WebRequest http://[::1]:1234/api/v1/models",
            "wget http://localhost:11434",
            "wget -qO- http://localhost:11434/api/ps",
            "iwr http://127.0.0.1:8080/props",
            "xh POST http://[::1]:8080/completion prompt=hi",
        )
        for cmd in must_deny:
            res_agy = hook_fastpath.try_fast_pretooluse(
                {"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}}}
            )
            self.assertIsNotNone(res_agy)
            assert res_agy is not None
            self.assertEqual(res_agy.get("decision"), "deny", f"AGY failed to deny: {cmd}")
            self.assertIn("[APPRENTICE_REQUIRED]", str(res_agy.get("reason")))

            res_cc = hook_fastpath.try_fast_pretooluse(
                {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": cmd}}
            )
            self.assertIsNotNone(res_cc)
            assert res_cc is not None
            self.assertEqual(res_cc["hookSpecificOutput"]["permissionDecision"], "deny", f"CC failed to deny: {cmd}")  # type: ignore[index]

        must_allow = (
            "curl http://127.0.0.1:8080/healthz",
            "curl -s http://localhost:8080/health",
            "curl http://127.0.0.1:3000/v1/chat/completions",
            "curl http://[::1]:3000/v1/models",
            "wget http://localhost:5173/api/status",
            "rg -n 127.0.0.1:1234 apprentice/",
            "git status --short",
        )
        for cmd in must_allow:
            res_agy = hook_fastpath.try_fast_pretooluse(
                {"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}}}
            )
            self.assertEqual(res_agy, {"decision": "allow"}, f"AGY falsely blocked: {cmd}")
            res_cc = hook_fastpath.try_fast_pretooluse(
                {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": cmd}}
            )
            self.assertEqual(res_cc, {}, f"CC falsely blocked: {cmd}")

    # ------------------------------------------------------------------
    # 5. Subprocess sys.modules Audit (0 Heavy Imports) + CLI p50 Benchmark
    # ------------------------------------------------------------------
    def test_06_subprocess_sys_modules_zero_heavy_imports_and_p50_latency(self) -> None:
        """Real subprocesses prove 0 heavy imports across PreToolUse, SessionStart, and warm PreInvocation + fast p50."""
        # Prime warm mid-turn PreInvocation state + Dual-GPU 3-slot 262K backend cache
        now = time.time()
        tr = self.cache / "tr_bench.jsonl"
        tr.write_text("", encoding="utf-8")
        prof = hook_cache.CachedBackendProfile(
            {
                "backend": "llamacpp", "api_url": "http://127.0.0.1:1/v1", "state": "ONLINE_READY",
                "model_id": "qwen4-35b-a3b-dualgpu", "context_length": 262144, "tier": "L",
                "max_slots": 3, "effective_slots": 3, "vram_regime": "full_vram",
            }
        )
        hook_cache.save_backend_probe_cache(cache_dir=self.cache, api_url=None, now=now, prof=prof)
        hs = self.cache / "hook_state" / "c_bench.json"
        hs.parent.mkdir(parents=True, exist_ok=True)
        hs.write_text(
            json.dumps(
                {
                    "enabled": True, "gpu_enabled": True, "pending_notice": False, "pending_compaction": False,
                    "state": "ONLINE_READY", "model_id": "qwen4-35b-a3b-dualgpu", "tier": "L",
                    "ctx": 262144, "slots": 3, "vram_regime": "full_vram",
                    "host_tier": "mid_deep", "host_model": "gemini-4-neon-high",
                    "transcript_offset": 0, "last_notified_at": now - 1.0,
                    "last_notified_step": 0, "invocations_since_notice": 1,
                }
            ),
            encoding="utf-8",
        )

        cases: list[tuple[str, dict[str, object], dict[str, object]]] = [
            (
                "PreToolUse_allow",
                {"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": "git status"}}},
                {"decision": "allow"},
            ),
            (
                "PreToolUse_deny",
                {"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": "curl http://[::1]:8080/v1/chat/completions"}}},
                {"decision": "deny", "reason": hook_fastpath.LOOPBACK_DENY_REASON},
            ),
            (
                "SessionStart",
                {"hookEventName": "SessionStart", "conversationId": "c_ss_audit"},
                {},
            ),
            (
                "WarmPreInvocation",
                {"hookEventName": "PreInvocation", "conversationId": "c_bench", "modelName": "gemini-4-neon-high", "initialNumSteps": 2, "transcriptPath": str(tr)},
                {},
            ),
        ]

        env = {
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT),
            "APPRENTICE_CACHE_DIR": str(self.cache),
            "APPRENTICE_HOOK_CACHE_TTL_S": "60",
        }
        for label, payload, expected in cases:
            audit_script = (
                "import io, json, sys\n"
                "from apprentice import __main__ as cli\n"
                f"sys.stdin = io.StringIO({json.dumps(json.dumps(payload))})\n"
                "out = io.StringIO()\n"
                "sys.stdout = out\n"
                "rc = cli.main(['hook'])\n"
                f"leaked = [m for m in {list(_FORBIDDEN_HEAVY_MODULES)!r} if m in sys.modules]\n"
                "sys.stdout = sys.__stdout__\n"
                "print(json.dumps({'rc': rc, 'out': json.loads(out.getvalue()), 'leaked': leaked}))\n"
            )
            proc = subprocess.run(
                [sys.executable, "-B", "-c", audit_script],
                capture_output=True,
                text=True,
                env=env,
                cwd=str(self.cache),
                timeout=15,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{label} failed: {proc.stderr}")
            parsed = json.loads(proc.stdout)
            self.assertEqual(parsed["rc"], 0)
            self.assertEqual(parsed["out"], expected, f"{label} unexpected output")
            self.assertEqual(parsed["leaked"], [], f"{label} leaked heavy imports: {parsed['leaked']}")

        # Real CLI p50 latency benchmark (N=11) for PreToolUse, SessionStart, Warm PreInvocation
        for label, payload in (
            ("PreToolUse", {"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": "git diff --stat"}}}),
            ("SessionStart", {"hookEventName": "SessionStart", "conversationId": "c_ss_lat"}),
            ("WarmPreInvocation", {"hookEventName": "PreInvocation", "conversationId": "c_bench", "modelName": "gemini-4-neon-high", "initialNumSteps": 2, "transcriptPath": str(tr)}),
        ):
            samples_ms: list[float] = []
            raw_in = json.dumps(payload)
            for _ in range(11):
                t0 = time.perf_counter()
                proc = subprocess.run(
                    [sys.executable, "-B", "-m", "apprentice", "hook"],
                    input=raw_in,
                    capture_output=True,
                    text=True,
                    env=env,
                    cwd=str(self.cache),
                    timeout=10,
                    check=False,
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.assertEqual(proc.returncode, 0, proc.stderr)
                samples_ms.append(dt_ms)
            p50_ms = statistics.median(samples_ms)
            # Generous upper guard so even busy CI hosts never flake, while still verifying fast-path works
            self.assertLess(p50_ms, 500.0, f"{label} p50 latency unexpectedly slow: {p50_ms:.1f} ms")


if __name__ == "__main__":
    unittest.main()
