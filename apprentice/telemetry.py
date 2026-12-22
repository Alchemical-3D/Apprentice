"""Local telemetry JSONL aggregation, mtime/inode cache, and backend probe cache.

Pure Layer-1 module (zero heavy eager imports: stdlib + `foundation.py` only).
Consolidates goal-telemetry summarization, cloud weighted-token math, ledger
formatting, and TTL/`profiles.json`-keyed `CachedBackendProfile` caching so
`backends.py`, `sprint.py`, and `hook.py` share one single source of truth.
"""
from __future__ import annotations

import calendar
import contextlib
import json
import math
import os
import stat
import time
from pathlib import Path

from .foundation import (
    PROFILE_VIEW_FIELDS as _PROFILE_FIELDS,
    VALID_PROFILE_STATES as _VALID_STATES,
    VALID_PROFILE_TIERS as _VALID_TIERS,
    VALID_VRAM_REGIMES as _VALID_VRAM_REGIMES,
    coerce_profile_field as _coerce_field,
    is_symlink_or_junction,
    read_versioned_cache_entries,
    resolve_cache_dir,
    safe_float,
    safe_int,
    serialize_profile_view,
    stat_signature,
    write_versioned_cache_entries,
)

DEFAULT_BACKEND_CACHE_TTL_S = 15.0
OFFLINE_BACKEND_CACHE_TTL_S = 5.0
_CACHE_SCHEMA_VERSION = 1
_MAX_TELEMETRY_CACHE_ENTRIES = 8
_MAX_BACKEND_CACHE_ENTRIES = 4
_REQUIRED_METRIC_INT_KEYS = (
    "calls",
    "ok_calls",
    "partial_calls",
    "error_calls",
    "net_tokens_saved",
    "weighted_tokens_saved",
)


def _median_float(vals: list[float]) -> float:
    n = len(vals)
    if n == 0:
        return 0.0
    s = sorted(vals)
    mid = n // 2
    return s[mid] if (n % 2 == 1) else (s[mid - 1] + s[mid]) / 2.0


def parse_utc_iso(ts_str: str) -> float | None:
    """DST-safe UTC ISO-8601 timestamp parser."""
    try:
        return float(calendar.timegm(time.strptime(ts_str, "%Y-%m-%dT%H:%M:%SZ")))
    except (ValueError, TypeError):
        return None


def read_telemetry_tail_lines(path: Path, limit: int = 500, max_bytes: int = 512 * 1024) -> list[str]:
    """Read bounded tail lines from a regular non-symlink telemetry file."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return []
    size = st.st_size
    with path.open("rb") as fh:
        if size > max_bytes:
            fh.seek(size - max_bytes)
            fh.readline()
        data = fh.read()
    return data.decode("utf-8", errors="replace").splitlines()[-limit:]


def _new_metric_accum() -> dict[str, object]:
    return {
        "std_lat": [], "ok_cnt": 0, "part_cnt": 0, "err_cnt": 0, "deep_cnt": 0, "std_cnt": 0,
        "net_tok": 0, "w_tok": 0, "nat_base": 0, "net_with_base": 0, "ver_total": 0, "ver_ok": 0,
        "handoffs": 0, "gpu_s": 0.0, "by_tool": {"read": 0, "draft": 0, "review": 0},
        "by_mode": {}, "latest_fail_ts": None,
    }


def _accum_row(acc: dict[str, object], r: dict[str, object], row_ts: float | None) -> None:
    st = str(r.get("status") or "ok")
    if st in {"handoff", "handoff_to_cloud", "native_cheaper", "unsupported"}:
        acc["handoffs"] = int(acc["handoffs"]) + 1  # type: ignore[arg-type]
        return
    tool = str(r.get("tool") or "")
    by_tool = acc["by_tool"]
    if isinstance(by_tool, dict) and tool in by_tool:
        by_tool[tool] += 1
    mode_tag = str(r.get("mode") or "")
    by_mode = acc["by_mode"]
    if mode_tag and isinstance(by_mode, dict):
        by_mode[mode_tag] = by_mode.get(mode_tag, 0) + 1
    if st in {"timeout", "error", "busy"}:
        acc["err_cnt"] = int(acc["err_cnt"]) + 1  # type: ignore[arg-type]
        if row_ts is not None:
            prev_ts = acc["latest_fail_ts"]
            if prev_ts is None or row_ts > float(prev_ts):  # type: ignore[arg-type]
                acc["latest_fail_ts"] = row_ts
        return
    key = "part_cnt" if st in {"partial", "needs_review"} else "ok_cnt"
    acc[key] = int(acc[key]) + 1  # type: ignore[arg-type]
    if r.get("deep"):
        acc["deep_cnt"] = int(acc["deep_cnt"]) + 1  # type: ignore[arg-type]
    else:
        acc["std_cnt"] = int(acc["std_cnt"]) + 1  # type: ignore[arg-type]
        el = safe_float(r.get("elapsed_s"), 0.0)
        if el > 0.0:
            acc["std_lat"].append(el)  # type: ignore[union-attr]
    gs = r.get("gpu_elapsed_s")
    if isinstance(gs, (int, float)) and not isinstance(gs, bool):
        acc["gpu_s"] = float(acc["gpu_s"]) + safe_float(gs, 0.0)  # type: ignore[arg-type]
    r_net = safe_int(r.get("net_tokens_saved"), 0)
    r_wtok = safe_int(r["weighted_tokens_saved"], r_net) if "weighted_tokens_saved" in r else r_net
    r_nbase = safe_int(r.get("native_baseline_tokens"), 0)
    acc["net_tok"] = int(acc["net_tok"]) + r_net  # type: ignore[arg-type]
    acc["w_tok"] = int(acc["w_tok"]) + r_wtok  # type: ignore[arg-type]
    if r_nbase > 0:
        acc["nat_base"] = int(acc["nat_base"]) + r_nbase  # type: ignore[arg-type]
        acc["net_with_base"] = int(acc["net_with_base"]) + r_net  # type: ignore[arg-type]
    vc, fc = safe_int(r.get("verified_count"), 0), safe_int(r.get("flagged_count"), 0)
    acc["ver_ok"] = int(acc["ver_ok"]) + vc  # type: ignore[arg-type]
    acc["ver_total"] = int(acc["ver_total"]) + vc + fc  # type: ignore[arg-type]


def _finalize_accum(acc: dict[str, object], cur_ts: float) -> tuple[dict[str, object], float | None]:
    nat_base, net_with_base = int(acc["nat_base"]), int(acc["net_with_base"])  # type: ignore[arg-type]
    latest_fail = acc["latest_fail_ts"]
    latest_f = float(latest_fail) if isinstance(latest_fail, (int, float)) else None
    ok_cnt, part_cnt, err_cnt = int(acc["ok_cnt"]), int(acc["part_cnt"]), int(acc["err_cnt"])  # type: ignore[arg-type]
    ver_total, ver_ok = int(acc["ver_total"]), int(acc["ver_ok"])  # type: ignore[arg-type]
    std_lat: list[float] = acc["std_lat"]  # type: ignore[assignment]
    return {
        "calls": ok_cnt + part_cnt + err_cnt, "ok_calls": ok_cnt, "partial_calls": part_cnt, "error_calls": err_cnt,
        "standard_calls": int(acc["std_cnt"]), "deep_calls": int(acc["deep_cnt"]),  # type: ignore[arg-type]
        "net_tokens_saved": int(acc["net_tok"]), "weighted_tokens_saved": int(acc["w_tok"]),  # type: ignore[arg-type]
        "native_baseline_tokens": nat_base,
        "net_savings_pct": round(100.0 * net_with_base / nat_base, 1) if nat_base > 0 else None,
        "gpu_elapsed_s": round(float(acc["gpu_s"]), 1),  # type: ignore[arg-type]
        "median_standard_s": round(_median_float(std_lat), 2) if std_lat else 0.0,
        "verified_pct": round(100.0 * ver_ok / ver_total, 1) if ver_total > 0 else None,
        "handoffs": int(acc["handoffs"]), "by_tool": acc["by_tool"],  # type: ignore[arg-type]
        "by_mode": acc["by_mode"],
        "recent_failure": bool(latest_f is not None and (cur_ts - latest_f) <= 300.0),
    }, latest_f


def empty_metrics() -> dict[str, object]:
    return _finalize_accum(_new_metric_accum(), 0.0)[0]


def _is_valid_cached_metrics(obj: object) -> bool:
    if not isinstance(obj, dict):
        return False
    for k in _REQUIRED_METRIC_INT_KEYS:
        v = obj.get(k)
        if isinstance(v, bool) or not isinstance(v, int):
            return False
    gpu_s = obj.get("gpu_elapsed_s")
    if isinstance(gpu_s, bool) or not isinstance(gpu_s, (int, float)) or not math.isfinite(float(gpu_s)):
        return False
    return isinstance(obj.get("by_tool"), dict)


def _is_valid_fail_ts(val: object) -> bool:
    return val is None or (isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)))


def _iter_filtered_rows(
    lines: list[str], *, session_id: str | None = None,
    session_ids: set[str] | None = None, exclude_session_ids: set[str] | None = None,
) -> list[tuple[dict[str, object], float | None]]:
    out: list[tuple[dict[str, object], float | None]] = []
    for ln in lines:
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
        except (ValueError, RecursionError):
            continue
        if not isinstance(r, dict):
            continue
        sid = r.get("session_id")
        if (session_id is not None and sid != session_id) or (session_ids is not None and sid not in session_ids) or (exclude_session_ids and sid in exclude_session_ids):
            continue
        ts_ep = r.get("ts_epoch")
        row_ts = safe_float(ts_ep, 0.0) if (isinstance(ts_ep, (int, float)) and not isinstance(ts_ep, bool) and math.isfinite(float(ts_ep))) else parse_utc_iso(str(r.get("ts") or ""))
        out.append((r, row_ts))
    return out


def summarize_goal_metrics(
    limit: int = 500, *, since_ts: float | None = None, after_ts: float | None = None,
    session_id: str | None = None, session_ids: set[str] | None = None,
    exclude_session_ids: set[str] | None = None, now: float | None = None, cache_dir: Path | None = None,
) -> dict[str, object]:
    """Compute honest net/weighted goal summary (lifetime, conversation, or delta window)."""
    path = (cache_dir if cache_dir is not None else resolve_cache_dir()) / "telemetry.jsonl"
    if is_symlink_or_junction(path) or not path.is_file():
        return empty_metrics()
    cur_ts = now if now is not None else time.time()
    try:
        lines = read_telemetry_tail_lines(path, limit=limit)
    except OSError:
        return {**empty_metrics(), "error": "telemetry_read_failed"}
    acc = _new_metric_accum()
    for r, row_ts in _iter_filtered_rows(lines, session_id=session_id, session_ids=session_ids, exclude_session_ids=exclude_session_ids):
        if since_ts is not None and (row_ts is None or row_ts < since_ts):
            continue
        if after_ts is not None and (row_ts is None or row_ts <= after_ts):
            continue
        _accum_row(acc, r, row_ts)
    return _finalize_accum(acc, cur_ts)[0]


def summarize_goal_metrics_cached(
    *, started_at: float, last_reported_ts: float, now: float,
    session_ids: set[str] | None = None, exclude_session_ids: set[str] | None = None,
    cache_dir: Path | None = None, limit: int = 500, tail_reader: object | None = None,
) -> tuple[dict[str, object], dict[str, object] | None]:
    """Compute (sess, delta_metrics) in a single pass with mtime/size/inode-keyed cache."""
    cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
    tel_path = cdir / "telemetry.jsonl"
    cur_sig = stat_signature(tel_path)
    want_delta = last_reported_ts > 0.0
    if cur_sig is None:
        return empty_metrics(), (empty_metrics() if want_delta else None)

    cache_path = cdir / "hook_telemetry_cache.json"
    inc = ",".join(sorted(session_ids)) if session_ids is not None else "*"
    exc = ",".join(sorted(exclude_session_ids)) if exclude_session_ids else ""
    cache_key = f"{started_at:.6f}|{last_reported_ts:.6f}|{inc}|{exc}"
    entries = read_versioned_cache_entries(cache_path, schema_version=_CACHE_SCHEMA_VERSION)
    hit = entries.get(cache_key)
    if (
        isinstance(hit, dict)
        and hit.get("file_sig") == cur_sig
        and _is_valid_cached_metrics(hit.get("sess"))
        and _is_valid_fail_ts(hit.get("latest_sess_fail_ts"))
        and (not want_delta or (_is_valid_cached_metrics(hit.get("delta")) and _is_valid_fail_ts(hit.get("latest_delta_fail_ts"))))
    ):
        sess_out = dict(hit["sess"])  # type: ignore[arg-type]
        sf = hit.get("latest_sess_fail_ts")
        sess_out["recent_failure"] = bool(isinstance(sf, (int, float)) and not isinstance(sf, bool) and (now - float(sf)) <= 300.0)
        delta_out: dict[str, object] | None = None
        if want_delta:
            delta_out = dict(hit["delta"])  # type: ignore[arg-type]
            df = hit.get("latest_delta_fail_ts")
            delta_out["recent_failure"] = bool(isinstance(df, (int, float)) and not isinstance(df, bool) and (now - float(df)) <= 300.0)
        return sess_out, delta_out

    reader = tail_reader if tail_reader is not None else read_telemetry_tail_lines
    try:
        lines = reader(tel_path, limit=limit)  # type: ignore[operator]
    except OSError:
        err = {**empty_metrics(), "error": "telemetry_read_failed"}
        return err, (dict(err) if want_delta else None)

    sess_acc = _new_metric_accum()
    delta_acc = _new_metric_accum() if want_delta else None
    for r, row_ts in _iter_filtered_rows(lines, session_ids=session_ids, exclude_session_ids=exclude_session_ids):
        if row_ts is None:
            continue
        if row_ts >= started_at:
            _accum_row(sess_acc, r, row_ts)
        if delta_acc is not None and row_ts > last_reported_ts:
            _accum_row(delta_acc, r, row_ts)

    sess_sum, latest_sess_fail = _finalize_accum(sess_acc, now)
    delta_sum, latest_delta_fail = _finalize_accum(delta_acc, now) if delta_acc is not None else (None, None)
    new_entries: dict[str, object] = {
        k: v for k, v in entries.items()
        if isinstance(v, dict) and v.get("file_sig") == cur_sig
    }
    new_entries[cache_key] = {
        "file_sig": cur_sig, "sess": sess_sum, "delta": delta_sum,
        "latest_sess_fail_ts": latest_sess_fail, "latest_delta_fail_ts": latest_delta_fail, "cached_at": now,
    }
    write_versioned_cache_entries(cache_path, new_entries, max_entries=_MAX_TELEMETRY_CACHE_ENTRIES, schema_version=_CACHE_SCHEMA_VERSION)
    return sess_sum, delta_sum


def fmt_tool_counts(by_tool: dict[str, int], *, plus: bool = False) -> str:
    pfx = "+" if plus else ""
    parts = [f"{pfx}{by_tool.get(k, 0)} {k}" for k in ("read", "draft", "review") if by_tool.get(k, 0) > 0]
    return ", ".join(parts) if parts else ("0 calls" if not plus else "no new calls")


def ledger_head_and_net(profile_dict: dict[str, object], metrics: dict[str, object]) -> tuple[str, int, int]:
    if profile_dict.get("tier") == "0-GPU":
        head = "0-GPU"
    else:
        v_sfx = ", degraded_offload" if profile_dict.get("vram_regime") == "degraded_offload" else ""
        head = f"{profile_dict.get('state', 'OFFLINE')} ({profile_dict.get('model_id', 'none')}, Tier {profile_dict.get('tier', 'S')}, ctx={profile_dict.get('context_length', 0)}{v_sfx})"
    net = safe_int(metrics.get("net_tokens_saved"), 0)
    return head, net, safe_int(metrics.get("weighted_tokens_saved"), net)


def fmt_wtok_sfx(net: int, wtok: int, *, parens: bool = True) -> str:
    return "" if wtok == net else (f" ({wtok:+,} wtok)" if parens else f", {wtok:+,} wtok")


def format_conv_summary_clause(conv_metrics: dict[str, object]) -> str:
    """Format the shared 'Conv: X ok, Y partial, Z err (...) · Net +N tok ...' ledger clause."""
    net = safe_int(conv_metrics.get("net_tokens_saved"), 0)
    wtok = safe_int(conv_metrics.get("weighted_tokens_saved"), net)
    vp = conv_metrics.get("verified_pct")
    anc = f" · Anchored {vp}%" if vp is not None else ""
    by_tool = conv_metrics.get("by_tool")
    tools_s = f" ({fmt_tool_counts(by_tool)})" if safe_int(conv_metrics.get("calls"), 0) > 0 and isinstance(by_tool, dict) else ""  # type: ignore[arg-type]
    return (
        f"Conv: {conv_metrics.get('ok_calls', 0)} ok, {conv_metrics.get('partial_calls', 0)} partial, "
        f"{conv_metrics.get('error_calls', 0)} err{tools_s} · Net {net:+,} tok{fmt_wtok_sfx(net, wtok)}{anc}"
    )


def compute_cloud_wtok5x_billed(cloud_usage: dict[str, object] | None) -> int:
    """Compute billed 5x-output weighted cloud tokens (input + 0.1*cache_read + 5*output)."""
    if not isinstance(cloud_usage, dict):
        return 0
    inp = max(0, safe_int(cloud_usage.get("input_tokens"), 0))
    cache_r = max(0, safe_int(cloud_usage.get("cache_read_tokens"), 0))
    out_t = max(0, safe_int(cloud_usage.get("output_tokens"), 0))
    return int(round(inp + 0.1 * cache_r + 5.0 * out_t))


def format_cloud_roi_clause(
    conv_metrics: dict[str, object], cloud_usage: dict[str, object] | None
) -> str:
    """Format honest cloud-side spend & mirage flag alongside local avoided-read savings."""
    if not isinstance(cloud_usage, dict):
        return ""
    turns = max(0, safe_int(cloud_usage.get("turns"), 0))
    if turns <= 0:
        return ""
    out_t = max(0, safe_int(cloud_usage.get("output_tokens"), 0))
    wtok5x = compute_cloud_wtok5x_billed(cloud_usage)
    raw_think = cloud_usage.get("thinking_tokens")
    think_s = (
        f" ({int(raw_think):,} think)"
        if (isinstance(raw_think, int) and not isinstance(raw_think, bool) and raw_think > 0)
        else ""
    )
    calls = max(0, safe_int(conv_metrics.get("calls"), 0))
    local_net = safe_int(conv_metrics.get("net_tokens_saved"), 0)
    out_wtok = 5 * out_t
    high_burn = calls > 0 and turns >= 4 and (
        out_wtok > max(local_net, 0)
        or (out_wtok >= 60_000 and wtok5x > 0 and (out_wtok / wtok5x) >= 0.45)
    )
    warn_s = " [HIGH 5x OUTPUT BURN]" if high_burn else ""
    return f" | Cloud: {turns}t · Out {out_t:,}{think_s} · {wtok5x:,} WTok5x{warn_s}"


def format_conversation_ledger(
    profile_dict: dict[str, object],
    conv_metrics: dict[str, object],
    delta_metrics: dict[str, object] | None = None,
    *,
    cloud_usage: dict[str, object] | None = None,
) -> str:
    """Honest 2-line conversation-wide + since-last-report Ledger summary."""
    head, _net, _wtok = ledger_head_and_net(profile_dict, conv_metrics)
    cloud_sfx = format_cloud_roi_clause(conv_metrics, cloud_usage)
    line1 = f"{head} | {format_conv_summary_clause(conv_metrics)}{cloud_sfx}"
    if delta_metrics is None:
        return line1
    if safe_int(delta_metrics.get("calls"), 0) == 0:
        return f"{line1}\nSince Last Report: no new Apprentice calls"
    dnet = safe_int(delta_metrics.get("net_tokens_saved"), 0)
    dwt = safe_int(delta_metrics.get("weighted_tokens_saved"), dnet)
    dgpu = safe_float(delta_metrics.get("gpu_elapsed_s"), 0.0)
    d_by_tool = delta_metrics.get("by_tool")
    return f"{line1}\nSince Last Report: {fmt_tool_counts(d_by_tool if isinstance(d_by_tool, dict) else {}, plus=True)} · Net {dnet:+,} tok{fmt_wtok_sfx(dnet, dwt)} · {dgpu:.1f}s GPU"


def format_ledger_status_line(
    profile_dict: dict[str, object], metrics: dict[str, object], *, session_only: bool = False,
) -> str:
    """One-line human-readable status (honest net savings; session_only emits Session form)."""
    head, net, wtok = ledger_head_and_net(profile_dict, metrics)
    err_c = metrics.get("error_calls", 0)
    net_pct = metrics.get("net_savings_pct")
    pct_val = f"{net_pct:.1f}% net" if (isinstance(net_pct, (int, float)) and safe_int(metrics.get("calls"), 0) > 0) else ""
    if session_only:
        pct_sfx = f", {pct_val}" if pct_val else ""
        return f"{head} | Session: {metrics.get('ok_calls', 0)} ok, {metrics.get('partial_calls', 0)} partial, {err_c} err (Net {net:+,} tok{fmt_wtok_sfx(net, wtok, parens=False)}{pct_sfx})"
    err_s, pct_s, vp = (f" ({err_c} err)" if err_c else ""), (f" ({pct_val})" if pct_val else ""), metrics.get("verified_pct")
    return f"{head} | Calls={metrics.get('calls', 0)}{err_s} · Net {net:+,} tok{pct_s} · Med={metrics.get('median_standard_s', 0.0)}s · Anchored={f'{vp}%' if vp is not None else 'n/a'}"


class CachedBackendProfile:
    """Lightweight ModelProfile view reconstructed from disk cache without importing backends."""

    __slots__ = tuple(name for name, *_ in _PROFILE_FIELDS)
    timeout_ceiling: int = 0
    timeout_ceiling_at: float = 0.0
    safe_chunk_tokens: int = 0

    def __init__(self, data: dict[str, object]) -> None:
        for name, kind, req, default in _PROFILE_FIELDS:
            raw = data[name] if req else data.get(name)
            setattr(self, name, _coerce_field(name, kind, raw, default))
        if self.state not in _VALID_STATES:
            raise ValueError(f"invalid state: {self.state!r}")
        if self.tier not in _VALID_TIERS:
            raise ValueError(f"invalid tier: {self.tier!r}")
        if self.vram_regime not in _VALID_VRAM_REGIMES:
            raise ValueError(f"invalid vram_regime: {self.vram_regime!r}")

    def to_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name, *_ in _PROFILE_FIELDS}


def _backend_cache_ttl_s(state: str) -> float:
    raw = (os.environ.get("APPRENTICE_HOOK_CACHE_TTL_S") or "").strip()
    base = DEFAULT_BACKEND_CACHE_TTL_S
    if raw:
        try:
            val = float(raw)
            if math.isfinite(val):
                base = val
        except ValueError:
            base = DEFAULT_BACKEND_CACHE_TTL_S
    if base <= 0.0:
        return 0.0
    return min(base, OFFLINE_BACKEND_CACHE_TTL_S) if state != "ONLINE_READY" else base


def _backend_env_sig(api_url: str | None) -> str:
    keys = (
        "APPRENTICE_API_URL",
        "APPRENTICE_MODEL",
        "APPRENTICE_CTX",
        "APPRENTICE_SLOTS",
        "APPRENTICE_TIER",
        "APPRENTICE_BACKEND",
        "APPRENTICE_GPU",
        "APPRENTICE_BENCH_GPU",
        "APPRENTICE_DEGRADED_TG_FLOOR",
        "APPRENTICE_DEGRADED_PP_FLOOR",
    )
    return "|".join((str(api_url or "").strip(), *(os.environ.get(k, "").strip() for k in keys)))


def invalidate_backend_probe_cache(*, cache_dir: Path | None = None) -> None:
    """Drop cached backend probe snapshot immediately (symlink-safe, non-throwing)."""
    cdir = cache_dir if cache_dir is not None else resolve_cache_dir()
    if is_symlink_or_junction(cdir):
        return
    cache_path = cdir / "hook_backend_cache.json"
    if not is_symlink_or_junction(cache_path):
        with contextlib.suppress(OSError):
            cache_path.unlink()


def load_backend_probe_cache(*, cache_dir: Path, api_url: str | None, now: float) -> CachedBackendProfile | None:
    """Return cached backend profile if TTL, env signature, and profiles.json stat all match."""
    if _backend_cache_ttl_s("ONLINE_READY") <= 0.0:
        return None
    if is_symlink_or_junction(cache_dir):
        return None
    entries = read_versioned_cache_entries(cache_dir / "hook_backend_cache.json", schema_version=_CACHE_SCHEMA_VERSION)
    entry = entries.get(_backend_env_sig(api_url))
    if not isinstance(entry, dict) or not isinstance(entry.get("profile"), dict):
        return None
    cached_at = entry.get("cached_at")
    if isinstance(cached_at, bool) or not isinstance(cached_at, (int, float)) or not math.isfinite(float(cached_at)):
        return None
    prof_data = entry["profile"]
    state = prof_data.get("state")
    if not isinstance(state, str) or state not in _VALID_STATES:
        return None
    eff_ttl = _backend_cache_ttl_s(state)
    age = now - float(cached_at)
    if eff_ttl <= 0.0 or not math.isfinite(age) or age < 0.0 or age > eff_ttl:
        return None
    if entry.get("profiles_sig") != stat_signature(cache_dir / "profiles.json"):
        return None
    try:
        return CachedBackendProfile(prof_data)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def save_backend_probe_cache(*, cache_dir: Path, api_url: str | None, now: float, prof: object) -> None:
    """Atomically store live backend probe snapshot keyed by env signature & profiles.json stat."""
    if prof is None or _backend_cache_ttl_s("ONLINE_READY") <= 0.0:
        return
    if is_symlink_or_junction(cache_dir):
        return
    cache_path = cache_dir / "hook_backend_cache.json"
    entries = read_versioned_cache_entries(cache_path, schema_version=_CACHE_SCHEMA_VERSION)
    try:
        prof_dict = serialize_profile_view(prof)
    except (TypeError, ValueError):
        return
    entries[_backend_env_sig(api_url)] = {
        "cached_at": now,
        "profiles_sig": stat_signature(cache_dir / "profiles.json"),
        "profile": prof_dict,
    }
    write_versioned_cache_entries(cache_path, entries, max_entries=_MAX_BACKEND_CACHE_ENTRIES, schema_version=_CACHE_SCHEMA_VERSION)
