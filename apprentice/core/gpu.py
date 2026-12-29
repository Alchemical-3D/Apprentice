"""Stdlib OpenAI-compatible local GPU sidecar client with single-flight lock & CPU #L verifier."""

from __future__ import annotations

import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from apprentice.core.extract import LoadedFile
from apprentice.core.safety import redact_secrets
from apprentice.core.signals import HostProfile, estimate_tokens

_DEFAULT_LOOPBACK_URLS = (
    "http://127.0.0.1:8080/v1",
    "http://127.0.0.1:1234/v1",
    "http://127.0.0.1:11434/v1",
)
_CITE_RE = re.compile(r"([A-Za-z0-9_./&+@~%-]+\.[A-Za-z0-9_+-]+)#L(\d+)(?:-L?(\d+))?")


@dataclass
class SidecarStatus:
    available: bool = False
    base_url: str = ""
    model: str = ""
    probe_ms: float = 0.0
    checked_at: float = 0.0
    reason: str = "unprobed"


def compute_gpu_max_tokens(raw_tokens: int, file_count: int) -> int:
    """Scale sidecar safety ceiling dynamically with bundle size so EOS stops natural answers without clipping."""
    return max(800, min(3600, int(max(0, raw_tokens) * 0.35) + (max(1, file_count) * 120)))


class SidecarClient:
    """Single-flight local OpenAI-compatible HTTP client with non-blocking health probe."""

    def __init__(self, *, probe_ttl_s: float = 30.0) -> None:
        self._probe_ttl_s = probe_ttl_s
        self._status = SidecarStatus()
        self._status_lock = threading.Lock()
        self._gpu_slot = threading.Semaphore(1)

    def candidate_urls(self) -> list[str]:
        env_url = (os.environ.get("APPRENTICE_SIDECAR_URL") or "").strip().rstrip("/")
        if env_url:
            if urlparse(env_url).scheme not in ("http", "https"):
                return []
            return [env_url if env_url.endswith("/v1") else f"{env_url}/v1"]
        return list(_DEFAULT_LOOPBACK_URLS)

    def probe(self, *, force: bool = False, timeout_s: float = 0.15) -> SidecarStatus:
        now = time.monotonic()
        with self._status_lock:
            if not force and self._status.checked_at > 0 and (now - self._status.checked_at) < self._probe_ttl_s:
                return self._status

        t0 = time.monotonic()
        found = SidecarStatus(available=False, checked_at=now, reason="offline")
        forced_model = (os.environ.get("APPRENTICE_SIDECAR_MODEL") or "").strip()
        for base in self.candidate_urls():
            req = urllib.request.Request(f"{base}/models", headers={"Accept": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    if getattr(resp, "status", 200) != 200:
                        continue
                    payload = json.loads(resp.read(65536).decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as exc:
                exc.close()
                continue
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, json.JSONDecodeError, ValueError):
                continue
            models = payload.get("data") if isinstance(payload, dict) else None
            model_id = forced_model
            if not model_id and isinstance(models, list) and models:
                first = models[0]
                if isinstance(first, dict) and first.get("id"):
                    model_id = str(first["id"])
            if model_id:
                found = SidecarStatus(
                    available=True,
                    base_url=base,
                    model=model_id,
                    probe_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    checked_at=time.monotonic(),
                    reason="ready",
                )
                break
        if not found.available:
            found.probe_ms = round((time.monotonic() - t0) * 1000.0, 2)
        with self._status_lock:
            self._status = found
        return found

    def warmup_async(self) -> None:
        threading.Thread(target=self.probe, kwargs={"force": True, "timeout_s": 0.15}, daemon=True).start()

    def synthesize_grounded(
        self,
        *,
        files: list[LoadedFile],
        question: str,
        diff_text: str = "",
        host: HostProfile | None = None,
        timeout_s: float | None = None,
        max_input_chars: int = 96_000,
        diag: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Run single-flight grounded synthesis on local GPU, verified on CPU against disk."""
        def _fail(reason: str, elapsed: float = 0.0) -> None:
            if diag is not None:
                diag["reason"] = reason
                diag["gpu_elapsed_s"] = elapsed

        status = self.probe(timeout_s=0.15)
        if not status.available:
            _fail("sidecar_unavailable")
            return None
        if not self._gpu_slot.acquire(blocking=False):
            _fail("gpu_busy")
            return None
        t0 = time.monotonic()
        try:
            prompt_text = _build_grounded_prompt(files, question, diff_text, max_chars=max_input_chars)
            raw_tokens = estimate_tokens(prompt_text)
            max_tokens = compute_gpu_max_tokens(raw_tokens, len(files))
            eff_timeout = float(timeout_s) if timeout_s is not None else min(48.0, round(20.0 + (max_tokens / 100.0), 1))
            broad = len(files) >= 4 or raw_tokens > 4500
            sys_prompt = (
                "Extract objective facts, concrete values, and explicit defects as concise bullets (no headers, no speculation, no editorial filler, no code blocks). "
                "Cover ALL relevant provided files using ONLY facts in the files, citing every item as `path#Lstart-Lend`. "
                "Never invent symbols, values, or line numbers."
                if broad
                else (
                    "Extract objective facts concisely (short bullets, no speculation, NO code blocks). "
                    "Answer using ONLY the provided files and cite every item as `path#Lstart-Lend`. "
                    "Never invent symbols, values, or line numbers."
                )
            )
            body = json.dumps(
                {
                    "model": status.model,
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": prompt_text},
                    ],
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{status.base_url}/chat/completions",
                data=body,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            t0 = time.monotonic()
            with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                raw_resp = json.loads(resp.read(262_144).decode("utf-8", errors="replace"))
            elapsed_s = round(time.monotonic() - t0, 3)

            choices = raw_resp.get("choices") if isinstance(raw_resp, dict) else None
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                _fail("malformed_choices", elapsed_s)
                return None
            finish_reason = str(choices[0].get("finish_reason") or "").strip().lower()
            is_partial = finish_reason == "length"
            msg = choices[0].get("message")
            content = str(msg.get("content") or "").strip() if isinstance(msg, dict) else ""
            if is_partial:
                kept_lines = content.splitlines()
                while kept_lines and (not kept_lines[-1].strip() or not kept_lines[-1].rstrip().endswith((".", ")", "!", "?"))):
                    kept_lines.pop()
                content = "\n".join(kept_lines).strip()
            if not content:
                _fail("partial_empty" if is_partial else "empty_content", elapsed_s)
                return None
            content, _ = redact_secrets(content)

            if host is not None:
                raw_usage = raw_resp.get("usage") if isinstance(raw_resp, dict) else None
                usage = raw_usage if isinstance(raw_usage, dict) else {}
                in_tok = int(usage.get("prompt_tokens") or raw_tokens)
                out_tok = int(usage.get("completion_tokens") or estimate_tokens(content))
                host.record_sidecar_call(input_tokens=in_tok, output_tokens=out_tok, elapsed_s=elapsed_s)

            max_excerpts = min(14, max(8, len(files) * 2))
            verified = verify_and_hydrate_citations(content, files, max_excerpts=max_excerpts, partial=is_partial)
            if verified is None:
                _fail("partial_verify_rejected" if is_partial else "verify_rejected", elapsed_s)
                return None
            verified["gpu_elapsed_s"] = elapsed_s
            verified["model"] = status.model
            verified["max_tokens"] = max_tokens
            verified["partial"] = is_partial
            return verified
        except urllib.error.HTTPError as exc:
            exc.close()
            _fail(f"http_{exc.code}", round(time.monotonic() - t0, 3))
            return None
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ):
            _fail("timeout_or_transport", round(time.monotonic() - t0, 3))
            return None
        finally:
            self._gpu_slot.release()


def _build_grounded_prompt(files: list[LoadedFile], question: str, diff_text: str, *, max_chars: int) -> str:
    parts = [f"Question: {question.strip()}"]
    used = len(parts[0])
    if diff_text:
        d = diff_text[: min(12_000, max_chars // 4)]
        parts.append(f"=== git_diff ===\n{d}")
        used += len(d)
    for lf in files:
        numbered = "\n".join(f"L{i}: {ln}" for i, ln in enumerate(lf.lines, start=1))
        chunk = f"=== {lf.rel_path} ===\n{numbered}"
        if used + len(chunk) > max_chars:
            rem = max(0, max_chars - used)
            if rem > 400:
                parts.append(chunk[:rem] + "\n[... truncated for sidecar cap ...]")
            break
        parts.append(chunk)
        used += len(chunk)
    return "\n\n".join(parts)


def verify_and_hydrate_citations(
    gpu_answer: str,
    files: list[LoadedFile],
    *,
    max_excerpts: int = 8,
    partial: bool = False,
) -> dict[str, Any] | None:
    """Deterministically verify every cited path#Lstart-Lend against disk and attach verbatim spans."""
    by_rel = {lf.rel_path: lf for lf in files}
    name_counts: dict[str, int] = {}
    for lf in files:
        name_counts[lf.abs_path.name] = name_counts.get(lf.abs_path.name, 0) + 1
    by_name = {lf.abs_path.name: lf for lf in files if name_counts[lf.abs_path.name] == 1}

    matches = list(_CITE_RE.finditer(gpu_answer))
    if not matches:
        return None

    by_file_ranges: dict[str, tuple[LoadedFile, list[tuple[int, int]]]] = {}
    valid_cites = 0
    invalid_cites = 0

    for m in matches:
        raw_ref = m.group(1)
        clean_ref = raw_ref.lstrip("./")
        start = int(m.group(2))
        end = int(m.group(3) or start)
        lf = by_rel.get(raw_ref) or by_rel.get(clean_ref) or by_name.get(clean_ref.split("/")[-1])
        if lf is None and "/" in clean_ref:
            suf = "/" + clean_ref
            hits = [cand for cand in files if cand.rel_path.endswith(suf)]
            if len(hits) == 1:
                lf = hits[0]
        if lf is None:
            invalid_cites += 1
            continue
        total = max(1, len(lf.lines))
        if start < 1 or start > total or end < start or end > total + 2:
            invalid_cites += 1
            continue
        end = min(total, start + 60, max(start, end))
        valid_cites += 1
        by_file_ranges.setdefault(lf.rel_path, (lf, []))[1].append((max(1, start - 1), min(total, end + 1)))

    if valid_cites == 0 or invalid_cites > valid_cites:
        return None

    per_file_spans: list[list[tuple[LoadedFile, int, int]]] = []
    merged_spans: list[tuple[LoadedFile, int, int]] = []
    for lf, ranges in by_file_ranges.values():
        ranges.sort()
        f_spans: list[tuple[LoadedFile, int, int]] = []
        cur_s, cur_e = ranges[0]
        for s, e in ranges[1:]:
            if s <= cur_e + 2 and (max(cur_e, e) - cur_s) <= 24:
                cur_e = max(cur_e, e)
            else:
                f_spans.append((lf, cur_s, cur_e))
                cur_s, cur_e = s, e
        f_spans.append((lf, cur_s, cur_e))
        per_file_spans.append(f_spans)
        merged_spans.extend(f_spans)

    if partial and (len(merged_spans) < 4 or (invalid_cites * 4) > valid_cites):
        return None

    selected_spans: list[tuple[LoadedFile, int, int]] = []
    idx = 0
    while len(selected_spans) < max_excerpts:
        progressed = False
        for f_spans in per_file_spans:
            if idx < len(f_spans):
                selected_spans.append(f_spans[idx])
                progressed = True
                if len(selected_spans) >= max_excerpts:
                    break
        if not progressed:
            break
        idx += 1

    excerpts: list[str] = []
    for lf, start, end in selected_spans:
        show_end = min(end, start + 17)
        snippet = "\n".join(f"{ln_no}: {ln}" for ln_no, ln in enumerate(lf.lines[start - 1 : show_end], start=start))
        if end > show_end:
            snippet += f"\n... [L{show_end + 1}-L{end} verified on disk]"
        excerpts.append(f"=== {lf.rel_path}#L{start}-L{end} ===\n{snippet}")

    if partial:
        uncovered = [lf.rel_path for lf in files if lf.rel_path not in by_file_ranges]
        unc_tag = f" uncovered={','.join(uncovered)}" if uncovered else ""
        header = (
            f"[apprentice:gpu_partial spans={len(merged_spans)} covered={len(by_file_ranges)}/{len(files)}{unc_tag}]"
            " — grounded sidecar summary; verbatim excerpts below"
        )
    else:
        header = (
            f"[apprentice:gpu_verified spans={len(merged_spans)}]"
            " — grounded sidecar summary; verbatim excerpts below"
        )
    hydrated = f"{header}\n{gpu_answer}\n\n--- Verbatim Grounded Spans ---\n" + "\n\n".join(excerpts)
    return {
        "text": hydrated,
        "summary": gpu_answer,
        "verified_spans": len(merged_spans),
        "invalid_cites": invalid_cites,
        "anchored_pct": 100.0,
    }
