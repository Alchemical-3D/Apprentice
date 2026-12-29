"""Universal payload signal classifier and live host-speed GPU breakeven model."""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from urllib.parse import urlparse

_TEMPLATE_HEX_RE = re.compile(r"\b(?:0x[0-9a-fA-F]+|[0-9a-fA-F]{8,})\b")
_TEMPLATE_NUM_RE = re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?")
_TEMPLATE_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_TEMPLATE_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b")
_SIGNAL_LINE_RE = re.compile(
    r"(?i)\b(error|fail(?:ed|ure)?|fatal|critical|exception|traceback|assert(?:ion)?|panic|denied|timeout|warn(?:ing)?|exit\s+code|returncode)\b|^\s*(?:@@|\+\+\+|---|\s*File\s+\")"
)
_LINE_NUM_PREFIX_RE = re.compile(r"^\s*\d+\s*[:|\t-]\s*")
_CODE_LINE_RE = re.compile(
    r"^\s*(?:(?:async\s+)?def\s+\w+\s*\(|class\s+\w+[\s(:]|(?:from\s+\S+\s+)?import\s+\S+|"
    r"return(?:\s|$)|(?:elif|if|for|while|with|try|except|finally)\b.*:|"
    r"(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+\w+|"
    r"(?:export\s+)?(?:const|let|var|interface|type|enum)\s+\w+|"
    r"(?:pub\s+)?(?:fn|struct|impl|trait|mod)\s+\w+|func\s+(?:\([^)]*\)\s*)?\w+\s*\(|"
    r"(?:static\s+|inline\s+|const\s+|public\s+|private\s+)?(?:void|int|char|bool|float|double|size_t|uint\d+_t|int\d+_t)\s+\*?\w+\s*\(|"
    r"#include\s+[<\"])|^\s*(?:diff --git |@@ -\d+|self\.\w+\s*=)"
)
_LOG_PREFIX_RE = re.compile(
    r"(?i)^\s*(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}|\[?(?:INFO|DEBUG|TRACE|WARN|WARNING|ERROR|PASS|OK|FAIL)\b)"
)
_DIFF_HEADER_RE = re.compile(r"(?m)^(?:diff --git |@@ -\d+,\d+ \+\d+,\d+ @@)")
_TEST_PASS_LINE_RE = re.compile(
    r"(?:\.\.\.\s+ok|PASSED(?:\s+\[\s*\d+%\])?)\s*$|^---\s+PASS:|^\s*✓\s+"
)
_JSON_KV_RE = re.compile(r'^\s+"[A-Za-z0-9_.-]+"\s*:')
DEP_PATH_RE = re.compile(
    r"(?:^|[\s'\"(=:])(?:\.?[/\\])?(?:[^\s:]+[/\\])?(?:\.venv|venv|node_modules|site-packages|__pycache__|\.pytest_cache|\.mypy_cache|\.tox|\.ruff_cache)(?:[/\\]|$)"
)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})
_DOC_EXTS = frozenset({".md", ".rst", ".adoc"})
_CODE_EXTS = frozenset(
    {
        ".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
        ".go", ".rs", ".java", ".kt", ".c", ".cc", ".cpp", ".h", ".hpp",
        ".cs", ".rb", ".php", ".swift", ".scala", ".sh", ".bash", ".zsh",
        ".sql", ".json", ".toml", ".yaml", ".yml", ".cfg", ".ini", ".conf", ".xml", ".html", ".css", ".scss",
    }
)


@dataclass(frozen=True)
class PayloadSignals:
    raw_bytes: int
    line_count: int
    est_tokens: int
    template_redundancy: float
    zlib_ratio: float
    redundancy_score: float
    signal_line_ratio: float
    is_prose_dense: bool
    is_log_like: bool
    is_code_like: bool = False
    is_noise_stream: bool = False


@dataclass
class HostProfile:
    primary_is_local: bool = True
    primary_prefill_tps: float = 1800.0
    primary_gen_tps: float = 42.0
    primary_turn_overhead_s: float = 1.6
    sidecar_prefill_tps: float = 4500.0
    sidecar_gen_tps: float = 95.0
    sidecar_overhead_s: float = 0.25
    observations: int = 0

    def configure_transport(self, base_url: str | None) -> None:
        if not base_url:
            return
        host = (urlparse(base_url).hostname or "").lower()
        is_local = host in _LOOPBACK_HOSTS
        if self.observations == 0 and is_local != self.primary_is_local:
            self.primary_is_local = is_local
            if not is_local:
                self.primary_prefill_tps = 18000.0
                self.primary_gen_tps = 140.0
                self.primary_turn_overhead_s = 0.7

    def record_primary_turn(self, *, output_tokens: int, elapsed_s: float, input_tokens: int = 0) -> None:
        if elapsed_s <= 0.05 or output_tokens <= 0:
            return
        gen_tps = max(5.0, min(600.0, output_tokens / elapsed_s))
        alpha = 0.35 if self.observations > 0 else 1.0
        self.primary_gen_tps = (1.0 - alpha) * self.primary_gen_tps + alpha * gen_tps
        if input_tokens > 400 and elapsed_s > 0.1:
            est_prefill = max(400.0, min(80000.0, (input_tokens / elapsed_s) * 2.5))
            self.primary_prefill_tps = (1.0 - alpha) * self.primary_prefill_tps + alpha * est_prefill
        self.observations += 1

    def record_sidecar_call(self, *, input_tokens: int, output_tokens: int, elapsed_s: float) -> None:
        if elapsed_s <= 0.02 or output_tokens <= 0:
            return
        eff_gen = max(10.0, min(600.0, output_tokens / elapsed_s))
        self.sidecar_gen_tps = 0.65 * self.sidecar_gen_tps + 0.35 * eff_gen
        if input_tokens > 300:
            est_pre = max(500.0, min(60000.0, (input_tokens / elapsed_s) * 2.0))
            self.sidecar_prefill_tps = 0.65 * self.sidecar_prefill_tps + 0.35 * est_pre


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def normalize_template(line: str) -> str:
    s = _TEMPLATE_TS_RE.sub("<TS>", line.strip())
    s = _TEMPLATE_UUID_RE.sub("<UUID>", s)
    s = _TEMPLATE_HEX_RE.sub("<HEX>", s)
    s = _TEMPLATE_NUM_RE.sub("<N>", s)
    return re.sub(r"\s+", " ", s)


def analyze_payload(text: str, *, ext: str = "") -> PayloadSignals:
    raw = text.encode("utf-8", errors="replace")
    raw_bytes = len(raw)
    lines = text.splitlines()
    line_count = len(lines)
    est_tok = estimate_tokens(text)
    if line_count == 0 or raw_bytes == 0:
        return PayloadSignals(0, 0, 0, 0.0, 0.0, 0.0, 0.0, False, False)

    sample_lines = lines if line_count <= 400 else (lines[:200] + lines[-200:])
    non_empty = [ln for ln in sample_lines if ln.strip()]
    if non_empty:
        templates = {normalize_template(ln) for ln in non_empty}
        tpl_red = max(0.0, 1.0 - (len(templates) / len(non_empty)))
        sig_hits = sum(1 for ln in non_empty if _SIGNAL_LINE_RE.search(ln))
        sig_ratio = sig_hits / len(non_empty)
        avg_len = sum(len(ln) for ln in non_empty) / len(non_empty)
    else:
        tpl_red, sig_ratio, avg_len = 1.0, 0.0, 0.0

    probe = raw if raw_bytes <= 65536 else (raw[:32768] + raw[-32768:])
    z_ratio = max(0.0, 1.0 - (len(zlib.compress(probe, level=1)) / max(1, len(probe))))
    red_score = round(0.62 * tpl_red + 0.38 * z_ratio, 4)

    low_ext = ext.lower()
    is_doc = low_ext in _DOC_EXTS
    is_code = low_ext in _CODE_EXTS
    log_ratio = 0.0
    if not is_code and not is_doc and non_empty:
        log_hits = sum(1 for ln in non_empty if _LOG_PREFIX_RE.search(ln))
        log_ratio = log_hits / len(non_empty)
        stripped = text.strip()
        if _DIFF_HEADER_RE.search(text[:4096]) and log_ratio < 0.15:
            is_code = True
        elif len(non_empty) >= 12 and log_ratio < 0.15:
            code_hits = sum(1 for ln in non_empty if _CODE_LINE_RE.search(_LINE_NUM_PREFIX_RE.sub("", ln)))
            json_obj = stripped.startswith(("{", "[")) and stripped.endswith(("}", "]")) and (sum(1 for ln in non_empty if _JSON_KV_RE.match(ln)) / len(non_empty)) >= 0.30
            if (code_hits / len(non_empty)) >= 0.14 or json_obj:
                is_code = True
    if is_doc:
        is_prose_dense = sig_ratio < 0.20
    else:
        prose_txt = low_ext == ".txt" and tpl_red < 0.25
        is_prose_dense = (prose_txt or (not is_code and avg_len >= 68 and tpl_red < 0.18)) and tpl_red < 0.25 and sig_ratio < 0.15
    noise_hits = 0 if (is_code or is_doc) else sum(
        1 for ln in non_empty
        if _TEST_PASS_LINE_RE.search(ln) or (not ln.lstrip().startswith(('"', "{", "[")) and DEP_PATH_RE.search(ln))
    )
    log_by_stats = line_count >= 35 and (tpl_red >= 0.38 or (red_score >= 0.56 and sig_ratio >= 0.02))
    is_noise_stream = not is_code and not is_doc and noise_hits >= 10 and log_ratio < 0.15
    is_log_like = not is_code and not is_doc and (is_noise_stream or log_by_stats)
    return PayloadSignals(
        raw_bytes=raw_bytes,
        line_count=line_count,
        est_tokens=est_tok,
        template_redundancy=round(tpl_red, 4),
        zlib_ratio=round(z_ratio, 4),
        redundancy_score=red_score,
        signal_line_ratio=round(sig_ratio, 4),
        is_prose_dense=is_prose_dense,
        is_log_like=is_log_like,
        is_code_like=is_code,
        is_noise_stream=is_noise_stream,
    )


def evaluate_gpu_breakeven(
    *,
    raw_tokens: int,
    target_out_tokens: int,
    file_count: int,
    has_question: bool,
    has_diff: bool,
    host: HostProfile,
) -> tuple[bool, str]:
    """Decide from live host-speed economics whether local GPU earns its latency."""
    if not has_question:
        return False, "no_question"
    min_tokens = 3200 if host.primary_is_local else 4500
    if raw_tokens < min_tokens:
        return False, f"below_gpu_floor({raw_tokens}<{min_tokens})"

    out_tok = max(160, min(1400, target_out_tokens))
    saved_in_tok = max(0, raw_tokens - out_tok)
    min_saved = 1800 if host.primary_is_local else 2800
    if saved_in_tok < min_saved or saved_in_tok < int(raw_tokens * 0.35):
        return False, f"low_token_savings({saved_in_tok}<{min_saved})"

    est_gpu_s = (
        host.sidecar_overhead_s
        + (raw_tokens / max(200.0, host.sidecar_prefill_tps))
        + (out_tok / max(10.0, host.sidecar_gen_tps))
    )
    avoided_turns = max(1, min(3, file_count - 1)) if (file_count >= 2 or has_diff) else 0
    saved_out_tok = (220 if (file_count >= 3 or has_diff) else 140) + (140 * avoided_turns)
    est_primary_saved_s = (
        (saved_in_tok / max(200.0, host.primary_prefill_tps))
        + (saved_out_tok / max(10.0, host.primary_gen_tps))
        + (avoided_turns * host.primary_turn_overhead_s)
    )
    # Efficiency > Speed: take strong quota savings unless local sidecar is genuinely stalling
    max_gpu_s = max(22.0, 1.5 * est_primary_saved_s) if host.primary_is_local else max(24.0, 2.0 * est_primary_saved_s)
    win = est_gpu_s <= max_gpu_s
    reason = f"gpu={est_gpu_s:.2f}s_cap={max_gpu_s:.1f}s_save={saved_in_tok}t(local={host.primary_is_local},files={file_count})"
    return win, reason
