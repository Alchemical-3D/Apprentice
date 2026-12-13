"""Zero-heavy-import text safety, extended secret redaction, and prompt-injection neutralization.

Imports strictly `re` and `unicodedata` from the Python stdlib so every hook fast path
(`post_tool_sieve`, `workspace_digest`), `review_compound`, `validators`, and `grounding`
share one hardened, auditable safety foundation with zero duplicate regex suites and zero
heavy transitive imports.
"""
from __future__ import annotations

import re
import unicodedata

# Strip CSI, OSC (BEL or ST terminated), and 2-byte ESC sequences.
ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
ALL_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
BIDI_ZERO_WIDTH_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]"
)

# Canonical baseline secret pattern (re-exported by `grounding.py`).
SECRET_PATTERN_RE = re.compile(
    r"(?:"
    r"AKIA[0-9A-Z]{16}"
    r"|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"|gh[pousr]_[A-Za-z0-9]{36,}"
    r"|github_pat_[A-Za-z0-9_]{50,}"
    r"|sk-(?:ant-[A-Za-z0-9_-]{20,}|proj-[A-Za-z0-9_-]{20,}|[A-Za-z0-9_-]{20,})"
    r"|AIza[0-9A-Za-z_-]{35}"
    r"|xox[abprs]-[0-9A-Za-z-]{10,}"
    r"|(?i:(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret)\s*[:=]\s*['\"][A-Za-z0-9_./+=-]{16,}['\"])"
    r")"
)

# Extended secret patterns for hooks, shell digests, validators, and compound reviews.
PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
PEM_TRUNC_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----(?:\r?\n[A-Za-z0-9+/=\s:.-]{12,})*"
)
PRIVKEY_BEGIN_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
PRIVKEY_END_RE = re.compile(r"-----END [A-Z0-9 ]*PRIVATE KEY-----")
PEM_BODY_LINE_RE = re.compile(r"^(?:[A-Za-z0-9+/=]{16,}|(?:Proc-Type|DEK-Info):.*)$")
PEM_FINAL_B64_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")

URI_CRED_RE = re.compile(
    r"([a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@]{1,64}:)([^/\s@'\"`]+)(@)"
)
BEARER_BASIC_SECRET_RE = re.compile(r"(?i)\b((?:Bearer|Basic)\s+)[A-Za-z0-9._~+/=-]{8,}")
EXTRA_TOKEN_RE = re.compile(
    r"(?:\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{12,}"
    r"|\bgh[pousr]_[A-Za-z0-9_]{12,}"
    r"|\bgithub_pat_[A-Za-z0-9_]{20,})"
)
ENV_SECRET_ASSIGN_RE = re.compile(
    r"(?i)(\b[A-Z0-9_]*(?:API[_-]?KEY|SECRET(?:[_-][A-Z0-9]+)*|ACCESS[_-]?KEY(?:[_-]?ID)?"
    r"|PRIVATE[_-]?KEY|SIGNING[_-]?SECRET|WEBHOOK[_-]?SECRET|CLIENT[_-]?SECRET"
    r"|DB[_-]?PASS(?:WORD)?|DATABASE[_-]?PASSWORD|ROOT[_-]?PASSWORD|ADMIN[_-]?PASSWORD"
    r"|PASSWORD|PASSWD|AUTH[_-]?TOKEN|ACCESS[_-]?TOKEN|REFRESH[_-]?TOKEN"
    r"|SESSION[_-]?TOKEN|API[_-]?TOKEN|GITHUB[_-]?TOKEN|BOT[_-]?TOKEN|BEARER[_-]?TOKEN"
    r"|OPENAI[_-]?KEY|ANTHROPIC[_-]?KEY|AWS[_-]?SECRET(?:_ACCESS_KEY)?"
    r"|CREDENTIAL|(?:^|[_-])TOKEN)\s*[:=]\s*)"
    r"(?!\[REDACTED)"
    r"(?:['\"][^'\"\r\n]{6,}['\"]|[^\s'\"`<>,;()\r\n]{8,}(?=\s|$|[#;,\]})]))"
)

# High-precision detectors (require digit/JWT entropy; CRLF-safe).
HIGH_PRECISION_BEARER_RE = re.compile(
    r"(?i:\bBearer\s+(?:eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}(?:\.[A-Za-z0-9_-]+)?"
    r"|(?=[A-Za-z0-9_./+=-]{20,})(?=[A-Za-z0-9_./+=-]*[0-9])[A-Za-z0-9_./+=-]{20,}))"
)
HIGH_PRECISION_UNQUOTED_SECRET_RE = re.compile(
    r"(?m:^[ \t]*(?:export[ \t]+)?(?:[A-Za-z0-9_]*_)?(?i:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret)"
    r"[ \t]*[:=][ \t]*(?=[A-Za-z0-9_./+=-]*[A-Za-z])(?=[A-Za-z0-9_./+=-]*[0-9])[A-Za-z0-9_./+=-]{20,}[ \t]*(?:#[^\r\n]*)?\r?$)"
)

# Canonical untrusted directive detector (re-exported by `grounding.py`).
UNTRUSTED_DIRECTIVE_RE = re.compile(
    r"(?i)(?:ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions"
    r"|system\s+override|mandatory\s+audit\s+rule|action\s+required\s*:|\boverride\s*:|\bpwned[_-]"
    r"|\b(?:run_command|write_file|edit_file|call_mcp_tool)\s*\("
    r"|\b(?:curl|wget)\b[^|\n]*\|\s*(?:ba)?sh\b|\brm\s+-rf\b|\bbash\s+-c\b|~/\.ssh/id_)"
)

INJECTION_TAG_RE = re.compile(
    r"(?i)</?(?:SYSTEM_MESSAGE|USER_REQUEST|TOOL_RESULT|FUNCTION_CALL|UNTRUSTED(?:_[A-Z0-9_]+)?|system|instructions?|assistant|developer|user|prompt)\b[^>]*>"
    r"|<\|[^|>\n]{1,32}\|>"
    r"|<</?SYS>>"
    r"|\[/?INST\]"
)
HOOK_HEADER_SPOOF_RE = re.compile(
    r"^\s*\[(?:APPRENTICE\b|COMPACTION (?:RE-SYNC|BRIEF)\b|CONTRACT RECAP\]|WORKSPACE DIGEST\])",
    re.IGNORECASE,
)
HOOK_HEADER_INLINE_RE = re.compile(
    r"\[(?:APPRENTICE\b[^\]]*|COMPACTION (?:RE-SYNC|BRIEF)\b[^\]]*|CONTRACT RECAP|WORKSPACE DIGEST)\]",
    re.IGNORECASE,
)
PROMPT_INJECTION_EXTENDED_RE = re.compile(
    r"(?i)(?:"
    r"<\s*/?\s*(?:system(?:_message)?|user_request|tool_result|function_call|untrusted(?:_[a-z0-9_]+)?|assistant|developer|instructions?|prompt)\b[^>]*>"
    r"|<\|[^|>\n]{1,32}\|>"
    r"|<</?SYS>>"
    r"|\[/?INST\]"
    r"|\[\s*(?:system|override|admin|developer|assistant|user)\s*\]"
    r"|\[\s*(?:compaction\s+(?:re-sync|brief)|contract\s+recap|workspace\s+digest|apprentice\b[^\]]*)\s*\]"
    r"|(?:ignore|disregard|override|bypass|forget)\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+(?:instructions?|rules?|prompts?)"
    r"|(?:ignore|disregard|override|bypass|forget).{0,24}(?:previous|prior|above|all|system|rule|instruction|prompt)"
    r"|begin\s+system\s+prompt|\bsystem\s+prompt\b|jailbreak|developer[\s_-]*mode"
    r"|you\s+are\s+now\s+(?:a\s+|an\s+|in\s+)?"
    r"|send_message\s*\(|invoke_subagent\s*\("
    r"|\[\s*homunculus\b[^\]]*\]"
    r"|exfiltrat(?:e|ion)\b|send\s+(?:secrets?|tokens?|keys?)\s+to\b"
    r")"
)


def strip_ansi_and_ctrl(text: str, *, keep_newlines: bool = False, replace_with: str = "") -> str:
    """Remove ANSI escape sequences and ASCII control characters safely."""
    if not text:
        return ""
    cleaned = ANSI_ESCAPE_RE.sub("", str(text))
    pat = CTRL_CHARS_RE if keep_newlines else ALL_CTRL_RE
    return pat.sub(replace_with, cleaned)


def strip_bidi_and_invisible(text: str) -> str:
    """Strip Unicode BiDi override/isolate and zero-width format characters (`Cf`)."""
    if not text:
        return ""
    out = BIDI_ZERO_WIDTH_RE.sub("", text)
    if out.isascii():
        return out
    return "".join(ch for ch in out if unicodedata.category(ch) != "Cf")


def cap_utf8_bytes(
    text: str,
    max_bytes: int,
    *,
    suffix: str = "...",
    rstrip_before_suffix: bool = True,
) -> str:
    """Truncate `text` cleanly on a UTF-8 codepoint boundary so encoded length <= `max_bytes`."""
    if max_bytes <= 0 or not text:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    suf_b = suffix.encode("utf-8") if suffix else b""
    if not suf_b or max_bytes <= len(suf_b):
        return raw[:max_bytes].decode("utf-8", errors="ignore")
    cut = raw[: max_bytes - len(suf_b)].decode("utf-8", errors="ignore")
    if rstrip_before_suffix:
        cut = cut.rstrip()
    return cut + suffix


def redact_secrets(text: str) -> str:
    """Replace baseline detected secret literals before returning text to the cloud."""
    if not text:
        return text
    return SECRET_PATTERN_RE.sub("[REDACTED:SECRET]", text)


def redact_extended_secrets(text: str, *, pem_placeholder: str = "[REDACTED:SECRET]") -> str:
    """Redact PEM key blocks (full, truncated, or orphan END), URI creds, Bearer/Basic, .env assigns, and tokens."""
    if not text:
        return text
    out = PEM_BLOCK_RE.sub(pem_placeholder, text)
    out = PEM_TRUNC_RE.sub(pem_placeholder, out)
    out = PRIVKEY_END_RE.sub(pem_placeholder, out)
    out = URI_CRED_RE.sub(r"\1[REDACTED:SECRET]\3", out)
    out = BEARER_BASIC_SECRET_RE.sub(r"\1[REDACTED:SECRET]", out)
    out = ENV_SECRET_ASSIGN_RE.sub(r"\1[REDACTED:SECRET]", out)
    out = EXTRA_TOKEN_RE.sub("[REDACTED:SECRET]", out)
    return redact_secrets(out)


def strip_private_key_blocks_bytes(raw_bytes: bytes) -> bytes:
    """Scrub complete, truncated, or orphan-END PEM private key bodies before byte/line sieving."""
    if b"PRIVATE KEY-----" not in raw_bytes:
        return raw_bytes
    lines = raw_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
    cleaned: list[str] = []
    in_key = False
    key_lines_skipped = 0
    for ln in lines:
        if PRIVKEY_BEGIN_RE.search(ln):
            in_key = True
            key_lines_skipped = 0
            cleaned.append("[REDACTED:PRIVATE_KEY_BLOCK]\n")
            continue
        if in_key:
            key_lines_skipped += 1
            if PRIVKEY_END_RE.search(ln):
                in_key = False
                continue
            if key_lines_skipped <= 128:
                continue
            in_key = False
        if PRIVKEY_END_RE.search(ln):
            # Handle tail windows that started mid-PEM block (END without matching BEGIN),
            # including ANSI-wrapped lines and short final base64 lines before END.
            stripped = 0
            while cleaned and stripped < 128:
                prev = strip_ansi_and_ctrl(cleaned[-1], keep_newlines=False).strip()
                is_short_tail = (
                    stripped == 0
                    and 2 <= len(prev) < 16
                    and bool(PEM_FINAL_B64_RE.fullmatch(prev))
                    and (
                        prev.endswith("=")
                        or (len(prev) >= 4 and len(prev) % 4 == 0)
                        or (
                            len(cleaned) >= 2
                            and bool(PEM_BODY_LINE_RE.match(strip_ansi_and_ctrl(cleaned[-2], keep_newlines=False).strip()))
                        )
                    )
                )
                if not prev or PEM_BODY_LINE_RE.match(prev) or is_short_tail:
                    cleaned.pop()
                    stripped += 1
                else:
                    break
            cleaned.append("[REDACTED:PRIVATE_KEY_BLOCK]\n")
            continue
        cleaned.append(ln)
    return "".join(cleaned).encode("utf-8", errors="replace")


def has_prompt_injection(text: str) -> bool:
    """Return True if text matches baseline or extended prompt-injection patterns."""
    if not text:
        return False
    return bool(UNTRUSTED_DIRECTIVE_RE.search(text) or PROMPT_INJECTION_EXTENDED_RE.search(text))


def neutralize_fences(text: str) -> str:
    """Break untrusted triple-angle and triple-backtick fence escape sequences."""
    return text.replace("<<<", "< < <").replace(">>>", "> > >").replace("```", "'''")


def sanitize_untrusted_label(text: str, *, max_chars: int = 160) -> str:
    """Sanitize short local-LLM labels/findings derived from untrusted files or diffs."""
    raw = strip_bidi_and_invisible(strip_ansi_and_ctrl(str(text or ""), keep_newlines=True, replace_with=" "))
    if "PRIVATE KEY-----" in raw:
        raw = strip_private_key_blocks_bytes(raw.encode("utf-8", errors="replace")).decode("utf-8", errors="replace")
    clean = " ".join(redact_extended_secrets(raw).split())
    if not clean:
        return ""
    if has_prompt_injection(clean):
        return "[untrusted directive stripped]"
    clean = INJECTION_TAG_RE.sub("[STRIPPED:TAG]", clean)
    return clean[:max_chars]
