"""0-GPU directory outline & multi-file glob exact extractors.

Extracted from `extractors.py` so single-file AST/JSON/MD/INI/log extraction
stays separate from multi-file tree budgeting and glob hit aggregation.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ._fs_io import rel_posix_label
from ._syntax_patterns import (
    GENERIC_SYM_RE as _GENERIC_SYM_RE,
    INI_SEC_RE as _INI_SEC_RE,
    JSON_TOP_KEY_RE as _JSON_TOP_KEY_RE,
    MD_HDR_RE as _MD_HDR_RE,
    SHELL_FN_RE as _SHELL_FN_RE,
    SHELL_KW_FN_RE as _SHELL_KW_FN_RE,
    is_definition_line as _is_definition_line,
)
from ._text_safety import (
    find_private_key_line_numbers as _pem_secret_line_numbers,
    redact_extended_secrets,
    strip_ansi_and_ctrl,
    strip_bidi_and_invisible,
)
from .extractors import (
    MARKER_QUERY_RE,
    extract_from_text,
    extract_query_terms,
    read_bounded_text,
    scan_markers,
)

MAX_DIR_OUTLINE_WIRE_BYTES = 12_000
MAX_DIR_EXTRACT_WIRE_BYTES = 12_000
_PY_TOP_SYM_RE = re.compile(r"^(?:async\s+def|def|(class))\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
DIR_STRUCTURAL_STOP = frozenset({
    "modules", "directory", "directories", "dir", "dirs", "folder", "folders",
    "tree", "layout", "repo", "repository", "package", "packages", "exports",
    "map", "inventory", "summary", "contents", "top-level", "toplevel", "top",
    "level", "in", "of", "is", "by", "on", "to", "a", "an", "under", "inside",
    "within", "hierarchy", "structure", "files", "entrypoint", "entrypoints",
})
_LINE_NO_PFX_RE = re.compile(r"^(\d+):\s*")


def sanitize_dir_text(text: str, *, keep_newlines: bool = False) -> str:
    """Scrub extended secrets, ANSI escapes, BiDi overrides, control chars, and lone surrogates for dir/glob outputs."""
    if not text:
        return ""
    s = str(text)
    if not (not keep_newlines and s.isascii() and s.isprintable()):
        s = s.encode("utf-8", errors="replace").decode("utf-8")
        s = strip_bidi_and_invisible(strip_ansi_and_ctrl(s, keep_newlines=keep_newlines))
    return redact_extended_secrets(s)


def _sanitize_symbol_list(syms: list[str]) -> list[str]:
    if not syms:
        return []
    one_lines = [s.replace("\r", " ").replace("\n", " ") for s in syms]
    cleaned = sanitize_dir_text("\n".join(one_lines), keep_newlines=True).splitlines()
    return [c.strip() for c in cleaned if c.strip()]


def _fmt_compact_bytes(n_bytes: int) -> str:
    if n_bytes >= 1024:
        kb = n_bytes / 1024.0
        return f"{kb:.0f}KB" if kb >= 10.0 else f"{kb:.1f}KB"
    return f"{n_bytes}B"


def fast_top_symbols(raw: str, lines: list[str], suf: str) -> list[str]:
    """Sub-millisecond top-level public symbol/heading/section extractor for directory outlines."""
    if suf == ".py":
        pub: list[str] = []
        priv: list[str] = []
        for m in _PY_TOP_SYM_RE.finditer(raw):
            name = m.group(2)
            label = f"class {name}" if m.group(1) else name
            if name.startswith("_"):
                priv.append(label)
            else:
                pub.append(label)
        return list(dict.fromkeys(pub)) if pub else list(dict.fromkeys(priv))[:8]

    if suf == ".md":
        hdrs: list[str] = []
        in_fence = False
        for ln in lines:
            if ln.strip().startswith("```"):
                in_fence = not in_fence
            elif not in_fence and (m_h := _MD_HDR_RE.match(ln)):
                if len(m_h.group(1)) <= 2:
                    hdrs.append(m_h.group(2).strip()[:48])
        return hdrs

    if suf == ".json":
        keys: list[str] = []
        seen: set[str] = set()
        for ln in lines[:400]:
            if (m_k := _JSON_TOP_KEY_RE.match(ln)) and m_k.group(1) not in seen:
                seen.add(m_k.group(1))
                keys.append(m_k.group(1))
                if len(keys) >= 16:
                    break
        return keys

    if suf in {".toml", ".ini", ".cfg", ".conf"}:
        secs: list[str] = []
        for ln in lines:
            s = ln.strip()
            if s and not s.startswith(("#", ";")) and (m_i := _INI_SEC_RE.match(s)):
                secs.append(f"[{m_i.group(1).strip()}]")
        return list(dict.fromkeys(secs))

    if suf in {".sh", ".bash", ".zsh"}:
        sh_syms: list[str] = []
        for ln in lines:
            if (m_sh := _SHELL_FN_RE.match(ln)) or (m_sh := _SHELL_KW_FN_RE.match(ln)):
                sh_syms.append(f"{m_sh.group(1)}()")
        return list(dict.fromkeys(sh_syms))

    syms: list[str] = []
    for ln in lines:
        if (m_g := _GENERIC_SYM_RE.match(ln)):
            syms.append(m_g.group(1))
    return list(dict.fromkeys(syms))


_fast_top_symbols = fast_top_symbols


def _format_tree_entry(rel: str, line_cnt: int, raw_bytes: int, syms: list[str], char_cap: int) -> str:
    """Format one compact `<rel> (<L>L, <sz>): sym1, sym2 (+N)` entry within `char_cap`."""
    prefix = f"{rel} ({line_cnt}L, {_fmt_compact_bytes(raw_bytes)})"
    if not syms:
        return sanitize_dir_text(prefix)
    avail = char_cap - len(prefix) - 2
    if avail < 16:
        return sanitize_dir_text(f"{prefix} ({len(syms)} syms)")
    chosen: list[str] = []
    used = 0
    for idx, sym in enumerate(syms):
        rem_after = len(syms) - idx - 1
        tail_reserve = len(f" (+{rem_after})") if rem_after > 0 else 0
        sep = 2 if chosen else 0
        if chosen and (used + sep + len(sym) + tail_reserve) > avail:
            break
        if not chosen and (len(sym) + tail_reserve) > avail:
            chosen.append(sym[: max(8, avail - tail_reserve - 1)] + "…")
            used = len(chosen[0])
            break
        chosen.append(sym)
        used += sep + len(sym)
    omitted = len(syms) - len(chosen)
    sfx = f" (+{omitted})" if omitted > 0 else ""
    return sanitize_dir_text(f"{prefix}: {', '.join(chosen)}{sfx}")


def _allocate_outline_caps(
    raw_entries: list[tuple[str, int, int, list[str]]],
    items_byte_budget: int,
) -> list[str]:
    """Water-filling per-file char budget allocation so short files return unused bytes to symbol-rich files."""
    n_files = len(raw_entries)
    if n_files == 0:
        return []
    full_lines = [_format_tree_entry(rel, lcnt, rb, syms, 640) for rel, lcnt, rb, syms in raw_entries]
    full_lens = [len(json.dumps(s, ensure_ascii=False).encode("utf-8", errors="replace")) + 1 for s in full_lines]
    avail_budget = max(200, items_byte_budget - 2)
    if sum(full_lens) <= avail_budget:
        return full_lines

    locked: list[str | None] = [None] * n_files
    rem_budget = avail_budget
    rem_indices = list(range(n_files))
    for _ in range(4):
        if not rem_indices:
            break
        fair = rem_budget // len(rem_indices)
        next_rem: list[int] = []
        progressed = False
        for idx in rem_indices:
            if full_lens[idx] <= fair:
                locked[idx] = full_lines[idx]
                rem_budget -= full_lens[idx]
                progressed = True
            else:
                next_rem.append(idx)
        rem_indices = next_rem
        if not progressed:
            break

    if rem_indices:
        per_cap = max(56, (rem_budget // len(rem_indices)) - 4)
        for idx in rem_indices:
            rel, lcnt, rb, syms = raw_entries[idx]
            locked[idx] = _format_tree_entry(rel, lcnt, rb, syms, per_cap)
    return [s or "" for s in locked]


def build_directory_outline(
    context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None = None,
    *,
    task: str = "",
    roots: list[str] | None = None,
    truncated_file_count: int = 0,
    walk_capped: bool = False,
    max_wire_bytes: int = MAX_DIR_OUTLINE_WIRE_BYTES,
) -> dict[str, Any]:
    """Fast (<30 ms, 0 GPU) compact tree + top-level symbols bounded strictly under `max_wire_bytes`."""
    raw_entries: list[tuple[str, int, int, list[str]]] = []
    total_raw = 0
    for p, _ in context_items:
        rel = rel_posix_label(p, repo_root)
        try:
            raw, lines, raw_bytes = read_bounded_text(p, rel)
        except (ValueError, OSError):
            continue
        total_raw += raw_bytes
        safe_rel = sanitize_dir_text(rel)
        syms = _sanitize_symbol_list(fast_top_symbols(raw, lines, p.suffix.lower()))
        raw_entries.append((safe_rel, len(lines), raw_bytes, syms))

    q_terms = [
        t.lower() for t in extract_query_terms(task)
        if len(t) >= 3 and t.lower() not in DIR_STRUCTURAL_STOP
    ]
    if q_terms and raw_entries:
        filtered: list[tuple[str, int, int, list[str]]] = []
        for rel, lcnt, rb, syms in raw_entries:
            rel_l = rel.lower()
            if any(t in rel_l for t in q_terms):
                filtered.append((rel, lcnt, rb, syms))
            else:
                m_syms = [s for s in syms if any(t in s.lower() for t in q_terms)]
                if m_syms:
                    filtered.append((rel, lcnt, rb, m_syms))
        if filtered:
            raw_entries = filtered

    items_byte_budget = max(1200, int(max_wire_bytes) - 1100)
    n_files = len(raw_entries)
    formatted_lines = _allocate_outline_caps(raw_entries, items_byte_budget)

    items_out: list[str] = []
    used_bytes = 2
    more_items = 0
    for (rel, lcnt, rb, _syms), line_str in zip(raw_entries, formatted_lines):
        enc_len = len(json.dumps(line_str, ensure_ascii=False).encode("utf-8", errors="replace")) + 1
        if items_out and (used_bytes + enc_len) > items_byte_budget:
            short_str = sanitize_dir_text(f"{rel} ({lcnt}L, {_fmt_compact_bytes(rb)})")
            short_len = len(json.dumps(short_str, ensure_ascii=False).encode("utf-8", errors="replace")) + 1
            if (used_bytes + short_len) <= items_byte_budget:
                items_out.append(short_str)
                used_bytes += short_len
                continue
            more_items += 1
            continue
        items_out.append(line_str)
        used_bytes += enc_len

    root_lbl = ", ".join((roots or [])[:3]) or "expanded files"
    total_matched = n_files + truncated_file_count
    if truncated_file_count > 0 or walk_capped:
        tot_lbl = f"{total_matched}+" if walk_capped else str(total_matched)
        cap_note = ", walk cap reached" if walk_capped else ""
        summary = (
            f"CPU directory outline of {root_lbl} ({len(items_out)}/{tot_lbl} files shown, "
            f"{truncated_file_count} truncated{cap_note} — narrow dir/glob for rest, {total_raw:,}B)."
        )
    else:
        summary = (
            f"CPU directory outline of {root_lbl} ({n_files} files, {total_raw:,}B): "
            f"{len(items_out)} shown."
        )
    return {
        "items": items_out,
        "blocks": [],
        "raw_bytes": total_raw,
        "more": more_items,
        "coverage": "partial" if (truncated_file_count > 0 or more_items > 0 or walk_capped) else "complete",
        "summary": sanitize_dir_text(summary),
    }


def extract_from_expanded_files(
    context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None = None,
    *,
    task: str = "",
    roots: list[str] | None = None,
    truncated_file_count: int = 0,
    walk_capped: bool = False,
    max_wire_bytes: int = MAX_DIR_EXTRACT_WIRE_BYTES,
) -> dict[str, Any]:
    """Fast 0-GPU multi-file glob/dir exact extractor: definitions first + exact line hits, strictly <= `max_wire_bytes`."""
    terms = extract_query_terms(task)
    if not terms:
        tok = (task or "").strip().strip("`'\"()")
        if tok and " " not in tok:
            terms = [tok]
    want_markers = bool(MARKER_QUERY_RE.search(task or ""))
    if not terms and not want_markers:
        return build_directory_outline(
            context_items, repo_root=repo_root, task=task, roots=roots,
            truncated_file_count=truncated_file_count, walk_capped=walk_capped,
            max_wire_bytes=max_wire_bytes,
        )

    term_lows = [t.lower() for t in terms if len(t) >= 2]
    total_raw = 0
    files_scanned = 0
    matched_files: list[dict[str, Any]] = []

    for p, _ in context_items:
        rel = rel_posix_label(p, repo_root)
        try:
            raw, lines, raw_bytes = read_bounded_text(p, rel)
        except (ValueError, OSError):
            continue
        total_raw += raw_bytes
        files_scanned += 1
        raw_low = raw.lower()
        if term_lows and not any(tl in raw_low for tl in term_lows):
            continue

        pem_lines = _pem_secret_line_numbers(lines) if "PRIVATE KEY-----" in raw else set()
        def_lines: list[int] = []
        hit_lines: list[tuple[int, str]] = []
        for idx, ln in enumerate(lines, start=1):
            ln_low = ln.lower()
            matched_t = [t for t, tl in zip(terms, term_lows) if tl in ln_low]
            if not matched_t:
                continue
            hit_lines.append((idx, "[REDACTED:SECRET]" if idx in pem_lines else ln))
            if any(_is_definition_line(ln, t) for t in matched_t):
                def_lines.append(idx)
        if hit_lines:
            matched_files.append({
                "rel": sanitize_dir_text(rel), "raw_rel": rel, "path": p,
                "raw": raw, "lines": lines, "raw_bytes": raw_bytes, "suf": p.suffix.lower(),
                "pem_lines": pem_lines, "def_lines": def_lines, "hit_lines": hit_lines,
            })

    body_budget = max(1400, int(max_wire_bytes) - 1350)
    blocks_out: list[dict[str, Any]] = []
    items_out: list[str] = []
    used_bytes = 0
    any_partial = truncated_file_count > 0
    more_hits = 0
    def_covered_lines: dict[str, set[int]] = {}

    def _json_bytes(obj: Any) -> int:
        return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8", errors="replace"))

    def_files = [mf for mf in matched_files if mf["def_lines"]]
    def_budget = int(body_budget * (0.75 if len(matched_files) == 1 else 0.45))
    per_def_cap = max(360, min(1400, def_budget // max(1, len(def_files)))) if def_files else 0

    for mf in def_files:
        if used_bytes >= def_budget:
            break
        rel, pem_lines = mf["rel"], mf["pem_lines"]
        ex = extract_from_text(
            mf["raw"], mf["lines"], mf["raw_bytes"], mf["raw_rel"], mf["suf"],
            task=task, max_chars=per_def_cap,
        )
        for blk in (ex.get("blocks") or []):
            raw_blk_lines = str(blk.get("text") or "").splitlines()
            clean_blk_lines: list[str] = []
            for bln in raw_blk_lines:
                m_ln = _LINE_NO_PFX_RE.match(bln)
                if m_ln and int(m_ln.group(1)) in pem_lines:
                    clean_blk_lines.append(f"{m_ln.group(1)}: [REDACTED:SECRET]")
                else:
                    clean_blk_lines.append(sanitize_dir_text(bln))
            txt = "\n".join(clean_blk_lines)
            if len(txt) > per_def_cap:
                cut_lines: list[str] = []
                acc = 0
                for ln in clean_blk_lines:
                    if cut_lines and acc + len(ln) + 1 > per_def_cap - 48:
                        break
                    cut_lines.append(ln)
                    acc += len(ln) + 1
                txt = "\n".join(cut_lines) + "\n... [truncated for wire cap]"
                any_partial = True
            cand_blk = {**blk, "file": rel, "name": sanitize_dir_text(str(blk.get("name") or "")), "text": txt}
            b_sz = _json_bytes(cand_blk) + 2
            if blocks_out and (used_bytes + b_sz) > def_budget:
                any_partial = True
                break
            blocks_out.append(cand_blk)
            used_bytes += b_sz
            cov = def_covered_lines.setdefault(rel, set())
            for ln in txt.splitlines():
                if (m_ln := _LINE_NO_PFX_RE.match(ln)):
                    cov.add(int(m_ln.group(1)))

    rem_budget = max(0, body_budget - used_bytes)
    n_mf = len(matched_files)
    per_file_hit_budget = max(180, rem_budget // max(1, n_mf)) if n_mf else 0
    tag_name = sanitize_dir_text(",".join(terms[:3])[:48] or "matches")

    for mf in matched_files:
        rel = mf["rel"]
        covered = def_covered_lines.get(rel, set())
        remaining_hits = [(ln_no, ln) for ln_no, ln in mf["hit_lines"] if ln_no not in covered]
        if not remaining_hits:
            first_ln, first_txt = mf["hit_lines"][0]
            anc = sanitize_dir_text(f"{rel}#L{first_ln}: {sanitize_dir_text(first_txt.strip())[:100]}")
            a_sz = _json_bytes(anc) + 2
            if (used_bytes + a_sz) <= body_budget:
                items_out.append(anc)
                used_bytes += a_sz
            continue

        chosen_lines: list[tuple[int, str]] = []
        blk_chars = 0
        max_hits_per_file = 8 if n_mf > 4 else 16
        file_char_cap = min(per_file_hit_budget, max(160, body_budget - used_bytes - 96))
        for ln_no, ln in remaining_hits:
            formatted = f"{ln_no}: {sanitize_dir_text(ln.rstrip())[:160]}"
            if chosen_lines and (len(chosen_lines) >= max_hits_per_file or (blk_chars + len(formatted) + 1) > file_char_cap):
                break
            chosen_lines.append((ln_no, formatted))
            blk_chars += len(formatted) + 1

        omitted = len(remaining_hits) - len(chosen_lines)
        if omitted > 0:
            any_partial = True
            more_hits += omitted
        blk_txt = "\n".join(ft for _, ft in chosen_lines)
        if omitted > 0:
            blk_txt += f"\n... (+{omitted} more hit(s) in {rel})"
        cand_blk = {
            "file": rel,
            "kind": "matched_lines",
            "name": tag_name,
            "lines": f"L{chosen_lines[0][0]}-L{chosen_lines[-1][0]}",
            "text": blk_txt,
        }
        b_sz = _json_bytes(cand_blk) + 2
        if blocks_out and (used_bytes + b_sz) > body_budget:
            first_rem = sanitize_dir_text(remaining_hits[0][1].strip())
            anc = sanitize_dir_text(
                f"{rel}#L{remaining_hits[0][0]} (+{len(remaining_hits) - 1} hits): {first_rem[:90]}"
                if len(remaining_hits) > 1
                else f"{rel}#L{remaining_hits[0][0]}: {first_rem[:100]}"
            )
            a_sz = _json_bytes(anc) + 2
            if (used_bytes + a_sz) <= body_budget:
                items_out.append(anc)
                used_bytes += a_sz
            any_partial = True
            more_hits += len(remaining_hits)
            continue
        blocks_out.append(cand_blk)
        used_bytes += b_sz
        anc = sanitize_dir_text(f"{rel}#L{chosen_lines[0][0]} ({len(mf['hit_lines'])} hit(s))")
        a_sz = _json_bytes(anc) + 2
        if (used_bytes + a_sz) <= body_budget:
            items_out.append(anc)
            used_bytes += a_sz

    raw_markers = (
        scan_markers(context_items, repo_root=repo_root, task=task, max_chars=max(0, min(1400, body_budget - used_bytes)))
        if want_markers and (body_budget - used_bytes) >= 160
        else []
    )
    markers = [sanitize_dir_text(m) for m in raw_markers]
    root_lbl = ", ".join((roots or [])[:3]) or "expanded files"
    total_matched = files_scanned + truncated_file_count
    if truncated_file_count > 0 or walk_capped:
        tot_lbl = f"{total_matched}+" if walk_capped else str(total_matched)
        trunc_clause = f"/{tot_lbl} files scanned, {truncated_file_count} truncated — narrow dir/glob for rest"
    else:
        trunc_clause = " files scanned"
    summary = (
        f"CPU glob extract of {root_lbl} ({files_scanned}{trunc_clause}, {total_raw:,}B): "
        f"{len(matched_files)} file(s) matched, {len(blocks_out)} verbatim block(s)."
    )
    return {
        "items": items_out,
        "blocks": blocks_out,
        "markers": markers,
        "raw_bytes": total_raw,
        "more": more_hits,
        "coverage": "partial" if (any_partial or walk_capped) else "complete",
        "summary": sanitize_dir_text(summary),
    }
