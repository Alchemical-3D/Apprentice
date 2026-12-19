"""Stateless Arch-C read prefilter, constant-hoisting, repack, and bounded outline-anchor pipeline."""
from __future__ import annotations

import json, math, re
from pathlib import Path
from typing import Any

from ._fs_io import rel_posix_label as _rel_label
from ._syntax_patterns import is_definition_line as _is_definition_line
from ._text_safety import redact_secrets
from .backends import tier_effective_slots
from .capabilities import get_tier_profile
from .extractors import AST_OUTLINE_SUFFIXES, MAX_FILE_READ_BYTES, build_code_outline
from .grounding import (
    RECALL_CALLSITE_RE as _RECALL_CALLSITE_RE,
    INLINE_SOFT_TARGET_BYTES,
    WIRE_ENVELOPE_CAP_BYTES,
    extract_recall_terms as _extract_recall_terms,
    term_pattern as _term_pattern,
)
from .chunking import (
    ContextChunk,
    estimate_tokens,
    pack_section_chunks as _pack_section_chunks,
    section_fit_bpt as _section_fit_bpt,
    stable_fit_bpt,
)
from .git_diff import format_diff_with_real_lines
from .planner import compute_effective_chunk_cap, format_line_numbered_block

_ALL_CAPS_REF_RE = re.compile(r"\b([A-Z][A-Z0-9_]{3,})\b")
_ALL_CAPS_DEF_RE = re.compile(r"^\s*\d+:\s*([A-Z][A-Z0-9_]{3,})\s*(?::[^=]+)?=(?!=)")
_STRAY_UNIT_RE = re.compile(r"^\d+(?:\.\d+)?[a-zA-Z]{1,3}$")
_COMPOUND_CLAUSE_RE = re.compile(r"\b(?:and|or)\b", re.IGNORECASE)
_LINE_NUM_PFX_RE = re.compile(r"^\s*\d+:\s?")
_MULTI_PART_SPLIT_RE = re.compile(r"(?:^|\n|\s+)(?:\d+[.)]|[-*])\s+")
_CONCEPT_CLAUSE_RE = re.compile(r"(?:;|\b(?:and|also)\s+(?=(?:explain|describe|how|why|whether|confirm)\b))", re.IGNORECASE)
_BROAD_SCOPE_RE = re.compile(r"\b(?:(?:every|all)\s+(?:related|other|associated)|related\s+(?:constants?|helpers?|functions?|methods?|paths?|logic)|involved\s+in)\b", re.IGNORECASE)
_SLICE_LINE_RE = re.compile(r"#L(\d+)-L?(\d+)$")
_ANCHOR_LINE_RE = re.compile(r"^L(\d+)")


def is_stray_unit_prose_query(task: str, terms: list[str]) -> bool:
    """Return True only when a >=10-word prose bag matched a single numeric-unit token (e.g. '3mm'; never acronyms like 'CAD')."""
    return len(terms) == 1 and len((task or "").split()) >= 10 and bool(_STRAY_UNIT_RE.match(terms[0]))


_is_stray_unit_prose_query = is_stray_unit_prose_query


def _chunk_required_targets(task: str, chunk_text: str, file_labels: list[str]) -> list[str]:
    """Return explicit technical literals from `task` that literally appear in `chunk_text` (<0.2 ms)."""
    terms = _extract_recall_terms(task, exclude_files=set(file_labels))
    return [t for t in terms if _term_pattern(t).search(chunk_text)][:10]


def build_chunk_target_hint(task: str, chunk_text: str, file_labels: list[str]) -> str:
    """Build non-exclusive chunk target hint while suppressing single stray numeric units on multi-topic prose queries."""
    req_t = _chunk_required_targets(task, chunk_text, file_labels)
    if not req_t or _is_stray_unit_prose_query(task, req_t):
        if len((task or "").split()) >= 12 and _COMPOUND_CLAUSE_RE.search(task or ""):
            return (
                "\nCover EVERY distinct clause, condition, or mechanism in Task present in this chunk "
                "(do not stop after the first match; include both gate logic and lookup tables)."
            )
        return ""
    return f"\nCover ALL topics/questions in Task present in this chunk (including: {', '.join(req_t)})."


def _has_untargeted_subtask(task: str, exclude_files: set[str]) -> bool:
    """Return True when a multi-part, broad-scope, or compound conceptual prompt has a substantial part lacking recall terms."""
    t = task or ""
    if _BROAD_SCOPE_RE.search(t):
        return True
    parts = [seg.strip() for seg in _MULTI_PART_SPLIT_RE.split(t) if seg.strip()]
    if len(parts) >= 2:
        return any(len(seg) >= 8 and not _extract_recall_terms(seg, exclude_files=exclude_files) for seg in parts)
    clauses = [seg.strip() for seg in _CONCEPT_CLAUSE_RE.split(t) if seg.strip()]
    return len(clauses) >= 2 and any(len(seg) >= 36 and not _extract_recall_terms(seg, exclude_files=exclude_files) for seg in clauses[1:])


def _prefilter_chunks_for_targets(
    chunks: list[Any], task: str, exclude_files: list[str], *, min_chunks: int = 2,
) -> tuple[list[Any], int]:
    """0-GPU chunk prefilter on >=min_chunks targeted reads (LL-16 / P-1); falls back to all chunks safely."""
    if len(chunks) < max(2, int(min_chunks)) or not (task or "").strip():
        return chunks, 0
    excl = set(exclude_files)
    if _has_untargeted_subtask(task, excl):
        return chunks, 0
    terms = _extract_recall_terms(task, exclude_files=excl)
    if not terms or _is_stray_unit_prose_query(task, terms):
        return chunks, 0
    want_callsites = bool(_RECALL_CALLSITE_RE.search(task))
    keep_idxs: set[int] = set()
    chunk_lines = [
        [_LINE_NUM_PFX_RE.sub("", ln, count=1) for ln in ch.text.splitlines() if not ln.startswith(("=== FILE:", "# [in:"))]
        for ch in chunks
    ]
    for term in terms:
        pat = _term_pattern(term)
        def_idxs: list[int] = []
        code_idxs: list[int] = []
        any_idxs: list[int] = []
        for idx, lines in enumerate(chunk_lines):
            has_def = has_code = has_any = False
            for src in lines:
                if not pat.search(src):
                    continue
                has_any = True
                if not src.lstrip().startswith(("#", "//", "/*", "*")):
                    has_code = True
                    if _is_definition_line(src, term):
                        has_def = True
            if has_def:
                def_idxs.append(idx)
            if has_code:
                code_idxs.append(idx)
            if has_any:
                any_idxs.append(idx)
        chosen = (def_idxs if (not want_callsites and def_idxs) else (code_idxs or any_idxs))
        keep_idxs.update(chosen)
    if not keep_idxs:
        return chunks, 0
    for idx, ch in enumerate(chunks):
        if "(git diff) ===" in ch.text or "working_tree.patch" in ch.text:
            keep_idxs.add(idx)
    if len(keep_idxs) >= len(chunks):
        return chunks, 0
    kept = [ch for i, ch in enumerate(chunks) if i in keep_idxs]
    return kept, len(chunks) - len(kept)


def _effective_repack_cap(prof: Any, plan: Any, payload_b: int) -> int:
    """Compute 2-Law-aware repack cap honoring ExecutionPlan.chunk_token_cap, tier recall ceiling & payload_b."""
    spec = get_tier_profile(prof.tier)
    plan_cap = int(getattr(plan, "chunk_token_cap", 0) or 0)
    if plan_cap <= 0:
        plan_cap = compute_effective_chunk_cap(
            prof, input_budget=payload_b, deep=bool(getattr(plan, "deep", False)),
            multi_slot=(tier_effective_slots(prof, spec.max_slots) > 1),
            max_output_tokens=(getattr(plan, "max_output_tokens", None) or spec.arch_c_max_out),
        )
    tier_cap = spec.repack_chunk_tokens or payload_b
    return max(512, min(tier_cap, plan_cap, payload_b))


def _repack_kept_chunks(
    kept: list[ContextChunk], *, cap_tok: int, prompt_tok: int, max_line_gap: int = 1000, allow_cross_file: bool = False,
) -> list[ContextChunk]:
    """Merge nearby kept micro-chunks up to tier `cap_tok` while splitting distant (>max_line_gap) jumps."""
    if len(kept) <= 1:
        return kept
    out, cur_texts, cur_slices, cur_tok, cur_bytes, prev_bnd = [], [], [], 0, 0, None
    for ch in kept:
        body_tok = max(1, ch.est_tokens - prompt_tok)
        pts = [(s.split("#", 1)[0], int(m.group(1)), int(m.group(2))) for s in ch.slices if (m := _SLICE_LINE_RE.search(s))]
        bnd = (pts[0][0], min(a for _, a, _ in pts), max(b for _, _, b in pts)) if pts else None
        far_jump = (not allow_cross_file) and prev_bnd is not None and bnd is not None and (bnd[0] != prev_bnd[0] or (bnd[1] - prev_bnd[2]) > max_line_gap)
        if cur_texts and (far_jump or (prompt_tok + cur_tok + body_tok) > cap_tok):
            out.append(ContextChunk(0, "\n\n".join(cur_texts), prompt_tok + cur_tok, cur_bytes, list(cur_slices)))
            cur_texts, cur_slices, cur_tok, cur_bytes = [], [], 0, 0
        cur_texts.append(ch.text); cur_slices.extend(ch.slices); cur_tok += body_tok; cur_bytes += ch.raw_bytes; prev_bnd = bnd
    if cur_texts:
        out.append(ContextChunk(0, "\n\n".join(cur_texts), prompt_tok + cur_tok, cur_bytes, list(cur_slices)))
    for c in out:
        c.total_chunks = len(out)
    return out


def _repack_budgets(prof: Any, plan: Any, task: str) -> tuple[int, int, int, float]:
    """Compute shared (prompt_tok, payload_b, repack_cap, fit_bpt) budgets for repack/prefilter passes."""
    prompt_tok = estimate_tokens(task)
    payload_b = max(1024, plan.single_shot_input_budget - prompt_tok - 128)
    return prompt_tok, payload_b, _effective_repack_cap(prof, plan, payload_b), stable_fit_bpt(prof)


def _needed_all_caps(lines: list[str]) -> set[str]:
    """Return ALL_CAPS identifiers referenced in `lines` that are not already defined there."""
    ref_caps = set(_ALL_CAPS_REF_RE.findall("\n".join(lines)))
    if not ref_caps:
        return set()
    return ref_caps - {m.group(1) for ln in lines if (m := _ALL_CAPS_DEF_RE.match(ln))}


def _hoist_diff_consts(path: Path, rel: str, diff_lines: list[str], *, max_lines: int = 16) -> str:
    """Hoist only module-level ALL_CAPS definitions referenced in diff_lines (0-GPU, bounded)."""
    if path.suffix.lower() not in AST_OUTLINE_SUFFIXES:
        return ""
    need = _needed_all_caps(diff_lines)
    if not need:
        return ""
    try:
        if path.stat().st_size > MAX_FILE_READ_BYTES:
            return ""
        src_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    out: list[str] = []
    seen: set[str] = set()
    for idx, src in enumerate(src_lines, start=1):
        numbered = f"{idx}: {redact_secrets(src)}"
        if (m := _ALL_CAPS_DEF_RE.match(numbered)) and m.group(1) in need and m.group(1) not in seen:
            seen.add(m.group(1))
            out.append(numbered)
            if src.rstrip().endswith(("(", "[", "{")):
                for k in range(idx + 1, min(len(src_lines), idx + 7) + 1):
                    out.append(f"{k}: {redact_secrets(src_lines[k - 1])}")
                    if any(ch in src_lines[k - 1] for ch in (")", "]", "}")):
                        break
            if len(out) >= max_lines:
                break
    return f"=== FILE: {rel} (referenced module constants) ===\n" + "\n".join(out) if out else ""


def _scope_untargeted_git_diff_chunks(
    *, prof: Any, plan: Any, task: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, diff_txt: str,
) -> tuple[list[Any], int] | None:
    """RC-2: Scope untargeted include_git_diff reads to diff + hoisted ALL_CAPS constants & clean files."""
    diff_secs = format_diff_with_real_lines(diff_txt)
    if not diff_secs:
        return None
    by_rel = {_rel_label(p, repo_root): p for p, _ in context_items}
    diff_rels = {d_rel for d_rel, _, _ in diff_secs}
    prompt_tok, payload_b, repack_cap, fit_bpt = _repack_budgets(prof, plan, task)
    body_cap = max(512, min(payload_b, repack_cap - prompt_tok))
    scoped: list[ContextChunk] = []
    for d_rel, d_lns, _d_b in diff_secs:
        d_bpt = _section_fit_bpt(fit_bpt, d_lns[1:])
        pre = _hoist_diff_consts(by_rel[d_rel], d_rel, d_lns[1:]) if d_rel in by_rel else ""
        pre_b = len(pre.encode("utf-8", errors="ignore")) if pre else 0
        pre_tok = max(1, math.ceil(pre_b / d_bpt)) if pre else 0
        diff_cap = max(512, body_cap - pre_tok) if (pre and (body_cap - pre_tok) >= 512) else body_cap
        try:
            d_ch = _pack_section_chunks(
                d_rel, d_lns[0], d_lns[1:], suffix=Path(d_rel).suffix.lower(), is_diff=True,
                chunk_tok_cap=diff_cap, fit_bpt=d_bpt, prompt_tok=prompt_tok, overlap_lines=6,
            )
        except ValueError:
            return None
        if d_ch and pre and (d_ch[0].est_tokens + pre_tok) <= repack_cap:
            c0 = d_ch[0]
            d_ch[0] = ContextChunk(
                c0.total_chunks, pre + "\n\n" + c0.text,
                c0.est_tokens + pre_tok, c0.raw_bytes + pre_b, list(c0.slices),
            )
        scoped.extend(d_ch)
    for rel, p in by_rel.items():
        if rel in diff_rels:
            continue
        try:
            lbl, lns, _rb = format_line_numbered_block(p, repo_root=repo_root)
            c_bpt = _section_fit_bpt(fit_bpt, lns[1:])
            scoped.extend(
                _pack_section_chunks(
                    lbl, lns[0], lns[1:], suffix=p.suffix.lower(), is_diff=False,
                    chunk_tok_cap=body_cap, fit_bpt=c_bpt, prompt_tok=prompt_tok, overlap_lines=6,
                )
            )
        except ValueError:
            continue
    repacked = _repack_kept_chunks(scoped, cap_tok=repack_cap, prompt_tok=prompt_tok, allow_cross_file=True)
    if repacked and sum(c.est_tokens for c in repacked) < int(plan.est_input_tokens * 0.75):
        return repacked, max(1, len(plan.chunks))
    return None


def _try_split_clean_files(
    *, prof: Any, plan: Any, task: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, include_git_diff: bool,
) -> list[ContextChunk] | None:
    """Split a single-chunk multi-file conceptual read cleanly across <=2..3 parallel slots when safe."""
    spec = get_tier_profile(prof.tier)
    if not (
        len(plan.chunks) == 1 and not include_git_diff
        and 2 <= len(context_items) <= max(2, tier_effective_slots(prof, spec.max_slots))
        and plan.est_input_tokens > 8000 and all(sl is None for _, sl in context_items)
    ):
        return None
    p_tok, _p_b, r_cap, f_bpt = _repack_budgets(prof, plan, task)
    out_c: list[ContextChunk] = []
    try:
        for p, _ in context_items:
            lbl, lns, rb = format_line_numbered_block(p, repo_root=repo_root)
            s_txt = "\n".join(lns)
            s_tok = p_tok + max(1, math.ceil(len(s_txt.encode("utf-8", errors="ignore")) / _section_fit_bpt(f_bpt, lns[1:])))
            if s_tok > r_cap:
                return None
            out_c.append(ContextChunk(len(context_items), s_txt, s_tok, rb, [f"{lbl}#L1-L{max(1, len(lns) - 1)}"]))
    except ValueError:
        return None
    return out_c


def _hoist_micro_chunk_consts(
    micro: list[ContextChunk], kept: list[ContextChunk], file_meta: dict[str, tuple[str, float]], fit_bpt: float,
) -> None:
    """Prepend up to 20 referenced module-level ALL_CAPS definitions from pruned micro-chunks into kept chunks."""
    kept_ids = {id(c) for c in kept}
    by_file_kept: dict[str, list[int]] = {}
    for ki, c in enumerate(kept):
        lbl = c.slices[0].split("#", 1)[0] if c.slices else ""
        by_file_kept.setdefault(lbl, []).append(ki)
    for lbl, k_indices in by_file_kept.items():
        suf, sec_bpt = file_meta.get(lbl, ("", fit_bpt))
        if suf not in AST_OUTLINE_SUFFIXES:
            continue
        needed_caps = _needed_all_caps("\n".join(kept[i].text for i in k_indices).splitlines())
        if not needed_caps:
            continue
        const_lines: list[str] = []
        seen_c: set[str] = set()
        for ch in micro:
            ch_lbl = ch.slices[0].split("#", 1)[0] if ch.slices else ""
            if ch_lbl != lbl or id(ch) in kept_ids:
                continue
            for ln in ch.text.splitlines():
                if (m_d := _ALL_CAPS_DEF_RE.match(ln)) and m_d.group(1) in needed_caps and m_d.group(1) not in seen_c:
                    seen_c.add(m_d.group(1))
                    const_lines.append(ln)
                    if len(const_lines) >= 20:
                        break
            if len(const_lines) >= 20:
                break
        if const_lines:
            hdr = f"=== FILE: {lbl} (referenced module constants) ==="
            pre_txt = hdr + "\n" + "\n".join(const_lines)
            pre_b = len(pre_txt.encode("utf-8", errors="ignore"))
            pre_tok = max(1, math.ceil(pre_b / sec_bpt))
            c0 = kept[k_indices[0]]
            kept[k_indices[0]] = ContextChunk(
                c0.total_chunks, pre_txt + "\n\n" + c0.text,
                c0.est_tokens + pre_tok, c0.raw_bytes + pre_b, list(c0.slices),
            )


def micro_prefilter_and_repack(
    *, prof: Any, plan: Any, task: str, context_items: list[tuple[Path, tuple[int, int] | None]],
    repo_root: Path | None, exclude_names: list[str], has_targets: bool, include_git_diff: bool = False,
    diff_txt: str = "",
) -> tuple[list[Any], int]:
    """D-2c / Wave 3A: Granular ~4.5K-tok 0-GPU prefilter + per-file ALL_CAPS preservation + tier repack."""
    excl_set = set(exclude_names)
    if (
        include_git_diff and diff_txt.strip() and not has_targets
        and plan.est_input_tokens > 3000 and all(sl is None for _, sl in context_items)
    ):
        scoped_res = _scope_untargeted_git_diff_chunks(
            prof=prof, plan=plan, task=task, context_items=context_items, repo_root=repo_root, diff_txt=diff_txt,
        )
        if scoped_res is not None:
            return scoped_res

    if (
        has_targets and not _has_untargeted_subtask(task, excl_set)
        and plan.est_input_tokens > 4500 and all(sl is None for _, sl in context_items)
        and (not include_git_diff or bool(diff_txt.strip()))
    ):
        prompt_tok, _payload_b, repack_cap, fit_bpt = _repack_budgets(prof, plan, task)
        micro_cap = max(512, min(4500, repack_cap - prompt_tok))
        micro: list[ContextChunk] = []
        file_meta: dict[str, tuple[str, float]] = {}
        try:
            for p, _ in context_items:
                label, lines, _rb = format_line_numbered_block(p, repo_root=repo_root)
                sec_bpt = _section_fit_bpt(fit_bpt, lines[1:])
                file_meta[label] = (p.suffix.lower(), sec_bpt)
                micro.extend(
                    _pack_section_chunks(
                        label, lines[0], lines[1:], suffix=p.suffix.lower(), is_diff=False,
                        chunk_tok_cap=micro_cap, fit_bpt=sec_bpt, prompt_tok=prompt_tok, overlap_lines=6,
                    )
                )
            if include_git_diff and diff_txt.strip():
                diff_secs = format_diff_with_real_lines(diff_txt)
                if diff_secs:
                    for d_rel, d_lns, _d_b in diff_secs:
                        d_bpt = _section_fit_bpt(fit_bpt, d_lns[1:])
                        micro.extend(
                            _pack_section_chunks(
                                d_rel, d_lns[0], d_lns[1:], suffix=Path(d_rel).suffix.lower(), is_diff=True,
                                chunk_tok_cap=micro_cap, fit_bpt=d_bpt, prompt_tok=prompt_tok, overlap_lines=6,
                            )
                        )
                else:
                    d_lines = [f"{i}: {redact_secrets(ln)}" for i, ln in enumerate(diff_txt.splitlines(), start=1)]
                    d_hdr = f"=== FILE: working_tree.patch (lines 1-{len(d_lines)}) ==="
                    micro.extend(
                        _pack_section_chunks(
                            "working_tree.patch", d_hdr, d_lines, suffix=".patch", is_diff=True,
                            chunk_tok_cap=micro_cap, fit_bpt=fit_bpt, prompt_tok=prompt_tok, overlap_lines=6,
                        )
                    )
        except ValueError:
            micro = []
        if len(micro) >= 2:
            kept, pf = _prefilter_chunks_for_targets(micro, task, exclude_names, min_chunks=2)
            if pf == 0:
                split_0 = _try_split_clean_files(
                    prof=prof, plan=plan, task=task, context_items=context_items,
                    repo_root=repo_root, include_git_diff=include_git_diff,
                )
                return (split_0 or list(plan.chunks)), 0
            if pf > 0 and kept:
                _hoist_micro_chunk_consts(micro, kept, file_meta, fit_bpt)
            return _repack_kept_chunks(kept, cap_tok=repack_cap, prompt_tok=prompt_tok), pf

    split_c = _try_split_clean_files(
        prof=prof, plan=plan, task=task, context_items=context_items,
        repo_root=repo_root, include_git_diff=include_git_diff,
    )
    if split_c is not None:
        return split_c, 0
    return _prefilter_chunks_for_targets(list(plan.chunks), task, exclude_names, min_chunks=2)


def build_bounded_outline_anchors(
    *, context_items: list[tuple[Path, tuple[int, int] | None]], repo_root: Path | None,
    hunks: dict[str, Any], raw_input_bytes: int, has_targets: bool, max_hunk_budget: int,
) -> list[str]:
    """D-3 (3D): Zero-cost (<2ms) AST outline_anchors on partial single-file code reads or untargeted >=24KB (<8.8KB cap)."""
    if not (
        max_hunk_budget >= 4000 and len(context_items) == 1
        and context_items[0][0].suffix.lower() in AST_OUTLINE_SUFFIXES
        and (hunks.get("coverage") != "complete" or (not has_targets and raw_input_bytes >= 24_576))
    ):
        return []
    try:
        ol = build_code_outline(
            context_items[0][0], repo_root=repo_root, include_doc=False,
            line_slice=context_items[0][1], query="", public_only=(hunks.get("coverage") == "complete"),
        )
        raw_ol = list(ol.get("items") or [])
        approx_b = len(json.dumps(hunks["blocks"]).encode("utf-8")) + 900
        ol_ceil = min(WIRE_ENVELOPE_CAP_BYTES, INLINE_SOFT_TARGET_BYTES)
        rem_ol_b = min(2200, max(0, ol_ceil - approx_b)) if has_targets else max(0, ol_ceil - approx_b)
        if not raw_ol or rem_ol_b < 120:
            return []
        if len(json.dumps(raw_ol).encode("utf-8")) <= rem_ol_b:
            return raw_ol
        blk_lns = [int(m.group(1)) for b in hunks["blocks"] if (m := _ANCHOR_LINE_RE.match(str(b.get("lines") or "")))]
        def _ol_dist(it: str) -> int:
            ln0 = int(m.group(1)) if (m := _ANCHOR_LINE_RE.match(it)) else 0
            return min((abs(ln0 - bl) for bl in blk_lns), default=ln0)
        picked, used_ol = [], 2
        for it in sorted(raw_ol, key=_ol_dist):
            add_b = len(it.encode("utf-8")) + 4
            if used_ol + add_b > rem_ol_b:
                continue
            picked.append(it); used_ol += add_b
        return sorted(picked, key=lambda x: int(m.group(1)) if (m := _ANCHOR_LINE_RE.match(x)) else 0)
    except ValueError:
        return []


_build_chunk_target_hint = build_chunk_target_hint
_micro_prefilter_and_repack = micro_prefilter_and_repack
