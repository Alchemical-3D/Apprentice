# Deferred Host-Specific & Workstation-Only Optimizations Ledger

> **Charter Rule (Option-A Pure Portable Core):**
> Apprentice's core runtime, hooks, and MCP/CLI surface remain **100% portable, pure Python 3.10+ stdlib, OS-agnostic, and host-agnostic**.
>
> Any optimization that depends on host-internal quirks (e.g., Antigravity/Claude JSONL transcript schemas, `dialect == "agy"` `overwriteResult`, `/brain/` workspace conventions, or single-workstation local GPU heuristics) is **investigated, measured, and logged here** rather than coupled into Core. Each item records its exact mechanism, baseline ROI/receipts, portability blocker, and clean post-rebuild re-entry criteria (e.g., as an opt-in host adapter or plugin extension after the portable core rebuild completes).

---

## Ledger Schema

Each deferred entry MUST document:
1. **ID & Legacy Source:** Exact legacy module/symbol(s) from `pre-rebuild-r1.4-baseline` (`be765b3`).
2. **Underlying Mechanism:** What it actually did at runtime.
3. **Portability Audit Verdict:** Why it cannot be expressed 100% portably in Core (or what portable subset was promoted to Core).
4. **Baseline ROI & Empirical Receipts:** Measured token/turn/latency impact at `be765b3` (including known caveats or regressions).
5. **Re-Entry Criteria (Post-Rebuild):** Conditions under which it may return as a cleanly separated, opt-in host adapter without polluting Core.

---

## Deferred Entries

### `DEF-01` — Antigravity `10,240 B` Inline MCP Spill-Cliff Budget (`INLINE_SOFT_TARGET_BYTES = 9,600`)
1. **ID & Legacy Source:** `DEF-01` — `apprentice/wire_budget.py` (`INLINE_SOFT_TARGET_BYTES = 9_600`, `inline_soft_wire_cap_bytes()`, two-regime `n <= 2` split in `soft_read_char_budget()`), `apprentice/read_pipeline.py` (`build_bounded_outline_anchors` ceiling), `apprentice/core.py` & `apprentice/mcp_stdio.py` (`inline_soft_wire_cap_bytes` dispatch) from `pre-rebuild-r1.4-baseline` (`be765b3`).
2. **Underlying Mechanism:** Capped 1–2 file `extract`/`slice`/`answer` responses at a hardcoded `9,600 B` wire ceiling (leaving `640 B` margin below Antigravity's empirically observed `10,240 B` / `10 KiB` inline MCP tool-output spill threshold) to avoid spilling 1–2 file MCP payloads to disk (`output.txt`) in Antigravity's UI, while jumping discontinuously to `12,000–24,000 B` for `>= 3` files/tasks/reviews.
3. **Portability Audit Verdict:** **Deferred from Core (portable env override promoted).**
   - The `10,240 B` spill cliff is an Antigravity host UI implementation detail not shared by Claude Code, Cursor, generic MCP clients, or headless CLI consumers.
   - Multi-vector empirical sweeps in Sub-Phase `3.4` proved that capping single-file reads at `8,800–9,600 B` artificially truncates realistic `50–88 KB` code reads (e.g., `apprentice/core.py` live Tier-L GPU `answer` natural wire `10,992 B` and `10`-file batch `extract` natural wire `11,006 B`), dropping blocks and forcing 2-turn follow-up retries (`-2,884` net tokens lost on `core.py` vs `12,000 B`).
   - **Portable Core replacement:** Unified linear dynamic wire budget (`12,000 B` single-file base, `+3,000 B` per additional file/task up to `24,000 B`; `12,000–16,000 B` for compound reviews) plus standard portable override **`APPRENTICE_WIRE_CAP_BYTES`** (clamped `4,096–65,536 B`). Antigravity users who want strict `< 10 KiB` inline rendering can simply export `APPRENTICE_WIRE_CAP_BYTES=9600` in their MCP config with zero host-specific code in Core.
4. **Baseline ROI & Empirical Receipts:** On Antigravity specifically, keeping 1–2 file reads `<= 9,600 B` prevented an extra `read_file(output.txt)` turn whenever a 1–2 file read fell in the `9.6–12.0 KB` window (`~1` turn saved on Antigravity), at the trade-off of `coverage="partial"` truncation on `10–12 KB` single-file reads (`backends.py` `single_code_lookup` `9,430 B` `partial` at `be765b3` vs `complete` at `12,000 B` portable cap).
5. **Re-Entry Criteria (Post-Rebuild):** May return post-rebuild solely as an opt-in Antigravity host adapter / MCP preset passing `APPRENTICE_WIRE_CAP_BYTES=9600` (or client-negotiated MCP capability metadata if the MCP spec standardizes inline payload budgets) without re-introducing host-specific constants into `apprentice/wire_budget.py`.
