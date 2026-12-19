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

*(Populated during Sub-Phase 3.7 systematic hook audit and any earlier module audits that identify host-specific or workstation-only mechanisms.)*
