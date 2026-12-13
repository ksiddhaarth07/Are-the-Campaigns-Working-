# Adversarial Audit Report (`output.csv` & Whole-Agent Pipeline)

> **Audit Scope:** Strictly read-only inspection of `output.csv` (500 rows), `code/traces/scored_traces.jsonl` (500 traces), `dataset/sample_output.csv` (37 worked samples), `code/agent/verifier.py`, `code/agent/solver.py`, `code/evaluation/checks.py`, and `code/evaluation/main.py`. No code, CSV, or verifier files were modified during this audit.

---

## 1. Reconstruction of the 3 `WARN` Rows (`case_54`, `case_157`, `case_171`)

| Case ID | Campaign | Objective / Budget | Solver Optimum | Agent Output | Classification | Severity |
| --- | --- | --- | --- | --- | --- | --- |
| `case_54` | `campaign_09` | `max_confirmed_outcomes` / `$160` | `ad_42` (`scope_336`, `$71`, `$89` unalloc) | `ad_41` (`scope_336`, `$150`, `$10` unalloc) | **Constraint-driven (Agent RIGHT, solver sub-optimal)** | Low (output is correct) |
| `case_157` | `campaign_21` | `cost_per_outcome` / `$130` | `ad_97` (`scope_1141`, `$130`, `$0` unalloc) | `[]` (`$130` unalloc) | **Genuine agent error** | **High** |
| `case_171` | `campaign_15` | `cost_per_outcome` / `$145` | `ad_67` (`scope_1151`, `$145`, `$0` unalloc) | `ad_68` (`scope_1151`, `$145`, `$0` unalloc) | **Strategically / policy-justified override** | Low (valid override) |

### Detailed Breakdown
1. **`case_54` (Samsung Fold8, single-block booking):** Both `ad_41` (`7.63%`) and `ad_42` (`7.41%`) clear the `<= 10%` return ceiling on `scope_336`. The prompt specifies whole-block booking with projected count `floor(block_quote / hist_spend * hist_outcomes)`:
   - `ad_41` (`$150` block): `floor(150 / 1453.08 * 108) = 11` projected retained orders.
   - `ad_42` (`$71` block): `floor(71 / 1453.08 * 156) = 7` projected retained orders.
   - `solver.py` ranked by historical efficiency/count (`156 > 108`) rather than total projected orders for the fixed block (`11 > 7`). The LLM caught the exact block-level math and booked `ad_41`.
2. **`case_157` (PUMA app installs, placement review):** Both `ad_97` (`$4.50` CPO, `7.41% <= 10%` uninstalls) and `ad_98` (`$4.50` CPO, `7.02% <= 10%` uninstalls) are eligible. Instead of funding a compliant existing ad for rollout and proposing a test separately, the agent set `allocations = []` (`unallocated = $130`) claiming *"I have proposed a controlled A/B test using the remaining $130 budget."* This conflates rollout spending with an unpriced future test.
3. **`case_171` (Red Bull festive multipack, placement review):** `ad_67` and `ad_68` have identical CPO (`$4.60`, 119 outcomes on `$546.98`) and both clear the `<= 8%` cancellation limit (`5.0%` vs `6.0%`). Because placement approval explicitly requires *"weekend retailer availability multipack video,"* the agent explicitly overrode the numeric tie-breaker (`ad_67`) to fund `ad_68` based on creative compliance.

---

## 2. Root-Cause Trace of `case_642` (`1%` vs. `2%` Unresolved-Checkout Slip)

- **Severity:** **High**
- **Request facts:** Fixed 100-checkout cohort for Spanish delivery (`delivery_2483`, `ad_191`): `98` adjudicated (`0` misroutes) and `2` unresolved (each adds at most `1` misroute, denominator fixed at `100`). Limit: `live_mode_misrouting_rate <= 2%`.
  - **Correct math:** Best-case = `0/100 (0.0%)`, Worst-case = `(0 + 2)/100 = 2/100 (2.0%)`, which meets `<= 2%` (`0` additional misroutes tolerated beyond the 2 unresolved).
- **Where it slipped:**
  1. In `secondary_reports.sqlite`, `ad_191` (`delivery_2483`) has `status = 'pending'` (`meets_limit = None`). `solver.py` does not parse inline narrative cohort bounds (`98 adjudicated, 2 unresolved, 0 misroutes`) from `request["question"]`, so it excluded `ad_191` (`$4.03` CPO) and allocated `$140` to settled English control `ad_107` (`$8.05` CPO).
  2. `nvidia/nemotron-3.5-lightning-30b-a3b` exhausted 2 repairs and hit `_apply_deterministic_failsafe`, which locked the solver's `ad_107` allocation (`$140`) while keeping the LLM's rationale that miscalculated worst-case as `1/100 (1.0%)` (off by 1 unresolved checkout) and argued to commit budget for the Spanish option despite `allocations_json` funding `ad_107`.
- **Why `verifier.py` accepted it:** `verifier.py` only enforces SQLite-backed numeric invariants (`sum(alloc) + unalloc == budget`, `meets_limit == True` from SQLite, valid `source_id`s, `len(rationale) >= 25`). It does not parse bounded worst-case cohort arithmetic from the request text or cross-check rate fractions and funded `ad_variant_id`s mentioned in `rationale`.
- **Recommended validation check (not applied yet):**
  1. Add a deterministic cohort-bounds parser in `solver.py` / `verifier.py` detecting `(\d+)\s+adjudicated`, `(\d+|two|one|three)\s+unresolved`, `(\d+)\s+misroutes?`, and fixed cohort denominator `N`, computing `worst_case = (misroutes + unresolved) / N` and flagging any rationale fraction/percentage that contradicts `worst_case`.
  2. Add a rationale-vs-allocation consistency check verifying that when `allocations_json` funds `ad_X`, the rationale names `ad_X` and does not conclude to fund an excluded `ad_Y` without explaining why `ad_X` was funded instead.

---

## 3. Worked-Sample Calibration (`4/37` Trigger Mismatches)

Inspecting `code/traces/sample_output_pred.csv` against `dataset/sample_output.csv` reveals the exact `4/37` creative and `4/37` comparison mismatches reported in `evaluation/evaluation.md`:

- **Creative mismatches (`4/37`, all `pred=False, gold=True`):** `case_01`, `case_30`, `case_32`, `case_637`
- **Comparison mismatches (`4/37`):** `case_18` (`pred=True, gold=False`), `case_22` (`pred=True, gold=False`), `case_30` (`pred=False, gold=True`), `case_34` (`pred=False, gold=True`)
- **Classification:** **Stale pre-fix sample artifact, NOT a current-code regression.**
  - `code/traces/sample_output_pred.csv` was generated *before* the case-scoped A/B isolation fix (`get_ab_tests_for_case`) and dual creative+comparison intent update.
  - Under the current codebase, `test_request_intent_detection_matches_all_37_samples` in `code/tests/test_agent.py` passes **37/37 (100%)**, and the targeted 7-case live regression (`case_01, case_18, case_22, case_30, case_32, case_34, case_637`) already confirmed zero foreign `ab-test_*` leakage on `case_18`/`case_22` and proper creative/comparison triggers on `case_01`/`case_30`/`case_32`/`case_34`/`case_637`.
  - **Recommendation:** Re-run `sample_output_pred.csv` (or remove the stale `33/37` benchmark block) before quoting worked-sample trigger rates.

---

## 4. Programmatic Audit of All 29 Fail-Safe Cases

All `29/29` fail-safe cases passed budget reconciliation (`0` mismatches), had `8–13` valid cutoff-checked `evidence_refs` (`0` empty), and had non-empty rationales (`>= 60` chars, `0` short). However, programmatic inspection surfaced **3 distinct qualitative patterns across 11/29 rows**:

| Category | Count | Affected `case_id`s | Severity | Finding |
| --- | ---: | --- | --- | --- |
| **Clean fail-safe** | 18 | `case_93, 228, 241, 268, 376, 388, 406, 409, 435, 454, 455, 456, 482, 571, 578, 598, 614, 627` | None | Allocations, citations, comparisons, creative recs, and rationales are structurally complete and consistent. |
| **Unpriced test with `estimated_cost_usd: 0`** | 9 | `case_68, 72, 85, 127, 190, 207, 246, 264, 386` | **Medium** | Proposed tests emitted `estimated_cost_usd: 0, available_for_test_usd: 0, fits_budget: true` on unpriced requests instead of omitting cost fields (`None`). `_apply_deterministic_failsafe` preserved the LLM's `comparisons` payload without stripping zero-cost placeholders. |
| **Missing `reference` on 2nd creative rec** | 1 | `case_101` | **Low** | Second object in `creative_recommendations_json` (`"element": "refresh_element"`) omits the `"reference"` key (first object cites `secondary-report_2068`). |
| **Cohort math + allocation/rationale drift** | 1 | `case_642` | **High** | Detailed in Section 2 above. |

---

## 5. Evaluator Independence & Blind Spots (`code/evaluation/`)

`code/evaluation/checks.py` imports `CampaignRepository` (`agent/db.py`) and `solve_case_allocation` (`agent/solver.py`) directly—the exact same modules used by the agent. While the 3-pillar evaluator independently checks tool traces, citations, JSON schemas, and negative controls, this shared implementation creates **5 concrete blind spots** that can produce a false `PASS` (or misleading `WARN`):

1. **Shared Solver Circularity (`checks.py:11, 207`):** Because `evaluate_single_case` calls `agent.solver.solve_case_allocation` as its reference oracle, any solver assumption bug is shared by both systems. This caused `case_642` (unparsed inline cohort bounds) to receive `PASS` and caused `case_54` (where the LLM beat the solver on fixed-block `max_confirmed_outcomes`) to receive `WARN`.
2. **Shared Cutoff Verifier (`agent/db.py`):** Both the agent verifier and `audit_evidence_pillar` rely on `CampaignRepository.verify_source_id_exists_at_cutoff`; a date-boundary bug in that helper would go undetected by the evaluator.
3. **Weak Default Rationale Audit (`checks.py:138-140`):** Without `--llm-judge`, the deterministic Reasoning pillar only checks `len(rationale) >= 25`. It does not check whether `rationale` contradicts `allocations_json` (`case_642`) or contains arithmetic errors (`1/100` vs `2/100`).
4. **Incomplete Qualitative Schema Checks (`checks.py:104-136`):** `audit_reasoning_pillar` checks that `ad_variant_id`/`source_id` exist if provided, and that `available_for_test_usd == unallocated`, but does **not** flag missing `reference` keys (`case_101`) or spurious `estimated_cost_usd == 0` on unpriced test proposals (9 fail-safe cases).
5. **Unchecked Sample Benchmark Freshness (`evaluation/main.py:74-116`):** `benchmark_against_sample_gold` reads `code/traces/sample_output_pred.csv` verbatim without verifying timestamp/code parity, causing `evaluation.md` to report stale `33/37` calibration numbers even after the fix.

---

## 6. Post-Audit Targeted Fixes (2 Cases)

Following this audit, two surgical guardrails were added without modifying `checks.py`, `case_54`, `case_171`, or any of the other 498 scored cases:

1. **Empty-Allocation Guard (`code/agent/verifier.py`):** Rejects `allocations_json == []` when `solved_ground_truth["allocations"]` is non-empty and the request contains no priced/quoted A/B test requiring budget holdback.
2. **Fail-Safe Rationale Sync (`code/agent/runner.py`, `_build_failsafe_rationale`):** Whenever `_apply_deterministic_failsafe` overrides `plan.allocations` or the rationale omits any funded `ad_variant_id`, regenerates a grounded rationale from the final locked allocations, confirmed metrics, and deferred alternatives so `rationale` can never contradict `allocations_json`.
3. **Unit Tests (`code/tests/test_agent.py`):** Added `test_verifier_rejects_empty_allocations_without_priced_test` and `test_failsafe_syncs_rationale_on_allocation_override` (`11/11` passing in `1.272s`).

### Before vs. After (Only `case_157` and `case_642` Re-Run)

| Case ID | Before Fix | After Targeted Fix | Evaluator Verdict |
| --- | --- | --- | --- |
| `case_157` | `allocations=[]`, `$130` unallocated (claimed reserved for unpriced test) | `allocations=[{"ad_variant_id":"ad_97","scope":{"scope_id":"scope_1141"},"allocation_usd":130}]`, `$0` unallocated (`repairs=0`, `failsafe=False`) | `WARN` -> **`PASS`** |
| `case_642` | `ad_107` (`$140`) locked by fail-safe, but rationale claimed `1/100 (1.0%)` worst-case for Spanish `ad_191` and omitted `ad_107` | `ad_107` (`$140`, `scope_1462`), rationale synced to `ad_107` (`cost_per_outcome=8.05`, `0.99% <= 2%`) and explicitly defers pending `ad_191` as of `2026-10-24` | **`PASS`** (drift eliminated) |

- **Updated 3-Pillar Evaluator Total (`evaluation/evaluation.md`):** **`498 PASS` (`99.6%`) | `2 WARN` (`0.4%`: `case_54`, `case_171`) | `0 FAIL` (`0.0%`)**.

---

## 7. Post-Audit Fixes — Indivisible Signed Blocks & Rationale Consistency (19 Cases)

A follow-up manual audit of `output.csv` identified two high-impact classes of defects across 19 cases, fixed cleanly without re-running the other 481 cases:

1. **Indivisible Signed Blocks (`code/agent/solver.py`):** Extended `_is_single_block_reservation()` (detecting `"indivisible"` / `"No partial placement"` in `ad_limits.reason` and `"at most one complete block"` / `"no partial blocks"` in request text), `_uses_projected_floor_outcomes()` (`"round the projected count down"`), and `_allocate_budget()` so indivisible blocks are never split or partially funded and always select the single complete block `<= budget_usd` maximizing `floor((quoted_budget / historical_spend) * historical_outcomes)`. Fixed all **10** indivisible-block cases (`case_54, case_63, case_197, case_247, case_307, case_308, case_440, case_477, case_520, case_586`).
2. **Rationale-vs-Allocation Contradiction Guard (`code/agent/verifier.py`, `code/agent/runner.py`):** Added `check_rationale_contradictions()` rejecting rationales that claim `$0`/infeasible/full-budget-unallocated when `allocations_json` is non-empty, cite mismatched unallocated dollar figures, or omit funded `ad_variant_id`s, and wired `_apply_deterministic_failsafe()` to regenerate a grounded rationale whenever contradictions are detected. Fixed all **9** contradicting cases (`case_87, case_129, case_139, case_225, case_318, case_365, case_383, case_408, case_492`).
3. **Verification:** Added 2 more unit tests (`13/13` passing in `1.563s`, including `37/37` worked samples), re-ran only those 19 cases via NVIDIA NIM (`Resumed=481 | Pending=19`), verified **0** remaining dollar/zero-allocation contradictions across all 500 rows, and re-ran `code/evaluation/main.py` -> **`499 PASS` (`99.8%`) | `1 WARN` (`0.2%`: `case_171` creative compliance override) | `0 FAIL` (`0.0%`)**.

---

## 8. Post-Audit Targeted Fixes — Shared Caps, Fixed Bundles, and Cohort Bounds (13 Cases)

A final cross-check of `dataset/marketing_requests.csv` against `output.csv` surfaced 3 additional deterministic constraint classes across 13 cases, patched cleanly in `code/agent/solver.py` without re-running the other 487 cases:

1. **Shared Caps in Request Text (`_extract_shared_ad_cap`):** Parses `"The shared cap covers ad_X and ad_Y together"` and all `"shared cap published and effective on YYYY-MM-DD (was|is) $<N>"` entries with `date <= as_of`, enforcing `min(budget_usd, shared_cap)` across the covered ads. Fixed all **9** binding shared-cap cases (`case_82, 207, 221, 332, 333, 375, 392, 416, 523`, each leaving `$15` unallocated).
2. **Fixed Non-Proratable Bundle Knapsack (`_solve_fixed_bundle_options`):** Parses standalone and overlapping two-market bundle options, combined secondary limits, and optional per-market uninstall caps:
   - `case_293`: Selects both standalone options (`$60` Seattle `ad_13` + `$60` Boston `ad_12` = `$120`, `20` orders, `10%` combined, `$0` unallocated).
   - `case_442`: Per-market `12%` cap disqualifies standalone Seattle (`15%`), selecting the two-market bundle (`$42` Seattle `ad_13` + `$58` Boston `ad_12` = `$100`, `17` orders, `$20` unallocated).
3. **Inline Fixed-Cohort Worst-Case Bounds (`_extract_inline_worst_case_cohort`):** Evaluates `(adjudicated_events + unresolved) / cohort_size` against `secondary_limit_pct`:
   - `case_642`: `(0 + 2)/100 = 2.0% <= 2%` -> Spanish `ad_191` (`$4.03` CPO) eligible and funded (`$140`, `$0` unallocated).
   - `case_643`: `(1 + 2)/100 = 3.0% > 2%` -> Spanish `ad_191` excluded; English `ad_107` funded (`$140`, `$0` unallocated).
4. **Verification:** Added 3 new unit tests (`16/16` passing in `1.765s`, including `37/37` worked samples), re-ran only those 13 cases (`Resumed=487 | Pending=13`), and re-ran `code/evaluation/main.py` -> **`499 PASS` (`99.8%`) | `1 WARN` (`0.2%`: `case_171`) | `0 FAIL` (`0.0%`)**.

---

## 9. Independent Replay Audit Fixes (11 Cases)

An independent replay audit of all 500 rows confirmed 490/500 exact allocations and surfaced 2 final deterministic gaps affecting 11 cases, fixed without touching the other 489 cases:

1. **Placement-Clearance Filter (`code/agent/solver.py`, `code/agent/verifier.py`):** Added `extract_placement_approval_phrase()` and `score_ad_placement_clearance()` matching `"Placement approval requires the shipped creative to use ..."` against each candidate's copy, CTA, and media filename (including stemmed tokens, multi-word phrases, and `"no checklist"` negation) before the `(scope_id, ad_id)` tie-breaker, plus a matching verifier guard. Fixed all **9** placement-clearance cases (`case_61 -> ad_64`, `case_64 -> ad_132`, `case_157 -> ad_98`, `case_267 -> ad_47`, `case_304 -> ad_124`, `case_326 -> ad_61`, `case_407 -> ad_51`, `case_452 -> ad_72/scope_1297`, `case_516 -> ad_11`) and aligned `case_171` (`WARN -> PASS`).
2. **Signed Reconciliation Filter (`code/agent/solver.py`, `code/agent/verifier.py`):** Added `_select_authoritative_outcome_row()` preferring the latest signed seven-day reconciliation (`reported_on <= as_of`) over operational dashboard exports, plus a verifier guard rejecting dashboard counts when a signed reconciliation disagrees. Fixed `case_323` (`ad_05`, `$120`, using signed `outcome-report_2200 = 13` for `ad_01`) and `case_164` (`ad_01`, `$120`, signed `23` outcomes / `$4.86` CPO).
3. **Verification:** Added 2 unit tests (`18/18` passing in `2.207s`), verified `0` unexpected diffs across the other 489 cases, re-ran only those 11 cases (`Resumed=489 | Pending=11`, routed via healthy `nvidia/nemotron-3.5-super-vl-120b-a12b` when `nemotron-3.5-lightning-30b-a3b` returned `400 DEGRADED`), and re-ran `code/evaluation/main.py` -> **`500 PASS` (`100.0%`) | `0 WARN` | `0 FAIL`**.




