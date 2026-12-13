"""Deterministic safety, financial, temporal cutoff, and citation guardrail verifier."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from .db import CampaignRepository
from .schemas import CampaignPlanRow, clean_num


def detect_request_intent(repo: CampaignRepository, request: Dict[str, str]) -> Dict[str, Any]:
    """Identify whether the request calls for analyzed A/B tests, a proposed test, or creative edits."""
    q = request["question"]
    q_low = q.lower()
    case_ab_rows = repo.get_ab_tests_for_case(request["case_id"], request["as_of"])
    case_ab_ids = sorted({r["comparison_id"] for r in case_ab_rows})

    expects_proposed_test = bool(
        re.search(
            r"\b(propose\b[^.?!]*\btest|future test|follow-up|controlled test|sketch[^.?!]*test|"
            r"draft[^.?!]*test|design[^.?!]*test|a/b design|testable sentence|next experiment|copy experiment|"
            r"delivery-message test|opening-shot test|opening edit for a future test|isolate the framing)\b",
            q_low,
        )
    )
    expects_creative_rec = bool(
        re.search(
            r"\b(opening-shot|opening edit|single opening|testable sentence|sentence about|copy experiment|"
            r"verification-message|delivery-message|framing claim|isolate the framing|creative brief|new creative|"
            r"rewrite|edit[^.?!]*copy|first line aimed|headline|caption|timestamp)\b",
            q_low,
        )
    )
    return {
        "case_ab_ids": case_ab_ids,
        "expects_analyzed_ab": len(case_ab_ids) > 0,
        "expects_proposed_test": expects_proposed_test,
        "expects_creative_rec": expects_creative_rec,
    }


def check_rationale_contradictions(
    plan: CampaignPlanRow, budget: float
) -> List[str]:
    """Detect direct contradictions between rationale text and allocations_json / unallocated_budget_usd."""
    errs: List[str] = []
    rat = (plan.rationale or "").strip()
    rat_low = rat.lower()
    alloc_sum = round(sum(float(a.allocation_usd) for a in plan.allocations), 2)
    unalloc = round(float(plan.unallocated_budget_usd), 2)

    if plan.allocations and alloc_sum > 0:
        zero_claim_pats = [
            r"\$0(?:\.00)?\s+allocated",
            r"allocat\w*\s+\$0(?:\.00)?\b",
            r"cannot\s+commit\s+the\s+remaining\s+\$?" + str(int(round(budget))),
            r"no\s+(?:additional\s+|eligible\s+)?(?:spend|budget|ad|placement)\s+(?:can\s+be\s+(?:definitively\s+)?allocated|is\s+allocated|can\s+be\s+funded)",
            r"(?:entire|full|all)\s+\$?" + str(int(round(budget))) + r"(?:\.00)?\s+(?:budget\s+)?(?:remains?|must\s+remain)\s+unallocated",
            r"allocation\s+is\s+not\s+feasible",
            r"wait\s+for\s+[^.]{0,80}settle\s+before\s+allocating",
        ]
        for pat in zero_claim_pats:
            if re.search(pat, rat_low):
                errs.append(
                    f"Rationale contradicts non-empty allocations_json (${clean_num(alloc_sum)} allocated) by claiming zero/infeasible allocation."
                )
                break

        # Check explicit unallocated dollar claims in rationale vs unallocated_budget_usd
        unalloc_claim_pats = [
            r"(?:leaving|leaves|remains?|remaining\s+unallocated(?:\s+budget)?(?:\s+is|\s+of)?|unallocated\s+budget\s+(?:remains?|is))\s+\$(\d+(?:\.\d+)?)\s*(?:unallocated)?",
            r"\$(\d+(?:\.\d+)?)\s+(?:of\s+the\s+\$\d+(?:\.\d+)?\s+budget\s+)?(?:remains?|must\s+remain)\s+unallocated",
        ]
        for pat in unalloc_claim_pats:
            for m in re.finditer(pat, rat_low):
                claimed = float(m.group(1))
                # Only flag if the match is explicitly about unallocated funds
                span_txt = rat_low[max(0, m.start() - 25): min(len(rat_low), m.end() + 25)]
                if "unallocated" in span_txt and abs(claimed - unalloc) > 0.5:
                    errs.append(
                        f"Rationale claims ${clean_num(claimed)} unallocated, contradicting unallocated_budget_usd=${clean_num(unalloc)}."
                    )
                    break

        # Ensure rationale references funded ad_variant_id (accepting 'ad_71' or 'ad 71')
        funded_ids = [a.ad_variant_id for a in plan.allocations]
        any_ad_mentioned = any(
            (aid.lower() in rat_low or aid.lower().replace("_", " ") in rat_low)
            for aid in funded_ids
        )
        if not any_ad_mentioned:
            errs.append(
                f"Rationale does not mention funded ad_variant_id(s) {funded_ids} from allocations_json."
            )
    else:
        if re.search(r"(?:allocate|allocating|allocated|commit|committing|fund|funding)\s+(?:the\s+full\s+)?\$[1-9]\d*", rat_low) and not re.search(
            r"cannot\s+(?:allocate|commit|fund)|not\s+(?:allocate|commit|fund)|unallocated|unable\s+to", rat_low
        ):
            errs.append(
                "Rationale claims a positive allocation even though allocations_json is empty."
            )

    return errs


def verify_campaign_plan(
    repo: CampaignRepository,
    request: Dict[str, str],
    plan: CampaignPlanRow,
    solved_ground_truth: Dict[str, Any],
) -> Tuple[bool, List[str]]:
    """
    Validate a candidate CampaignPlanRow against all hard safety and contract invariants.

    Asymmetric Safety Principle:
    The LLM cannot allocate funds to an ineligible scope, a peer ad, a placement failing or
    pending its secondary metric limit, exceed scope/ad spend caps, violate budget reconciliation,
    or cite nonexistent / post-`as_of` source_ids.
    """
    errors: List[str] = []
    cid = request["case_id"]
    as_of = request["as_of"]
    deadline = request["decision_deadline"]
    budget = round(float(request["budget_usd"]), 2)

    # 1. Budget reconciliation check
    alloc_sum = round(sum(float(a.allocation_usd) for a in plan.allocations), 2)
    unalloc = round(float(plan.unallocated_budget_usd), 2)
    if alloc_sum < -1e-9 or unalloc < -1e-9:
        errors.append(f"Negative budget amount detected: allocated={alloc_sum}, unallocated={unalloc}.")
    if abs((alloc_sum + unalloc) - budget) > 0.01:
        errors.append(
            f"Budget reconciliation failed: sum(allocations)={alloc_sum} + unallocated={unalloc} != budget_usd={budget}."
        )

    # 2. Scope eligibility, ad ownership, cap compliance, and secondary limit check
    scopes = {s["scope_id"]: s for s in repo.get_case_scopes(cid)}
    ad_limits = repo.get_ad_limits(list(scopes.keys()), as_of)
    dm_lookup = {(m.ad_variant_id, m.scope.scope_id): m for m in solved_ground_truth["decision_metrics"]}

    spend_by_scope: Dict[str, float] = {}
    seen_pairs: set[Tuple[str, str]] = set()
    for alloc in plan.allocations:
        aid = alloc.ad_variant_id
        sid = alloc.scope.scope_id
        amt = round(float(alloc.allocation_usd), 2)
        if amt <= 0:
            errors.append(f"Zero or negative allocation entry for ({aid}, {sid}): {amt}.")
        if (aid, sid) in seen_pairs:
            errors.append(f"Duplicate allocation entry for ({aid}, {sid}).")
        seen_pairs.add((aid, sid))

        sc = scopes.get(sid)
        if sc is None:
            errors.append(f"Allocated scope {sid} does not belong to {cid}.")
            continue
        if sc["eligible"] != 1:
            errors.append(f"Allocated scope {sid} is marked ineligible (eligible=0).")

        ad = repo.get_ad(aid)
        if ad is None or ad["campaign_id"] != request["campaign_id"] or ad["ad_source"] != "campaign":
            errors.append(f"Allocated ad {aid} is not a valid client campaign ad for {request['campaign_id']}.")

        dm = dm_lookup.get((aid, sid))
        if dm is None:
            errors.append(f"Allocated pair ({aid}, {sid}) has no historical delivery evidence by {as_of}.")
        else:
            if dm.primary.status not in ("confirmed", "projected"):
                errors.append(f"Allocated pair ({aid}, {sid}) has non-settled primary status '{dm.primary.status}'.")
            if dm.secondary.meets_limit is not True:
                errors.append(
                    f"Allocated pair ({aid}, {sid}) violates secondary limit protection (meets_limit={dm.secondary.meets_limit}, status={dm.secondary.status})."
                )

        # Ad-level cap check
        matching_lims = [
            l for l in ad_limits
            if l["scope_id"] == sid
            and l["ad_id"] == aid
            and l["reported_on"] <= as_of
            and l["effective_on"] <= deadline
            and "not approved" not in l["reason"].lower()
            and "next-cycle" not in l["reason"].lower()
        ]
        if matching_lims:
            matching_lims.sort(key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]), reverse=True)
            top_lim = matching_lims[0]
            if top_lim["max_spend_usd"] is not None and amt > float(top_lim["max_spend_usd"]) + 0.01:
                errors.append(f"Allocation ${amt} on ({aid}, {sid}) exceeds ad_limit {top_lim['limit_id']} cap ${top_lim['max_spend_usd']}.")

        spend_by_scope[sid] = round(spend_by_scope.get(sid, 0.0) + amt, 2)

    for sid, tot_sc_spend in spend_by_scope.items():
        sc = scopes.get(sid)
        if sc and sc["max_spend_usd"] is not None and tot_sc_spend > float(sc["max_spend_usd"]) + 0.01:
            errors.append(f"Total spend ${tot_sc_spend} in {sid} exceeds scope max_spend_usd ${sc['max_spend_usd']}.")

    # 2b. Reject empty allocations when eligible ads exist and no priced/quoted A/B test requires holding budget
    q_low = (request.get("question") or "").lower()
    has_priced_test_quote = bool(
        re.search(r"\$\d+|\bquote\b|\bper-arm\b|\bprice the test\b|\bcost of the test\b|\btest budget\b", q_low)
    )
    if not plan.allocations and solved_ground_truth.get("allocations") and not has_priced_test_quote:
        errors.append(
            "allocations_json is empty even though eligible settled ad(s) clear the secondary limit and no priced/quoted A/B test requires holding the rollout budget; fund the eligible rollout ad(s) and propose any unpriced test separately in comparisons_json."
        )

    # 2c. Placement-approval creative phrase check & signed reconciliation vs. operational dashboard check
    from .solver import (
        extract_placement_approval_phrase,
        is_operational_dashboard_report,
        score_ad_placement_clearance,
    )

    clearance_phrase = extract_placement_approval_phrase(request.get("question") or "")
    if clearance_phrase and plan.allocations:
        elig_dms = [
            m for m in solved_ground_truth["decision_metrics"]
            if m.secondary.meets_limit is True and m.primary.status in ("confirmed", "projected")
        ]
        if len(elig_dms) > 1:
            scores_by_ad = {
                m.ad_variant_id: score_ad_placement_clearance(clearance_phrase, repo.get_ad(m.ad_variant_id))
                for m in elig_dms
            }
            max_clear = max(scores_by_ad.values())
            min_clear = min(scores_by_ad.values())
            if max_clear > min_clear:
                for alloc in plan.allocations:
                    if scores_by_ad.get(alloc.ad_variant_id, -999) < max_clear:
                        errors.append(
                            f"Allocated ad {alloc.ad_variant_id} fails placement-approval creative requirement ('{clearance_phrase}'); fund the cleared creative instead."
                        )

    if plan.allocations:
        dels_for_case = repo.get_deliveries_for_scopes(list(scopes.keys()), as_of)
        outs_for_case = repo.get_outcome_reports([d["delivery_id"] for d in dels_for_case], as_of)
        outs_by_del: Dict[str, List[Dict[str, Any]]] = {}
        for o in outs_for_case:
            if o["event"] == request["success_event"]:
                outs_by_del.setdefault(o["delivery_id"], []).append(o)
        del_by_pair: Dict[Tuple[str, str], List[str]] = {}
        for d in dels_for_case:
            del_by_pair.setdefault((d["ad_id"], d["scope_id"]), []).append(d["delivery_id"])
        plan_dm_lookup = {(m.ad_variant_id, m.scope.scope_id): m for m in plan.decision_metrics}
        for alloc in plan.allocations:
            pair = (alloc.ad_variant_id, alloc.scope.scope_id)
            pm = plan_dm_lookup.get(pair)
            if pm is None or pm.qualifying_outcomes is None:
                continue
            for did in del_by_pair.get(pair, []):
                ev_rows = outs_by_del.get(did, [])
                dash_counts = {int(r["count"]) for r in ev_rows if is_operational_dashboard_report(r) and r["count"] is not None}
                signed_rows = [
                    r for r in ev_rows
                    if "signed" in (r.get("measurement_definition") or "").lower()
                    and not is_operational_dashboard_report(r)
                    and r["count"] is not None
                ]
                if dash_counts and signed_rows:
                    signed_cnt = int(signed_rows[0]["count"])
                    if int(pm.qualifying_outcomes) in dash_counts and int(pm.qualifying_outcomes) != signed_cnt:
                        errors.append(
                            f"Funded pair {pair} uses operational dashboard count {pm.qualifying_outcomes} instead of signed reconciliation count {signed_cnt} at as_of={as_of}."
                        )

    # 3. Citation provenance & `as_of` temporal leak check
    if not plan.evidence_refs:
        errors.append("evidence_refs_json cannot be empty.")
    for ev in plan.evidence_refs:
        ok, note = repo.verify_source_id_exists_at_cutoff(ev.source_id, as_of)
        if not ok:
            errors.append(f"Invalid or post-cutoff evidence source_id '{ev.source_id}' ({note}) at as_of={as_of}.")

    for cr in plan.creative_recommendations:
        if cr.ad_variant_id is not None and repo.get_ad(cr.ad_variant_id) is None:
            errors.append(f"Creative recommendation references unknown ad_variant_id '{cr.ad_variant_id}'.")
        if cr.source_id:
            ok, note = repo.verify_source_id_exists_at_cutoff(cr.source_id, as_of)
            if not ok:
                errors.append(f"Creative recommendation cites invalid/post-cutoff source_id '{cr.source_id}' ({note}).")

    # 4. Comparison contract & feasibility consistency check
    for comp in plan.comparisons:
        if comp.status == "analyzed":
            if not comp.comparison_id:
                errors.append("Analyzed comparison must include its recorded comparison_id (e.g. 'ab-test_01').")
            else:
                ok, note = repo.verify_source_id_exists_at_cutoff(comp.comparison_id, as_of)
                if not ok:
                    errors.append(f"Analyzed comparison '{comp.comparison_id}' invalid or reported after {as_of} ({note}).")
            if not comp.finding:
                errors.append(f"Analyzed comparison '{comp.comparison_id}' is missing a 'finding' summary.")
        elif comp.status == "proposed":
            if not comp.decision_rule:
                errors.append("Proposed A/B comparison must specify a 'decision_rule'.")
            if comp.estimated_cost_usd is not None:
                if comp.available_for_test_usd is None or abs(float(comp.available_for_test_usd) - unalloc) > 0.01:
                    errors.append(
                        f"Proposed comparison available_for_test_usd ({comp.available_for_test_usd}) must match rollout unallocated_budget_usd ({clean_num(unalloc)})."
                    )
                expected_fits = float(comp.estimated_cost_usd) <= unalloc + 1e-9
                if comp.fits_budget is not expected_fits:
                    errors.append(
                        f"Proposed comparison fits_budget={comp.fits_budget} contradicts estimated_cost_usd={comp.estimated_cost_usd} vs available={unalloc}."
                    )

    # 4b. Request-intent & case-scoped A/B completeness checks
    intent = detect_request_intent(repo, request)
    analyzed_ids = {c.comparison_id for c in plan.comparisons if c.status == "analyzed" and c.comparison_id}
    proposed_comps = [c for c in plan.comparisons if c.status == "proposed"]

    for expected_cid in intent["case_ab_ids"]:
        if expected_cid not in analyzed_ids:
            errors.append(
                f"Case {cid} has completed comparison '{expected_cid}' visible by {as_of}; include it in comparisons with status='analyzed' and exact arm findings."
            )
    for got_cid in analyzed_ids:
        if got_cid not in intent["case_ab_ids"]:
            errors.append(
                f"Analyzed comparison '{got_cid}' does not belong to {cid}'s deliveries; remove foreign-case comparison."
            )
    if intent["expects_proposed_test"] and not proposed_comps:
        errors.append(
            "Request explicitly asks to propose or design a follow-up test/experiment; include a status='proposed' entry in comparisons with arms, varied, held_fixed, and decision_rule."
        )
    if intent["expects_creative_rec"] and not plan.creative_recommendations:
        errors.append(
            "Request explicitly asks for a creative edit, testable line, visual change, or timestamped opening recommendation; populate creative_recommendations with ad_variant_id, element, proposed_change, and reference."
        )

    # 5. Rationale quality, non-emptiness, and allocation-consistency check
    rat = (plan.rationale or "").strip()
    if len(rat) < 25:
        errors.append("Rationale is too short or generic; must concretely explain the decision, numbers, and limits.")
    else:
        errors.extend(check_rationale_contradictions(plan, budget))

    return (len(errors) == 0), errors
