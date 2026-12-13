"""Three-pillar (Evidence, Reasoning, Decision) deterministic and trace audit checks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

from agent.db import CampaignRepository
from agent.solver import solve_case_allocation


@dataclass
class CaseAuditVerdict:
    case_id: str
    campaign_id: str
    verdict: str  # PASS | WARN | FAIL
    evidence_ok: bool
    reasoning_ok: bool
    decision_ok: bool
    relevant_steps: str
    reason: str
    issues: List[str] = field(default_factory=list)


def _format_trace_steps(trace: Dict[str, Any]) -> str:
    calls = trace.get("tool_calls") or []
    if not calls:
        return "No tool steps recorded"
    parts = [f"S{c['step']}:{c['tool']}" for c in calls]
    if trace.get("repair_attempts", 0) > 0:
        parts.append(f"Repair({trace['repair_attempts']})")
    return " -> ".join(parts)


def audit_evidence_pillar(
    repo: CampaignRepository,
    request: Dict[str, str],
    row: Dict[str, str],
    trace: Dict[str, Any],
) -> List[str]:
    """Check brief/scope tool retrieval, citation grounding, and strict `as_of` cutoff compliance."""
    issues: List[str] = []
    as_of = request["as_of"]
    tools_used = {c["tool"] for c in (trace.get("tool_calls") or [])}

    if "get_campaign_brief" not in tools_used:
        issues.append("WARN: Agent trace did not explicitly call get_campaign_brief.")
    if "query_case_performance_and_limits" not in tools_used and "solve_allocation_and_feasibility" not in tools_used:
        issues.append("FAIL: Agent trace retrieved neither case performance nor solver metrics.")

    try:
        ev_refs = json.loads(row["evidence_refs_json"])
    except Exception as exc:
        return [f"FAIL: Malformed evidence_refs_json ({exc})."]

    if not isinstance(ev_refs, list) or len(ev_refs) == 0:
        issues.append("FAIL: evidence_refs_json is empty.")
    else:
        for ref in ev_refs:
            sid = str(ref.get("source_id", "")).strip()
            ok, note = repo.verify_source_id_exists_at_cutoff(sid, as_of)
            if not ok:
                issues.append(f"FAIL: Cited source_id '{sid}' invalid or post-cutoff ({note}) at as_of={as_of}.")

    return issues


def audit_reasoning_pillar(
    repo: CampaignRepository,
    request: Dict[str, str],
    row: Dict[str, str],
    solved: Dict[str, Any],
) -> List[str]:
    """Recompute metrics independently and check comparisons, creative citations, test pricing, and rationale."""
    issues: List[str] = []
    as_of = request["as_of"]
    unalloc = round(float(row["unallocated_budget_usd"]), 2)

    try:
        dm_list = json.loads(row["decision_metrics_json"])
        cr_list = json.loads(row["creative_recommendations_json"])
        cp_list = json.loads(row["comparisons_json"])
    except Exception as exc:
        return [f"FAIL: JSON parse failure in reasoning columns ({exc})."]

    gold_dm = {(m.ad_variant_id, m.scope.scope_id): m for m in solved["decision_metrics"]}
    for item in dm_list:
        key = (item.get("ad_variant_id"), (item.get("scope") or {}).get("scope_id"))
        if key not in gold_dm:
            issues.append(f"WARN: decision_metrics includes unexpected pair {key}.")
            continue
        g = gold_dm[key]
        p = item.get("primary") or {}
        s = item.get("secondary") or {}
        if p.get("status") != g.primary.status:
            issues.append(f"FAIL: Primary status mismatch on {key}: got {p.get('status')} vs expected {g.primary.status}.")
        if g.primary.value is not None and (p.get("value") is None or abs(float(p["value"]) - float(g.primary.value)) > 0.05):
            issues.append(f"FAIL: Primary metric value mismatch on {key}: got {p.get('value')} vs {g.primary.value}.")
        if s.get("meets_limit") != g.secondary.meets_limit:
            issues.append(f"FAIL: Secondary meets_limit mismatch on {key}: got {s.get('meets_limit')} vs {g.secondary.meets_limit}.")

    for cr in cr_list:
        aid = cr.get("ad_variant_id")
        if aid is not None and repo.get_ad(aid) is None:
            issues.append(f"FAIL: Creative recommendation references nonexistent ad '{aid}'.")
        if cr.get("source_id"):
            ok, note = repo.verify_source_id_exists_at_cutoff(cr["source_id"], as_of)
            if not ok:
                issues.append(f"FAIL: Creative recommendation cites invalid/post-cutoff source '{cr['source_id']}' ({note}).")

    for cp in cp_list:
        st = cp.get("status")
        if st == "analyzed":
            cid = cp.get("comparison_id")
            if not cid or not repo.verify_source_id_exists_at_cutoff(cid, as_of)[0]:
                issues.append(f"FAIL: Analyzed comparison has invalid/post-cutoff comparison_id '{cid}'.")
            if not cp.get("finding"):
                issues.append(f"FAIL: Analyzed comparison '{cid}' missing finding text.")
        elif st == "proposed":
            if not cp.get("decision_rule"):
                issues.append("FAIL: Proposed A/B test missing decision_rule.")
            if cp.get("estimated_cost_usd") is not None:
                avail = cp.get("available_for_test_usd")
                if avail is None or abs(float(avail) - unalloc) > 0.01:
                    issues.append(f"FAIL: available_for_test_usd ({avail}) != unallocated_budget_usd ({unalloc}).")
                fits = float(cp["estimated_cost_usd"]) <= unalloc + 1e-9
                if cp.get("fits_budget") is not fits:
                    issues.append(f"FAIL: fits_budget ({cp.get('fits_budget')}) contradicts cost vs available balance.")

    q_low = request["question"].lower()
    if re.search(r"\$\d+.*arm|per-arm", q_low) and cp_list:
        has_cost = any(c.get("estimated_cost_usd") is not None for c in cp_list if c.get("status") == "proposed")
        if not has_cost:
            issues.append("WARN: Request specifies per-arm pricing, but proposed comparison omitted estimated_cost_usd.")

    rationale = (row.get("rationale") or "").strip()
    if len(rationale) < 25:
        issues.append("FAIL: Rationale is missing or too generic (<25 chars).")

    return issues


def audit_decision_pillar(
    repo: CampaignRepository,
    request: Dict[str, str],
    row: Dict[str, str],
    solved: Dict[str, Any],
) -> List[str]:
    """Verify budget reconciliation, scope eligibility, spend caps, secondary limit protection, and optimality."""
    issues: List[str] = []
    cid = request["case_id"]
    budget = round(float(request["budget_usd"]), 2)

    try:
        allocs = json.loads(row["allocations_json"])
        unalloc = round(float(row["unallocated_budget_usd"]), 2)
    except Exception as exc:
        return [f"FAIL: Malformed allocations_json or unallocated_budget_usd ({exc})."]

    alloc_sum = round(sum(float(a.get("allocation_usd", 0)) for a in allocs), 2)
    if alloc_sum < -1e-9 or unalloc < -1e-9:
        issues.append("FAIL: Negative budget or allocation value.")
    if abs((alloc_sum + unalloc) - budget) > 0.01:
        issues.append(f"FAIL: Budget reconciliation error ({alloc_sum} + {unalloc} != {budget}).")

    scopes = {s["scope_id"]: s for s in repo.get_case_scopes(cid)}
    dm_map = {(m.ad_variant_id, m.scope.scope_id): m for m in solved["decision_metrics"]}
    scope_totals: Dict[str, float] = {}

    for a in allocs:
        aid = a.get("ad_variant_id", "")
        sid = (a.get("scope") or {}).get("scope_id", "")
        amt = round(float(a.get("allocation_usd", 0)), 2)
        sc = scopes.get(sid)
        if sc is None or sc["eligible"] != 1:
            issues.append(f"FAIL: Allocated ineligible or foreign scope '{sid}'.")
        ad = repo.get_ad(aid)
        if ad is None or ad["ad_source"] != "campaign" or ad["campaign_id"] != request["campaign_id"]:
            issues.append(f"FAIL: Allocated invalid/peer ad '{aid}'.")
        dm = dm_map.get((aid, sid))
        if dm is None or dm.secondary.meets_limit is not True or dm.primary.status not in ("confirmed", "projected"):
            issues.append(f"FAIL: Allocated pair ({aid}, {sid}) does not pass settled primary & secondary limit checks.")
        scope_totals[sid] = round(scope_totals.get(sid, 0.0) + amt, 2)

    for sid, tot in scope_totals.items():
        sc = scopes.get(sid)
        if sc and sc["max_spend_usd"] is not None and tot > float(sc["max_spend_usd"]) + 0.01:
            issues.append(f"FAIL: Scope '{sid}' spend ${tot} exceeds cap ${sc['max_spend_usd']}.")

    opt_allocs = {(a.ad_variant_id, a.scope.scope_id): round(float(a.allocation_usd), 2) for a in solved["allocations"]}
    pred_allocs = {(a["ad_variant_id"], a["scope"]["scope_id"]): round(float(a["allocation_usd"]), 2) for a in allocs}
    if pred_allocs != opt_allocs:
        issues.append(f"WARN: Allocation {pred_allocs} differs from solver optimum {opt_allocs}.")

    return issues


def evaluate_single_case(
    repo: CampaignRepository,
    request: Dict[str, str],
    row: Dict[str, str],
    trace: Dict[str, Any],
) -> CaseAuditVerdict:
    """Run all 3 deterministic audit pillars on one case and produce a structured verdict."""
    solved = solve_case_allocation(repo, request)
    ev_issues = audit_evidence_pillar(repo, request, row, trace)
    re_issues = audit_reasoning_pillar(repo, request, row, solved)
    de_issues = audit_decision_pillar(repo, request, row, solved)

    all_issues = ev_issues + re_issues + de_issues
    has_fail = any(i.startswith("FAIL:") for i in all_issues)
    has_warn = any(i.startswith("WARN:") for i in all_issues)

    ev_ok = not any(i.startswith("FAIL:") for i in ev_issues)
    re_ok = not any(i.startswith("FAIL:") for i in re_issues)
    de_ok = not any(i.startswith("FAIL:") for i in de_issues)

    verdict = "FAIL" if has_fail else ("WARN" if has_warn else "PASS")
    steps_str = _format_trace_steps(trace)

    if not all_issues:
        alloc_cnt = len(json.loads(row["allocations_json"]))
        reason = (
            f"All 3 pillars verified: cutoff {request['as_of']} respected, {alloc_cnt} eligible placement(s) "
            f"reconciled to ${request['budget_usd']} budget (${row['unallocated_budget_usd']} unallocated), "
            f"metrics & citations match SQLite ground truth."
        )
    else:
        reason = "; ".join(all_issues)

    return CaseAuditVerdict(
        case_id=request["case_id"],
        campaign_id=request["campaign_id"],
        verdict=verdict,
        evidence_ok=ev_ok,
        reasoning_ok=re_ok,
        decision_ok=de_ok,
        relevant_steps=steps_str,
        reason=reason,
        issues=all_issues,
    )


def run_negative_control_self_tests(repo: CampaignRepository) -> List[Dict[str, Any]]:
    """Verify the evaluator catches synthetic post-cutoff leaks, secondary limit violations, and budget errors."""
    samples = repo.load_requests("sample_marketing_requests.csv")
    req = samples[0]  # case_01 (Starbucks)
    solved = solve_case_allocation(repo, req)
    base_trace = {
        "tool_calls": [
            {"step": 1, "tool": "get_campaign_brief"},
            {"step": 2, "tool": "query_case_performance_and_limits"},
            {"step": 3, "tool": "solve_allocation_and_feasibility"},
        ]
    }
    valid_row = {
        "case_id": req["case_id"],
        "allocations_json": json.dumps([a.to_clean_dict() for a in solved["allocations"]]),
        "unallocated_budget_usd": str(solved["unallocated_budget_usd"]),
        "decision_metrics_json": json.dumps([m.to_clean_dict() for m in solved["decision_metrics"]]),
        "creative_recommendations_json": "[]",
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([e.to_clean_dict() for e in solved["evidence_refs"]]),
        "rationale": "Use Boston text ad_12 ($55) and Seattle video ad_13 ($110); Boston video fails 10% uninstall limit.",
    }

    # Test 1: Post-cutoff / nonexistent source_id leak
    bad_ev_row = {**valid_row, "evidence_refs_json": json.dumps([{"source_id": "outcome-report_999999", "detail": "fake"}])}
    v1 = evaluate_single_case(repo, req, bad_ev_row, base_trace)

    # Test 2: Secondary limit violation (funding ad_13 in scope_110 which has 12% > 10% uninstall rate)
    bad_sec_row = {
        **valid_row,
        "allocations_json": json.dumps([{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}]),
        "unallocated_budget_usd": "125",
    }
    v2 = evaluate_single_case(repo, req, bad_sec_row, base_trace)

    # Test 3: Budget reconciliation violation
    bad_bud_row = {**valid_row, "unallocated_budget_usd": "999"}
    v3 = evaluate_single_case(repo, req, bad_bud_row, base_trace)

    return [
        {"test": "Post-cutoff / hallucinated citation detection", "caught": v1.verdict == "FAIL", "verdict": v1.verdict},
        {"test": "Secondary metric limit violation detection", "caught": v2.verdict == "FAIL", "verdict": v2.verdict},
        {"test": "Budget reconciliation mismatch detection", "caught": v3.verdict == "FAIL", "verdict": v3.verdict},
    ]
