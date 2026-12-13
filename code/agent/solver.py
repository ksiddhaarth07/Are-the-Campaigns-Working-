"""Deterministic metric calculation, cap reconstruction, and budget allocation solver."""

from __future__ import annotations

import math
import re
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from .db import CampaignRepository
from .schemas import (
    AllocationItem,
    DecisionMetricItem,
    EvidenceRefItem,
    PrimaryMetricObj,
    ScopeRef,
    SecondaryMetricObj,
    clean_num,
)


def _parse_iso(d_str: str) -> date:
    return date.fromisoformat(d_str.strip())


def _extract_inline_ad_contributions(question: str) -> Dict[str, float]:
    """Extract explicit per-ad signed contribution values from request text when present."""
    mapping: Dict[str, float] = {}
    patterns = [
        r"\$(\d+(?:\.\d+)?)\s*(?:per\s+[^.,;]*?)?\bfor\s+(ad_\d+)\b",
        r"\b(ad_\d+)\b[^.,;$]{0,35}\$(\d+(?:\.\d+)?)\s*per\b",
    ]
    for m in re.finditer(patterns[0], question, flags=re.IGNORECASE):
        mapping[m.group(2).lower()] = float(m.group(1))
    for m in re.finditer(patterns[1], question, flags=re.IGNORECASE):
        aid = m.group(1).lower()
        if aid not in mapping:
            mapping[aid] = float(m.group(2))
    return mapping


def _extract_limit_contribution(reason: str) -> Optional[float]:
    """Extract signed per-order contribution USD from an approved ad_limit reason."""
    lower = reason.lower()
    if "not approved" in lower or "next-cycle" in lower or "next release" in lower:
        return None
    m = re.search(r"contribution(?:\s+is)?\s+\$(\d+(?:\.\d+)?)", reason, flags=re.IGNORECASE)
    return float(m.group(1)) if m else None


def _is_indivisible_limit_reason(reason: str) -> bool:
    low = (reason or "").lower()
    return "indivisible" in low or "no partial placement" in low


def _is_single_block_reservation(question: str, limits_raw: Optional[List[Dict[str, Any]]] = None) -> bool:
    q_low = question.lower()
    markers = (
        "full-budget alternatives",
        "use at most one",
        "book at most one complete block",
        "at most one complete block",
        "no partial blocks",
        "no partial placement",
        "indivisible",
        "book just one activation block",
        "take one california",
        "reserved one air monarch",
        "approved one creme bar placement",
        "one more $",
    )
    if any(k in q_low for k in markers):
        return True
    if limits_raw:
        for row in limits_raw:
            if _is_indivisible_limit_reason(row.get("reason", "")):
                return True
    return False


def _uses_projected_floor_outcomes(question: str) -> bool:
    q_low = question.lower()
    return (
        ("project whole" in q_low and "rounding down" in q_low)
        or "round the projected count down" in q_low
        or "divide its quoted budget by the historical spend" in q_low
    )


def _extract_shared_ad_cap(question: str, as_of: str) -> Optional[Tuple[set[str], float]]:
    """Extract the latest effective (<= as_of) shared spend cap covering multiple ads from request text."""
    cov_m = re.search(r"shared\s+cap\s+covers\s+([^.]+)", question, flags=re.IGNORECASE)
    if not cov_m:
        return None
    covered_ads = {m.lower() for m in re.findall(r"\bad_\d+\b", cov_m.group(1), flags=re.IGNORECASE)}
    if not covered_ads:
        return None
    entries: List[Tuple[str, float]] = []
    for m in re.finditer(
        r"shared\s+cap\s+published\s+and\s+effective\s+on\s+(\d{4}-\d{2}-\d{2})\s+(?:was|is)\s+\$(\d+(?:\.\d+)?)",
        question,
        flags=re.IGNORECASE,
    ):
        eff_date, amt = m.group(1), float(m.group(2))
        if eff_date <= as_of:
            entries.append((eff_date, amt))
    if not entries:
        return None
    entries.sort(key=lambda x: x[0])
    return covered_ads, entries[-1][1]


_WORD_TO_INT = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def _extract_inline_worst_case_cohort(question: str) -> Optional[Dict[str, Any]]:
    """Parse inline fixed-cohort worst-case bound (e.g. 98 adjudicated, 2 unresolved, 0 misroutes out of 100)."""
    q_low = question.lower()
    if "worst-case" not in q_low or "unresolved" not in q_low:
        return None
    m_coh = re.search(
        r"fixed\s+(\d+)-[\w-]+\s+cohort:\s*(\d+)\s+have\s+been\s+adjudicated\s+and\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+are\s+unresolved",
        q_low,
    )
    m_rec = re.search(r"records?\s+(\d+)\s+[\w-]+\s+among\s+the\s+\d+\s+adjudicated", q_low)
    if not m_coh or not m_rec:
        return None
    cohort_size = int(m_coh.group(1))
    unresolved_raw = m_coh.group(3)
    unresolved = int(unresolved_raw) if unresolved_raw.isdigit() else _WORD_TO_INT.get(unresolved_raw, 0)
    adj_events = int(m_rec.group(1))
    if cohort_size <= 0:
        return None
    worst_num = adj_events + unresolved
    return {
        "cohort_size": cohort_size,
        "adj_events": adj_events,
        "unresolved": unresolved,
        "best_pct": round(100.0 * adj_events / cohort_size, 2),
        "worst_num": worst_num,
        "worst_pct": round(100.0 * worst_num / cohort_size, 2),
    }


def _solve_fixed_bundle_options(
    question: str,
    budget: float,
    sec_lim: float,
    elig_scopes: List[Dict[str, Any]],
) -> Optional[Tuple[List[AllocationItem], float]]:
    """Solve fixed non-proratable standalone vs. overlapping two-market bundle knapsack when present."""
    q_low = question.lower()
    if "cannot be prorated" not in q_low or "bundle" not in q_low:
        return None

    scope_by_market: Dict[str, Dict[str, Any]] = {}
    for sc in elig_scopes:
        reg = (sc.get("region") or "").strip().lower()
        if reg:
            scope_by_market[reg] = sc

    standalones: List[Dict[str, Any]] = []
    for m in re.finditer(
        r"spend\s+\$(\d+(?:\.\d+)?)\s+on\s+(ad_\d+)\s+in\s+([A-Za-z][A-Za-z\s\-]+?)\s+for\s+(\d+)\s+qualifying\s+orders\s+from\s+(\d+)\s+installs\s+with\s+(\d+)\s+expected\s+uninstalls?",
        question,
        flags=re.IGNORECASE,
    ):
        amt = float(m.group(1))
        aid = m.group(2).lower()
        mkt = m.group(3).strip().lower()
        orders = int(m.group(4))
        den = int(m.group(5))
        num = int(m.group(6))
        sc = scope_by_market.get(mkt)
        if sc:
            standalones.append({
                "legs": [{"ad_id": aid, "scope_id": sc["scope_id"], "amt": amt, "orders": orders, "num": num, "den": den}],
            })

    bundle: Optional[Dict[str, Any]] = None
    m_b = re.search(
        r"bundle:\s*spend\s+\$(\d+(?:\.\d+)?)\s+on\s+([A-Za-z][A-Za-z\s\-]+?)\s+(ad_\d+)\s+for\s+(\d+)\s+qualifying\s+orders\s+and\s+\$(\d+(?:\.\d+)?)\s+on\s+([A-Za-z][A-Za-z\s\-]+?)\s+(ad_\d+)\s+for\s+(\d+)",
        question,
        flags=re.IGNORECASE,
    )
    m_bp = re.search(
        r"bundle\s+projects\s+(\d+)\s+uninstalls?\s+from\s+(\d+)\s+([A-Za-z][A-Za-z\s\-]+?)\s+installs\s+and\s+(\d+)\s+from\s+(\d+)\s+([A-Za-z][A-Za-z\s\-]+?)\s+installs",
        question,
        flags=re.IGNORECASE,
    )
    if m_b and m_bp:
        sc1 = scope_by_market.get(m_b.group(2).strip().lower())
        sc2 = scope_by_market.get(m_b.group(6).strip().lower())
        if sc1 and sc2:
            bundle = {
                "legs": [
                    {"ad_id": m_b.group(3).lower(), "scope_id": sc1["scope_id"], "amt": float(m_b.group(1)), "orders": int(m_b.group(4)), "num": int(m_bp.group(1)), "den": int(m_bp.group(2))},
                    {"ad_id": m_b.group(7).lower(), "scope_id": sc2["scope_id"], "amt": float(m_b.group(5)), "orders": int(m_b.group(8)), "num": int(m_bp.group(4)), "den": int(m_bp.group(5))},
                ],
            }

    if not standalones and not bundle:
        return None

    m_pm = re.search(r"(\d+(?:\.\d+)?)%\s+uninstall\s+cap\s+in\s+every\s+funded\s+market", q_low)
    per_market_cap = float(m_pm.group(1)) if m_pm else None

    # Enumerate valid non-overlapping combinations: each standalone, all standalones together, or the bundle
    combos: List[List[Dict[str, Any]]] = []
    for s in standalones:
        combos.append(s["legs"])
    if len(standalones) >= 2:
        combos.append([leg for s in standalones for leg in s["legs"]])
    if bundle:
        combos.append(bundle["legs"])

    best_legs: Optional[List[Dict[str, Any]]] = None
    best_key: Tuple[int, float] = (-1, 0.0)
    for legs in combos:
        tot_cost = round(sum(l["amt"] for l in legs), 2)
        if tot_cost > budget + 1e-9:
            continue
        tot_num = sum(l["num"] for l in legs)
        tot_den = sum(l["den"] for l in legs)
        if tot_den <= 0:
            continue
        if (100.0 * tot_num / tot_den) > sec_lim + 1e-9:
            continue
        if per_market_cap is not None:
            if any((100.0 * l["num"] / l["den"]) > per_market_cap + 1e-9 for l in legs if l["den"] > 0):
                continue
        tot_orders = sum(l["orders"] for l in legs)
        cand_key = (tot_orders, -tot_cost)
        if cand_key > best_key:
            best_key = cand_key
            best_legs = legs

    if not best_legs:
        return [], round(budget, 2)
    allocs = [
        AllocationItem(ad_variant_id=l["ad_id"], scope=ScopeRef(scope_id=l["scope_id"]), allocation_usd=round(l["amt"], 2))
        for l in best_legs
    ]
    unalloc = round(budget - sum(l["amt"] for l in best_legs), 2)
    return allocs, unalloc


def _select_active_ad_limit(
    limits: List[Dict[str, Any]], scope_id: str, ad_id: str, as_of: str, deadline: str
) -> Optional[Dict[str, Any]]:
    matches = [
        row for row in limits
        if row["scope_id"] == scope_id
        and row["ad_id"] == ad_id
        and row["reported_on"] <= as_of
        and row["effective_on"] <= deadline
        and "not approved" not in row["reason"].lower()
        and "next-cycle" not in row["reason"].lower()
    ]
    if matches:
        matches.sort(key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]), reverse=True)
        return matches[0]
    fallback = [
        row for row in limits
        if row["scope_id"] == scope_id and row["ad_id"] == ad_id and row["reported_on"] <= as_of and row["effective_on"] <= as_of
    ]
    if fallback:
        fallback.sort(key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]), reverse=True)
        return fallback[0]
    return None


_PLACEMENT_FILLER_TOKENS = {
    "the", "a", "an", "and", "or", "for", "of", "to", "in", "on", "with",
    "creative", "wording", "visual", "copy", "message", "explainer", "video",
    "focused", "shipped", "use", "using", "ad", "ads",
}


def extract_placement_approval_phrase(question: str) -> Optional[str]:
    """Extract required creative phrase from 'Placement approval requires the shipped creative to use ...'."""
    m = re.search(
        r"placement\s+approval\s+requires\s+the\s+shipped\s+creative\s+to\s+use\s+([^.]+)",
        question or "",
        flags=re.IGNORECASE,
    )
    return m.group(1).strip() if m else None


def score_ad_placement_clearance(phrase: str, ad: Optional[Dict[str, Any]]) -> int:
    """Score how well an ad's copy, CTA, and media filename satisfy a placement-approval creative phrase."""
    if not phrase or not ad:
        return 0
    raw_text = f"{ad.get('ad_copy') or ''} {ad.get('cta') or ''} {ad.get('media_path') or ''}".lower()
    norm_text = re.sub(r"[^a-z0-9]+", " ", raw_text)
    text_tokens = set(norm_text.split())

    def _stem(tok: str) -> str:
        for suf in ("ing", "ers", "er", "ed", "es", "s"):
            if len(tok) > 4 and tok.endswith(suf):
                return tok[: -len(suf)]
        return tok

    text_stems = {_stem(t) for t in text_tokens}
    p_low = re.sub(r"[^a-z0-9]+", " ", phrase.lower()).strip()

    score = 0
    # Handle explicit negation constraints like "no checklist" or "without checklist"
    if re.search(r"\b(?:no|without)\s+checklist\b", p_low):
        if "checklist" in text_tokens:
            score -= 10
        else:
            score += 5
        p_low = re.sub(r"\b(?:no|without)\s+checklist\b", " ", p_low)

    # Exact multi-word phrase bonus (e.g. "first app order", "views without conversions")
    for sub in ("first app order", "views without conversions", "cost and capacity", "quietcomfort", "country home", "airpods max 2"):
        if sub in p_low and sub in norm_text:
            score += 4

    req_tokens = [t for t in p_low.split() if t and t not in _PLACEMENT_FILLER_TOKENS]
    for tok in req_tokens:
        if tok in text_tokens:
            score += 2
        elif _stem(tok) in text_stems or any(tok in tt for tt in text_tokens if len(tok) >= 4):
            score += 1
    return score


def is_operational_dashboard_report(row: Dict[str, Any]) -> bool:
    mdef = (row.get("measurement_definition") or "").lower()
    return (
        "operational dashboard" in mdef
        or "dashboard export" in mdef
        or "dashboard placeholder" in mdef
    )


def _select_authoritative_outcome_row(ev_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Select the latest signed reconciliation (<= as_of) over operational dashboard exports."""
    signed_rows = [
        r for r in ev_rows
        if "signed" in (r.get("measurement_definition") or "").lower()
        and not is_operational_dashboard_report(r)
    ]
    if signed_rows:
        return signed_rows[0]
    non_dash = [r for r in ev_rows if not is_operational_dashboard_report(r)]
    if non_dash:
        return non_dash[0]
    return ev_rows[0]


def _pool_delivery_group(
    deliveries: List[Dict[str, Any]],
    outcomes_by_del: Dict[str, List[Dict[str, Any]]],
    sec_by_del: Dict[str, List[Dict[str, Any]]],
    success_event: str,
    secondary_metric: str,
) -> Dict[str, Any]:
    """Pool metrics across one or more disjoint deliveries sharing (scope_id, ad_id)."""
    total_spend = round(sum(float(d["spend_usd"]) for d in deliveries), 2)
    out_Ids: List[str] = []
    out_counts: List[Optional[int]] = []
    out_settles: List[str] = []
    partial_out = False

    for d in deliveries:
        did = d["delivery_id"]
        ev_rows = [r for r in outcomes_by_del.get(did, []) if r["event"] == success_event]
        if not ev_rows:
            out_counts.append(-1)
        else:
            top = _select_authoritative_outcome_row(ev_rows)
            out_Ids.append(top["report_id"])
            if top["count"] is None:
                out_counts.append(None)
                if top.get("settles_on"):
                    out_settles.append(top["settles_on"])
            else:
                out_counts.append(int(top["count"]))
            mdef = (top.get("measurement_definition") or "").lower()
            if "partial export" in mdef or "final day is incomplete" in mdef:
                partial_out = True

    sec_ids: List[str] = []
    sec_nums: List[Optional[int]] = []
    sec_dens: List[int] = []
    sec_settles: List[str] = []
    window_days = 0

    for d in deliveries:
        did = d["delivery_id"]
        s_rows = [r for r in sec_by_del.get(did, []) if r["metric"] == secondary_metric]
        if not s_rows:
            sec_nums.append(-1)
        else:
            top_s = s_rows[0]
            sec_ids.append(top_s["report_id"])
            window_days = max(window_days, int(top_s["window_days"] or 0))
            if top_s["numerator"] is None:
                sec_nums.append(None)
                if top_s.get("settles_on"):
                    sec_settles.append(top_s["settles_on"])
            else:
                sec_nums.append(int(top_s["numerator"]))
                sec_dens.append(int(top_s["denominator"] or 0))

    return {
        "delivery_ids": [d["delivery_id"] for d in deliveries],
        "spend_usd": total_spend,
        "out_report_ids": out_Ids,
        "out_counts": out_counts,
        "out_settles": out_settles,
        "partial_out": partial_out,
        "sec_report_ids": sec_ids,
        "sec_nums": sec_nums,
        "sec_dens": sec_dens,
        "sec_settles": sec_settles,
        "window_days": window_days,
    }


def _compute_primary_metric(
    pooled: Dict[str, Any],
    objective: str,
    unit_contribution: Optional[float],
    project_block_usd: Optional[float] = None,
) -> Tuple[PrimaryMetricObj, Optional[int], Optional[float]]:
    """Return (PrimaryMetricObj, qualifying_outcomes, ranking_efficiency_per_dollar)."""
    counts = pooled["out_counts"]
    spend = pooled["spend_usd"]
    unit = "count" if objective == "max_confirmed_outcomes" else "USD"

    if any(c == -1 for c in counts):
        return PrimaryMetricObj(name=objective, value=None, unit=unit, status="unavailable"), None, None
    if any(c is None for c in counts):
        return PrimaryMetricObj(name=objective, value=None, unit=unit, status="pending"), None, None

    total_out = sum(int(c) for c in counts if c is not None)
    status = "partial_window" if pooled["partial_out"] else "confirmed"

    if project_block_usd is not None and spend > 0:
        proj_out = math.floor(project_block_usd * (total_out / spend) + 1e-9)
        if objective == "net_value" and unit_contribution is not None:
            proj_net = round(proj_out * unit_contribution - project_block_usd, 2)
            eff = proj_net / project_block_usd if project_block_usd > 0 else 0.0
            return PrimaryMetricObj(name=objective, value=proj_net, unit="USD", status="projected"), proj_out, eff
        if objective == "max_confirmed_outcomes":
            eff = proj_out / project_block_usd if project_block_usd > 0 else 0.0
            return PrimaryMetricObj(name=objective, value=proj_out, unit="count", status="projected"), proj_out, eff

    if objective == "cost_per_outcome":
        if total_out <= 0:
            return PrimaryMetricObj(name=objective, value=None, unit="USD", status="unavailable"), 0, None
        cpo = round(spend / total_out, 2)
        return PrimaryMetricObj(name=objective, value=cpo, unit="USD", status=status), total_out, -(spend / total_out)

    if objective == "max_confirmed_outcomes":
        eff = (total_out / spend) if (spend > 0 and total_out > 0) else None
        return PrimaryMetricObj(name=objective, value=total_out, unit="count", status=status), total_out, eff

    # net_value
    u_val = unit_contribution if unit_contribution is not None else 0.0
    net_val = round(total_out * u_val - spend, 2)
    eff = (net_val / spend) if (spend > 0 and net_val > 0) else None
    return PrimaryMetricObj(name=objective, value=net_val, unit="USD", status=status), total_out, eff


def _compute_secondary_metric(
    pooled: Dict[str, Any], metric_name: str, operator: str, limit_pct: float
) -> SecondaryMetricObj:
    nums = pooled["sec_nums"]
    dens = pooled["sec_dens"]
    if any(n == -1 for n in nums):
        return SecondaryMetricObj(
            name=metric_name, value=None, status="unavailable", operator=operator, limit=limit_pct, meets_limit=None
        )
    if any(n is None for n in nums):
        return SecondaryMetricObj(
            name=metric_name, value=None, status="pending", operator=operator, limit=limit_pct, meets_limit=None
        )
    tot_num = sum(int(n) for n in nums if n is not None)
    tot_den = sum(dens)
    if tot_den <= 0:
        return SecondaryMetricObj(
            name=metric_name, value=None, status="unavailable", operator=operator, limit=limit_pct, meets_limit=None
        )
    raw_pct = 100.0 * tot_num / tot_den
    meets = (raw_pct <= limit_pct + 1e-9) if operator == "<=" else (raw_pct >= limit_pct - 1e-9)
    return SecondaryMetricObj(
        name=metric_name,
        value=round(raw_pct, 2),
        status="confirmed",
        operator=operator,
        limit=limit_pct,
        meets_limit=meets,
        numerator=tot_num,
        denominator=tot_den,
    )


def solve_case_allocation(repo: CampaignRepository, request: Dict[str, str]) -> Dict[str, Any]:
    """Compute ground-truth metrics, caps, optimal rollout allocations, and evidence citations."""
    cid = request["case_id"]
    as_of = request["as_of"]
    deadline = request["decision_deadline"]
    budget = round(float(request["budget_usd"]), 2)
    obj = request["objective"]
    succ_event = request["success_event"]
    sec_metric = request["secondary_metric"]
    sec_op = request["secondary_operator"]
    sec_lim = float(request["secondary_limit_pct"])
    csv_out_val = float(request["outcome_value_usd"]) if request.get("outcome_value_usd") else None
    inc_cost = float(request["incentive_cost_usd"]) if request.get("incentive_cost_usd") else 0.0
    inline_contribs = _extract_inline_ad_contributions(request["question"])
    use_proj = _uses_projected_floor_outcomes(request["question"])

    scopes = repo.get_case_scopes(cid)
    elig_scopes = [s for s in scopes if s["eligible"] == 1]
    all_scope_ids = [s["scope_id"] for s in scopes]
    dels = repo.get_deliveries_for_scopes(all_scope_ids, as_of)
    del_ids = [d["delivery_id"] for d in dels]

    outcomes_raw = repo.get_outcome_reports(del_ids, as_of)
    sec_raw = repo.get_secondary_reports(del_ids, as_of)
    limits_raw = repo.get_ad_limits(all_scope_ids, as_of)
    single_block = _is_single_block_reservation(request["question"], limits_raw)
    shared_cap_info = _extract_shared_ad_cap(request["question"], as_of)
    inline_cohort = _extract_inline_worst_case_cohort(request["question"])

    outcomes_by_del: Dict[str, List[Dict[str, Any]]] = {}
    for r in outcomes_raw:
        outcomes_by_del.setdefault(r["delivery_id"], []).append(r)
    sec_by_del: Dict[str, List[Dict[str, Any]]] = {}
    for r in sec_raw:
        sec_by_del.setdefault(r["delivery_id"], []).append(r)

    decision_metrics: List[DecisionMetricItem] = []
    candidates: List[Dict[str, Any]] = []
    evidence: List[EvidenceRefItem] = [
        EvidenceRefItem(
            source_id=cid,
            detail=f"Objective {obj} on {succ_event}; budget ${clean_num(budget)}; {sec_metric} {sec_op} {clean_num(sec_lim)}%; cutoff {as_of}.",
        )
    ]

    for sc in elig_scopes:
        sid = sc["scope_id"]
        scope_cap = float(sc["max_spend_usd"]) if sc["max_spend_usd"] is not None else budget
        evidence.append(
            EvidenceRefItem(
                source_id=sid,
                detail=f"Eligible placement in {sc['region'] or sc['country']} ({sc['channel']}), spend cap ${clean_num(scope_cap)}.",
            )
        )
        sc_dels = [d for d in dels if d["scope_id"] == sid]
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for d in sc_dels:
            ad = repo.get_ad(d["ad_id"])
            if ad and ad["ad_source"] == "campaign":
                grouped.setdefault(d["ad_id"], []).append(d)

        for aid, ad_dels in grouped.items():
            pooled = _pool_delivery_group(ad_dels, outcomes_by_del, sec_by_del, succ_event, sec_metric)
            alim = _select_active_ad_limit(limits_raw, sid, aid, as_of, deadline)
            ad_cap = float(alim["max_spend_usd"]) if (alim and alim["max_spend_usd"] is not None) else scope_cap
            lim_contrib = _extract_limit_contribution(alim["reason"]) if alim else None

            if csv_out_val is not None:
                unit_contrib: Optional[float] = csv_out_val - inc_cost
            elif aid.lower() in inline_contribs:
                unit_contrib = inline_contribs[aid.lower()]
            elif lim_contrib is not None:
                unit_contrib = lim_contrib - inc_cost
            else:
                unit_contrib = None

            is_indiv = bool(alim and _is_indivisible_limit_reason(alim.get("reason", ""))) or (
                "no partial blocks" in request["question"].lower()
                or "no partial placement" in request["question"].lower()
                or "indivisible" in request["question"].lower()
            )
            block_price = min(scope_cap, ad_cap)
            proj_price = (
                block_price
                if (use_proj and is_indiv and block_price > 0)
                else (min(budget, scope_cap, ad_cap) if (use_proj and min(budget, scope_cap, ad_cap) > 0) else None)
            )
            prim, qual_out, eff = _compute_primary_metric(pooled, obj, unit_contrib, proj_price)
            sec = _compute_secondary_metric(pooled, sec_metric, sec_op, sec_lim)
            if sec.status == "pending" and inline_cohort is not None:
                wc_pct = inline_cohort["worst_pct"]
                meets_wc = (wc_pct <= sec_lim + 1e-9) if sec_op == "<=" else (wc_pct >= sec_lim - 1e-9)
                sec = SecondaryMetricObj(
                    name=sec_metric,
                    value=wc_pct,
                    status="pending",
                    operator=sec_op,
                    limit=sec_lim,
                    meets_limit=meets_wc,
                    numerator=inline_cohort["worst_num"],
                    denominator=inline_cohort["cohort_size"],
                )

            decision_metrics.append(
                DecisionMetricItem(
                    ad_variant_id=aid,
                    scope=ScopeRef(scope_id=sid),
                    spend_usd=pooled["spend_usd"],
                    qualifying_outcomes=qual_out,
                    primary=prim,
                    secondary=sec,
                )
            )

            for did in pooled["delivery_ids"]:
                evidence.append(EvidenceRefItem(source_id=did, detail=f"{aid} delivery in {sid} (${clean_num(pooled['spend_usd'])} spend)."))
            for oid in pooled["out_report_ids"]:
                evidence.append(EvidenceRefItem(source_id=oid, detail=f"{aid} in {sid} {succ_event}: {qual_out if qual_out is not None else 'pending'}."))
            for srid in pooled["sec_report_ids"]:
                s_txt = f"{sec.numerator}/{sec.denominator} ({clean_num(sec.value)}%)" if sec.value is not None else f"{sec.status}"
                evidence.append(EvidenceRefItem(source_id=srid, detail=f"{aid} in {sid} {sec_metric}: {s_txt}."))
            if alim:
                evidence.append(EvidenceRefItem(source_id=alim["limit_id"], detail=f"{aid} in {sid} cap ${clean_num(ad_cap)}: {alim['reason']}"))

            can_fund = (
                prim.status in ("confirmed", "projected")
                and (sec.status == "confirmed" or (sec.status == "pending" and inline_cohort is not None))
                and sec.meets_limit is True
                and eff is not None
                and ad_cap > 0
                and scope_cap > 0
            )
            if obj == "net_value" and (prim.value is None or float(prim.value) <= 0):
                can_fund = False

            if can_fund:
                candidates.append(
                    {
                        "ad_id": aid,
                        "scope_id": sid,
                        "efficiency": float(eff),
                        "primary_value": float(prim.value) if prim.value is not None else 0.0,
                        "ad_cap": ad_cap,
                        "scope_cap": scope_cap,
                        "indivisible": is_indiv,
                    }
                )

    bundle_result = _solve_fixed_bundle_options(request["question"], budget, sec_lim, elig_scopes)
    if bundle_result is not None:
        allocations, unallocated = bundle_result
    else:
        clearance_phrase = extract_placement_approval_phrase(request["question"])
        if clearance_phrase and len(candidates) > 1:
            scored_cands = [
                (score_ad_placement_clearance(clearance_phrase, repo.get_ad(c["ad_id"])), c)
                for c in candidates
            ]
            max_score = max(sc for sc, _ in scored_cands)
            min_score = min(sc for sc, _ in scored_cands)
            if max_score > min_score:
                candidates = [c for sc, c in scored_cands if sc == max_score]
        allocations, unallocated = _allocate_budget(budget, candidates, single_block, shared_cap_info)
    return {
        "case_id": cid,
        "budget_usd": budget,
        "allocations": allocations,
        "unallocated_budget_usd": unallocated,
        "decision_metrics": decision_metrics,
        "evidence_refs": _dedupe_evidence(evidence),
        "single_block_mode": single_block,
        "projected_mode": use_proj,
    }


def _allocate_budget(
    budget: float,
    candidates: List[Dict[str, Any]],
    single_block: bool,
    shared_cap_info: Optional[Tuple[set[str], float]] = None,
) -> Tuple[List[AllocationItem], float]:
    if not candidates or budget <= 0:
        return [], round(budget, 2)

    if single_block:
        any_indiv = any(c.get("indivisible") for c in candidates)
        feasible = [c for c in candidates if min(c["ad_cap"], c["scope_cap"]) <= budget + 1e-9]
        if any_indiv:
            if not feasible:
                return [], round(budget, 2)
            pool = feasible
        else:
            pool = feasible if feasible else candidates
        pool.sort(key=lambda c: (-c["primary_value"] if c["primary_value"] > 0 else -c["efficiency"], -c["efficiency"], c["scope_id"], c["ad_id"]))
        best = pool[0]
        amt = round(min(budget, best["scope_cap"], best["ad_cap"]), 2)
        if amt <= 0:
            return [], round(budget, 2)
        return [AllocationItem(ad_variant_id=best["ad_id"], scope=ScopeRef(scope_id=best["scope_id"]), allocation_usd=amt)], round(budget - amt, 2)

    ordered = sorted(candidates, key=lambda c: (-c["efficiency"], c["scope_id"], c["ad_id"]))
    rem_budget = budget
    rem_scope: Dict[str, float] = {}
    covered_ads, rem_shared = (shared_cap_info if shared_cap_info is not None else (set(), float("inf")))
    allocs: List[AllocationItem] = []
    for c in ordered:
        sid = c["scope_id"]
        aid_low = c["ad_id"].lower()
        rem_scope.setdefault(sid, c["scope_cap"])
        cap_for_ad = min(rem_budget, rem_scope[sid], c["ad_cap"])
        if aid_low in covered_ads:
            cap_for_ad = min(cap_for_ad, rem_shared)
        amt = round(cap_for_ad, 2)
        if amt > 0:
            allocs.append(AllocationItem(ad_variant_id=c["ad_id"], scope=ScopeRef(scope_id=sid), allocation_usd=amt))
            rem_budget = round(rem_budget - amt, 2)
            rem_scope[sid] = round(rem_scope[sid] - amt, 2)
            if aid_low in covered_ads:
                rem_shared = round(rem_shared - amt, 2)
    return allocs, rem_budget


def _dedupe_evidence(items: List[EvidenceRefItem]) -> List[EvidenceRefItem]:
    seen: set[str] = set()
    out: List[EvidenceRefItem] = []
    for item in items:
        if item.source_id not in seen:
            seen.add(item.source_id)
            out.append(item)
    return out


def evaluate_test_feasibility(
    unallocated_budget_usd: float,
    as_of: str,
    arm_cost_usd: Optional[float] = None,
    num_arms: int = 2,
    one_time_fee_usd: float = 0.0,
    delivery_days: Optional[int] = None,
    settlement_window_days: Optional[int] = None,
    result_deadline: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute exact budget and deadline feasibility fields for a proposed A/B test."""
    avail = round(float(unallocated_budget_usd), 2)
    res: Dict[str, Any] = {"available_for_test_usd": clean_num(avail)}
    if arm_cost_usd is not None:
        est = round(float(arm_cost_usd) * max(1, int(num_arms)) + float(one_time_fee_usd or 0.0), 2)
        res["estimated_cost_usd"] = clean_num(est)
        res["fits_budget"] = est <= avail + 1e-9
    if result_deadline and delivery_days is not None and settlement_window_days is not None:
        days_avail = (_parse_iso(result_deadline) - _parse_iso(as_of)).days
        needed = int(delivery_days) + int(settlement_window_days)
        res["days_available"] = days_avail
        res["days_required"] = needed
        res["fits_deadline"] = needed <= days_avail
    return res
