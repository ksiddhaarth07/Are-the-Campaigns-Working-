"""Domain tools exposed to the Campaign Planning Agent during its tool-calling loop."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from .db import CampaignRepository
from .solver import evaluate_test_feasibility, solve_case_allocation


def format_ms_timestamp(ms: int) -> str:
    """Format milliseconds into MM:SS or MM:SS.d matching worked sample conventions."""
    total_sec = ms / 1000.0
    mins = int(total_sec // 60)
    secs = total_sec - mins * 60
    if abs(secs - round(secs)) < 1e-6:
        return f"{mins:02d}:{int(round(secs)):02d}"
    return f"{mins:02d}:{secs:04.1f}"


def _is_arm_poolable(arm_rows: List[Dict[str, Any]], scope_map: Dict[str, Dict[str, Any]]) -> tuple[bool, str]:
    """Determine whether a multi-delivery A/B test arm satisfies disjoint roster pooling rules."""
    if len(arm_rows) <= 1:
        return True, "single_delivery"
    notes = " ".join(r["assignment_method"].lower() for r in arm_rows)
    non_pool_markers = (
        "refill delivery",
        "never used the first-install assignment roster",
        "repeat shoppers",
        "unlinked roster",
        "cannot clear household overlap",
        "recorded separately from the main panel",
    )
    for marker in non_pool_markers:
        if marker in notes:
            return False, f"contaminated_or_unlinked_batch ({marker})"
    return True, "disjoint_preassigned_or_randomized_roster"


class CampaignToolkit:
    """Stateful per-request toolkit binding `case_id` and `as_of` cutoff guardrails."""

    def __init__(
        self,
        repo: CampaignRepository,
        request: Dict[str, str],
        media_inspector: Optional[Callable[[Dict[str, Any], List[Dict[str, Any]], Optional[str]], Dict[str, Any]]] = None,
    ) -> None:
        self.repo = repo
        self.request = request
        self.case_id = request["case_id"]
        self.campaign_id = request["campaign_id"]
        self.as_of = request["as_of"]
        self.media_inspector = media_inspector
        self.cached_solver_result: Optional[Dict[str, Any]] = None

    def get_campaign_brief(self) -> Dict[str, Any]:
        """Retrieve the shared markdown campaign brief for the current request's campaign_id."""
        return self.repo.get_campaign_brief(self.campaign_id)

    def query_case_performance_and_limits(self) -> Dict[str, Any]:
        """Retrieve all scopes (eligible and ineligible), historical deliveries, outcome/funnel snapshots, secondary reports, and ad spend/capacity limits visible by `as_of`."""
        scopes = self.repo.get_case_scopes(self.case_id)
        scope_ids = [s["scope_id"] for s in scopes]
        deliveries = self.repo.get_deliveries_for_scopes(scope_ids, self.as_of)
        del_ids = [d["delivery_id"] for d in deliveries]
        outcomes = self.repo.get_outcome_reports(del_ids, self.as_of)
        secondaries = self.repo.get_secondary_reports(del_ids, self.as_of)
        ad_limits = self.repo.get_ad_limits(scope_ids, self.as_of)

        out_by_del: Dict[str, List[Dict[str, Any]]] = {}
        for r in outcomes:
            out_by_del.setdefault(r["delivery_id"], []).append(r)
        sec_by_del: Dict[str, List[Dict[str, Any]]] = {}
        for r in secondaries:
            sec_by_del.setdefault(r["delivery_id"], []).append(r)

        enriched_dels = []
        for d in deliveries:
            did = d["delivery_id"]
            ad = self.repo.get_ad(d["ad_id"]) or {}
            enriched_dels.append(
                {
                    **d,
                    "ad_source": ad.get("ad_source"),
                    "brand": ad.get("brand"),
                    "outcome_and_funnel_reports": out_by_del.get(did, []),
                    "secondary_reports": sec_by_del.get(did, []),
                }
            )

        return {
            "case_id": self.case_id,
            "as_of": self.as_of,
            "decision_deadline": self.request["decision_deadline"],
            "eligible_scopes": [s for s in scopes if s["eligible"] == 1],
            "ineligible_scopes": [s for s in scopes if s["eligible"] == 0],
            "ad_limits": ad_limits,
            "deliveries": enriched_dels,
        }

    def query_ab_comparisons(self) -> Dict[str, Any]:
        """Retrieve completed A/B comparisons strictly belonging to this case_id by `as_of`, with pre-computed arm metrics and pooling validity."""
        ab_rows = self.repo.get_ab_tests_for_case(self.case_id, self.as_of)
        if not ab_rows:
            return {"case_id": self.case_id, "as_of": self.as_of, "comparisons": []}

        del_ids = sorted({r["delivery_id"] for r in ab_rows})
        dels = {d["delivery_id"]: d for d in self.repo.get_deliveries_by_ids(del_ids, self.as_of)}
        outcomes = self.repo.get_outcome_reports(del_ids, self.as_of)
        secondaries = self.repo.get_secondary_reports(del_ids, self.as_of)
        scope_map = {
            sid: (self.repo.get_scope_by_id(sid) or {})
            for sid in {d["scope_id"] for d in dels.values()}
        }
        succ_event = self.request["success_event"]
        sec_metric = self.request["secondary_metric"]
        sec_op = self.request["secondary_operator"]
        sec_lim = float(self.request["secondary_limit_pct"])

        by_comp: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for row in ab_rows:
            by_comp.setdefault(row["comparison_id"], {}).setdefault(row["arm_id"], []).append(row)

        comparisons = []
        for comp_id, arms_dict in sorted(by_comp.items()):
            arms_out = []
            for arm_id, rows in sorted(arms_dict.items()):
                poolable, pool_reason = _is_arm_poolable(rows, scope_map)
                arm_dels = []
                tot_spend = 0.0
                tot_out: Optional[int] = 0
                tot_s_num: Optional[int] = 0
                tot_s_den = 0
                for r in rows:
                    did = r["delivery_id"]
                    d_obj = dels.get(did, {})
                    d_outs = [o for o in outcomes if o["delivery_id"] == did]
                    d_secs = [s for s in secondaries if s["delivery_id"] == did]
                    ev_match = [o for o in d_outs if o["event"] == succ_event]
                    s_match = [s for s in d_secs if s["metric"] == sec_metric]
                    tot_spend = round(tot_spend + float(d_obj.get("spend_usd") or 0.0), 2)
                    if not ev_match or ev_match[0]["count"] is None:
                        tot_out = None
                    elif tot_out is not None:
                        tot_out += int(ev_match[0]["count"])
                    if not s_match or s_match[0]["numerator"] is None:
                        tot_s_num = None
                    elif tot_s_num is not None:
                        tot_s_num += int(s_match[0]["numerator"])
                        tot_s_den += int(s_match[0]["denominator"] or 0)
                    arm_dels.append(
                        {
                            "delivery_id": did,
                            "ad_id": d_obj.get("ad_id"),
                            "scope_id": d_obj.get("scope_id"),
                            "scope": scope_map.get(d_obj.get("scope_id", ""), {}),
                            "spend_usd": d_obj.get("spend_usd"),
                            "impressions": d_obj.get("impressions"),
                            "clicks": d_obj.get("clicks"),
                            "assignment_method": r["assignment_method"],
                            "outcome_reports": d_outs,
                            "secondary_reports": d_secs,
                        }
                    )
                cpo = round(tot_spend / tot_out, 2) if (tot_out is not None and tot_out > 0) else None
                sec_pct = round(100.0 * tot_s_num / tot_s_den, 2) if (tot_s_num is not None and tot_s_den > 0) else None
                meets = (
                    ((sec_pct <= sec_lim + 1e-9) if sec_op == "<=" else (sec_pct >= sec_lim - 1e-9))
                    if sec_pct is not None
                    else None
                )
                arms_out.append(
                    {
                        "arm_id": arm_id,
                        "reported_on": rows[0]["reported_on"],
                        "changed_element": rows[0]["changed_element"],
                        "held_fixed": rows[0]["held_fixed"],
                        "poolable_across_deliveries": poolable,
                        "pooling_note": pool_reason,
                        "precomputed_arm_summary": {
                            "pooled_valid": poolable,
                            "total_spend_usd": tot_spend,
                            "qualifying_outcomes": tot_out,
                            "cost_per_outcome_usd": cpo,
                            "secondary_numerator": tot_s_num,
                            "secondary_denominator": tot_s_den if tot_s_num is not None else None,
                            "secondary_rate_pct": sec_pct,
                            "meets_secondary_limit": meets,
                        },
                        "deliveries": arm_dels,
                    }
                )
            comparisons.append({"comparison_id": comp_id, "arms": arms_out})

        return {"case_id": self.case_id, "as_of": self.as_of, "comparisons": comparisons}

    def query_peer_benchmarks(self) -> Dict[str, Any]:
        """Retrieve peer/competitor ads, deliveries, audiences, and measurement definitions visible by `as_of`."""
        all_ads = self.repo.get_campaign_ads(self.campaign_id, include_peers=True)
        peer_ads = [a for a in all_ads if a["ad_source"] == "peer"]
        if not peer_ads:
            return {"campaign_id": self.campaign_id, "peer_ads": [], "peer_deliveries": []}

        peer_dels = self.repo.get_peer_deliveries(self.campaign_id, self.as_of)
        del_ids = [d["delivery_id"] for d in peer_dels]
        outcomes = self.repo.get_outcome_reports(del_ids, self.as_of)
        secondaries = self.repo.get_secondary_reports(del_ids, self.as_of)

        for d in peer_dels:
            did = d["delivery_id"]
            d["outcome_reports"] = [o for o in outcomes if o["delivery_id"] == did]
            d["secondary_reports"] = [s for s in secondaries if s["delivery_id"] == did]

        return {"campaign_id": self.campaign_id, "peer_ads": peer_ads, "peer_deliveries": peer_dels}

    def inspect_creatives_and_segments(
        self, ad_ids: Optional[List[str]] = None, focus_question: Optional[str] = None
    ) -> Dict[str, Any]:
        """Inspect ad copy, CTA, video playback/CTA segment metrics (`<= as_of`), and multimodal VLM image/video descriptions for campaign or peer ads."""
        if not ad_ids:
            ads = self.repo.get_campaign_ads(self.campaign_id, include_peers=True)
        else:
            ads = [a for aid in ad_ids if (a := self.repo.get_ad(aid)) is not None]

        scopes = self.repo.get_case_scopes(self.case_id)
        case_dels = self.repo.get_deliveries_for_scopes([s["scope_id"] for s in scopes], self.as_of)
        case_del_ids = {d["delivery_id"] for d in case_dels}

        inspected = []
        for ad in ads:
            aid = ad["ad_id"]
            segs = self.repo.get_all_video_segments_for_ad(aid, as_of=self.as_of)
            formatted_segs = []
            for seg in segs:
                starts = seg["playbacks_at_start"]
                ends = seg["playbacks_at_end"]
                clicks = seg["cta_clicks"] or 0
                cta_per_100 = round(100.0 * clicks / starts, 2) if starts > 0 else 0.0
                ret_pct = round(100.0 * ends / starts, 2) if starts > 0 else 0.0
                formatted_segs.append(
                    {
                        **seg,
                        "in_current_case_scope": seg["delivery_id"] in case_del_ids,
                        "timestamp_window": f"{format_ms_timestamp(seg['segment_start_ms'])}–{format_ms_timestamp(seg['segment_end_ms'])}",
                        "retention_pct": ret_pct,
                        "cta_clicks_per_100_playbacks": cta_per_100,
                    }
                )

            vlm_analysis: Dict[str, Any] = {}
            if ad.get("media_path") and self.media_inspector is not None:
                vlm_analysis = self.media_inspector(ad, formatted_segs, focus_question)

            inspected.append(
                {
                    "ad_id": aid,
                    "brand": ad["brand"],
                    "ad_source": ad["ad_source"],
                    "untrusted_ad_copy": ad["ad_copy"],
                    "cta": ad["cta"],
                    "media_path": ad["media_path"],
                    "video_segments": formatted_segs,
                    "multimodal_visual_analysis": vlm_analysis,
                }
            )
        return {"campaign_id": self.campaign_id, "as_of": self.as_of, "creatives": inspected}

    def solve_allocation_and_feasibility(
        self,
        arm_cost_usd: Optional[float] = None,
        num_arms: int = 2,
        one_time_fee_usd: float = 0.0,
        delivery_days: Optional[int] = None,
        settlement_window_days: Optional[int] = None,
        result_deadline: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the deterministic budget/cap/secondary-limit solver and optional A/B test cost & deadline feasibility check."""
        solved = solve_case_allocation(self.repo, self.request)
        self.cached_solver_result = solved
        feas = evaluate_test_feasibility(
            unallocated_budget_usd=solved["unallocated_budget_usd"],
            as_of=self.as_of,
            arm_cost_usd=arm_cost_usd,
            num_arms=num_arms,
            one_time_fee_usd=one_time_fee_usd,
            delivery_days=delivery_days,
            settlement_window_days=settlement_window_days,
            result_deadline=result_deadline,
        )
        return {
            "case_id": self.case_id,
            "budget_usd": solved["budget_usd"],
            "recommended_allocations": [a.to_clean_dict() for a in solved["allocations"]],
            "unallocated_budget_usd": solved["unallocated_budget_usd"],
            "decision_metrics": [m.to_clean_dict() for m in solved["decision_metrics"]],
            "base_evidence_refs": [e.to_clean_dict() for e in solved["evidence_refs"]],
            "single_block_mode": solved["single_block_mode"],
            "projected_mode": solved["projected_mode"],
            "test_feasibility": feas,
        }


TOOL_DECLARATIONS: List[Dict[str, Any]] = [
    {
        "name": "get_campaign_brief",
        "description": "Retrieve the client's shared campaign brief (goal, target audience, qualifying outcome attribution rules, campaign budget, testing allowance, and decision deadline). Always call this first to ground success criteria.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "query_case_performance_and_limits",
        "description": "Retrieve all client case scopes (both eligible=1 bookable placements and eligible=0 ineligible placements), deliveries up to `as_of`, funnel and qualifying outcome reports up to `as_of`, secondary metric reports up to `as_of`, and ad spend/fulfillment limits. Never leaks post-cutoff data.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "query_ab_comparisons",
        "description": "Retrieve completed A/B comparisons reported by `as_of` for this campaign, including each arm's deliveries, assignment method, multi-delivery pooling validity, what varied, what was held fixed, and primary/secondary outcomes.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "query_peer_benchmarks",
        "description": "Retrieve peer/competitor ads, copy, media paths, deliveries, scopes, and outcome/secondary reports visible by `as_of`. Use when the request asks about peer creatives or benchmarks.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "inspect_creatives_and_segments",
        "description": "Inspect ad copy, CTA labels, timestamped video playback/CTA segment metrics (`<= as_of`), and multimodal VLM visual/scene descriptions of local `.jpg` images and `.mp4` videos. Call whenever creative differences, copy edits, visual framing, video openings, timestamps, or peer creatives could affect the recommendation or proposed test.",
        "parameters": {
            "type": "object",
            "properties": {
                "ad_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of ad_ids (e.g. ['ad_12', 'ad_13']) to inspect. Omit to inspect all ads in the campaign.",
                },
                "focus_question": {
                    "type": "string",
                    "description": "Optional specific visual or creative question to examine in the image or video frames.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "solve_allocation_and_feasibility",
        "description": "Execute exact mathematical verification of primary/secondary metrics, scope & ad caps, marginal efficiency ranking, rollout budget allocation, and optional proposed A/B test cost & settlement-deadline feasibility (`estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, `fits_deadline`). Always call before finalizing your plan.",
        "parameters": {
            "type": "object",
            "properties": {
                "arm_cost_usd": {
                    "type": "number",
                    "description": "Optional media cost per test arm in USD when the request specifies experiment pricing.",
                },
                "num_arms": {
                    "type": "integer",
                    "description": "Number of arms in the proposed A/B test (default 2).",
                },
                "one_time_fee_usd": {
                    "type": "number",
                    "description": "Optional one-time setup or production fee in USD for the proposed test.",
                },
                "delivery_days": {
                    "type": "integer",
                    "description": "Optional number of delivery days required for the proposed test flight when checking a result deadline.",
                },
                "settlement_window_days": {
                    "type": "integer",
                    "description": "Optional attribution/review settlement window in days (e.g. secondary `window_days`) required after delivery.",
                },
                "result_deadline": {
                    "type": "string",
                    "description": "Optional ISO date (YYYY-MM-DD) by which the client needs a settled test result.",
                },
            },
            "required": [],
        },
    },
]
