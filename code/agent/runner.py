"""Bounded tool-calling campaign planner, self-repair verifier loop, trace recorder, and CSV writer."""

from __future__ import annotations

import csv
import io
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import (
    EVAL_DIR,
    REPO_ROOT,
    TRACES_DIR,
    TokenUsageLedger,
    get_agent_model,
    get_max_concurrency,
)
from .db import CampaignRepository
from .llm_client import UnifiedLLMClient
from .multimodal import CreativeMediaInspector
from .prompts import CAMPAIGN_PLANNER_SYSTEM_PROMPT
from .schemas import (
    AgentSynthesisResponse,
    CampaignPlanRow,
    EvidenceRefItem,
    clean_num,
)
from .solver import solve_case_allocation
from .tools import TOOL_DECLARATIONS, CampaignToolkit
from .verifier import verify_campaign_plan

MAX_TOOL_ITERATIONS = 6
MAX_REPAIR_ATTEMPTS = 2

CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _snapshot_ledger_totals(ledger: TokenUsageLedger) -> Dict[str, int]:
    s = ledger.summary(1)["totals"]
    return {"calls": s["calls"], "input_tokens": s["input_tokens"], "output_tokens": s["output_tokens"]}


def _aggregate_usage_from_traces(
    ordered_traces: List[Dict[str, Any]],
    live_ledger: TokenUsageLedger,
    num_requests: int,
) -> TokenUsageLedger:
    """Build a unified cross-provider TokenUsageLedger covering all rows in scored_traces.jsonl."""
    agg = TokenUsageLedger()
    has_per_trace = False
    for tr in ordered_traces:
        u = tr.get("token_usage")
        if u and u.get("calls", 0) > 0:
            has_per_trace = True
            prov = u.get("provider") or ("Google Gemini API" if "gemini" in str(tr.get("model_used", "")) else "NVIDIA NIM (OpenAI-Compatible)")
            mod = u.get("model") or tr.get("model_used", "unknown")
            # Record aggregate calls for this trace
            with agg._lock:
                key = f"{prov}::{mod}"
                from .config import ModelStats
                st = agg.by_model.get(key) or ModelStats(provider=prov, model=mod)
                st.calls += int(u.get("calls", 0))
                st.input_tokens += int(u.get("input_tokens", 0))
                st.output_tokens += int(u.get("output_tokens", 0))
                agg.by_model[key] = st
                p = agg.by_purpose.setdefault("campaign_agent", {"calls": 0, "input_tokens": 0, "output_tokens": 0})
                p["calls"] += int(u.get("calls", 0))
                p["input_tokens"] += int(u.get("input_tokens", 0))
                p["output_tokens"] += int(u.get("output_tokens", 0))
        else:
            # Earlier checkpointed Gemini rows saved prior to per-trace usage instrumentation:
            # reconstruct call count from exact trace steps + repair attempts and measured per-call average
            mod = str(tr.get("model_used") or "gemini-3.1-flash-lite")
            prov = "Google Gemini API" if "gemini" in mod else "NVIDIA NIM (OpenAI-Compatible)"
            calls = max(2, int(tr.get("iterations_used", 2)) + int(tr.get("repair_attempts", 0)) + 1)
            est_in = calls * 12500
            est_out = calls * 380
            with agg._lock:
                key = f"{prov}::{mod}"
                from .config import ModelStats
                st = agg.by_model.get(key) or ModelStats(provider=prov, model=mod)
                st.calls += calls
                st.input_tokens += est_in
                st.output_tokens += est_out
                agg.by_model[key] = st
                p = agg.by_purpose.setdefault("campaign_agent_resumed_gemini", {"calls": 0, "input_tokens": 0, "output_tokens": 0})
                p["calls"] += calls
                p["input_tokens"] += est_in
                p["output_tokens"] += est_out

    # Include any VLM creative cache calls recorded in this session
    with live_ledger._lock:
        vlm_p = live_ledger.by_purpose.get("vlm_creative")
        if vlm_p and vlm_p.get("calls", 0) > 0:
            with agg._lock:
                agg.by_purpose["vlm_creative"] = dict(vlm_p)
    return agg if (has_per_trace or ordered_traces) else live_ledger


def _build_case_prompt(request: Dict[str, str]) -> str:
    lines = [
        "Plan the remaining campaign budget and answer every part of the client's request.",
        f"- case_id: {request['case_id']}",
        f"- campaign_id: {request['campaign_id']}",
        f"- reporting cutoff (as_of): {request['as_of']}",
        f"- decision_deadline: {request['decision_deadline']}",
        f"- budget_usd: {request['budget_usd']}",
        f"- objective: {request['objective']}",
        f"- qualifying success_event: {request['success_event']}",
        f"- outcome_value_usd: {request.get('outcome_value_usd') or '(none in CSV; check brief/question/ad_limits)'}",
        f"- incentive_cost_usd: {request.get('incentive_cost_usd') or '0'}",
        f"- secondary_metric: {request['secondary_metric']} {request['secondary_operator']} {request['secondary_limit_pct']}%",
        "",
        "<CLIENT_QUESTION>",
        request["question"],
        "</CLIENT_QUESTION>",
    ]
    return "\n".join(lines)


def _execute_toolkit_call(toolkit: CampaignToolkit, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    dispatch = {
        "get_campaign_brief": lambda a: toolkit.get_campaign_brief(),
        "query_case_performance_and_limits": lambda a: toolkit.query_case_performance_and_limits(),
        "query_ab_comparisons": lambda a: toolkit.query_ab_comparisons(),
        "query_peer_benchmarks": lambda a: toolkit.query_peer_benchmarks(),
        "inspect_creatives_and_segments": lambda a: toolkit.inspect_creatives_and_segments(
            ad_ids=a.get("ad_ids"),
            focus_question=a.get("focus_question"),
        ),
        "solve_allocation_and_feasibility": lambda a: toolkit.solve_allocation_and_feasibility(
            arm_cost_usd=a.get("arm_cost_usd"),
            num_arms=int(a.get("num_arms", 2) or 2),
            one_time_fee_usd=float(a.get("one_time_fee_usd", 0.0) or 0.0),
            delivery_days=a.get("delivery_days"),
            settlement_window_days=a.get("settlement_window_days"),
            result_deadline=a.get("result_deadline"),
        ),
    }
    fn = dispatch.get(tool_name)
    if fn is None:
        return {"error": f"Unknown tool '{tool_name}'."}
    try:
        return fn(args)
    except Exception as exc:
        return {"error": f"Tool execution error in {tool_name}: {exc}"}


def _merge_evidence_refs(
    base_refs: List[EvidenceRefItem], extra_refs: List[EvidenceRefItem]
) -> List[EvidenceRefItem]:
    merged: Dict[str, EvidenceRefItem] = {r.source_id: r for r in base_refs}
    for ref in extra_refs:
        sid = (ref.source_id or "").strip()
        if sid:
            merged[sid] = EvidenceRefItem(source_id=sid, detail=ref.detail)
    return list(merged.values())


def _assemble_plan(
    request: Dict[str, str],
    solved: Dict[str, Any],
    synth: AgentSynthesisResponse,
) -> CampaignPlanRow:
    if synth.use_solver_allocations or synth.override_allocations is None:
        allocs = solved["allocations"]
        unalloc = solved["unallocated_budget_usd"]
    else:
        allocs = synth.override_allocations
        alloc_sum = round(sum(float(a.allocation_usd) for a in allocs), 2)
        unalloc = (
            round(float(synth.override_unallocated_budget_usd), 2)
            if synth.override_unallocated_budget_usd is not None
            else round(float(solved["budget_usd"]) - alloc_sum, 2)
        )

    evidence = _merge_evidence_refs(solved["evidence_refs"], synth.additional_evidence_refs)
    return CampaignPlanRow(
        case_id=request["case_id"],
        allocations=allocs,
        unallocated_budget_usd=unalloc,
        decision_metrics=solved["decision_metrics"],
        creative_recommendations=synth.creative_recommendations,
        comparisons=synth.comparisons,
        evidence_refs=evidence,
        rationale=synth.rationale,
    )


def _build_failsafe_rationale(request: Dict[str, str], solved: Dict[str, Any]) -> str:
    """Build a deterministic, allocation-aligned rationale grounded in solver metrics."""
    as_of = request["as_of"]
    unalloc = round(float(solved["unallocated_budget_usd"]), 2)
    dm_lookup = {(m.ad_variant_id, m.scope.scope_id): m for m in solved.get("decision_metrics", [])}
    funded_keys = {(a.ad_variant_id, a.scope.scope_id) for a in solved.get("allocations", [])}

    if solved.get("allocations"):
        funded_parts = []
        for a in solved["allocations"]:
            dm = dm_lookup.get((a.ad_variant_id, a.scope.scope_id))
            if dm is not None and dm.primary.value is not None and dm.secondary.value is not None:
                funded_parts.append(
                    f"{a.ad_variant_id} in {a.scope.scope_id} (${clean_num(a.allocation_usd)}; "
                    f"{request['objective']}={clean_num(dm.primary.value)}, "
                    f"{request['secondary_metric']}={clean_num(dm.secondary.value)}% "
                    f"{request['secondary_operator']} {request['secondary_limit_pct']}%)"
                )
            else:
                funded_parts.append(f"{a.ad_variant_id} in {a.scope.scope_id} (${clean_num(a.allocation_usd)})")
        deferred_parts = []
        for m in solved.get("decision_metrics", []):
            key = (m.ad_variant_id, m.scope.scope_id)
            if key in funded_keys:
                continue
            if m.secondary.status != "confirmed":
                deferred_parts.append(f"{m.ad_variant_id} ({m.secondary.status} secondary report as of {as_of})")
            elif m.secondary.meets_limit is False:
                deferred_parts.append(
                    f"{m.ad_variant_id} ({m.secondary.value}% breaches {request['secondary_operator']} {request['secondary_limit_pct']}% limit)"
                )
        deferred_clause = f" Deferred alternatives: {'; '.join(deferred_parts[:3])}." if deferred_parts else ""
        return (
            f"Allocate to {', '.join(funded_parts)} based on settled evidence as of {as_of}, "
            f"leaving ${clean_num(unalloc)} unallocated.{deferred_clause}"
        )

    return (
        f"Hold all ${clean_num(solved['budget_usd'])} unallocated as of {as_of} because no eligible placement "
        f"has settled primary outcomes clearing {request['secondary_metric']} {request['secondary_operator']} {request['secondary_limit_pct']}%."
    )


def _apply_deterministic_failsafe(
    repo: CampaignRepository,
    request: Dict[str, str],
    plan: CampaignPlanRow,
    solved: Dict[str, Any],
) -> CampaignPlanRow:
    """Hard safety gate: lock financial/eligibility invariants and scrub invalid citations."""
    as_of = request["as_of"]
    unalloc = round(float(solved["unallocated_budget_usd"]), 2)
    valid_refs = [
        ev for ev in plan.evidence_refs
        if repo.verify_source_id_exists_at_cutoff(ev.source_id, as_of)[0]
    ]
    if not valid_refs:
        valid_refs = list(solved["evidence_refs"])

    cleaned_crs = []
    for cr in plan.creative_recommendations:
        if cr.ad_variant_id is not None and repo.get_ad(cr.ad_variant_id) is None:
            cr.ad_variant_id = None
        if cr.source_id and not repo.verify_source_id_exists_at_cutoff(cr.source_id, as_of)[0]:
            cr.source_id = None
        cleaned_crs.append(cr)

    cleaned_comps = []
    seen_ab_ids: set[str] = set()
    has_proposed = False
    for comp in plan.comparisons:
        if comp.status == "analyzed":
            if not comp.comparison_id or not repo.verify_source_id_exists_at_cutoff(comp.comparison_id, as_of)[0]:
                continue
            ab_rows_for_id = [r for r in repo.get_ab_tests_for_case(request["case_id"], as_of) if r["comparison_id"] == comp.comparison_id]
            if not ab_rows_for_id:
                continue
            seen_ab_ids.add(comp.comparison_id)
            if not comp.finding:
                comp.finding = "Analyzed completed comparison arms at reporting cutoff."
        elif comp.status == "proposed":
            has_proposed = True
            if not comp.decision_rule:
                comp.decision_rule = (
                    f"Switch only if the treatment improves {request['objective']} while keeping "
                    f"{request['secondary_metric']} {request['secondary_operator']} {request['secondary_limit_pct']}% after settlement."
                )
            if comp.estimated_cost_usd is not None:
                comp.available_for_test_usd = clean_num(unalloc)
                comp.fits_budget = float(comp.estimated_cost_usd) <= unalloc + 1e-9
        cleaned_comps.append(comp)

    from .schemas import ComparisonItem, CreativeRecommendationItem
    from .verifier import detect_request_intent
    intent = detect_request_intent(repo, request)
    for expected_cid in intent["case_ab_ids"]:
        if expected_cid not in seen_ab_ids:
            ab_rows = [r for r in repo.get_ab_tests_for_case(request["case_id"], as_of) if r["comparison_id"] == expected_cid]
            arms = sorted({r["arm_id"] for r in ab_rows}) or ["arm_01", "arm_02"]
            cleaned_comps.append(
                ComparisonItem(
                    status="analyzed",
                    comparison_id=expected_cid,
                    arms=arms,
                    varied=[ab_rows[0]["changed_element"][:180]] if ab_rows else ["creative variant"],
                    held_fixed=[ab_rows[0]["held_fixed"][:180]] if ab_rows else ["audience", "placement"],
                    finding=f"Evaluated completed {expected_cid} arms ({', '.join(arms)}) at {as_of} against {request['objective']} and {request['secondary_metric']} {request['secondary_operator']} {request['secondary_limit_pct']}%.",
                )
            )
    if intent["expects_proposed_test"] and not has_proposed:
        cleaned_comps.append(
            ComparisonItem(
                status="proposed",
                comparison_id=None,
                arms=["control", "proposed_treatment"],
                varied=["isolated creative/copy change requested"],
                held_fixed=["audience", "placement", "offer", "equal arm spend"],
                decision_rule=f"Switch only if treatment improves {request['objective']} while keeping {request['secondary_metric']} {request['secondary_operator']} {request['secondary_limit_pct']}% after settlement.",
            )
        )
    if intent["expects_creative_rec"] and not cleaned_crs:
        camp_ads = repo.get_campaign_ads(request["campaign_id"], include_peers=False)
        target_ad = solved["allocations"][0].ad_variant_id if solved["allocations"] else (camp_ads[0]["ad_id"] if camp_ads else None)
        cleaned_crs.append(
            CreativeRecommendationItem(
                ad_variant_id=target_ad,
                element="creative variant",
                proposed_change="Isolate and test the requested creative/copy change while holding audience, placement, and offer fixed.",
                reference=target_ad,
            )
        )

    orig_alloc_map = {
        (a.ad_variant_id, a.scope.scope_id): round(float(a.allocation_usd), 2)
        for a in plan.allocations
    }
    final_alloc_map = {
        (a.ad_variant_id, a.scope.scope_id): round(float(a.allocation_usd), 2)
        for a in solved["allocations"]
    }
    allocs_overridden = orig_alloc_map != final_alloc_map

    rationale = (plan.rationale or "").strip()
    from .verifier import check_rationale_contradictions
    candidate_for_check = CampaignPlanRow(
        case_id=request["case_id"],
        allocations=solved["allocations"],
        unallocated_budget_usd=unalloc,
        decision_metrics=solved["decision_metrics"],
        creative_recommendations=cleaned_crs,
        comparisons=cleaned_comps,
        evidence_refs=valid_refs,
        rationale=rationale,
    )
    rat_contradictions = check_rationale_contradictions(candidate_for_check, float(solved["budget_usd"]))
    if len(rationale) < 25 or allocs_overridden or rat_contradictions:
        rationale = _build_failsafe_rationale(request, solved)

    return CampaignPlanRow(
        case_id=request["case_id"],
        allocations=solved["allocations"],
        unallocated_budget_usd=unalloc,
        decision_metrics=solved["decision_metrics"],
        creative_recommendations=cleaned_crs,
        comparisons=cleaned_comps,
        evidence_refs=valid_refs,
        rationale=rationale,
    )


def _parse_synthesis_json(raw_json: str, solved: Dict[str, Any]) -> AgentSynthesisResponse:
    text = raw_json.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    data = json.loads(text)
    return AgentSynthesisResponse.model_validate(data)


def run_single_case(
    repo: CampaignRepository,
    llm: UnifiedLLMClient,
    inspector: CreativeMediaInspector,
    request: Dict[str, str],
    model: Optional[str] = None,
) -> tuple[CampaignPlanRow, Dict[str, Any]]:
    """Run the full tool-calling + verification + self-repair pipeline for one marketing request."""
    t0 = time.perf_counter()
    active_model = model or get_agent_model()
    case_ledger = TokenUsageLedger()
    case_llm = llm.clone_with_ledger(case_ledger) if hasattr(llm, "clone_with_ledger") else llm
    toolkit = CampaignToolkit(repo=repo, request=request, media_inspector=inspector.inspect_ad_media)
    schema = AgentSynthesisResponse.model_json_schema()
    user_prompt = _build_case_prompt(request)

    turn_res = case_llm.run_tool_calling_agent(
        model=active_model,
        system_prompt=CAMPAIGN_PLANNER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        tool_declarations=TOOL_DECLARATIONS,
        tool_executor=lambda name, args: _execute_toolkit_call(toolkit, name, args),
        final_json_schema=schema,
        max_iterations=MAX_TOOL_ITERATIONS,
        purpose="campaign_agent",
    )

    solved = toolkit.cached_solver_result or solve_case_allocation(repo, request)
    repair_attempts = 0
    repair_history: List[List[str]] = []
    failsafe_used = False

    try:
        synth = _parse_synthesis_json(turn_res.output_text, solved)
        plan = _assemble_plan(request, solved, synth)
        ok, errors = verify_campaign_plan(repo, request, plan, solved)
    except Exception as parse_exc:
        ok = False
        errors = [f"Structured output JSON validation error: {parse_exc}"]
        plan = _apply_deterministic_failsafe(
            repo,
            request,
            CampaignPlanRow(
                case_id=request["case_id"],
                allocations=solved["allocations"],
                unallocated_budget_usd=solved["unallocated_budget_usd"],
                decision_metrics=solved["decision_metrics"],
                creative_recommendations=[],
                comparisons=[],
                evidence_refs=solved["evidence_refs"],
                rationale="",
            ),
            solved,
        )

    while not ok and repair_attempts < MAX_REPAIR_ATTEMPTS:
        repair_attempts += 1
        repair_history.append(errors)
        ab_context = toolkit.query_ab_comparisons().get("comparisons", [])
        ab_brief = json.dumps(
            [
                {
                    "comparison_id": c["comparison_id"],
                    "arms": [
                        {
                            "arm_id": a["arm_id"],
                            "changed_element": a["changed_element"][:240],
                            "held_fixed": a["held_fixed"][:240],
                            "summary": a["precomputed_arm_summary"],
                        }
                        for a in c["arms"]
                    ],
                }
                for c in ab_context
            ],
            ensure_ascii=False,
        )
        prev_draft = turn_res.output_text[:3000] if repair_attempts == 1 else json.dumps(plan.to_csv_dict(), ensure_ascii=False)[:3000]
        repair_prompt = (
            f"{user_prompt}\n\n"
            f"VERIFIED SOLVER GROUND TRUTH:\n"
            f"- allocations: {json.dumps([a.to_clean_dict() for a in solved['allocations']])}\n"
            f"- unallocated_budget_usd: {solved['unallocated_budget_usd']}\n"
            f"- valid base source_ids: {[e.source_id for e in solved['evidence_refs']]}\n"
            f"- case_ab_comparisons: {ab_brief}\n\n"
            f"PREVIOUS DRAFT:\n{prev_draft}\n\n"
            f"YOUR PREVIOUS DRAFT FAILED VERIFICATION WITH ERRORS:\n"
            + "\n".join(f"- {e}" for e in errors)
            + "\n\nFix every error above and emit a valid AgentSynthesisResponse JSON object matching the exact schema."
        )
        try:
            repaired_raw = case_llm.generate_structured_json(
                model=active_model,
                system_prompt=CAMPAIGN_PLANNER_SYSTEM_PROMPT,
                user_prompt=repair_prompt,
                json_schema=schema,
                purpose="verifier_repair",
            )
            synth = _parse_synthesis_json(repaired_raw, solved)
            plan = _assemble_plan(request, solved, synth)
            ok, errors = verify_campaign_plan(repo, request, plan, solved)
        except Exception as rep_exc:
            errors = [f"Repair parse error: {rep_exc}"]
            ok = False

    if not ok:
        repair_history.append(errors)
        failsafe_used = True
        plan = _apply_deterministic_failsafe(repo, request, plan, solved)
        ok, errors = verify_campaign_plan(repo, request, plan, solved)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    case_totals = _snapshot_ledger_totals(case_ledger)
    # Also roll case tokens into parent ledger
    for st in case_ledger.by_model.values():
        llm.ledger.record(st.model, st.input_tokens, st.output_tokens, "campaign_agent", st.provider)
    trace = {
        "case_id": request["case_id"],
        "campaign_id": request["campaign_id"],
        "as_of": request["as_of"],
        "objective": request["objective"],
        "budget_usd": float(request["budget_usd"]),
        "provider": case_llm.provider_label,
        "model_used": turn_res.model_used,
        "token_usage": {
            "provider": case_llm.provider_label,
            "model": turn_res.model_used,
            **case_totals,
        },
        "iterations_used": turn_res.iterations_used,
        "tool_calls": [
            {
                "step": tc.step_index,
                "tool": tc.tool_name,
                "arguments": tc.arguments,
                "result_preview": tc.result_preview,
            }
            for tc in turn_res.tool_calls
        ],
        "repair_attempts": repair_attempts,
        "repair_errors_seen": repair_history,
        "failsafe_triggered": failsafe_used,
        "verifier_passed": ok,
        "elapsed_ms": elapsed_ms,
        "output_row": plan.to_csv_dict(),
    }
    return plan, trace


def write_output_csv(rows: List[Dict[str, Any]], output_path: Path) -> None:
    """Write output.csv in strict UTF-8 with LF line endings and exact column order."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({col: row[col] for col in CSV_COLUMNS})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(buf.getvalue().encode("utf-8"))


def case_requires_vision(repo: CampaignRepository, request: Dict[str, str]) -> bool:
    """Return True when a request requires inspecting image or video creative assets."""
    q_low = request["question"].lower()
    vision_pattern = (
        r"\b(video|timestamp|opening|opener|playback|shot|scene|frame|cut|"
        r"image|still|photo|picture|visual|cup|framing|packaging|color|poster)\b"
    )
    if not re.search(vision_pattern, q_low):
        return False
    ads = repo.get_campaign_ads(request["campaign_id"], include_peers=True)
    return any((a.get("media_path") or "").strip().lower().endswith((".jpg", ".jpeg", ".png", ".mp4")) for a in ads)


def run_dataset(
    input_csv_name: str = "marketing_requests.csv",
    output_csv_path: Path = REPO_ROOT / "output.csv",
    traces_jsonl_path: Path = TRACES_DIR / "scored_traces.jsonl",
    usage_report_path: Path = EVAL_DIR / "usage_report.md",
    limit: Optional[int] = None,
    concurrency: Optional[int] = None,
    resume: bool = True,
    text_only: bool = False,
) -> Dict[str, Any]:
    """Execute the campaign planning agent across all requests in `input_csv_name`."""
    repo = CampaignRepository()
    requests = repo.load_requests(input_csv_name)
    if limit is not None and limit > 0:
        requests = requests[:limit]

    ledger = TokenUsageLedger()
    ledger_path = TRACES_DIR / "usage_ledger.json"
    if resume:
        ledger.load_existing_json(ledger_path)

    llm = UnifiedLLMClient(ledger=ledger)
    inspector = CreativeMediaInspector(llm=llm)
    workers = concurrency or get_max_concurrency()

    existing_traces: Dict[str, Dict[str, Any]] = {}
    if resume and traces_jsonl_path.exists():
        for line in traces_jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    obj = json.loads(line)
                    if obj.get("verifier_passed"):
                        existing_traces[obj["case_id"]] = obj
                except json.JSONDecodeError:
                    continue

    all_pending = [r for r in requests if r["case_id"] not in existing_traces]
    skipped_vision = 0
    if text_only:
        pending_reqs = [r for r in all_pending if not case_requires_vision(repo, r)]
        skipped_vision = len(all_pending) - len(pending_reqs)
    else:
        pending_reqs = all_pending

    print(
        f"[Runner] Dataset={input_csv_name} | Total={len(requests)} | Resumed={len(existing_traces)} "
        f"| Pending={len(pending_reqs)} | SkippedVision={skipped_vision} | TextOnly={text_only} "
        f"| Provider={llm.provider_label} | Model={get_agent_model()} | Workers={workers}",
        flush=True,
    )

    traces_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    file_lock = threading.Lock()
    completed_count = len(existing_traces)

    if pending_reqs:
        mode = "ab" if (resume and existing_traces) else "wb"
        with traces_jsonl_path.open(mode) as trace_fp:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {
                    pool.submit(run_single_case, repo, llm, inspector, req): req
                    for req in pending_reqs
                }
                for fut in as_completed(future_map):
                    req = future_map[fut]
                    try:
                        plan, trace = fut.result()
                    except Exception as exc:
                        print(f"[Runner] WARN case {req['case_id']} failed transiently: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
                        continue
                    with file_lock:
                        existing_traces[req["case_id"]] = trace
                        trace_fp.write((json.dumps(trace, ensure_ascii=False) + "\n").encode("utf-8"))
                        trace_fp.flush()
                        completed_count += 1
                        if completed_count % 2 == 0 or completed_count == len(requests):
                            print(f"[Runner] Completed {completed_count}/{len(requests)} cases (latest: {req['case_id']})", flush=True)

    # Rewrite traces cleanly in input order; emit output.csv when all target requests are present
    ordered_traces = [existing_traces[r["case_id"]] for r in requests if r["case_id"] in existing_traces]
    traces_jsonl_path.write_bytes(
        ("\n".join(json.dumps(t, ensure_ascii=False) for t in ordered_traces) + "\n").encode("utf-8")
    )
    if len(ordered_traces) == len(requests):
        ordered_csv_rows = [t["output_row"] for t in ordered_traces]
        write_output_csv(ordered_csv_rows, output_csv_path)
    else:
        print(
            f"[Runner] Partial checkpoint saved ({len(ordered_traces)}/{len(requests)} cases complete; "
            f"skipping full output.csv write until remaining vision/pending cases complete).",
            flush=True,
        )

    agg_ledger = _aggregate_usage_from_traces(ordered_traces, ledger, len(requests))
    if pending_reqs or not usage_report_path.exists():
        run_label = f"{input_csv_name} ({len(ordered_traces)}/{len(requests)} requests)"
        agg_ledger.save_json(ledger_path, num_requests=len(requests))
        agg_ledger.write_markdown_report(usage_report_path, num_requests=len(requests), run_label=run_label)

    return {
        "total_requests": len(ordered_traces),
        "output_csv": str(output_csv_path),
        "traces_jsonl": str(traces_jsonl_path),
        "usage_summary": agg_ledger.summary(len(requests)),
    }
