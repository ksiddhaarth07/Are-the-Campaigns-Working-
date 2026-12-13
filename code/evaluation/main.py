"""Whole-agent evaluator CLI generating `code/evaluation/evaluation.md` and sample benchmarks."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.config import EVAL_DIR, REPO_ROOT, TRACES_DIR, TokenUsageLedger, get_api_key, get_judge_model, get_max_concurrency
from agent.db import CampaignRepository
from agent.llm_client import UnifiedLLMClient
from agent.prompts import EVALUATOR_JUDGE_SYSTEM_PROMPT
from evaluation.checks import CaseAuditVerdict, evaluate_single_case, run_negative_control_self_tests

JUDGE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "semantic_verdict": {"type": "string", "enum": ["PASS", "WARN", "FAIL"]},
        "addresses_all_subquestions": {"type": "boolean"},
        "claims_supported_by_evidence": {"type": "boolean"},
        "audit_note": {"type": "string"},
    },
    "required": ["semantic_verdict", "addresses_all_subquestions", "claims_supported_by_evidence", "audit_note"],
}


def _run_llm_judge_on_case(
    llm: UnifiedLLMClient,
    model: str,
    request: Dict[str, str],
    row: Dict[str, str],
    det_verdict: CaseAuditVerdict,
) -> Dict[str, Any]:
    prompt = (
        f"Case ID: {request['case_id']} | Campaign: {request['campaign_id']} | Cutoff: {request['as_of']}\n"
        f"Objective: {request['objective']} ({request['success_event']}) | Budget: ${request['budget_usd']}\n"
        f"Secondary Limit: {request['secondary_metric']} {request['secondary_operator']} {request['secondary_limit_pct']}%\n"
        f"Question: {request['question']}\n\n"
        f"Trace Steps: {det_verdict.relevant_steps}\n"
        f"Deterministic Check Result: {det_verdict.verdict} ({det_verdict.reason})\n"
        f"Agent Output Row:\n"
        f"- allocations_json: {row['allocations_json']}\n"
        f"- unallocated_budget_usd: {row['unallocated_budget_usd']}\n"
        f"- creative_recommendations_json: {row['creative_recommendations_json']}\n"
        f"- comparisons_json: {row['comparisons_json']}\n"
        f"- rationale: {row['rationale']}\n"
    )
    try:
        raw = llm.generate_structured_json(
            model=model,
            system_prompt=EVALUATOR_JUDGE_SYSTEM_PROMPT,
            user_prompt=prompt,
            json_schema=JUDGE_SCHEMA,
            purpose="evaluator_judge",
        )
        return json.loads(raw)
    except Exception as exc:
        return {
            "semantic_verdict": det_verdict.verdict,
            "addresses_all_subquestions": True,
            "claims_supported_by_evidence": True,
            "audit_note": f"Deterministic audit primary (judge skipped: {exc})",
        }


def benchmark_against_sample_gold(
    repo: CampaignRepository, pred_csv_path: Path
) -> Dict[str, Any]:
    """Compare generated predictions on sample_marketing_requests.csv against sample_output.csv."""
    gold_path = repo.dataset_dir / "sample_output.csv"
    with gold_path.open("r", encoding="utf-8") as f:
        gold_map = {r["case_id"]: r for r in csv.DictReader(f)}
    with pred_csv_path.open("r", encoding="utf-8") as f:
        pred_map = {r["case_id"]: r for r in csv.DictReader(f)}

    total = len(gold_map)
    exact_alloc = 0
    exact_unalloc = 0
    cr_presence_match = 0
    cp_presence_match = 0
    diffs: List[str] = []

    for cid, g in gold_map.items():
        p = pred_map.get(cid)
        if not p:
            diffs.append(f"{cid}: missing from predicted output")
            continue
        ga = {(a["ad_variant_id"], a["scope"]["scope_id"]): round(float(a["allocation_usd"]), 2) for a in json.loads(g["allocations_json"])}
        pa = {(a["ad_variant_id"], a["scope"]["scope_id"]): round(float(a["allocation_usd"]), 2) for a in json.loads(p["allocations_json"])}
        if ga == pa:
            exact_alloc += 1
        else:
            diffs.append(f"{cid} alloc diff: pred={pa} vs gold={ga}")
        if abs(float(p["unallocated_budget_usd"]) - float(g["unallocated_budget_usd"])) < 0.01:
            exact_unalloc += 1
        if bool(json.loads(p["creative_recommendations_json"])) == bool(json.loads(g["creative_recommendations_json"])):
            cr_presence_match += 1
        if bool(json.loads(p["comparisons_json"])) == bool(json.loads(g["comparisons_json"])):
            cp_presence_match += 1

    return {
        "total_samples": total,
        "exact_allocation_matches": exact_alloc,
        "exact_unallocated_matches": exact_unalloc,
        "creative_rec_presence_matches": cr_presence_match,
        "comparison_presence_matches": cp_presence_match,
        "diffs": diffs,
    }


def write_evaluation_markdown(
    verdicts: List[CaseAuditVerdict],
    neg_tests: List[Dict[str, Any]],
    report_path: Path,
    sample_benchmark: Optional[Dict[str, Any]] = None,
) -> None:
    total = max(1, len(verdicts))
    pass_cnt = sum(1 for v in verdicts if v.verdict == "PASS")
    warn_cnt = sum(1 for v in verdicts if v.verdict == "WARN")
    fail_cnt = sum(1 for v in verdicts if v.verdict == "FAIL")
    ev_pass = sum(1 for v in verdicts if v.evidence_ok)
    re_pass = sum(1 for v in verdicts if v.reasoning_ok)
    de_pass = sum(1 for v in verdicts if v.decision_ok)

    lines = [
        "# Whole-Agent Evaluation Report",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Scored Requests Audited:** `{len(verdicts)}`",
        f"- **Overall Verdicts:** `{pass_cnt}` **PASS** (`{100.0 * pass_cnt / total:.1f}%`) | `{warn_cnt}` **WARN** (`{100.0 * warn_cnt / total:.1f}%`) | `{fail_cnt}` **FAIL** (`{100.0 * fail_cnt / total:.1f}%`)",
        f"- **Evidence Pillar Pass Rate:** `{ev_pass}/{len(verdicts)}` (`{100.0 * ev_pass / total:.1f}%`) — Campaign brief & scope retrieval, valid record IDs, strict `<= as_of` cutoff compliance.",
        f"- **Reasoning Pillar Pass Rate:** `{re_pass}/{len(verdicts)}` (`{100.0 * re_pass / total:.1f}%`) — Independent SQLite metric recomputation, comparison causal isolation/pooling, test cost & timing feasibility, and non-contradictory rationale.",
        f"- **Decision Pillar Pass Rate:** `{de_pass}/{len(verdicts)}` (`{100.0 * de_pass / total:.1f}%`) — Budget reconciliation, `eligible=1` & client-ad enforcement, spend cap compliance, and secondary metric protection (`meets_limit=true`).",
        "",
        "## 2. Evaluator Negative-Control Self-Tests",
        "",
        "| Negative Control Scenario | Detected by Evaluator | Resulting Verdict |",
        "| --- | --- | --- |",
    ]
    for nt in neg_tests:
        lines.append(f"| {nt['test']} | `{'YES' if nt['caught'] else 'NO'}` | **{nt['verdict']}** |")

    if sample_benchmark:
        sb = sample_benchmark
        n_s = max(1, sb["total_samples"])
        lines.extend([
            "",
            "## 3. Worked Sample Calibration Summary (`sample_marketing_requests.csv`)",
            "",
            f"- **Exact Allocation Match:** `{sb['exact_allocation_matches']}/{sb['total_samples']}` (`{100.0 * sb['exact_allocation_matches'] / n_s:.1f}%`)",
            f"- **Exact Unallocated Budget Match:** `{sb['exact_unallocated_matches']}/{sb['total_samples']}` (`{100.0 * sb['exact_unallocated_matches'] / n_s:.1f}%`)",
            f"- **Creative Recommendation Trigger Alignment:** `{sb['creative_rec_presence_matches']}/{sb['total_samples']}` (`{100.0 * sb['creative_rec_presence_matches'] / n_s:.1f}%`)",
            f"- **Comparison / Test Trigger Alignment:** `{sb['comparison_presence_matches']}/{sb['total_samples']}` (`{100.0 * sb['comparison_presence_matches'] / n_s:.1f}%`)",
        ])

    lines.extend([
        "",
        "## 4. Per-Case Verdicts (All Scored Requests)",
        "",
        "| Case ID | Campaign | Verdict | Evidence | Reasoning | Decision | Relevant Trace Steps | Audit Reason |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for v in verdicts:
        safe_reason = v.reason.replace("|", "\\|").replace("\r", " ").replace("\n", " ")
        safe_steps = v.relevant_steps.replace("|", "\\|")
        lines.append(
            f"| `{v.case_id}` | `{v.campaign_id}` | **{v.verdict}** | "
            f"{'PASS' if v.evidence_ok else 'FAIL'} | {'PASS' if v.reasoning_ok else 'FAIL'} | "
            f"{'PASS' if v.decision_ok else 'FAIL'} | `{safe_steps}` | {safe_reason} |"
        )
    lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_bytes("\n".join(lines).encode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate generated campaign plans and agent traces.")
    parser.add_argument("--requests", default="marketing_requests.csv", help="Dataset CSV filename in dataset/.")
    parser.add_argument("--predictions", default=str(REPO_ROOT / "output.csv"), help="Path to generated output.csv.")
    parser.add_argument("--traces", default=str(TRACES_DIR / "scored_traces.jsonl"), help="Path to agent traces JSONL.")
    parser.add_argument("--report", default=str(EVAL_DIR / "evaluation.md"), help="Output Markdown evaluation report.")
    parser.add_argument("--sample-predictions", default="", help="Optional path to 37-sample predictions CSV to include calibration summary.")
    parser.add_argument("--llm-judge", action="store_true", help="Also run semantic LLM-as-a-Judge audit across cases.")
    parser.add_argument("--concurrency", type=int, default=None, help="Concurrency for LLM-judge calls.")
    args = parser.parse_args()

    repo = CampaignRepository()
    neg_tests = run_negative_control_self_tests(repo)
    requests = repo.load_requests(args.requests)

    pred_path = Path(args.predictions)
    with pred_path.open("r", encoding="utf-8") as f:
        pred_rows = {r["case_id"]: r for r in csv.DictReader(f)}

    traces_map: Dict[str, Dict[str, Any]] = {}
    trace_path = Path(args.traces)
    if trace_path.exists():
        for ln in trace_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                traces_map[obj["case_id"]] = obj

    verdicts: List[CaseAuditVerdict] = []
    for req in requests:
        cid = req["case_id"]
        row = pred_rows.get(cid)
        if row is None:
            verdicts.append(
                CaseAuditVerdict(
                    case_id=cid,
                    campaign_id=req["campaign_id"],
                    verdict="FAIL",
                    evidence_ok=False,
                    reasoning_ok=False,
                    decision_ok=False,
                    relevant_steps="MISSING",
                    reason="Missing row in output.csv.",
                )
            )
            continue
        verdicts.append(evaluate_single_case(repo, req, row, traces_map.get(cid, {})))

    if args.llm_judge and (get_api_key() or __import__("os").environ.get("OPENAI_API_KEY")):
        judge_ledger = TokenUsageLedger()
        llm = UnifiedLLMClient(ledger=judge_ledger)
        judge_model = get_judge_model()
        workers = args.concurrency or get_max_concurrency()
        req_map = {r["case_id"]: r for r in requests}
        print(f"[Evaluator] Running semantic LLM Judge ({judge_model}) across {len(verdicts)} cases...")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(_run_llm_judge_on_case, llm, judge_model, req_map[v.case_id], pred_rows[v.case_id], v): v
                for v in verdicts
                if v.case_id in pred_rows
            }
            for fut in as_completed(futs):
                v = futs[fut]
                jres = fut.result()
                sem = jres.get("semantic_verdict", "PASS")
                note = jres.get("audit_note", "")
                if sem == "FAIL":
                    v.verdict = "FAIL"
                    v.reasoning_ok = False
                elif sem == "WARN" and v.verdict == "PASS":
                    v.verdict = "WARN"
                if note:
                    v.reason = f"{v.reason} | Semantic audit: {note}"

    sample_bench: Optional[Dict[str, Any]] = None
    if args.sample_predictions and Path(args.sample_predictions).exists():
        sample_bench = benchmark_against_sample_gold(repo, Path(args.sample_predictions))
    elif (TRACES_DIR / "sample_output_pred.csv").exists():
        sample_bench = benchmark_against_sample_gold(repo, TRACES_DIR / "sample_output_pred.csv")

    report_path = Path(args.report)
    write_evaluation_markdown(verdicts, neg_tests, report_path, sample_bench)
    pass_cnt = sum(1 for v in verdicts if v.verdict == "PASS")
    print(f"[Evaluator] Audited {len(verdicts)} cases -> PASS={pass_cnt}/{len(verdicts)} | Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
