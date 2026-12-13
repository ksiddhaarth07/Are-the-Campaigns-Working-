# Campaign Budget & Experimentation Agent — HackerRank Orchestrate (Dec 2026)

## Architecture Overview

This solution implements a **bounded tool-calling multimodal agent** paired with an **exact temporal/financial solver**, an **asymmetric deterministic guardrail verifier**, and a **three-pillar whole-agent evaluator**:

- **`code/agent/db.py` (`CampaignRepository`)**: Read-only SQLite URI (`?mode=ro`) query layer across all 8 campaign databases (`ads`, `case_scopes`, `ad_limits`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`) and `campaign_briefs/*.md`. Strictly filters all historical evidence by `delivery_date <= as_of` and `reported_on <= as_of`.
- **`code/agent/multimodal.py` (`CreativeMediaInspector`)**: Inspects `.jpg` still ads and `.mp4` video assets (extracting OpenCV keyframes aligned to regular intervals and `video_segment_metrics` timestamp windows) using a Vision-Language Model (VLM). Caches structured visual/timestamp analyses by SHA-256 content hash (`code/traces/creative_vlm_cache.json`) across the 88 shared media files while supporting targeted `focus_question` re-inspection.
- **`code/agent/tools.py` (`CampaignToolkit`)**: Exposes 6 structured domain tools to the LLM planner:
  1. `get_campaign_brief`
  2. `query_case_performance_and_limits`
  3. `query_ab_comparisons`
  4. `query_peer_benchmarks`
  5. `inspect_creatives_and_segments`
  6. `solve_allocation_and_feasibility`
- **`code/agent/solver.py`**: Reconstructs scope caps (`case_scopes.max_spend_usd`), active ad caps (`ad_limits.max_spend_usd` and per-ad signed contribution terms in `ad_limits.reason` or request text), multi-delivery disjoint pooling, marginal return per dollar ranking (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`), single-block projected reservations (`floor(price * hist_outcomes / hist_spend)`), and proposed A/B test cost & settlement-window deadline feasibility.
- **`code/agent/verifier.py` & `code/agent/runner.py`**: Executes a bounded tool-calling loop (`MAX_TOOL_ITERATIONS = 6`, `tenacity` exponential-backoff retries), validates schema-enforced JSON output against deterministic financial, eligibility (`eligible = 1`), secondary-limit (`meets_limit = true`), and citation-cutoff (`<= as_of`) invariants, runs up to `MAX_REPAIR_ATTEMPTS = 2` self-repair turns on any violation, and enforces a deterministic fail-safe gate so the LLM can never violate budget reconciliation or fund an ineligible/limit-failing placement.

---

## Setup Instructions

From the repository root:

```bash
python3 -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r code/requirements.txt
```

Configure your runtime model API key in the environment or a local `.env` file (see `code/.env.example`; keep real credentials out of version control and archives):

**Option A — Google Gemini API:**
```bash
export LLM_PROVIDER="gemini"
export GEMINI_API_KEY="your-gemini-api-key"
export GEMINI_AGENT_MODEL="gemini-3.1-flash-lite"
export GEMINI_VLM_MODEL="gemini-3.5-flash-lite"
```

**Option B — NVIDIA NIM / OpenAI-Compatible Endpoint (used to complete the scored run):**
```bash
export LLM_PROVIDER="openai"
export OPENAI_BASE_URL="https://integrate.api.nvidia.com/v1"
export OPENAI_API_KEY="your-nvidia-nim-api-key"
export OPENAI_MODEL="nvidia/nemotron-3.5-lightning-30b-a3b"
export OPENAI_VLM_MODEL="nvidia/nemotron-3.5-super-vl-120b-a12b"
export NIM_MIN_INTERVAL_SEC="1.6"
```

- `NIM_MIN_INTERVAL_SEC` (default `1.6`) enforces a process-wide minimum spacing between outbound NVIDIA NIM requests across worker threads to stay within the ~40 RPM rate limit.
- Optional `--text-only` flag routes non-vision requests to a local or OpenAI-compatible endpoint while preserving cached VLM analyses.

---

## Reproducing `output.csv` and Evaluation Reports

1. **Generate `output.csv` (all 500 scored requests), execution traces (`code/traces/scored_traces.jsonl`), and token/cost report (`code/evaluation/usage_report.md`):**

```bash
python3 code/main.py --fresh
```

*(Optional validation run on the 37 worked sample cases: `python3 code/main.py --input sample_marketing_requests.csv --output code/traces/sample_output_pred.csv --traces code/traces/sample_traces.jsonl --fresh`)*

2. **Run the whole-agent 3-pillar evaluator to produce `code/evaluation/evaluation.md` (including negative-control self-tests and one verdict per scored `case_id`):**

```bash
python3 code/evaluation/main.py
# Optional semantic LLM-as-a-Judge pass:
# python3 code/evaluation/main.py --llm-judge
```

3. **Run the automated unit and integration test suite (`code/tests/test_agent.py`):**

```bash
python3 -m unittest discover -s code/tests -v
```

---

## How the Agent Uses Comparisons and Creatives

- **Completed A/B Comparisons (`status: "analyzed"`)**: `query_ab_comparisons` joins `ab_tests.sqlite` (`reported_on <= as_of`) strictly to deliveries belonging to the current `case_id`'s scopes (preventing cross-case leakage from other requests in the same campaign) and pre-computes arm-level spend, qualifying outcomes, cost per outcome, secondary rates, and limit pass/fail flags. The agent credits a specific creative element only when all other factors (audience, placement, offer, product/flavor, spend) were held fixed; when multiple factors varied simultaneously, it attributes the result to the full tested variant and proposes a controlled follow-up test isolating the single element.
- **Multi-Delivery Arm Pooling**: Multi-delivery treatment arms are pooled (`sum(spend_usd)`, `sum(outcomes)`, `sum(numerator)/sum(denominator)`) **only** when `assignment_method` confirms a disjoint, deduplicated subject roster (`poolable_across_deliveries = true`). Contaminated refill flights, open countertop QR repeat-shopper batches, household overlaps, and unlinked replay rosters are flagged non-poolable.
- **Peer Benchmarks**: `query_peer_benchmarks` inspects `ad_source = 'peer'` creatives for testable creative ideas while checking whether goal, audience, bundled incentives, and measurement windows are comparable before accepting peer performance as a benchmark.
- **Proposed Future Tests (`status: "proposed"`)**: Today's rollout allocation is strictly based on settled `<= as_of` evidence (`unallocated_budget_usd` reflects rollout allocations only). When test pricing or a result deadline is specified, `solve_allocation_and_feasibility` computes `estimated_cost_usd` (all arms + one-time fees), `available_for_test_usd` (`== unallocated_budget_usd`), `fits_budget`, and `fits_deadline` (`delivery_days + settlement_window_days <= result_deadline - as_of`).

---

## How the Evaluator Reviews Decisions

`code/evaluation/main.py` (`code/evaluation/checks.py`) audits every scored request and trace across three pillars:

1. **Evidence**: Verifies tool trace retrieval (`get_campaign_brief`, `query_case_performance_and_limits`), non-empty `evidence_refs_json`, and SQLite existence + `reported_on <= as_of` cutoff compliance for every cited `source_id`.
2. **Reasoning**: Independently recomputes all `decision_metrics_json` values, statuses, and `meets_limit` flags from raw SQLite tables; verifies comparison structure, test cost/budget math, creative references, and optional semantic LLM-as-a-Judge faithfulness (`--llm-judge`).
3. **Decision**: Audits exact budget reconciliation (`sum(allocations) + unallocated == budget_usd`), `eligible = 1` scope ownership, `ad_source = 'campaign'`, scope and `ad_limits` cap adherence, secondary metric compliance (`meets_limit = true`), and solver optimality parity. It also runs three built-in negative-control self-tests (hallucinated/post-cutoff citation, secondary limit breach, budget mismatch) to confirm failure detection.

---

## Final Scored Run Summary & Verified Metrics

- **Models Used:**
  - **Primary Agent LLMs:** `nvidia/nemotron-3.5-lightning-30b-a3b` (`356` cases via NVIDIA NIM), `nvidia/nemotron-3.5-super-vl-120b-a12b` (`11` cases via NVIDIA NIM), `gemini-3.1-flash-lite` (`118` cases via Google Gemini API), and `gemini-3.5-flash-lite` (`15` cases via Google Gemini API).
  - **Multimodal Vision-Language Models (VLM):** `gemini-3.5-flash-lite` and `nvidia/nemotron-3.5-super-vl-120b-a12b` (content-hash cached across all 88 shared media files in `code/traces/creative_vlm_cache.json`).
- **3-Pillar Evaluator (`evaluation/evaluation.md`):** **`500 PASS` (`100.0%`) | `0 WARN` (`0.0%`) | `0 FAIL` (`0.0%`)**
  - Evidence Pillar: `500/500` (`100.0%`) | Reasoning Pillar: `500/500` (`100.0%`) | Decision Pillar: `500/500` (`100.0%`)
  - Negative-Control Self-Tests: `3/3` caught (**FAIL** on post-cutoff/hallucinated citation, secondary-limit violation, and budget mismatch).
  - Full audit history and post-audit targeted fixes are preserved in `evaluation/adversarial_review.md`.
- **Unit & Integration Test Suite (`code/tests/test_agent.py`):** `18/18` passing (`python3 -m unittest discover -s code/tests -v`).
- **Execution & Provider Split (`code/traces/scored_traces.jsonl`, `500/500` `verifier_passed=True`, `0` zero-tool-call rows):**

| Provider | Cases | Clean (0 Repairs) | Self-Repaired (1–2 Repairs) | Deterministic Fail-Safe | Zero-Tool Calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Google Gemini (`gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`) | 133 | 75 (`56.4%`) | 51 (`38.3%`) | 7 (`5.3%`) | 0 |
| NVIDIA NIM (`nemotron-3.5-lightning-30b-a3b`, `nemotron-3.5-super-vl-120b-a12b`) | 367 | 277 (`75.5%`) | 69 (`18.8%`) | 21 (`5.7%`) | 0 |
| **Total** | **500** | **352 (`70.4%`)** | **120 (`24.0%`)** | **28 (`5.6%`)** | **0** |

---

## Reproducibility, Model Costs, and Nondeterminism

- **Deterministic Core**: Budget reconciliation, primary/secondary metric values, status classifications (`confirmed`, `pending`, `unavailable`, `partial_window`, `projected`), spend caps (including inline shared caps, indivisible signed blocks, fixed bundle knapsacks, bounded cohort worst-case checks, placement-clearance filtering, and signed reconciliation precedence), and rollout allocations are deterministically verified and locked by `solver.py` and `verifier.py`, making numeric allocations and metrics 100% reproducible across runs.
- **Bounded LLM/VLM Nondeterminism**: Natural-language phrasing in `rationale`, `creative_recommendations_json`, `comparisons_json`, and `evidence_refs_json` details is generated by the LLM/VLM at low temperature and may vary slightly in wording across reruns while remaining schema-validated and citation-checked.
- **Cost & Token Efficiency**: Content-addressed caching of VLM analyses across the 88 shared media files reduces redundant multimodal calls across the 500 requests; exact call counts (`2,113`), input/output tokens (`16,574,101` in / `642,188` out = `17,216,289` total), and estimated USD cost (`$1.7796`, `$0.003559`/request) are reported in `evaluation/usage_report.md`.
