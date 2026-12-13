"""Main CLI entry point for generating campaign plans (`output.csv`) and usage metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure local imports resolve regardless of working directory
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.config import EVAL_DIR, REPO_ROOT, TRACES_DIR
from agent.runner import run_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Multimodal Marketing Campaign Investment Agent."
    )
    parser.add_argument(
        "--input",
        default="marketing_requests.csv",
        help="CSV filename inside dataset/ (default: marketing_requests.csv; use sample_marketing_requests.csv for validation).",
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "output.csv"),
        help="Destination path for generated output.csv (default: <repo_root>/output.csv).",
    )
    parser.add_argument(
        "--traces",
        default=str(TRACES_DIR / "scored_traces.jsonl"),
        help="Destination JSONL path for agent execution traces.",
    )
    parser.add_argument(
        "--usage-report",
        default=str(EVAL_DIR / "usage_report.md"),
        help="Destination Markdown path for token usage and cost report.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of rows to run (for smoke testing).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Worker concurrency override.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore existing checkpointed traces and rerun all cases from scratch.",
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Process only pending text-only requests (skipping image/video vision cases for Gemini VLM).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = run_dataset(
        input_csv_name=args.input,
        output_csv_path=Path(args.output),
        traces_jsonl_path=Path(args.traces),
        usage_report_path=Path(args.usage_report),
        limit=args.limit,
        concurrency=args.concurrency,
        resume=not args.fresh,
        text_only=args.text_only,
    )
    totals = summary["usage_summary"]["totals"]
    print(
        f"[Done] Wrote {summary['total_requests']} rows to {summary['output_csv']} | "
        f"Calls={totals['calls']} | Tokens={totals['total_tokens']:,} | EstCost=${totals['estimated_total_cost_usd']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
