"""Configuration, environment loading, and token/cost usage ledger."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
TRACES_DIR = CODE_DIR / "traces"
EVAL_DIR = CODE_DIR / "evaluation"

# Load .env from repo root, code/, or user home without overriding explicit env vars
for env_candidate in (REPO_ROOT / ".env", CODE_DIR / ".env", Path.home() / ".env"):
    try:
        if env_candidate.exists():
            load_dotenv(env_candidate, override=False)
    except OSError:
        pass


# Estimated USD per 1,000,000 tokens (input, output) for usage_report.md cost estimation
MODEL_PRICING_PER_1M: Dict[str, tuple[float, float]] = {
    "gemini-4-hydrogen": (0.30, 1.20),
    "gemini-4-argon": (1.25, 5.00),
    "gemini-4-carbon": (2.50, 10.00),
    "gemini-3.8-flash": (0.30, 1.20),
    "gemini-3.7-flash": (0.25, 1.00),
    "gemini-3.6-flash": (0.20, 0.80),
    "gemini-3.5-flash": (0.20, 0.80),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.075, 0.30),
    "gemma-4-31b-it": (0.10, 0.30),
    "gemma-4-26b-a4b-it": (0.08, 0.25),
    "nvidia/nemotron-3.5-lightning-30b-a3b": (0.10, 0.30),
    "nvidia/nemotron-3.5-bolt-e4b": (0.05, 0.15),
    "nvidia/nemotron-3.5-super-vl-120b-a12b": (0.30, 0.90),
    "qwen3:4b": (0.0, 0.0),
}
DEFAULT_PRICING_PER_1M = (0.15, 0.60)


def get_api_key() -> str:
    """Resolve Gemini API key from environment without logging its value."""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    return key.strip()


def _is_openai_provider() -> bool:
    explicit = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if explicit == "openai":
        return True
    if explicit == "gemini":
        return False
    return bool(os.environ.get("OPENAI_BASE_URL", "").strip())


def get_agent_model() -> str:
    if _is_openai_provider():
        base = (os.environ.get("OPENAI_BASE_URL") or "").lower()
        default_m = "nvidia/nemotron-3.5-lightning-30b-a3b" if "nvidia.com" in base else "qwen3:4b"
        return os.environ.get("OPENAI_MODEL", default_m).strip()
    return os.environ.get("GEMINI_AGENT_MODEL", "gemini-3.1-flash-lite").strip()


def get_ollama_num_ctx() -> Optional[int]:
    raw = os.environ.get("OLLAMA_NUM_CTX", "").strip()
    if not raw:
        return 8192 if "11434" in (os.environ.get("OPENAI_BASE_URL") or "") else None
    try:
        return int(raw)
    except ValueError:
        return 8192


def get_fallback_models() -> List[str]:
    raw = os.environ.get(
        "GEMINI_FALLBACK_MODELS",
        "gemini-3.5-flash-lite,gemini-3.6-flash,gemini-3.8-flash",
    )
    return [m.strip() for m in raw.split(",") if m.strip()]


def get_vlm_model() -> str:
    if _is_openai_provider():
        base = (os.environ.get("OPENAI_BASE_URL") or "").lower()
        default_v = "nvidia/nemotron-3.5-super-vl-120b-a12b" if "nvidia.com" in base else get_agent_model()
        return os.environ.get("OPENAI_VLM_MODEL", default_v).strip()
    return os.environ.get("GEMINI_VLM_MODEL", os.environ.get("GEMINI_AGENT_MODEL", "gemini-3.1-flash-lite")).strip()


def get_judge_model() -> str:
    if _is_openai_provider():
        return os.environ.get("OPENAI_JUDGE_MODEL", get_agent_model()).strip()
    return os.environ.get("GEMINI_JUDGE_MODEL", os.environ.get("GEMINI_AGENT_MODEL", "gemini-3.1-flash-lite")).strip()


def get_max_concurrency() -> int:
    try:
        return max(1, int(os.environ.get("MAX_CONCURRENCY", "3")))
    except ValueError:
        return 3


@dataclass
class ModelStats:
    provider: str
    model: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def estimated_cost_usd(self) -> float:
        in_rate, out_rate = MODEL_PRICING_PER_1M.get(self.model, DEFAULT_PRICING_PER_1M)
        return (self.input_tokens / 1_000_000.0) * in_rate + (self.output_tokens / 1_000_000.0) * out_rate

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
        }


@dataclass
class TokenUsageLedger:
    """Thread-safe token and cost tracker across VLM and agent LLM calls."""

    by_model: Dict[str, ModelStats] = field(default_factory=dict)
    by_purpose: Dict[str, Dict[str, int]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        purpose: str = "campaign_agent",
        provider: str = "Google Gemini API",
    ) -> None:
        in_tok = max(0, int(input_tokens or 0))
        out_tok = max(0, int(output_tokens or 0))
        key = f"{provider}::{model}"
        with self._lock:
            stats = self.by_model.get(key)
            if stats is None:
                stats = ModelStats(provider=provider, model=model)
                self.by_model[key] = stats
            stats.calls += 1
            stats.input_tokens += in_tok
            stats.output_tokens += out_tok

            p = self.by_purpose.setdefault(
                purpose, {"calls": 0, "input_tokens": 0, "output_tokens": 0}
            )
            p["calls"] += 1
            p["input_tokens"] += in_tok
            p["output_tokens"] += out_tok

    def load_existing_json(self, path: Path) -> None:
        """Merge prior run token usage from usage_ledger.json when resuming across sessions/providers."""
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        with self._lock:
            for m in data.get("models", []):
                prov = m.get("provider", "Google Gemini API")
                mod = m.get("model", "unknown")
                key = f"{prov}::{mod}"
                stats = self.by_model.get(key) or ModelStats(provider=prov, model=mod)
                stats.calls += int(m.get("calls", 0))
                stats.input_tokens += int(m.get("input_tokens", 0))
                stats.output_tokens += int(m.get("output_tokens", 0))
                self.by_model[key] = stats
            for purpose, p in (data.get("by_purpose") or {}).items():
                cur = self.by_purpose.setdefault(purpose, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
                cur["calls"] += int(p.get("calls", 0))
                cur["input_tokens"] += int(p.get("input_tokens", 0))
                cur["output_tokens"] += int(p.get("output_tokens", 0))

    def summary(self, num_requests: int) -> Dict[str, Any]:
        n = max(1, num_requests)
        with self._lock:
            models_list: List[Dict[str, Any]] = [
                s.to_dict() for _, s in sorted(self.by_model.items())
            ]
            total_calls = sum(m["calls"] for m in models_list)
            total_in = sum(m["input_tokens"] for m in models_list)
            total_out = sum(m["output_tokens"] for m in models_list)
            total_tok = total_in + total_out
            total_cost = sum(s.estimated_cost_usd for s in self.by_model.values())
            return {
                "num_requests": num_requests,
                "models": models_list,
                "by_purpose": dict(self.by_purpose),
                "totals": {
                    "calls": total_calls,
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                    "total_tokens": total_tok,
                    "avg_tokens_per_request": round(total_tok / n, 2),
                    "avg_input_tokens_per_request": round(total_in / n, 2),
                    "avg_output_tokens_per_request": round(total_out / n, 2),
                    "estimated_total_cost_usd": round(total_cost, 4),
                    "estimated_cost_per_request_usd": round(total_cost / n, 6),
                },
            }

    def save_json(self, path: Path, num_requests: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.summary(num_requests)
        path.write_bytes(json.dumps(data, indent=2, ensure_ascii=False).replace("\r\n", "\n").encode("utf-8"))

    def write_markdown_report(self, path: Path, num_requests: int, run_label: str = "Full 500-Request Scored Run") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        s = self.summary(num_requests)
        t = s["totals"]
        lines = [
            "# Token Usage and Cost Analysis",
            "",
            f"- **Run Scope:** {run_label} (`{num_requests}` marketing requests)",
            f"- **Total Model Calls:** `{t['calls']:,}`",
            f"- **Total Input Tokens:** `{t['input_tokens']:,}` (avg `{t['avg_input_tokens_per_request']:,.2f}` / request)",
            f"- **Total Output Tokens:** `{t['output_tokens']:,}` (avg `{t['avg_output_tokens_per_request']:,.2f}` / request)",
            f"- **Total Tokens:** `{t['total_tokens']:,}` (avg `{t['avg_tokens_per_request']:,.2f}` / request)",
            f"- **Estimated Total Cost (USD):** `${t['estimated_total_cost_usd']:.4f}`",
            f"- **Estimated Cost per Request (USD):** `${t['estimated_cost_per_request_usd']:.6f}`",
            "",
            "## Per-Model Breakdown",
            "",
            "| Provider | Model Name | Model Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Est. Total Cost (USD) | Est. Cost / Request (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        n = max(1, num_requests)
        for m in s["models"]:
            in_rate, out_rate = MODEL_PRICING_PER_1M.get(m["model"], DEFAULT_PRICING_PER_1M)
            cost = (m["input_tokens"] / 1_000_000.0) * in_rate + (m["output_tokens"] / 1_000_000.0) * out_rate
            lines.append(
                f"| {m['provider']} | `{m['model']}` | {m['calls']:,} | {m['input_tokens']:,} | {m['output_tokens']:,} | "
                f"{m['total_tokens']:,} | {m['total_tokens'] / n:,.2f} | ${cost:.4f} | ${cost / n:.6f} |"
            )
        lines.append(
            f"| **Overall Total** | **All Models** | **{t['calls']:,}** | **{t['input_tokens']:,}** | **{t['output_tokens']:,}** | "
            f"**{t['total_tokens']:,}** | **{t['avg_tokens_per_request']:,.2f}** | **${t['estimated_total_cost_usd']:.4f}** | **${t['estimated_cost_per_request_usd']:.6f}** |"
        )
        lines.extend([
            "",
            "## Call Purpose Breakdown (Token Efficiency & Caching)",
            "",
            "| Component / Stage | Calls | Input Tokens | Output Tokens | Total Tokens |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for purpose, p in sorted(s["by_purpose"].items()):
            ptot = p["input_tokens"] + p["output_tokens"]
            lines.append(
                f"| `{purpose}` | {p['calls']:,} | {p['input_tokens']:,} | {p['output_tokens']:,} | {ptot:,} |"
            )
        rate_parts = []
        for m in s["models"]:
            in_r, out_r = MODEL_PRICING_PER_1M.get(m["model"], DEFAULT_PRICING_PER_1M)
            rate_parts.append(f"`{m['model']}`: ${in_r:.2f} input / ${out_r:.2f} output")
        rates_summary = "; ".join(rate_parts) if rate_parts else f"default: ${DEFAULT_PRICING_PER_1M[0]:.2f} input / ${DEFAULT_PRICING_PER_1M[1]:.2f} output"
        lines.extend([
            "",
            "## Pricing Assumptions & Efficiency Notes",
            "",
            "- Multimodal creative inspection caches structured VLM scene/timestamp/visual analyses keyed by SHA-256 hash across the 88 shared media files (`60 .jpg` images and `28 .mp4` videos), preventing redundant vision token consumption across the 500 scored requests while counting all VLM indexing and targeted inspection calls used to produce `output.csv`.",
            f"- Standard reference rates per 1M tokens applied for cost estimation ({rates_summary}). Actual execution used Google Gemini Free Tier and NVIDIA NIM developer credits.",
            "",
        ])
        path.write_bytes("\n".join(lines).encode("utf-8"))
