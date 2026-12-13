"""Unified Gemini (`interactions.create`) and OpenAI-compatible tool-calling & VLM client."""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from google import genai
import httpx
from openai import OpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .config import TokenUsageLedger, get_api_key, get_fallback_models, get_ollama_num_ctx
from .schemas import AgentSynthesisResponse


def classify_gemini_error(exc: Exception) -> str:
    """Classify Gemini API errors into 'rpd' (daily cap), 'rpm' (transient burst/503/timeout), or 'fatal'."""
    msg = str(exc).lower()
    rpd_markers = ("requests per day", "per day on free tier", "perday", "daily limit", "rpd")
    if any(m in msg for m in rpd_markers):
        return "rpd"
    rpm_markers = ("429", "too_many_requests", "rate limit", "resource_exhausted", "503", "unavailable", "timeout", "timed out")
    if any(m in msg for m in rpm_markers):
        return "rpm"
    return "fatal"


@dataclass
class ToolCallRecord:
    step_index: int
    tool_name: str
    arguments: Dict[str, Any]
    result_preview: str


@dataclass
class AgentTurnResult:
    output_text: str
    tool_calls: List[ToolCallRecord]
    iterations_used: int
    model_used: str


def _detect_provider() -> str:
    explicit = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if explicit in ("gemini", "openai"):
        return explicit
    if os.environ.get("OPENAI_BASE_URL", "").strip():
        return "openai"
    if get_api_key():
        return "gemini"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return "gemini"


class UnifiedLLMClient:
    """Bounded, retry-hardened client supporting Gemini Interactions API and OpenAI-compatible endpoints."""

    def __init__(self, ledger: TokenUsageLedger) -> None:
        self.ledger = ledger
        self.provider = _detect_provider()
        self._gemini: Optional[genai.Client] = None
        self._openai: Optional[OpenAI] = None
        self._exhausted_models: set[str] = set()
        self._quota_lock = threading.Lock()
        if self.provider == "gemini":
            key = get_api_key()
            if not key:
                raise RuntimeError(
                    "Missing GEMINI_API_KEY (or OPENAI_API_KEY). Set it in your environment or ~/.env before running."
                )
            self._gemini = genai.Client(api_key=key)
        else:
            api_key = os.environ.get("OPENAI_API_KEY", "ollama").strip()
            base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or None
            http_cli = httpx.Client(
                timeout=httpx.Timeout(connect=10.0, read=45.0, write=15.0, pool=10.0),
                limits=httpx.Limits(max_keepalive_connections=0, max_connections=16),
            )
            self._openai = OpenAI(api_key=api_key, base_url=base_url, timeout=45.0, max_retries=0, http_client=http_cli)
        self._nim_rate_lock = threading.Lock()
        self._nim_last_req_ts_box = [0.0]

    def clone_with_ledger(self, ledger: TokenUsageLedger) -> "UnifiedLLMClient":
        """Create a lightweight per-case view sharing HTTP clients, quota state, and rate-limiter locks."""
        cloned = object.__new__(UnifiedLLMClient)
        cloned.ledger = ledger
        cloned.provider = self.provider
        cloned._gemini = self._gemini
        cloned._openai = self._openai
        cloned._exhausted_models = self._exhausted_models
        cloned._quota_lock = self._quota_lock
        cloned._nim_rate_lock = self._nim_rate_lock
        cloned._nim_last_req_ts_box = self._nim_last_req_ts_box
        return cloned

    @property
    def provider_label(self) -> str:
        if self.provider == "gemini":
            return "Google Gemini API"
        base = (os.environ.get("OPENAI_BASE_URL") or "").lower()
        if "nvidia.com" in base:
            return "NVIDIA NIM (OpenAI-Compatible)"
        if "localhost" in base or "127.0.0.1" in base:
            return "Local Ollama (OpenAI-Compatible)"
        return "OpenAI-Compatible API"

    def _mark_exhausted(self, model: str) -> None:
        with self._quota_lock:
            if model not in self._exhausted_models:
                self._exhausted_models.add(model)
                print(f"[QuotaRouter] Daily quota exhausted for {model}; routing remaining traffic to fallback models.", flush=True)

    def _candidate_models(self, primary_model: str) -> List[str]:
        ordered = [primary_model] + [m for m in get_fallback_models() if m != primary_model]
        with self._quota_lock:
            return [m for m in ordered if m not in self._exhausted_models]

    def _gemini_create_interaction(self, **kwargs: Any) -> Any:
        """
        Call Gemini Interactions API distinguishing short-term RPM 429 (brief backoff on same model)
        from daily RPD 429 (mark model exhausted and immediately route to next healthy model without burning retries).
        Never loops back into already-exhausted RPD models.
        """
        assert self._gemini is not None
        primary_model = kwargs.get("model", "gemini-3.1-flash-lite")
        candidates = self._candidate_models(primary_model)
        if not candidates:
            raise RuntimeError("All configured Gemini models exhausted daily RPD quota for this session.")
        kwargs.setdefault("timeout", 40.0)
        last_exc: Optional[Exception] = None

        for idx, cand_model in enumerate(candidates):
            call_kw = {**kwargs, "model": cand_model}
            if idx > 0 and "previous_interaction_id" in call_kw:
                break
            for attempt in range(3):
                try:
                    resp = self._gemini.interactions.create(**call_kw)
                    return resp, cand_model
                except Exception as exc:
                    last_exc = exc
                    kind = classify_gemini_error(exc)
                    if kind == "rpd":
                        self._mark_exhausted(cand_model)
                        break  # Immediately failover to next model; 0 retries burned
                    if kind == "rpm":
                        if attempt < 2:
                            time.sleep(min(6.0, 1.5 * (2 ** attempt)))
                            continue
                        break  # Move to next model if transient burst persists
                    raise
        assert last_exc is not None
        raise last_exc

    def _pace_openai_request(self) -> None:
        base = (os.environ.get("OPENAI_BASE_URL") or "").lower()
        if "nvidia.com" not in base:
            return
        min_gap = float(os.environ.get("NIM_MIN_INTERVAL_SEC", "1.6"))
        with self._nim_rate_lock:
            now = time.monotonic()
            wait = (self._nim_last_req_ts_box[0] + min_gap) - now
            if wait > 0:
                time.sleep(wait)
            self._nim_last_req_ts_box[0] = time.monotonic()

    def _openai_chat(self, **kwargs: Any) -> Any:
        assert self._openai is not None
        base = (os.environ.get("OPENAI_BASE_URL") or "").lower()
        primary_model = kwargs.get("model", "nvidia/nemotron-3.5-lightning-30b-a3b")
        nim_fallbacks = [primary_model]
        if "nvidia.com" in base and primary_model == "nvidia/nemotron-3.5-lightning-30b-a3b":
            nim_fallbacks.append("nvidia/nemotron-3.5-bolt-e4b")

        last_exc: Optional[Exception] = None
        for idx, cand_model in enumerate(nim_fallbacks):
            for attempt in range(3):
                self._pace_openai_request()
                call_kw = {**kwargs, "model": cand_model}
                if "nvidia.com" in base:
                    extra = dict(call_kw.get("extra_body") or {})
                    ctk = dict(extra.get("chat_template_kwargs") or {})
                    ctk.setdefault("enable_thinking", False)
                    extra["chat_template_kwargs"] = ctk
                    call_kw["extra_body"] = extra
                    call_kw.setdefault("max_tokens", 4096)
                num_ctx = get_ollama_num_ctx()
                if num_ctx is not None:
                    extra = dict(call_kw.get("extra_body") or {})
                    opts = dict(extra.get("options") or {})
                    opts.setdefault("num_ctx", num_ctx)
                    extra["options"] = opts
                    call_kw["extra_body"] = extra
                try:
                    return self._openai.chat.completions.create(**call_kw)
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc).lower()
                    if "429" in msg or "rate limit" in msg or "503" in msg or "timeout" in msg or "timed out" in msg:
                        if idx + 1 < len(nim_fallbacks) and "429" in msg:
                            break  # Fail over to secondary NIM model immediately
                        time.sleep(min(8.0, 2.0 * (attempt + 1)))
                        continue
                    raise
        assert last_exc is not None
        raise last_exc

    def _record_gemini_usage(self, interaction: Any, model: str, purpose: str) -> None:
        usage = getattr(interaction, "usage", None)
        in_tok = int(getattr(usage, "total_input_tokens", 0) or 0) if usage else 0
        out_tok = int(getattr(usage, "total_output_tokens", 0) or 0) if usage else 0
        thought_tok = int(getattr(usage, "total_thought_tokens", 0) or 0) if usage else 0
        self.ledger.record(
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok + thought_tok,
            purpose=purpose,
            provider=self.provider_label,
        )

    def analyze_multimodal(
        self,
        model: str,
        system_prompt: str,
        user_text: str,
        jpeg_frames: List[bytes],
        purpose: str = "vlm_creative",
    ) -> str:
        """Send 1..N JPEG images/keyframes plus text instructions to the configured VLM."""
        if self.provider == "gemini":
            content: List[Dict[str, Any]] = [
                {
                    "type": "image",
                    "data": base64.b64encode(img_bytes).decode("ascii"),
                    "mime_type": "image/jpeg",
                }
                for img_bytes in jpeg_frames
            ]
            content.append({"type": "text", "text": user_text})
            resp, used_model = self._gemini_create_interaction(
                model=model,
                system_instruction=system_prompt,
                input=[{"type": "user_input", "content": content}],
                generation_config={"thinking_level": "low", "temperature": 0.1},
                store=False,
            )
            self._record_gemini_usage(resp, used_model, purpose)
            return (resp.output_text or "").strip()

        oai_content: List[Dict[str, Any]] = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(b).decode('ascii')}"},
            }
            for b in jpeg_frames
        ]
        oai_content.append({"type": "text", "text": user_text})
        resp = self._openai_chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": oai_content},
            ],
            temperature=0.1,
        )
        u = getattr(resp, "usage", None)
        self.ledger.record(
            model=model,
            input_tokens=int(getattr(u, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(u, "completion_tokens", 0) or 0),
            purpose=purpose,
            provider=self.provider_label,
        )
        return (resp.choices[0].message.content or "").strip()

    def generate_structured_json(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        json_schema: Dict[str, Any],
        purpose: str = "campaign_agent",
    ) -> str:
        """Single-turn schema-constrained JSON generation (used for repair and evaluator judge)."""
        if self.provider == "gemini":
            resp, used_model = self._gemini_create_interaction(
                model=model,
                system_instruction=system_prompt,
                input=user_prompt,
                generation_config={"thinking_level": "low", "temperature": 0.1},
                response_mime_type="application/json",
                response_format=json_schema,
                store=False,
            )
            self._record_gemini_usage(resp, used_model, purpose)
            return (resp.output_text or "{}").strip()

        resp = self._openai_chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt + f"\n\nRespond strictly in JSON matching schema:\n{json.dumps(json_schema)}"},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
        )
        u = getattr(resp, "usage", None)
        self.ledger.record(
            model=model,
            input_tokens=int(getattr(u, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(u, "completion_tokens", 0) or 0),
            purpose=purpose,
            provider=self.provider_label,
        )
        return (resp.choices[0].message.content or "{}").strip()

    def run_tool_calling_agent(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        tool_declarations: List[Dict[str, Any]],
        tool_executor: Callable[[str, Dict[str, Any]], Dict[str, Any]],
        final_json_schema: Dict[str, Any],
        max_iterations: int = 6,
        purpose: str = "campaign_agent",
    ) -> AgentTurnResult:
        """Execute a bounded multi-turn tool-calling loop followed by structured JSON synthesis."""
        if self.provider == "gemini":
            return self._run_gemini_tool_loop(
                model, system_prompt, user_prompt, tool_declarations, tool_executor, final_json_schema, max_iterations, purpose
            )
        return self._run_openai_tool_loop(
            model, system_prompt, user_prompt, tool_declarations, tool_executor, final_json_schema, max_iterations, purpose
        )

    def _run_gemini_tool_loop(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        tool_declarations: List[Dict[str, Any]],
        tool_executor: Callable[[str, Dict[str, Any]], Dict[str, Any]],
        final_json_schema: Dict[str, Any],
        max_iterations: int,
        purpose: str,
    ) -> AgentTurnResult:
        gemini_tools = [{"type": "function", **decl} for decl in tool_declarations]
        gen_cfg = {"thinking_level": "low", "temperature": 0.1}
        records: List[ToolCallRecord] = []
        interaction, active_model = self._gemini_create_interaction(
            model=model,
            system_instruction=system_prompt,
            input=user_prompt,
            tools=gemini_tools,
            generation_config=gen_cfg,
            store=True,
        )
        self._record_gemini_usage(interaction, active_model, purpose)

        iteration = 1
        while iteration < max_iterations:
            calls = [s for s in (interaction.steps or []) if getattr(s, "type", "") == "function_call"]
            if not calls:
                break
            fn_results: List[Dict[str, Any]] = []
            for call in calls:
                args = dict(call.arguments) if isinstance(call.arguments, dict) else {}
                res_dict = tool_executor(call.name, args)
                res_json = json.dumps(res_dict, ensure_ascii=False)
                records.append(
                    ToolCallRecord(
                        step_index=len(records) + 1,
                        tool_name=call.name,
                        arguments=args,
                        result_preview=res_json[:600],
                    )
                )
                fn_results.append(
                    {
                        "type": "function_result",
                        "call_id": call.id,
                        "name": call.name,
                        "result": res_json,
                    }
                )
            iteration += 1
            interaction, active_model = self._gemini_create_interaction(
                model=active_model,
                system_instruction=system_prompt,
                previous_interaction_id=interaction.id,
                input=fn_results,
                tools=gemini_tools,
                generation_config=gen_cfg,
                store=True,
            )
            self._record_gemini_usage(interaction, active_model, purpose)

        # Skip extra synthesis call ONLY if the tool loop already returned valid schema-conforming JSON
        candidate_text = (interaction.output_text or "").strip()
        if candidate_text.startswith("```"):
            candidate_text = "\n".join(ln for ln in candidate_text.splitlines() if not ln.strip().startswith("```")).strip()
        try:
            parsed = json.loads(candidate_text)
            if isinstance(parsed, dict):
                AgentSynthesisResponse.model_validate(parsed)
                return AgentTurnResult(
                    output_text=candidate_text,
                    tool_calls=records,
                    iterations_used=iteration,
                    model_used=active_model,
                )
        except Exception:
            pass

        # Fallback: schema-enforced synthesis turn anchored to the interaction state
        final_resp, active_model = self._gemini_create_interaction(
            model=active_model,
            system_instruction=system_prompt,
            previous_interaction_id=interaction.id,
            input="Now output your complete, final structured campaign plan JSON grounded strictly in the tool results retrieved above.",
            generation_config=gen_cfg,
            response_mime_type="application/json",
            response_format=final_json_schema,
            store=False,
        )
        self._record_gemini_usage(final_resp, active_model, purpose)
        return AgentTurnResult(
            output_text=(final_resp.output_text or "{}").strip(),
            tool_calls=records,
            iterations_used=iteration,
            model_used=active_model,
        )

    def _run_openai_tool_loop(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        tool_declarations: List[Dict[str, Any]],
        tool_executor: Callable[[str, Dict[str, Any]], Dict[str, Any]],
        final_json_schema: Dict[str, Any],
        max_iterations: int,
        purpose: str,
    ) -> AgentTurnResult:
        oai_tools = [{"type": "function", "function": decl} for decl in tool_declarations]
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        records: List[ToolCallRecord] = []
        iteration = 0
        while iteration < max_iterations:
            iteration += 1
            resp = self._openai_chat(model=model, messages=messages, tools=oai_tools, temperature=0.1)
            u = getattr(resp, "usage", None)
            self.ledger.record(
                model=model,
                input_tokens=int(getattr(u, "prompt_tokens", 0) or 0),
                output_tokens=int(getattr(u, "completion_tokens", 0) or 0),
                purpose=purpose,
                provider=self.provider_label,
            )
            msg = resp.choices[0].message
            if not msg.tool_calls:
                cand = (msg.content or "").strip()
                if cand.startswith("```"):
                    cand = "\n".join(ln for ln in cand.splitlines() if not ln.strip().startswith("```")).strip()
                try:
                    parsed = json.loads(cand)
                    if isinstance(parsed, dict):
                        AgentSynthesisResponse.model_validate(parsed)
                        return AgentTurnResult(
                            output_text=cand,
                            tool_calls=records,
                            iterations_used=iteration,
                            model_used=model,
                        )
                except Exception:
                    pass
                messages.append({"role": "assistant", "content": msg.content or ""})
                break
            messages.append(msg.model_dump(exclude_none=True))
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                res_dict = tool_executor(tc.function.name, args)
                res_json = json.dumps(res_dict, ensure_ascii=False)
                records.append(
                    ToolCallRecord(
                        step_index=len(records) + 1,
                        tool_name=tc.function.name,
                        arguments=args,
                        result_preview=res_json[:600],
                    )
                )
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": res_json})

        messages.append(
            {
                "role": "user",
                "content": f"Emit the final campaign plan strictly as JSON conforming to this schema:\n{json.dumps(final_json_schema)}",
            }
        )
        final_resp = self._openai_chat(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.1,
        )
        u = getattr(final_resp, "usage", None)
        self.ledger.record(
            model=model,
            input_tokens=int(getattr(u, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(u, "completion_tokens", 0) or 0),
            purpose=purpose,
            provider=self.provider_label,
        )
        return AgentTurnResult(
            output_text=(final_resp.choices[0].message.content or "{}").strip(),
            tool_calls=records,
            iterations_used=iteration,
            model_used=model,
        )
