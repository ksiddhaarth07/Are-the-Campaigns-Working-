"""Strict Pydantic schemas and compact JSON serializers for output.csv."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field, model_validator

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


def clean_num(val: Optional[Union[float, int]]) -> Optional[Union[float, int]]:
    """Format whole floats as ints (e.g. 55.0 -> 55, 0.0 -> 0) and round decimals cleanly."""
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int):
        return val
    r = round(float(val), 2)
    if abs(r - round(r)) < 1e-9:
        return int(round(r))
    return r


def dumps_compact(obj: Any) -> str:
    """Single-line compact JSON matching SUBMISSION.md requirements."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class ScopeRef(BaseModel):
    scope_id: str


class AllocationItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: Union[int, float]

    def to_clean_dict(self) -> Dict[str, Any]:
        return {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope.scope_id},
            "allocation_usd": clean_num(self.allocation_usd),
        }


class PrimaryMetricObj(BaseModel):
    name: str
    value: Optional[Union[int, float]] = None
    unit: str
    status: MetricStatus

    def to_clean_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "value": clean_num(self.value),
            "unit": self.unit,
            "status": self.status,
        }


class SecondaryMetricObj(BaseModel):
    name: str
    value: Optional[Union[int, float]] = None
    unit: str = "percent"
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: Union[int, float]
    meets_limit: Optional[bool] = None
    numerator: Optional[int] = None
    denominator: Optional[int] = None

    def to_clean_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "name": self.name,
            "value": clean_num(self.value),
            "unit": self.unit,
            "status": self.status,
            "operator": self.operator,
            "limit": clean_num(self.limit),
            "meets_limit": self.meets_limit,
        }
        if self.numerator is not None:
            d["numerator"] = int(self.numerator)
        if self.denominator is not None:
            d["denominator"] = int(self.denominator)
        return d


class DecisionMetricItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: Optional[Union[int, float]] = None
    qualifying_outcomes: Optional[int] = None
    primary: PrimaryMetricObj
    secondary: SecondaryMetricObj

    def to_clean_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope.scope_id},
        }
        if self.spend_usd is not None:
            d["spend_usd"] = clean_num(self.spend_usd)
        if self.qualifying_outcomes is not None:
            d["qualifying_outcomes"] = int(self.qualifying_outcomes)
        d["primary"] = self.primary.to_clean_dict()
        d["secondary"] = self.secondary.to_clean_dict()
        return d


class CreativeRecommendationItem(BaseModel):
    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None

    def to_clean_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "element": self.element,
            "proposed_change": self.proposed_change,
        }
        if self.reference is not None and str(self.reference).strip():
            d["reference"] = str(self.reference).strip()
        if self.reason is not None and str(self.reason).strip():
            d["reason"] = str(self.reason).strip()
        if self.source_id is not None and str(self.source_id).strip():
            d["source_id"] = str(self.source_id).strip()
        return d


class ComparisonItem(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = None
    arms: List[str] = Field(default_factory=list)
    varied: List[str] = Field(default_factory=list)
    held_fixed: List[str] = Field(default_factory=list)
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[Union[int, float]] = None
    available_for_test_usd: Optional[Union[int, float]] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None

    def to_clean_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "status": self.status,
            "comparison_id": self.comparison_id if self.status == "analyzed" else None,
            "arms": list(self.arms),
            "varied": list(self.varied),
            "held_fixed": list(self.held_fixed),
        }
        if self.status == "analyzed":
            if self.finding:
                d["finding"] = self.finding.strip()
            return d

        if self.decision_rule:
            d["decision_rule"] = self.decision_rule.strip()
        if self.estimated_cost_usd is not None:
            d["estimated_cost_usd"] = clean_num(self.estimated_cost_usd)
            if self.available_for_test_usd is not None:
                d["available_for_test_usd"] = clean_num(self.available_for_test_usd)
            if self.fits_budget is not None:
                d["fits_budget"] = bool(self.fits_budget)
        if self.fits_deadline is not None:
            d["fits_deadline"] = bool(self.fits_deadline)
        return d


class EvidenceRefItem(BaseModel):
    source_id: str
    detail: str

    def to_clean_dict(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id.strip(),
            "detail": self.detail.strip(),
        }


class AgentSynthesisResponse(BaseModel):
    """Structured output schema returned by the LLM campaign planner."""

    use_solver_allocations: bool = Field(
        default=True,
        description="Set True to use the verified mathematical allocations and decision_metrics from solve_allocation_and_test_feasibility; set False only if overriding allocations intentionally.",
    )
    override_allocations: Optional[List[AllocationItem]] = None
    override_unallocated_budget_usd: Optional[float] = None
    creative_recommendations: List[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons: List[ComparisonItem] = Field(default_factory=list)
    additional_evidence_refs: List[EvidenceRefItem] = Field(default_factory=list)
    rationale: str

    @model_validator(mode="before")
    @classmethod
    def _coerce_minor_quirks(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if out.get("use_solver_allocations", True):
            out["override_allocations"] = None
            out["override_unallocated_budget_usd"] = None
        elif isinstance(out.get("override_allocations"), dict):
            out["override_allocations"] = [out["override_allocations"]]

        for list_field in ("creative_recommendations", "comparisons", "additional_evidence_refs"):
            val = out.get(list_field)
            if isinstance(val, dict):
                out[list_field] = [val]
            elif val is None:
                out[list_field] = []

        # Move stray {source_id, detail} entries accidentally placed in comparisons into additional_evidence_refs
        clean_comps = []
        extra_ev = list(out.get("additional_evidence_refs") or [])
        for item in out.get("comparisons") or []:
            if isinstance(item, dict) and "source_id" in item and "detail" in item and "status" not in item:
                extra_ev.append(item)
            else:
                clean_comps.append(item)
        out["comparisons"] = clean_comps
        out["additional_evidence_refs"] = extra_ev
        return out


class CampaignPlanRow(BaseModel):
    case_id: str
    allocations: List[AllocationItem]
    unallocated_budget_usd: Union[int, float]
    decision_metrics: List[DecisionMetricItem]
    creative_recommendations: List[CreativeRecommendationItem]
    comparisons: List[ComparisonItem]
    evidence_refs: List[EvidenceRefItem]
    rationale: str

    def to_csv_dict(self) -> Dict[str, Any]:
        clean_rationale = " ".join(self.rationale.replace("\r", " ").replace("\n", " ").split())
        return {
            "case_id": self.case_id,
            "allocations_json": dumps_compact([a.to_clean_dict() for a in self.allocations]),
            "unallocated_budget_usd": str(clean_num(self.unallocated_budget_usd)),
            "decision_metrics_json": dumps_compact([m.to_clean_dict() for m in self.decision_metrics]),
            "creative_recommendations_json": dumps_compact([c.to_clean_dict() for c in self.creative_recommendations]),
            "comparisons_json": dumps_compact([c.to_clean_dict() for c in self.comparisons]),
            "evidence_refs_json": dumps_compact([e.to_clean_dict() for e in self.evidence_refs]),
            "rationale": clean_rationale,
        }
