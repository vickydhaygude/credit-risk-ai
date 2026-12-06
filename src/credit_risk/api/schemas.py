"""Request/response models. The applicant schema is generated from the loaded
model's feature list so the API contract always matches the model it serves."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator

SENTINEL = -99999


class ApplicantBase(BaseModel):
    model_config = ConfigDict(extra="ignore")
    applicant_id: str | None = Field(None, max_length=64, description="Caller's reference; echoed back, never used for scoring")


def build_applicant_model(numeric: list[str], categorical: list[str], catalog: dict, reference: dict) -> type[BaseModel]:
    fields: dict[str, Any] = {}
    for f in numeric:
        desc = catalog.get(f, {}).get("label", f)
        if f == "EDUCATION":
            fields[f] = (str | int | None, Field(None, description=f"{desc} (SSC, 12TH, GRADUATE, UNDER GRADUATE, POST-GRADUATE, PROFESSIONAL, OTHERS)"))
        else:
            typical = reference.get("numeric", {}).get(f, {}).get("median")
            fields[f] = (float | None, Field(None, description=f"{desc}. Typical value: {typical}"))
    for f in categorical:
        options = sorted(k for k in reference.get("categorical", {}).get(f, {}).get("expected", {}) if k != "__missing__")
        fields[f] = (str | None, Field(None, description=f"{catalog.get(f, {}).get('label', f)}. One of: {', '.join(options)}"))

    numeric_fields = [f for f in numeric if f != "EDUCATION"]

    def _non_negative(cls, v):
        if v is None or v == SENTINEL:
            return v
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError("must be a finite number")
        if v < 0:
            raise ValueError(f"must be >= 0 (use null or {SENTINEL} for 'not available')")
        return v

    validators = {"_non_negative": field_validator(*numeric_fields)(_non_negative)} if numeric_fields else {}
    return create_model("Applicant", __base__=ApplicantBase, __validators__=validators, **fields)


class ReasonOut(BaseModel):
    feature: str
    label: str
    value: Any
    display_value: str
    typical_value: str
    contribution: float
    direction: Literal["increases", "decreases"]
    text: str


class ExplanationOut(BaseModel):
    predicted_class: str
    summary: str
    reasons: list[ReasonOut]
    mitigating_factors: list[ReasonOut]
    contribution_space: str


class NarrativeOut(BaseModel):
    text: str
    source: str


class ScoreOut(BaseModel):
    applicant_id: str | None = None
    model_version: str
    risk_tier: str
    risk_label: str
    decision: Literal["APPROVE", "MANUAL_REVIEW", "DECLINE"]
    high_risk_probability: float
    risk_index: float = Field(description="0 (best) to 100 (worst): probability-weighted tier position")
    probabilities: dict[str, float]
    data_quality_warnings: list[str]
    explanation: ExplanationOut | None = None
    narrative: NarrativeOut | None = None


class ScoreResponse(BaseModel):
    request_id: str
    latency_ms: float
    result: ScoreOut


class BatchResponse(BaseModel):
    request_id: str
    latency_ms: float
    count: int
    results: list[ScoreOut]
