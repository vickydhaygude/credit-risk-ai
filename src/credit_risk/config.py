"""Typed configuration loaded from YAML."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


class ProjectCfg(BaseModel):
    name: str = "credit-risk-ai"
    random_state: int = 42


class DataCfg(BaseModel):
    internal_path: str
    bureau_path: str
    dictionary_path: str | None = None
    id_column: str = "PROSPECTID"
    target_column: str = "Approved_Flag"
    sentinel_value: float = -99999
    max_missing_fraction: float = Field(0.2, gt=0, le=1)
    test_size: float = Field(0.2, gt=0, lt=1)


class SelectionCfg(BaseModel):
    alpha: float = 0.05
    vif_threshold: float = 6.0


class FeaturesCfg(BaseModel):
    include_credit_score: bool = False
    exclude: list[str] = []
    audit_attributes: list[str] = []
    categorical: list[str]
    education_ordinal: dict[str, int]
    selection: SelectionCfg = SelectionCfg()


class TrainingCfg(BaseModel):
    cv_folds: int = 5
    selection_metric: str = "f1_macro"
    class_weight: str | None = "balanced"
    candidates: dict[str, dict[str, Any]]


class DecisionCfg(BaseModel):
    classes: list[str]
    high_risk_classes: list[str]
    approve_max_high_risk_prob: float
    decline_min_high_risk_prob: float
    max_missing_fraction_for_auto_approve: float = 0.25
    labels: dict[str, str]

    @model_validator(mode="after")
    def _check(self) -> DecisionCfg:
        if not 0 <= self.approve_max_high_risk_prob <= self.decline_min_high_risk_prob <= 1:
            raise ValueError("require 0 <= approve_max_high_risk_prob <= decline_min_high_risk_prob <= 1")
        missing = set(self.high_risk_classes) - set(self.classes)
        if missing:
            raise ValueError(f"high_risk_classes not in classes: {missing}")
        return self


class NarrativeCfg(BaseModel):
    enabled: bool = True
    model: str = "claude-opus-5-5"
    effort: str = "low"
    timeout_seconds: float = 20


class ExplainCfg(BaseModel):
    top_k_reasons: int = 4
    narrative: NarrativeCfg = NarrativeCfg()


class MonitoringCfg(BaseModel):
    psi_bins: int = 10
    psi_warn: float = 0.10
    psi_alert: float = 0.25
    prediction_log: str | None = "logs/predictions.jsonl"


class ArtifactsCfg(BaseModel):
    root: str = "artifacts/models"
    reports: str = "reports"


class Config(BaseModel):
    project: ProjectCfg = ProjectCfg()
    data: DataCfg
    features: FeaturesCfg
    training: TrainingCfg
    decision: DecisionCfg
    explain: ExplainCfg = ExplainCfg()
    monitoring: MonitoringCfg = MonitoringCfg()
    artifacts: ArtifactsCfg = ArtifactsCfg()

    def path(self, p: str | os.PathLike[str]) -> Path:
        """Resolve a configured path relative to the project root."""
        p = Path(p)
        return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    path = Path(path or os.environ.get("CREDIT_RISK_CONFIG", DEFAULT_CONFIG))
    with open(path, encoding="utf-8") as fh:
        return Config.model_validate(yaml.safe_load(fh))


@lru_cache(maxsize=1)
def get_config() -> Config:
    return load_config()
