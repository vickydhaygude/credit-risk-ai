"""Scoring service shared by the REST API and the batch CLI.

Loads a versioned model bundle once and turns raw applicant records into
risk tier + decision + plain-language explanation.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.config import Config
from credit_risk.explain.catalog import LABEL_OVERRIDES, feature_kind
from credit_risk.explain.explainer import PipelineExplainer
from credit_risk.explain.narrative import NarrativeGenerator
from credit_risk.models.decision import DecisionPolicy
from credit_risk.models.registry import load_bundle

logger = logging.getLogger(__name__)


class ScoringService:
    def __init__(self, cfg: Config, version: str | None = None, root: Path | None = None):
        self.cfg = cfg
        self.root = root or cfg.path(cfg.artifacts.root)
        self._lock = threading.Lock()
        self.narrator = NarrativeGenerator(cfg.explain.narrative)
        self.load(version)

    def load(self, version: str | None = None) -> None:
        pipeline, meta = load_bundle(self.root, version)
        classes = meta["classes"]
        # Apply current wording so copy fixes don't require retraining.
        catalog = {f: {**c, "label": LABEL_OVERRIDES.get(f, c["label"]), "kind": feature_kind(f)}
                   for f, c in meta["feature_catalog"].items()}
        meta["feature_catalog"] = catalog
        policy = DecisionPolicy(self.cfg.decision, classes)
        explainer = PipelineExplainer(
            pipeline, classes, self.cfg.decision.labels, self.cfg.decision.high_risk_classes,
            catalog, meta["reference"], background=np.array(meta["explainer_background"]),
        )
        with self._lock:  # swap atomically so in-flight requests never see a half-loaded model
            self.pipeline, self.meta, self.policy, self.explainer = pipeline, meta, policy, explainer
        logger.info("Loaded model %s (%s)", meta["version"], meta["champion"])

    @property
    def version(self) -> str:
        return self.meta["version"]

    @property
    def input_features(self) -> list[str]:
        f = self.meta["features"]
        return f["numeric"] + f["categorical"]

    def data_quality(self, cleaned: pd.DataFrame) -> list[list[str]]:
        """Per-row warnings: missing inputs and values outside the training range (vectorised)."""
        n = len(cleaned)
        out: list[list[str]] = [[] for _ in range(n)]
        feats = self.input_features
        missing = cleaned[feats].isna().to_numpy()
        for i in np.flatnonzero(missing.any(axis=1)):
            names = [f for f, m in zip(feats, missing[i]) if m]
            out[i].append(f"{len(names)} input(s) missing and imputed: {', '.join(names[:8])}"
                          + ("..." if len(names) > 8 else ""))
        for f, spec in self.meta["reference"]["numeric"].items():
            if spec.get("min") is None or f not in cleaned:
                continue
            col = cleaned[f].to_numpy(dtype=float)
            with np.errstate(invalid="ignore"):
                bad = (col < spec["min"]) | (col > spec["max"])
            for i in np.flatnonzero(bad):
                out[i].append(f"{f}={col[i]:g} is outside the training range [{spec['min']:g}, {spec['max']:g}]")
        for f, spec in self.meta["reference"]["categorical"].items():
            if f not in cleaned:
                continue
            col = cleaned[f]
            bad = col.notna() & ~col.astype(str).isin(list(spec["expected"]))
            for i in np.flatnonzero(bad.to_numpy()):
                out[i].append(f"{f}='{col.iloc[i]}' was not seen in training")
        return out

    def score(self, records: list[dict] | pd.DataFrame, *, explain: bool = True, narrative: bool = False) -> list[dict]:
        frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame.from_records(records)
        for f in self.input_features:
            if f not in frame.columns:
                frame[f] = np.nan
        with self._lock:
            pipeline, policy, explainer, version = self.pipeline, self.policy, self.explainer, self.version
        cleaned = pipeline.named_steps["clean"].transform(frame)
        missing_fraction = cleaned[self.input_features].isna().mean(axis=1).to_numpy()
        proba = pipeline.predict_proba(frame)
        decisions = policy.decide(proba, missing_fraction)
        explanations = explainer.explain_rows(frame, proba, self.cfg.explain.top_k_reasons) if explain else None
        warnings = self.data_quality(cleaned)
        for i, m in enumerate(missing_fraction):
            if m > self.cfg.decision.max_missing_fraction_for_auto_approve:
                warnings[i].insert(0, f"{m:.0%} of inputs missing: automatic approval disabled, manual review required")
        results = []
        for i, d in enumerate(decisions):
            item = {
                "model_version": version,
                "risk_tier": d.risk_tier,
                "risk_label": d.risk_label,
                "decision": d.decision,
                "high_risk_probability": d.high_risk_probability,
                "risk_index": d.risk_index,
                "probabilities": d.probabilities,
                "data_quality_warnings": warnings[i],
            }
            if explanations is not None:
                item["explanation"] = explanations[i]
                if narrative:
                    item["narrative"] = self.narrator.generate(item, explanations[i])
            results.append(item)
        return results
