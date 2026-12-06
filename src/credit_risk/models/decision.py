"""Business decision policy: probabilities -> risk tier, decision and score."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from credit_risk.config import DecisionCfg

APPROVE, REVIEW, DECLINE = "APPROVE", "MANUAL_REVIEW", "DECLINE"


@dataclass(frozen=True)
class Decision:
    risk_tier: str
    risk_label: str
    high_risk_probability: float
    risk_index: float  # 0 (best) .. 100 (worst): probability-weighted tier position
    decision: str
    probabilities: dict[str, float]


class DecisionPolicy:
    def __init__(self, cfg: DecisionCfg, classes: list[str]):
        if list(classes) != list(cfg.classes):
            raise ValueError(f"Model classes {classes} do not match policy classes {cfg.classes}")
        self.cfg = cfg
        self.classes = list(classes)
        self.high_idx = [self.classes.index(c) for c in cfg.high_risk_classes]
        k = len(self.classes)
        self._positions = np.arange(k) / max(k - 1, 1)

    def high_risk_probability(self, proba: np.ndarray) -> np.ndarray:
        return np.clip(proba[:, self.high_idx].sum(axis=1), 0.0, 1.0)

    def decide_one(self, p: np.ndarray, missing_fraction: float = 0.0) -> Decision:
        p = np.asarray(p, dtype=float)
        tier = self.classes[int(p.argmax())]
        p_high = min(max(float(p[self.high_idx].sum()), 0.0), 1.0)
        if p_high < self.cfg.approve_max_high_risk_prob and tier not in self.cfg.high_risk_classes:
            decision = APPROVE
        elif p_high >= self.cfg.decline_min_high_risk_prob:
            decision = DECLINE
        else:
            decision = REVIEW
        if decision == APPROVE and missing_fraction > self.cfg.max_missing_fraction_for_auto_approve:
            decision = REVIEW  # too little evidence to approve automatically
        return Decision(
            risk_tier=tier,
            risk_label=self.cfg.labels.get(tier, tier),
            high_risk_probability=round(p_high, 4),
            risk_index=round(float(p @ self._positions) * 100, 1),
            decision=decision,
            probabilities={c: round(float(v), 4) for c, v in zip(self.classes, p)},
        )

    def decide(self, proba: np.ndarray, missing_fraction: np.ndarray | None = None) -> list[Decision]:
        if missing_fraction is None:
            missing_fraction = np.zeros(len(proba))
        return [self.decide_one(row, float(m)) for row, m in zip(proba, missing_fraction)]
