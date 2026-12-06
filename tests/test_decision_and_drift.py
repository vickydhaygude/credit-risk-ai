import numpy as np
import pytest

from credit_risk.config import DecisionCfg
from credit_risk.models.decision import APPROVE, DECLINE, REVIEW, DecisionPolicy
from credit_risk.monitoring.drift import build_reference, drift_report, prediction_drift, psi

CFG = DecisionCfg(classes=["P1", "P2", "P3", "P4"], high_risk_classes=["P3", "P4"],
                  approve_max_high_risk_prob=0.3, decline_min_high_risk_prob=0.65,
                  max_missing_fraction_for_auto_approve=0.25,
                  labels={"P1": "a", "P2": "b", "P3": "c", "P4": "d"})


@pytest.mark.parametrize("p, expected", [
    ([0.7, 0.25, 0.05, 0.0], APPROVE),
    ([0.1, 0.5, 0.3, 0.1], REVIEW),
    ([0.0, 0.2, 0.3, 0.5], DECLINE),
    ([0.0, 0.3, 0.4, 0.3], DECLINE),
])
def test_policy_bands(p, expected):
    assert DecisionPolicy(CFG, CFG.classes).decide_one(np.array(p)).decision == expected


def test_policy_never_auto_approves_sparse_file():
    d = DecisionPolicy(CFG, CFG.classes).decide_one(np.array([0.9, 0.1, 0, 0]), missing_fraction=0.5)
    assert d.decision == REVIEW


def test_policy_outputs():
    d = DecisionPolicy(CFG, CFG.classes).decide_one(np.array([0, 0, 0, 1.0]))
    assert d.risk_tier == "P4" and d.risk_index == 100 and d.high_risk_probability == 1


def test_policy_rejects_mismatched_classes():
    with pytest.raises(ValueError):
        DecisionPolicy(CFG, ["A", "B", "C", "D"])


def test_invalid_thresholds_rejected():
    with pytest.raises(ValueError):
        DecisionCfg(**{**CFG.model_dump(), "approve_max_high_risk_prob": 0.9})


def test_psi_basics():
    assert psi([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0)
    assert psi([0.5, 0.5], [0.9, 0.1]) > 0.25


def test_drift_report_flags_shift(rng):
    import pandas as pd
    ref_df = pd.DataFrame({"x": rng.normal(size=5000), "c": rng.choice(["a", "b"], 5000)})
    ref = build_reference(ref_df, ["x"], ["c"])
    same = drift_report(ref, pd.DataFrame({"x": rng.normal(size=5000), "c": rng.choice(["a", "b"], 5000)}))
    shifted = drift_report(ref, pd.DataFrame({"x": rng.normal(3, size=5000), "c": ["z"] * 5000}))
    assert same["overall_status"] == "ok"
    assert shifted["features"]["x"]["status"] == "alert"
    assert shifted["features"]["c"]["unseen_categories"] == ["z"]


def test_prediction_drift():
    out = prediction_drift({"P1": 0.5, "P2": 0.5}, ["P1"] * 95 + ["P2"] * 5)
    assert out["status"] == "alert"
