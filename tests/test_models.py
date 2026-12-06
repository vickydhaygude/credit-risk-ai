"""Training pipeline, explainers and registry on a real data sample."""

import json

import numpy as np
import pandas as pd
import pytest
from xgboost import DMatrix

from credit_risk.explain.explainer import PipelineExplainer
from credit_risk.models.pipeline import build_pipeline
from credit_risk.models.registry import load_bundle


def test_training_run_produces_complete_metadata(trained):
    cfg, result = trained
    assert result["champion"] in cfg.training.candidates
    assert set(result["test_results"]) == set(cfg.training.candidates)
    feats = result["features"]["numeric"] + result["features"]["categorical"]
    assert "Credit_Score" not in feats
    assert not set(cfg.features.exclude) & set(feats)
    assert set(result["examples"]) == set(cfg.decision.classes)
    champ = result["test_results"][result["champion"]]
    assert champ["high_risk"]["roc_auc"] > 0.8  # far better than chance even on a 4k sample
    assert (cfg.path(cfg.artifacts.reports) / "model_card_latest.md").exists()


def test_registry_detects_tampering(trained):
    cfg, result = trained
    root = cfg.path(cfg.artifacts.root)
    model, meta = load_bundle(root)
    assert meta["version"] == result["version"]
    meta_path = root / result["version"] / "metadata.json"
    original = meta_path.read_text()
    try:
        meta_path.write_text(json.dumps({**json.loads(original), "model_sha256": "0" * 64}))
        with pytest.raises(RuntimeError, match="Integrity"):
            load_bundle(root)
    finally:
        meta_path.write_text(original)


def _frame(sample_dir):
    a = pd.read_csv(sample_dir / "internal.csv")
    b = pd.read_csv(sample_dir / "bureau.csv")
    df = a.merge(b, on="PROSPECTID")
    y = df["Approved_Flag"].map({"P1": 0, "P2": 1, "P3": 2, "P4": 3}).to_numpy()
    return df, y


@pytest.mark.parametrize("name", ["logistic_regression", "random_forest", "xgboost"])
def test_explainer_is_additive_for_every_model_type(sample_dir, name):
    df, y = _frame(sample_dir)
    numeric, categorical = ["Age_Oldest_TL", "enq_L3m", "num_times_delinquent", "EDUCATION"], ["last_prod_enq2"]
    params = {"logistic_regression": {"max_iter": 500}, "random_forest": {"n_estimators": 20, "max_depth": 6},
              "xgboost": {"n_estimators": 30, "max_depth": 3}}[name]
    pipe = build_pipeline(name, params, numeric=numeric, categorical=categorical,
                          education_map={"SSC": 1, "12TH": 2, "GRADUATE": 3, "UNDER GRADUATE": 3,
                                         "POST-GRADUATE": 4, "OTHERS": 1, "PROFESSIONAL": 3},
                          sentinel=-99999, n_classes=4, class_weight=None, seed=0)
    pipe.fit(df, y)
    background = np.asarray(pipe[:-1].transform(df), dtype=float).mean(axis=0)
    ref = {"numeric": {f: {"median": 1.0} for f in numeric}, "categorical": {"last_prod_enq2": {"mode": "others"}}}
    ex = PipelineExplainer(pipe, ["P1", "P2", "P3", "P4"], {}, ["P3", "P4"], {}, ref, background=background)
    rows = df.head(25)
    contrib = ex.contributions(rows)
    assert contrib.shape == (25, 4, len(numeric) + len(categorical))

    Xt = ex.transformed(rows)
    model = pipe.named_steps["model"]
    if name == "xgboost":
        margin = model.get_booster().predict(DMatrix(Xt), output_margin=True)
        bias = model.get_booster().predict(DMatrix(Xt), pred_contribs=True)[:, :, -1]
        np.testing.assert_allclose(contrib.sum(axis=2) + bias, margin, atol=1e-3)
    elif name == "logistic_regression":
        logits = Xt @ model.coef_.T + model.intercept_
        base = background @ model.coef_.T + model.intercept_
        np.testing.assert_allclose(contrib.sum(axis=2) + base, logits, atol=1e-6)
    else:
        proba = pipe.predict_proba(rows)
        base = ex._shap.expected_value
        np.testing.assert_allclose(contrib.sum(axis=2) + np.asarray(base), proba, atol=1e-6)

    out = ex.explain_rows(rows, pipe.predict_proba(rows), top_k=3)
    assert len(out) == 25
    assert all(len(o["reasons"]) <= 3 for o in out)
    assert all(r["direction"] == "increases" for o in out for r in o["reasons"])


def test_service_scores_and_explains(service):
    ex = service.meta["examples"]
    res = service.score(list(ex.values()))
    for (tier, _), r in zip(ex.items(), res):
        assert r["risk_tier"] == tier
        assert abs(sum(r["probabilities"].values()) - 1) < 1e-3
        assert r["explanation"]["reasons"], "every decision must carry at least one reason"
        assert all(r_["text"] for r_ in r["explanation"]["reasons"])


def test_service_flags_bad_inputs(service):
    r = service.score([{"AGE": 500, "last_prod_enq2": "CRYPTO"}])[0]
    joined = " ".join(r["data_quality_warnings"])
    assert "manual review" in joined and "AGE=500" in joined and "CRYPTO" in joined
    assert r["decision"] != "APPROVE"
