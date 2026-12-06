"""End-to-end training: load -> split -> select features -> CV model comparison ->
hold-out evaluation -> fairness audit -> explainability -> versioned artifact.

    python -m credit_risk.train [--config configs/config.yaml] [--no-promote]
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_sample_weight

from credit_risk import __version__
from credit_risk.config import Config, load_config
from credit_risk.data.ingest import load_feature_dictionary, load_training_data, replace_sentinels
from credit_risk.explain.catalog import build_catalog
from credit_risk.explain.explainer import PipelineExplainer
from credit_risk.features.selection import select_features
from credit_risk.logging_utils import setup_logging
from credit_risk.models.decision import APPROVE, DecisionPolicy
from credit_risk.models.metrics import evaluate
from credit_risk.models.pipeline import build_pipeline
from credit_risk.models.registry import save_bundle
from credit_risk.monitoring.drift import build_reference
from credit_risk.reporting import write_model_card

logger = logging.getLogger("credit_risk.train")

LOWER_IS_BETTER = {"log_loss"}


def _fit(pipe, name: str, X, y, class_weight: str | None):
    if name == "xgboost" and class_weight:
        pipe.fit(X, y, model__sample_weight=compute_sample_weight(class_weight, y))
    else:
        pipe.fit(X, y)
    return pipe


def _metric(m: dict, key: str) -> float:
    return m["high_risk"][key.split(".", 1)[1]] if key.startswith("high_risk.") else m[key]


def _summarise_cv(fold_metrics: list[dict]) -> dict:
    keys = ["accuracy", "f1_macro", "f1_weighted", "log_loss", "roc_auc_ovr_macro"]
    out = {k: {"mean": float(np.mean([m[k] for m in fold_metrics])), "std": float(np.std([m[k] for m in fold_metrics]))} for k in keys}
    for k in ["roc_auc", "gini", "ks"]:
        vals = [m["high_risk"][k] for m in fold_metrics]
        out[f"high_risk.{k}"] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def fairness_audit(frame: pd.DataFrame, attrs: list[str], decisions: list[str], p_high: np.ndarray, is_high: np.ndarray) -> dict:
    """Group-level outcome rates on the hold-out set. Attributes are NOT model inputs."""
    out = {}
    df = pd.DataFrame({"approve": np.array(decisions) == APPROVE, "p_high": p_high, "is_high": is_high}, index=frame.index)
    pred_high = p_high >= 0.5
    for attr in attrs:
        if attr not in frame:
            continue
        group = frame[attr]
        if attr == "AGE":
            group = pd.cut(frame[attr], [0, 25, 35, 50, 200], labels=["<25", "25-34", "35-49", "50+"], right=False)
        rows = {}
        for g, idx in df.groupby(group.astype(str), observed=True).groups.items():
            sub = df.loc[idx]
            ph = pred_high[df.index.get_indexer(idx)]
            hi = sub["is_high"].to_numpy().astype(bool)
            rows[g] = {
                "n": int(len(sub)),
                "approval_rate": round(float(sub["approve"].mean()), 4),
                "actual_high_risk_rate": round(float(hi.mean()), 4),
                "mean_predicted_high_risk": round(float(sub["p_high"].mean()), 4),
                "true_positive_rate": round(float(ph[hi].mean()), 4) if hi.any() else None,
                "false_positive_rate": round(float(ph[~hi].mean()), 4) if (~hi).any() else None,
            }
        rates = [r["approval_rate"] for r in rows.values() if r["n"] >= 30]
        out[attr] = {
            "groups": rows,
            "approval_disparate_impact_ratio": round(min(rates) / max(rates), 4) if rates and max(rates) > 0 else None,
        }
    return out


def run(cfg: Config, promote: bool = True) -> dict:
    t0 = time.time()
    seed = cfg.project.random_state
    df, lineage = load_training_data(cfg)
    df = replace_sentinels(df, cfg.data.sentinel_value)

    target, id_col = cfg.data.target_column, cfg.data.id_column
    df = df.dropna(subset=[target])
    y_raw = df[target].astype(str)
    classes = list(cfg.decision.classes)
    unknown = set(y_raw.unique()) - set(classes)
    if unknown:
        raise ValueError(f"Target has labels not in decision.classes: {unknown}")
    y = y_raw.map({c: i for i, c in enumerate(classes)}).to_numpy()

    drop = {target, id_col}
    if not cfg.features.include_credit_score:
        drop.add("Credit_Score")
    X = df.drop(columns=[c for c in drop if c in df.columns])
    categorical = [c for c in cfg.features.categorical if c in X.columns]
    numeric = [c for c in X.columns if c not in categorical and pd.api.types.is_numeric_dtype(X[c])]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.data.test_size, stratify=y, random_state=seed
    )
    logger.info("Split: %d train / %d test rows", len(X_train), len(X_test))

    sel = select_features(
        X_train, pd.Series(y_train, index=X_train.index), numeric, categorical,
        exclude=cfg.features.exclude,
        max_missing_fraction=cfg.data.max_missing_fraction,
        alpha=cfg.features.selection.alpha,
        vif_threshold=cfg.features.selection.vif_threshold,
        random_state=seed,
    )
    model_numeric = list(sel.numeric_selected)
    model_categorical = [c for c in sel.categorical_selected if c != "EDUCATION"]
    if "EDUCATION" in sel.categorical_selected:
        model_numeric.append("EDUCATION")  # ordinal-encoded inside the pipeline

    def make(name: str):
        return build_pipeline(
            name, cfg.training.candidates[name],
            numeric=model_numeric, categorical=model_categorical,
            education_map=cfg.features.education_ordinal, sentinel=cfg.data.sentinel_value,
            n_classes=len(classes), class_weight=cfg.training.class_weight, seed=seed,
        )

    high_idx = [classes.index(c) for c in cfg.decision.high_risk_classes]
    skf = StratifiedKFold(n_splits=cfg.training.cv_folds, shuffle=True, random_state=seed)
    cv_results, oof = {}, {}
    for name in cfg.training.candidates:
        folds, oof_pred = [], np.zeros((len(X_train), len(classes)))
        for tr, va in skf.split(X_train, y_train):
            pipe = _fit(make(name), name, X_train.iloc[tr], y_train[tr], cfg.training.class_weight)
            proba = pipe.predict_proba(X_train.iloc[va])
            oof_pred[va] = proba
            folds.append(evaluate(y_train[va], proba, classes, high_idx))
        cv_results[name] = _summarise_cv(folds)
        oof[name] = oof_pred
        logger.info("CV %-20s f1_macro=%.4f log_loss=%.4f", name,
                    cv_results[name]["f1_macro"]["mean"], cv_results[name]["log_loss"]["mean"])

    metric = cfg.training.selection_metric
    sign = -1 if metric in LOWER_IS_BETTER else 1
    champion = max(cv_results, key=lambda n: sign * cv_results[n][metric]["mean"])
    logger.info("Champion by CV %s: %s", metric, champion)

    test_results, fitted = {}, {}
    for name in cfg.training.candidates:
        pipe = _fit(make(name), name, X_train, y_train, cfg.training.class_weight)
        fitted[name] = pipe
        test_results[name] = evaluate(y_test, pipe.predict_proba(X_test), classes, high_idx)
    model = fitted[champion]
    test_proba = model.predict_proba(X_test)

    policy = DecisionPolicy(cfg.decision, classes)
    decisions = [d.decision for d in policy.decide(test_proba)]
    p_high = policy.high_risk_probability(test_proba)
    is_high = np.isin(y_test, high_idx)
    fairness = fairness_audit(X_test, cfg.features.audit_attributes, decisions, p_high, is_high)
    decision_mix = pd.Series(decisions).value_counts(normalize=True).round(4).to_dict()

    cleaned_train = model.named_steps["clean"].transform(X_train)
    reference = build_reference(cleaned_train, model_numeric, model_categorical, cfg.monitoring.psi_bins)
    oof_classes = pd.Series(np.array(classes)[oof[champion].argmax(axis=1)])
    reference["prediction_distribution"] = {c: round(float((oof_classes == c).mean()), 4) for c in classes}

    background = np.asarray(model[:-1].transform(X_train), dtype=float).mean(axis=0).tolist()
    dictionary = load_feature_dictionary(cfg)
    catalog = build_catalog(model_numeric + model_categorical, dictionary)
    explainer = PipelineExplainer(model, classes, cfg.decision.labels, cfg.decision.high_risk_classes,
                                  catalog, reference, background=np.array(background))
    sample = X_test.sample(min(1000, len(X_test)), random_state=seed)
    global_importance = explainer.global_importance(sample)

    # One confidently-correct hold-out applicant per tier, used as API/UI examples.
    examples = {}
    feats = model_numeric + model_categorical
    for i, c in enumerate(classes):
        mask = (y_test == i) & (test_proba.argmax(axis=1) == i)
        if mask.any():
            j = int(np.argmax(np.where(mask, test_proba[:, i], -1)))
            row = X_test.iloc[j][feats]
            examples[c] = {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}

    trained_at = datetime.now(UTC)
    version = f"v{trained_at:%Y%m%d-%H%M%S}-{champion}"
    metadata = {
        "package_version": __version__,
        "trained_at": trained_at.isoformat(),
        "champion": champion,
        "classes": classes,
        "features": {"numeric": model_numeric, "categorical": model_categorical},
        "feature_catalog": catalog,
        "selection_report": sel.to_dict(),
        "cv_results": cv_results,
        "test_results": test_results,
        "test_decision_mix": decision_mix,
        "fairness": fairness,
        "global_importance": global_importance,
        "reference": reference,
        "examples": examples,
        "explainer_background": background,
        "data": {
            "lineage_sha256": lineage,
            "rows_total": int(len(df)),
            "rows_train": int(len(X_train)),
            "rows_test": int(len(X_test)),
            "class_distribution": {c: int((y == i).sum()) for i, c in enumerate(classes)},
        },
        "config": cfg.model_dump(),
        "environment": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "training_seconds": round(time.time() - t0, 1),
    }
    root = cfg.path(cfg.artifacts.root)
    root.mkdir(parents=True, exist_ok=True)
    path = save_bundle(root, version, model, metadata, promote=promote)
    saved_meta = json.loads((path / "metadata.json").read_text())
    card = write_model_card(cfg.path(cfg.artifacts.reports), saved_meta)
    logger.info("Saved %s (promoted=%s); model card at %s", path, promote, card)
    return {**metadata, "version": version, "path": str(path)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--no-promote", action="store_true", help="save without making it the serving model")
    args = parser.parse_args(argv)
    setup_logging(json_logs=False)
    result = run(load_config(args.config), promote=not args.no_promote)
    champ = result["test_results"][result["champion"]]
    print(f"\nModel {result['version']}  ->  {result['path']}")
    print(f"Hold-out: accuracy={champ['accuracy']:.4f}  f1_macro={champ['f1_macro']:.4f}  "
          f"high-risk AUC={champ['high_risk']['roc_auc']:.4f}  Gini={champ['high_risk']['gini']:.4f}  KS={champ['high_risk']['ks']:.4f}")


if __name__ == "__main__":
    main()
