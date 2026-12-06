"""Builds the end-to-end sklearn pipeline: raw frame -> clean -> encode -> model."""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from credit_risk.features.transformers import RawCleaner

MODEL_TYPES = ("logistic_regression", "random_forest", "xgboost")


def build_estimator(name: str, params: dict[str, Any], n_classes: int, class_weight: str | None, seed: int):
    params = dict(params)
    if name == "logistic_regression":
        # lbfgs on a multiclass problem fits a true multinomial (softmax) model.
        return LogisticRegression(class_weight=class_weight, random_state=seed, **params)
    if name == "random_forest":
        return RandomForestClassifier(class_weight=class_weight, random_state=seed, **params)
    if name == "xgboost":
        # class weighting for XGBoost is applied through sample_weight at fit time.
        return XGBClassifier(
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            random_state=seed,
            **params,
        )
    raise ValueError(f"Unknown model type {name!r}; expected one of {MODEL_TYPES}")


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transformers = [("num", num, numeric)]
    if categorical:
        transformers.append(("cat", cat, categorical))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def build_pipeline(
    name: str,
    params: dict[str, Any],
    *,
    numeric: list[str],
    categorical: list[str],
    education_map: dict[str, int],
    sentinel: float,
    n_classes: int,
    class_weight: str | None,
    seed: int,
) -> Pipeline:
    return Pipeline(
        [
            ("clean", RawCleaner(numeric, categorical, education_map, sentinel)),
            ("prep", build_preprocessor(numeric, categorical)),
            ("model", build_estimator(name, params, n_classes, class_weight, seed)),
        ]
    )
