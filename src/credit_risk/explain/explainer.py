"""Model-agnostic local explanations, aggregated back to the original raw features.

* XGBoost            -> exact TreeSHAP contributions (native `pred_contribs`, log-odds space)
* Random forest      -> TreeSHAP via the `shap` package (probability space)
* Logistic regression -> exact linear contributions coef * (x - training mean) (log-odds space)

Each one-hot column's contribution is summed into its source feature, so a
customer sees "Most recent product enquired for" rather than an encoded column.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import DMatrix, XGBClassifier

from credit_risk.explain.catalog import format_value


@dataclass
class FeatureContribution:
    feature: str
    label: str
    value: object
    display_value: str
    typical_value: str
    contribution: float
    direction: str  # "increases" | "decreases" (the predicted class's likelihood)
    text: str

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class PipelineExplainer:
    def __init__(
        self,
        pipeline: Pipeline,
        classes: list[str],
        class_labels: dict[str, str],
        high_risk_classes: list[str],
        catalog: dict[str, dict[str, str]],
        reference: dict,
        background: np.ndarray | None = None,
    ):
        self.pipeline = pipeline
        self.classes = classes
        self.class_labels = class_labels
        self.high_risk = set(high_risk_classes)
        self.catalog = catalog
        self.reference = reference  # {"numeric": {f: {"median":..}}, "categorical": {f: {"mode":..}}}
        self.model = pipeline.named_steps["model"]
        self.cleaner = pipeline.named_steps["clean"]
        prep = pipeline.named_steps["prep"]
        self.raw_features = list(self.cleaner.numeric) + list(self.cleaner.categorical)
        self.column_to_feature = self._map_columns(prep)
        self._groups = self._group_indices()
        self._shap = None
        if isinstance(self.model, LogisticRegression):
            if background is None:
                raise ValueError("Linear explanations need the training-set column means")
            self._mean = np.asarray(background, dtype=float)

    # ---- column bookkeeping -------------------------------------------------
    def _map_columns(self, prep) -> list[str]:
        mapping: list[str] = []
        for name, transformer, cols in prep.transformers_:
            if name == "remainder" or transformer == "drop":
                continue
            if name == "num":
                mapping.extend(cols)
            elif name == "cat":
                onehot = transformer.named_steps["onehot"]
                for col, cats in zip(cols, onehot.categories_):
                    mapping.extend([col] * len(cats))
        return mapping

    def _group_indices(self) -> dict[str, np.ndarray]:
        arr = np.array(self.column_to_feature)
        return {f: np.where(arr == f)[0] for f in self.raw_features}

    # ---- raw contributions ---------------------------------------------------
    def transformed(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.pipeline[:-1].transform(X), dtype=float)

    def contributions(self, X: pd.DataFrame) -> np.ndarray:
        """Returns array (n_rows, n_classes, n_raw_features)."""
        Xt = self.transformed(X)
        if isinstance(self.model, XGBClassifier):
            raw = self.model.get_booster().predict(DMatrix(Xt), pred_contribs=True)
            raw = np.asarray(raw)
            if raw.ndim == 2:  # binary safety; not expected here
                raw = raw[:, None, :]
            col_contrib = raw[:, :, :-1]  # drop bias term
        elif isinstance(self.model, LogisticRegression):
            centred = Xt - self._mean
            col_contrib = np.einsum("nf,kf->nkf", centred, self.model.coef_)
        elif isinstance(self.model, RandomForestClassifier):
            if self._shap is None:
                import shap

                self._shap = shap.TreeExplainer(self.model)
            sv = self._shap.shap_values(Xt, check_additivity=False)
            sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
            col_contrib = np.transpose(sv, (0, 2, 1))  # (n, F, K) -> (n, K, F)
        else:
            raise TypeError(f"No explainer for {type(self.model).__name__}")

        out = np.zeros((col_contrib.shape[0], col_contrib.shape[1], len(self.raw_features)))
        for j, f in enumerate(self.raw_features):
            idx = self._groups[f]
            if len(idx):
                out[:, :, j] = col_contrib[:, :, idx].sum(axis=2)
        return out

    # ---- plain-language reasons ---------------------------------------------
    def _typical(self, feature: str) -> object:
        ref = self.reference
        if feature in ref.get("numeric", {}):
            return ref["numeric"][feature]["median"]
        if feature in ref.get("categorical", {}):
            return ref["categorical"][feature]["mode"]
        return None

    def _sentence(self, feature: str, value, kind: str, typical, increases: bool, target_label: str) -> str:
        label = self.catalog.get(feature, {}).get("label", feature)
        shown = format_value(value, kind)
        typical_shown = format_value(typical, kind)
        if isinstance(value, (int, float, np.number)) and value == value and isinstance(typical, (int, float)):
            if float(value) > float(typical):
                cmp = f"higher than the typical applicant ({typical_shown})"
            elif float(value) < float(typical):
                cmp = f"lower than the typical applicant ({typical_shown})"
            else:
                cmp = "in line with the typical applicant"
            subject = f"{label} is {shown}, {cmp}"
        elif shown == "not available":
            subject = f"{label} is not available on the credit file"
        else:
            subject = f"{label} is '{shown}' (most common: '{typical_shown}')"
        effect = "points towards" if increases else "points away from"
        return f"{subject}; this {effect} the '{target_label}' assessment."

    def explain_rows(self, X: pd.DataFrame, proba: np.ndarray, top_k: int = 4) -> list[dict]:
        contrib = self.contributions(X)
        cleaned = self.cleaner.transform(X)
        values = cleaned[self.raw_features].to_numpy(dtype=object)  # one conversion, not per-cell lookups
        kinds = [self.catalog.get(f, {}).get("kind", "number") for f in self.raw_features]
        labels = [self.catalog.get(f, {}).get("label", f) for f in self.raw_features]
        typicals = [self._typical(f) for f in self.raw_features]
        results = []
        for i in range(len(X)):
            k = int(proba[i].argmax())
            target = self.classes[k]
            target_label = self.class_labels.get(target, target)
            c = contrib[i, k, :]
            order = np.argsort(-np.abs(c))
            items: list[FeatureContribution] = []
            n_up = n_down = 0
            for j in order:
                if c[j] == 0 or (n_up >= top_k and n_down >= top_k):
                    break
                inc = bool(c[j] > 0)
                if (inc and n_up >= top_k) or (not inc and n_down >= top_k):
                    continue
                n_up, n_down = n_up + inc, n_down + (not inc)
                f, kind, typical = self.raw_features[j], kinds[j], typicals[j]
                value = values[i, j]
                if isinstance(value, float) and np.isnan(value):
                    value = None
                elif isinstance(value, np.generic):
                    value = value.item()
                items.append(
                    FeatureContribution(
                        feature=f,
                        label=labels[j],
                        value=value,
                        display_value=format_value(value, kind),
                        typical_value=format_value(typical, kind),
                        contribution=round(float(c[j]), 5),
                        direction="increases" if inc else "decreases",
                        text=self._sentence(f, value, kind, typical, inc, target_label),
                    )
                )
            reasons = [it for it in items if it.direction == "increases"][:top_k]
            mitigating = [it for it in items if it.direction == "decreases"][:top_k]
            is_high = target in self.high_risk
            outcome = "likely to default" if is_high else "unlikely to default"
            summary = (
                f"Assessed as '{target_label}' ({target}) - {outcome}. "
                + ("Main reasons: " if reasons else "")
                + "; ".join(r.label.lower() for r in reasons)
                + ("." if reasons else "")
            )
            results.append(
                {
                    "predicted_class": target,
                    "summary": summary,
                    "reasons": [r.to_dict() for r in reasons],
                    "mitigating_factors": [m.to_dict() for m in mitigating],
                    "contribution_space": "probability" if isinstance(self.model, RandomForestClassifier) else "log-odds",
                }
            )
        return results

    def global_importance(self, X: pd.DataFrame) -> dict[str, float]:
        """Mean |contribution| across classes and rows, per raw feature."""
        contrib = self.contributions(X)
        imp = np.abs(contrib).mean(axis=(0, 1))
        total = imp.sum() or 1.0
        pairs = sorted(zip(self.raw_features, imp / total), key=lambda t: -t[1])
        return {f: round(float(v), 5) for f, v in pairs}
