"""Population Stability Index (PSI) drift monitoring against the training reference."""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-4


def build_reference(cleaned: pd.DataFrame, numeric: list[str], categorical: list[str], bins: int = 10) -> dict:
    """Profile the (cleaned) training data: quantile bins for numerics, frequencies for categoricals."""
    ref: dict = {"numeric": {}, "categorical": {}}
    for col in numeric:
        s = cleaned[col].astype(float)
        valid = s.dropna()
        edges = np.unique(np.quantile(valid, np.linspace(0, 1, bins + 1))) if len(valid) else np.array([0.0, 1.0])
        inner = edges[1:-1].tolist()
        ref["numeric"][col] = {
            "edges": inner,
            "expected": _numeric_dist(s, inner),
            "median": float(valid.median()) if len(valid) else None,
            "p01": float(valid.quantile(0.01)) if len(valid) else None,
            "p99": float(valid.quantile(0.99)) if len(valid) else None,
            "min": float(valid.min()) if len(valid) else None,
            "max": float(valid.max()) if len(valid) else None,
        }
    for col in categorical:
        freq = cleaned[col].fillna("__missing__").value_counts(normalize=True)
        ref["categorical"][col] = {
            "expected": {str(k): float(v) for k, v in freq.items()},
            "mode": str(cleaned[col].mode().iloc[0]) if cleaned[col].notna().any() else None,
        }
    return ref


def _numeric_dist(s: pd.Series, inner_edges: list[float]) -> list[float]:
    """Bucket shares; the final bucket holds missing values."""
    s = s.astype(float)
    n = max(len(s), 1)
    idx = np.digitize(s.dropna().to_numpy(), inner_edges, right=True)
    counts = np.bincount(idx, minlength=len(inner_edges) + 1).astype(float)
    return (counts / n).tolist() + [float(s.isna().sum() / n)]


def psi(expected: list[float] | np.ndarray, actual: list[float] | np.ndarray) -> float:
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def status(value: float, warn: float, alert: float) -> str:
    return "alert" if value >= alert else "warn" if value >= warn else "ok"


def drift_report(reference: dict, cleaned: pd.DataFrame, warn: float = 0.1, alert: float = 0.25) -> dict:
    features = {}
    for col, spec in reference.get("numeric", {}).items():
        if col not in cleaned:
            continue
        value = psi(spec["expected"], _numeric_dist(cleaned[col], spec["edges"]))
        features[col] = {"psi": round(value, 4), "status": status(value, warn, alert)}
    for col, spec in reference.get("categorical", {}).items():
        if col not in cleaned:
            continue
        actual_freq = cleaned[col].fillna("__missing__").astype(str).value_counts(normalize=True)
        cats = sorted(set(spec["expected"]) | set(actual_freq.index))
        value = psi([spec["expected"].get(c, 0.0) for c in cats], [float(actual_freq.get(c, 0.0)) for c in cats])
        unseen = sorted(set(actual_freq.index) - set(spec["expected"]))
        features[col] = {"psi": round(value, 4), "status": status(value, warn, alert), "unseen_categories": unseen}
    worst = max((f["psi"] for f in features.values()), default=0.0)
    return {
        "rows": int(len(cleaned)),
        "overall_status": status(worst, warn, alert),
        "max_psi": round(worst, 4),
        "features": dict(sorted(features.items(), key=lambda kv: -kv[1]["psi"])),
    }


def prediction_drift(expected: dict[str, float], predicted: list[str], warn: float = 0.1, alert: float = 0.25) -> dict:
    classes = sorted(expected)
    counts = pd.Series(predicted).value_counts(normalize=True)
    value = psi([expected[c] for c in classes], [float(counts.get(c, 0.0)) for c in classes])
    return {
        "psi": round(value, 4),
        "status": status(value, warn, alert),
        "expected": expected,
        "actual": {c: round(float(counts.get(c, 0.0)), 4) for c in classes},
    }
