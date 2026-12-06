"""sklearn-compatible transformers used inside the persisted pipeline.

Keeping cleaning inside the pipeline guarantees training and serving apply
exactly the same logic to raw inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class RawCleaner(BaseEstimator, TransformerMixin):
    """Select model columns, map sentinels to NaN and encode EDUCATION as ordinal."""

    def __init__(
        self,
        numeric: list[str],
        categorical: list[str],
        education_map: dict[str, int],
        sentinel: float = -99999,
    ):
        self.numeric = numeric
        self.categorical = categorical
        self.education_map = education_map
        self.sentinel = sentinel

    def fit(self, X: pd.DataFrame, y=None):
        missing = [c for c in self.numeric + self.categorical if c not in X.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        edu_map = {k.upper(): v for k, v in self.education_map.items()}
        for col in self.numeric:
            if col not in X.columns:
                out[col] = np.nan
                continue
            series = X[col]
            if col == "EDUCATION":
                series = series.map(
                    lambda v: edu_map.get(str(v).strip().upper(), np.nan) if pd.notna(v) else np.nan
                )
            series = pd.to_numeric(series, errors="coerce").astype(float)
            out[col] = series.mask(series == self.sentinel)
        for col in self.categorical:
            series = X[col] if col in X.columns else pd.Series(np.nan, index=X.index)
            out[col] = series.map(lambda v: str(v).strip() if pd.notna(v) else np.nan).astype(object)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.numeric + self.categorical, dtype=object)
