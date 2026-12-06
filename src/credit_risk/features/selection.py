"""Statistical feature selection: Chi-square, sequential VIF and one-way ANOVA.

Everything here is fitted on the *training split only*, so the hold-out test
set never influences which features the model sees.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, f_oneway
from statsmodels.stats.outliers_influence import variance_inflation_factor

logger = logging.getLogger(__name__)


@dataclass
class SelectionReport:
    dropped_missing: dict[str, float] = field(default_factory=dict)
    excluded: list[str] = field(default_factory=list)
    chi2_pvalues: dict[str, float] = field(default_factory=dict)
    vif: dict[str, float] = field(default_factory=dict)
    vif_dropped: list[str] = field(default_factory=list)
    anova_pvalues: dict[str, float] = field(default_factory=dict)
    numeric_selected: list[str] = field(default_factory=list)
    categorical_selected: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def missing_fractions(df: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    return {c: float(df[c].isna().mean()) for c in columns}


def chi_square_select(
    df: pd.DataFrame, y: pd.Series, columns: list[str], alpha: float
) -> tuple[list[str], dict[str, float]]:
    pvals, keep = {}, []
    for col in columns:
        table = pd.crosstab(df[col].fillna("__missing__"), y)
        _, p, _, _ = chi2_contingency(table)
        pvals[col] = float(p)
        if p <= alpha:
            keep.append(col)
    return keep, pvals


def sequential_vif(
    df: pd.DataFrame,
    columns: list[str],
    threshold: float,
    max_rows: int = 20000,
    random_state: int = 42,
) -> tuple[list[str], dict[str, float], list[str]]:
    """Walk columns in order; drop a column whose VIF against the columns still kept exceeds the threshold.

    Same procedure as the original notebook, with two fixes: an intercept is
    included (VIF without a constant is inflated), and missing values are
    median-imputed first.
    """
    data = df[columns].astype(float)
    data = data.fillna(data.median())
    if len(data) > max_rows:
        data = data.sample(max_rows, random_state=random_state)
    # Constant columns have undefined VIF; drop them outright.
    const_cols = [c for c in columns if data[c].nunique() <= 1]
    candidates = [c for c in columns if c not in const_cols]

    kept: list[str] = []
    vifs: dict[str, float] = {}
    dropped = list(const_cols)
    for col in candidates:
        trial = kept + [col]
        mat = np.column_stack([np.ones(len(data)), data[trial].to_numpy()])
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = float(variance_inflation_factor(mat, len(trial)))
        if not np.isfinite(v):
            v = float("inf")
        if v <= threshold:
            kept.append(col)
            vifs[col] = v
        else:
            dropped.append(col)
    # Final VIFs for the kept set (useful for the report).
    mat = np.column_stack([np.ones(len(data)), data[kept].to_numpy()])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final = {c: float(variance_inflation_factor(mat, i + 1)) for i, c in enumerate(kept)}
    return kept, final, dropped


def anova_select(
    df: pd.DataFrame, y: pd.Series, columns: list[str], alpha: float
) -> tuple[list[str], dict[str, float]]:
    pvals, keep = {}, []
    classes = sorted(y.unique())
    for col in columns:
        groups = [df.loc[y == k, col].dropna().to_numpy() for k in classes]
        groups = [g for g in groups if len(g) > 1]
        if len(groups) < 2:
            pvals[col] = 1.0
            continue
        _, p = f_oneway(*groups)
        p = float(p) if np.isfinite(p) else 1.0
        pvals[col] = p
        if p <= alpha:
            keep.append(col)
    return keep, pvals


def select_features(
    df: pd.DataFrame,
    y: pd.Series,
    numeric: list[str],
    categorical: list[str],
    *,
    exclude: list[str],
    max_missing_fraction: float,
    alpha: float,
    vif_threshold: float,
    random_state: int = 42,
) -> SelectionReport:
    report = SelectionReport()
    report.excluded = [c for c in exclude if c in numeric + categorical]
    numeric = [c for c in numeric if c not in exclude]
    categorical = [c for c in categorical if c not in exclude]

    miss = missing_fractions(df, numeric + categorical)
    report.dropped_missing = {c: round(f, 4) for c, f in miss.items() if f > max_missing_fraction}
    numeric = [c for c in numeric if c not in report.dropped_missing]
    categorical = [c for c in categorical if c not in report.dropped_missing]

    cat_keep, report.chi2_pvalues = chi_square_select(df, y, categorical, alpha)

    num_keep, report.vif, report.vif_dropped = sequential_vif(
        df, numeric, vif_threshold, random_state=random_state
    )
    num_keep, report.anova_pvalues = anova_select(df, y, num_keep, alpha)

    report.numeric_selected = num_keep
    report.categorical_selected = cat_keep
    logger.info(
        "Feature selection: %d numeric + %d categorical kept (%d dropped for missingness, %d for VIF)",
        len(num_keep), len(cat_keep), len(report.dropped_missing), len(report.vif_dropped),
    )
    return report
