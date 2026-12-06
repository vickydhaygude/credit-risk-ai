import numpy as np
import pandas as pd

from credit_risk.features.selection import anova_select, chi_square_select, select_features, sequential_vif
from credit_risk.features.transformers import RawCleaner


def test_sequential_vif_drops_collinear_column(rng):
    a = rng.normal(size=2000)
    df = pd.DataFrame({"a": a, "b": rng.normal(size=2000), "a_copy": a * 2 + rng.normal(scale=1e-3, size=2000)})
    kept, vifs, dropped = sequential_vif(df, ["a", "b", "a_copy"], threshold=6)
    assert kept == ["a", "b"]
    assert dropped == ["a_copy"]
    assert all(v < 6 for v in vifs.values())


def test_sequential_vif_drops_constant(rng):
    df = pd.DataFrame({"a": rng.normal(size=100), "const": 1.0})
    kept, _, dropped = sequential_vif(df, ["a", "const"], threshold=6)
    assert kept == ["a"] and dropped == ["const"]


def test_chi_square_keeps_informative_categorical(rng):
    y = pd.Series(rng.integers(0, 2, 3000))
    df = pd.DataFrame({"signal": np.where(y == 1, "x", "y"), "noise": rng.choice(["p", "q"], 3000)})
    keep, p = chi_square_select(df, y, ["signal", "noise"], alpha=0.01)
    assert "signal" in keep
    assert p["signal"] < 1e-10


def test_anova_detects_mean_shift(rng):
    y = pd.Series(rng.integers(0, 3, 3000))
    df = pd.DataFrame({"shift": y * 2.0 + rng.normal(size=3000), "noise": rng.normal(size=3000)})
    keep, _ = anova_select(df, y, ["shift", "noise"], alpha=0.001)
    assert "shift" in keep and "noise" not in keep


def test_select_features_respects_exclusions_and_missingness(rng):
    n = 1000
    y = pd.Series(rng.integers(0, 2, n))
    df = pd.DataFrame({
        "good": y + rng.normal(scale=0.5, size=n),
        "mostly_missing": np.where(rng.random(n) < 0.6, np.nan, y),
        "GENDER": np.where(y == 1, "M", "F"),
    })
    rep = select_features(df, y, ["good", "mostly_missing"], ["GENDER"], exclude=["GENDER"],
                          max_missing_fraction=0.2, alpha=0.05, vif_threshold=6)
    assert rep.numeric_selected == ["good"]
    assert "mostly_missing" in rep.dropped_missing
    assert rep.excluded == ["GENDER"] and rep.categorical_selected == []


def test_raw_cleaner_handles_sentinels_education_and_missing_columns():
    cleaner = RawCleaner(["x", "EDUCATION", "absent"], ["cat"], {"SSC": 1, "GRADUATE": 3})
    frame = pd.DataFrame({"x": [1, -99999, None], "EDUCATION": ["graduate ", "SSC", "PHD"], "cat": [" PL", None, "CC"]})
    out = cleaner.transform(frame)
    assert out["x"].tolist()[0] == 1 and out["x"].isna().tolist() == [False, True, True]
    assert out["EDUCATION"].tolist()[:2] == [3, 1] and np.isnan(out["EDUCATION"].iloc[2])
    assert out["absent"].isna().all()
    assert out["cat"].tolist()[0] == "PL" and pd.isna(out["cat"].iloc[1])
