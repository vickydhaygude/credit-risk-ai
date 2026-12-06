"""Shared fixtures: a small but real model trained on a sample of the actual data."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NARRATIVE_DISABLED", "1")
os.environ.setdefault("LOG_LEVEL", "WARNING")


@pytest.fixture(scope="session")
def sample_dir(tmp_path_factory) -> Path:
    """Stratified 4,000-row sample of the real data, written as CSV for speed."""
    if not (ROOT / "data/raw/case_study2.xlsx").exists():
        pytest.skip("data/raw/ not present: see README 'Data' to download it")
    d = tmp_path_factory.mktemp("data")
    internal = pd.read_excel(ROOT / "data/raw/case_study1.xlsx")
    bureau = pd.read_excel(ROOT / "data/raw/case_study2.xlsx")
    ids = (bureau.groupby("Approved_Flag", group_keys=False)
           .apply(lambda g: g.sample(1000, random_state=0))["PROSPECTID"])
    internal[internal.PROSPECTID.isin(ids)].to_csv(d / "internal.csv", index=False)
    bureau[bureau.PROSPECTID.isin(ids)].to_csv(d / "bureau.csv", index=False)
    return d


def make_config(tmp: Path, sample_dir: Path, **training_overrides) -> Path:
    cfg = yaml.safe_load((ROOT / "configs/config.yaml").read_text())
    cfg["data"].update(internal_path=str(sample_dir / "internal.csv"), bureau_path=str(sample_dir / "bureau.csv"),
                       dictionary_path=str(ROOT / "data/raw/Features_Target_Description.xlsx"))
    cfg["training"]["cv_folds"] = 2
    cfg["training"]["candidates"]["random_forest"].update(n_estimators=30, max_depth=8)
    cfg["training"]["candidates"]["xgboost"].update(n_estimators=40)
    cfg["training"].update(training_overrides)
    cfg["artifacts"] = {"root": str(tmp / "models"), "reports": str(tmp / "reports")}
    cfg["monitoring"]["decision_store"] = str(tmp / "logs/decisions.db")
    path = tmp / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture(scope="session")
def trained(tmp_path_factory, sample_dir):
    from credit_risk.config import load_config
    from credit_risk.train import run

    tmp = tmp_path_factory.mktemp("run")
    cfg = load_config(make_config(tmp, sample_dir))
    result = run(cfg)
    return cfg, result


@pytest.fixture(scope="session")
def service(trained):
    from credit_risk.service import ScoringService

    cfg, _ = trained
    return ScoringService(cfg)


@pytest.fixture()
def rng():
    return np.random.default_rng(0)
