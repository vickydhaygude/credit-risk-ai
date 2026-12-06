"""Loading, merging and cleaning the raw internal + bureau datasets."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.config import Config

logger = logging.getLogger(__name__)


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type: {path}")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_training_data(cfg: Config) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load both sources and inner-join them on the applicant id.

    Returns the merged frame and a {file: sha256} lineage record.
    """
    internal_path = cfg.path(cfg.data.internal_path)
    bureau_path = cfg.path(cfg.data.bureau_path)
    internal = read_table(internal_path)
    bureau = read_table(bureau_path)
    key = cfg.data.id_column

    for name, frame in (("internal", internal), ("bureau", bureau)):
        if key not in frame.columns:
            raise ValueError(f"{name} data is missing id column {key!r}")
        dups = int(frame[key].duplicated().sum())
        if dups:
            raise ValueError(f"{name} data has {dups} duplicate {key} values")

    overlap = (set(internal.columns) & set(bureau.columns)) - {key}
    if overlap:
        raise ValueError(f"Unexpected overlapping columns between sources: {sorted(overlap)}")

    df = internal.merge(bureau, on=key, how="inner", validate="one_to_one")
    if cfg.data.target_column not in df.columns:
        raise ValueError(f"Target column {cfg.data.target_column!r} not found")
    logger.info("Loaded %d internal, %d bureau, %d merged rows", len(internal), len(bureau), len(df))

    lineage = {
        str(internal_path.name): file_sha256(internal_path),
        str(bureau_path.name): file_sha256(bureau_path),
    }
    return df, lineage


def load_applicants(path: Path, internal: Path | None = None, id_column: str = "PROSPECTID") -> pd.DataFrame:
    """Read applicants for scoring; optionally join the internal trade-line file onto the bureau file."""
    frame = read_table(path)
    if internal is not None:
        frame = read_table(internal).merge(frame, on=id_column, how="inner", validate="one_to_one")
    return frame


def replace_sentinels(df: pd.DataFrame, sentinel: float) -> pd.DataFrame:
    """Turn the bureau's 'not available' code into real missing values."""
    out = df.copy()
    num_cols = out.select_dtypes(include=[np.number]).columns
    out[num_cols] = out[num_cols].mask(out[num_cols] == sentinel)
    return out


def load_feature_dictionary(cfg: Config) -> dict[str, str]:
    """Variable name -> business description, from the data dictionary file."""
    if not cfg.data.dictionary_path:
        return {}
    path = cfg.path(cfg.data.dictionary_path)
    if not path.exists():
        logger.warning("Feature dictionary not found at %s", path)
        return {}
    raw = pd.read_excel(path)
    raw.columns = [str(c).strip() for c in raw.columns]
    name_col = next(c for c in raw.columns if "variable" in c.lower())
    desc_col = next(c for c in raw.columns if "description" in c.lower())
    out = {}
    for name, desc in zip(raw[name_col], raw[desc_col]):
        if isinstance(name, str) and isinstance(desc, str):
            out[name.strip()] = " ".join(desc.split())
    return out
