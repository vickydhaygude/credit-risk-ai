"""Versioned on-disk model registry with integrity checks."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import joblib

MODEL_FILE = "model.joblib"
META_FILE = "metadata.json"
LATEST = "LATEST"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_bundle(root: Path, version: str, pipeline, metadata: dict, promote: bool = True) -> Path:
    target = root / version
    if target.exists():
        raise FileExistsError(f"Model version {version} already exists at {target}")
    target.mkdir(parents=True)
    joblib.dump(pipeline, target / MODEL_FILE, compress=3)
    metadata = {**metadata, "version": version, "model_sha256": _sha256(target / MODEL_FILE)}
    (target / META_FILE).write_text(json.dumps(metadata, indent=2, default=str))
    if promote:
        promote_version(root, version)
    return target


def promote_version(root: Path, version: str) -> None:
    if not (root / version / MODEL_FILE).exists():
        raise FileNotFoundError(f"No model at {root / version}")
    tmp = root / f".{LATEST}.tmp"
    tmp.write_text(version)
    os.replace(tmp, root / LATEST)  # atomic


def resolve_version(root: Path, version: str | None = None) -> str:
    version = version or os.environ.get("MODEL_VERSION")
    if version and version != "latest":
        return version
    latest = root / LATEST
    if not latest.exists():
        raise FileNotFoundError(f"No promoted model found in {root}. Run training first.")
    return latest.read_text().strip()


def list_versions(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if (p / META_FILE).exists())


def load_bundle(root: Path, version: str | None = None):
    version = resolve_version(root, version)
    target = root / version
    meta = json.loads((target / META_FILE).read_text())
    model_path = target / MODEL_FILE
    actual = _sha256(model_path)
    if actual != meta.get("model_sha256"):
        raise RuntimeError(f"Integrity check failed for model {version}: sha256 mismatch")
    return joblib.load(model_path), meta
