"""Batch scoring of a file of applicants.

    python -m credit_risk.batch --input applicants.xlsx --output scored.csv [--no-explain]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from credit_risk.config import load_config
from credit_risk.data.ingest import load_applicants
from credit_risk.logging_utils import setup_logging
from credit_risk.service import ScoringService


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="applicants file (or the bureau file when --internal is given)")
    ap.add_argument("--internal", help="optional internal trade-line file to join on --id-column")
    ap.add_argument("--output", required=True, help=".csv, .parquet or .jsonl")
    ap.add_argument("--config")
    ap.add_argument("--model-version")
    ap.add_argument("--id-column", default="PROSPECTID")
    ap.add_argument("--no-explain", action="store_true")
    ap.add_argument("--chunk-size", type=int, default=5000)
    args = ap.parse_args(argv)
    setup_logging(json_logs=False)

    svc = ScoringService(load_config(args.config), version=args.model_version)
    frame = load_applicants(Path(args.input), Path(args.internal) if args.internal else None, args.id_column)
    rows = []
    for start in range(0, len(frame), args.chunk_size):
        chunk = frame.iloc[start:start + args.chunk_size]
        for (_, src), res in zip(chunk.iterrows(), svc.score(chunk, explain=not args.no_explain)):
            row = {
                args.id_column: src.get(args.id_column),
                "model_version": res["model_version"],
                "risk_tier": res["risk_tier"],
                "risk_label": res["risk_label"],
                "decision": res["decision"],
                "high_risk_probability": res["high_risk_probability"],
                "risk_index": res["risk_index"],
                **{f"p_{k}": v for k, v in res["probabilities"].items()},
                "data_quality_warnings": " | ".join(res["data_quality_warnings"]),
            }
            if "explanation" in res:
                ex = res["explanation"]
                row["summary"] = ex["summary"]
                for i, r in enumerate(ex["reasons"], 1):
                    row[f"reason_{i}"] = r["text"]
            rows.append(row)
    out = pd.DataFrame(rows)
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix == ".parquet":
        out.to_parquet(dest, index=False)
    elif dest.suffix == ".jsonl":
        dest.write_text("\n".join(json.dumps(r, default=str) for r in rows) + "\n")
    else:
        out.to_csv(dest, index=False)
    print(f"Scored {len(out)} applicants with {svc.version} -> {dest}")
    print(out["decision"].value_counts().to_string())


if __name__ == "__main__":
    main()
