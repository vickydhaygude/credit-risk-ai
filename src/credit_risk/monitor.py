"""Drift report for a new population of applicants vs the training reference.

    python -m credit_risk.monitor --input new_applicants.xlsx [--output reports/drift.json] [--fail-on-alert]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from credit_risk.config import load_config
from credit_risk.data.ingest import load_applicants
from credit_risk.monitoring.drift import drift_report, prediction_drift
from credit_risk.service import ScoringService


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="applicants file (or the bureau file when --internal is given)")
    ap.add_argument("--internal", help="optional internal trade-line file to join on --id-column")
    ap.add_argument("--output")
    ap.add_argument("--config")
    ap.add_argument("--id-column", default="PROSPECTID")
    ap.add_argument("--fail-on-alert", action="store_true", help="exit 1 when any PSI is at alert level (for CI/cron)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    svc = ScoringService(cfg)
    frame = load_applicants(Path(args.input), Path(args.internal) if args.internal else None, args.id_column)
    cleaned = svc.pipeline.named_steps["clean"].transform(frame)
    tiers = [r["risk_tier"] for r in svc.score(frame, explain=False)]
    mon = cfg.monitoring
    report = {
        "model_version": svc.version,
        "features": drift_report(svc.meta["reference"], cleaned, mon.psi_warn, mon.psi_alert),
        "predictions": prediction_drift(svc.meta["reference"]["prediction_distribution"], tiers, mon.psi_warn, mon.psi_alert),
    }
    text = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text)
    f = report["features"]
    print(f"Rows: {f['rows']}  feature drift: {f['overall_status']} (max PSI {f['max_psi']})  "
          f"prediction drift: {report['predictions']['status']} (PSI {report['predictions']['psi']})")
    for name, v in list(f["features"].items())[:10]:
        print(f"  {name:35s} PSI={v['psi']:.4f} {v['status']}")
    alert = "alert" in (f["overall_status"], report["predictions"]["status"])
    return 1 if (alert and args.fail_on_alert) else 0


if __name__ == "__main__":
    sys.exit(main())
