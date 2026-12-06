"""Generates a Markdown model card from training metadata."""

from __future__ import annotations

from pathlib import Path


def _pct(v) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def write_model_card(reports_dir: Path, meta: dict) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    classes = meta["classes"]
    champ = meta["champion"]
    test = meta["test_results"][champ]
    sel = meta["selection_report"]
    cfg = meta["config"]
    L = []
    L.append(f"# Model card - {meta['version']}\n")
    L.append(f"Trained {meta['trained_at']} in {meta['training_seconds']}s. Champion: **{champ}** "
             f"(chosen on {cfg['training']['cv_folds']}-fold CV `{cfg['training']['selection_metric']}`; the hold-out set was not used for selection).\n")
    L.append("## Intended use\n")
    L.append("Classifies loan applicants into approval-priority tiers P1 (very low risk) to P4 (high risk) from internal "
             "trade-line and bureau data, to support (not replace) credit officers. P3/P4 are treated as *likely default*. "
             "Decisions in the manual-review band must be checked by a person.\n")
    L.append("## Data\n")
    d = meta["data"]
    L.append(f"- Rows: {d['rows_total']} ({d['rows_train']} train / {d['rows_test']} test, stratified)")
    L.append("- Class distribution: " + ", ".join(f"{k}={v}" for k, v in d["class_distribution"].items()))
    L.append("- Source file SHA-256: " + ", ".join(f"`{k}` {v[:12]}..." for k, v in d["lineage_sha256"].items()) + "\n")
    L.append("## Feature selection (training split only)\n")
    L.append(f"- Excluded by policy: {', '.join(sel['excluded']) or 'none'}"
             + ("" if cfg["features"]["include_credit_score"] else "; `Credit_Score` (target leakage)"))
    L.append(f"- Dropped for > {cfg['data']['max_missing_fraction']:.0%} missing: {', '.join(sel['dropped_missing']) or 'none'}")
    L.append(f"- Dropped by sequential VIF > {cfg['features']['selection']['vif_threshold']}: {len(sel['vif_dropped'])} columns")
    L.append(f"- Kept after ANOVA (p <= {cfg['features']['selection']['alpha']}): {len(sel['numeric_selected'])} numeric")
    L.append(f"- Kept after Chi-square: {', '.join(sel['categorical_selected'])}\n")
    L.append("## Model comparison\n")
    L.append("| Model | CV F1-macro | CV log-loss | Test accuracy | Test F1-macro | Test high-risk AUC | Gini | KS |")
    L.append("|---|---|---|---|---|---|---|---|")
    for name, cv in meta["cv_results"].items():
        t = meta["test_results"][name]
        star = " **(champion)**" if name == champ else ""
        L.append(f"| {name}{star} | {cv['f1_macro']['mean']:.4f} ± {cv['f1_macro']['std']:.4f} | {cv['log_loss']['mean']:.4f} | "
                 f"{t['accuracy']:.4f} | {t['f1_macro']:.4f} | {t['high_risk']['roc_auc']:.4f} | {t['high_risk']['gini']:.4f} | {t['high_risk']['ks']:.4f} |")
    L.append("\n## Champion: per-class hold-out performance\n")
    L.append("| Class | Precision | Recall | F1 | Support |")
    L.append("|---|---|---|---|---|")
    for c, m in test["per_class"].items():
        L.append(f"| {c} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']} |")
    L.append("\nConfusion matrix (rows = actual, columns = predicted):\n")
    L.append("| | " + " | ".join(classes) + " |")
    L.append("|---|" + "---|" * len(classes))
    for c, row in zip(classes, test["confusion_matrix"]):
        L.append(f"| **{c}** | " + " | ".join(str(v) for v in row) + " |")
    L.append("\n## Decision policy on the hold-out set\n")
    dc = cfg["decision"]
    L.append(f"Approve when P(high risk) < {dc['approve_max_high_risk_prob']} and the predicted tier is not high risk; "
             f"decline when P(high risk) >= {dc['decline_min_high_risk_prob']}; otherwise manual review.\n")
    for k, v in meta["test_decision_mix"].items():
        L.append(f"- {k}: {_pct(v)}")
    L.append("\n## Fairness audit (hold-out set; attributes are not model inputs)\n")
    for attr, res in meta["fairness"].items():
        L.append(f"**{attr}** - approval disparate-impact ratio: {res['approval_disparate_impact_ratio']} (the common 'four-fifths rule' flags values below 0.80)\n")
        L.append("| Group | n | Approval rate | Actual high-risk rate | Mean predicted high-risk | TPR | FPR |")
        L.append("|---|---|---|---|---|---|---|")
        for g, r in res["groups"].items():
            L.append(f"| {g} | {r['n']} | {_pct(r['approval_rate'])} | {_pct(r['actual_high_risk_rate'])} | "
                     f"{_pct(r['mean_predicted_high_risk'])} | {_pct(r['true_positive_rate'])} | {_pct(r['false_positive_rate'])} |")
        L.append("")
    L.append("## Top global drivers (mean |contribution|, share of total)\n")
    cat = meta["feature_catalog"]
    for f, v in list(meta["global_importance"].items())[:12]:
        L.append(f"- {cat.get(f, {}).get('label', f)} (`{f}`): {v * 100:.1f}%")
    L.append("\n## Limitations\n")
    L.append("- Labels are approval-priority flags, not observed defaults over a performance window; 'default' here means tier P3/P4.")
    L.append("- No out-of-time validation is possible: the data has no application dates.")
    L.append("- Units of the time-based bureau fields are not documented in the data dictionary.")
    L.append("- Thresholds in the decision policy are illustrative and must be set against the lender's risk appetite and loss data.")
    env = meta["environment"]
    L.append("\n## Reproducibility\n")
    L.append(f"Python {env['python']}, scikit-learn {env['sklearn']}, xgboost {env['xgboost']}, pandas {env['pandas']}. "
             f"Model file SHA-256 `{meta.get('model_sha256', '')[:16]}...`; seed {cfg['project']['random_state']}.")
    path = reports_dir / f"model_card_{meta['version']}.md"
    path.write_text("\n".join(L) + "\n")
    (reports_dir / "model_card_latest.md").write_text("\n".join(L) + "\n")
    return path
