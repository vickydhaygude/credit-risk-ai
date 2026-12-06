# Credit Risk AI

An end-to-end, explainable credit risk system built on the internal trade-line + CIBIL bureau case-study data.
It takes raw applicant records and returns a **risk tier (P1–P4)**, an **approve / manual review / decline**
recommendation, and **plain-language reasons** for every decision. It ships as a REST API, a batch scorer and an
React web application, with a decision store, monitoring, versioning, tests and CI.

## Demo

<!-- DEMO VIDEO: replace this line with the video link GitHub gives you (see the publishing steps) -->

![Portfolio overview](docs/overview.png)

| New assessment | Model |
|---|---|
| ![Assessment with reasons](docs/assess.png) | ![Model page](docs/model.png) |

## What's in it

| Layer | What it does | Where |
|---|---|---|
| Data | Joins internal + bureau files, validates ids, maps the bureau's `-99999` code to missing, records file SHA-256 lineage | `data/ingest.py` |
| Feature selection | Chi-square (categorical), **sequential VIF** with intercept (multicollinearity), one-way **ANOVA** (numeric), all fitted **on the training split only** | `features/selection.py` |
| Models | Multinomial logistic regression, random forest, XGBoost. Stratified 5-fold CV picks the champion; the hold-out set is used only for reporting | `models/pipeline.py`, `train.py` |
| Single pipeline | Cleaning, encoding and model are saved as one sklearn pipeline, so training and serving can't drift apart | `features/transformers.py` |
| Decision policy | Configurable thresholds on P(P3 or P4). **Never auto-approves when >25% of the credit file is missing** | `models/decision.py` |
| Explainable AI | Exact TreeSHAP (XGBoost / RF) or exact linear attributions (LR), regrouped to the original features and turned into sentences | `explain/explainer.py` |
| Customer narrative | Deterministic template, optionally rewritten by Claude from the same computed reasons only. Any API failure or refusal falls back to the template | `explain/narrative.py` |
| Web app | React + TypeScript (Vite): portfolio overview, single assessment with reasons, CSV/Excel batch upload, searchable decision history, model, fairness and drift pages. Light/dark, works on phones. Served by the API from `frontend/dist` | `frontend/` |
| Decision store | Every decision (inputs, outcome, reasons) in SQLite (WAL); backs history, stats and drift | `store.py` |
| Serving | FastAPI: real-time + batch scoring, input validation, API-key auth, request IDs, JSON logs, Prometheus metrics, hot model reload | `api/app.py` |
| Monitoring | PSI drift per feature and on predictions, from the decision store or a file; out-of-range and unseen-category warnings per request | `monitoring/drift.py`, `monitor.py` |
| Governance | Versioned registry with SHA-256 integrity check, auto-generated model card, fairness audit by gender, marital status and age | `models/registry.py`, `reporting.py` |

## Results (hold-out set, 10,268 applicants)

| Model | CV F1-macro | Test accuracy | Test F1-macro | High-risk AUC | Gini | KS |
|---|---|---|---|---|---|---|
| Logistic regression | 0.641 | 0.684 | 0.639 | 0.883 | 0.766 | 0.624 |
| Random forest | 0.670 | 0.716 | 0.673 | 0.931 | 0.862 | 0.720 |
| **XGBoost (champion)** | **0.701** | **0.744** | **0.704** | **0.932** | **0.863** | **0.726** |

"High risk" = P3 or P4 (treated as *likely default*). The full breakdown (per-class metrics, confusion matrix,
decision mix, fairness tables, top drivers) is in [`reports/model_card_latest.md`](reports/model_card_latest.md).

### Two deliberate departures from the original notebook

1. **`Credit_Score` is excluded (target leakage).** The P1–P4 flag is almost a direct function of the score:
   the class score ranges barely overlap. With it included, the same pipeline scores **99.5% accuracy** and
   `Credit_Score` alone carries **77.5%** of the model's attributions. The model just re-learns the score cut-offs and
   explains every decision as "your score is low". Set `features.include_credit_score: true` to reproduce this.
2. **Gender and marital status are not model inputs.** They're kept only to audit outcomes. On the hold-out set the
   gender approval disparate-impact ratio is 0.97. For marital status (0.79) and age band (0.59) the approval gaps
   follow real differences in observed high-risk rates (e.g. 35% for under-25s vs 16% for 50+). Even so, they need
   review by the business and compliance before go-live. Age remains a model input.

Other fixes: feature selection no longer sees the test set, VIF is computed with an intercept, rows with missing
bureau values are imputed instead of dropped (you can't drop an applicant at decision time), and classes are
re-weighted for the 63% P2 imbalance.

## Data

The model is trained on the credit-risk case-study files: `case_study1.xlsx` (internal trade lines),
`case_study2.xlsx` (CIBIL bureau data) and `Features_Target_Description.xlsx` (data dictionary).
Put them in `data/raw/`. Without them the app can't be trained, the tests that need data are skipped,
and CI runs the rest.

## Quick start

```bash
pip install -r requirements.lock && pip install -e ".[dev]"
```

```bash
make train      # ~80 s: selection, 3 models x 5-fold CV, model card, versioned artifact
```

```bash
make frontend   # npm ci + build the React app into frontend/dist (Node 20+)
```

```bash
make serve      # app at http://localhost:8000 · OpenAPI docs at http://localhost:8000/docs
```

```bash
make test       # 39 tests, ~25 s
```

For frontend work, run `make serve` and `make web-dev` side by side: Vite serves the app on
http://localhost:5173 with hot reload and proxies `/v1` and `/health` to the API on :8000.
Without a built `frontend/dist`, the API falls back to a minimal single-file console.

To fill the app with demo data, write a sample file and upload it on the **Batch scoring** page:

```bash
python scripts/make_demo_file.py
```

With Docker, `docker compose up --build` builds the web app, trains once into a volume and then starts the API
(add `--profile monitoring` for Prometheus on :9090).

### Score an applicant

```bash
curl -s localhost:8000/v1/score -H 'content-type: application/json' -d '{
  "applicant": {"applicant_id": "A-1001", "Age_Oldest_TL": 3, "enq_L3m": 4, "num_times_delinquent": 2,
                "NETMONTHLYINCOME": 18000, "EDUCATION": "12TH", "last_prod_enq2": "PL"},
  "include_narrative": true}'
```

The response holds `decision`, `risk_tier`, `high_risk_probability`, `probabilities`, `data_quality_warnings`,
`explanation.reasons[]` / `mitigating_factors[]` (each with value, typical value and a sentence), and `narrative`.
Missing fields are allowed: they're imputed, flagged, and block automatic approval when too many are absent.

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/score` | One applicant with explanation (optional narrative) |
| POST | `/v1/score/batch` | Up to 1,000 applicants |
| POST | `/v1/score/upload` | CSV/Excel upload (up to 10,000 rows), optional second file joined on the id column |
| GET | `/v1/decisions`, `/v1/decisions/{id}` | Decision history (filter by decision, tier, id search) and full record |
| GET | `/v1/stats` | Portfolio statistics: decision and tier mix, daily volume, top adverse reasons |
| GET | `/v1/model`, `/v1/model/schema` | Version, metrics, policy, input fields, example applicants |
| GET | `/v1/model/report`, `/v1/model/versions` | Full evaluation report and the registry's versions |
| GET | `/v1/monitoring/drift` | PSI drift over the last N stored decisions |
| POST | `/v1/admin/reload` | Hot-swap to the promoted (or a named) model version |
| GET | `/health/live`, `/health/ready`, `/metrics` | Probes and Prometheus |

Set `API_KEYS=key1,key2` to require an `X-API-Key` header on `/v1/*`. Probes stay open. The web app asks for the key
once and keeps it in the browser.

### Batch scoring and drift

```bash
python -m credit_risk.batch --internal data/raw/case_study1.xlsx --input data/raw/case_study2.xlsx --output reports/scored.csv
```

```bash
python -m credit_risk.monitor --internal data/raw/case_study1.xlsx --input data/raw/case_study2.xlsx --fail-on-alert
```

Batch scoring with explanations runs at about 1 ms per applicant (51k in ~50 s, most of it Excel parsing). The monitor exits 1 on a PSI alert,
so it can gate a scheduled job.

### LLM-written customer explanations (optional)

When Anthropic credentials are available (`ANTHROPIC_API_KEY`, or `ant auth login` on a workstation),
`include_narrative: true` asks Claude (`claude-opus-5-5`, low effort, server-side refusal fallback enabled) to rewrite
the computed reasons as a short paragraph for the customer. It receives only the decision and the reason list,
not applicant ids, and is told not to add factors or mention protected characteristics. Without credentials,
or on any error, the deterministic template is used, so scoring never depends on the LLM.

## Model lifecycle

1. `python -m credit_risk.train` writes `artifacts/models/<version>/{model.joblib,metadata.json}` and promotes it
   (`--no-promote` to stage it instead). Metadata records the config, data hashes, selection report, CV and test
   metrics, fairness audit, drift reference profile and library versions.
2. CI (`.github/workflows/ci.yml`) runs lint and tests, retrains, and **fails the build** if high-risk AUC < 0.90,
   macro-F1 < 0.65 or gender disparate impact < 0.80. It then uploads the model card and builds the image.
3. Deploy the promoted version and call `/v1/admin/reload` (or restart if the feature list changed).
4. Watch `/metrics` and `/v1/monitoring/drift`; retrain when feature PSI ≥ 0.25 or the decision mix shifts.

## Configuration

Everything is in [`configs/config.yaml`](configs/config.yaml): data paths, exclusions, selection thresholds,
model hyper-parameters, selection metric, decision thresholds, explanation and monitoring settings.
Point `CREDIT_RISK_CONFIG` at another file to run a variant.

## Known limitations

- The labels are approval-priority flags, not observed defaults over a performance window. "Default" here means
  tier P3/P4. Real deployment needs outcome data to set thresholds against losses.
- There are no application dates, so no out-of-time validation is possible. Do that before go-live.
- Units of the time-based bureau fields (e.g. `Age_Oldest_TL`) aren't documented, so explanations show raw numbers.
- P3 is the hardest tier (F1 0.47): it sits between P2 and P4 and is often confused with both. The manual-review
  band exists for exactly these cases.
- The decision store (`logs/decisions.db`) keeps model inputs (including age and income) for monitoring. Apply your retention policy.

## Layout

```
configs/            pipeline configuration
src/credit_risk/
  data/             ingestion, lineage, data dictionary
  features/         selection (Chi2 / VIF / ANOVA) and the raw-input cleaner
  models/           pipeline builder, metrics, decision policy, registry
  explain/          SHAP/linear attributions, feature catalog, narrative (template + Claude)
  monitoring/       PSI drift
  api/              FastAPI app, schemas, auth, fallback console (static/index.html)
  train.py batch.py monitor.py service.py store.py reporting.py
frontend/           React + TypeScript web app (Vite); pages/, components/, lib/api.ts
tests/              unit, model, API and narrative tests (real-data sample)
reports/            generated model cards and drift reports
deploy/             Prometheus scrape config
```
