# Credit Risk AI: explainable loan decisions

Scores a loan applicant into a risk tier (P1–P4), recommends **approve, manual review or decline**, and explains every decision in plain language. Built end to end: statistical feature selection, three compared models, SHAP explanations, a FastAPI service and a React web app.

## Demo

https://github.com/user-attachments/assets/39547b87-e70e-4b70-b268-8e1742ab9af4

## Highlights

- **51,336 real applicants** from internal trade-line and CIBIL bureau data, classified into 4 risk tiers
- **Statistical feature selection:** Chi-square, ANOVA and VIF, fitted on the training data only
- **XGBoost chosen** over logistic regression and random forest by cross-validation: **0.932 AUC** on high-risk applicants
- **Plain-language reasons** for every decision, computed from SHAP values
- **Caught target leakage:** the credit score column gave a false 99.5% accuracy, so it is excluded
- **Fairness audit:** gender and marital status are not model inputs; gender approval ratio is 0.97
- **Production-ready:** REST API, web app, drift monitoring, model versioning, 39 tests and CI quality gates

## Results

Hold-out set of 10,268 applicants. "High risk" means tier P3 or P4 (likely default).

| Model | Accuracy | F1-macro | High-risk AUC | Gini |
|---|---|---|---|---|
| Logistic regression | 68.4% | 0.639 | 0.883 | 0.766 |
| Random forest | 71.6% | 0.673 | 0.931 | 0.862 |
| **XGBoost (chosen)** | **74.4%** | **0.704** | **0.932** | **0.863** |

## Screenshots

![Portfolio overview](docs/overview.png)

| New assessment with reasons | Model performance |
|---|---|
| ![Assessment with reasons](docs/assess.png) | ![Model page](docs/model.png) |

## How it works

1. **Data:** joins the internal and bureau files and maps the bureau's missing-value code (-99999) to missing.
2. **Feature selection:** Chi-square for categorical features, ANOVA for numeric features, VIF to remove multicollinearity.
3. **Model:** XGBoost, picked by stratified 5-fold cross-validation, saved as one scikit-learn pipeline.
4. **Decision:** approve below 30% high-risk probability, decline at 65% or above, manual review in between.
5. **Explanation:** SHAP values turned into sentences, such as many credit enquiries in the last 3 months.
6. **Serving and monitoring:** FastAPI + React app, every decision stored, PSI drift checks.

## Tech stack

Python · pandas · scikit-learn · XGBoost · SHAP · statsmodels · FastAPI · SQLite · React · TypeScript · Docker · GitHub Actions

## Run it

Put the case-study files (`case_study1.xlsx`, `case_study2.xlsx`, `Features_Target_Description.xlsx`) in `data/raw/`, then:

```bash
pip install -r requirements.lock && pip install -e ".[dev]"
make train      # train and compare the models (~80 s)
make frontend   # build the web app (Node 20+)
make serve      # open http://localhost:8000
```

## Limitations

- The labels are approval-priority tiers, not observed defaults over time.
- There are no application dates, so out-of-time validation isn't possible yet.
- Tier P3 is the hardest to predict (F1 0.47), which is why borderline cases go to manual review.

Architecture, API endpoints, model lifecycle and configuration: [docs/TECHNICAL.md](docs/TECHNICAL.md).
