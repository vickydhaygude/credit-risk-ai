# Model card - v20261203-152547-xgboost

Trained 2026-12-03T15:25:47.253898+00:00 in 76.5s. Champion: **xgboost** (chosen on 5-fold CV `f1_macro`; the hold-out set was not used for selection).

## Intended use

Classifies loan applicants into approval-priority tiers P1 (very low risk) to P4 (high risk) from internal trade-line and bureau data, to support (not replace) credit officers. P3/P4 are treated as *likely default*. Decisions in the manual-review band must be checked by a person.

## Data

- Rows: 51336 (41068 train / 10268 test, stratified)
- Class distribution: P1=5803, P2=32199, P3=7452, P4=5882
- Source file SHA-256: `case_study1.xlsx` 788695e06d9e..., `case_study2.xlsx` 9873e0fe3b88...

## Feature selection (training split only)

- Excluded by policy: GENDER, MARITALSTATUS; `Credit_Score` (target leakage)
- Dropped for > 20% missing: time_since_first_deliquency, time_since_recent_deliquency, max_delinquency_level, max_deliq_6mts, max_deliq_12mts, CC_utilization, PL_utilization, max_unsec_exposure_inPct
- Dropped by sequential VIF > 6.0: 17 columns
- Kept after ANOVA (p <= 0.05): 50 numeric
- Kept after Chi-square: EDUCATION, last_prod_enq2, first_prod_enq2

## Model comparison

| Model | CV F1-macro | CV log-loss | Test accuracy | Test F1-macro | Test high-risk AUC | Gini | KS |
|---|---|---|---|---|---|---|---|
| logistic_regression | 0.6412 ± 0.0073 | 0.7936 | 0.6844 | 0.6393 | 0.8832 | 0.7664 | 0.6244 |
| random_forest | 0.6697 ± 0.0064 | 0.6589 | 0.7159 | 0.6734 | 0.9309 | 0.8618 | 0.7196 |
| xgboost **(champion)** | 0.7006 ± 0.0099 | 0.5764 | 0.7437 | 0.7042 | 0.9317 | 0.8634 | 0.7260 |

## Champion: per-class hold-out performance

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| P1 | 0.666 | 0.923 | 0.774 | 1161 |
| P2 | 0.932 | 0.739 | 0.824 | 6440 |
| P3 | 0.391 | 0.595 | 0.472 | 1491 |
| P4 | 0.714 | 0.782 | 0.747 | 1176 |

Confusion matrix (rows = actual, columns = predicted):

| | P1 | P2 | P3 | P4 |
|---|---|---|---|---|
| **P1** | 1072 | 88 | 1 | 0 |
| **P2** | 472 | 4757 | 1141 | 70 |
| **P3** | 64 | 242 | 887 | 298 |
| **P4** | 1 | 16 | 239 | 920 |

## Decision policy on the hold-out set

Approve when P(high risk) < 0.3 and the predicted tier is not high risk; decline when P(high risk) >= 0.65; otherwise manual review.

- APPROVE: 54.5%
- DECLINE: 28.4%
- MANUAL_REVIEW: 17.1%

## Fairness audit (hold-out set; attributes are not model inputs)

**GENDER** - approval disparate-impact ratio: 0.9674 (the common 'four-fifths rule' flags values below 0.80)

| Group | n | Approval rate | Actual high-risk rate | Mean predicted high-risk | TPR | FPR |
|---|---|---|---|---|---|---|
| F | 1163 | 56.1% | 25.9% | 36.8% | 85.4% | 16.5% |
| M | 9105 | 54.3% | 26.0% | 38.4% | 89.5% | 17.0% |

**MARITALSTATUS** - approval disparate-impact ratio: 0.7905 (the common 'four-fifths rule' flags values below 0.80)

| Group | n | Approval rate | Actual high-risk rate | Mean predicted high-risk | TPR | FPR |
|---|---|---|---|---|---|---|
| Married | 7526 | 57.8% | 23.5% | 35.4% | 87.8% | 15.2% |
| Single | 2742 | 45.7% | 32.9% | 46.0% | 91.5% | 22.4% |

**AGE** - approval disparate-impact ratio: 0.5882 (the common 'four-fifths rule' flags values below 0.80)

| Group | n | Approval rate | Actual high-risk rate | Mean predicted high-risk | TPR | FPR |
|---|---|---|---|---|---|---|
| 25-34 | 4794 | 49.1% | 28.9% | 42.2% | 90.7% | 19.4% |
| 35-49 | 3368 | 63.7% | 20.0% | 31.0% | 84.4% | 13.1% |
| 50+ | 663 | 72.7% | 15.8% | 23.8% | 77.1% | 9.0% |
| <25 | 1443 | 42.8% | 34.9% | 48.2% | 93.2% | 23.8% |

## Top global drivers (mean |contribution|, share of total)

- Age of oldest credit account (`Age_Oldest_TL`): 21.0%
- Credit enquiries in the last 3 months (`enq_L3m`): 13.2%
- Number of times delinquent (`num_times_delinquent`): 11.6%
- Time since most recent credit enquiry (`time_since_recent_enq`): 9.8%
- Number of on-time (standard) payments (`num_std`): 6.2%
- Number of standard Payments in last 6 months (`num_std_6mts`): 6.1%
- Percent enquiries PL in last 6 months to last 12 months (`pct_PL_enq_L6m_of_L12m`): 5.7%
- Highest recent delinquency level (`max_recent_level_of_deliq`): 3.2%
- Age of newest credit account (`Age_Newest_TL`): 2.6%
- Most recent delinquency level (`recent_level_of_deliq`): 2.2%
- Total trade lines/accounts in Bureau (`Total_TL`): 1.8%
- Number of times delinquent in last 12 months (`num_deliq_12mts`): 1.7%

## Limitations

- Labels are approval-priority flags, not observed defaults over a performance window; 'default' here means tier P3/P4.
- No out-of-time validation is possible: the data has no application dates.
- Units of the time-based bureau fields are not documented in the data dictionary.
- Thresholds in the decision policy are illustrative and must be set against the lender's risk appetite and loss data.

## Reproducibility

Python 3.13.18, scikit-learn 1.9.1, xgboost 3.4.1, pandas 3.0.5. Model file SHA-256 `cf45f5bb3dbda251...`; seed 42.
