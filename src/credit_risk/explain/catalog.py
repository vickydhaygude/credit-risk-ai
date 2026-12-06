"""Human-readable metadata for every raw feature, used to phrase explanations."""

from __future__ import annotations

# Short, customer-facing labels. Anything not listed falls back to the
# data-dictionary description, then to the raw column name.
LABEL_OVERRIDES: dict[str, str] = {
    "NETMONTHLYINCOME": "Net monthly income",
    "AGE": "Age",
    "EDUCATION": "Education level",
    "Time_With_Curr_Empr": "Time with current employer",
    "num_times_delinquent": "Number of times delinquent",
    "num_times_30p_dpd": "Number of times 30+ days past due",
    "num_times_60p_dpd": "Number of times 60+ days past due",
    "recent_level_of_deliq": "Most recent delinquency level",
    "max_recent_level_of_deliq": "Highest recent delinquency level",
    "Tot_Missed_Pmnt": "Total missed payments",
    "enq_L3m": "Credit enquiries in the last 3 months",
    "enq_L6m": "Credit enquiries in the last 6 months",
    "enq_L12m": "Credit enquiries in the last 12 months",
    "tot_enq": "Total credit enquiries",
    "PL_enq": "Personal loan enquiries",
    "CC_enq": "Credit card enquiries",
    "time_since_recent_enq": "Time since most recent credit enquiry",
    "time_since_recent_payment": "Time since most recent payment",
    "Age_Oldest_TL": "Age of oldest credit account",
    "Age_Newest_TL": "Age of newest credit account",
    "pct_PL_enq_L6m_of_L12m": "Share of last-12-month personal-loan enquiries made in the last 6 months",
    "pct_CC_enq_L6m_of_L12m": "Share of last-12-month credit-card enquiries made in the last 6 months",
    "pct_tl_open_L6M": "Share of accounts opened in the last 6 months",
    "pct_tl_closed_L6M": "Share of accounts closed in the last 6 months",
    "pct_tl_open_L12M": "Share of accounts opened in the last 12 months",
    "pct_tl_closed_L12M": "Share of accounts closed in the last 12 months",
    "pct_active_tl": "Share of accounts currently active",
    "pct_closed_tl": "Share of accounts closed",
    "pct_of_active_TLs_ever": "Share of all accounts ever active",
    "pct_opened_TLs_L6m_of_L12m": "Share of last-12-month account openings made in the last 6 months",
    "num_std_6mts": "On-time payments in the last 6 months",
    "num_deliq_6mts": "Times delinquent in the last 6 months",
    "num_deliq_12mts": "Times delinquent in the last 12 months",
    "num_deliq_6_12mts": "Times delinquent 6-12 months ago",
    "Total_TL": "Total credit accounts",
    "pct_PL_enq_L6m_of_ever": "Share of personal-loan enquiries made in the last 6 months",
    "pct_CC_enq_L6m_of_ever": "Share of credit-card enquiries made in the last 6 months",
    "pct_currentBal_all_TL": "Current balance as a share of all accounts",
    "max_unsec_exposure_inPct": "Maximum unsecured exposure",
    "last_prod_enq2": "Most recent product enquired for",
    "first_prod_enq2": "First product enquired for",
    "num_std": "Number of on-time (standard) payments",
    "num_std_12mts": "On-time payments in the last 12 months",
    "num_sub": "Number of sub-standard payments",
    "num_dbt": "Number of doubtful payments",
    "num_lss": "Number of loss payments",
    "HL_Flag": "Has a housing loan",
    "GL_Flag": "Has a gold loan",
    "CC_Flag": "Has a credit card",
    "PL_Flag": "Has a personal loan",
}

PRODUCT_NAMES = {
    "PL": "personal loan",
    "CC": "credit card",
    "AL": "auto loan",
    "HL": "housing loan",
    "ConsumerLoan": "consumer loan",
    "others": "other product",
}

EDUCATION_NAMES = {1: "school (SSC) / other", 2: "higher secondary (12th)", 3: "graduate", 4: "post-graduate"}


def feature_kind(name: str) -> str:
    n = name.lower()
    if name.endswith("_Flag") and name != "Approved_Flag":
        return "flag"
    if n.startswith("pct") or "utilization" in n or n.endswith("inpct"):
        return "percent"
    if name == "NETMONTHLYINCOME":
        return "currency"
    if name == "EDUCATION":
        return "education"
    return "number"


def build_catalog(features: list[str], dictionary: dict[str, str]) -> dict[str, dict[str, str]]:
    catalog = {}
    for f in features:
        label = LABEL_OVERRIDES.get(f) or dictionary.get(f) or f.replace("_", " ")
        catalog[f] = {"label": label, "description": dictionary.get(f, label), "kind": feature_kind(f)}
    return catalog


def format_value(value, kind: str) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "not available"
    if isinstance(value, str):
        return PRODUCT_NAMES.get(value, value)
    if kind == "percent":
        v = float(value)
        return f"{v * 100:.0f}%" if abs(v) <= 1.5 else f"{v:.0f}%"
    if kind == "currency":
        return f"₹{float(value):,.0f}"
    if kind == "flag":
        return "yes" if float(value) >= 0.5 else "no"
    if kind == "education":
        return EDUCATION_NAMES.get(int(round(float(value))), str(value))
    v = float(value)
    return f"{v:,.0f}" if v.is_integer() else f"{v:,.2f}"
