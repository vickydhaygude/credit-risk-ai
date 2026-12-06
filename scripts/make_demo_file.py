"""Write a demo upload file: a random sample of applicants with both data sources joined.

    python scripts/make_demo_file.py --rows 2500 --output demo_applicants.csv
"""

import argparse

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=2500)
ap.add_argument("--output", default="demo_applicants.csv")
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()

internal = pd.read_excel("data/raw/case_study1.xlsx")
bureau = pd.read_excel("data/raw/case_study2.xlsx").drop(columns=["Approved_Flag", "Credit_Score"])
merged = internal.merge(bureau, on="PROSPECTID").sample(args.rows, random_state=args.seed)
merged.to_csv(args.output, index=False)
print(f"Wrote {len(merged)} applicants to {args.output}")
