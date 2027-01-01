"""Generate a small synthetic churn dataset so the whole pipeline can be smoke-tested
before plugging in your real dataset.

    python scripts/generate_sample_data.py --rows 20000 --out /data/raw/sample_churn.csv
"""
import argparse
import os

import numpy as np
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=20000)
    p.add_argument("--out", default=os.path.join(os.getenv("DATA_DIR", "/data/raw"), "sample_churn.csv"))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    n = a.rows
    contract = rng.choice(["month_to_month", "one_year", "two_year"], n, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["dsl", "fiber", "none"], n, p=[0.35, 0.45, 0.20])
    payment = rng.choice(["card", "bank_transfer", "e_wallet", "cash"], n)
    age = rng.integers(18, 80, n)
    tenure = rng.integers(0, 72, n)
    charges = np.round(rng.uniform(20, 120, n), 2)
    calls = rng.poisson(1.5, n)

    logit = (-1.0 + 1.2 * (contract == "month_to_month") - 0.8 * (contract == "two_year")
             + 0.6 * (internet == "fiber") + 0.025 * (charges - 70) - 0.04 * tenure
             + 0.45 * calls - 0.01 * (age - 45))
    churn = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)

    df = pd.DataFrame({
        "id": np.arange(1, n + 1),
        "age": age,
        "tenure_months": tenure,
        "monthly_charges": charges,
        "support_calls": calls,
        "contract_type": contract,
        "internet_service": internet,
        "payment_method": payment,
        "churn": churn,
    })
    # a few missing values to exercise the Imputer
    df.loc[rng.uniform(size=n) < 0.02, "monthly_charges"] = np.nan

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} rows -> {a.out} (churn rate {churn.mean():.2%})")


if __name__ == "__main__":
    main()
