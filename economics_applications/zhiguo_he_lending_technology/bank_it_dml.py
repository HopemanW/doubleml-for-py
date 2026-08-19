"""Bank information technology and loan pricing with DoubleML.

Inspired by Zhiguo He's work on information span, specialized lending,
technology-driven intermediation, and open banking. This is a synthetic
methodological extension, not a replication.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import doubleml as dml
from sklearn.ensemble import RandomForestRegressor


def simulate_bank_loan_panel(n: int = 15_000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    bank_size = rng.normal(size=n)
    bank_capital = rng.normal(size=n)
    borrower_risk = rng.normal(size=n)
    borrower_opacity = rng.beta(2, 3, n)
    market_competition = rng.uniform(size=n)
    relationship = rng.beta(2, 2, n)
    digital_market = rng.normal(size=n)

    # "Software IT" is interpreted as technology that makes borrower
    # information easier to standardize/process (hard-information channel).
    software_it = (
        0.55 * bank_size
        + 0.30 * bank_capital
        + 0.35 * digital_market
        - 0.20 * borrower_opacity
        + rng.normal(scale=0.9, size=n)
    )

    # Heterogeneous structural effect; PLR targets an average partial effect.
    theta = -14 - 10 * borrower_opacity + 5 * market_competition

    loan_spread = (
        theta * software_it
        + 45 * borrower_risk
        + 32 * borrower_opacity
        - 16 * bank_capital
        - 12 * relationship
        - 8 * market_competition
        + 5 * bank_size
        + rng.normal(scale=35, size=n)
    )

    return pd.DataFrame(
        {
            "loan_spread": loan_spread,
            "software_it": software_it,
            "bank_size": bank_size,
            "bank_capital": bank_capital,
            "borrower_risk": borrower_risk,
            "borrower_opacity": borrower_opacity,
            "market_competition": market_competition,
            "relationship": relationship,
            "digital_market": digital_market,
            "true_theta": theta,
        }
    )


def run_double_ml(df: pd.DataFrame, seed: int = 7):
    x_cols = [
        "bank_size",
        "bank_capital",
        "borrower_risk",
        "borrower_opacity",
        "market_competition",
        "relationship",
        "digital_market",
    ]
    data = dml.DoubleMLData(
        df,
        y_col="loan_spread",
        d_cols="software_it",
        x_cols=x_cols,
    )

    ml_l = RandomForestRegressor(
        n_estimators=350, min_samples_leaf=20, random_state=seed, n_jobs=-1
    )
    ml_m = RandomForestRegressor(
        n_estimators=350, min_samples_leaf=20, random_state=seed + 1, n_jobs=-1
    )

    model = dml.DoubleMLPLR(data, ml_l=ml_l, ml_m=ml_m, n_folds=5, n_rep=1)
    model.fit()
    return model


if __name__ == "__main__":
    df = simulate_bank_loan_panel()
    model = run_double_ml(df)
    print(model.summary)
    print(f"\nMean structural effect in the DGP: {df['true_theta'].mean():.2f} bps")
    print(
        "Interpretation: the DML coefficient estimates the partial effect of "
        "information-processing technology after flexibly residualizing "
        "high-dimensional borrower, bank, and market confounders."
    )
