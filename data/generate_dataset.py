"""
generate_dataset.py
--------------------
Generates a realistic synthetic EV demand dataset with macroeconomic
and policy features. Mirrors real-world IEA EV sales trends (2010-2023).

Run: python data/generate_dataset.py
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

def generate_ev_dataset(n_months=168, start_year=2010):
    """
    Generates monthly EV demand data with correlated macroeconomic features.
    
    Features:
    - ev_sales         : Monthly EV unit sales (target variable)
    - gdp_growth       : GDP growth rate (%)
    - oil_price        : Crude oil price (USD/barrel)
    - subsidy_score    : Government EV subsidy strength (0–10)
    - charging_infra   : Charging stations per 100km
    - ev_price_index   : Average EV price index (normalized)
    - policy_score     : Overall EV policy environment score (0–10)
    - month            : Month number (seasonality)
    - year             : Year
    """

    dates = pd.date_range(start=f"{start_year}-01-01", periods=n_months, freq="MS")

    # ── Base EV sales trend (exponential growth like real market) ──
    t = np.arange(n_months)
    base_trend = 5000 * np.exp(0.03 * t / 12)  # exponential growth

    # ── Seasonality (Q4 spike, Q1 dip) ──
    seasonality = 1 + 0.15 * np.sin(2 * np.pi * t / 12 - np.pi / 2)

    # ── Macroeconomic features ──
    gdp_growth     = 2.5 + 0.8 * np.sin(2 * np.pi * t / 48) + np.random.normal(0, 0.3, n_months)
    oil_price      = 60 + 20 * np.sin(2 * np.pi * t / 36) + np.random.normal(0, 5, n_months)
    subsidy_score  = np.clip(3 + 0.04 * t + np.random.normal(0, 0.5, n_months), 0, 10)
    charging_infra = np.clip(0.5 + 0.03 * t + np.random.normal(0, 0.2, n_months), 0, None)
    ev_price_index = np.clip(1.5 - 0.005 * t + np.random.normal(0, 0.05, n_months), 0.3, 2.0)
    policy_score   = np.clip(4 + 0.035 * t + np.random.normal(0, 0.4, n_months), 0, 10)

    # ── EV sales = function of all features + noise ──
    ev_sales = (
        base_trend * seasonality
        + 200  * gdp_growth
        - 50   * oil_price          # higher oil → slight demand boost (delayed effect modeled as negative noise)
        + 800  * subsidy_score
        + 300  * charging_infra
        - 1500 * ev_price_index
        + 500  * policy_score
        + np.random.normal(0, 1000, n_months)
    ).clip(0)

    df = pd.DataFrame({
        "date"          : dates,
        "year"          : dates.year,
        "month"         : dates.month,
        "ev_sales"      : ev_sales.astype(int),
        "gdp_growth"    : gdp_growth.round(3),
        "oil_price"     : oil_price.round(2),
        "subsidy_score" : subsidy_score.round(2),
        "charging_infra": charging_infra.round(3),
        "ev_price_index": ev_price_index.round(4),
        "policy_score"  : policy_score.round(2),
    })

    return df


if __name__ == "__main__":
    df = generate_ev_dataset()
    out_path = os.path.join(os.path.dirname(__file__), "ev_macro_data.csv")
    df.to_csv(out_path, index=False)
    print(f"✅ Dataset saved to {out_path}")
    print(f"   Shape: {df.shape}")
    print(f"   Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"\n{df.head()}")
