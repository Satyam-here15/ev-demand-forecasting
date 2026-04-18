import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def engineer_features(df):
    df = df.copy().sort_values("date").reset_index(drop=True)
    for lag in [1, 2, 3, 6, 12]:
        df[f"ev_sales_lag_{lag}"] = df["ev_sales"].shift(lag)
    df["ev_sales_roll_mean_3"]  = df["ev_sales"].shift(1).rolling(3).mean()
    df["ev_sales_roll_mean_6"]  = df["ev_sales"].shift(1).rolling(6).mean()
    df["ev_sales_roll_std_6"]   = df["ev_sales"].shift(1).rolling(6).std()
    df["policy_infra_interact"] = df["subsidy_score"] * df["charging_infra"]
    df["oil_price_change"]      = df["oil_price"].diff()
    df["gdp_subsidy_interact"]  = df["gdp_growth"] * df["subsidy_score"]
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def scale_data(df, feature_cols, target_col="ev_sales"):
    sx = MinMaxScaler()
    sy = MinMaxScaler()
    X  = sx.fit_transform(df[feature_cols].values)
    y  = sy.fit_transform(df[[target_col]].values).flatten()
    return X, y, sx, sy

def create_sequences(X, y, window_size=12):
    Xs, ys = [], []
    for i in range(window_size, len(X)):
        Xs.append(X[i - window_size:i].flatten())
        ys.append(y[i])
    return np.array(Xs), np.array(ys)

def train_test_split_temporal(Xs, ys, test_ratio=0.2):
    split = int(len(Xs) * (1 - test_ratio))
    return Xs[:split], Xs[split:], ys[:split], ys[split:]
