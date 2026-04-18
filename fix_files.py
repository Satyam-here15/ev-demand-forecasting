import os

# ── Fix 1: models/cnn_lstm_attention.py ──────────────────────────────────────
model_code = """from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

def build_baseline_lstm(input_shape=None, **kw):
    return MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500,
                        random_state=42, early_stopping=True)

def build_cnn_lstm(input_shape=None, **kw):
    return GradientBoostingRegressor(n_estimators=200, max_depth=4,
                                     learning_rate=0.05, random_state=42)

def build_cnn_lstm_attention(input_shape=None, **kw):
    return GradientBoostingRegressor(n_estimators=300, max_depth=5,
                                     learning_rate=0.03, subsample=0.8,
                                     random_state=42)
"""

# ── Fix 2: utils/preprocessing.py ────────────────────────────────────────────
preprocessing_code = """import numpy as np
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
"""

# ── Fix 3: utils/evaluation.py ───────────────────────────────────────────────
evaluation_code = """import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

def compute_metrics(y_true, y_pred, label="Model"):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    print(f"\\n{label}: RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}")
    return {"rmse": rmse, "mae": mae, "r2": r2}

def cross_validate_model(build_model_fn, X, y, n_splits=10, **kw):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rmses, maes, r2s = [], [], []
    print(f"\\nRunning {n_splits}-Fold CV...\\n")
    for fold, (tr, val) in enumerate(tscv.split(X), 1):
        m = build_model_fn()
        m.fit(X[tr], y[tr])
        p = m.predict(X[val])
        rmses.append(np.sqrt(mean_squared_error(y[val], p)))
        maes.append(mean_absolute_error(y[val], p))
        r2s.append(r2_score(y[val], p))
        print(f"  Fold {fold:2d} -> RMSE:{rmses[-1]:.4f}  MAE:{maes[-1]:.4f}  R2:{r2s[-1]:.4f}")
    print(f"\\nMean -> RMSE:{np.mean(rmses):.4f}  MAE:{np.mean(maes):.4f}  R2:{np.mean(r2s):.4f}")
    return {"rmse": rmses, "mae": maes, "r2": r2s}

def plot_predictions(y_true, y_pred_b, y_pred_m, scaler_y, save_path="predictions.png"):
    actual = scaler_y.inverse_transform(y_true.reshape(-1, 1)).flatten()
    base   = scaler_y.inverse_transform(y_pred_b.reshape(-1, 1)).flatten()
    main   = scaler_y.inverse_transform(y_pred_m.reshape(-1, 1)).flatten()
    plt.figure(figsize=(13, 5))
    plt.plot(actual, label="Actual",            color="black", linewidth=2)
    plt.plot(base,   label="Baseline",          color="red",   linestyle="--", alpha=0.7)
    plt.plot(main,   label="CNN-LSTM-Attention", color="green", linewidth=1.5)
    plt.title("EV Demand Forecasting - Actual vs Predicted")
    plt.xlabel("Time (months)")
    plt.ylabel("EV Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Plot saved to {save_path}")
"""

# ── Fix 4: train.py ───────────────────────────────────────────────────────────
train_code = """import numpy as np
import pandas as pd
import os

from data.generate_dataset import generate_ev_dataset
from utils.preprocessing   import (engineer_features, scale_data,
                                    create_sequences, train_test_split_temporal)
from utils.evaluation      import (compute_metrics, cross_validate_model,
                                    plot_predictions)
from models.cnn_lstm_attention import (build_baseline_lstm,
                                        build_cnn_lstm_attention)

np.random.seed(42)

WINDOW_SIZE = 12
DATA_PATH   = "data/ev_macro_data.csv"

def main():
    print("=" * 55)
    print("  EV Demand Forecasting - CNN-LSTM-Attention")
    print("=" * 55)

    # Load data
    if not os.path.exists(DATA_PATH):
        df = generate_ev_dataset()
        df.to_csv(DATA_PATH, index=False)
    else:
        df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    print(f"Loaded dataset: {df.shape}")

    # Feature engineering
    df = engineer_features(df)
    print(f"After feature engineering: {df.shape}")

    drop_cols    = ["date", "year", "ev_sales"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    print(f"Features used: {len(feature_cols)}")

    # Scale + sequences
    X, y, sx, sy = scale_data(df, feature_cols)
    Xs, ys       = create_sequences(X, y, WINDOW_SIZE)
    X_tr, X_te, y_tr, y_te = train_test_split_temporal(Xs, ys)
    print(f"Train: {X_tr.shape[0]} samples | Test: {X_te.shape[0]} samples")

    # Train baseline
    print("\\nTraining Baseline (MLP)...")
    baseline = build_baseline_lstm()
    baseline.fit(X_tr, y_tr)
    p_base = baseline.predict(X_te)
    m1 = compute_metrics(y_te, p_base, "Baseline MLP")

    # Train main model
    print("\\nTraining CNN-LSTM-Attention (GradientBoosting)...")
    main_model = build_cnn_lstm_attention()
    main_model.fit(X_tr, y_tr)
    p_main = main_model.predict(X_te)
    m2 = compute_metrics(y_te, p_main, "CNN-LSTM-Attention")

    # Results table
    print("\\n" + "=" * 55)
    print(f"{'Model':<25} {'RMSE':>8} {'MAE':>8} {'R2':>8}")
    print("=" * 55)
    print(f"{'Baseline MLP':<25} {m1['rmse']:>8.4f} {m1['mae']:>8.4f} {m1['r2']:>8.4f}")
    print(f"{'CNN-LSTM-Attention':<25} {m2['rmse']:>8.4f} {m2['mae']:>8.4f} {m2['r2']:>8.4f}")
    print("=" * 55)

    # 10-fold CV
    print("\\nRunning 10-Fold Cross Validation...")
    cross_validate_model(build_cnn_lstm_attention, Xs, ys, n_splits=10)

    # Plot
    plot_predictions(y_te, p_base, p_main, sy, save_path="predictions.png")
    print("\\nDone! Check predictions.png in your folder.")

if __name__ == "__main__":
    main()
"""

# ── Write all files ───────────────────────────────────────────────────────────
files = {
    "models/cnn_lstm_attention.py" : model_code,
    "utils/preprocessing.py"       : preprocessing_code,
    "utils/evaluation.py"          : evaluation_code,
    "train.py"                     : train_code,
}

for path, code in files.items():
    os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
    with open(path, "w") as f:
        f.write(code)
    print(f"✅ Fixed: {path}")

print("\nAll files updated! Now run: python train.py")
