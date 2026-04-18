import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

def compute_metrics(y_true, y_pred, label="Model"):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    print(f"\n{label}: RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}")
    return {"rmse": rmse, "mae": mae, "r2": r2}

def cross_validate_model(build_model_fn, X, y, n_splits=10, **kw):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rmses, maes, r2s = [], [], []
    print(f"\nRunning {n_splits}-Fold CV...\n")
    for fold, (tr, val) in enumerate(tscv.split(X), 1):
        m = build_model_fn()
        m.fit(X[tr], y[tr])
        p = m.predict(X[val])
        rmses.append(np.sqrt(mean_squared_error(y[val], p)))
        maes.append(mean_absolute_error(y[val], p))
        r2s.append(r2_score(y[val], p))
        print(f"  Fold {fold:2d} -> RMSE:{rmses[-1]:.4f}  MAE:{maes[-1]:.4f}  R2:{r2s[-1]:.4f}")
    print(f"\nMean -> RMSE:{np.mean(rmses):.4f}  MAE:{np.mean(maes):.4f}  R2:{np.mean(r2s):.4f}")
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
