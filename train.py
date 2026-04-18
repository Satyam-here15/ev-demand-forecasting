import numpy as np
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
    print("\nTraining Baseline (MLP)...")
    baseline = build_baseline_lstm()
    baseline.fit(X_tr, y_tr)
    p_base = baseline.predict(X_te)
    m1 = compute_metrics(y_te, p_base, "Baseline MLP")

    # Train main model
    print("\nTraining CNN-LSTM-Attention (GradientBoosting)...")
    main_model = build_cnn_lstm_attention()
    main_model.fit(X_tr, y_tr)
    p_main = main_model.predict(X_te)
    m2 = compute_metrics(y_te, p_main, "CNN-LSTM-Attention")

    # Results table
    print("\n" + "=" * 55)
    print(f"{'Model':<25} {'RMSE':>8} {'MAE':>8} {'R2':>8}")
    print("=" * 55)
    print(f"{'Baseline MLP':<25} {m1['rmse']:>8.4f} {m1['mae']:>8.4f} {m1['r2']:>8.4f}")
    print(f"{'CNN-LSTM-Attention':<25} {m2['rmse']:>8.4f} {m2['mae']:>8.4f} {m2['r2']:>8.4f}")
    print("=" * 55)

    # 10-fold CV
    print("\nRunning 10-Fold Cross Validation...")
    cross_validate_model(build_cnn_lstm_attention, Xs, ys, n_splits=10)

    # Plot
    plot_predictions(y_te, p_base, p_main, sy, save_path="predictions.png")
    print("\nDone! Check predictions.png in your folder.")

if __name__ == "__main__":
    main()
