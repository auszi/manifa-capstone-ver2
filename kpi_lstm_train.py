import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

np.random.seed(42)
tf.random.set_seed(42)

FEATURE_COLS = [
    "cpu_utilization",
    "memory_usage",
    "db_connection_pool_usage",
    "network_throughput_mbps",
    "application_error_rate",
    "neft_success_rate",
    "imps_success_rate",
    "rtgs_success_rate",
    "avg_transaction_processing_time_ms",
    "auth_success_rate",
    "transaction_volume_per_hour",
    "service_uptime",
]

TARGET_KPIS = [
    "neft_success_rate",
    "imps_success_rate",
    "rtgs_success_rate",
    "auth_success_rate",
    "application_error_rate",
    "avg_transaction_processing_time_ms",
    "cpu_utilization",
]

LOOKBACK = 15  # 15-minute sequence window -> 3D shape (samples, 15, 12)
HORIZON = 5    # Forecast t+1 through t+5 -> output shape (samples, 5, 7)


def create_sequences_3d(
    X_2d: np.ndarray,
    Y_2d: np.ndarray,
    timestamps: pd.Series,
    lookback: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build 3D input sequences (samples, lookback, features) and 3D targets (samples, horizon, targets)."""
    X_seq, Y_seq, anchor_ts = [], [], []
    total_len = len(X_2d)

    for i in range(lookback - 1, total_len - horizon):
        X_seq.append(X_2d[i - lookback + 1 : i + 1])
        Y_seq.append(Y_2d[i + 1 : i + horizon + 1])
        anchor_ts.append(str(timestamps.iloc[i]))

    return (
        np.asarray(X_seq, dtype=np.float32),
        np.asarray(Y_seq, dtype=np.float32),
        anchor_ts,
    )


def build_lstm_model(
    lookback: int, num_features: int, horizon: int, num_targets: int
) -> keras.Model:
    """Build a multi-step Keras LSTM forecasting model taking a 3D numerical array."""
    model = keras.Sequential(
        [
            layers.Input(shape=(lookback, num_features)),
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(32, return_sequences=False),
            layers.Dropout(0.2),
            layers.Dense(horizon * num_targets),
            layers.Reshape((horizon, num_targets)),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="huber",
        metrics=["mae"],
    )
    return model


def main() -> None:
    project_root = Path(__file__).resolve().parent
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    infra_path = processed_dir / "processed_infra.csv"
    if not infra_path.exists():
        raise FileNotFoundError(
            f"Missing {infra_path}. Run 'py data_preprocessing.py' first."
        )

    print("1. Loading processed infrastructure telemetry for 3D LSTM sequences...")
    infra_df = pd.read_csv(infra_path)
    infra_df["timestamp_min"] = pd.to_datetime(infra_df["timestamp_min"])
    infra_df = (
        infra_df.sort_values("timestamp_min")
        .groupby("timestamp_min")
        .mean(numeric_only=True)
    )

    full_index = pd.date_range(
        start=infra_df.index.min(), end=infra_df.index.max(), freq="1min"
    )
    grid = infra_df.reindex(full_index).ffill().dropna().reset_index()
    grid = grid.rename(columns={"index": "timestamp_min"})

    available_features = [c for c in FEATURE_COLS if c in grid.columns]
    available_targets = [c for c in TARGET_KPIS if c in grid.columns]

    split_idx = int(len(grid) * 0.8)
    train_df = grid.iloc[:split_idx].copy()
    test_df = grid.iloc[split_idx:].copy()

    x_imputer = SimpleImputer(strategy="median")
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_train_2d = x_scaler.fit_transform(
        x_imputer.fit_transform(train_df[available_features])
    )
    X_test_2d = x_scaler.transform(
        x_imputer.transform(test_df[available_features])
    )

    Y_train_2d = y_scaler.fit_transform(train_df[available_targets].to_numpy())
    Y_test_2d = y_scaler.transform(test_df[available_targets].to_numpy())

    X_train_3d, Y_train_3d, _ = create_sequences_3d(
        X_train_2d, Y_train_2d, train_df["timestamp_min"], LOOKBACK, HORIZON
    )
    X_test_3d, Y_test_3d, _ = create_sequences_3d(
        X_test_2d, Y_test_2d, test_df["timestamp_min"], LOOKBACK, HORIZON
    )

    print(
        f"2. Built 3D arrays -> X_train: {X_train_3d.shape} | X_test: {X_test_3d.shape}"
    )

    model = build_lstm_model(
        lookback=LOOKBACK,
        num_features=len(available_features),
        horizon=HORIZON,
        num_targets=len(available_targets),
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )

    print(f"3. Training Keras LSTM forecaster (Lookback={LOOKBACK}m, Horizon={HORIZON}m)...")
    model.fit(
        X_train_3d,
        Y_train_3d,
        validation_split=0.15,
        epochs=50,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1,
    )

    Y_pred_scaled = model.predict(X_test_3d, verbose=0)

    n_test, h_steps, n_targets = Y_pred_scaled.shape
    Y_pred_real = y_scaler.inverse_transform(
        Y_pred_scaled.reshape(-1, n_targets)
    ).reshape(n_test, h_steps, n_targets)

    Y_test_real = y_scaler.inverse_transform(
        Y_test_3d.reshape(-1, n_targets)
    ).reshape(n_test, h_steps, n_targets)

    print("\n--- Keras LSTM Test Evaluation (Real KPI Units, H=1..5) ---")
    metrics_summary = {}
    for idx, kpi in enumerate(available_targets):
        y_true_kpi = Y_test_real[:, :, idx]
        y_hat_kpi = Y_pred_real[:, :, idx]

        mae = mean_absolute_error(y_true_kpi, y_hat_kpi)
        rmse = root_mean_squared_error(y_true_kpi, y_hat_kpi)
        h5_mae = mean_absolute_error(y_true_kpi[:, -1], y_hat_kpi[:, -1])

        metrics_summary[kpi] = {
            "avg_mae_h1_h5": round(float(mae), 4),
            "avg_rmse_h1_h5": round(float(rmse), 4),
            "h5_mae": round(float(h5_mae), 4),
        }
        print(
            f"  {kpi:<36} | MAE (H1-5): {mae:7.4f} | RMSE (H1-5): {rmse:7.4f} | MAE (t+5): {h5_mae:7.4f}"
        )

    keras_path = models_dir / "kpi_lstm.keras"
    model.save(keras_path)

    latest_scaled_window = X_test_2d[-30:].astype(np.float32)
    latest_raw_window = test_df.tail(30).copy()

    prep_bundle = {
        "x_imputer": x_imputer,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "feature_columns": available_features,
        "target_kpis": available_targets,
        "lookback": LOOKBACK,
        "horizon": HORIZON,
        "metrics": metrics_summary,
        "latest_scaled_window": latest_scaled_window,
        "latest_raw_window": latest_raw_window,
    }
    prep_path = models_dir / "kpi_lstm_preprocessor.joblib"
    joblib.dump(prep_bundle, prep_path)

    meta_path = models_dir / "kpi_lstm_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_type": "KerasLSTM",
                "input_shape": [LOOKBACK, len(available_features)],
                "output_shape": [HORIZON, len(available_targets)],
                "feature_columns": available_features,
                "target_kpis": available_targets,
                "metrics": metrics_summary,
            },
            f,
            indent=2,
        )

    print("\nSaved Keras LSTM forecasting artifacts:")
    print(f"  Keras model  -> {keras_path}")
    print(f"  Preprocessor -> {prep_path}")
    print(f"  Metadata     -> {meta_path}")


if __name__ == "__main__":
    main()
