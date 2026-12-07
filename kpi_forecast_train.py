import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.multioutput import MultiOutputRegressor

TARGET_KPIS = [
    "neft_success_rate",
    "imps_success_rate",
    "rtgs_success_rate",
    "auth_success_rate",
    "application_error_rate",
    "avg_transaction_processing_time_ms",
    "cpu_utilization",
]

FORECAST_HORIZON = 5
LAGS = [1, 2, 3, 5, 10, 15]
ROLLING_WINDOWS = [5, 15]


def build_minute_grid(
    infra_path: Path, logs_path: Path, clustered_logs_path: Path
) -> pd.DataFrame:
    """Align infrastructure metrics and log/cluster counts onto a uniform 1-minute grid."""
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
    grid = infra_df.reindex(full_index).ffill()
    grid.index.name = "timestamp_min"

    active_logs_path = (
        clustered_logs_path if clustered_logs_path.exists() else logs_path
    )
    if active_logs_path.exists():
        logs_df = pd.read_csv(active_logs_path)
        logs_df["timestamp_min"] = pd.to_datetime(logs_df["timestamp_min"])

        sev_col = "severity" if "severity" in logs_df.columns else "log_level"
        sev_counts = (
            logs_df.groupby(["timestamp_min", sev_col])
            .size()
            .unstack(fill_value=0)
            .add_prefix("log_sev_")
        )
        grid = grid.join(sev_counts, how="left")
        sev_cols = [c for c in grid.columns if c.startswith("log_sev_")]
        grid[sev_cols] = grid[sev_cols].fillna(0)

        if "cluster" in logs_df.columns:
            cluster_counts = (
                logs_df.groupby(["timestamp_min", "cluster"])
                .size()
                .unstack(fill_value=0)
                .add_prefix("nlp_cluster_")
            )
            grid = grid.join(cluster_counts, how="left")
            cluster_cols = [
                c for c in grid.columns if c.startswith("nlp_cluster_")
            ]
            grid[cluster_cols] = grid[cluster_cols].fillna(0)

    grid = grid.dropna(subset=[c for c in TARGET_KPIS if c in grid.columns])
    return grid


def create_lag_features(
    df: pd.DataFrame, target_cols: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Create past-only lag, rolling mean/std, delta, and cyclical time features."""
    feat_dict = {}

    feat_dict["hour"] = df.index.hour
    feat_dict["minute"] = df.index.minute
    feat_dict["dayofweek"] = df.index.dayofweek
    feat_dict["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24.0)
    feat_dict["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24.0)

    base_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    for col in base_cols:
        feat_dict[f"{col}_t0"] = df[col]

        for lag in LAGS:
            feat_dict[f"{col}_lag_{lag}"] = df[col].shift(lag)

        feat_dict[f"{col}_diff_1"] = df[col] - df[col].shift(1)
        feat_dict[f"{col}_diff_5"] = df[col] - df[col].shift(5)

        for win in ROLLING_WINDOWS:
            feat_dict[f"{col}_roll_mean_{win}"] = (
                df[col].rolling(window=win, min_periods=1).mean()
            )
            feat_dict[f"{col}_roll_std_{win}"] = (
                df[col].rolling(window=win, min_periods=1).std().fillna(0)
            )

    X = pd.DataFrame(feat_dict, index=df.index)
    return X, X.columns.tolist()


def create_multi_horizon_targets(
    df: pd.DataFrame, target_cols: list[str], horizon: int
) -> tuple[pd.DataFrame, list[str]]:
    """Build target matrix for steps t+1 through t+H for every target KPI."""
    target_dict = {}
    for col in target_cols:
        for step in range(1, horizon + 1):
            target_dict[f"{col}_h{step}"] = df[col].shift(-step)

    Y = pd.DataFrame(target_dict, index=df.index)
    return Y, Y.columns.tolist()


def main() -> None:
    project_root = Path(__file__).resolve().parent
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    infra_path = processed_dir / "processed_infra.csv"
    logs_path = processed_dir / "processed_logs.csv"
    clustered_logs_path = processed_dir / "clustered_logs.csv"

    if not infra_path.exists():
        raise FileNotFoundError(
            f"Missing {infra_path}. Run 'py data_preprocessing.py' first."
        )

    print("1. Building uniform 1-minute KPI + log feature grid...")
    grid = build_minute_grid(infra_path, logs_path, clustered_logs_path)

    available_targets = [c for c in TARGET_KPIS if c in grid.columns]
    missing_targets = [c for c in TARGET_KPIS if c not in grid.columns]
    if missing_targets:
        print(f"Warning: Missing expected KPI columns: {missing_targets}")

    print(
        f"   Grid shape: {grid.shape} | Range: {grid.index.min()} -> {grid.index.max()}"
    )

    print("2. Engineering lag and rolling window features...")
    X_all, feature_cols = create_lag_features(grid, available_targets)
    Y_all, target_col_names = create_multi_horizon_targets(
        grid, available_targets, FORECAST_HORIZON
    )

    live_inference_buffer = X_all.tail(30).dropna()

    valid_mask = X_all.notna().all(axis=1) & Y_all.notna().all(axis=1)
    X = X_all.loc[valid_mask]
    Y = Y_all.loc[valid_mask]

    if len(X) < 50:
        raise ValueError(
            f"Not enough complete rows ({len(X)}) after creating {max(LAGS)}-step lags and H={FORECAST_HORIZON} targets."
        )

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    Y_train, Y_test = Y.iloc[:split_idx], Y.iloc[split_idx:]

    print(
        f"3. Training Lag-Feature Gradient Boosting (H={FORECAST_HORIZON})..."
    )
    print(f"   Train rows: {len(X_train)} | Test rows: {len(X_test)}")

    base_gbr = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=42,
    )
    forecaster = MultiOutputRegressor(base_gbr, n_jobs=-1)
    forecaster.fit(X_train, Y_train)

    Y_pred = pd.DataFrame(
        forecaster.predict(X_test), index=Y_test.index, columns=target_col_names
    )

    print("\n--- Test Set Evaluation (Averaged Across H=1..5) ---")
    metrics_summary = {}
    for kpi in available_targets:
        kpi_h_cols = [f"{kpi}_h{step}" for step in range(1, FORECAST_HORIZON + 1)]
        mae = mean_absolute_error(Y_test[kpi_h_cols], Y_pred[kpi_h_cols])
        rmse = root_mean_squared_error(Y_test[kpi_h_cols], Y_pred[kpi_h_cols])
        h5_mae = mean_absolute_error(
            Y_test[f"{kpi}_h{FORECAST_HORIZON}"],
            Y_pred[f"{kpi}_h{FORECAST_HORIZON}"],
        )
        metrics_summary[kpi] = {
            "avg_mae_h1_h5": round(float(mae), 4),
            "avg_rmse_h1_h5": round(float(rmse), 4),
            "h5_mae": round(float(h5_mae), 4),
        }
        print(
            f"  {kpi:<36} | MAE (H1-5): {mae:7.4f} | RMSE (H1-5): {rmse:7.4f} | MAE (t+5): {h5_mae:7.4f}"
        )

    model_bundle = {
        "model": forecaster,
        "target_kpis": available_targets,
        "target_columns": target_col_names,
        "feature_columns": feature_cols,
        "horizon": FORECAST_HORIZON,
        "lags": LAGS,
        "rolling_windows": ROLLING_WINDOWS,
        "metrics": metrics_summary,
        "latest_feature_buffer": live_inference_buffer,
    }

    bundle_path = models_dir / "kpi_forecaster.joblib"
    joblib.dump(model_bundle, bundle_path)

    metadata_path = models_dir / "kpi_forecaster_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "target_kpis": available_targets,
                "horizon": FORECAST_HORIZON,
                "num_features": len(feature_cols),
                "train_range": [
                    str(X_train.index.min()),
                    str(X_train.index.max()),
                ],
                "test_range": [
                    str(X_test.index.min()),
                    str(X_test.index.max()),
                ],
                "metrics": metrics_summary,
            },
            f,
            indent=2,
        )

    print("\nSaved LangChain-ready forecasting artifacts:")
    print(f"  Model bundle -> {bundle_path}")
    print(f"  Metadata     -> {metadata_path}")


if __name__ == "__main__":
    main()
