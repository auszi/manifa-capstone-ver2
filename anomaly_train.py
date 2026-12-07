import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Expected numerical infrastructure features (script dynamically uses all available numeric columns)
EXCLUDED_COLS = {
    "timestamp",
    "timestamp_min",
    "criticality",
    "status",
    "label",
    "is_anomaly",
}

CONTAMINATION = 0.05  # Expected proportion of anomalies (~5%)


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

    print("1. Loading processed infrastructure telemetry...")
    infra_df = pd.read_csv(infra_path)

    if "timestamp_min" in infra_df.columns:
        infra_df["timestamp_min"] = pd.to_datetime(infra_df["timestamp_min"])
        infra_df = infra_df.sort_values("timestamp_min").reset_index(drop=True)

    # Select strictly numerical columns as our 2D feature array
    numeric_cols = [
        col
        for col in infra_df.select_dtypes(include=[np.number]).columns
        if col not in EXCLUDED_COLS
    ]

    if not numeric_cols:
        raise ValueError(
            "No numerical feature columns found in processed_infra.csv."
        )

    print(
        f"   Selected {len(numeric_cols)} numerical features: {numeric_cols}"
    )

    # 2. Chronological 80/20 Train/Test Split (zero data leakage)
    split_idx = int(len(infra_df) * 0.8)
    train_df = infra_df.iloc[:split_idx].copy()
    test_df = infra_df.iloc[split_idx:].copy()

    # Convert to 2D numerical arrays
    X_train_raw = train_df[numeric_cols].to_numpy(dtype=np.float64)
    X_test_raw = test_df[numeric_cols].to_numpy(dtype=np.float64)

    # 3. Fit Imputer & StandardScaler strictly on Training 2D Array
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_2d = scaler.fit_transform(imputer.fit_transform(X_train_raw))
    X_test_2d = scaler.transform(imputer.transform(X_test_raw))

    print(
        f"2. Training Isolation Forest on 2D numerical array {X_train_2d.shape}..."
    )
    iso_forest = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination=CONTAMINATION,
        max_features=1.0,
        random_state=42,
        n_jobs=-1,
    )
    iso_forest.fit(X_train_2d)

    # 4. Evaluate on Chronological Hold-Out Test Set
    # predict(): -1 = anomaly, 1 = normal | decision_function(): lower/negative = more anomalous
    train_preds = iso_forest.predict(X_train_2d)
    test_preds = iso_forest.predict(X_test_2d)
    test_scores = iso_forest.decision_function(X_test_2d)

    train_anom_rate = float((train_preds == -1).mean() * 100)
    test_anom_rate = float((test_preds == -1).mean() * 100)

    print("\n--- Isolation Forest Evaluation ---")
    print(f"  Train rows: {len(X_train_2d)} | Flagged anomalies: {train_anom_rate:.2f}%")
    print(f"  Test rows:  {len(X_test_2d)} | Flagged anomalies: {test_anom_rate:.2f}%")
    print(
        f"  Test anomaly score range: min={test_scores.min():.4f}, median={np.median(test_scores):.4f}, max={test_scores.max():.4f}"
    )

    # Inspect top 3 most anomalous test timestamps (if timestamps exist)
    most_anomalous_idx = np.argsort(test_scores)[:3]
    print("\n  Top 3 Most Anomalous Test Observations:")
    for rank, idx in enumerate(most_anomalous_idx, start=1):
        ts_label = (
            str(test_df["timestamp_min"].iloc[idx])
            if "timestamp_min" in test_df.columns
            else f"row_{idx}"
        )
        print(f"    {rank}. {ts_label} | score={test_scores[idx]:.4f}")

    # Save scored test predictions to data/processed/ for inspection
    test_scored = test_df.copy()
    test_scored["anomaly_flag"] = (test_preds == -1).astype(int)
    test_scored["anomaly_score"] = test_scores
    scored_csv_path = processed_dir / "infra_anomalies_test.csv"
    test_scored.to_csv(scored_csv_path, index=False)

    # 5. Save LangChain-Ready Anomaly Detector Bundle
    # Store training feature means/stds so downstream tools can compute per-feature z-scores
    feature_baseline = {
        col: {
            "mean": round(float(mean), 4),
            "std": round(float(std), 4),
        }
        for col, mean, std in zip(numeric_cols, scaler.mean_, scaler.scale_)
    }

    latest_buffer = infra_df.tail(30).copy()

    bundle = {
        "model": iso_forest,
        "imputer": imputer,
        "scaler": scaler,
        "feature_columns": numeric_cols,
        "contamination": CONTAMINATION,
        "feature_baseline": feature_baseline,
        "latest_buffer": latest_buffer,
    }

    bundle_path = models_dir / "anomaly_detector.joblib"
    joblib.dump(bundle, bundle_path)

    metadata_path = models_dir / "anomaly_detector_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_type": "IsolationForest",
                "feature_columns": numeric_cols,
                "num_features": len(numeric_cols),
                "contamination": CONTAMINATION,
                "train_rows": len(X_train_2d),
                "test_rows": len(X_test_2d),
                "test_anomaly_rate_pct": round(test_anom_rate, 2),
                "feature_baseline": feature_baseline,
            },
            f,
            indent=2,
        )

    print("\nSaved anomaly detection artifacts:")
    print(f"  Model bundle -> {bundle_path}")
    print(f"  Metadata     -> {metadata_path}")
    print(f"  Test scores  -> {scored_csv_path}")


if __name__ == "__main__":
    main()
