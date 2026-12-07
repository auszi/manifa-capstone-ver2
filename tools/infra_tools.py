from pathlib import Path
from typing import Optional
import joblib
from langchain_core.tools import tool
import numpy as np
import pandas as pd
from tensorflow import keras

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# 1. Load Keras LSTM Forecaster (3D Input)
_LSTM_MODEL = keras.models.load_model(MODELS_DIR / "kpi_lstm.keras")
_LSTM_PREP = joblib.load(MODELS_DIR / "kpi_lstm_preprocessor.joblib")

# 2. Load Keras Dense Criticality Classifier (2D Input)
_CRIT_MODEL = keras.models.load_model(MODELS_DIR / "criticality_nn.keras")
_CRIT_PREP = joblib.load(MODELS_DIR / "criticality_preprocessor.joblib")

# 3. Load Isolation Forest Anomaly Detector (2D Input)
_ANOM_BUNDLE = joblib.load(MODELS_DIR / "anomaly_detector.joblib")


@tool
def forecast_kpis_lstm(kpi_name: Optional[str] = None) -> dict:
    """Forecast banking and infrastructure KPIs for the next 5 minutes (t+1m to t+5m)
    using the trained Keras LSTM 3D sequence model. Optionally pass `kpi_name` to filter
    to one KPI (`neft_success_rate`, `imps_success_rate`, `rtgs_success_rate`,
    `auth_success_rate`, `application_error_rate`, `avg_transaction_processing_time_ms`,
    `cpu_utilization`), or leave None to forecast all 7 KPIs.
    """
    lookback = _LSTM_PREP["lookback"]
    horizon = _LSTM_PREP["horizon"]
    target_kpis = _LSTM_PREP["target_kpis"]
    y_scaler = _LSTM_PREP["y_scaler"]
    scaled_win = _LSTM_PREP["latest_scaled_window"]
    raw_win = _LSTM_PREP["latest_raw_window"]

    # Build 3D array: (1, lookback=15, num_features=12)
    X_3d = scaled_win[-lookback:][np.newaxis, :, :]
    pred_scaled = _LSTM_MODEL.predict(X_3d, verbose=0)[0]  # (horizon, targets)
    pred_real = y_scaler.inverse_transform(pred_scaled)

    anchor_ts = str(raw_win["timestamp_min"].iloc[-1])
    forecasts = {}

    for idx, kpi in enumerate(target_kpis):
        if kpi_name and kpi != kpi_name:
            continue
        current_val = float(raw_win[kpi].iloc[-1])
        steps = {
            f"t+{step}m": round(float(pred_real[step - 1, idx]), 4)
            for step in range(1, horizon + 1)
        }
        forecasts[kpi] = {
            "current_t0": round(current_val, 4),
            "forecast": steps,
            "change_to_t5": round(steps[f"t+{horizon}m"] - current_val, 4),
            "test_mae_h1_h5": _LSTM_PREP["metrics"][kpi]["avg_mae_h1_h5"],
        }

    if kpi_name and not forecasts:
        return {"error": f"Unknown KPI '{kpi_name}'. Valid options: {target_kpis}"}

    return {
        "anchor_timestamp": anchor_ts,
        "lookback_minutes": lookback,
        "horizon_minutes": horizon,
        "forecasts": forecasts,
    }


@tool
def classify_system_criticality() -> dict:
    """Classify the current infrastructure state into `Normal`, `Warning`, or `Critical`
    using the trained Keras Dense Neural Network on the latest 2D telemetry snapshot.
    """
    feat_cols = _CRIT_PREP["feature_columns"]
    class_names = _CRIT_PREP["class_names"]
    latest_row = _CRIT_PREP["latest_buffer"].iloc[[-1]]

    X_raw = latest_row[feat_cols].to_numpy(dtype=np.float32)
    X_2d = _CRIT_PREP["scaler"].transform(
        _CRIT_PREP["imputer"].transform(X_raw)
    ).astype(np.float32)

    probs = _CRIT_MODEL.predict(X_2d, verbose=0)[0]
    pred_idx = int(np.argmax(probs))

    return {
        "timestamp": str(latest_row["timestamp_min"].iloc[0]),
        "predicted_criticality": class_names[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "class_probabilities": {
            cls: round(float(p), 4) for cls, p in zip(class_names, probs)
        },
    }


@tool
def detect_infra_anomaly() -> dict:
    """Run Isolation Forest anomaly detection on the latest 2D infrastructure telemetry
    snapshot and identify which metrics deviate most from normal baseline (z-score).
    """
    feat_cols = _ANOM_BUNDLE["feature_columns"]
    baseline = _ANOM_BUNDLE["feature_baseline"]
    latest_row = _ANOM_BUNDLE["latest_buffer"].iloc[[-1]]

    X_raw = latest_row[feat_cols].to_numpy(dtype=np.float64)
    X_2d = _ANOM_BUNDLE["scaler"].transform(
        _ANOM_BUNDLE["imputer"].transform(X_raw)
    )

    pred_flag = int(_ANOM_BUNDLE["model"].predict(X_2d)[0])  # -1 = anomaly, 1 = normal
    score = float(_ANOM_BUNDLE["model"].decision_function(X_2d)[0])

    # Compute per-feature z-score deviations to explain any anomaly
    deviations = []
    for col, val in zip(feat_cols, X_raw[0]):
        mean = baseline[col]["mean"]
        std = baseline[col]["std"] or 1.0
        z = (float(val) - mean) / std
        if abs(z) >= 1.5:
            deviations.append(
                {
                    "metric": col,
                    "current_value": round(float(val), 4),
                    "baseline_mean": mean,
                    "z_score": round(z, 2),
                }
            )

    deviations.sort(key=lambda d: abs(d["z_score"]), reverse=True)

    return {
        "timestamp": str(latest_row["timestamp_min"].iloc[0]),
        "is_anomaly": pred_flag == -1,
        "anomaly_score": round(score, 4),
        "top_deviating_metrics": deviations[:5],
    }
