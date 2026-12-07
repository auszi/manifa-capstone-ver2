from pathlib import Path
from typing import Optional
import joblib
from langchain_core.tools import tool
import pandas as pd

# Resolve path to models/kpi_forecaster.joblib relative to manifa-capstone/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUNDLE_PATH = PROJECT_ROOT / "models" / "kpi_forecaster.joblib"

# Load the bundle once when the module is imported
if not BUNDLE_PATH.exists():
    raise FileNotFoundError(
        f"Forecasting bundle not found at {BUNDLE_PATH}. Run 'py kpi_forecast_train.py' first."
    )

_BUNDLE = joblib.load(BUNDLE_PATH)
_MODEL = _BUNDLE["model"]
_TARGET_KPIS = _BUNDLE["target_kpis"]
_TARGET_COLUMNS = _BUNDLE["target_columns"]
_FEATURE_COLUMNS = _BUNDLE["feature_columns"]
_HORIZON = _BUNDLE["horizon"]
_METRICS = _BUNDLE["metrics"]
_LATEST_BUFFER: pd.DataFrame = _BUNDLE["latest_feature_buffer"]

# Default operational SLA thresholds for automated breach warnings
SLA_THRESHOLDS = {
    "neft_success_rate": {"min": 98.0},
    "imps_success_rate": {"min": 98.5},
    "rtgs_success_rate": {"min": 99.0},
    "auth_success_rate": {"min": 99.0},
    "application_error_rate": {"max": 2.0},
    "avg_transaction_processing_time_ms": {"max": 300.0},
    "cpu_utilization": {"max": 85.0},
}


def _run_inference(timestamp_str: Optional[str] = None) -> tuple[str, dict]:
    """Run multi-horizon inference on the latest (or specified) buffered feature row."""
    if timestamp_str:
        ts = pd.to_datetime(timestamp_str)
        if ts not in _LATEST_BUFFER.index:
            raise ValueError(
                f"Timestamp {timestamp_str} not found in buffer. "
                f"Available range: {_LATEST_BUFFER.index.min()} -> {_LATEST_BUFFER.index.max()}"
            )
        row = _LATEST_BUFFER.loc[[ts], _FEATURE_COLUMNS]
    else:
        row = _LATEST_BUFFER.iloc[[-1]][_FEATURE_COLUMNS]

    anchor_ts = str(row.index[0])
    preds = pd.Series(_MODEL.predict(row)[0], index=_TARGET_COLUMNS)

    results = {}
    for kpi in _TARGET_KPIS:
        current_val = float(row[f"{kpi}_t0"].iloc[0])
        steps = {
            f"t+{step}m": round(float(preds[f"{kpi}_h{step}"]), 4)
            for step in range(1, _HORIZON + 1)
        }
        t5_val = steps[f"t+{_HORIZON}m"]
        delta = round(t5_val - current_val, 4)

        # Check SLA breach across any forecasted step
        rule = SLA_THRESHOLDS.get(kpi, {})
        breach = False
        if "min" in rule and any(v < rule["min"] for v in steps.values()):
            breach = True
        if "max" in rule and any(v > rule["max"] for v in steps.values()):
            breach = True

        results[kpi] = {
            "current_t0": round(current_val, 4),
            "forecast": steps,
            "change_to_t5": delta,
            "sla_breach_predicted": breach,
            "model_mae_h1_h5": _METRICS[kpi]["avg_mae_h1_h5"],
        }

    return anchor_ts, results


@tool
def forecast_all_kpis(timestamp: Optional[str] = None) -> dict:
    """Forecast all 7 banking & infrastructure KPIs (NEFT, IMPS, RTGS, Auth success rates,
    application error rate, avg transaction processing time ms, and CPU utilization) for the
    next 5 minutes (t+1m to t+5m) and flag any predicted SLA breaches.
    """
    anchor_ts, results = _run_inference(timestamp)
    breached_kpis = [
        k for k, v in results.items() if v["sla_breach_predicted"]
    ]
    return {
        "anchor_timestamp": anchor_ts,
        "horizon_minutes": _HORIZON,
        "sla_breaches_detected": breached_kpis,
        "forecasts": results,
    }


@tool
def forecast_single_kpi(kpi_name: str, timestamp: Optional[str] = None) -> dict:
    """Forecast a specific KPI for the next 5 minutes (t+1m to t+5m).
    Valid kpi_name values: neft_success_rate, imps_success_rate, rtgs_success_rate,
    auth_success_rate, application_error_rate, avg_transaction_processing_time_ms, cpu_utilization.
    """
    if kpi_name not in _TARGET_KPIS:
        return {
            "error": f"Unknown KPI '{kpi_name}'. Must be one of: {_TARGET_KPIS}"
        }

    anchor_ts, results = _run_inference(timestamp)
    return {
        "anchor_timestamp": anchor_ts,
        "kpi": kpi_name,
        "horizon_minutes": _HORIZON,
        **_METRICS[kpi_name],
        **results[kpi_name],
    }
