from pathlib import Path
import re
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create a copy of the DataFrame with day, month, hour, and minute columns."""
    out = df.copy()
    out["day"] = out["timestamp_min"].dt.day
    out["month"] = out["timestamp_min"].dt.month
    out["hour"] = out["timestamp_min"].dt.hour
    out["minute"] = out["timestamp_min"].dt.minute
    return out


def main() -> None:
    # 1. Resolve paths relative to project root (manifa-capstone)
    project_root = Path(__file__).resolve().parent

    raw_data_dir = project_root / "data" / "raw"
    processed_data_dir = project_root / "data" / "processed"
    plots_dir = project_root / "plots"

    processed_data_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    infra_path = raw_data_dir / "infrastructure_metrics.csv"
    trans_path = raw_data_dir / "transactions_fraud_train.csv"
    logs_path = raw_data_dir / "application_logs.csv"

    for path in (infra_path, trans_path, logs_path):
        if not path.exists():
            found_csvs = [
                str(p.relative_to(project_root))
                for p in project_root.rglob("*.csv")
            ]
            raise FileNotFoundError(
                f"Missing raw input file: {path}\n"
                f"CSVs currently found inside {project_root.name}: {found_csvs}"
            )

    # 2. Process Infrastructure Metrics
    infra_df = pd.read_csv(infra_path)
    infra_df["timestamp"] = pd.to_datetime(infra_df["timestamp"])
    infra_df["timestamp_min"] = infra_df["timestamp"].dt.floor("min")
    infra_df = infra_df.sort_values(by="timestamp_min", ascending=True)
    infra_df = infra_df.drop(columns=["timestamp"])
    infra_df.to_csv(processed_data_dir / "processed_infra.csv", index=False)

    # 3. Process Transactions Data
    trans_df = pd.read_csv(trans_path)
    trans_df = trans_df.set_index("transaction_id")
    trans_df["timestamp"] = pd.to_datetime(trans_df["timestamp"])
    trans_df["timestamp_min"] = trans_df["timestamp"].dt.floor("min")
    trans_df = trans_df.sort_values(by="timestamp_min", ascending=True)
    trans_df = trans_df.drop(columns=["timestamp", "customer_id"])
    trans_df.to_csv(
        processed_data_dir / "processed_transactions.csv", index=False
    )

    # 4. Process Application Logs & Standardize Severity
    logs_df = pd.read_csv(logs_path)

    extracted_sev = (
        logs_df["log_message"]
        .astype(str)
        .str.strip()
        .str.extract(
            r"^\[?(CRITICAL|CRIT|FATAL|ERROR|ERR|WARNING|WARN|INFO)\]?:?\b",
            flags=re.IGNORECASE,
        )[0]
    )

    logs_df["severity"] = (
        extracted_sev.fillna(logs_df["log_level"])
        .astype(str)
        .str.strip()
        .str.upper()
    )

    severity_map = {
        "CRIT": "CRITICAL",
        "FATAL": "CRITICAL",
        "ERR": "ERROR",
        "WARN": "WARNING",
    }
    logs_df["severity"] = logs_df["severity"].replace(severity_map)

    logs_df["timestamp"] = pd.to_datetime(logs_df["timestamp"])
    logs_df["timestamp_min"] = logs_df["timestamp"].dt.floor("min")
    logs_df = logs_df.sort_values(by="timestamp_min", ascending=True)
    logs_df = logs_df.drop(columns=["timestamp"])
    logs_df.to_csv(processed_data_dir / "processed_logs.csv", index=False)

    # 5. Aggregate & Plot Log Volume by Minute and Level
    logs_agg = add_time_features(logs_df)
    logs_count = (
        logs_agg.groupby(["hour", "minute", "severity"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    logs_count.columns.name = None

    logs_count["time_str"] = (
        logs_count["hour"].astype(str).str.zfill(2)
        + ":"
        + logs_count["minute"].astype(str).str.zfill(2)
    )
    log_cols = [
        c for c in logs_count.columns if c not in ["hour", "minute", "time_str"]
    ]

    axes = logs_count.set_index("time_str")[log_cols].plot(
        subplots=True,
        figsize=(14, 2.5 * len(log_cols)),
        sharex=True,
        linewidth=1.2,
        grid=True,
        title="Log Volume by Minute and Level",
    )
    fig1 = axes[0].get_figure()
    plt.xlabel("Time (Hour:Minute)")
    fig1.tight_layout()
    fig1.savefig(plots_dir / "log_volume_by_minute.png", dpi=150)

    # 6. Merge Datasets Chronologically (Leak-Free As-Of Join for Infra Metrics)
    trans_sorted = (
        trans_df.reset_index().sort_values("timestamp_min").reset_index(drop=True)
    )
    infra_sorted = infra_df.sort_values("timestamp_min").reset_index(drop=True)

    # Diagnostics: check date ranges & sampling cadence
    print("\n--- Timestamp Range & Cadence Check ---")
    print(
        f"Transactions: {trans_sorted['timestamp_min'].min()} -> {trans_sorted['timestamp_min'].max()} ({len(trans_sorted)} rows)"
    )
    print(
        f"Infra:        {infra_sorted['timestamp_min'].min()} -> {infra_sorted['timestamp_min'].max()} ({len(infra_sorted)} rows)"
    )
    print(
        f"Infra median sampling gap: {infra_sorted['timestamp_min'].diff().median()}"
    )

    # Aggregate logs per minute before merging so transactions don't multiply rows
    logs_per_min = (
        logs_df.groupby(["timestamp_min", "severity"])
        .size()
        .unstack(fill_value=0)
        .add_prefix("log_count_")
        .reset_index()
        .sort_values("timestamp_min")
    )

    # Attach most recent past infra reading (up to 2 hours back) to each transaction
    unified = pd.merge_asof(
        trans_sorted,
        infra_sorted,
        on="timestamp_min",
        direction="backward",
        tolerance=pd.Timedelta("2h"),
    )

    # Merge minute-level log severity counts
    unified = pd.merge(unified, logs_per_min, on="timestamp_min", how="left")
    log_count_cols = [c for c in unified.columns if c.startswith("log_count_")]
    unified[log_count_cols] = unified[log_count_cols].fillna(0)

    # Add calendar features once after merging
    unified = add_time_features(unified)

    print("\nInfra NaN % after 2h as-of join:")
    print((unified[infra_sorted.columns].isna().mean() * 100).round(2))

    # Save clean unified table for model train/test splitting
    unified.to_csv(processed_data_dir / "unified_data.csv", index=False)

    # Create an imputed copy strictly for EDA plotting
    unified_eda = unified.ffill().bfill()

    # 7. Compute Minute-Level Summary Stats
    metrics = [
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
    available_metrics = [m for m in metrics if m in unified_eda.columns]

    num_stats = unified_eda.groupby("timestamp_min")[available_metrics].mean()
    log_stats = unified_eda.groupby("timestamp_min")[log_count_cols].max()

    minute_stats = num_stats.join(log_stats).fillna(0).reset_index()
    minute_stats.to_csv(processed_data_dir / "minute_stats.csv", index=False)

    # 8. Plot Multi-Panel Metrics Timeline
    df_plot = minute_stats.set_index("timestamp_min").sort_index()

    groups = [
        {
            "cols": [
                "neft_success_rate",
                "imps_success_rate",
                "rtgs_success_rate",
                "auth_success_rate",
            ],
            "title": "Payment & Auth Success Rates (%)",
            "ylabel": "Rate (%)",
        },
        {
            "cols": [
                "cpu_utilization",
                "memory_usage",
                "db_connection_pool_usage",
                "application_error_rate",
            ],
            "title": "System Utilization & Error Rate (%)",
            "ylabel": "Percentage (%)",
        },
        {
            "cols": ["avg_transaction_processing_time_ms"],
            "title": "Avg Transaction Processing Time (ms)",
            "ylabel": "Milliseconds",
        },
        {
            "cols": ["transaction_volume_per_hour"],
            "title": "Transaction Volume per Hour",
            "ylabel": "Volume",
        },
        {
            "cols": log_count_cols,
            "title": "Log Level Volume per Minute",
            "ylabel": "Log Count",
        },
    ]

    fig2, axes2 = plt.subplots(nrows=5, ncols=1, figsize=(15, 17), sharex=True)

    for ax, group in zip(axes2, groups):
        for col in group["cols"]:
            if col in df_plot.columns:
                (line,) = ax.plot(
                    df_plot.index,
                    df_plot[col],
                    alpha=0.35,
                    linewidth=0.8,
                )
                rolling_series = (
                    df_plot[col].rolling(window=5, min_periods=1).mean()
                )
                ax.plot(
                    df_plot.index,
                    rolling_series,
                    color=line.get_color(),
                    linewidth=1.8,
                    label=col,
                )
        ax.set_title(group["title"])
        ax.set_ylabel(group["ylabel"])
        ax.grid(True, alpha=0.3)
        if group["cols"]:
            ax.legend(loc="upper right")

    axes2[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d %H:%M"))
    fig2.autofmt_xdate()
    fig2.tight_layout()
    fig2.savefig(plots_dir / "unified_metrics_timeline.png", dpi=150)

    print("\nPreprocessing complete:")
    print(f"  Raw inputs     <- {raw_data_dir}")
    print(f"  Processed data -> {processed_data_dir}")
    print(f"  Plots          -> {plots_dir}")

    plt.show()


if __name__ == "__main__":
    main()
