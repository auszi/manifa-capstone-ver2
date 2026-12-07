import os

# Silence TensorFlow oneDNN/CPU info logs before importing TensorFlow-backed tools
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import sys
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.graph import graph
from tools.infra_tools import (
    classify_system_criticality,
    detect_infra_anomaly,
    forecast_kpis_lstm,
)

st.set_page_config(
    page_title="Manifa SRE & Payment Ops Copilot",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_data(ttl=60)
def load_dashboard_snapshot() -> tuple[dict, dict, dict]:
    """Fetch initial telemetry classifications and 5-minute LSTM forecasts."""
    crit = classify_system_criticality.invoke({})
    anom = detect_infra_anomaly.invoke({})
    lstm = forecast_kpis_lstm.invoke({})
    return crit, anom, lstm


# --- Sidebar: Architecture Overview & Quick Demo Prompts ---
with st.sidebar:
    st.title("🛡️ SRE AI Copilot")
    st.caption("5-Model ML + RAG LangGraph Architecture")

    st.markdown(
        """
        **Active Models:**
        1. **Keras LSTM (3D):** 5-min KPI Forecaster
        2. **Keras Dense NN (2D):** Criticality Classifier
        3. **Isolation Forest (2D):** Anomaly Detector
        4. **TF-IDF + K-Means:** Log Cluster Classifier
        5. **TF-IDF + Cosine:** Runbook & Log RAG
        """
    )

    st.divider()
    st.subheader("⚡ Quick Incident Prompts")

    sample_prompts = {
        "Full System Health Check": (
            "Run a full system health diagnostic across criticality, anomalies, "
            "and 5-minute KPI forecasts."
        ),
        "NEFT DB Pool Exhaustion Alert": (
            "We just received this alert log: 'ERROR: Database connection pool exhausted "
            "during NEFT batch settlement'. Classify this log, check our 5-minute KPI "
            "forecast, and pull the matching runbook resolution steps."
        ),
        "Auth & Latency Spike Investigation": (
            "Users are reporting slow logins and timeouts: 'WARN: Token verification "
            "timeout on auth-service replica'. Diagnose root cause and recommend mitigations."
        ),
        "High CPU & Memory Triage": (
            "Check if CPU or memory utilization is trending toward an SLA breach over the "
            "next 5 minutes and retrieve the remediation checklist."
        ),
    }

    selected_preset = None
    for label, prompt_text in sample_prompts.items():
        if st.button(label, use_container_width=True):
            selected_preset = prompt_text

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --- Main Header & Live Telemetry Snapshot ---
st.title("🏦 Banking & Infrastructure SRE Diagnostic Copilot")

try:
    crit_data, anom_data, lstm_data = load_dashboard_snapshot()
    forecasts = lstm_data.get("forecasts", {})

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        crit_label = crit_data.get("predicted_criticality", "Unknown")
        crit_conf = crit_data.get("confidence", 0.0) * 100
        st.metric(
            label="System Criticality (Dense NN)",
            value=crit_label,
            delta=f"{crit_conf:.1f}% confidence",
            delta_color="off",
        )

    with col2:
        is_anom = anom_data.get("is_anomaly", False)
        anom_score = anom_data.get("anomaly_score", 0.0)
        st.metric(
            label="Anomaly Status (IsoForest)",
            value="ANOMALY" if is_anom else "Normal",
            delta=f"Score: {anom_score:.4f}",
            delta_color="inverse" if is_anom else "normal",
        )

    with col3:
        err_info = forecasts.get("application_error_rate", {})
        st.metric(
            label="App Error Rate (t+5m Forecast)",
            value=f"{err_info.get('forecast', {}).get('t+5m', 0):.2f}%",
            delta=f"{err_info.get('change_to_t5', 0):+.2f}% vs t0",
            delta_color="inverse",
        )

    with col4:
        cpu_info = forecasts.get("cpu_utilization", {})
        st.metric(
            label="CPU Utilization (t+5m Forecast)",
            value=f"{cpu_info.get('forecast', {}).get('t+5m', 0):.2f}%",
            delta=f"{cpu_info.get('change_to_t5', 0):+.2f}% vs t0",
            delta_color="inverse",
        )

    # Expandable 5-Minute LSTM Trajectory Visualizer
    with st.expander(
        f"📈 View 5-Minute Keras LSTM KPI Forecast Trajectory (Anchor: {lstm_data.get('anchor_timestamp')})",
        expanded=False,
    ):
        kpi_options = list(forecasts.keys())
        chosen_kpi = st.selectbox("Select KPI to visualize:", kpi_options)
        if chosen_kpi:
            kpi_obj = forecasts[chosen_kpi]
            points = {"t0 (Current)": kpi_obj["current_t0"]}
            points.update(kpi_obj["forecast"])
            chart_df = pd.DataFrame(
                {"Value": list(points.values())}, index=list(points.keys())
            )
            st.line_chart(chart_df, height=240)
            st.caption(
                f"Test MAE (H1–5): {kpi_obj['test_mae_h1_h5']} | "
                f"Projected change to t+5m: {kpi_obj['change_to_t5']:+.4f}"
            )

except Exception as e:
    st.warning(f"Could not load initial telemetry snapshot: {e}")

st.divider()

# --- Interactive LangGraph Diagnostic Chat ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("tool_calls"):
            with st.expander("🔧 Tools Invoked by LangGraph"):
                for tc in msg["tool_calls"]:
                    st.markdown(f"**`{tc['name']}`**")
                    st.json(tc["output"])

# Handle user input from either chat box or sidebar quick-action button
user_query = st.chat_input(
    "Ask about KPI forecasts, paste an error log, or request an incident diagnosis..."
)
active_prompt = selected_preset or user_query

if active_prompt:
    st.session_state.messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(active_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Running ML models & retrieving runbooks..."):
            # Build LangChain message history for multi-turn context
            lc_history = [
                HumanMessage(content=m["content"])
                if m["role"] == "user"
                else AIMessage(content=m["content"])
                for m in st.session_state.messages
            ]

            result = graph.invoke({"messages": lc_history})
            all_msgs = result["messages"]

            # Extract tool outputs triggered during this turn
            new_msgs = all_msgs[len(lc_history) :]
            tool_traces = [
                {"name": m.name, "output": m.content}
                for m in new_msgs
                if isinstance(m, ToolMessage)
            ]

            final_answer = all_msgs[-1].content
            st.markdown(final_answer)

            if tool_traces:
                with st.expander("🔧 Tools Invoked by LangGraph"):
                    for tc in tool_traces:
                        st.markdown(f"**`{tc['name']}`**")
                        st.code(tc["output"], language="json")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": final_answer,
            "tool_calls": tool_traces,
        }
    )
