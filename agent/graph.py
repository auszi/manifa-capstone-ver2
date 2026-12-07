from pathlib import Path
import sys
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools import (
    classify_log_message,
    classify_system_criticality,
    detect_infra_anomaly,
    forecast_kpis_lstm,
    search_incident_knowledge_base,
)

load_dotenv(PROJECT_ROOT / ".env")

SYSTEM_PROMPT = """You are an AI Site Reliability & Payment Operations Copilot.
You have access to 5 specialized ML & RAG tools backed by trained production models:
1. `forecast_kpis_lstm`: 3D Keras LSTM forecasting NEFT, IMPS, RTGS, Auth success rates,
   application error rate, avg transaction processing time (ms), and CPU utilization for t+1m..t+5m.
2. `classify_system_criticality`: 2D Keras Dense NN classifying current infrastructure health
   into `Normal`, `Warning`, or `Critical`.
3. `detect_infra_anomaly`: Isolation Forest detecting multivariate telemetry anomalies and
   ranking deviating metrics by z-score.
4. `classify_log_message`: TF-IDF + K-Means classifier mapping raw log messages to incident clusters.
5. `search_incident_knowledge_base`: TF-IDF + cosine similarity RAG retriever over SRE runbooks
   and historical log cluster patterns.

Investigation Protocol:
- For any health check, alert, or incident query, run `classify_system_criticality`,
  `detect_infra_anomaly`, and `forecast_kpis_lstm` to establish current state and 5-minute trajectory.
- If raw log lines are provided, classify them with `classify_log_message`.
- Based on the abnormal metrics, log clusters, or symptoms found, call `search_incident_knowledge_base`
  to retrieve the exact root-cause checklist and resolution steps.
- Present a structured, actionable SRE response:
  1) **Current Status & Anomaly Check** (Criticality class + any z-score metric spikes)
  2) **5-Minute LSTM KPI Forecast** (Key t+1m..t+5m trends)
  3) **Log Cluster & Root-Cause Analysis** (Grounded in retrieved runbook evidence)
  4) **Recommended Resolution Steps** (Actionable mitigation steps from the runbook)
"""


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


TOOLS = [
    forecast_kpis_lstm,
    classify_system_criticality,
    detect_infra_anomaly,
    classify_log_message,
    search_incident_knowledge_base,
]

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm_with_tools = llm.bind_tools(TOOLS)


def agent_node(state: AgentState) -> dict:
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools=TOOLS))

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")

    return workflow.compile()


graph = build_graph()


if __name__ == "__main__":
    test_prompt = (
        "Run a full system health diagnostic. We also just received this alert log: "
        "'ERROR: Database connection pool exhausted during NEFT batch settlement'. "
        "Check criticality, anomalies, 5-minute KPI forecasts, and pull the matching runbook resolution steps."
    )

    print("Invoking 5-model LangGraph SRE Assistant...\n")
    result = graph.invoke({"messages": [HumanMessage(content=test_prompt)]})

    print("=== Final Assistant Diagnosis ===")
    print(result["messages"][-1].content)
