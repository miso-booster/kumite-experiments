"""LangGraph Agent Server adapter for the pizzeria state graph."""

from __future__ import annotations

import os
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

from graph import build_graph, get_default_model


if load_dotenv:
    load_dotenv()

backend = os.getenv("CHATBOT_BACKEND", "heuristic")
model = os.getenv("CHATBOT_MODEL") or get_default_model(backend)
temperature = float(os.getenv("CHATBOT_TEMPERATURE", "0"))
order_graph = build_graph(
    model_name=model,
    temperature=temperature,
    backend=backend,
)


class ServerState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    intent: str
    size: str | None
    pizza_type: str | None
    missing_fields: list[str]
    final_price: int | None
    pickup_id: str | None
    order_complete: bool
    order_update: bool
    model_name: str
    temperature: float
    backend: str


BUSINESS_FIELDS = (
    "intent",
    "size",
    "pizza_type",
    "missing_fields",
    "final_price",
    "pickup_id",
    "order_complete",
    "order_update",
    "model_name",
    "temperature",
    "backend",
)


def run_order_graph(state: ServerState) -> ServerState:
    messages = state.get("messages", [])
    latest = messages[-1] if messages else None
    content = getattr(latest, "content", "") if latest is not None else ""

    inner_state: dict[str, Any] = {
        field: state[field]
        for field in BUSINESS_FIELDS
        if field in state
    }
    inner_state["user_input"] = content if isinstance(content, str) else str(content)
    result = order_graph.invoke(inner_state)

    update = {
        field: result.get(field)
        for field in BUSINESS_FIELDS
        if field in result
    }
    update["messages"] = [AIMessage(content=str(result.get("response", "")))]
    return update


builder = StateGraph(ServerState)
builder.add_node("chatbot", run_order_graph)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile()
