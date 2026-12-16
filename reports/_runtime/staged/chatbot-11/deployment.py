"""LangGraph Agent Server adapter for the pizzeria bot."""

from __future__ import annotations

import os
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from src.pizzeria_bot import build_graph


parser_mode = os.getenv("PIZZA_PARSER", "rule")
model = os.getenv("PIZZA_MODEL", "gpt-4o-mini")
temperature = float(os.getenv("PIZZA_TEMPERATURE", "0"))
order_graph = build_graph(
    parser_mode=parser_mode,
    model=model,
    temperature=temperature,
)


class ServerState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    intent: str
    pizza_size: str | None
    pizza_type: str | None
    toppings: list[str]
    drink: str | None
    last_route: str
    done: bool


BUSINESS_FIELDS = (
    "intent",
    "pizza_size",
    "pizza_type",
    "toppings",
    "drink",
    "last_route",
    "done",
)


def run_order_graph(state: ServerState) -> ServerState:
    messages = state.get("messages", [])
    latest = messages[-1] if messages else None
    content = getattr(latest, "content", "") if latest is not None else ""

    inner_state = {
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
