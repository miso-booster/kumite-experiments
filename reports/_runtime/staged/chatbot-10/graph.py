from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, TypedDict

from prompts import CLASSIFIER_SYSTEM_PROMPT
from tools import (
    PIZZA_TYPES,
    calculate_price,
    generate_pickup_id,
    get_opening_hours,
    heuristic_intent,
    looks_like_change_order,
    normalize_pizza_type,
    normalize_size,
)

SUPPORTED_BACKENDS = ("heuristic", "qwen", "deepseek", "kumite")

PROVIDER_CONFIGS = {
    "kumite": {
        "api_key_env": ("KUMITE_API_KEY",),
        "base_url": "https://api.openai.com/v1",
        "base_url_env": "KUMITE_BASE_URL",
        "model_env": ("KUMITE_MODEL",),
        "default_model": "gpt-4o-mini",
    },
    "qwen": {
        "api_key_env": ("DASHSCOPE_API_KEY", "QWEN_API_KEY"),
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "base_url_env": "QWEN_BASE_URL",
        "model_env": ("QWEN_MODEL", "DASHSCOPE_MODEL"),
        "default_model": "qwen-plus",
    },
    "deepseek": {
        "api_key_env": ("DEEPSEEK_API_KEY",),
        "base_url": "https://api.deepseek.com",
        "base_url_env": "DEEPSEEK_BASE_URL",
        "model_env": ("DEEPSEEK_MODEL",),
        "default_model": "deepseek-chat",
    },
}


class PizzeriaState(TypedDict, total=False):
    messages: List[Dict[str, str]]
    user_input: str
    intent: str
    size: Optional[str]
    pizza_type: Optional[str]
    missing_fields: List[str]
    final_price: Optional[int]
    pickup_id: Optional[str]
    order_complete: bool
    order_update: bool
    response: str
    latency_ms: float
    model_name: str
    temperature: float
    backend: str


class SimpleCompiledGraph:
    """Small fallback runner used when langgraph is not installed."""

    def __init__(self, nodes: Dict[str, Any]) -> None:
        self.nodes = nodes

    def invoke(self, state: PizzeriaState) -> PizzeriaState:
        state = self.nodes["classify_or_route"](state)
        intent = state.get("intent", "fallback")

        if intent == "ask_opening_hours":
            return self.nodes["answer_opening_hours"](state)
        if intent == "ask_price":
            return self.nodes["answer_price"](state)
        if intent == "reset_order":
            return self.nodes["reset_order"](state)
        if intent in {"order_pizza", "change_order"}:
            state = self.nodes["collect_order_info"](state)
            state = self.nodes["check_missing_info"](state)
            if state.get("missing_fields"):
                return self.nodes["final_response"](state)
            state = self.nodes["calculate_price"](state)
            state = self.nodes["generate_pickup_id"](state)
            return self.nodes["final_response"](state)
        return self.nodes["final_response"](state)


def _extract_json(text: str) -> Dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return {}
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}


def _first_env(names: tuple[str, ...]) -> Optional[str]:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return None


def get_default_model(backend: str) -> str:
    if backend == "heuristic":
        return "heuristic"
    config = PROVIDER_CONFIGS.get(backend)
    if not config:
        raise RuntimeError(f"Unsupported backend: {backend}")
    return _first_env(config["model_env"]) or config["default_model"]


def _load_llm(model_name: Optional[str], temperature: float, backend: str):
    if backend == "heuristic":
        return None

    config = PROVIDER_CONFIGS.get(backend)
    if not config:
        raise RuntimeError(f"Unsupported backend: {backend}")

    api_key = _first_env(config["api_key_env"])
    if not api_key:
        expected = " or ".join(config["api_key_env"])
        raise RuntimeError(
            f"Missing API key for backend '{backend}'. Set {expected} in this PowerShell window or in .env."
        )

    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        raise RuntimeError(
            "Missing dependency 'langchain_openai'. Run: python -m pip install -r requirements.txt"
        )

    base_url = (
        os.getenv(config["base_url_env"])
        if config.get("base_url_env")
        else None
    ) or config["base_url"]
    resolved_model = model_name or get_default_model(backend)

    kwargs: Dict[str, Any] = {
        "model": resolved_model,
        "temperature": temperature,
        "api_key": api_key,
    }
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


def make_nodes(model_name: Optional[str], temperature: float, backend: str) -> Dict[str, Any]:
    resolved_model_name = model_name or get_default_model(backend)
    llm = _load_llm(model_name, temperature, backend)

    def clear_order_state(state: PizzeriaState) -> None:
        for key in ("size", "pizza_type", "missing_fields", "final_price", "pickup_id", "order_update"):
            state.pop(key, None)
        state["order_complete"] = False

    def classify_or_route(state: PizzeriaState) -> PizzeriaState:
        user_input = state.get("user_input", "")
        result: Dict[str, Any] = {}

        if llm is not None:
            response = llm.invoke(
                [
                    {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Previous size: {state.get('size')}\n"
                            f"Previous pizza_type: {state.get('pizza_type')}\n"
                            f"User message: {user_input}"
                        ),
                    },
                ]
            )
            result = _extract_json(str(response.content))

        intent = result.get("intent") or heuristic_intent(user_input)
        size = result.get("size") or normalize_size(user_input)
        pizza_type = result.get("pizza_type") or normalize_pizza_type(user_input)

        if size not in {"small", "medium", "large", None}:
            size = None
        if pizza_type not in PIZZA_TYPES and pizza_type is not None:
            pizza_type = None

        if (
            state.get("order_complete")
            and state.get("pickup_id")
            and looks_like_change_order(user_input)
        ):
            intent = "change_order"

        if intent == "reset_order":
            clear_order_state(state)
        elif intent == "order_pizza" and state.get("order_complete"):
            clear_order_state(state)
        elif intent == "change_order" and state.get("pickup_id"):
            state["order_update"] = True
            state["order_complete"] = False

        state["intent"] = intent
        state["backend"] = backend if llm is not None else "heuristic"
        state["model_name"] = resolved_model_name
        state["temperature"] = temperature
        if size:
            state["size"] = size
        if pizza_type:
            state["pizza_type"] = pizza_type
        return state

    def reset_order(state: PizzeriaState) -> PizzeriaState:
        clear_order_state(state)
        state["intent"] = "order_pizza"
        state["missing_fields"] = ["size", "pizza_type"]
        state["response"] = "Sure, let's start a new order. What size would you like: small, medium, or large?"
        return state

    def collect_order_info(state: PizzeriaState) -> PizzeriaState:
        return state

    def check_missing_info(state: PizzeriaState) -> PizzeriaState:
        missing = []
        if not state.get("size"):
            missing.append("size")
        if not state.get("pizza_type"):
            missing.append("pizza_type")
        state["missing_fields"] = missing
        return state

    def calculate_price_node(state: PizzeriaState) -> PizzeriaState:
        state["final_price"] = calculate_price(state["size"], state["pizza_type"])  # type: ignore[index]
        return state

    def generate_pickup_id_node(state: PizzeriaState) -> PizzeriaState:
        if not state.get("pickup_id"):
            state["pickup_id"] = generate_pickup_id()
        return state

    def answer_opening_hours(state: PizzeriaState) -> PizzeriaState:
        state["response"] = f"The pizza shop is open {get_opening_hours()}"
        return state

    def answer_price(state: PizzeriaState) -> PizzeriaState:
        size = state.get("size")
        pizza_type = state.get("pizza_type")
        if size and pizza_type:
            price = calculate_price(size, pizza_type)
            state["response"] = f"A {size} {pizza_type} pizza costs {price} euro."
        else:
            state["response"] = (
                "Small costs 12 euro, medium costs 14 euro, and large costs 18 euro. "
                "Marguerita has a 2 euro discount."
            )
        return state

    def final_response(state: PizzeriaState) -> PizzeriaState:
        intent = state.get("intent")
        missing = state.get("missing_fields", [])

        if intent == "greet":
            state["response"] = "Hello! Welcome to the pizzeria. What pizza would you like?"
        elif intent == "goodbye":
            state["response"] = "Goodbye! Enjoy your day."
        elif intent == "affirm":
            state["response"] = "Great. You can say 'new order' if another customer wants to order."
        elif intent in {"order_pizza", "change_order"} and "size" in missing:
            state["response"] = "What size would you like: small, medium, or large?"
        elif intent in {"order_pizza", "change_order"} and "pizza_type" in missing:
            state["response"] = "Which pizza type would you like: marguerita, marinara, or hawaiian?"
        elif intent in {"order_pizza", "change_order"}:
            if state.get("order_update"):
                state["response"] = (
                    f"Your order {state['pickup_id']} has been updated to a "
                    f"{state['size']} {state['pizza_type']} pizza. "
                    f"The new total price is {state['final_price']} euro."
                )
            else:
                state["response"] = (
                    f"Your {state['size']} {state['pizza_type']} pizza is confirmed. "
                    f"The total price is {state['final_price']} euro. "
                    f"Your pickup id is {state['pickup_id']}."
                )
            state["order_complete"] = True
        else:
            state["response"] = "Sorry, I can help only with pizza orders and opening hours."
        return state

    return {
        "classify_or_route": classify_or_route,
        "reset_order": reset_order,
        "collect_order_info": collect_order_info,
        "check_missing_info": check_missing_info,
        "calculate_price": calculate_price_node,
        "generate_pickup_id": generate_pickup_id_node,
        "answer_opening_hours": answer_opening_hours,
        "answer_price": answer_price,
        "final_response": final_response,
    }


def _route_after_classification(state: PizzeriaState) -> str:
    intent = state.get("intent", "fallback")
    if intent == "ask_opening_hours":
        return "answer_opening_hours"
    if intent == "ask_price":
        return "answer_price"
    if intent == "reset_order":
        return "reset_order"
    if intent in {"order_pizza", "change_order"}:
        return "collect_order_info"
    return "final_response"


def _route_after_missing_check(state: PizzeriaState) -> str:
    if state.get("missing_fields"):
        return "final_response"
    return "calculate_price"


def build_graph(
    model_name: Optional[str] = None,
    temperature: float = 0.0,
    backend: str = "heuristic",
):
    nodes = make_nodes(model_name=model_name, temperature=temperature, backend=backend)

    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:
        return SimpleCompiledGraph(nodes)

    graph = StateGraph(PizzeriaState)
    for name, node in nodes.items():
        graph.add_node(name, node)

    graph.add_edge(START, "classify_or_route")
    graph.add_conditional_edges(
        "classify_or_route",
        _route_after_classification,
        {
            "answer_opening_hours": "answer_opening_hours",
            "answer_price": "answer_price",
            "reset_order": "reset_order",
            "collect_order_info": "collect_order_info",
            "final_response": "final_response",
        },
    )
    graph.add_edge("answer_opening_hours", END)
    graph.add_edge("answer_price", END)
    graph.add_edge("reset_order", END)
    graph.add_edge("collect_order_info", "check_missing_info")
    graph.add_conditional_edges(
        "check_missing_info",
        _route_after_missing_check,
        {
            "final_response": "final_response",
            "calculate_price": "calculate_price",
        },
    )
    graph.add_edge("calculate_price", "generate_pickup_id")
    graph.add_edge("generate_pickup_id", "final_response")
    graph.add_edge("final_response", END)
    return graph.compile()


def run_turn(graph: Any, state: PizzeriaState, user_input: str) -> PizzeriaState:
    start = time.perf_counter()
    messages = state.get("messages", [])
    messages.append({"role": "user", "content": user_input})
    next_state: PizzeriaState = {**state, "messages": messages, "user_input": user_input}
    next_state = graph.invoke(next_state)
    next_state["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
    next_state.setdefault("messages", messages)
    next_state["messages"].append(
        {"role": "assistant", "content": next_state.get("response", "")}
    )
    return next_state
