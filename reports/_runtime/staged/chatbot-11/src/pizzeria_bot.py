from __future__ import annotations

import argparse
import json
import os
import random
import re
import string
import urllib.request
from collections.abc import Callable
from typing import Any, Literal, TypedDict

from langgraph.graph import END, StateGraph


PizzaSize = Literal["small", "medium", "large"]
PizzaType = Literal["marguerita", "marinara", "hawaiian", "custom"]


SIZE_PRICES: dict[PizzaSize, int] = {
    "small": 12,
    "medium": 14,
    "large": 18,
}

SIZE_ALIASES = {
    "s": "small",
    "sm": "small",
    "small": "small",
    "m": "medium",
    "med": "medium",
    "medium": "medium",
    "l": "large",
    "lg": "large",
    "large": "large",
}

TYPE_ALIASES = {
    "mg": "marguerita",
    "marg": "marguerita",
    "marguerita": "marguerita",
    "margherita": "marguerita",
    "margueritta": "marguerita",
    "margarita": "marguerita",
    "mr": "marinara",
    "mar": "marinara",
    "marinara": "marinara",
    "h": "hawaiian",
    "haw": "hawaiian",
    "hawaiian": "hawaiian",
    "custom": "custom",
    "customized": "custom",
    "customised": "custom",
}
VALID_TOPPINGS = {
    "mushrooms",
    "olives",
    "peppers",
    "onions",
    "anchovies",
    "extra cheese",
    "ham",
    "bacon",
}
VALID_DRINKS = {"coke", "water", "beer", "lemonade"}
TOPPING_PRICE = 1
DRINK_PRICE = 2.5


class BotState(TypedDict, total=False):
    user_input: str
    intent: str
    pizza_size: str | None
    pizza_type: str | None
    toppings: list[str]
    drink: str | None
    response: str
    last_route: str
    done: bool


def normalize_token(text: str) -> str:
    return text.strip().lower()


def find_alias(text: str, aliases: dict[str, str]) -> str | None:
    normalized = normalize_token(text)
    if normalized in aliases:
        return aliases[normalized]

    tokens = re.findall(r"[a-zA-Z]+", normalized)
    for token in tokens:
        if token in aliases:
            return aliases[token]
    return None


def find_toppings(text: str) -> list[str]:
    normalized = normalize_token(text)
    found = []
    for topping in sorted(VALID_TOPPINGS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(topping)}\b", normalized):
            found.append(topping)
    return found


def find_drink(text: str) -> str | None:
    normalized = normalize_token(text)
    for drink in VALID_DRINKS:
        if re.search(rf"\b{re.escape(drink)}\b", normalized):
            return drink
    return None


def detect_intent(text: str, size: str | None, pizza_type: str | None, toppings: list[str], drink: str | None) -> str:
    normalized = normalize_token(text)
    tokens = set(re.findall(r"[a-zA-Z]+", normalized))

    if normalized in {"bye", "goodbye", "quit", "exit"}:
        return "goodbye"
    if normalized in {"hi", "hello", "hey"}:
        return "greet"
    if normalized in {"y", "yes", "yeah", "yep", "ok", "okay"}:
        return "affirm"
    if normalized in {"n", "no", "nope", "cancel", "stop"}:
        return "deny"
    if any(word in tokens for word in {"hours", "open", "close", "schedule", "weekend"}):
        return "ask_hours"
    if any(word in tokens for word in {"menu", "pizzas", "sell", "toppings", "drinks"}):
        return "ask_menu"
    if any(word in tokens for word in {"price", "prices", "cost", "discount", "cheap", "cheapest"}):
        return "ask_price"
    if any(word in tokens for word in {"pizza", "order", "buy", "pickup", "pick", "collection", "custom"}):
        return "order_pizza"
    if size or pizza_type or toppings or drink:
        return "inform"
    return "fallback"


def parse_input(state: BotState) -> BotState:
    text = state.get("user_input", "")
    size = find_alias(text, SIZE_ALIASES)
    pizza_type = find_alias(text, TYPE_ALIASES)
    toppings = find_toppings(text)
    drink = find_drink(text)
    if toppings and not pizza_type:
        pizza_type = "custom"
    intent = detect_intent(text, size, pizza_type, toppings, drink)

    new_state: BotState = {
        **state,
        "intent": intent,
    }
    if size:
        new_state["pizza_size"] = size
    if pizza_type:
        new_state["pizza_type"] = pizza_type
    if toppings:
        existing = new_state.get("toppings", []) or []
        new_state["toppings"] = list(dict.fromkeys([*existing, *toppings]))
    if drink:
        new_state["drink"] = drink
    return new_state


LLM_SYSTEM_PROMPT = """You classify messages for a pizzeria chatbot.
Return only JSON with this schema:
{"intent": "greet|goodbye|order_pizza|inform|ask_hours|ask_price|ask_menu|affirm|deny|fallback", "pizza_size": "small|medium|large|null", "pizza_type": "marguerita|marinara|hawaiian|custom|null", "toppings": ["mushrooms"], "drink": "coke|null"}

Allowed pizza sizes: small, medium, large.
Size shortcuts: s/sm=small, m/med=medium, l/lg=large.
Allowed pizza types: marguerita, marinara, hawaiian, custom.
Type shortcuts: mg/marg=marguerita, mr/mar=marinara, h/haw=hawaiian.
Allowed toppings: mushrooms, olives, peppers, onions, anchovies, extra cheese, ham, bacon.
Allowed drinks: coke, water, beer, lemonade.
"""


def extract_json(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return {}
        data = json.loads(match.group(0))
    return data if isinstance(data, dict) else {}


def normalize_llm_result(data: dict[str, Any]) -> dict[str, Any]:
    size = data.get("pizza_size")
    pizza_type = data.get("pizza_type")
    return {
        "intent": data.get("intent") or "fallback",
        "pizza_size": find_alias(size or "", SIZE_ALIASES) if size else None,
        "pizza_type": find_alias(pizza_type or "", TYPE_ALIASES) if pizza_type else None,
        "drink": find_drink(str(data.get("drink") or "")),
        "toppings": [t for t in data.get("toppings", []) if isinstance(t, str) and t in VALID_TOPPINGS]
        if isinstance(data.get("toppings"), list)
        else [],
    }


def parse_with_openai(text: str, model: str, temperature: float) -> dict[str, Any]:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["KUMITE_API_KEY"], base_url=os.environ["KUMITE_BASE_URL"])
    temperature_kwargs = (
        {} if model == "gpt-5-mini" or model.startswith("gpt-5-mini-")
        else {"temperature": temperature}
    )
    response = client.chat.completions.create(
        model=model,
        **temperature_kwargs,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
    )
    content = response.choices[0].message.content or "{}"
    return normalize_llm_result(extract_json(content))


def parse_with_ollama(text: str, model: str, temperature: float) -> dict[str, Any]:
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "options": {"temperature": temperature},
    }
    request = urllib.request.Request(
        f"{base_url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.loads(response.read().decode("utf-8"))
    content = data.get("message", {}).get("content", "{}")
    return normalize_llm_result(extract_json(content))


def make_parser_node(parser_mode: str, model: str, temperature: float) -> Callable[[BotState], BotState]:
    def parse_node(state: BotState) -> BotState:
        if parser_mode == "rule":
            return parse_input(state)

        text = state.get("user_input", "")
        try:
            if parser_mode == "openai":
                parsed = parse_with_openai(text, model, temperature)
            elif parser_mode == "ollama":
                parsed = parse_with_ollama(text, model, temperature)
            else:
                parsed = {}
        except Exception:
            raise

        new_state: BotState = {
            **state,
            "intent": parsed.get("intent") or "fallback",
        }
        if parsed.get("pizza_size"):
            new_state["pizza_size"] = parsed["pizza_size"]
        if parsed.get("pizza_type"):
            new_state["pizza_type"] = parsed["pizza_type"]
        if parsed.get("toppings"):
            existing = new_state.get("toppings", []) or []
            new_state["toppings"] = list(dict.fromkeys([*existing, *parsed["toppings"]]))  # type: ignore[index]
        if parsed.get("drink"):
            new_state["drink"] = parsed["drink"]
        return new_state

    return parse_node


def route_intent(state: BotState) -> str:
    intent = state.get("intent", "fallback")
    if intent in {"order_pizza", "inform"}:
        return "order"
    if intent == "ask_hours":
        return "hours"
    if intent == "ask_menu":
        return "menu"
    if intent == "ask_price":
        return "price"
    if intent == "greet":
        return "greet"
    if intent == "goodbye":
        return "goodbye"
    if intent == "deny":
        return "cancel"
    return "fallback"


def greet(state: BotState) -> BotState:
    return {
        **state,
        "response": "Hi! Welcome to the pizzeria. Would you like to order a pizza or ask about our opening hours?",
    }


def answer_hours(state: BotState) -> BotState:
    return {
        **state,
        "response": "We are open Monday to Friday from 12:00 to 23:00, and Saturday to Sunday from 13:00 to 00:00.",
    }


def answer_price(state: BotState) -> BotState:
    return {
        **state,
        "response": "Pizza prices are 12 euro for small (s), 14 euro for medium (m), and 18 euro for large (l). Marguerita (mg) has a 2 euro discount.",
    }


def answer_menu(state: BotState) -> BotState:
    return {
        **state,
        "response": (
            "Menu: marguerita (mg), marinara (mr), hawaiian (h), or custom pizza with toppings. "
            "Toppings: mushrooms, olives, peppers, onions, anchovies, extra cheese, ham, bacon. "
            "Drinks: coke, water, beer, lemonade."
        ),
    }


def cancel_order(state: BotState) -> BotState:
    return {
        **state,
        "pizza_size": None,
        "pizza_type": None,
        "toppings": [],
        "drink": None,
        "response": "No problem. The current order has been cancelled.",
    }


def say_goodbye(state: BotState) -> BotState:
    return {
        **state,
        "response": "Goodbye!",
        "done": True,
    }


def fallback(state: BotState) -> BotState:
    return {
        **state,
        "response": "Sorry, I did not understand that. I can help with pizza orders and opening hours.",
    }


def pickup_identifier() -> str:
    suffix = "".join(random.choices(string.ascii_uppercase + string.digits, k=4))
    return f"PZ-{suffix}"


def format_price(price: float) -> str:
    return f"{int(price)}" if price == int(price) else f"{price:.2f}"


def handle_order(state: BotState) -> BotState:
    size = state.get("pizza_size")
    pizza_type = state.get("pizza_type")
    toppings = state.get("toppings", []) or []
    drink = state.get("drink")

    if not size:
        return {
            **state,
            "response": "Sure. Which size would you like: small (s), medium (m), or large (l)?",
        }

    if not pizza_type:
        return {
            **state,
            "response": "Which type would you like: marguerita (mg), marinara (mr), hawaiian (h), or custom?",
        }

    if pizza_type == "custom" and not toppings:
        return {
            **state,
            "response": "Which toppings would you like? Options: mushrooms, olives, peppers, onions, anchovies, extra cheese, ham, bacon.",
        }

    price = float(SIZE_PRICES[size])  # type: ignore[index]
    discount_message = ""
    if pizza_type == "marguerita":
        price -= 2
        discount_message = " The marguerita discount has been applied."
    if pizza_type == "custom":
        price += TOPPING_PRICE * len(toppings)
    if drink:
        price += DRINK_PRICE

    order_id = pickup_identifier()
    topping_message = f" with {', '.join(toppings)}" if toppings else ""
    drink_message = f" and {drink}" if drink else ""
    response = (
        f"Your {size} {pizza_type} pizza{topping_message}{drink_message} is confirmed. "
        f"The total price is {format_price(price)} euro.{discount_message} "
        f"Your pick-up identifier is {order_id}."
    )
    return {
        **state,
        "pizza_size": None,
        "pizza_type": None,
        "toppings": [],
        "drink": None,
        "response": response,
    }


def build_graph(parser_mode: str = "rule", model: str = "gpt-4o-mini", temperature: float = 0.0):
    graph = StateGraph(BotState)
    graph.add_node("parse", make_parser_node(parser_mode, model, temperature))
    graph.add_node("greet", greet)
    graph.add_node("hours", answer_hours)
    graph.add_node("menu", answer_menu)
    graph.add_node("price", answer_price)
    graph.add_node("order", handle_order)
    graph.add_node("cancel", cancel_order)
    graph.add_node("goodbye", say_goodbye)
    graph.add_node("fallback", fallback)

    graph.set_entry_point("parse")
    graph.add_conditional_edges(
        "parse",
        route_intent,
        {
            "greet": "greet",
            "hours": "hours",
            "menu": "menu",
            "price": "price",
            "order": "order",
            "cancel": "cancel",
            "goodbye": "goodbye",
            "fallback": "fallback",
        },
    )

    for node in ["greet", "hours", "menu", "price", "order", "cancel", "goodbye", "fallback"]:
        graph.add_edge(node, END)

    return graph.compile()


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="LangGraph pizzeria chatbot")
    parser.add_argument("--parser", choices=["rule", "openai", "ollama"], default="rule")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    app = build_graph(args.parser, args.model, args.temperature)
    state: BotState = {
        "pizza_size": None,
        "pizza_type": None,
        "toppings": [],
        "drink": None,
        "done": False,
    }

    print(f"Pizzeria bot ready. Parser={args.parser}, model={args.model}, temperature={args.temperature}. Type 'quit' to exit.")
    while not state.get("done", False):
        try:
            user_input = input("Your input -> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        state["user_input"] = user_input
        state = app.invoke(state)
        print(state["response"])


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph pizzeria chatbot")
    parser.add_argument("--chat", action="store_true", help="Run the command-line chatbot")
    args, remaining = parser.parse_known_args()

    if not args.chat:
        parser.print_help()
        return

    import sys

    sys.argv = [sys.argv[0], *remaining]
    run_cli()


if __name__ == "__main__":
    main()
