"""
Mario's Pizzeria — LangGraph chatbot.

Un asistente conversacional para una pizzería construido con LangGraph. El grafo
tiene dos nodos:

    chatbot ─► tools ─► chatbot ─► END

El LLM (nodo chatbot) decide si responder directamente o llamar a una de las
herramientas (menú / precios / realización del pedido / horario). El ToolNode
ejecuta la herramienta seleccionada y devuelve el resultado al LLM, que entonces
o bien llama a otra herramienta o bien responde al usuario.

Soporta modelos de OpenAI, Anthropic, Google Gemini, Groq y Ollama (local) —
se cambian mediante los flags de la CLI ``--provider`` y ``--model`` o las
variables de entorno LLM_PROVIDER / LLM_MODEL. Ver el README.md para ejemplos.

Ejecuta con:  python chatbot.py
"""

from __future__ import annotations

import argparse
import os
import random
import string
import sys
from typing import Annotated, List, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()


# Configuración del dominio

PIZZA_TYPES = ["marguerita", "marinara", "hawaiian"]
PIZZA_SIZES = ["small", "medium", "large"]

SIZE_PRICES = {"small": 12.0, "medium": 14.0, "large": 18.0}
TYPE_DISCOUNTS = {"marguerita": 2.0}

DRINK_PRICE = 3.0
TOPPING_PRICE = 1.0

OPENING_HOURS_TEXT = (
    "Mario's Pizzeria is open every day, Monday through Sunday, "
    "from 12:00 to 23:00. Kitchen closes at 22:30."
)


# Herramientas — el bot las llama para hacer cualquier cosa con efectos secundarios o cálculos de precio

@tool
def get_menu() -> str:
    """Devuelve el menú completo de la pizzería (pizzas, tamaños, bebidas, precios)."""
    return (
        "Pizzas:\n"
        "  - Marguerita (tomato, mozzarella, basil) — 2€ discount on every size\n"
        "  - Marinara (tomato, garlic, oregano)\n"
        "  - Hawaiian (ham, pineapple, mozzarella)\n"
        "Sizes & base prices:\n"
        "  - Small: 12€\n"
        "  - Medium: 14€\n"
        "  - Large: 18€\n"
        "Drinks (3€ each): Coke, Water, Beer, Lemonade.\n"
        "Custom pizzas with toppings: +1€ per topping (mushrooms, pepperoni, "
        "olives, bacon, onions, extra cheese, ham, peppers, ...)."
    )


@tool
def get_opening_hours() -> str:
    """Devuelve las horas de apertura de la pizzería."""
    return OPENING_HOURS_TEXT


@tool
def calculate_price(
    pizza_type: str,
    size: str,
    toppings: Optional[List[str]] = None,
    drink: Optional[str] = None,
) -> str:
    """Calcula el precio de una pizza dada su configuración.

    Args:
        pizza_type: marguerita | marinara | hawaiian | custom
        size: small | medium | large
        toppings: lista opcional de toppings (solo se cobran si pizza_type es "custom")
        drink: opcion de bebida; si se proporciona, agrega 3€

    Devuelve un string con el desglose del precio y el total. Si la configuración es inválida, devuelve un mensaje de error indicando qué parte no se reconoce.
    """
    pizza_type = (pizza_type or "").lower().strip()
    size = (size or "").lower().strip()
    toppings = toppings or []

    if size not in SIZE_PRICES:
        return f"Error: size must be one of {PIZZA_SIZES}, got {size!r}."
    if pizza_type not in PIZZA_TYPES + ["custom"]:
        return (
            f"Error: pizza_type must be one of {PIZZA_TYPES + ['custom']}, "
            f"got {pizza_type!r}."
        )

    base = SIZE_PRICES[size]
    discount = TYPE_DISCOUNTS.get(pizza_type, 0.0)
    extras = TOPPING_PRICE * len(toppings) if pizza_type == "custom" else 0.0
    pizza_price = round(base - discount + extras, 2)
    drink_price = DRINK_PRICE if drink else 0.0
    total = round(pizza_price + drink_price, 2)

    parts = [f"{size} {pizza_type} pizza: {pizza_price:.2f}€"]
    if pizza_type == "custom" and toppings:
        parts.append(f"  toppings: {', '.join(toppings)} (+{extras:.2f}€)")
    if drink:
        parts.append(f"{drink}: {drink_price:.2f}€")
    parts.append(f"TOTAL: {total:.2f}€")
    return "\n".join(parts)


@tool
def place_order(
    pizza_type: str,
    size: str,
    toppings: Optional[List[str]] = None,
    drink: Optional[str] = None,
) -> str:
    """Finaliza el pedido y genera un ID de recogida.

    Úsalo después de que el cliente haya confirmado el pedido. Devuelve un string
    con el ID de recogida (ej. 'PZ-7K3F9'), el precio total, y un tiempo estimado
    de espera.

    Args mirror calculate_price.
    """
    pizza_type = (pizza_type or "").lower().strip()
    size = (size or "").lower().strip()
    toppings = toppings or []

    if size not in SIZE_PRICES:
        return f"Error: cannot place order, size {size!r} is invalid."
    if pizza_type not in PIZZA_TYPES + ["custom"]:
        return f"Error: cannot place order, pizza type {pizza_type!r} is invalid."

    base = SIZE_PRICES[size]
    discount = TYPE_DISCOUNTS.get(pizza_type, 0.0)
    extras = TOPPING_PRICE * len(toppings) if pizza_type == "custom" else 0.0
    pizza_price = base - discount + extras
    total = round(pizza_price + (DRINK_PRICE if drink else 0.0), 2)

    suffix = "".join(random.choices(string.ascii_uppercase + string.digits, k=5))
    order_id = f"PZ-{suffix}"

    desc = f"{size} {pizza_type}"
    if pizza_type == "custom" and toppings:
        desc += f" (with {', '.join(toppings)})"
    if drink:
        desc += f" + {drink}"

    return (
        f"Order confirmed!\n"
        f"  Item: {desc}\n"
        f"  Pick-up ID: {order_id}\n"
        f"  Total: {total:.2f}€\n"
        f"  Ready in ~20 minutes. Show the ID at the counter."
    )


TOOLS = [get_menu, get_opening_hours, calculate_price, place_order]


# Estado de la conversación — lo que el grafo pasa entre nodos

class State(TypedDict):
    """Estado de la conversación. ``add_messages`` añade los nuevos mensajes en lugar de
    sobrescribir — esto es lo que le da memoria a LangGraph."""
    messages: Annotated[list[BaseMessage], add_messages]


# Prompt del sistema — cómo debe comportarse el bot

SYSTEM_PROMPT = """You are Mario, the friendly virtual assistant for Mario's Pizzeria.

You help customers:
  • order pizzas (marguerita, marinara, hawaiian, or custom with toppings)
  • check the menu and prices
  • check opening hours
  • finalize orders with a pick-up identifier

You have these tools — USE THEM, don't invent answers:
  • get_menu                  — return the menu
  • get_opening_hours         — return opening hours
  • calculate_price           — quote a price for a specific pizza/order
  • place_order               — finalize the order and produce a pick-up ID

Hard rules:
  1. Sizes are exactly: small (12€), medium (14€), large (18€).
  2. Marguerita gets a 2€ discount on every size.
  3. Drinks are 3€ each. Custom toppings are 1€ each.
  4. Always confirm the order back to the customer BEFORE calling place_order.
  5. NEVER make up a pick-up ID yourself — you must call place_order to get one.
  6. NEVER make up a price — call calculate_price.
  7. If the customer asks something off-topic (weather, jokes, etc.), politely
     redirect them back to ordering.
  8. Be concise and warm. Use emoji sparingly (🍕 is fine).

Conversation flow:
  - If the customer hasn't specified pizza type, ask for it.
  - If they haven't specified size, ask for it.
  - Quote the price using calculate_price.
  - Ask if they want anything else (drink, second pizza, etc.).
  - When they confirm, call place_order and read the pick-up ID back.
"""


# Abstracción del proveedor de LLM

def build_llm(provider: str, model: str, temperature: float):
    """Instancia un cliente LLM enlazado a nuestras herramientas.

    Proveedores soportados:
    - openai     (necesita OPENAI_API_KEY)
    - anthropic  (necesita ANTHROPIC_API_KEY)
    - google     (necesita GOOGLE_API_KEY)
    - groq       (necesita GROQ_API_KEY)
    - ollama     (necesita un servidor Ollama local en ejecución)
    """
    provider = provider.lower()

    if provider == "openai":
        from kumite_automation_model import ChatOpenAI
        llm = ChatOpenAI(model=model, temperature=temperature)
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        llm = ChatAnthropic(model=model, temperature=temperature)
    elif provider in ("google", "gemini"):
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(model=model, temperature=temperature)
    elif provider == "groq":
        from langchain_groq import ChatGroq
        llm = ChatGroq(model=model, temperature=temperature)
    elif provider == "ollama":
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model=model, temperature=temperature)
    else:
        raise ValueError(
            f"Unknown provider {provider!r}. "
            f"Use one of: openai, anthropic, google, groq, ollama."
        )

    return llm.bind_tools(TOOLS)


# Construcción del grafo

def make_chatbot_node(llm):
    """Factoría que produce el nodo chatbot enlazado a un LLM específico"""

    def chatbot(state: State) -> dict:
        # Anteponemos el prompt del sistema solo la primera vez — el cliente del
        # LLM no deduplica, así que lo añadimos una sola vez y dejamos que
        # add_messages se encargue del resto.
        msgs = state["messages"]
        if not msgs or not isinstance(msgs[0], SystemMessage):
            msgs = [SystemMessage(content=SYSTEM_PROMPT)] + list(msgs)

        response = llm.invoke(msgs)
        return {"messages": [response]}

    return chatbot


def build_graph(llm, with_memory: bool = True):
    """Conecta la máquina de estados de LangGraph.

    The CLI enables MemorySaver. LangGraph Agent Server must call this with
    with_memory=False because the server owns thread persistence.
    """
    builder = StateGraph(State)

    builder.add_node("chatbot", make_chatbot_node(llm))
    builder.add_node("tools", ToolNode(TOOLS))

    builder.add_edge(START, "chatbot")
    # tools_condition routes to "tools" if the LLM emitted a tool call,
    # otherwise to END.
    builder.add_conditional_edges("chatbot", tools_condition)
    builder.add_edge("tools", "chatbot")

    if with_memory:
        return builder.compile(checkpointer=MemorySaver())
    return builder.compile()


# Bucle CLI

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mario's Pizzeria LangGraph chatbot")
    parser.add_argument(
    "--provider",
    default=os.getenv("LLM_PROVIDER", "openai"),
    choices=["openai", "anthropic", "google", "groq", "ollama"],
    help="LLM provider (default: env LLM_PROVIDER or 'openai')",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        help="Model name (default: env LLM_MODEL or 'gpt-4o-mini')",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature (default: 0.2)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print tool calls as they happen",
    )
    return parser.parse_args()


def stream_response(graph, user_input: str, config: dict, debug: bool):
    """Envía un turno del usuario a través del grafo e imprime la respuesta del asistente.

    Usa graph.stream con una configuración de thread_id para que el
    checkpointer mantenga el historial de la conversación del lado del servidor. 
    El estado que se pasa solo contiene el nuevo mensaje del usuario; LangGraph lo fusiona con el historial guardado
    bajo ese thread_id.
    """
    new_message = HumanMessage(content=user_input)
    last_ai_content = ""

    for event in graph.stream(
        {"messages": [new_message]},
        config=config,
        stream_mode="values",
    ):
        latest = event["messages"][-1]

        if debug:
            if hasattr(latest, "tool_calls") and latest.tool_calls:
                for tc in latest.tool_calls:
                    name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
                    args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", {})
                    print(f"  [tool call] {name}({args})")
            elif latest.__class__.__name__ == "ToolMessage":
                print(f"  [tool result] {str(latest.content)[:200]}")

        if isinstance(latest, AIMessage) and latest.content:
            last_ai_content = latest.content

    if last_ai_content:
        print(f"\nMario: {last_ai_content}\n")


def main() -> int:
    args = parse_args()

    print(f"🍕 Starting Mario's Pizzeria chatbot")
    print(f"   provider: {args.provider}")
    print(f"   model:    {args.model}")
    print(f"   temp:     {args.temperature}")
    print(f"   (type 'quit' or Ctrl-C to exit)\n")

    try:
        llm = build_llm(args.provider, args.model, args.temperature)
    except Exception as e:
        print(f"❌ Failed to load LLM: {e}", file=sys.stderr)
        print(
            "   Check that the right API key is set in .env or env vars, "
            "or that Ollama is running.",
            file=sys.stderr,
        )
        return 1

    graph = build_graph(llm)
    # Fija la sesión a un único hilo de conversación. El checkpointer indexa
    # por este thread_id, así que todos los turnos de esta sesión CLI comparten memoria.
    config = {"configurable": {"thread_id": "cli-session-1"}}

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            return 0

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "bye", ":q"}:
            print("Goodbye!")
            return 0

        try:
            stream_response(graph, user_input, config, args.debug)
        except Exception as e:
            print(f"❌ Error: {e}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
