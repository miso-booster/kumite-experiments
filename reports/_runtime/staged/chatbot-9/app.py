import os
import random
import string
import json
import re
from typing import Annotated, Optional, TypedDict, List, Dict, Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from kumite_automation_model import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


load_dotenv()

MODEL = "llama-3.3-70b-versatile"
TEMPERATURE = "1.0"

VALID_SIZES = {
    "small": 12,
    "medium": 14,
    "large": 18,
}

VALID_TYPES = {
    "marguerita": -2,
    "marinara": 0,
    "hawaiian": 0,
    "custom": 0,
}

TYPE_SYNONYMS = {
    "margarita": "marguerita",
    "magarita": "marguerita",
    ",argarita": "marguerita",
    "argarita": "marguerita",
    "margherita": "marguerita",
    "margueritta": "marguerita",
    "marguerita": "marguerita",
    "marinara": "marinara",
    "hawaiian": "hawaiian",
    "hawaian": "hawaiian",
    "awaian": "hawaiian",
    "awaiian": "hawaiian",
    "hawaiia": "hawaiian",
    "hawaii": "hawaiian",
    "custom": "custom",
    "custon": "custom",
    "costom": "custom",
    "personalized": "custom",
    "personalised": "custom",
    "my own pizza": "custom",
    "create my own pizza": "custom",
}

VALID_TOPPINGS = {
    "cheese": 1.5,
    "extra cheese": 0.5,
    "mushrooms": 1.0,
    "olives": 1.5,
    "ham": 1.5,
    "bacon": 2.0,
    "pepperoni": 1.5,
    "onion": 1.0,
    "tomato": 1.0,
    "pineapple": 1.5,
    "chicken": 2.0,
    "tuna": 2.0,
}

TOPPING_SYNONYMS = {
    "chese": "cheese",
    "chesse": "cheese",
    "chees": "cheese",
    "mushroom": "mushrooms",
    "olive": "olives",
    "onions": "onion",
    "tomatoes": "tomato",
}

VALID_DRINKS = {
    "water": 2,
    "coke": 3,
    "cola": 3,
    "coca cola": 3,
    "fanta": 3,
    "beer": 4,
    "sprite": 3,
}

class PizzaInfo(BaseModel):
    intent: str = Field(
        description=(
            "User intent. Must be one of: order_pizza, order_drink, opening_hours, "
            "greeting, goodbye, affirm, deny, unknown."
        )
    )
    pizza_size: Optional[str] = Field(
        default=None,
        description="Pizza size: small, medium or large. Null if missing."
    )
    pizza_type: Optional[str] = Field(
        default=None,
        description="Pizza type: marguerita, marinara, hawaiian or custom. Null if missing."
    )
    toppings: Optional[List[str]] = Field(
        default=None,
        description="List of toppings requested by the user. Empty or null if missing."
    )
    drink: Optional[str] = Field(
        default=None,
        description="Drink requested by the user. Null if missing."
    )

class State(TypedDict):
    messages: Annotated[list, add_messages]

    pizza_size: Optional[str]
    pizza_type: Optional[str]
    toppings: List[str]
    drink: Optional[str]

    waiting_for: Optional[str]
    cart: List[Dict[str, Any]]

def clean_text(text: str) -> str:
    if text is None:
        return ""

    text = text.lower().strip()

    text = re.sub(r"[^\w\s,]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    polite_words = ["please", "thanks", "thank you", "pls"]
    for word in polite_words:
        text = text.replace(word, "")

    text = re.sub(r"\s+", " ", text).strip()
    return text


def user_says_yes(user_text: str) -> bool:
    text = clean_text(user_text)
    yes_words = [
        "yes",
        "yeah",
        "yep",
        "sure",
        "of course",
        "ok",
        "okay",
        "another",
        "more",
        "add more",
        "i want more",
        "i would like more",
    ]
    return any(word in text for word in yes_words)


def user_says_no(user_text: str) -> bool:
    text = clean_text(user_text)
    no_words = [
        "no",
        "nope",
        "no thanks",
        "that's all",
        "that is all",
        "nothing else",
        "finish",
        "done",
        "complete order",
        "checkout",
        "pay",
    ]
    return any(word in text for word in no_words)


def user_mentions_pizza_intent(user_text: str) -> bool:
    text = clean_text(user_text)
    pizza_words = [
        "pizza",
        "pizzas",
        "order",
        "make an order",
        "food",
        "eat",
        "custom pizza",
        "create my own pizza",
    ]
    return any(word in text for word in pizza_words)


def user_mentions_drink_intent(user_text: str) -> bool:
    text = clean_text(user_text)
    drink_words = [
        "drink",
        "drinks",
        "beverage",
        "something to drink",
    ]
    return any(word in text for word in drink_words)

def user_mentions_opening_hours(user_text: str) -> bool:
    text = clean_text(user_text)

    opening_words = [
        "opening hours",
        "open hours",
        "hours",
        "schedule",
        "timetable",
        "when do you open",
        "when are you open",
        "what time do you open",
        "what time you open",
        "when do you close",
        "what time do you close",
        "are you open",
        "do you open",
        "do you close",
        "close",
        "open",
    ]

    return any(word in text for word in opening_words)

def normalize_size(size: Optional[str]) -> Optional[str]:
    if not size:
        return None

    text = clean_text(size)

    for valid_size in VALID_SIZES:
        if valid_size in text:
            return valid_size

    return None


def normalize_type(pizza_type: Optional[str]) -> Optional[str]:
    if not pizza_type:
        return None

    text = clean_text(pizza_type)

    if text in TYPE_SYNONYMS:
        return TYPE_SYNONYMS[text]

    for synonym, canonical in TYPE_SYNONYMS.items():
        if synonym in text:
            return canonical

    for valid_type in VALID_TYPES:
        if valid_type in text:
            return valid_type

    return None


def normalize_drink(drink: Optional[str]) -> Optional[str]:
    if not drink:
        return None

    text = clean_text(drink)

    for valid_drink in VALID_DRINKS:
        if valid_drink in text:
            if valid_drink in ["cola", "coca cola"]:
                return "coke"
            return valid_drink

    return None


def extract_toppings_from_text(user_text: str) -> List[str]:
    text = clean_text(user_text)
    detected_toppings = []

    for wrong_spelling, canonical in TOPPING_SYNONYMS.items():
        if wrong_spelling in text and canonical not in detected_toppings:
            detected_toppings.append(canonical)

    for topping in VALID_TOPPINGS:
        if topping in text and topping not in detected_toppings:
            detected_toppings.append(topping)

    return detected_toppings

def parse_topping_candidates(user_text: str) -> List[str]:
    text = clean_text(user_text)

    text = text.replace("i want", "")
    text = text.replace("i would like", "")
    text = text.replace("with", "")
    text = text.replace("toppings", "")
    text = text.replace("topping", "")

    parts = re.split(r",|\band\b", text)

    candidates = []
    for part in parts:
        candidate = part.strip()
        if candidate:
            candidates.append(candidate)

    return candidates


def split_valid_and_invalid_toppings(user_text: str):
    candidates = parse_topping_candidates(user_text)

    valid = []
    invalid = []

    for candidate in candidates:
        candidate_clean = clean_text(candidate)

        if candidate_clean in TOPPING_SYNONYMS:
            canonical = TOPPING_SYNONYMS[candidate_clean]
            if canonical not in valid:
                valid.append(canonical)
            continue

        if candidate_clean in VALID_TOPPINGS:
            if candidate_clean not in valid:
                valid.append(candidate_clean)
            continue

        matched = False

        for topping in VALID_TOPPINGS:
            if candidate_clean == topping:
                if topping not in valid:
                    valid.append(topping)
                matched = True
                break

        if not matched:
            invalid.append(candidate_clean)

    return valid, invalid


def extract_values_from_text(user_text: str):
    text = clean_text(user_text)

    detected_size = None
    detected_type = None
    detected_drink = None

    for size in VALID_SIZES:
        if size in text:
            detected_size = size
            break

    for synonym, canonical in TYPE_SYNONYMS.items():
        if synonym in text:
            detected_type = canonical
            break

    if detected_type is None:
        for pizza_type in VALID_TYPES:
            if pizza_type in text:
                detected_type = pizza_type
                break

    for drink in VALID_DRINKS:
        if drink in text:
            if drink in ["cola", "coca cola"]:
                detected_drink = "coke"
            else:
                detected_drink = drink
            break

    detected_toppings = extract_toppings_from_text(text)

    return detected_size, detected_type, detected_toppings, detected_drink

def generate_pickup_id() -> str:
    return "PZ-" + "".join(random.choices(string.ascii_uppercase + string.digits, k=5))


def calculate_pizza_price(pizza_size: str, pizza_type: str, toppings: List[str]) -> float:
    base_price = VALID_SIZES[pizza_size]

    if pizza_type == "custom":
        toppings_price = sum(VALID_TOPPINGS.get(topping, 0) for topping in toppings)
        return base_price + toppings_price

    discount = VALID_TYPES.get(pizza_type, 0)
    return base_price + discount


def calculate_drink_price(drink: Optional[str]) -> float:
    if not drink:
        return 0
    return VALID_DRINKS.get(drink, 0)


def format_price(price: float) -> str:
    if float(price).is_integer():
        return str(int(price))
    return f"{price:.2f}"


def add_pizza_to_cart(
    cart: List[Dict[str, Any]],
    pizza_size: str,
    pizza_type: str,
    toppings: List[str],
) -> List[Dict[str, Any]]:
    price = calculate_pizza_price(pizza_size, pizza_type, toppings)

    item = {
        "kind": "pizza",
        "pizza_size": pizza_size,
        "pizza_type": pizza_type,
        "toppings": toppings,
        "price": price,
    }

    return cart + [item]


def add_drink_to_cart(
    cart: List[Dict[str, Any]],
    drink: str,
) -> List[Dict[str, Any]]:
    price = calculate_drink_price(drink)

    item = {
        "kind": "drink",
        "drink": drink,
        "price": price,
    }

    return cart + [item]


def describe_cart_item(item: Dict[str, Any]) -> str:
    if item["kind"] == "drink":
        return f"one {item['drink']} ({format_price(item['price'])} euros)"

    pizza_size = item["pizza_size"]
    pizza_type = item["pizza_type"]

    if pizza_type == "custom":
        toppings = item.get("toppings", [])
        toppings_text = ", ".join(toppings) if toppings else "no toppings"
        return (
            f"one {pizza_size} custom pizza with {toppings_text} "
            f"({format_price(item['price'])} euros)"
        )

    return (
        f"one {pizza_size} {pizza_type} pizza "
        f"({format_price(item['price'])} euros)"
    )


def describe_cart(cart: List[Dict[str, Any]]) -> str:
    if not cart:
        return "Your cart is empty."

    lines = []
    total = 0

    for index, item in enumerate(cart, start=1):
        lines.append(f"{index}. {describe_cart_item(item)}")
        total += item["price"]

    return "\n".join(lines) + f"\nTotal: {format_price(total)} euros"


def finish_order(cart: List[Dict[str, Any]]) -> str:
    if not cart:
        return "You have not ordered anything yet. You can order a pizza or a drink."

    pickup_id = generate_pickup_id()
    summary = describe_cart(cart)

    return (
        f"Your final order is confirmed:\n"
        f"{summary}\n"
        f"Your pick-up identifier is {pickup_id}."
    )

def get_llm(model_name=MODEL, temperature=TEMPERATURE):
    return ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name=model_name,
        temperature=temperature,
    )


def extract_info_with_llm(
    user_text: str,
    model_name=MODEL,
    temperature=TEMPERATURE,
) -> PizzaInfo:
    llm = get_llm(model_name=model_name, temperature=temperature)

    system_prompt = """
You are an information extraction module for a pizzeria chatbot.
Extract the user's intent and pizza information.

Valid intents:
- order_pizza
- order_drink
- opening_hours
- greeting
- goodbye
- affirm
- deny
- unknown

Valid pizza sizes:
- small
- medium
- large

Valid pizza types:
- marguerita
- marinara
- hawaiian
- custom

Valid toppings:
- cheese
- extra cheese
- mushrooms
- olives
- ham
- bacon
- pepperoni
- onion
- tomato
- pineapple
- chicken
- tuna

Valid drinks:
- water
- coke
- fanta
- beer
- sprite

Return only valid JSON with these keys:
intent, pizza_size, pizza_type, toppings, drink.

Rules:
- If the user asks when the shop opens, closes, or asks about the schedule, use intent = "opening_hours".
- If the user wants to create their own pizza, use pizza_type = "custom".
- If the user mentions toppings, include them in the toppings list.
- If the user asks for a drink but does not specify which drink, set drink to null.
- If the user asks for a pizza but does not specify the type or size, set the missing fields to null.
- Never choose a default drink, pizza type, pizza size or topping.
- If a field is missing, use null.
- If toppings are missing, use an empty list or null.
- Do not invent values.
"""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_text),
    ])

    raw = response.content.strip()
    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        data = json.loads(raw)
        return PizzaInfo(**data)
    except Exception:
        return PizzaInfo(
            intent="unknown",
            pizza_size=None,
            pizza_type=None,
            toppings=[],
            drink=None,
        )

def chatbot_node(state: State):
    last_message = state["messages"][-1].content

    info = extract_info_with_llm(last_message)

    current_size = state.get("pizza_size")
    current_type = state.get("pizza_type")
    current_toppings = state.get("toppings") or []
    current_drink = state.get("drink")
    waiting_for = state.get("waiting_for")
    cart = state.get("cart") or []

    text_size, text_type, text_toppings, text_drink = extract_values_from_text(last_message)
    invalid_toppings = []

    new_size = (
        text_size
        or normalize_size(info.pizza_size)
        or current_size
    )

    new_type = (
        text_type
        or normalize_type(info.pizza_type)
        or current_type
    )

    llm_toppings = info.toppings or []
    normalized_llm_toppings = []
    for topping in llm_toppings:
        topping_clean = clean_text(topping)
        if topping_clean in VALID_TOPPINGS:
            normalized_llm_toppings.append(topping_clean)

    if waiting_for == "toppings":
        valid_user_toppings, invalid_toppings = split_valid_and_invalid_toppings(last_message)

        new_toppings = list(dict.fromkeys(
            current_toppings + valid_user_toppings
        ))
    else:
        new_toppings = list(dict.fromkeys(
            current_toppings + text_toppings + normalized_llm_toppings
        ))

    llm_drink = normalize_drink(info.drink)

    if text_drink:
        new_drink = text_drink
    elif user_mentions_drink_intent(last_message) and llm_drink and llm_drink in clean_text(last_message):
        new_drink = llm_drink
    else:
        new_drink = current_drink

    if info.intent == "goodbye":
        return {
            "messages": [AIMessage(content="Goodbye! Have a nice day.")],
            "pizza_size": None,
            "pizza_type": None,
            "toppings": [],
            "drink": None,
            "waiting_for": None,
            "cart": cart,
        }

    if info.intent == "opening_hours" or user_mentions_opening_hours(last_message):
        return {
            "messages": [AIMessage(content="We are open every day from 12:00 to 23:00.")],
            "pizza_size": new_size,
            "pizza_type": new_type,
            "toppings": new_toppings,
            "drink": new_drink,
            "waiting_for": waiting_for,
            "cart": cart,
        }

    if info.intent == "greeting" and not user_mentions_pizza_intent(last_message) and not user_mentions_drink_intent(last_message):
        answer = (
            "Hello! Welcome to the pizzeria. You can order a pizza, "
            "create a custom pizza, order a drink or ask about our opening hours."
        )

        return {
            "messages": [AIMessage(content=answer)],
            "pizza_size": None,
            "pizza_type": None,
            "toppings": [],
            "drink": None,
            "waiting_for": None,
            "cart": cart,
        }

    if waiting_for == "add_more" and user_says_no(last_message):
        answer = finish_order(cart)

        return {
            "messages": [AIMessage(content=answer)],
            "pizza_size": None,
            "pizza_type": None,
            "toppings": [],
            "drink": None,
            "waiting_for": None,
            "cart": [],
        }

    if waiting_for == "add_more" and user_says_yes(last_message):
        if user_mentions_drink_intent(last_message):
            answer = "What drink would you like? We have water, coke, fanta, beer and sprite."

            return {
                "messages": [AIMessage(content=answer)],
                "pizza_size": None,
                "pizza_type": None,
                "toppings": [],
                "drink": None,
                "waiting_for": "drink",
                "cart": cart,
            }

        if user_mentions_pizza_intent(last_message):
            answer = (
                "What type of pizza would you like? "
                "We have marguerita, marinara, hawaiian, or you can choose a custom pizza."
            )

            return {
                "messages": [AIMessage(content=answer)],
                "pizza_size": None,
                "pizza_type": None,
                "toppings": [],
                "drink": None,
                "waiting_for": "pizza_type",
                "cart": cart,
            }

        answer = "Would you like to add a pizza or a drink?"

        return {
            "messages": [AIMessage(content=answer)],
            "pizza_size": None,
            "pizza_type": None,
            "toppings": [],
            "drink": None,
            "waiting_for": "choose_next_item",
            "cart": cart,
        }

    if waiting_for == "choose_next_item":
        if user_mentions_drink_intent(last_message):
            return {
                "messages": [AIMessage(content="What drink would you like? We have water, coke, fanta, beer and sprite.")],
                "pizza_size": None,
                "pizza_type": None,
                "toppings": [],
                "drink": None,
                "waiting_for": "drink",
                "cart": cart,
            }

        if user_mentions_pizza_intent(last_message) or info.intent == "order_pizza":
            return {
                "messages": [AIMessage(content="What type of pizza would you like? We have marguerita, marinara, hawaiian, or you can choose a custom pizza.")],
                "pizza_size": None,
                "pizza_type": None,
                "toppings": [],
                "drink": None,
                "waiting_for": "pizza_type",
                "cart": cart,
            }

        if user_says_no(last_message):
            answer = finish_order(cart)

            return {
                "messages": [AIMessage(content=answer)],
                "pizza_size": None,
                "pizza_type": None,
                "toppings": [],
                "drink": None,
                "waiting_for": None,
                "cart": [],
            }

        return {
            "messages": [AIMessage(content="Please choose pizza or drink.")],
            "pizza_size": None,
            "pizza_type": None,
            "toppings": [],
            "drink": None,
            "waiting_for": "choose_next_item",
            "cart": cart,
        }

    drink_intent_detected = (
        info.intent == "order_drink"
        or user_mentions_drink_intent(last_message)
        or waiting_for == "drink"
    )

    if drink_intent_detected:
        if not new_drink:
            answer = "What drink would you like? We have water, coke, fanta, beer and sprite."

            return {
                "messages": [AIMessage(content=answer)],
                "pizza_size": None,
                "pizza_type": None,
                "toppings": [],
                "drink": None,
                "waiting_for": "drink",
                "cart": cart,
            }

        updated_cart = add_drink_to_cart(cart, new_drink)

        answer = (
            f"Added to your order: one {new_drink} "
            f"({format_price(calculate_drink_price(new_drink))} euros).\n"
            f"Would you like to add anything else?"
        )

        return {
            "messages": [AIMessage(content=answer)],
            "pizza_size": None,
            "pizza_type": None,
            "toppings": [],
            "drink": None,
            "waiting_for": "add_more",
            "cart": updated_cart,
        }

    is_pizza_flow = (
        info.intent == "order_pizza"
        or user_mentions_pizza_intent(last_message)
        or new_size
        or new_type
        or current_size
        or current_type
        or waiting_for in ["pizza_type", "pizza_size", "toppings"]
    )

    if is_pizza_flow:
        if not new_type:
            answer = (
                "What type of pizza would you like? "
                "We have marguerita, marinara, hawaiian, or you can choose a custom pizza."
            )

            return {
                "messages": [AIMessage(content=answer)],
                "pizza_size": new_size,
                "pizza_type": None,
                "toppings": new_toppings,
                "drink": None,
                "waiting_for": "pizza_type",
                "cart": cart,
            }

        if new_type == "custom" and not new_toppings:
            if invalid_toppings:
                invalid_text = ", ".join(invalid_toppings)
                answer = (
                    f"Sorry, we do not have these toppings: {invalid_text}. "
                    "Available toppings are cheese, mushrooms, olives, ham, bacon, pepperoni, "
                    "onion, tomato, pineapple, chicken and tuna. "
                    "Which toppings would you like?"
                )
            else:
                answer = (
                    "Which toppings would you like? "
                    "Available toppings are cheese, mushrooms, olives, ham, bacon, pepperoni, "
                    "onion, tomato, pineapple, chicken and tuna."
                )

            return {
                "messages": [AIMessage(content=answer)],
                "pizza_size": new_size,
                "pizza_type": new_type,
                "toppings": [],
                "drink": None,
                "waiting_for": "toppings",
                "cart": cart,
            }

        if not new_size:
            if invalid_toppings:
                invalid_text = ", ".join(invalid_toppings)
                valid_text = ", ".join(new_toppings)

                answer = (
                    f"We have added these toppings: {valid_text}. "
                    f"However, we do not have these toppings: {invalid_text}. "
                    "What size would you like? Small, medium or large?"
                )
            else:
                answer = "What size would you like? Small, medium or large?"

            return {
                "messages": [AIMessage(content=answer)],
                "pizza_size": None,
                "pizza_type": new_type,
                "toppings": new_toppings,
                "drink": None,
                "waiting_for": "pizza_size",
                "cart": cart,
            }

        pizza_price = calculate_pizza_price(new_size, new_type, new_toppings)
        updated_cart = add_pizza_to_cart(cart, new_size, new_type, new_toppings)

        if new_type == "custom":
            toppings_text = ", ".join(new_toppings)
            pizza_description = f"one {new_size} custom pizza with {toppings_text}"
        else:
            pizza_description = f"one {new_size} {new_type} pizza"

        answer = (
            f"Added to your order: {pizza_description} "
            f"({format_price(pizza_price)} euros).\n"
            f"Would you like to add anything else?"
        )

        return {
            "messages": [AIMessage(content=answer)],
            "pizza_size": None,
            "pizza_type": None,
            "toppings": [],
            "drink": None,
            "waiting_for": "add_more",
            "cart": updated_cart,
        }

    answer = (
        "Sorry, I can help you order a pizza, create a custom pizza, "
        "order a drink or answer questions about our opening hours."
    )

    return {
        "messages": [AIMessage(content=answer)],
        "pizza_size": None,
        "pizza_type": None,
        "toppings": [],
        "drink": None,
        "waiting_for": waiting_for,
        "cart": cart,
    }

def build_graph():
    graph = StateGraph(State)
    graph.add_node("chatbot", chatbot_node)
    graph.add_edge(START, "chatbot")
    graph.add_edge("chatbot", END)
    return graph.compile()


def main():
    graph = build_graph()

    state = {
        "messages": [],
        "pizza_size": None,
        "pizza_type": None,
        "toppings": [],
        "drink": None,
        "waiting_for": None,
        "cart": [],
    }

    print("Pizzeria chatbot is running. Type 'q' to quit.")

    while True:
        user_input = input("User: ")

        if user_input.lower() in ["q", "quit", "exit"]:
            print("Assistant: Goodbye!")
            break

        state["messages"].append(HumanMessage(content=user_input))
        state = graph.invoke(state)

        print("Assistant:", state["messages"][-1].content)


if __name__ == "__main__":
    main()