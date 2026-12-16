from __future__ import annotations

import random
import re
from typing import Optional


BASE_PRICES = {
    "small": 12,
    "medium": 14,
    "large": 18,
}

PIZZA_TYPES = {"marguerita", "marinara", "hawaiian"}

PIZZA_SYNONYMS = {
    "marguerita": "marguerita",
    "margueritta": "marguerita",
    "margherita": "marguerita",
    "margarita": "marguerita",
    "margaritta": "marguerita",
    "marinara": "marinara",
    "hawaiian": "hawaiian",
    "hawaii": "hawaiian",
}


def normalize_text(text: object) -> str:
    return re.sub(r"[^a-z\s]", " ", str(text).lower())


def normalize_size(text: object) -> Optional[str]:
    words = normalize_text(text).split()
    for word in words:
        if word in BASE_PRICES:
            return word
    return None


def normalize_pizza_type(text: object) -> Optional[str]:
    normalized = normalize_text(text)
    compact = normalized.replace(" ", "")
    for spelling, canonical in PIZZA_SYNONYMS.items():
        if spelling in normalized.split() or spelling in compact:
            return canonical
    return None


def calculate_price(size: str, pizza_type: str) -> int:
    price = BASE_PRICES[size]
    if pizza_type == "marguerita":
        price -= 2
    return price


def generate_pickup_id() -> str:
    return f"PZ-{random.randint(1000, 9999)}"


def get_opening_hours() -> str:
    return "Monday to Saturday 11:00-22:00; Sunday closed."


def looks_like_change_order(text: str) -> bool:
    normalized = normalize_text(text)
    words = set(normalized.split())
    has_order_value = bool(normalize_size(text) or normalize_pizza_type(text))
    return bool(
        words & {"actually", "instead", "change", "switch"}
        or ("make" in words and has_order_value)
        or ("but" in words and has_order_value)
    )


def heuristic_intent(text: str) -> str:
    normalized = normalize_text(text)
    words = set(normalized.split())
    compact = " ".join(normalized.split())

    if words & {"hello", "hi", "hey"}:
        return "greet"
    if words & {"bye", "goodbye"}:
        return "goodbye"
    if compact in {"ok", "okay", "thanks", "thank you"}:
        return "affirm"
    if (
        "new order" in compact
        or "next customer" in compact
        or "start over" in compact
        or "reset" in words
        or "again" in words
        or "another" in words
    ):
        return "reset_order"
    if "open" in words or "close" in words or "hours" in words or "sunday" in words:
        return "ask_opening_hours"
    if "price" in words or "cost" in words or "much" in words:
        return "ask_price"
    if looks_like_change_order(text):
        return "change_order"
    if "pizza" in words or normalize_size(text) or normalize_pizza_type(text):
        return "order_pizza"
    return "fallback"
