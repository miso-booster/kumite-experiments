"""
Tools del agente.
"""
import random
import string
from typing import Literal, List, Optional
from langchain_core.tools import tool


PRICE_TABLE = {"small": 12, "medium": 14, "large": 18}
DISCOUNT_PIZZA = "margherita"
DISCOUNT_AMOUNT = 2
PIZZA_TYPES = ("margherita", "marinara", "hawaiian")
PIZZA_SIZES = ("small", "medium", "large")
TOPPING_PRICE = 1.5
AVAILABLE_TOPPINGS = ("extra_cheese", "mushrooms", "olives", "peppers", "onions", "ham")
DRINK_PRICES = {"cola": 3.0, "water": 2.0, "beer": 4.0, "orange_juice": 3.5}


MENU_TEXT = {
    "es": "Pizzas: Margherita | Marinara | Hawaiana\nPequena 12 EUR, Mediana 14 EUR, Grande 18 EUR\nMargherita -2 EUR de descuento\nToppings (+1.5 EUR): queso extra, champinones, aceitunas, pimientos, cebolla, jamon\nBebidas: Coca-Cola 3 EUR, Agua 2 EUR, Cerveza 4 EUR, Zumo de naranja 3.5 EUR",
    "zh": "披萨:玛格丽特 | 玛丽娜拉 | 夏威夷\n小 12 EUR, 中 14 EUR, 大 18 EUR\n玛格丽特立减 2 EUR\n配料(每加 1.5 EUR):加芝士、蘑菇、橄榄、辣椒、洋葱、火腿\n饮料:可乐 3 EUR, 水 2 EUR, 啤酒 4 EUR, 橙汁 3.5 EUR",
    "en": "Pizzas: Margherita | Marinara | Hawaiian\nSmall 12 EUR, Medium 14 EUR, Large 18 EUR\nMargherita -2 EUR discount\nToppings (+1.5 EUR): extra cheese, mushrooms, olives, peppers, onions, ham\nDrinks: Coca-Cola 3 EUR, Water 2 EUR, Beer 4 EUR, Orange juice 3.5 EUR",
}

HOURS_TEXT = {
    "es": "Lunes-Jueves 12:00-23:00, Viernes-Sabado 12:00-24:00, Domingo 13:00-22:00",
    "zh": "周一至周四 12:00-23:00, 周五至周六 12:00-24:00, 周日 13:00-22:00",
    "en": "Mon-Thu 12:00-23:00, Fri-Sat 12:00-24:00, Sun 13:00-22:00",
}

PIZZA_NAME_I18N = {
    "margherita": {"es": "Margherita", "zh": "玛格丽特", "en": "Margherita"},
    "marinara":   {"es": "Marinara",   "zh": "玛丽娜拉", "en": "Marinara"},
    "hawaiian":   {"es": "Hawaiana",   "zh": "夏威夷",  "en": "Hawaiian"},
}

SIZE_NAME_I18N = {
    "small":  {"es": "pequena", "zh": "小份", "en": "Small"},
    "medium": {"es": "mediana", "zh": "中份", "en": "Medium"},
    "large":  {"es": "grande",  "zh": "大份", "en": "Large"},
}

TOPPING_NAME_I18N = {
    "extra_cheese": {"es": "queso extra", "zh": "加芝士",  "en": "extra cheese"},
    "mushrooms":    {"es": "champinones", "zh": "蘑菇",   "en": "mushrooms"},
    "olives":       {"es": "aceitunas",   "zh": "橄榄",   "en": "olives"},
    "peppers":      {"es": "pimientos",   "zh": "辣椒",   "en": "peppers"},
    "onions":       {"es": "cebolla",     "zh": "洋葱",   "en": "onions"},
    "ham":          {"es": "jamon extra", "zh": "加火腿", "en": "ham"},
}

DRINK_NAME_I18N = {
    "cola":         {"es": "Coca-Cola",       "zh": "可乐", "en": "Coca-Cola"},
    "water":        {"es": "agua",            "zh": "水",  "en": "water"},
    "beer":         {"es": "cerveza",         "zh": "啤酒", "en": "beer"},
    "orange_juice": {"es": "zumo de naranja", "zh": "橙汁", "en": "orange juice"},
}

ORDER_TEMPLATE_PIZZA = {
    "es": "Pedido confirmado!\n1 x {size} {pizza}{toppings_line}\nTotal: {price} EUR{discount_note}\nCodigo de recogida: {pickup_id}\nLista en unos 20 minutos.",
    "zh": "订单已确认!\n1 个 {size}{pizza} 披萨{toppings_line}\n总价:{price} EUR{discount_note}\n取餐码:{pickup_id}\n约 20 分钟后可取餐。",
    "en": "Order confirmed!\n1 x {size} {pizza}{toppings_line}\nTotal: {price} EUR{discount_note}\nPickup code: {pickup_id}\nReady in ~20 min.",
}

DRINK_TEMPLATE = {
    "es": "{qty} x {drink} - {price} EUR\nCodigo: {pickup_id}",
    "zh": "{qty} 份 {drink} - {price} EUR\n取餐码:{pickup_id}",
    "en": "{qty} x {drink} - {price} EUR\nCode: {pickup_id}",
}

DISCOUNT_NOTE_I18N = {
    "es": " (incluye 2 EUR de descuento Margherita)",
    "zh": " (含 2 EUR 玛格丽特折扣)",
    "en": " (incl. 2 EUR Margherita discount)",
}

WITH_PREFIX_I18N = {"es": " con ", "zh": " 加 ", "en": " with "}


def _calculate_pizza_price(size, pizza_type, toppings):
    base = PRICE_TABLE.get(size, 0)
    if pizza_type == DISCOUNT_PIZZA:
        base -= DISCOUNT_AMOUNT
    base += len(toppings) * TOPPING_PRICE
    return round(base, 2)


def _generate_pickup_id():
    chars = string.ascii_uppercase + string.digits
    return "".join(random.choices(chars, k=6))


def _format_toppings(toppings, language):
    if not toppings:
        return ""
    names = [TOPPING_NAME_I18N[t][language] for t in toppings if t in TOPPING_NAME_I18N]
    if not names:
        return ""
    sep = "、" if language == "zh" else ", "
    return WITH_PREFIX_I18N[language] + sep.join(names)


@tool
def submit_order(
    size: Literal["small", "medium", "large"],
    pizza_type: Literal["margherita", "marinara", "hawaiian"],
    toppings: Optional[List[str]] = None,
    language: Literal["es", "zh", "en"] = "es",
) -> str:
    """Submit a pizza order. Returns confirmation with price + pickup code.

    Valid toppings: extra_cheese, mushrooms, olives, peppers, onions, ham.
    Each topping adds 1.5 EUR.
    """
    if size not in PIZZA_SIZES:
        return f"ERROR: invalid size '{size}'."
    if pizza_type not in PIZZA_TYPES:
        return f"ERROR: invalid type '{pizza_type}'."
    if language not in ("es", "zh", "en"):
        language = "es"

    toppings = toppings or []
    toppings = [t for t in toppings if t in AVAILABLE_TOPPINGS]

    price = _calculate_pizza_price(size, pizza_type, toppings)
    pickup_id = _generate_pickup_id()

    return ORDER_TEMPLATE_PIZZA[language].format(
        size=SIZE_NAME_I18N[size][language],
        pizza=PIZZA_NAME_I18N[pizza_type][language],
        toppings_line=_format_toppings(toppings, language),
        price=price,
        discount_note=DISCOUNT_NOTE_I18N[language] if pizza_type == DISCOUNT_PIZZA else "",
        pickup_id=pickup_id,
    )


@tool
def order_drink(
    drink: Literal["cola", "water", "beer", "orange_juice"],
    quantity: int = 1,
    language: Literal["es", "zh", "en"] = "es",
) -> str:
    """Order one or more drinks. Returns confirmation with price + pickup code."""
    if drink not in DRINK_PRICES:
        return f"ERROR: drink not available '{drink}'."
    if quantity < 1:
        quantity = 1
    if language not in ("es", "zh", "en"):
        language = "es"

    total = round(DRINK_PRICES[drink] * quantity, 2)
    pickup = _generate_pickup_id()
    name = DRINK_NAME_I18N[drink][language]

    return DRINK_TEMPLATE[language].format(qty=quantity, drink=name, price=total, pickup_id=pickup)


@tool
def get_menu(language: Literal["es", "zh", "en"] = "es") -> str:
    """Return the full menu (pizzas + toppings + drinks)."""
    return MENU_TEXT.get(language, MENU_TEXT["es"])


@tool
def get_opening_hours(language: Literal["es", "zh", "en"] = "es") -> str:
    """Return the opening hours."""
    return HOURS_TEXT.get(language, HOURS_TEXT["es"])


ALL_TOOLS = [submit_order, order_drink, get_menu, get_opening_hours]
