from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass

from src.pizzeria_bot import build_graph


@dataclass
class TestCase:
    name: str
    turns: list[str]
    expected_fragments: list[str]


TEST_CASES = [
    TestCase(
        name="complete_discount_order",
        turns=["I want a small marguerita pizza"],
        expected_fragments=["small marguerita", "10 euro", "pick-up identifier"],
    ),
    TestCase(
        name="shortcut_order",
        turns=["pizza", "s", "mg"],
        expected_fragments=["small marguerita", "10 euro", "pick-up identifier"],
    ),
    TestCase(
        name="large_hawaiian_order",
        turns=["I want to order a pizza", "l", "h"],
        expected_fragments=["large hawaiian", "18 euro", "pick-up identifier"],
    ),
    TestCase(
        name="opening_hours",
        turns=["what time do you open?"],
        expected_fragments=["Monday to Friday", "Saturday to Sunday"],
    ),
    TestCase(
        name="price_question",
        turns=["what are your prices?"],
        expected_fragments=["12 euro", "14 euro", "18 euro"],
    ),
    TestCase(
        name="menu_question",
        turns=["what is on the menu?"],
        expected_fragments=["marguerita", "Toppings", "Drinks"],
    ),
    TestCase(
        name="custom_topping_order",
        turns=["I want a medium custom pizza with mushrooms and olives"],
        expected_fragments=["medium custom", "mushrooms, olives", "16 euro", "pick-up identifier"],
    ),
    TestCase(
        name="drink_order",
        turns=["I want a large hawaiian pizza with coke"],
        expected_fragments=["large hawaiian", "coke", "20.50 euro", "pick-up identifier"],
    ),
]


def run_case(parser_mode: str, model: str, temperature: float, case: TestCase) -> tuple[bool, float, str]:
    app = build_graph(parser_mode, model, temperature)
    state = {"pizza_size": None, "pizza_type": None, "toppings": [], "drink": None, "done": False}
    started = time.perf_counter()
    response = ""

    for turn in case.turns:
        state["user_input"] = turn
        state = app.invoke(state)
        response = state["response"]

    elapsed = time.perf_counter() - started
    normalized_response = re.sub(r"\s+", " ", response.lower())
    passed = all(fragment.lower() in normalized_response for fragment in case.expected_fragments)
    return passed, elapsed, response


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LangGraph pizzeria bot experiments")
    parser.add_argument("--parser", choices=["rule", "openai", "ollama"], default="rule")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    passed_count = 0
    total_time = 0.0

    for case in TEST_CASES:
        passed, elapsed, response = run_case(args.parser, args.model, args.temperature, case)
        total_time += elapsed
        passed_count += int(passed)
        status = "PASS" if passed else "FAIL"
        print(f"{status} {case.name}: {elapsed:.3f}s -> {response}")

    accuracy = passed_count / len(TEST_CASES)
    avg_time = total_time / len(TEST_CASES)
    print(f"\nParser={args.parser} model={args.model} temperature={args.temperature}")
    print(f"Accuracy={accuracy:.2%}")
    print(f"Average time={avg_time:.3f}s")


if __name__ == "__main__":
    main()
