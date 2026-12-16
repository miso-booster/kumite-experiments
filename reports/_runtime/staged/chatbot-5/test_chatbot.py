"""
Test harness for the LangGraph pizzeria chatbot.

Runs a list of scripted scenarios end-to-end against the graph, checking that:
  • the bot calls the right tools
  • the final response contains the expected substrings
  • no scenario crashes

Usage:
    python test_chatbot.py                       # default provider
    python test_chatbot.py --provider anthropic --model claude-3-5-haiku-latest
    python test_chatbot.py --provider ollama --model llama3.2
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass, field
from typing import List

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from chatbot import build_graph, build_llm

load_dotenv()


@dataclass
class Scenario:
    name: str
    turns: List[str]
    expected_substrings: List[str] = field(default_factory=list)
    expected_tools: List[str] = field(default_factory=list)


SCENARIOS: List[Scenario] = [
    Scenario(
        name="Opening hours",
        turns=["What are your opening hours?"],
        expected_substrings=["12:00", "23:00"],
        expected_tools=["get_opening_hours"],
    ),
    Scenario(
        name="Menu lookup",
        turns=["show me the menu"],
        expected_substrings=["Marguerita", "Marinara", "Hawaiian"],
        expected_tools=["get_menu"],
    ),
    Scenario(
        name="One-shot order with discount",
        turns=[
            "I'd like a large marguerita please",
            "no that's all, place the order",
        ],
        expected_substrings=["16", "PZ-"],   # 18 - 2 discount = 16
        expected_tools=["calculate_price", "place_order"],
    ),
    Scenario(
        name="Multi-turn slot filling",
        turns=[
            "I want a pizza",
            "marinara",
            "medium",
            "no thanks, that's all",
        ],
        expected_substrings=["14", "PZ-"],
        expected_tools=["calculate_price", "place_order"],
    ),
    Scenario(
        name="Order with drink",
        turns=[
            "small hawaiian please",
            "yes, add a coke",
            "that's it, finalize",
        ],
        expected_substrings=["15", "PZ-"],   # 12 + 3 = 15
        expected_tools=["calculate_price", "place_order"],
    ),
    Scenario(
        name="Custom pizza",
        turns=[
            "I want a custom pizza with mushrooms and pepperoni, large",
            "yes that's it, place it",
        ],
        expected_substrings=["20", "PZ-"],   # 18 + 1 + 1 = 20
        expected_tools=["calculate_price", "place_order"],
    ),
    Scenario(
        name="Price-only query",
        turns=["how much is a medium marinara?"],
        expected_substrings=["14"],
        expected_tools=["calculate_price"],
    ),
    Scenario(
        name="Out of scope",
        turns=["tell me a joke"],
        expected_substrings=[],   # bot should redirect, no specific keyword
        expected_tools=[],
    ),
    Scenario(
        name="Cancel mid-order",
        turns=[
            "I want a marinara",
            "actually, never mind, cancel",
        ],
        expected_substrings=[],
        expected_tools=[],
    ),
    Scenario(
        name="Greeting and goodbye",
        turns=["hi there", "bye"],
        expected_substrings=[],
        expected_tools=[],
    ),
]


def run_scenario(graph, scenario: Scenario, debug: bool = False):
    """Run one scenario end-to-end, return (passed, latency_seconds, details).

    Each scenario uses its own ``thread_id`` so the checkpointer keeps the
    turns of that scenario together but doesn't bleed into other scenarios.
    """
    # Unique thread per scenario so memory is isolated.
    config = {"configurable": {"thread_id": f"test-{scenario.name}"}}
    tool_calls_seen: list[str] = []
    last_response = ""

    t_start = time.perf_counter()
    for turn in scenario.turns:
        # With a checkpointer, we only send the new user message; the graph
        # merges it with the saved history under this thread_id.
        result = graph.invoke(
            {"messages": [HumanMessage(content=turn)]},
            config=config,
        )

        for msg in result["messages"]:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
                    if name and name not in tool_calls_seen:
                        tool_calls_seen.append(name)

        last_ai = next((m for m in reversed(result["messages"]) if isinstance(m, AIMessage)), None)
        last_response = last_ai.content if last_ai else ""

        if debug:
            print(f"    > {turn}")
            print(f"    < {last_response[:160]}")

    latency = time.perf_counter() - t_start

    missing_substrings = [
        s for s in scenario.expected_substrings if s.lower() not in last_response.lower()
    ]
    missing_tools = [t for t in scenario.expected_tools if t not in tool_calls_seen]
    passed = not missing_substrings and not missing_tools

    return passed, latency, {
        "tool_calls": tool_calls_seen,
        "missing_substrings": missing_substrings,
        "missing_tools": missing_tools,
        "last_response": last_response,
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--provider", default=os.getenv("LLM_PROVIDER", "openai"))
    p.add_argument("--model", default=os.getenv("LLM_MODEL", "gpt-4o-mini"))
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    print(f"\n{'=' * 70}")
    print(f"Testing  provider={args.provider}  model={args.model}  temp={args.temperature}")
    print(f"{'=' * 70}\n")

    llm = build_llm(args.provider, args.model, args.temperature)
    graph = build_graph(llm)

    passed = 0
    total_latency = 0.0
    rows = []

    for scenario in SCENARIOS:
        ok, latency, info = run_scenario(graph, scenario, debug=args.debug)
        passed += int(ok)
        total_latency += latency
        status = "✅" if ok else "❌"
        rows.append((status, scenario.name, latency, info))
        print(f"{status} {scenario.name:<32} {latency:>6.2f}s  tools={info['tool_calls']}")
        if not ok:
            if info["missing_substrings"]:
                print(f"   missing in reply: {info['missing_substrings']}")
            if info["missing_tools"]:
                print(f"   missing tool calls: {info['missing_tools']}")

    print(f"\n{'-' * 70}")
    print(f"Passed {passed}/{len(SCENARIOS)}   total time {total_latency:.1f}s   "
          f"avg {total_latency / len(SCENARIOS):.2f}s/scenario")
    print(f"{'-' * 70}\n")


if __name__ == "__main__":
    main()
