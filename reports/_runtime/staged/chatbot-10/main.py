from __future__ import annotations

import argparse

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

from graph import SUPPORTED_BACKENDS, PizzeriaState, build_graph, get_default_model, run_turn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LangGraph pizzeria chatbot")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--backend",
        choices=SUPPORTED_BACKENDS,
        default="heuristic",
        help="LLM provider for extraction, or heuristic for offline testing.",
    )
    parser.add_argument("--once", help="Run one message and exit.")
    return parser.parse_args()


def main() -> None:
    if load_dotenv:
        load_dotenv()

    args = parse_args()
    model_name = args.model or get_default_model(args.backend)
    try:
        graph = build_graph(
            model_name=model_name,
            temperature=args.temperature,
            backend=args.backend,
        )
    except RuntimeError as error:
        raise SystemExit(f"Configuration error: {error}") from error
    state: PizzeriaState = {"messages": []}

    if args.once:
        state = run_turn(graph, state, args.once)
        print(state["response"])
        return

    print(
        f"Pizzeria bot ready. backend={args.backend}, model={model_name}. "
        "Type 'quit' to exit."
    )
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            break
        state = run_turn(graph, state, user_input)
        print(f"Bot: {state['response']}")


if __name__ == "__main__":
    main()
