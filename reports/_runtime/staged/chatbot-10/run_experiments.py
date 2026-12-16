from __future__ import annotations

import argparse
import csv
import time
from typing import Any, Dict, List

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

from graph import SUPPORTED_BACKENDS, PizzeriaState, build_graph, get_default_model, run_turn
from test_cases import TEST_CASES


def evaluate_state(state: PizzeriaState, expected: Dict[str, Any]) -> Dict[str, Any]:
    checks = {}
    for key, expected_value in expected.items():
        checks[f"{key}_correct"] = state.get(key) == expected_value
    checks["pickup_id_generated"] = bool(state.get("pickup_id")) if state.get("final_price") else ""
    checks["task_completed"] = all(value is True for value in checks.values() if value != "")
    return checks


def run_suite(model: str, temperature: float, backend: str) -> List[Dict[str, Any]]:
    try:
        graph = build_graph(model_name=model, temperature=temperature, backend=backend)
    except RuntimeError as error:
        raise SystemExit(f"Configuration error for backend={backend}: {error}") from error
    rows = []

    for case in TEST_CASES:
        state: PizzeriaState = {"messages": []}
        start = time.perf_counter()
        error = ""
        try:
            for turn in case["turns"]:
                state = run_turn(graph, state, turn)
            checks = evaluate_state(state, case["expected"])
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            checks = {"task_completed": False}

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        rows.append(
            {
                "case_id": case["id"],
                "category": case["category"],
                "model": model,
                "temperature": temperature,
                "backend": state.get("backend", backend),
                "response": state.get("response", ""),
                "latency_ms": elapsed_ms,
                "error": error,
                **checks,
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LangGraph chatbot experiments.")
    parser.add_argument(
        "--backend",
        choices=SUPPORTED_BACKENDS,
        default=None,
        help="Single backend to test. Kept for compatibility.",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=SUPPORTED_BACKENDS,
        default=None,
        help="One or more backends to test, for example: qwen deepseek.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model names to test. If omitted, each backend uses its default or env model.",
    )
    parser.add_argument(
        "--temperatures",
        nargs="+",
        type=float,
        default=[0.0, 0.5],
        help="Temperature values to test.",
    )
    parser.add_argument("--output", default="experiment_results.csv")
    return parser.parse_args()


def main() -> None:
    if load_dotenv:
        load_dotenv()

    args = parse_args()
    rows: List[Dict[str, Any]] = []
    backends = args.backends or ([args.backend] if args.backend else ["qwen", "deepseek"])
    for backend in backends:
        models = args.models or [get_default_model(backend)]
        for model in models:
            for temperature in args.temperatures:
                rows.extend(run_suite(model, temperature, backend))

    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with open(args.output, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    completed = sum(1 for row in rows if row["task_completed"])
    print(f"Wrote {len(rows)} rows to {args.output}")
    print(f"Task completion: {completed}/{len(rows)}")


if __name__ == "__main__":
    main()
