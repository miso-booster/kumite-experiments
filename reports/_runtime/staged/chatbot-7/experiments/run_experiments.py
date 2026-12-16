"""
Script de experimentacion con LLMs.

Esto es lo que pide el enunciado del lab:
  "perform a small experimentation with different LLMs and parameters"

Hago dos experimentos:
  - Experimento A: temperature fija, comparo modelos.
  - Experimento B: modelo fijo, comparo temperatures.

Para cada combinacion corro un set reducido de pruebas y mido tres cosas:
tasa de aprobacion, latencia media y tiempo total. El resultado se vuelca
a un markdown que pego despues en el documento de evaluacion.

Uso:
    python -m experiments.run_experiments
"""

import os
import sys
import time
import uuid
from pathlib import Path
from typing import List, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from rich.console import Console
from rich.table import Table

from llm.client import build_llm
from agent.graph import build_graph


console = Console()


# =============================================================
# Set reducido para los experimentos (10 casos)
# Es un subconjunto de los 20 que uso en tests/, busco mantener el coste
# y el tiempo razonables porque cada experimento son varias rondas.
# =============================================================
CORE_TESTS = [
    ("es-order-full",   "quiero una grande hawaiana",       ["18", "código"]),
    ("zh-order-full",   "我要一个大份夏威夷",                  ["18", "取餐码"]),
    ("en-order-full",   "I want a large hawaiian",          ["18", "pickup"]),
    ("es-menu",         "muéstrame el menú",                ["margherita"]),
    ("zh-menu",         "菜单",                             ["玛格丽特"]),
    ("partial-info",    "我要个披萨",                        ["尺寸", "类型", "size", "type", "tama"]),
    ("discount",        "我要个大份玛格丽特",                  ["16"]),
    ("edge-moon",       "我要月亮披萨",                       ["没有", "menu", "菜单"]),
    ("lang-switch",     "切换中文",                          ["中文"]),
    ("hours",           "几点开门",                          ["12:00"]),
]


# =============================================================
# Configuracion de los experimentos.
# Edita estas listas segun los modelos a los que tengas acceso.
# =============================================================

# Experimento A: distintos modelos. Comparten BASE_URL/API_KEY del .env,
# solo cambia el campo `model`. Si quieres comparar entre proveedores
# distintos tendras que hacerlo a mano cambiando el .env entre ejecuciones.
EXPERIMENT_A_MODELS = [
    # Descomenta los modelos que quieras probar (ajusta tu .env si hace falta).
    "deepseek-chat",
    # "deepseek-reasoner",
    # "gpt-4o-mini",
    # "qwen-turbo",
    # "glm-4-flash",
]

# Experimento B: distintas temperatures con el modelo por defecto del .env
EXPERIMENT_B_TEMPERATURES = [0.0, 0.3, 0.7, 1.0]


# =============================================================
# Helpers
# =============================================================
def run_one_case(graph, user_input: str, expected: List[str]):
    """Corre un caso suelto. Devuelve (paso, latencia_ms, texto_respuesta)."""
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    initial = {
        "messages": [HumanMessage(content=user_input)],
        "language": "es",
        "pizza_size": None,
        "pizza_type": None,
        "pickup_id": None,
        "total_price": None,
    }

    t0 = time.time()
    try:
        result = graph.invoke(initial, config=config)
    except Exception as e:
        return False, 0.0, f"[ERROR] {e}"
    latency = (time.time() - t0) * 1000

    text = "\n".join(
        m.content for m in result["messages"]
        if hasattr(m, "type") and m.type == "ai" and m.content
    ).lower()
    passed = any(kw.lower() in text for kw in expected)
    return passed, latency, text


def run_full_suite(llm) -> Dict:
    """Corre todo el set de pruebas con un LLM concreto y agrega los numeros."""
    graph = build_graph(llm, with_memory=True)
    results = []
    total_lat = 0.0
    passed_count = 0

    for case_id, inp, exp in CORE_TESTS:
        passed, lat, _ = run_one_case(graph, inp, exp)
        results.append({"id": case_id, "passed": passed, "latency": lat})
        total_lat += lat
        if passed:
            passed_count += 1
        marker = "[green]OK[/green]" if passed else "[red]FAIL[/red]"
        console.print(f"   {case_id:.<30} {marker} {lat:.0f}ms")

    return {
        "passed": passed_count,
        "total": len(CORE_TESTS),
        "pass_rate": passed_count / len(CORE_TESTS),
        "avg_latency_ms": total_lat / len(CORE_TESTS),
        "total_time_ms": total_lat,
        "details": results,
    }


# =============================================================
# Experimento A: distintos modelos
# =============================================================
def experiment_a():
    console.print("\n[bold cyan]== Experimento A: comparacion de modelos ==[/bold cyan]")
    summary = []
    for model in EXPERIMENT_A_MODELS:
        console.print(f"\n[yellow]> Modelo: {model}[/yellow]")
        try:
            llm = build_llm(model=model)
            stats = run_full_suite(llm)
            summary.append({"model": model, **stats})
        except Exception as e:
            console.print(f"[red]Fallo: {e}[/red]")
            summary.append({"model": model, "error": str(e)})
    return summary


# =============================================================
# Experimento B: distintas temperatures
# =============================================================
def experiment_b():
    console.print("\n[bold cyan]== Experimento B: comparacion de temperatures ==[/bold cyan]")
    summary = []
    for temp in EXPERIMENT_B_TEMPERATURES:
        console.print(f"\n[yellow]> Temperature: {temp}[/yellow]")
        try:
            llm = build_llm(temperature=temp)
            stats = run_full_suite(llm)
            summary.append({"temperature": temp, **stats})
        except Exception as e:
            console.print(f"[red]Fallo: {e}[/red]")
            summary.append({"temperature": temp, "error": str(e)})
    return summary


# =============================================================
# Volcado a markdown
# =============================================================
def write_report(exp_a, exp_b, path="experiments/results.md"):
    """Escribe los dos experimentos como tablas markdown listas para pegar."""
    md = ["# Resultados de experimentacion con LLMs\n"]

    md.append("## Experimento A — Comparacion de modelos\n")
    md.append("| Model | Pass rate | Avg latency (ms) | Total (ms) |")
    md.append("|-------|-----------|------------------|------------|")
    for r in exp_a:
        if "error" in r:
            md.append(f"| {r['model']} | ERROR | - | - |")
        else:
            md.append(
                f"| {r['model']} | {r['passed']}/{r['total']} "
                f"({r['pass_rate']*100:.0f}%) | {r['avg_latency_ms']:.0f} "
                f"| {r['total_time_ms']:.0f} |"
            )

    md.append("\n## Experimento B — Comparacion de temperatures\n")
    md.append(f"_(modelo fijo: `{os.getenv('LLM_MODEL', '?')}`)_\n")
    md.append("| Temperature | Pass rate | Avg latency (ms) | Total (ms) |")
    md.append("|-------------|-----------|------------------|------------|")
    for r in exp_b:
        if "error" in r:
            md.append(f"| {r['temperature']} | ERROR | - | - |")
        else:
            md.append(
                f"| {r['temperature']} | {r['passed']}/{r['total']} "
                f"({r['pass_rate']*100:.0f}%) | {r['avg_latency_ms']:.0f} "
                f"| {r['total_time_ms']:.0f} |"
            )

    md.append("\n## Analisis\n")
    md.append("_(a rellenar tras la ejecucion: que modelo y que temperatura funcionaron mejor y por que)_\n")

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(md), encoding="utf-8")
    console.print(f"\nInforme guardado: [yellow]{path}[/yellow]")


def main():
    load_dotenv()
    exp_a = experiment_a()
    exp_b = experiment_b()
    write_report(exp_a, exp_b)


if __name__ == "__main__":
    main()
