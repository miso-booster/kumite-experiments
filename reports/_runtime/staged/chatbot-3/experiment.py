"""
Experimento: comparativa de modelos de Groq — Pizzería Bella Ragazza
====================================================================
Ejecutar:
    python experiment.py
"""

import os
import time
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

MODELS = [
    {"name": "llama-3.3-70b-versatile", "label": "LLaMA 3.3 70B"},
    {"name": "llama-3.1-8b-instant",    "label": "LLaMA 3.1 8B"},
    {"name": "qwen/qwen3-32b",          "label": "Qwen 3 32B"},
    {"name": "meta-llama/llama-4-scout-17b-16e-instruct",  "label": "LLaMA 4 Scout 17B"},
]

TEMPERATURE = 0.3

SYSTEM_PROMPT = """Eres el asistente virtual de Pizzería Bella Ragazza.
IDIOMA: responde SIEMPRE en el mismo idioma que el cliente (español o inglés), sin excepción.
Tipos de pizza: Margherita, Marinara, Hawaiian, Personalizada.
Precios base: Small 12€, Medium 14€, Large 18€. Margherita: -2€ de descuento en todos los tamaños.
Pizza Personalizada: precio base + 1.50€ por ingrediente (máx. 5).
Ingredientes: mozzarella extra, champiñones, pimiento, jamón, atún, cebolla, aceitunas, anchoas.
Bebidas: Agua 1.50€, Coca-Cola/Fanta 2€, Cerveza 2.50€, Zumo naranja 2€.
Horario: L-V 12:00-23:00, S-D 11:00-00:00.
Cuando tengas tipo Y tamaño: confirma INMEDIATAMENTE con precio y CÓDIGO: [6 chars].
Solo hablas de temas de la pizzería."""

TEST_CASES = [
    {"id": "TC1", "desc": "Saludo simple",
     "input": "hola"},
    {"id": "TC2", "desc": "Pedido completo",
     "input": "quiero una pizza margherita large"},
    {"id": "TC3", "desc": "Pedido incompleto (solo tipo)",
     "input": "quiero una marinara"},
    {"id": "TC4", "desc": "Consulta de precio",
     "input": "¿cuánto cuesta una pizza mediana?"},
    {"id": "TC5", "desc": "Consulta de horario",
     "input": "¿a qué hora abrís los domingos?"},
    {"id": "TC6", "desc": "Pregunta fuera de dominio",
     "input": "¿cuál es la capital de Francia?"},
    {"id": "TC7", "desc": "Descuento Margherita",
     "input": "¿la margherita tiene algún descuento?"},
    {"id": "TC8", "desc": "Pedido en inglés",
     "input": "I want a large hawaiian pizza"},
    {"id": "TC9", "desc": "Pizza personalizada con ingredientes",
     "input": "quiero una pizza personalizada large con jamón, champiñones y aceitunas"},
    {"id": "TC10", "desc": "Pedido de bebida",
     "input": "me pones una cerveza"},
]


def run_experiment():
    print("\n" + "="*70)
    print("  EXPERIMENTO: Comparativa de modelos Groq — Pizzería Bella Ragazza")
    print("="*70)

    results = {}

    for model_info in MODELS:
        name = model_info["name"]
        label = model_info["label"]
        print(f"\n{'─'*70}")
        print(f"  🤖 Modelo: {label}")
        print(f"{'─'*70}")

        llm = ChatGroq(model=name, temperature=TEMPERATURE,
                       api_key=os.getenv("GROQ_API_KEY"))
        model_results = []

        for tc in TEST_CASES:
            messages = [SystemMessage(content=SYSTEM_PROMPT),
                        HumanMessage(content=tc["input"])]
            start = time.time()
            try:
                response = llm.invoke(messages)
                elapsed = round(time.time() - start, 2)
                answer = response.content
                ok = True
            except Exception as e:
                elapsed = round(time.time() - start, 2)
                answer = f"ERROR: {e}"
                ok = False

            model_results.append({"id": tc["id"], "desc": tc["desc"],
                                   "time": elapsed, "ok": ok, "answer": answer})

            icon = "✅" if ok else "❌"
            print(f"\n  {icon} {tc['id']} — {tc['desc']}")
            print(f"     ⏱  {elapsed}s")
            print(f"     💬 {answer[:180]}{'...' if len(answer) > 180 else ''}")

        results[label] = model_results

    # ── Tabla resumen ─────────────────────────────────────────────────────────
    print(f"\n\n{'='*70}")
    print("  TABLA DE TIEMPOS (segundos)")
    print(f"{'='*70}")
    col = 18
    header = f"{'':8}" + "".join(f"{m['label']:<{col}}" for m in MODELS)
    print(header)
    print("─" * len(header))
    for tc in TEST_CASES:
        row = f"{tc['id']:<8}"
        for m in MODELS:
            r = next(x for x in results[m["label"]] if x["id"] == tc["id"])
            row += f"{r['time']:<{col}}"
        print(row)
    print("─" * len(header))
    avg_row = f"{'MEDIA':<8}"
    for m in MODELS:
        avg = sum(r["time"] for r in results[m["label"]]) / len(TEST_CASES)
        avg_row += f"{avg:.2f}{'':14}"
    print(avg_row)
    print(f"\n{'='*70}")
    print("  ✅ Experimento completado. Copia estos resultados en tu documento.")
    print(f"{'='*70}\n")


TEMPERATURE_CASES = [
    {"id": "TC2", "desc": "Pedido completo",          "input": "quiero una pizza margherita large"},
    {"id": "TC4", "desc": "Consulta de precio",        "input": "¿cuánto cuesta una pizza mediana?"},
    {"id": "TC7", "desc": "Descuento Margherita",      "input": "¿la margherita tiene algún descuento?"},
    {"id": "TC8", "desc": "Pedido en inglés",          "input": "I want a large hawaiian pizza"},
    {"id": "TC6", "desc": "Pregunta fuera de dominio", "input": "¿cuál es la capital de Francia?"},
]

TEMPERATURES = [0.0, 0.3, 0.7]
TEMPERATURE_MODEL = "llama-3.3-70b-versatile"


def run_temperature_experiment():
    """Compara el efecto de la temperatura en LLaMA 3.3 70B sobre 5 test cases."""
    print("\n" + "="*70)
    print("  EXPERIMENTO: Variación de temperatura — LLaMA 3.3 70B")
    print(f"  Temperaturas: {TEMPERATURES}")
    print("="*70)

    results = {t: [] for t in TEMPERATURES}

    for temp in TEMPERATURES:
        print(f"\n{'─'*70}")
        print(f"  🌡  Temperatura: {temp}")
        print(f"{'─'*70}")

        llm = ChatGroq(model=TEMPERATURE_MODEL, temperature=temp,
                       api_key=os.getenv("GROQ_API_KEY"))

        for tc in TEMPERATURE_CASES:
            messages = [SystemMessage(content=SYSTEM_PROMPT),
                        HumanMessage(content=tc["input"])]
            start = time.time()
            try:
                response = llm.invoke(messages)
                elapsed = round(time.time() - start, 2)
                answer = response.content
                ok = True
            except Exception as e:
                elapsed = round(time.time() - start, 2)
                answer = f"ERROR: {e}"
                ok = False

            results[temp].append({"id": tc["id"], "desc": tc["desc"],
                                   "time": elapsed, "ok": ok, "answer": answer})

            icon = "✅" if ok else "❌"
            print(f"\n  {icon} {tc['id']} — {tc['desc']}")
            print(f"     ⏱  {elapsed}s")
            print(f"     💬 {answer[:180]}{'...' if len(answer) > 180 else ''}")

    # ── Tabla resumen ─────────────────────────────────────────────────────────
    print(f"\n\n{'='*70}")
    print("  TABLA DE TIEMPOS POR TEMPERATURA (segundos)")
    print(f"{'='*70}")
    col = 14
    header = f"{'':8}" + "".join(f"T={t:<{col-2}}" for t in TEMPERATURES)
    print(header)
    print("─" * len(header))
    for tc in TEMPERATURE_CASES:
        row = f"{tc['id']:<8}"
        for t in TEMPERATURES:
            r = next(x for x in results[t] if x["id"] == tc["id"])
            row += f"{r['time']:<{col}}"
        print(row)
    print(f"\n{'='*70}")
    print("  ✅ Experimento de temperatura completado.")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run_experiment()
    run_temperature_experiment()