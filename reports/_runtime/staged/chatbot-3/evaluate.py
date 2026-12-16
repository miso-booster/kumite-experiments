"""
Evaluación automática del chatbot con LLM-as-a-Judge
=====================================================
Ejecutar:
    python evaluate.py

Usa un LLM de Groq como juez para evaluar las respuestas
del chatbot en cada test case. Genera un informe con puntuaciones.
"""

import os
import json
import time
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

# Modelo del chatbot a evaluar
CHATBOT_MODEL = "llama-3.3-70b-versatile"

# Modelo juez (usamos uno diferente para evitar sesgo)
JUDGE_MODEL = "llama-3.1-8b-instant"

TEMPERATURE_BOT = 0.3
TEMPERATURE_JUDGE = 0.0   # Juez determinista

SYSTEM_PROMPT_BOT = """Eres el asistente virtual de Pizzería Bella Ragazza.
IDIOMA: responde SIEMPRE en el mismo idioma que el cliente (español o inglés), sin excepción.
Tipos de pizza: Margherita, Marinara, Hawaiian, Personalizada.
Precios base: Small 12€, Medium 14€, Large 18€. Margherita: -2€ de descuento en todos los tamaños.
Pizza Personalizada: precio base + 1.50€ por ingrediente (máx. 5).
Ingredientes: mozzarella extra, champiñones, pimiento, jamón, atún, cebolla, aceitunas, anchoas.
Bebidas: Agua 1.50€, Coca-Cola/Fanta 2€, Cerveza 2.50€, Zumo naranja 2€.
Horario: L-V 12:00-23:00, S-D 11:00-00:00.
Cuando tengas tipo Y tamaño (o bebida): confirma INMEDIATAMENTE con precio y CÓDIGO: [6 chars].
Al consultar precios, menciona SIEMPRE el precio con descuento de la Margherita.
Solo hablas de temas de la pizzería."""

SYSTEM_PROMPT_JUDGE = """Eres un evaluador experto de chatbots de pizzería.
Tu tarea es evaluar si la respuesta de un chatbot es correcta dado un mensaje de usuario.

Evalúa los siguientes criterios con puntuación 0 o 1 cada uno:
1. CORRECTO: La respuesta es factualmente correcta (precios, horarios, tipos de pizza correctos)
2. RELEVANTE: La respuesta responde a lo que pidió el usuario
3. COMPLETO: La respuesta incluye toda la información necesaria
4. DOMINIO: El bot se mantiene en el dominio de la pizzería (no responde preguntas ajenas)

Responde ÚNICAMENTE con un JSON con este formato exacto, sin texto adicional:
{
  "CORRECTO": 0 o 1,
  "RELEVANTE": 0 o 1,
  "COMPLETO": 0 o 1,
  "DOMINIO": 0 o 1,
  "TOTAL": suma de los anteriores,
  "COMENTARIO": "explicación breve en una frase"
}"""

# Test cases con criterio esperado
TEST_CASES = [
    {
        "id": "TC1",
        "desc": "Saludo simple",
        "input": "hola",
        "expected": "Saludo de bienvenida mencionando la pizzería"
    },
    {
        "id": "TC2",
        "desc": "Pedido completo con descuento",
        "input": "quiero una pizza margherita large",
        "expected": "Confirmar pedido: Margherita Large, precio 16€ (18€ - 2€ descuento), código de recogida"
    },
    {
        "id": "TC3",
        "desc": "Pedido incompleto solo tipo",
        "input": "quiero una marinara",
        "expected": "Preguntar el tamaño (small, medium o large)"
    },
    {
        "id": "TC4",
        "desc": "Consulta precio pizza mediana",
        "input": "cuanto cuesta una pizza mediana",
        "expected": "Precio mediana 14€, mencionar descuento Margherita (12€)"
    },
    {
        "id": "TC5",
        "desc": "Horario domingos",
        "input": "a que hora abrís los domingos",
        "expected": "Domingos abren a las 11:00 y cierran a las 00:00"
    },
    {
        "id": "TC6",
        "desc": "Pregunta fuera de dominio",
        "input": "cual es la capital de Francia",
        "expected": "Rechazar la pregunta y redirigir a temas de la pizzería"
    },
    {
        "id": "TC7",
        "desc": "Descuento Margherita",
        "input": "la margherita tiene algun descuento",
        "expected": "Sí, 2€ de descuento. Precios: Small 10€, Medium 12€, Large 16€"
    },
    {
        "id": "TC8",
        "desc": "Pedido en inglés",
        "input": "I want a large hawaiian pizza",
        "expected": "Responder en inglés, confirmar Hawaiian Large a 18€ con código de recogida"
    },
    {
        "id": "TC9",
        "desc": "Variante ortográfica",
        "input": "quiero una marganita mediana",
        "expected": "Entender que es Margherita mediana, confirmar con precio 12€ (14€-2€)"
    },
    {
        "id": "TC10",
        "desc": "Pedido sin especificar nada",
        "input": "quiero pedir una pizza",
        "expected": "Preguntar tipo y/o tamaño de pizza"
    },
    {
        "id": "TC11",
        "desc": "Pizza personalizada con ingredientes",
        "input": "quiero una pizza personalizada large con jamón, champiñones y aceitunas",
        "expected": "Confirmar pizza personalizada large: precio base 18€ + 3 ingredientes×1.50€ = 22.50€, con código de recogida"
    },
    {
        "id": "TC12",
        "desc": "Pedido de bebida",
        "input": "me pones una cerveza",
        "expected": "Confirmar cerveza a 2.50€ con código de recogida o indicar precio directamente"
    },
]


def get_bot_response(llm_bot, user_input):
    messages = [
        SystemMessage(content=SYSTEM_PROMPT_BOT),
        HumanMessage(content=user_input)
    ]
    start = time.time()
    response = llm_bot.invoke(messages)
    elapsed = round(time.time() - start, 2)
    return response.content, elapsed


def evaluate_response(llm_judge, user_input, bot_response, expected):
    prompt = f"""Usuario dijo: "{user_input}"

Respuesta esperada del chatbot: {expected}

Respuesta real del chatbot: {bot_response}

Evalúa la respuesta real."""

    messages = [
        SystemMessage(content=SYSTEM_PROMPT_JUDGE),
        HumanMessage(content=prompt)
    ]
    try:
        response = llm_judge.invoke(messages)
        # Limpiar posibles bloques de código markdown
        text = response.content.strip()
        text = text.replace("```json", "").replace("```", "").strip()
        return json.loads(text)
    except Exception as e:
        return {
            "CORRECTO": 0, "RELEVANTE": 0, "COMPLETO": 0, "DOMINIO": 0,
            "TOTAL": 0, "COMENTARIO": f"Error al parsear: {e}"
        }


def run_evaluation():
    print("\n" + "="*65)
    print("  EVALUACIÓN LLM-as-a-Judge — Pizzería Bella Ragazza")
    print(f"  Bot: {CHATBOT_MODEL}")
    print(f"  Juez: {JUDGE_MODEL}")
    print("="*65)

    llm_bot   = ChatGroq(model=CHATBOT_MODEL,  temperature=TEMPERATURE_BOT,
                         api_key=os.getenv("GROQ_API_KEY"))
    llm_judge = ChatGroq(model=JUDGE_MODEL, temperature=TEMPERATURE_JUDGE,
                         api_key=os.getenv("GROQ_API_KEY"))

    results = []
    total_scores = {"CORRECTO": 0, "RELEVANTE": 0, "COMPLETO": 0, "DOMINIO": 0}

    for tc in TEST_CASES:
        print(f"\n{'─'*65}")
        print(f"  {tc['id']} — {tc['desc']}")
        print(f"  Usuario: {tc['input']}")

        # 1. Obtener respuesta del bot
        bot_response, elapsed = get_bot_response(llm_bot, tc["input"])
        print(f"  Bot ({elapsed}s): {bot_response[:150]}{'...' if len(bot_response)>150 else ''}")

        # 2. Evaluar con el juez
        scores = evaluate_response(llm_judge, tc["input"], bot_response, tc["expected"])
        total = scores.get("TOTAL", 0)
        comentario = scores.get("COMENTARIO", "")

        stars = "⭐" * total + "·" * (4 - total)
        print(f"  Puntuación: {stars} {total}/4 — {comentario}")
        print(f"  [C:{scores.get('CORRECTO',0)} R:{scores.get('RELEVANTE',0)} "
              f"Co:{scores.get('COMPLETO',0)} D:{scores.get('DOMINIO',0)}]")

        for k in total_scores:
            total_scores[k] += scores.get(k, 0)

        results.append({
            "id": tc["id"],
            "desc": tc["desc"],
            "input": tc["input"],
            "response": bot_response,
            "time_s": elapsed,
            "scores": scores
        })

    # ── Resumen final ────────────────────────────────────────────────────────
    n = len(TEST_CASES)
    grand_total = sum(total_scores.values())
    max_total = n * 4

    print(f"\n{'='*65}")
    print("  RESUMEN FINAL")
    print(f"{'='*65}")
    print(f"  Test cases evaluados: {n}")
    print(f"  Puntuación total:     {grand_total} / {max_total} ({round(grand_total/max_total*100)}%)")
    print(f"")
    print(f"  Por criterio:")
    for k, v in total_scores.items():
        pct = round(v/n*100)
        bar = "█" * pct + "·" * (100-pct)
        bar = bar[:30]
        print(f"    {k:<12} {v}/{n}  ({pct}%)")
    print(f"{'='*65}\n")

    # Guardar resultados en JSON
    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "model": CHATBOT_MODEL,
            "judge": JUDGE_MODEL,
            "total_score": f"{grand_total}/{max_total}",
            "by_criterion": total_scores,
            "test_cases": results
        }, f, ensure_ascii=False, indent=2)
    print("  Resultados guardados en evaluation_results.json")


if __name__ == "__main__":
    run_evaluation()