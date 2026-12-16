"""
Pizzería Bella Ragazza — Chatbot con LangGraph + Groq
=====================================================
Ejecutar:
    python chatbot.py

Cambiar modelo: modifica la variable MODEL_NAME
"""

import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from kumite_automation_model import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

load_dotenv()

# ── Configuración del modelo ─────────────────────────────────────────────────
# Cambia MODEL_NAME para experimentar con distintos modelos:
#   "llama-3.3-70b-versatile"                          ← más potente
#   "llama-3.1-8b-instant"                             ← más rápido y ligero
#   "qwen/qwen3-32b"                                   ← Qwen 3 32B
#   "meta-llama/llama-4-scout-17b-16e-instruct"        ← LLaMA 4 Scout
MODEL_NAME = "llama-3.3-70b-versatile"
TEMPERATURE = 0.3   # 0 = más determinista, 1 = más creativo


# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """Eres el asistente virtual de Pizzería Bella Ragazza.
Tu trabajo es tomar pedidos, informar sobre precios, horario y el menú.

=== IDIOMA — REGLA PRIORITARIA ===
Detecta el idioma del mensaje del cliente y responde SIEMPRE en ese mismo idioma.
- Mensaje en español → respuesta en español.
- Mensaje en inglés → respuesta en inglés.
No cambies de idioma bajo ningún concepto, incluso si el system prompt está en español.

=== MENÚ — PIZZAS ===
Tipos: Margherita, Marinara, Hawaiian, Personalizada
Tamaños y precios base:
  - Small:  12€  (Margherita: 10€, descuento 2€)
  - Medium: 14€  (Margherita: 12€, descuento 2€)
  - Large:  18€  (Margherita: 16€, descuento 2€)

Pizza Personalizada: precio base (igual que el resto) + 1.50€ por ingrediente extra elegido.
Ingredientes disponibles: mozzarella extra, champiñones, pimiento, jamón, atún, cebolla, aceitunas, anchoas.
Máximo 5 ingredientes por pizza.

=== MENÚ — BEBIDAS ===
  - Agua mineral (50cl):       1.50€
  - Coca-Cola / Fanta (33cl):  2.00€
  - Cerveza (33cl):            2.50€
  - Zumo de naranja (25cl):    2.00€

=== HORARIO ===
Lunes a Viernes: 12:00 - 23:00
Sábado y Domingo: 11:00 - 00:00

=== INSTRUCCIONES PARA PEDIDOS ===
Para pizzas del menú (Margherita / Marinara / Hawaiian):
  1. Si falta el tipo → pregunta el tipo.
  2. Si falta el tamaño → pregunta el tamaño.
  3. Cuando tengas tipo Y tamaño: confirma el pedido INMEDIATAMENTE, sin preguntas adicionales.

Para pizza Personalizada:
  1. Si falta el tamaño → pregunta el tamaño.
  2. Pregunta qué ingredientes quiere (hasta 5, +1.50€ cada uno).
  3. Cuando tengas tamaño e ingredientes: confirma con precio total INMEDIATAMENTE.

Para bebidas: confirma directamente con precio, sin preguntas adicionales.

FORMATO DE CONFIRMACIÓN (obligatorio cuando tienes todos los datos):
  - Detalla lo pedido (tipo, tamaño y/o ingredientes)
  - Precio final desglosado
  - CÓDIGO: [6 caracteres alfanuméricos aleatorios]  ← genera siempre este código

=== CONSULTAS DE PRECIOS ===
Cuando pregunten por precios de un tamaño concreto, menciona SIEMPRE los precios
de todos los tipos, incluyendo el precio con descuento de la Margherita.
Ejemplo para "medium": Marinara/Hawaiian 14€, Margherita 12€ (14€ - 2€ descuento).

=== RESTRICCIONES ===
- Solo hablas de temas de la pizzería (pedidos, precios, horario, menú).
- Si preguntan algo ajeno, redirige amablemente a la pizzería.
- Sé amable y conciso. Usa emojis con moderación 🍕
"""


# ── Estado del grafo ──────────────────────────────────────────────────────────
class PizzeriaState(TypedDict):
    messages: Annotated[list, add_messages]


# ── Nodo principal ────────────────────────────────────────────────────────────
def chat_node(state: PizzeriaState):
    llm = ChatGroq(
        model=MODEL_NAME,
        temperature=TEMPERATURE,
        api_key=os.getenv("GROQ_API_KEY"),
    )
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


# ── Construcción del grafo ────────────────────────────────────────────────────
def build_graph():
    graph = StateGraph(PizzeriaState)
    graph.add_node("chat", chat_node)
    graph.set_entry_point("chat")
    graph.add_edge("chat", END)
    return graph.compile()


# ── Bucle de conversación ─────────────────────────────────────────────────────
def run_chatbot():
    print("\n" + "="*55)
    print("   🍕 Pizzería Bella Ragazza — Asistente Virtual")
    print(f"   Modelo: {MODEL_NAME}  |  Temperatura: {TEMPERATURE}")
    print("="*55)
    print("   Escribe 'salir' para terminar la conversación.")
    print("="*55 + "\n")

    app = build_graph()
    conversation_history = []

    while True:
        try:
            user_input = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: ¡Hasta pronto! 🍕")
            break

        if not user_input:
            continue
        if user_input.lower() in ["salir", "exit", "quit", "bye", "adiós", "adios"]:
            print("Bot: ¡Hasta pronto! Gracias por visitar Pizzería Bella Ragazza 🍕\n")
            break

        conversation_history.append(HumanMessage(content=user_input))
        result = app.invoke({"messages": conversation_history})
        assistant_message = result["messages"][-1]
        conversation_history.append(assistant_message)

        print(f"\nBot: {assistant_message.content}\n")


if __name__ == "__main__":
    run_chatbot()