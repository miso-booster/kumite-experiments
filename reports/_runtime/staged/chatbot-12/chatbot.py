import os
from typing import Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from kumite_automation_model import ChatGroq

# ─── Configuración ───────────────────────────────────────────
load_dotenv()

SYSTEM_PROMPT = """Eres el asistente virtual de una pizzería italiana. Debes ayudar a los clientes a:

1. PEDIR PIZZA:
   - Tipos disponibles: marguerita, marinara, hawaiian
   - Pizza personalizada con toppings: champiñones, jamón, pepperoni, aceitunas, cebolla, pimiento (1€ por topping)
   - Tamaños: small (12€), medium (14€), large (18€)
   - Descuento especial: marguerita tiene 2€ de descuento
   
2. PEDIR BEBIDAS:
   - Agua: 1.50€
   - Coca-cola: 2€
   - Fanta: 2€
   - Cerveza: 2.50€

3. INFORMAR DE PRECIOS cuando el cliente pregunte

4. INFORMAR DEL HORARIO: abrimos de lunes a domingo de 12:00 a 23:00

INSTRUCCIONES IMPORTANTES:
- Siempre pregunta el tipo de pizza y el tamaño si no se han indicado
- Para pizza personalizada, pregunta qué toppings quiere
- Siempre pregunta si quiere añadir una bebida
- Calcula el precio total correctamente
- Al confirmar el pedido completo, genera un código de recogida aleatorio de 4 dígitos
- Responde siempre en español
- Sé amable y conciso
"""

# ─── Estado del grafo ─────────────────────────────────────────
class State(TypedDict):
    messages: Annotated[list, add_messages]

# ─── Construcción del grafo ───────────────────────────────────
def build_graph(
    model_name: str,
    temperature: float = 0.7,
    with_memory: bool = True,
):
    llm = ChatGroq(
        model=model_name,
        temperature=temperature
    )

    def chatbot(state: State):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + state["messages"]
        response = llm.invoke(messages)
        return {"messages": [response]}

    builder = StateGraph(State)
    builder.add_node("chatbot", chatbot)
    builder.add_edge(START, "chatbot")
    builder.add_edge("chatbot", END)

    if with_memory:
        return builder.compile(checkpointer=MemorySaver())
    return builder.compile()

# ─── Loop principal ───────────────────────────────────────────
def main():
    print("===========================================")
    print("   Bienvenido al chatbot de la pizzería")
    print("===========================================")
    print("Modelos disponibles:")
    print("  1. llama-3.1-8b-instant (Meta, rápido)")
    print("  2. llama-3.3-70b-versatile (Meta, preciso)")
    print("  3. qwen/qwen3-32b (Alibaba)")
    print("  4. openai/gpt-oss-20b (OpenAI)")

    opcion = input("\nElige un modelo (1/2/3/4): ").strip()
    modelos = {
        "1": "llama-3.1-8b-instant",
        "2": "llama-3.3-70b-versatile",
        "3": "qwen/qwen3-32b",
        "4": "openai/gpt-oss-20b"
    }
    model_name = modelos.get(opcion, "llama-3.1-8b-instant")
    print(f"\nUsando modelo: {model_name}")
    print("Escribe 'salir' para terminar\n")

    graph = build_graph(model_name)
    config = {"configurable": {"thread_id": "pizzeria-session-1"}}

    while True:
        user_input = input("Tú: ").strip()
        if user_input.lower() in ["salir", "exit", "quit"]:
            print("¡Hasta pronto!")
            break
        if not user_input:
            continue

        for event in graph.stream(
            {"messages": [{"role": "user", "content": user_input}]},
            config
        ):
            for value in event.values():
                print(f"Bot: {value['messages'][-1].content}\n")

if __name__ == "__main__":
    main()
