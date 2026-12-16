"""
Construccion del grafo.

Aqui conecto los nodos del modulo agent.nodes con sus aristas.
La forma del grafo es:

    [START]
       |
       v
   detect_language_node     <- regex sobre el ultimo mensaje
       |
       v
   agent_node               <- el LLM con tools bound
       |
       v
   should_continue?  -----> tools ---> tool_node ---> agent_node
       |                                  (loop hasta que el LLM no
       v                                   pida mas tools)
       end
       |
       v
    [END]

Esta forma de "grafo con loop" es la abstraccion central de LangGraph:
el LLM llama a una tool, la tool devuelve resultado, el LLM mira el
resultado y decide si seguir, hasta que ya no llame a ninguna tool.
"""

from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver

from agent.state import PizzaState
from agent.nodes import (
    detect_language_node,
    make_agent_node,
    tool_node,
    should_continue,
)


def build_graph(llm, with_memory: bool = True):
    """
    Compila el grafo completo y devuelve algo que se puede invocar
    directamente con .invoke({...}, config={...}).

    Args:
        llm: instancia de ChatOpenAI ya configurada (desde .env normalmente).
        with_memory: si True, activa el checkpointing en memoria para que
                     una misma conversacion (mismo thread_id) recuerde
                     turnos anteriores.
    """
    builder = StateGraph(PizzaState)

    # Registro los tres nodos
    builder.add_node("detect_language", detect_language_node)
    builder.add_node("agent", make_agent_node(llm))
    builder.add_node("tools", tool_node)

    # Aristas fijas: START -> detect_language -> agent
    builder.add_edge(START, "detect_language")
    builder.add_edge("detect_language", "agent")

    # Arista condicional: el agente o llama a una tool, o termina
    builder.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "end": END},
    )

    # Despues de ejecutar la tool vuelvo al agente para que vea el resultado
    builder.add_edge("tools", "agent")

    # Compilo con o sin memoria segun el flag
    if with_memory:
        memory = MemorySaver()
        return builder.compile(checkpointer=memory)
    return builder.compile()
