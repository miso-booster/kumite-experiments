"""
Nodos del grafo.

El grafo de LangGraph esta hecho de nodos + aristas. Aqui defino tres
nodos (mas el router que es solo una funcion):

  - detect_language_node: nodo ligero que mira el ultimo mensaje del
    usuario y, si pide cambiar de idioma, actualiza state['language'].
  - agent_node: el nodo principal donde corre el LLM con las tools
    bound. Genera la respuesta o decide llamar a una herramienta.
  - tool_node: ejecuta las llamadas a tool. Uso el ToolNode que
    LangGraph trae listo, no me hace falta escribirlo a mano.
  - should_continue: el router. Decide si seguir llamando tools o cerrar.
"""

import re
from typing import Literal

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from agent.state import PizzaState, Language
from agent.prompts import get_system_prompt
from agent.tools import ALL_TOOLS


# =============================================================
# Deteccion de idioma
# =============================================================
# Esto es a proposito un matcher de regex tonto, no quiero que el LLM
# decida cuando cambiar de idioma porque a veces se le olvida actualizar
# el slot. Con regex me aseguro de que cuando el usuario pide cambio
# (en cualquiera de los tres idiomas) el slot pasa al nuevo valor y
# el siguiente system prompt ya sale en el idioma correcto.
_LANG_PATTERNS = {
    "es": [
        r"\b(español|spanish|castellano)\b",
        r"cambia(r)?\s+a\s+espa",
        r"habla(r)?\s+espa",
        r"en\s+espa",
    ],
    "zh": [
        r"中文",
        r"汉语",
        r"普通话",
        r"chinese",
        r"mandarin",
    ],
    "en": [
        r"\b(english|inglés)\b",
        r"switch\s+to\s+english",
        r"speak\s+english",
        r"in\s+english",
    ],
}


def detect_language_node(state: PizzaState) -> dict:
    """
    Mira el ultimo HumanMessage. Si contiene una senal de cambio de
    idioma, devuelve el slot actualizado. Si no, no devuelve nada y el
    estado se queda como esta.
    """
    messages = state.get("messages", [])
    if not messages:
        return {}

    # Busco el mensaje humano mas reciente
    last_human = None
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            last_human = m.content
            break
    if not last_human:
        return {}

    text = last_human.lower()
    current_lang = state.get("language", "es")

    for lang, patterns in _LANG_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, text, flags=re.IGNORECASE):
                # Si ya estoy en ese idioma no cambio nada
                if lang != current_lang:
                    return {"language": lang}
                return {}

    return {}


# =============================================================
# Nodo principal del LLM (factory: recibe el LLM y devuelve la funcion)
# =============================================================
def make_agent_node(llm):
    """
    Factory: vinculo las tools al LLM y devuelvo la funcion-nodo.

    Hago el patron de factory porque para los experimentos paso LLMs
    distintos (deepseek-chat, qwen-turbo, etc.) y asi obtengo un
    agent_node nuevo para cada uno sin duplicar codigo.
    """
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    def agent_node(state: PizzaState) -> dict:
        language: Language = state.get("language", "es")
        system_prompt = get_system_prompt(language)

        # Pongo el system prompt al principio en cada turno. Es importante
        # porque despues de un cambio de idioma quiero que el LLM vea el
        # prompt nuevo, no que reuse el del turno anterior.
        full_messages = [SystemMessage(content=system_prompt)] + list(state["messages"])

        response: AIMessage = llm_with_tools.invoke(full_messages)
        return {"messages": [response]}

    return agent_node


# =============================================================
# Ejecutor de herramientas (uso el ToolNode integrado)
# =============================================================
tool_node = ToolNode(ALL_TOOLS)


# =============================================================
# Router: decide la siguiente arista
# =============================================================
def should_continue(state: PizzaState) -> Literal["tools", "end"]:
    """
    Si el ultimo mensaje del LLM trae tool_calls, vamos al nodo de
    tools. Si no, hemos terminado el turno y vamos a END.
    """
    last_msg = state["messages"][-1]
    if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
        return "tools"
    return "end"
