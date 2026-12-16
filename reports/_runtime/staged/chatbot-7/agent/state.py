"""
Estado de la conversacion.

LangGraph se basa en un grafo de estados: todos los nodos comparten
un mismo State, lo leen, lo modifican y devuelven la actualizacion.

Mi PizzaState junta cuatro cosas en una:
  - memoria corta (los mensajes de la conversacion)
  - estado de negocio (lo que el usuario lleva pedido hasta ahora)
  - configuracion (el idioma activo)
  - resultados (el codigo de recogida y el precio del ultimo pedido)
"""

from typing import Annotated, List, Literal, Optional, TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


Language = Literal["es", "zh", "en"]
PizzaSize = Literal["small", "medium", "large"]
PizzaType = Literal["margherita", "marinara", "hawaiian"]


class PizzaState(TypedDict):
    """
    Estado del bot de la pizzeria.

    Campos:
        messages:    historial de mensajes (se acumula via add_messages)
        language:    idioma activo, por defecto "es"
        pizza_size:  tamano del pedido en curso
        pizza_type:  tipo del pedido en curso
        pickup_id:   codigo de recogida del ultimo pedido
        total_price: precio total del ultimo pedido
    """
    messages: Annotated[List[BaseMessage], add_messages]
    language: Language
    pizza_size: Optional[PizzaSize]
    pizza_type: Optional[PizzaType]
    pickup_id: Optional[str]
    total_price: Optional[float]


def make_initial_state(language: Language = "es") -> PizzaState:
    """Devuelve un estado inicial vacio."""
    return PizzaState(
        messages=[],
        language=language,
        pizza_size=None,
        pizza_type=None,
        pickup_id=None,
        total_price=None,
    )
