"""
CLI interactivo del bot.

Para usarlo:
    python main.py

Antes hay que tener un .env (copia de .env.example) con la API key.
"""

import os
import uuid
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

from llm.client import build_llm, describe_llm
from agent.graph import build_graph


console = Console()


def banner(llm_desc: str, default_language: str):
    """Imprime el cartel de bienvenida con la info del LLM y los comandos."""
    text = (
        f"🍕  [bold cyan]Bella Pizza Bot[/bold cyan]  (LangGraph)\n\n"
        f"LLM: [yellow]{llm_desc}[/yellow]\n"
        f"Idioma por defecto: [green]{default_language}[/green]\n\n"
        "Escribe tu mensaje. Comandos especiales:\n"
        "  [dim]/exit[/dim]    - salir\n"
        "  [dim]/reset[/dim]   - empezar conversación nueva\n"
        "  [dim]/state[/dim]   - mostrar el estado actual\n"
    )
    console.print(Panel.fit(text, border_style="cyan"))


def main():
    load_dotenv()
    default_language = os.getenv("DEFAULT_LANGUAGE", "es")

    # Construyo el LLM y compilo el grafo. Si falla la API key salgo limpio.
    try:
        llm = build_llm()
    except ValueError as e:
        console.print(f"[bold red]{e}[/bold red]")
        return

    graph = build_graph(llm, with_memory=True)
    banner(describe_llm(llm), default_language)

    # Cada sesion usa un thread_id propio. LangGraph se apoya en el para
    # asociar checkpoints, asi sabe cual es el historial de cada conversacion.
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    # Bucle principal
    while True:
        try:
            user_input = console.input("\n[bold blue]Tú ›[/bold blue] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]¡Adiós![/dim]")
            break

        if not user_input:
            continue

        # Comandos especiales antes de meter el mensaje al grafo
        if user_input == "/exit":
            console.print("[dim]¡Adiós![/dim]")
            break
        if user_input == "/reset":
            thread_id = str(uuid.uuid4())
            config = {"configurable": {"thread_id": thread_id}}
            console.print("[dim]Conversacion reiniciada.[/dim]")
            continue
        if user_input == "/state":
            try:
                snapshot = graph.get_state(config)
                values = snapshot.values
                console.print(Panel(
                    f"language={values.get('language')}\n"
                    f"pizza_size={values.get('pizza_size')}\n"
                    f"pizza_type={values.get('pizza_type')}\n"
                    f"pickup_id={values.get('pickup_id')}\n"
                    f"messages={len(values.get('messages', []))} mensaje(s)",
                    title="Estado actual",
                    border_style="dim",
                ))
            except Exception as e:
                console.print(f"[red]Aun no hay estado: {e}[/red]")
            continue

        # Mensaje normal: lo meto al grafo. La primera vez tengo que inicializar
        # todos los campos del estado; despues solo paso el mensaje nuevo y
        # el reducer add_messages lo concatena al historial existente.
        snapshot = graph.get_state(config)
        if not snapshot.values:
            initial_input = {
                "messages": [HumanMessage(content=user_input)],
                "language": default_language,
                "pizza_size": None,
                "pizza_type": None,
                "pickup_id": None,
                "total_price": None,
            }
        else:
            initial_input = {"messages": [HumanMessage(content=user_input)]}

        try:
            result = graph.invoke(initial_input, config=config)
        except Exception as e:
            console.print(f"[bold red]Error: {e}[/bold red]")
            continue

        # Imprimo solo el ultimo AIMessage con contenido (los intermedios
        # son llamadas a tool, no me interesan en el CLI).
        last_ai = None
        for m in reversed(result["messages"]):
            if hasattr(m, "type") and m.type == "ai" and m.content:
                last_ai = m.content
                break

        if last_ai:
            console.print(f"\n[bold magenta]Bot ›[/bold magenta]")
            console.print(Markdown(last_ai))


if __name__ == "__main__":
    main()
