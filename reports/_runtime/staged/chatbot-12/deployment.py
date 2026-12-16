"""LangGraph Agent Server entry point."""

import os

from chatbot import build_graph


graph = build_graph(
    model_name=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
    temperature=float(os.getenv("GROQ_TEMPERATURE", "0.7")),
    with_memory=False,
)
