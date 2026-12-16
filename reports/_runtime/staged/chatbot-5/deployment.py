"""LangGraph Agent Server entry point."""

import os

from chatbot import build_graph, build_llm


provider = os.getenv("LLM_PROVIDER", "openai")
model = os.getenv("LLM_MODEL", "gpt-4o-mini")
temperature = float(os.getenv("LLM_TEMPERATURE", "0.2"))

graph = build_graph(
    build_llm(provider, model, temperature),
    with_memory=False,
)
