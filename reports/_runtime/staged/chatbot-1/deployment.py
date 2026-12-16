"""LangGraph Agent Server entry point for the pizza-ordering chatbot."""

from agent import build_agent


# Agent Server owns thread persistence and injects its checkpointer at runtime.
graph = build_agent(with_memory=False)
