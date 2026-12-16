"""LangGraph Agent Server entry point."""

from dotenv import load_dotenv

from agent.graph import build_graph
from llm.client import build_llm


load_dotenv()
graph = build_graph(build_llm(), with_memory=False)
