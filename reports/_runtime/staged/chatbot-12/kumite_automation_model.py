"""Model adapter imported only by staged chatbot copies."""

from __future__ import annotations

import os

from langchain_openai import ChatOpenAI as _ChatOpenAI


def ChatOpenAI(**kwargs):
    """Use one OpenAI-compatible endpoint for every staged chatbot."""
    kwargs.pop("groq_api_key", None)
    kwargs.pop("model_name", None)
    kwargs.update(
        model=os.environ["KUMITE_MODEL"],
        api_key=os.environ["KUMITE_API_KEY"],
        base_url=os.environ["KUMITE_BASE_URL"],
    )
    return _ChatOpenAI(**kwargs)


ChatGroq = ChatOpenAI
