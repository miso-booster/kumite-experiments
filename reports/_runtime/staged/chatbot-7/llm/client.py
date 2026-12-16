"""
Fabrica de clientes LLM.

Saco esto a un modulo aparte porque quiero que cambiar de proveedor sea
solo editar el .env, sin tocar codigo. Sirve para cualquier API
compatible con OpenAI Chat Completions: DeepSeek, OpenAI, Qwen, GLM,
Doubao, Ollama, OpenRouter, etc.

build_llm() acepta parametros explicitos que sobreescriben el .env, lo
uso para los experimentos donde paso varios modelos / temperaturas.
"""

import os
from typing import Optional
from dotenv import load_dotenv
from kumite_automation_model import ChatOpenAI


def build_llm(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> ChatOpenAI:
    """
    Devuelve una instancia de ChatOpenAI configurada.

    Si todos los parametros son None, leo los valores del .env.
    Si paso algun parametro explicitamente, ese gana sobre el .env.
    Esto ultimo es lo que uso en los experimentos para comparar modelos.
    """
    # Cargo el .env. Esto es idempotente, llamarlo varias veces no rompe nada.
    load_dotenv()

    # Resolucion: lo que me pasen primero, .env despues, default al final.
    base_url = base_url or os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    api_key = api_key or os.getenv("LLM_API_KEY", "")
    model = model or os.getenv("LLM_MODEL", "deepseek-chat")
    temperature = (
        temperature
        if temperature is not None
        else float(os.getenv("LLM_TEMPERATURE", "0.3"))
    )
    configured_max_tokens = os.getenv("LLM_MAX_TOKENS")
    if max_tokens is None and configured_max_tokens:
        max_tokens = int(configured_max_tokens)

    # Si no hay API key (o esta sin rellenar) prefiero fallar pronto y claro.
    if not api_key or api_key.startswith("sk-your-"):
        raise ValueError(
            "LLM_API_KEY no configurado. "
            "Copia .env.example a .env y rellena tu API key."
        )

    return ChatOpenAI(
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def describe_llm(llm: ChatOpenAI) -> str:
    """Una linea para logs e informes — me ayuda a saber con que LLM corri cada test."""
    return (
        f"model={llm.model_name} | "
        f"temperature={llm.temperature} | "
        f"base_url={llm.openai_api_base}"
    )
