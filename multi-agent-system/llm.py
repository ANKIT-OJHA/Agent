"""LLM factory: Azure OpenAI if configured, otherwise OpenAI.

Configuration is read from environment variables (see .env.example):

Azure OpenAI (checked first, because that is what we use at work):
    AZURE_OPENAI_API_KEY
    AZURE_OPENAI_ENDPOINT        e.g. https://<resource>.openai.azure.com/
    AZURE_OPENAI_DEPLOYMENT      deployment name, e.g. gpt-4o-mini
    AZURE_OPENAI_API_VERSION     optional, defaults to 2024-10-21

OpenAI:
    OPENAI_API_KEY
    OPENAI_MODEL                 optional, defaults to gpt-4o-mini
"""

from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel


def get_llm(temperature: float = 0.2) -> BaseChatModel:
    """Return a chat model based on whichever provider is configured."""
    if os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT"):
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
            temperature=temperature,
        )

    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=temperature,
        )

    raise RuntimeError(
        "No LLM configured. Copy .env.example to .env and set either "
        "AZURE_OPENAI_API_KEY + AZURE_OPENAI_ENDPOINT, or OPENAI_API_KEY."
    )
