"""LLM factory: pick a provider from environment variables.

Free providers (just paste a key in .env):
    GOOGLE_API_KEY       Gemini, via langchain-google-genai
    GROQ_API_KEY         Groq, via langchain-groq
    NVIDIA_NIM_API_KEY   NVIDIA NIM (OpenAI-compatible endpoint)

Paid providers (existing support kept):
    AZURE_OPENAI_API_KEY + AZURE_OPENAI_ENDPOINT (+ deployment/version)
    OPENAI_API_KEY

Selection:
    LLM_PROVIDER=google|groq|nvidia|azure|openai   optional
    LLM_MODEL=<model name>                          optional override

If LLM_PROVIDER is not set, the first key found wins, in this order:
google > groq > nvidia > azure > openai.
"""

from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel

DEFAULT_MODELS = {
    "google": "gemini-2.5-flash",
    "groq": "llama-3.3-70b-versatile",
    "nvidia": "meta/llama-3.3-70b-instruct",
    "openai": "gpt-4o-mini",
}

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"


def _model(provider: str) -> str:
    return os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]


def _detect_provider() -> str:
    explicit = (os.getenv("LLM_PROVIDER") or "").strip().lower()
    if explicit:
        if explicit not in (*DEFAULT_MODELS, "azure"):
            raise RuntimeError(
                f"Unknown LLM_PROVIDER={explicit!r}. "
                "Use one of: google, groq, nvidia, azure, openai."
            )
        return explicit
    if os.getenv("GOOGLE_API_KEY"):
        return "google"
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    if os.getenv("NVIDIA_NIM_API_KEY"):
        return "nvidia"
    if os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT"):
        return "azure"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    raise RuntimeError(
        "No LLM configured. Copy .env.example to .env and set at least one of "
        "GOOGLE_API_KEY, GROQ_API_KEY, NVIDIA_NIM_API_KEY, "
        "AZURE_OPENAI_API_KEY + AZURE_OPENAI_ENDPOINT, or OPENAI_API_KEY."
    )


def describe_provider() -> tuple[str, str]:
    """Return (provider, model) that get_llm() would use, without
    constructing the model. For UIs/status displays. Raises the same
    RuntimeError as get_llm() when nothing is configured."""
    provider = _detect_provider()
    if provider == "azure":
        model = os.getenv("LLM_MODEL") or os.getenv(
            "AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini"
        )
    elif provider == "openai":
        model = os.getenv("LLM_MODEL") or os.getenv(
            "OPENAI_MODEL", DEFAULT_MODELS["openai"]
        )
    else:
        model = _model(provider)
    return provider, model


def get_llm(temperature: float = 0.2) -> BaseChatModel:
    """Return a chat model based on whichever provider is configured."""
    provider = _detect_provider()

    if provider == "google":
        if not os.getenv("GOOGLE_API_KEY"):
            raise RuntimeError("LLM_PROVIDER=google but GOOGLE_API_KEY is not set in .env.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=_model("google"), temperature=temperature)

    if provider == "groq":
        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError("LLM_PROVIDER=groq but GROQ_API_KEY is not set in .env.")
        from langchain_groq import ChatGroq

        return ChatGroq(model=_model("groq"), temperature=temperature)

    if provider == "nvidia":
        api_key = os.getenv("NVIDIA_NIM_API_KEY")
        if not api_key:
            raise RuntimeError("LLM_PROVIDER=nvidia but NVIDIA_NIM_API_KEY is not set in .env.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=_model("nvidia"),
            api_key=api_key,
            base_url=NVIDIA_BASE_URL,
            temperature=temperature,
        )

    if provider == "azure":
        if not (os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT")):
            raise RuntimeError(
                "LLM_PROVIDER=azure but AZURE_OPENAI_API_KEY / AZURE_OPENAI_ENDPOINT "
                "are not set in .env."
            )
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_deployment=os.getenv("LLM_MODEL")
            or os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
            temperature=temperature,
        )

    # openai
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("LLM_PROVIDER=openai but OPENAI_API_KEY is not set in .env.")
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL", DEFAULT_MODELS["openai"]),
        temperature=temperature,
    )
