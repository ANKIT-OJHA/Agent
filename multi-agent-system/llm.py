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
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

DEFAULT_MODELS = {
    "google": "gemini-2.5-flash",
    "groq": "llama-3.3-70b-versatile",
    "nvidia": "meta/llama-3.3-70b-instruct",
    "openai": "gpt-4o-mini",
}

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"


def extract_text(content) -> str:
    """Plain text from an LLM response's content, whatever its shape.

    Some providers (newer Gemini via langchain-google-genai) return
    content as a list of blocks instead of a string:
        [{"type": "text", "text": "...", "extras": {"signature": ...}}]
    str()-ing that list leaks the raw Python repr (signature and all)
    into the report and breaks every JSON parser downstream. This
    pulls out only the text parts.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        return "".join(extract_text(part) for part in content)
    if isinstance(content, dict):
        for key in ("text", "content", "value"):
            value = content.get(key)
            if isinstance(value, str):
                return value
            if isinstance(value, (list, tuple)):
                return extract_text(value)
        return ""  # e.g. a signature/metadata block: no text in it
    text = getattr(content, "text", None)
    if isinstance(text, str):
        return text
    inner = getattr(content, "content", None)
    if inner is not None and inner is not content:
        return extract_text(inner)
    return str(content)


def ask_llm(llm: BaseChatModel, system: str, user: str) -> str:
    """One system+user round trip, returning clean plain text."""
    response = llm.invoke(
        [SystemMessage(content=system), HumanMessage(content=user)]
    )
    text = extract_text(getattr(response, "content", response))
    if text.strip():
        return text
    # Newer LangChain messages also expose a .text property.
    fallback = getattr(response, "text", "")
    return fallback if isinstance(fallback, str) else extract_text(fallback)


_GREETINGS = {
    "hi", "hii", "hello", "hey", "namaste", "namaskar", "hola",
    "good morning", "good afternoon", "good evening", "gm",
    "kaise ho", "kaise hai", "kya haal hai", "how are you",
    "who are you", "tum kaun ho", "aap kaun ho",
}
_THANKS = {"thanks", "thank you", "dhanyavaad", "dhanyawad", "shukriya", "thx"}
_BYES = {"bye", "bye bye", "goodbye", "alvida", "see you", "good night"}


def small_talk_reply(text: str) -> str | None:
    """Conversational reply for greetings/small talk, else None.

    "HI" is not a research topic: without this, the planner invents
    sub-questions about the history of "hi" and searches for them.
    Only short greeting-like messages match; real topics (even short
    ones like "RAG kya hai?") return None and go to the agents.
    """
    normalized = re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized:
        return None
    words = normalized.split()
    if normalized in _THANKS:
        return (
            "Dhanyavaad! 🙏 Aur koi topic research karna ho to likh "
            "dijiye — main sources ke saath report bana dunga."
        )
    if normalized in _BYES:
        return "Alvida! 👋 Jab research chahiye ho, aa jaiyega."
    if normalized in _GREETINGS or (
        len(words) <= 4 and words[0] in {"hi", "hello", "hey", "namaste"}
    ):
        return (
            "Namaste! 🙏 Main aapka multi-agent research assistant hoon. "
            "Koi topic ya sawaal dijiye — jaise \"LangGraph vs CrewAI\", "
            "\"How does RAG work?\" ya \"kids YouTube channel ke liye "
            "video topics\" — main web research karke sources ke saath "
            "report bana dunga."
        )
    return None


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
