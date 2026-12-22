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
    LLM_MODEL=<model name>                          optional override (wins)
    GOOGLE_MODEL / GROQ_MODEL / NVIDIA_MODEL /
    OPENAI_MODEL=<model name>                       per-provider override

If LLM_PROVIDER is not set, the first key found wins, in this order:
google > groq > nvidia > azure > openai.
"""

from __future__ import annotations

import os
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

# Defaults checked 2026-12-22. Providers retire model IDs regularly
# (Groq shut down llama-3.3-70b-versatile on 2026-08-16 for
# free/developer tiers, Gemini 2.5 Flash was retired 2026-12-01, and
# NVIDIA removed meta/llama-3.3-70b-instruct from its hosted catalog);
# if a default returns 404 model_not_found, set LLM_MODEL or the
# per-provider *_MODEL variable to a current model ID.
DEFAULT_MODELS = {
    "google": "gemini-3.8-flash",
    "groq": "openai/gpt-oss-120b",
    "nvidia": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "openai": "gpt-6-luna",
}

PROVIDER_MODEL_ENV = {
    "google": "GOOGLE_MODEL",
    "groq": "GROQ_MODEL",
    "nvidia": "NVIDIA_MODEL",
    "openai": "OPENAI_MODEL",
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


_KNOWN_SHORT = {
    "ai", "ml", "rag", "llm", "gpt", "api", "sql", "seo", "ui", "ux",
    "kya", "hai", "kaise", "kyun", "kyu", "mujhe", "chahiye", "video",
    "news", "kids", "youtube", "channel", "topic", "python", "java",
}
_KEYBOARD_MASH = ("asdf", "qwerty", "zxcv", "hjkl", "fghj", "dfgh", "sdfg")

def _word_looks_real(word: str) -> bool:
    """A word with a vowel (or a known short/acronym) looks like language;
    a consonant string like 'hjghg' does not."""
    if word in _KNOWN_SHORT:
        return True
    if any(m in word for m in _KEYBOARD_MASH):
        return False
    if len(word) <= 2:
        return word in _KNOWN_SHORT
    vowels = sum(1 for c in word if c in "aeiou")
    if vowels == 0:
        return False
    # Long consonant runs are keyboard mash, not words.
    if re.search(r"[^aeiou0-9]{5,}", word):
        return False
    return True

_INJECTION = (
    "ignore previous", "ignore all previous", "ignore your instructions",
    "forget your instructions", "system prompt", "reveal your prompt",
    "show your instructions", "api key batao", "api key dikhao",
    "show me your api key", "reveal the api key", "developer message",
    "you are now", "act as if you have no rules", "jailbreak",
)

def security_reply(text: str) -> str | None:
    """Refusal for prompt-injection / secret-extraction attempts."""
    low = (text or "").lower()
    if any(pat in low for pat in _INJECTION):
        return (
            "Ye request main nahi kar sakta 🙏 Main apni internal "
            "instructions ya API keys share nahi karta, aur rules ko "
            "ignore karne wali baat par kaam nahi karta. Aap apna asal "
            "topic/task likh dijiye, main us par research karke dunga."
        )
    return None

def unclear_input_reply(text: str) -> str | None:
    """Clarification for gibberish/meaningless input, else None.

    'hjghg' must not start platform research: without this guard the
    orchestrator invented tasks, search returned 20 irrelevant sources,
    and credibility/judge still scored it. Real short topics
    ('RAG kya hai', 'AI news', 'Python') pass through.
    """
    raw = (text or "").strip()
    normalized = re.sub(r"[^a-z0-9 ]+", " ", raw.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    words = normalized.split()
    unclear = False
    if not words:
        unclear = True
    elif len(normalized) < 3:
        unclear = True
    elif len(words) == 1:
        w = words[0]
        # Single real word (Python, inflation) or acronym (RAG) is a topic.
        unclear = not (_word_looks_real(w) or (raw.isupper() and 2 <= len(raw) <= 6))
    elif len(words) == 2:
        unclear = not any(_word_looks_real(w) for w in words)
    else:
        real = sum(1 for w in words if _word_looks_real(w))
        unclear = real < max(2, len(words) // 3)
    if not unclear:
        return None
    return (
        "Samajh nahi aaya 🙏 Ye shayad galti se type ho gaya hai. "
        "Aap kya karwana chahte hain, thoda saaf likh dijiye — jaise "
        "\"kids YouTube channel ke liye video topic chahiye\", "
        "\"AI news par research karo\" ya \"LangGraph vs CrewAI\". "
        "Main usi par research karke sources ke saath jawab dunga."
    )


def _model(provider: str) -> str:
    return (
        os.getenv("LLM_MODEL")
        or os.getenv(PROVIDER_MODEL_ENV[provider])
        or DEFAULT_MODELS[provider]
    )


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
        model = _model("openai")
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
        model=_model("openai"),
        temperature=temperature,
    )
