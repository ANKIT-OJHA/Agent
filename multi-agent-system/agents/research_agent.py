"""Research Agent — the first agent in the multi-agent system.

Internally it is a small pipeline of three LangGraph nodes:

    planner      topic -> sub-questions worth researching
    researcher   sub-questions -> web sources + raw findings
    synthesizer  findings -> cited markdown report

Each node is a plain function: state in, partial state update out.
That is the contract every future agent (writer, critic, coder, ...)
will follow, so graph.py can wire new agents in without touching
this file.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage

from llm import ask_llm
from state import AgentState, Source
from tools.search import search_web

SearchFn = Callable[[str, int], list[dict]]


def _ask(llm: BaseChatModel, system: str, user: str) -> str:
    # ask_llm extracts plain text even when the provider returns
    # Gemini-style content blocks ([{"type": "text", ...}]).
    return ask_llm(llm, system, user)


def _clean_question(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip(" \t\r\n\"'")


def _parse_sub_questions(raw: str, topic: str) -> list[str]:
    """Parse the planner's reply, tolerating non-JSON output."""
    raw = re.sub(r"```(?:json)?", "", raw or "").strip()
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if match:
        try:
            questions = json.loads(match.group(0))
            questions = [_clean_question(q) for q in questions]
            questions = [
                q for q in questions
                if 5 <= len(q) <= 200 and "{'" not in q and "signature" not in q
            ]
            if questions:
                return questions[:5]
        except (json.JSONDecodeError, TypeError):
            pass
    # Fallback: one question per line, bullets/numbers stripped.
    lines = [re.sub(r"^[\s\-*\d.)]+", "", line).strip() for line in raw.splitlines()]
    lines = [
        _clean_question(line) for line in lines
        if 10 < len(line) <= 200 and "{'" not in line and "signature" not in line
    ]
    return lines[:5] or [topic]


_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "is",
    "are", "what", "how", "why", "when", "which", "who", "does", "do",
    "can", "should", "with", "from", "that", "this", "it", "its", "be",
    "mujhe", "apne", "apna", "liye", "chahiye", "kya", "hai", "hain",
    "ka", "ki", "ke", "ko", "mein", "aur", "bhi", "kuch", "kaise",
}


def _keywords(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {w for w in words if len(w) >= 3 and w not in _STOPWORDS}


def _is_relevant(hit: dict, keywords: set[str]) -> bool:
    """Drop search hits that share no meaningful word with the query.

    DuckDuckGo happily returns generic popular pages (typing-test
    sites showed up for a kids-YouTube query) when a query is odd.
    A hit must overlap the query/topic keywords to become evidence.
    """
    if not keywords:
        return True
    haystack = " ".join(
        str(hit.get(k, "")) for k in ("title", "snippet", "url")
    ).lower()
    overlap = sum(1 for word in keywords if word in haystack)
    needed = 2 if len(keywords) >= 5 else 1
    return overlap >= needed


def _revision_note(state: AgentState) -> str:
    """Critic feedback for the synthesizer on a revision round."""
    critique = state.get("critique") or {}
    if critique.get("verdict") != "needs_revision":
        return ""
    issues = "\n".join(f"- {i}" for i in critique.get("issues", []))
    return (
        "\n\nA critic reviewed your previous draft and asked for a "
        f"revision.\nIssues found:\n{issues}\n"
        f"Revision instructions: {critique.get('revision_instructions', '')}\n"
        "Rewrite the full report fixing every issue. Remove or soften "
        "any claim the findings do not support, and cite every "
        "factual claim inline like [1], [2]."
    )


class ResearchAgent:
    """Planner + researcher + synthesizer, sharing one LLM."""

    name = "research"
    description = "Breaks a topic into sub-questions, searches the web, writes a cited report."

    def __init__(self, llm: BaseChatModel, search_fn: SearchFn = search_web) -> None:
        self.llm = llm
        self.search_fn = search_fn

    # -- Node 1: planner -------------------------------------------------
    def planner(self, state: AgentState) -> dict:
        topic = state["topic"]
        raw = _ask(
            self.llm,
            "You are a research planner. Given a topic, break it into "
            "3-5 focused sub-questions that together cover the topic. "
            "The topic may be in Hindi or Hinglish; understand its intent "
            "and write the sub-questions in clear, search-friendly English "
            "(they will be used as web search queries). "
            'Reply with ONLY a JSON list of strings, e.g. ["q1", "q2"].',
            f"Topic: {topic}",
        )
        sub_questions = _parse_sub_questions(raw, topic)
        return {
            "sub_questions": sub_questions,
            "messages": [HumanMessage(content=f"[planner] {len(sub_questions)} sub-questions")],
        }

    # -- Node 2: researcher ----------------------------------------------
    def researcher(self, state: AgentState) -> dict:
        critique = state.get("critique") or {}
        extra_queries = critique.get("extra_queries", [])
        if state.get("sources") and extra_queries:
            sources = list(state["sources"])
            questions = extra_queries
        else:
            sources = []
            questions = state.get("sub_questions", [state["topic"]])
        seen_urls: set[str] = {s["url"] for s in sources}
        topic = state.get("topic", "")
        for question in questions:
            keywords = _keywords(question) | _keywords(topic)
            hits = self.search_fn(question[:200], 4)
            relevant = [h for h in hits if _is_relevant(h, keywords)]
            if not relevant and question.strip().lower() != topic.strip().lower():
                # Odd sub-question found nothing on-topic: retry once
                # with the user's own topic before giving up on it.
                retry = self.search_fn(topic[:200], 4)
                relevant = [h for h in retry if _is_relevant(h, keywords)]
                question = topic
            for hit in relevant:
                url = hit.get("url", "")
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                sources.append(
                    Source(
                        title=hit.get("title", ""),
                        url=url,
                        snippet=hit.get("snippet", ""),
                        query=question,
                    )
                )

        findings = "\n\n".join(
            f"[{i}] {s['title']}\nURL: {s['url']}\n"
            f"Found for: {s['query']}\n{s['snippet']}"
            for i, s in enumerate(sources, start=1)
        ) or "(no relevant sources found)"
        return {
            "sources": sources,
            "findings": findings,
            "messages": [HumanMessage(content=f"[researcher] {len(sources)} sources")],
        }

    # -- Node 3: synthesizer ---------------------------------------------
    def synthesizer(self, state: AgentState) -> dict:
        report = _ask(
            self.llm,
            "You are a research synthesizer. Write a clear markdown report "
            "on the topic using ONLY the numbered findings provided. Cite "
            "sources inline like [1], [2] after the claims they support. "
            "Structure: # title, short intro, ## sections per theme, "
            "## Key takeaways, ## Sources (numbered list of URLs). "
            "If findings are thin on a point, say so instead of guessing. "
            "If there are no relevant sources, say that plainly instead "
            "of writing a report from unrelated material.",
            f"Topic: {state['topic']}\n\nSub-questions:\n"
            + "\n".join(f"- {q}" for q in state.get("sub_questions", []))
            + f"\n\nFindings:\n{state.get('findings', '(no sources found)')}"
            + _revision_note(state),
        )
        return {
            "report": report,
            "messages": [HumanMessage(content="[synthesizer] report written")],
        }
