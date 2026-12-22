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
from langchain_core.messages import HumanMessage, SystemMessage

from state import AgentState, Source
from tools.search import search_web

SearchFn = Callable[[str, int], list[dict]]


def _ask(llm: BaseChatModel, system: str, user: str,
         call_type: str = "worker") -> str:
    from llm import ask_llm  # retry/caps/sequential, shared with all agents
    return ask_llm(llm, system, user, call_type=call_type)


def _parse_sub_questions(raw: str, topic: str) -> list[str]:
    """Parse the planner's reply, tolerating non-JSON output."""
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if match:
        try:
            questions = json.loads(match.group(0))
            questions = [str(q).strip() for q in questions if str(q).strip()]
            if questions:
                return questions[:5]
        except json.JSONDecodeError:
            pass
    # Fallback: one question per line, bullets/numbers stripped.
    lines = [re.sub(r"^[\s\-*\d.)]+", "", line).strip() for line in raw.splitlines()]
    questions = [line for line in lines if len(line) > 10]
    return questions[:5] or [topic]


def _revision_note(state: AgentState) -> str:
    """Critic feedback for the synthesizer on a revision round.

    Empty on the first pass. On later passes it tells the
    synthesizer exactly what the critic objected to, so the rewrite
    fixes those issues instead of starting blind.
    """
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
            'Reply with ONLY a JSON list of strings, e.g. ["q1", "q2"].',
            f"Topic: {topic}", call_type="planner",
        )
        sub_questions = _parse_sub_questions(raw, topic)
        return {
            "sub_questions": sub_questions,
            "messages": [HumanMessage(content=f"[planner] {len(sub_questions)} sub-questions")],
        }

    # -- Node 2: researcher ----------------------------------------------
    def researcher(self, state: AgentState) -> dict:
        # First pass: search the planner's sub-questions.
        # Revision pass (critic sent us back): keep the sources we
        # already have and search only the critic's extra queries,
        # so citation numbers [1], [2]... stay stable and grow.
        critique = state.get("critique") or {}
        extra_queries = critique.get("extra_queries", [])
        if state.get("sources") and extra_queries:
            sources = list(state["sources"])
            questions = extra_queries
        else:
            sources = []
            questions = state.get("sub_questions", [state["topic"]])
        seen_urls: set[str] = {s["url"] for s in sources}
        for question in questions:
            for hit in self.search_fn(question, 4):
                url = hit.get("url", "")
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                sources.append(
                    Source(
                        title=hit.get("title", ""),
                        url=url,
                        snippet=str(hit.get("snippet", ""))[:350],
                        query=question,
                    )
                )

        # Numbered findings block; the numbers become citations [1], [2]...
        findings = "\n\n".join(
            f"[{i}] {s['title']}\nURL: {s['url']}\n"
            f"Found for: {s['query']}\n{s['snippet']}"
            for i, s in enumerate(sources, start=1)
        )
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
            "If findings are thin on a point, say so instead of guessing.",
            f"Topic: {state['topic']}\n\nSub-questions:\n"
            + "\n".join(f"- {q}" for q in state.get("sub_questions", []))
            + f"\n\nFindings:\n{state.get('findings', '(no sources found)')}"
            + _revision_note(state), call_type="script",
        )
        return {
            "report": report,
            "messages": [HumanMessage(content="[synthesizer] report written")],
        }
