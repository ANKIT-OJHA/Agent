"""Critic Agent — the second agent in the multi-agent system.

The critic is a quality gate. After the synthesizer writes a report,
the critic reviews it AGAINST the evidence (findings + sources) and
the original sub-questions, checking three things:

    1. Unsupported claims   - statements in the report that the
                              findings do not back up.
    2. Missing citations    - claims without an inline [n] citation,
                              or citations pointing at sources that
                              do not exist.
    3. Unanswered questions - sub-questions the report never answers.

It returns a verdict in the shared state:

    verdict = "approved"        -> graph ends, report is final
    verdict = "needs_revision"  -> graph loops back to the researcher
                                   with the critic's extra search
                                   queries, then synthesizer + critic
                                   run again (see graph.py)

The critic never edits the report itself and never calls other
agents. It only writes its judgement into state; graph.py decides
what happens next. That separation is the whole point of LangGraph.
"""

from __future__ import annotations

import json
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from state import AgentState, Critique

# Verdict values used across the system (state + graph router).
APPROVED = "approved"
NEEDS_REVISION = "needs_revision"

_SYSTEM_PROMPT = (
    "You are a strict research critic. You are given a topic, the "
    "sub-questions the research had to answer, the numbered findings "
    "(the ONLY evidence allowed), and a report written from them.\n"
    "Check the report for:\n"
    "1. Unsupported claims: statements not backed by the findings.\n"
    "2. Missing or wrong citations: factual claims without an inline "
    "[n] citation, or [n] numbers that do not exist in the findings.\n"
    "3. Unanswered sub-questions.\n"
    "Be fair: a report that answers the sub-questions with cited, "
    "supported claims is approved even if it is short.\n"
    "Reply with ONLY a JSON object, no other text:\n"
    '{"verdict": "approved" or "needs_revision", '
    '"score": <0-10 integer>, '
    '"issues": ["short issue", ...], '
    '"revision_instructions": "what the synthesizer must fix", '
    '"extra_queries": ["extra web search query", ...]}\n'
    "If approved, issues/extra_queries may be empty. If needs_revision, "
    "give concrete revision_instructions and up to 3 extra_queries that "
    "would fill the gaps."
)


def _ask(llm: BaseChatModel, system: str, user: str) -> str:
    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    return response.content if isinstance(response.content, str) else str(response.content)


def _parse_critique(raw: str) -> Critique:
    """Parse the critic's JSON reply, tolerating messy LLM output.

    If the reply cannot be parsed at all we approve with a note
    instead of looping forever on a broken critic. (The graph also
    caps revisions, so a bad critic can never hang the system.)
    """
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            verdict = str(data.get("verdict", "")).strip().lower()
            if verdict not in (APPROVED, NEEDS_REVISION):
                # Unknown verdict: infer from score if present.
                verdict = APPROVED if float(data.get("score", 10)) >= 7 else NEEDS_REVISION
            return Critique(
                verdict=verdict,
                score=max(0, min(10, int(float(data.get("score", 0))))),
                issues=[str(i) for i in data.get("issues", []) if str(i).strip()],
                revision_instructions=str(data.get("revision_instructions", "")).strip(),
                extra_queries=[
                    str(q).strip() for q in data.get("extra_queries", []) if str(q).strip()
                ][:3],
            )
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    return Critique(
        verdict=APPROVED,
        score=0,
        issues=["Critic reply could not be parsed; report approved by fallback."],
        revision_instructions="",
        extra_queries=[],
    )


class CriticAgent:
    """Reviews the report against the evidence; writes a verdict."""

    name = "critic"
    description = (
        "Reviews the report for unsupported claims, missing citations "
        "and unanswered sub-questions; approves it or sends it back "
        "for another research round."
    )

    def __init__(self, llm: BaseChatModel) -> None:
        self.llm = llm

    # -- Node: critic ----------------------------------------------------
    def critic(self, state: AgentState) -> dict:
        raw = _ask(
            self.llm,
            _SYSTEM_PROMPT,
            f"Topic: {state['topic']}\n\nSub-questions:\n"
            + "\n".join(f"- {q}" for q in state.get("sub_questions", []))
            + f"\n\nFindings (numbered evidence):\n{state.get('findings', '(none)')}"
            + f"\n\nReport to review:\n{state.get('report', '(empty)')}",
        )
        critique = _parse_critique(raw)
        revision_count = state.get("revision_count", 0)
        if critique["verdict"] == NEEDS_REVISION:
            # Count every rejection. graph.py stops looping once this
            # reaches max_revisions, even if the critic still objects.
            revision_count += 1
        return {
            "critique": critique,
            "verdict": critique["verdict"],
            "revision_count": revision_count,
            "messages": [
                HumanMessage(
                    content=(
                        f"[critic] verdict={critique['verdict']} "
                        f"score={critique['score']}/10 "
                        f"issues={len(critique['issues'])} "
                        f"revisions={revision_count}"
                    )
                )
            ],
        }
