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
from langchain_core.messages import HumanMessage

from llm import ask_llm
from state import AgentState, Critique

APPROVED = "approved"
NEEDS_REVISION = "needs_revision"
# An "approved" verdict below this score is a contradiction; the
# score wins and the report goes back for revision.
APPROVAL_MIN_SCORE = 7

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
    "supported claims is approved even if it is short. "
    "Approved means score 7-10; below 7 must be needs_revision.\n"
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
    return ask_llm(llm, system, user)


def _as_str_list(value) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _parse_critique(raw: str) -> Critique:
    """Parse the critic's JSON reply, tolerating messy LLM output.

    An unparseable reply is NOT an approval. It used to fall back to
    approved/score-0, which is how a broken report shipped with
    "approved (score 0/10)". Now it asks for a revision; the graph's
    revision cap still guarantees the loop terminates.
    """
    raw = re.sub(r"```(?:json)?", "", raw or "").strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if not isinstance(data, dict):
                raise ValueError("critic reply is not a JSON object")
            verdict = str(data.get("verdict", "")).strip().lower()
            try:
                score = int(float(data.get("score")))
            except (TypeError, ValueError):
                score = None
            if verdict not in (APPROVED, NEEDS_REVISION):
                verdict = (
                    APPROVED
                    if score is not None and score >= APPROVAL_MIN_SCORE
                    else NEEDS_REVISION
                )
            if score is None:
                score = APPROVAL_MIN_SCORE if verdict == APPROVED else 4
            score = max(0, min(10, score))
            issues = _as_str_list(data.get("issues", []))
            if verdict == APPROVED and score < APPROVAL_MIN_SCORE:
                verdict = NEEDS_REVISION
                issues.append(
                    f"Critic approved with a low score ({score}/10); "
                    "treating as needs_revision."
                )
            return Critique(
                verdict=verdict,
                score=score,
                issues=issues,
                revision_instructions=str(
                    data.get("revision_instructions", "")
                ).strip(),
                extra_queries=_as_str_list(data.get("extra_queries", []))[:3],
            )
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    return Critique(
        verdict=NEEDS_REVISION,
        score=0,
        issues=["Critic reply could not be parsed; not approving blindly."],
        revision_instructions=(
            "Rewrite the report answering every sub-question, citing "
            "the numbered findings inline like [1], [2]."
        ),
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
        findings = (state.get("findings") or "").strip()
        if not state.get("sources") or findings in ("", "(no relevant sources found)"):
            # No evidence = nothing to approve, whatever the report
            # says. Deterministic, no LLM call needed.
            critique = Critique(
                verdict=NEEDS_REVISION,
                score=0,
                issues=["No relevant sources were found for this topic."],
                revision_instructions=(
                    "Search again with clearer queries; do not write "
                    "claims without supporting sources."
                ),
                extra_queries=[state.get("topic", "")][:1],
            )
        else:
            raw = _ask(
                self.llm,
                _SYSTEM_PROMPT,
                f"Topic: {state['topic']}\n\nSub-questions:\n"
                + "\n".join(f"- {q}" for q in state.get("sub_questions", []))
                + f"\n\nFindings (numbered evidence):\n{findings}"
                + f"\n\nReport to review:\n{state.get('report', '(empty)')}",
            )
            critique = _parse_critique(raw)
        revision_count = state.get("revision_count", 0)
        if critique["verdict"] == NEEDS_REVISION:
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
