"""Shared state that flows through the LangGraph graph.

Every agent/node reads from this state and returns only the keys it
updates. LangGraph merges those partial updates into the shared state,
which is what makes it easy to plug in more agents later: a new agent
just reads the keys it needs and writes its own key.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class Source(TypedDict):
    """One web result collected by the researcher."""

    title: str
    url: str
    snippet: str
    query: str  # the sub-question this source was found for


class Critique(TypedDict):
    """The critic agent's judgement on the report."""

    verdict: str  # "approved" or "needs_revision"
    score: int  # 0-10 quality score
    issues: list[str]  # unsupported claims, missing citations, gaps
    revision_instructions: str  # what the synthesizer must fix
    extra_queries: list[str]  # extra searches for the next round


class AgentState(TypedDict, total=False):
    """State shared by all agents in the system."""

    # Input
    topic: str

    # Written by the planner node
    sub_questions: list[str]

    # Written by the researcher node
    sources: list[Source]
    findings: str

    # Written by the synthesizer node
    report: str

    # Written by the critic node. `verdict` is what graph.py routes
    # on; `revision_count` is the loop's safety brake (see graph.py).
    critique: Critique
    verdict: str  # "approved" or "needs_revision"
    revision_count: int

    # Conversation / trace messages (LangGraph reducer appends instead
    # of overwriting, so every node can add its own note).
    messages: Annotated[list, add_messages]
