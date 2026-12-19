"""Graph wiring: which agents run, and in what order.

The graph is no longer a straight pipeline. The Critic Agent adds a
LOOP — the key LangGraph concept in this project:

    START -> planner -> researcher -> synthesizer -> critic
                          ^                            |
                          |      needs_revision        |
                          +------ (conditional edge) --+
                                                       |
                                  approved / max revisions
                                                       v
                                                      END
             (____ Research Agent ____)   (Critic Agent)

How the loop works:
  1. synthesizer writes a report, critic reviews it and writes a
     verdict into the shared state.
  2. A CONDITIONAL EDGE (route_after_critic) reads that verdict:
       - "approved"       -> END, the report is final.
       - "needs_revision" -> back to researcher, which searches the
         critic's extra queries; synthesizer rewrites with the
         critic's instructions; critic reviews again.
  3. The loop ALWAYS terminates: every rejection increments
     revision_count in state, and once it reaches max_revisions
     (default 2, env MAX_REVISIONS or build_graph parameter) the
     router ends the graph even if the critic still objects. The
     latest report + critique are returned either way.

Agents still never call each other. They only read/write shared
state; this file alone decides the flow.
"""

from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from agents.critic_agent import APPROVED, CriticAgent
from agents.research_agent import ResearchAgent, SearchFn
from llm import get_llm
from state import AgentState
from tools.search import search_web

DEFAULT_MAX_REVISIONS = 2


def _resolve_max_revisions(max_revisions: int | None) -> int:
    if max_revisions is not None:
        return max(0, max_revisions)
    try:
        return max(0, int(os.getenv("MAX_REVISIONS", DEFAULT_MAX_REVISIONS)))
    except ValueError:
        return DEFAULT_MAX_REVISIONS


def build_graph(
    llm: BaseChatModel | None = None,
    search_fn: SearchFn = search_web,
    max_revisions: int | None = None,
):
    """Build and compile the multi-agent graph.

    llm / search_fn are injectable so tests can pass fakes
    without needing API keys or network access.
    max_revisions caps critic loops (default: env MAX_REVISIONS or 2).
    """
    max_revisions = _resolve_max_revisions(max_revisions)
    shared_llm = llm or get_llm()
    research = ResearchAgent(shared_llm, search_fn=search_fn)
    critic = CriticAgent(shared_llm)

    def route_after_critic(state: AgentState) -> str:
        """Conditional edge: loop back for revision, or finish.

        This tiny function is the heart of the loop. LangGraph calls
        it after every critic run and follows the edge it names.
        """
        if state.get("verdict") == APPROVED:
            return END
        if state.get("revision_count", 0) >= max_revisions:
            # Safety brake: critic still unhappy, but we have revised
            # enough times. Return the best report we have.
            return END
        return "researcher"

    builder = StateGraph(AgentState)
    builder.add_node("planner", research.planner)
    builder.add_node("researcher", research.researcher)
    builder.add_node("synthesizer", research.synthesizer)
    builder.add_node("critic", critic.critic)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "researcher")
    builder.add_edge("researcher", "synthesizer")
    builder.add_edge("synthesizer", "critic")
    # The loop: critic -> researcher (revise) or critic -> END.
    builder.add_conditional_edges(
        "critic", route_after_critic, {"researcher": "researcher", END: END}
    )

    return builder.compile()


def run_research(topic: str, **graph_kwargs) -> AgentState:
    """Run the full pipeline for one topic and return the final state."""
    graph = build_graph(**graph_kwargs)
    # recursion_limit is LangGraph's own backstop against runaway
    # loops; our revision cap should always trigger long before it.
    return graph.invoke(
        {"topic": topic, "messages": [], "revision_count": 0},
        config={"recursion_limit": 50},
    )
