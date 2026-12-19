"""Graph wiring: which agents run, and in what order.

Today the graph is a simple pipeline:

    START -> planner -> researcher -> synthesizer -> END
             (___________ Research Agent ___________)

When new agents arrive (critic, writer, coder, supervisor), this is
the only file that changes: add their nodes and edges here, e.g. a
conditional edge from critic back to researcher for a revision loop.
"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from agents.research_agent import ResearchAgent, SearchFn
from llm import get_llm
from state import AgentState
from tools.search import search_web


def build_graph(llm: BaseChatModel | None = None, search_fn: SearchFn = search_web):
    """Build and compile the multi-agent graph.

    llm / search_fn are injectable so tests can pass fakes
    without needing API keys or network access.
    """
    research = ResearchAgent(llm or get_llm(), search_fn=search_fn)

    builder = StateGraph(AgentState)
    builder.add_node("planner", research.planner)
    builder.add_node("researcher", research.researcher)
    builder.add_node("synthesizer", research.synthesizer)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "researcher")
    builder.add_edge("researcher", "synthesizer")
    builder.add_edge("synthesizer", END)

    return builder.compile()


def run_research(topic: str, **graph_kwargs) -> AgentState:
    """Run the full pipeline for one topic and return the final state."""
    graph = build_graph(**graph_kwargs)
    return graph.invoke({"topic": topic, "messages": []})
