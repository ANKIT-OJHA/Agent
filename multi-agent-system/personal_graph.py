"""Personal multi-agent graph (Ankit's design, 2026-12-22).

    START -> orchestrator (breakdown + assign + write evals, does NO work)
          -> platform_research (X / YouTube / Instagram / web / news)
          -> topic_picker -> script_writer
          -> verifier -> credibility -> judge (scores vs evals)
                                          | approved -> END
                                          | needs_revision -> script_writer (loop, capped)
"""
from __future__ import annotations
import os
from langgraph.graph import END, START, StateGraph
from agents.orchestrator import OrchestratorAgent
from agents.workers import WorkerAgents
from agents.verifier import VerifierAgent, CredibilityAgent
from agents.judge import JudgeAgent
from llm import get_llm
from tools.search import search_web
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages

class AgentState(TypedDict, total=False):
    topic: str; task_type: str; goal: str; tasks: list; eval_criteria: list
    sources: list; findings: str; search_query: str; picked_topic: str
    topic_why: str; backup_topics: list; draft: str; report: str
    verification: dict; credibility: dict; judgement: dict
    verdict: str; judge_feedback: str; revision_count: int
    messages: Annotated[list, add_messages]

def build_personal_graph(llm=None, search_fn=search_web, max_revisions=None):
    if max_revisions is None:
        try: max_revisions = max(0, int(os.getenv("MAX_REVISIONS", 2)))
        except ValueError: max_revisions = 2
    shared = llm or get_llm()
    orch, workers = OrchestratorAgent(shared), WorkerAgents(shared, search_fn=search_fn)
    verifier, credibility, judge = VerifierAgent(shared), CredibilityAgent(shared), JudgeAgent(shared)

    def route(state):
        if state.get("verdict") == "approved": return END
        if state.get("revision_count", 0) > max_revisions: return END
        return "script_writer"

    b = StateGraph(AgentState)
    b.add_node("orchestrator", orch.orchestrate)
    b.add_node("platform_research", workers.platform_research)
    b.add_node("topic_picker", workers.topic_picker)
    b.add_node("script_writer", workers.script_writer)
    b.add_node("verifier", verifier.verify)
    b.add_node("credibility", credibility.check)
    b.add_node("judge", judge.judge)
    b.add_edge(START, "orchestrator")
    b.add_edge("orchestrator", "platform_research")
    b.add_edge("platform_research", "topic_picker")
    b.add_edge("topic_picker", "script_writer")
    b.add_edge("script_writer", "verifier")
    b.add_edge("verifier", "credibility")
    b.add_edge("credibility", "judge")
    b.add_conditional_edges("judge", route, {"script_writer": "script_writer", END: END})
    return b.compile()

def run_personal_task(topic: str, **kw) -> dict:
    graph = build_personal_graph(**kw)
    return graph.invoke({"topic": topic, "messages": [], "revision_count": 0},
                        config={"recursion_limit": 60})
