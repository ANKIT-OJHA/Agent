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
from langchain_core.messages import HumanMessage

class AgentState(TypedDict, total=False):
    topic: str; task_type: str; goal: str; tasks: list; eval_criteria: list
    sources: list; sources_dropped: int; findings: str; search_query: str; picked_topic: str
    topic_why: str; backup_topics: list; draft: str; report: str
    verification: dict; credibility: dict; judgement: dict
    verdict: str; judge_feedback: str; revision_count: int; needs_user_input: bool
    intent: str; intent_confidence: float; intent_source: str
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

    def checked(name, fn, required):
        """Validate each agent handoff: required keys present and sane
        types, otherwise convert to a safe needs-user-input state
        instead of letting garbage flow to the next agent."""
        def node(state):
            out = fn(state) or {}
            merged = {**state, **out}
            problems = [k for k in required if merged.get(k) in (None, "")]
            if name == "platform_research" and not isinstance(merged.get("sources"), list):
                problems.append("sources:not-a-list")
            if name == "credibility":
                sc = (merged.get("credibility") or {}).get("score")
                if not isinstance(sc, (int, float)) or not 0 <= sc <= 10:
                    problems.append("credibility.score:out-of-range")
            if problems:
                out = {**out, "needs_user_input": True,
                       "verdict": out.get("verdict") or "needs_revision",
                       "messages": out.get("messages", []) + [
                           HumanMessage(content=f"[handoff-check] {name} output invalid: {problems}")]}
            return out
        return node

    b = StateGraph(AgentState)
    b.add_node("orchestrator", checked("orchestrator", orch.orchestrate, ["task_type"]))
    b.add_node("platform_research", checked("platform_research", workers.platform_research, ["findings"]))
    b.add_node("topic_picker", checked("topic_picker", workers.topic_picker, []))
    b.add_node("script_writer", checked("script_writer", workers.script_writer, ["draft"]))
    b.add_node("verifier", checked("verifier", verifier.verify, ["verification"]))
    b.add_node("credibility", checked("credibility", credibility.check, ["credibility"]))
    b.add_node("judge", checked("judge", judge.judge, ["judgement","verdict"]))
    b.add_edge(START, "orchestrator")
    b.add_conditional_edges("orchestrator",
        lambda st: END if st.get("task_type") in ("clarification", "direct_answer") else "platform_research",
        {"platform_research": "platform_research", END: END})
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
