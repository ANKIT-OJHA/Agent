"""Personal multi-agent graph (Ankit's design, 2026-12-22).

Supervisor is the GATEKEEPER (Ankit: "supervisor ko lage ki ye aage
bhejne ke liye nahi hai to nahi bhejna — wahi supervisor handle
kare"):

    START -> supervisor (LLM intent judgement, decides)
              |- greeting/capability/direct/injection
              |     -> supervisor handles ITSELF -> END (no workers)
              |- clarify / low confidence / weird
              |     -> ask_user: LangGraph interrupt() pauses the
              |        graph on its checkpoint/thread, asks the user,
              |        Command(resume=answer) resumes -> supervisor
              |        re-judges the clarified topic
              '- research_task, sufficient confidence ONLY
                    -> orchestrator (plan+evals) -> platform_research
                    -> topic_picker -> script_writer -> verifier
                    -> credibility -> judge
                                          | approved -> END
                                          | needs_revision -> script_writer

Checkpointing: graph compiles with a checkpointer (InMemorySaver by
default; pass a durable saver for production — recipe in
RESEARCH-HARNESS-REPORT.md). Every run needs a thread_id; resume
uses the SAME thread_id on the SAME graph/checkpointer.
"""
from __future__ import annotations

import os
import uuid
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from agents.judge import JudgeAgent
from agents.orchestrator import OrchestratorAgent
from agents.supervisor import SupervisorAgent, merge_clarification
from agents.verifier import CredibilityAgent, VerifierAgent
from agents.workers import WorkerAgents
from llm import get_llm
from tools.search import search_web


class AgentState(TypedDict, total=False):
    topic: str; original_topic: str; user_clarification: str
    clarification_rounds: int
    route: str            # handled | ask_user | delegate
    handled_by: str       # supervisor | workers
    delegated: bool
    supervisor_decision: dict
    question_for_user: str; reply: str
    task_type: str; goal: str; tasks: list; eval_criteria: list
    sources: list; sources_dropped: int; findings: str; search_query: str
    picked_topic: str; topic_why: str; backup_topics: list
    draft: str; report: str
    verification: dict; credibility: dict; judgement: dict
    verdict: str; judge_feedback: str; revision_count: int
    needs_user_input: bool
    intent: str; intent_confidence: float; intent_source: str
    messages: Annotated[list, add_messages]


def build_personal_graph(llm=None, search_fn=search_web, max_revisions=None,
                         checkpointer=None):
    if max_revisions is None:
        try:
            max_revisions = max(0, int(os.getenv("MAX_REVISIONS", 2)))
        except ValueError:
            max_revisions = 2
    shared = llm or get_llm()
    supervisor = SupervisorAgent(shared)
    orch = OrchestratorAgent(shared)
    workers = WorkerAgents(shared, search_fn=search_fn)
    verifier, credibility, judge = (VerifierAgent(shared),
                                   CredibilityAgent(shared), JudgeAgent(shared))

    def ask_user(state):
        """Human-in-loop pause. interrupt() FIRST — no side effects
        before it, because this node re-runs from the top on resume
        (LangGraph recipe). State is checkpointed under thread_id."""
        answer = interrupt({
            "type": "clarification",
            "question": state.get("question_for_user") or
                        "Thoda saaf likh dijiye — aap kya karwana chahte hain?",
            "intent": state.get("intent", ""),
            "confidence": state.get("intent_confidence"),
            "original_topic": state.get("original_topic", state.get("topic", "")),
        })
        topic = merge_clarification(state.get("topic", ""), answer)
        return {"topic": topic, "user_clarification": str(answer or ""),
                "clarification_rounds": state.get("clarification_rounds", 0) + 1,
                "needs_user_input": False, "question_for_user": "",
                "messages": [HumanMessage(
                    content=f"[ask_user] user clarified -> {topic[:120]}")]}

    def route_after_judge(state):
        if state.get("verdict") == "approved":
            return END
        if state.get("revision_count", 0) > max_revisions:
            return END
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
    b.add_node("supervisor", supervisor.decide)
    b.add_node("ask_user", ask_user)
    b.add_node("orchestrator", checked("orchestrator", orch.plan, ["task_type"]))
    b.add_node("platform_research", checked("platform_research", workers.platform_research, ["findings"]))
    b.add_node("topic_picker", checked("topic_picker", workers.topic_picker, []))
    b.add_node("script_writer", checked("script_writer", workers.script_writer, ["draft"]))
    b.add_node("verifier", checked("verifier", verifier.verify, ["verification"]))
    b.add_node("credibility", checked("credibility", credibility.check, ["credibility"]))
    b.add_node("judge", checked("judge", judge.judge, ["judgement", "verdict"]))
    b.add_edge(START, "supervisor")
    b.add_conditional_edges(
        "supervisor",
        lambda st: {"delegate": "orchestrator",
                    "ask_user": "ask_user"}.get(st.get("route"), END),
        {"orchestrator": "orchestrator", "ask_user": "ask_user", END: END})
    b.add_edge("ask_user", "supervisor")   # re-judge clarified topic
    b.add_edge("orchestrator", "platform_research")
    b.add_edge("platform_research", "topic_picker")
    b.add_edge("topic_picker", "script_writer")
    b.add_edge("script_writer", "verifier")
    b.add_edge("verifier", "credibility")
    b.add_edge("credibility", "judge")
    b.add_conditional_edges("judge", route_after_judge,
                            {"script_writer": "script_writer", END: END})
    return b.compile(checkpointer=checkpointer or InMemorySaver())


def _normalize(state: dict, thread_id: str) -> dict:
    """Interrupt result -> clean dict callers/UI can show directly:
    the question IS the reply, needs_user_input, no fake report."""
    state = dict(state or {})
    interrupts = state.pop("__interrupt__", None)
    state["thread_id"] = thread_id
    if interrupts:
        payload = interrupts[0].value if interrupts else {}
        if not isinstance(payload, dict):
            payload = {"question": str(payload)}
        question = payload.get("question", "")
        state.update({
            "interrupted": True, "needs_user_input": True,
            "question_for_user": question, "interrupt": payload,
            "task_type": "clarification", "verdict": "clarification",
            "route": "ask_user", "handled_by": "supervisor",
            "delegated": False, "sources": state.get("sources") or [],
            "draft": question, "report": question, "reply": question,
        })
    else:
        state["interrupted"] = False
    return state


class PersonalAgent:
    """Holds graph + checkpointer so interrupt/resume works across
    calls on the same thread_id (Streamlit session, CLI, tests)."""

    def __init__(self, llm=None, search_fn=search_web, max_revisions=None,
                 checkpointer=None):
        self.graph = build_personal_graph(
            llm=llm, search_fn=search_fn, max_revisions=max_revisions,
            checkpointer=checkpointer)

    def _config(self, thread_id):
        return {"configurable": {"thread_id": thread_id},
                "recursion_limit": 60}

    def run(self, topic: str, thread_id: str | None = None) -> dict:
        thread_id = thread_id or uuid.uuid4().hex
        state = self.graph.invoke(
            {"topic": topic, "original_topic": topic, "messages": [],
             "revision_count": 0, "clarification_rounds": 0},
            config=self._config(thread_id))
        return _normalize(state, thread_id)

    def resume(self, thread_id: str, answer: str) -> dict:
        state = self.graph.invoke(Command(resume=answer),
                                  config=self._config(thread_id))
        return _normalize(state, thread_id)


def run_personal_task(topic: str, thread_id: str | None = None,
                      agent: PersonalAgent | None = None, **kw) -> dict:
    agent = agent or PersonalAgent(**kw)
    return agent.run(topic, thread_id=thread_id)


def resume_personal_task(thread_id: str, answer: str,
                         agent: PersonalAgent) -> dict:
    """Resume a paused (interrupted) run. Same agent/checkpointer +
    same thread_id as the run that paused — that is the checkpoint."""
    return agent.resume(thread_id, answer)
