"""Personal multi-agent graph (Ankit's design, 2026-12-22).

Supervisor is the GATEKEEPER and routes BY AGENT DESCRIPTION
(Ankit: "agents me description hote hai, jab kuch bhi pucha jayega
to wo agent ke description pe route hoga"): its system prompt lists
every registered agent (agents/registry.py) with description/
capabilities/inputs/outputs/requirements, and the LLM returns a
PLAN — the ordered agents whose descriptions match the request.
No hardcoded intent categories.

    START -> supervisor (reads registry descriptions, returns plan)
              |- plan=[supervisor]/[direct_answer]
              |     -> supervisor handles ITSELF -> END (no workers)
              |- unclear/gibberish -> ask_user: LangGraph interrupt()
              |     pauses, asks once, resume -> supervisor re-routes
              '- delegate -> dispatch executes plan_queue in order:
                    each agent node -> dispatch -> next agent ... END
                    (judge needs_revision re-queues script_writer ->
                     review -> judge before any video; video only
                     after review approval)

Checkpointing: graph compiles with a checkpointer keyed by
thread_id. SAME thread_id every turn = conversation memory (topic,
sources, script, review, video persist in state). Pass
checkpoint_db="agent_state.sqlite" (app.py does) for sqlite
persistence across restarts; default in-memory for tests/CLI.
Follow-ups ('is script ka video banao') route from supervisor
straight to video/review using the stored script — no new
research/script (Ankit state defect, 2026-12-22).
"""
from __future__ import annotations

import os
import uuid
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from agents.judge import JudgeAgent
from agents.registry import default_registry
from agents.orchestrator import OrchestratorAgent
from agents.supervisor import (SupervisorAgent, artifact_view,
                               merge_clarification)
from checkpoint_store import default_checkpointer
from agents.review_agent import ReviewAgent
from agents.video_agent import VideoAgent
from agents.workers import WorkerAgents
from llm import get_llm
from tools.search import search_web


class AgentState(TypedDict, total=False):
    topic: str; original_topic: str; user_clarification: str
    clarification_rounds: int
    last_clarify_topic: str; resumed_clarification: bool
    route: str            # handled | ask_user | delegate
    route_plan: list      # agents supervisor chose, in order
    plan_queue: list      # agents still to execute
    pending_agents: list  # agents waiting for prior work to exist
    current_agent: str
    handled_by: str       # supervisor | workers
    delegated: bool
    supervisor_decision: dict
    question_for_user: str; reply: str
    task_type: str; goal: str; tasks: list; eval_criteria: list
    sources: list; sources_dropped: int; findings: str; search_query: str
    picked_topic: str; topic_why: str; backup_topics: list
    draft: str; report: str
    # Canonical stored artifact (survives handled/clarify turns):
    script: str; artifact_topic: str; pending_action: str
    last_action: str; turn_count: int
    review: dict; claims: list; review_feedback: str
    video: dict; make_video: bool; voiceover_audio: str
    verification: dict; credibility: dict; judgement: dict
    verdict: str; judge_feedback: str; revision_count: int
    needs_user_input: bool
    intent: str; intent_confidence: float; intent_source: str
    messages: Annotated[list, add_messages]


def build_personal_graph(llm=None, search_fn=search_web, max_revisions=None,
                         checkpointer=None, video_provider=None,
                         video_output_dir=None, checkpoint_db=None,
                         registry=None):
    if max_revisions is None:
        try:
            max_revisions = max(0, int(os.getenv("MAX_REVISIONS", 2)))
        except ValueError:
            max_revisions = 2
    shared = llm or get_llm()
    registry = registry or default_registry()
    orch = OrchestratorAgent(shared, registry=registry)
    workers = WorkerAgents(shared, search_fn=search_fn)
    review, judge = ReviewAgent(shared), JudgeAgent(shared)
    video = VideoAgent(provider=video_provider,
                       output_dir=video_output_dir)
    # Registry = routing surface. Bind handlers, then supervisor
    # reads the same descriptions. Extra registered agents with a
    # handler become graph nodes automatically (no code change).
    registry.bind("orchestrator", orch.plan)
    registry.bind("research", workers.platform_research)
    if "topic_picker" in registry:
        registry.bind("topic_picker", workers.topic_picker)
    registry.bind("script_writer", workers.script_writer)
    registry.bind("review", review.review)
    registry.bind("judge", judge.judge)
    supervisor = SupervisorAgent(shared, registry=registry)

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
                # rounds already counted by supervisor when asking
                "clarification_rounds": state.get("clarification_rounds", 0),
                "needs_user_input": False, "question_for_user": "",
                "resumed_clarification": True,
                "messages": [HumanMessage(
                    content=f"[ask_user] user clarified -> {topic[:120]}")]}

    def video_node(state):
        out = video.make_video(state)
        pack = out.get("video") or {}
        out = {**out, "pending_action": "", "pending_agents": [],
               "last_action": "video"}
        if pack.get("video_path"):
            reply = "🎬 Usi script ka animated video ready hai!"
        elif pack.get("scenes"):
            reply = (f"🎬 Usi script se video ka scene pack ready hai "
                     f"({len(pack['scenes'])} scenes, "
                     f"{pack.get('total_duration_s')}s). "
                     f"{pack.get('status_reason', '')}")
        else:
            reply = ("🎬 Video nahi ban paya: "
                     + pack.get("status_reason", "script review-"
                                "approved nahi hai."))
        out.update({"reply": reply})
        # Follow-up turn: reply video ke baare mein hai, script
        # dobara nahi (stored hai, UI context dikhata hai). New
        # pipeline: report script hi rahe, reply video note.
        if str(state.get("task_type", "")).startswith("followup"):
            out["report"] = reply
        return out

    registry.bind("video", video_node)

    def checked(name, fn, required):
        """Validate each agent handoff: required keys present and sane
        types, otherwise convert to a safe needs-user-input state
        instead of letting garbage flow to the next agent."""
        def node(state):
            out = fn(state) or {}
            merged = {**state, **out}
            problems = [k for k in required if merged.get(k) in (None, "")]
            if name == "research" and not isinstance(merged.get("sources"), list):
                problems.append("sources:not-a-list")
            if name == "review":
                sc = (merged.get("credibility") or {}).get("score")
                if not isinstance(sc, (int, float)) or not 0 <= sc <= 10:
                    problems.append("credibility.score:out-of-range")
            if problems:
                out = {**out, "needs_user_input": True,
                       "verdict": out.get("verdict") or "needs_revision",
                       "messages": out.get("messages", []) + [
                           HumanMessage(content=f"[handoff-check] {name} output invalid: {problems}")]}
            if name == "judge":
                # Revision loop inside the plan queue: needs_revision
                # re-queues writer->review->judge BEFORE any video;
                # not approved removes video (gate); abstained stops.
                queue = list(state.get("plan_queue") or [])
                verdict = out.get("verdict") or merged.get("verdict")
                if verdict == "needs_revision" and \
                        merged.get("revision_count", 0) <= max_revisions \
                        and merged.get("sources"):
                    cycle = [n for n in ("script_writer", "review",
                                         "judge") if n in registry]
                    out["plan_queue"] = cycle + queue
                elif verdict != "approved":
                    out["plan_queue"] = [n for n in queue
                                         if n != "video"]
            return out
        return node

    REQUIRED = {"orchestrator": ["task_type"], "research": ["findings"],
                "script_writer": ["draft"], "review": ["review"],
                "video": ["video"], "judge": ["judgement", "verdict"]}

    def dispatch(state):
        """Pop the next agent from the supervisor's plan queue."""
        queue = list(state.get("plan_queue") or [])
        if not queue:
            return {"current_agent": "", "plan_queue": []}
        return {"current_agent": queue[0], "plan_queue": queue[1:]}

    b = StateGraph(AgentState)
    b.add_node("supervisor", supervisor.decide)
    b.add_node("ask_user", ask_user)
    b.add_node("dispatch", dispatch)
    executable = []
    for card in registry.cards():
        if card.handler is None or card.name in (
                "supervisor", "direct_answer"):
            continue
        b.add_node(card.name, checked(card.name, card.handler,
                                      REQUIRED.get(card.name, [])))
        executable.append(card.name)
    b.add_edge(START, "supervisor")
    b.add_conditional_edges(
        "supervisor",
        lambda st: {"delegate": "dispatch",
                    "ask_user": "ask_user"}.get(st.get("route"), END),
        {"dispatch": "dispatch", "ask_user": "ask_user", END: END})
    b.add_edge("ask_user", "supervisor")   # re-route clarified topic
    b.add_conditional_edges(
        "dispatch",
        lambda st: st.get("current_agent") or END,
        {**{n: n for n in executable}, END: END})
    for name in executable:
        b.add_edge(name, "dispatch")
    return b.compile(checkpointer=checkpointer
                     or default_checkpointer(checkpoint_db))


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
            "delegated": False,
            # script/sources/review stored artifact untouched.
            "reply": question,
        })
    else:
        state["interrupted"] = False
    state["artifact"] = artifact_view(state)
    return state


class PersonalAgent:
    """Holds graph + checkpointer so interrupt/resume works across
    calls on the same thread_id (Streamlit session, CLI, tests)."""

    def __init__(self, llm=None, search_fn=search_web, max_revisions=None,
                 checkpointer=None, video_provider=None,
                 video_output_dir=None, checkpoint_db=None,
                 registry=None):
        self.registry = registry
        self.graph = build_personal_graph(
            llm=llm, search_fn=search_fn, max_revisions=max_revisions,
            checkpointer=checkpointer, video_provider=video_provider,
            video_output_dir=video_output_dir,
            checkpoint_db=checkpoint_db, registry=registry)

    def _config(self, thread_id):
        return {"configurable": {"thread_id": thread_id},
                "recursion_limit": 60}

    def run(self, topic: str, thread_id: str | None = None,
            make_video: bool = False, voiceover_audio: str | None = None) -> dict:
        thread_id = thread_id or uuid.uuid4().hex
        # Only THIS turn's inputs. Stored artifact (script/sources/
        # review/video) comes from the checkpoint for thread_id and
        # is NOT reset here — supervisor clears it only on a new
        # research topic. Same thread_id every turn = memory.
        state = self.graph.invoke(
            {"topic": topic, "original_topic": topic,
             "messages": [HumanMessage(content=topic)],
             "resumed_clarification": False,
             "make_video": make_video,
             "voiceover_audio": voiceover_audio or ""},
            config=self._config(thread_id))
        return _normalize(state, thread_id)

    def get_artifact(self, thread_id: str) -> dict:
        """Stored artifact for a thread ({} if none) — UI context."""
        try:
            snap = self.graph.get_state(self._config(thread_id))
            return artifact_view(snap.values or {})
        except Exception:
            return {}

    def reset_thread(self, thread_id: str) -> None:
        """Forget a thread's checkpoint (chat saaf karne par)."""
        saver = getattr(self.graph, "checkpointer", None)
        if saver is not None and hasattr(saver, "delete_thread"):
            saver.delete_thread(thread_id)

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
