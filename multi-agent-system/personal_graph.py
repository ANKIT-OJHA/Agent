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
                    -> topic_picker -> script_writer -> REVIEW agent
                    (independent authenticity: har claim source se
                    verify, unsupported hatao) -> judge (quality;
                    review fail ko overrule nahi kar sakta)
                                          | approved + video task
                                          |   -> VIDEO agent (animated
                                          |      clips/scene pack) -> END
                                          | needs_revision -> script_writer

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
    route: str            # handled | ask_user | delegate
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
                         video_output_dir=None, checkpoint_db=None):
    if max_revisions is None:
        try:
            max_revisions = max(0, int(os.getenv("MAX_REVISIONS", 2)))
        except ValueError:
            max_revisions = 2
    shared = llm or get_llm()
    supervisor = SupervisorAgent(shared)
    orch = OrchestratorAgent(shared)
    workers = WorkerAgents(shared, search_fn=search_fn)
    review, judge = ReviewAgent(shared), JudgeAgent(shared)
    video = VideoAgent(provider=video_provider,
                       output_dir=video_output_dir)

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

    def video_node(state):
        out = video.make_video(state)
        pack = out.get("video") or {}
        out = {**out, "pending_action": "", "last_action": "video"}
        if str(state.get("route", "")).startswith("followup") or \
                state.get("pending_action") == "video":
            # Follow-up turn: reply video ke baare mein, script dobara
            # nahi (script state mein stored hai, UI context dikhata hai).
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
            out.update({"reply": reply, "report": reply})
        return out

    def route_after_judge(state):
        if state.get("verdict") == "approved":
            # Video sirf review-approved script se, aur sirf video
            # task / explicit request par. Provider na ho to video
            # agent scene pack + 'generation pending' deta hai.
            if state.get("make_video") or state.get("pending_action") == "video" \
                    or state.get("task_type") == "video_topic":
                return "video"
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
            if name == "review":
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
    b.add_node("review", checked("review", review.review, ["review"]))
    b.add_node("video", checked("video", video_node, ["video"]))
    b.add_node("judge", checked("judge", judge.judge, ["judgement", "verdict"]))
    b.add_edge(START, "supervisor")
    b.add_conditional_edges(
        "supervisor",
        lambda st: {"delegate": "orchestrator",
                    "ask_user": "ask_user",
                    # Follow-ups: stored script, no new research.
                    "followup_video": "video",
                    "followup_review": "review",
                    "followup_rewrite": "script_writer",
                    }.get(st.get("route"), END),
        {"orchestrator": "orchestrator", "ask_user": "ask_user",
         "video": "video", "review": "review",
         "script_writer": "script_writer", END: END})
    b.add_edge("ask_user", "supervisor")   # re-judge clarified topic
    b.add_edge("orchestrator", "platform_research")
    b.add_edge("platform_research", "topic_picker")
    b.add_edge("topic_picker", "script_writer")
    b.add_edge("script_writer", "review")
    b.add_edge("review", "judge")
    b.add_conditional_edges("judge", route_after_judge,
                            {"script_writer": "script_writer",
                             "video": "video", END: END})
    b.add_edge("video", END)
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
                 video_output_dir=None, checkpoint_db=None):
        self.graph = build_personal_graph(
            llm=llm, search_fn=search_fn, max_revisions=max_revisions,
            checkpointer=checkpointer, video_provider=video_provider,
            video_output_dir=video_output_dir,
            checkpoint_db=checkpoint_db)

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
             "clarification_rounds": 0,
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
