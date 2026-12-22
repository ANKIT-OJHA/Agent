"""Orchestrator Agent — ONLY breaks down a DELEGATED task, assigns
workers, writes evals. The Supervisor (agents/supervisor.py) is the
gatekeeper before it: greeting/capability/direct/clarify/injection
never reach here; only confident research_task delegates.

It never does the work itself. For a personal task like "next video ke
liye topic research karo" it produces:
  - task_type: video_topic | research | general
  - tasks: ordered worker assignments
  - eval_criteria: rubric the Judge will score the final solution against
Deterministic fallback if the LLM reply is unparseable, so the pipeline
never dies on bad JSON.
"""
from __future__ import annotations
from langchain_core.messages import HumanMessage
from llm import RateLimitExhausted, ask_llm, classify_intent, user_facing_error
from agents._json import parse_json, as_str_list

VIDEO_WORDS = ("video", "youtube", "reel", "shorts", "channel", "script", "topic")

def _fallback(topic: str) -> dict:
    is_video = any(w in topic.lower() for w in VIDEO_WORDS)
    if is_video:
        return {
            "task_type": "video_topic",
            "goal": "Research trending topics across platforms, pick the best next-video topic, draft a script.",
            "tasks": [
                {"worker": "platform_research", "instruction": "Search X, YouTube, Instagram and web/news for what is trending on this theme."},
                {"worker": "topic_picker", "instruction": "Pick one specific video topic with reasons and 2 backups."},
                {"worker": "script_writer", "instruction": "Draft a hook-first script for the picked topic."},
            ],
            "eval_criteria": [
                "Topic is specific and filmable, not generic",
                "Topic choice is backed by platform/trend evidence with sources",
                "Script has a hook in the first 2 seconds and a clear payoff",
                "No unsupported factual claims; sources cited",
                "Suits the stated audience/channel",
            ],
        }
    return {
        "task_type": "research",
        "goal": "Research the topic and produce a sourced answer.",
        "tasks": [
            {"worker": "platform_research", "instruction": "Search web/news and platforms for evidence."},
            {"worker": "script_writer", "instruction": "Write a clear, cited answer/report."},
        ],
        "eval_criteria": [
            "Answer directly addresses the request",
            "Claims are supported by cited sources",
            "No invented facts or numbers",
        ],
    }

class OrchestratorAgent:
    name = "orchestrator"
    def __init__(self, llm): self.llm = llm

    def orchestrate(self, state: dict) -> dict:
        topic = state["topic"]
        # LLM intent classifier FIRST: greeting/capability/gibberish/
        # injection never become research tasks. Word lists are only
        # the offline fallback inside classify_intent.
        c = classify_intent(topic, llm=self.llm)
        if c["intent"] in ("greeting", "capability", "clarify", "injection"):
            return {"task_type": "clarification", "goal": "Reply / ask for a clear task",
                    "tasks": [], "eval_criteria": [], "draft": c["reply"],
                    "report": c["reply"], "sources": [], "findings": "",
                    "intent": c["intent"], "intent_confidence": c["confidence"],
                    "intent_source": c["source"],
                    "verdict": "clarification",
                    "needs_user_input": c["intent"] == "clarify",
                    "messages": [HumanMessage(content=f"[intent] {c['intent']} ({c['source']}) — no research")]}
        if c["intent"] == "direct_question":
            try:
                ans = ask_llm(self.llm,
                    "Answer briefly and truthfully in the user's language. "
                    "If unsure or it needs current facts, say so plainly.",
                    topic, call_type="direct")
            except Exception as exc:
                ans = user_facing_error(exc)
            return {"task_type": "direct_answer", "goal": "Direct answer",
                    "tasks": [], "eval_criteria": [], "draft": ans,
                    "report": ans, "sources": [], "findings": "",
                    "intent": c["intent"], "intent_confidence": c["confidence"],
                    "intent_source": c["source"], "verdict": "approved",
                    "needs_user_input": False,
                    "messages": [HumanMessage(content="[intent] direct_question — answered directly")]}
        return self.plan(state)

    def plan(self, state: dict) -> dict:
        """Plan a task the supervisor already delegated. No intent
        classification here — supervisor already judged it."""
        topic = state["topic"]
        raw = ask_llm(self.llm,
            "You are an orchestrator for a PERSONAL assistant (not coding). "
            "You ONLY break the user's task into worker assignments and write "
            "eval criteria; you never do the work. Workers available: "
            "platform_research (searches X/YouTube/Instagram/web/news), "
            "topic_picker (chooses best topic/option), script_writer "
            "(drafts script or final answer). Reply ONLY JSON: "
            '{"task_type":"video_topic|research|general","goal":"...",'
            '"tasks":[{"worker":"...","instruction":"..."}],'
            '"eval_criteria":["...","..."]}. 3-5 eval criteria, each checkable.',
            f"User task: {topic}", call_type="planner")
        plan = parse_json(raw)
        if not isinstance(plan, dict) or not plan.get("tasks"):
            plan = _fallback(topic)
        _known = {"platform_research", "topic_picker", "script_writer"}
        tasks = [t for t in plan.get("tasks", [])
                 if isinstance(t, dict) and t.get("worker") in _known]
        if not tasks:
            plan = _fallback(topic); tasks = plan["tasks"]
        criteria = as_str_list(plan.get("eval_criteria"), 6) or _fallback(topic)["eval_criteria"]
        return {
            "intent": state.get("intent", "research_task"),
            "intent_confidence": state.get("intent_confidence"),
            "intent_source": state.get("intent_source", ""),
            "task_type": plan.get("task_type", "general"),
            "goal": str(plan.get("goal", "")),
            "tasks": tasks,
            "eval_criteria": criteria,
            "messages": [HumanMessage(content=f"[orchestrator] {len(tasks)} tasks, {len(criteria)} evals")],
        }
