"""Orchestrator Agent — ONLY breaks down the task, assigns workers, writes evals.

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
from llm import ask_llm, unclear_input_reply, small_talk_reply, security_reply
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
        # Guard FIRST: gibberish/greeting never becomes research tasks.
        guard = security_reply(topic) or small_talk_reply(topic) or unclear_input_reply(topic)
        if guard:
            return {"task_type": "clarification", "goal": "Ask for a clear task",
                    "tasks": [], "eval_criteria": [], "draft": guard,
                    "report": guard, "sources": [], "findings": "",
                    "verdict": "clarification", "needs_user_input": True,
                    "messages": [HumanMessage(content="[orchestrator] unclear/greeting input — clarification, no research")]}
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
            f"User task: {topic}")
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
            "task_type": plan.get("task_type", "general"),
            "goal": str(plan.get("goal", "")),
            "tasks": tasks,
            "eval_criteria": criteria,
            "messages": [HumanMessage(content=f"[orchestrator] {len(tasks)} tasks, {len(criteria)} evals")],
        }
