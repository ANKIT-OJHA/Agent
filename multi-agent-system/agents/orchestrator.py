"""Orchestrator Agent — breaks a DELEGATED task into worker
assignments + eval criteria. The Supervisor (agents/supervisor.py)
routes by agent description first and decides the pipeline; the
orchestrator only plans the work inside it. It never does the work
itself and never re-routes: worker names/descriptions come from the
registry, so a newly registered agent can be assigned without code
changes. Deterministic fallback from the supervisor's plan if the
LLM reply is unparseable, so the pipeline never dies on bad JSON.
"""
from __future__ import annotations
from langchain_core.messages import HumanMessage
from llm import ask_llm
from agents._json import parse_json, as_str_list
from agents.registry import default_registry


class OrchestratorAgent:
    name = "orchestrator"

    def __init__(self, llm, registry=None):
        self.llm = llm
        self.registry = registry or default_registry()

    def _fallback(self, state: dict) -> dict:
        """Plan derived from the supervisor's chosen pipeline."""
        plan = [n for n in (state.get("route_plan") or [])
                if n not in ("orchestrator", "supervisor",
                             "direct_answer")]
        if not plan:
            plan = [n for n in ("research", "script_writer", "review",
                                "judge") if n in self.registry]
        tasks = [{"worker": n,
                  "instruction": (self.registry.get(n).description
                                  if self.registry.get(n) else n)}
                 for n in plan]
        is_video = "topic_picker" in plan or "video" in plan
        return {
            "task_type": "video_topic" if is_video else "research",
            "goal": "Complete the delegated task with cited evidence.",
            "tasks": tasks,
            "eval_criteria": [
                "Result directly addresses the request",
                "Claims are supported by cited sources",
                "No invented facts or numbers",
                "Hook/payoff present when a script is produced",
            ],
        }

    def plan(self, state: dict) -> dict:
        """Plan a task the supervisor already delegated."""
        topic = state["topic"]
        workers = [c for c in self.registry.cards()
                   if c.name not in ("supervisor", "orchestrator",
                                     "direct_answer")]
        worker_desc = "\n".join(c.describe() for c in workers)
        raw = ask_llm(self.llm,
            "You are an orchestrator for a PERSONAL assistant (not "
            "coding). You ONLY break the user's task into worker "
            "assignments and write eval criteria; you never do the "
            "work. Assign only these workers, by their descriptions:\n"
            + worker_desc +
            "\nReply ONLY JSON: {\"task_type\":\"video_topic|research|"
            "general\",\"goal\":\"...\",\"tasks\":[{\"worker\":\"...\","
            "\"instruction\":\"...\"}],\"eval_criteria\":[\"...\",\"...\"]}"
            ". 3-5 eval criteria, each checkable.",
            f"User task: {topic}", call_type="planner")
        plan = parse_json(raw)
        if not isinstance(plan, dict) or not plan.get("tasks"):
            plan = self._fallback(state)
        known = {c.name for c in workers}
        tasks = [t for t in plan.get("tasks", [])
                 if isinstance(t, dict) and t.get("worker") in known]
        if not tasks:
            plan = self._fallback(state)
            tasks = plan["tasks"]
        criteria = as_str_list(plan.get("eval_criteria"), 6) \
            or self._fallback(state)["eval_criteria"]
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
