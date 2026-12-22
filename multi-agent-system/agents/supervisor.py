"""Supervisor Agent — gatekeeper routing BY AGENT DESCRIPTION.

Ankit (2026-12-22): "agents me description hote hai, jab kuch bhi
pucha jayega to wo agent ke description pe route hoga, jaise tumhara
system prompt hai — agents, tools aur different description diya gaya
hai tumhe, same usi tarah ka." And earlier: "supervisor agent ko lage
ki ye aage bhejne ke liye nahi hai to usko nahi bhejna hai — usko wahi
supervisor agent handle kare."

So there are NO hardcoded intent categories. The supervisor LLM
receives the agent registry (agents/registry.py: every agent's name,
description, capabilities, inputs/outputs, requirements — generated
into its system prompt like a tools list) plus a summary of the
conversation state, and returns a PLAN: an ordered list of agents
whose descriptions match the request. This module validates and
gates that plan deterministically:

  - plan == [supervisor] / [direct_answer]
        -> supervisor handles it ITSELF, no worker ever runs.
           Capability answers are generated from the registry
           descriptions, never invented by the model.
  - action=ask (gibberish / no discernible subject)
        -> graph pauses with LangGraph interrupt(), asks ONCE
           (specific, understood-reflecting), then proceeds with
           the best interpretation — never a clarify loop.
  - otherwise -> delegate the plan to the graph dispatcher, which
    executes exactly those agents in order. New subject clears old
    artifacts; a plan using prior work reuses the stored
    script/sources/review and NEVER regenerates them.
  - gates from the cards: an agent whose required state neither
    exists nor is produced earlier in the plan cannot run — if the
    missing piece is prior work that does not exist yet, supervisor
    asks for a subject and remembers the pending agents; video
    additionally requires a review-approved script, so review+judge
    are inserted before it when approval is not already stored.
    A revised script is always re-reviewed + re-judged.

State/memory: canonical artifact lives in state["script"] (+
sources/review/claims/video/artifact_topic) keyed by thread_id in
the checkpointer. Handled/ask turns never clear it.
"""
from __future__ import annotations

from langchain_core.messages import HumanMessage

from agents.registry import default_registry
from llm import (ROUTE_CONFIDENCE_MIN, ask_llm, derive_intent_label,
                 has_plausible_topic, route_request, user_facing_error)

DELEGATE_MIN_CONFIDENCE = ROUTE_CONFIDENCE_MIN
# Clarify AT MOST ONCE: after one specific question, a restated/
# plausible request proceeds with the best interpretation.
MAX_CLARIFICATION_ROUNDS = 1


def stored_script(state: dict) -> str:
    """Canonical stored script; draft is only a fallback for states
    created before the script field existed (and only when a review
    or sources prove it is a real draft, not a chat reply)."""
    script = (state.get("script") or "").strip()
    if script:
        return script
    if state.get("review") or state.get("sources"):
        return (state.get("draft") or "").strip()
    return ""


def context_summary(state: dict) -> str:
    """Conversation-state summary for the routing LLM: what prior
    work exists, so it can tell 'operate on existing work' (reuse)
    from 'new subject' (fresh pipeline). No raw topic text."""
    script = stored_script(state)
    if not script:
        return ("Prior work: none yet in this conversation. Agents "
                "requiring a stored script/sources cannot run until "
                "a pipeline produces them.")
    title = (state.get("picked_topic") or
             script.splitlines()[0].strip(" #*-"))[:90]
    review = (state.get("review") or {}).get("verdict", "not reviewed")
    video = (state.get("video") or {}).get("status", "not made")
    return (f"Prior work: a script exists in this conversation "
            f"(title/first line: {title!r}); review verdict: {review}; "
            f"video status: {video}; "
            f"sources stored: {len(state.get('sources') or [])}.")


def artifact_view(state: dict) -> dict:
    """Clean current-artifact context for UI/reporting."""
    script = stored_script(state or {})
    if not script:
        return {}
    title = (state.get("picked_topic") or
             script.splitlines()[0].strip(" #*-"))[:90]
    return {
        "title": title,
        "topic": (state.get("artifact_topic")
                  or state.get("picked_topic") or ""),
        "script": script,
        "sources": len(state.get("sources") or []),
        "review_verdict": (state.get("review") or {}).get("verdict", ""),
        "video_status": (state.get("video") or {}).get("status", ""),
        "last_action": state.get("last_action", ""),
    }


def _topic_overlap(a: str, b: str) -> bool:
    """Same request restated? >=2 shared content words, typos and all."""
    import re as _re
    wa = {w for w in _re.findall(r"[a-z0-9]+", (a or "").lower())
          if len(w) >= 3}
    wb = {w for w in _re.findall(r"[a-z0-9]+", (b or "").lower())
          if len(w) >= 3}
    return len(wa & wb) >= 2


class SupervisorAgent:
    name = "supervisor"

    def __init__(self, llm=None, registry=None,
                 max_clarification_rounds=MAX_CLARIFICATION_ROUNDS):
        self.llm = llm
        self.registry = registry or default_registry()
        self.max_clarification_rounds = max_clarification_rounds

    def decide(self, state: dict) -> dict:
        """Route by description + gate. Returns state update with
        route in {handled, ask_user, delegate} and route_plan = the
        ordered agent names the graph dispatcher must execute.
        Never calls workers itself (except direct_answer, which the
        supervisor fulfils)."""
        topic = (state.get("topic") or "").strip()
        plan = route_request(topic, self.registry, llm=self.llm,
                             context=context_summary(state))
        agents = plan["agents"]
        rounds = state.get("clarification_rounds", 0)
        same_request = bool(state.get("resumed_clarification")) or \
            _topic_overlap(topic, state.get("last_clarify_topic", ""))
        if not same_request:
            rounds = 0
        base = {
            "intent": derive_intent_label(plan),
            "intent_confidence": plan["confidence"],
            "intent_source": plan["source"],
            "route_plan": agents,
            "original_topic": state.get("original_topic") or topic,
            "clarification_rounds": rounds,
            "resumed_clarification": False,
            "turn_count": state.get("turn_count", 0) + 1,
        }
        decision = {"agents": agents, "action": plan["action"],
                    "confidence": plan["confidence"],
                    "source": plan["source"],
                    "reason": plan.get("reason", ""),
                    "understood": plan.get("understood", ""),
                    "uses_prior_work": bool(plan.get("uses_prior_work")),
                    "account_creation": bool(plan.get("account_creation")),
                    "intent": base["intent"]}

        if plan["action"] == "delegate" and agents in (
                ["supervisor"], ["direct_answer"]):
            return self._handled(state, base, decision, plan, topic)

        if plan["action"] == "ask":
            if rounds >= self.max_clarification_rounds and \
                    has_plausible_topic(topic):
                merged = topic
                original = state.get("last_clarify_topic", "")
                if original and not _topic_overlap(topic, original):
                    merged = f"{original} — {topic}"
                best = agents or [n for n in (
                    "orchestrator", "research", "script_writer",
                    "review", "judge") if n in self.registry]
                plan = {**plan, "action": "delegate", "agents": best,
                        "uses_prior_work": False}
                base = {**base, "route_plan": best,
                        "intent": derive_intent_label(plan)}
                decision = {**decision, "agents": best,
                            "action": "delegate",
                            "intent": base["intent"],
                            "action_note": "clarify-once exhausted; "
                                           "best interpretation"}
                return self._delegate(state, base, decision, plan,
                                      merged)
            question = plan.get("reply") or (
                f"Aapne likha: \"{topic[:90]}\" 🙏 Is par aage "
                "badhun, ya kuch aur chahiye?")
            if stored_script(state):
                question += (" Ya isi script par kuch karwana hai — "
                             "video, review, ya badlav?")
            if rounds < self.max_clarification_rounds:
                return {**base, "route": "ask_user", "delegated": False,
                        "handled_by": "supervisor",
                        "task_type": "clarification",
                        "draft": question, "report": question,
                        "reply": question,
                        "clarification_rounds": rounds + 1,
                        "last_clarify_topic": topic,
                        "verdict": "clarification",
                        "needs_user_input": True,
                        "question_for_user": question,
                        "supervisor_decision": decision,
                        "messages": [HumanMessage(content=(
                            "[supervisor] no matching agent / unclear "
                            f"-> ask user once (plan={agents})"))]}
            out = self._handled_reply(base, decision, question,
                                      needs_user=True)
            out["last_clarify_topic"] = topic
            return out

        return self._delegate(state, base, decision, plan, topic)

    def _handled(self, state, base, decision, plan, topic):
        agents = plan["agents"]
        if plan.get("asks_capabilities"):
            reply = self.registry.capability_reply()
        elif plan.get("show_existing_work"):
            reply = stored_script(state) or (
                "Abhi is conversation mein koi script bani hi nahi "
                "hai 🙏 Pehle topic bata dijiye, main bana dunga.")
        elif agents == ["direct_answer"]:
            try:
                reply = ask_llm(
                    self.llm,
                    "Answer briefly and truthfully in the user's "
                    "language. If unsure or it needs current facts, "
                    "say so plainly.",
                    topic, call_type="direct")
            except Exception as exc:
                reply = user_facing_error(exc)
        else:
            reply = plan.get("reply") or (
                "Namaste! 🙏 Main theek hoon, aap kaise hain? Koi "
                "topic ya sawaal dijiye — main research karke "
                "sources ke saath report bana dunga.")
        return self._handled_reply(
            base, decision, reply,
            task_type="direct_answer" if agents == ["direct_answer"]
            or plan.get("show_existing_work") else "clarification",
            verdict="approved" if agents == ["direct_answer"]
            else "clarification")

    def _handled_reply(self, base, decision, reply, needs_user=False,
                       task_type="clarification",
                       verdict="clarification"):
        return {**base, "route": "handled", "delegated": False,
                "handled_by": "supervisor", "task_type": task_type,
                "goal": "Supervisor handled it directly; no delegation",
                "tasks": [], "eval_criteria": [],
                "draft": reply, "report": reply, "reply": reply,
                "verdict": verdict,
                "needs_user_input": needs_user,
                "question_for_user": reply if needs_user else "",
                "supervisor_decision": decision,
                "messages": [HumanMessage(content=(
                    f"[supervisor] plan={decision.get('agents')} -> "
                    "handled itself, no delegation"))]}

    def _delegate(self, state, base, decision, plan, topic):
        # Only agents with a bound handler can execute; a card
        # registered without one is description-only and dropped
        # rather than crashing the graph.
        if any(c.handler is not None for c in self.registry.cards()):
            agents = [n for n in plan["agents"]
                      if n in ("supervisor", "direct_answer")
                      or (self.registry.get(n) is not None
                          and self.registry.get(n).handler is not None)]
            if not agents:
                agents = [n for n in ("orchestrator", "research",
                                      "script_writer", "review",
                                      "judge")
                          if n in self.registry
                          and self.registry.get(n).handler is not None]
        else:
            agents = list(plan["agents"])
        script = stored_script(state)
        uses_prior = bool(plan.get("uses_prior_work"))

        # Gate 1: required prior work neither stored nor produced
        # earlier in this plan -> ask for a subject, remember pending.
        available = set()
        if script:
            available.add("script")
        if state.get("sources"):
            available.add("sources")
        if state.get("review"):
            available.add("review")
        missing_prior, produced = [], set()
        for name in agents:
            card = self.registry.get(name)
            if card is None:
                continue
            for req in card.requires:
                if req not in available and req not in produced:
                    missing_prior.append((name, req))
            produced.update(card.produces)
        if missing_prior and not script and "research" not in agents:
            pending = [n for n in agents if n not in (
                "supervisor", "direct_answer")]
            question = (
                "Abhi is conversation mein koi script bani hi nahi "
                "hai 🙏 Pehle topic bata dijiye — main research "
                "karke script banaunga, review karunga, phir aapka "
                "kaam kar dunga.")
            return {**base, "route": "ask_user", "delegated": False,
                    "handled_by": "supervisor",
                    "task_type": "clarification",
                    "draft": question, "report": question,
                    "reply": question, "verdict": "clarification",
                    "needs_user_input": True,
                    "question_for_user": question,
                    "pending_agents": pending,
                    "pending_action": pending[-1] if pending else "",
                    "supervisor_decision": {
                        **decision, "action": "ask_no_prior_work",
                        "missing": missing_prior},
                    "messages": [HumanMessage(content=(
                        f"[supervisor] plan={agents} needs prior "
                        f"work {missing_prior}, none stored -> ask "
                        "for topic, pending remembered"))]}

        # Gate 2: video only from a review-approved script.
        if "video" in agents:
            approved = (state.get("review") or {}).get(
                "verdict") == "approved" and uses_prior
            before = agents[:agents.index("video")]
            if not approved and "review" not in before:
                insert = [n for n in ("review", "judge")
                          if n in self.registry and n not in agents]
                i = agents.index("video")
                agents = agents[:i] + insert + agents[i:]

        # Gate 3: new/revised script always re-reviewed + re-judged.
        if "script_writer" in agents and "review" in self.registry \
                and "review" not in agents:
            i = agents.index("script_writer") + 1
            insert = [n for n in ("review", "judge")
                      if n in self.registry and n not in agents]
            agents = agents[:i] + insert + agents[i:]

        # Pending agents from an earlier ask complete after this plan.
        pending_agents = [n for n in (state.get("pending_agents")
                                      or []) if n in self.registry
                          and n not in agents]
        if pending_agents and not uses_prior:
            agents = agents + pending_agents
            if "video" in agents and "review" not in agents:
                i = agents.index("video")
                agents = agents[:i] + [n for n in ("review", "judge")
                                       if n in self.registry] \
                    + agents[i:]

        # Explicit make_video flag (UI/CLI) appends video agent.
        if state.get("make_video") and "video" in self.registry \
                and "video" not in agents:
            if "review" not in agents and \
                    (state.get("review") or {}).get("verdict") != "approved":
                agents += [n for n in ("review", "judge")
                           if n in self.registry and n not in agents]
            agents.append("video")

        worker_topic = topic
        if plan.get("account_creation"):
            worker_topic = (
                topic + "\n[Capability note: user ne kisi external "
                "platform par account/presence create karne ko kaha "
                "hai. Account khud create ya wahan upload tum nahi "
                "kar sakte — ye ek line mein saaf batao, aur uske "
                "liye setup plan, naam/content ideas aur pehla "
                "draft/plan do.]")

        common = {**base, "route": "delegate", "delegated": True,
                  "handled_by": "workers", "route_plan": agents,
                  "plan_queue": list(agents),
                  "topic": worker_topic,
                  "needs_user_input": False, "question_for_user": "",
                  "last_clarify_topic": "",
                  "pending_agents": [],
                  "pending_action": "",
                  "make_video": "video" in agents,
                  "supervisor_decision": {**decision,
                                          "agents": agents}}
        if uses_prior and script:
            rewrite = "script_writer" in agents
            return {**common,
                    "task_type": "followup_" + agents[0],
                    "draft": script, "report": script,
                    "revision_count": 0, "verdict": "",
                    "last_action": agents[0],
                    "judge_feedback": (
                        f"User ne purani script mein ye badlav manga "
                        f"hai: {topic}. Wahi script revise karo, facts "
                        f"aur citations sources se hi rakho, naya "
                        f"topic mat banao." if rewrite else
                        state.get("judge_feedback", "")),
                    "messages": [HumanMessage(content=(
                        f"[supervisor] plan={agents} on stored "
                        "script, no new research/script unless "
                        "explicitly requested"))]}
        return {**common, "task_type": "research",
                "last_action": agents[-1] if agents else "",
                "artifact_topic": topic, "script": "", "draft": "",
                "report": "", "sources": [], "sources_dropped": 0,
                "findings": "", "picked_topic": "", "topic_why": "",
                "backup_topics": [], "review": {}, "claims": [],
                "review_feedback": "", "video": {},
                "verification": {}, "credibility": {},
                "judgement": {}, "verdict": "", "judge_feedback": "",
                "revision_count": 0,
                "messages": [HumanMessage(content=(
                    f"[supervisor] plan={agents} new subject, old "
                    "artifacts cleared"))]}


def merge_clarification(original: str, answer) -> str:
    """User's clarification answer -> new topic for re-routing."""
    ans = str(answer or "").strip()
    if not ans:
        return original
    affirmations = {"haan", "han", "yes", "ok", "okay", "theek",
                    "thik", "kar", "do", "kardo", "research", "aage",
                    "badho"}
    words = {w.strip(".,!?").lower() for w in ans.split()}
    if words and words <= affirmations:
        return f"{original} — {ans}" if original else ans
    if original and _topic_overlap(original, ans):
        return f"{original} — {ans}"
    return ans
