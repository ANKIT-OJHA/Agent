"""Supervisor Agent — the gatekeeper (Ankit, 2026-12-22).

Ankit's direction: "supervisor agent ko lage ki ye aage bhejne ke
liye nahi hai to usko nahi bhejna hai — usko wahi supervisor agent
handle kare."

So the supervisor is the FIRST node and it decides:
  - greeting / capability / direct_question / injection
        -> supervisor handles it ITSELF, reply ready, NO delegation,
           no worker/research/script/judge ever runs.
  - clarify (gibberish, vague) or low-confidence classification
        -> supervisor does NOT guess and does NOT delegate; the graph
           pauses with LangGraph interrupt() and asks the user
           (see ask_user node in personal_graph / research_harness),
           then resumes on the same checkpoint/thread.
  - research_task with sufficient confidence
        -> ONLY this delegates to orchestrator-plan + workers.

Intent is judged by the LLM (classify_intent); deterministic code
only pre-checks empty/injection. Word lists are offline fallback.
"""
from __future__ import annotations

from langchain_core.messages import HumanMessage

from llm import INTENT_CONFIDENCE_MIN, ask_llm, classify_intent, user_facing_error

# Delegation bar: research only goes to workers at/above this.
DELEGATE_MIN_CONFIDENCE = INTENT_CONFIDENCE_MIN
MAX_CLARIFICATION_ROUNDS = 2

_HANDLED_TASK_TYPE = {
    "greeting": "clarification",
    "capability": "clarification",
    "injection": "clarification",
    "clarify": "clarification",
    "direct_question": "direct_answer",
}


class SupervisorAgent:
    name = "supervisor"

    def __init__(self, llm=None, max_clarification_rounds=MAX_CLARIFICATION_ROUNDS):
        self.llm = llm
        self.max_clarification_rounds = max_clarification_rounds

    def decide(self, state: dict) -> dict:
        """Classify + gate. Returns a state update with route in
        {handled, ask_user, delegate}. Never calls workers/search."""
        topic = (state.get("topic") or "").strip()
        rounds = state.get("clarification_rounds", 0)
        c = classify_intent(topic, llm=self.llm)
        intent, conf = c["intent"], c["confidence"]
        base = {
            "intent": intent,
            "intent_confidence": conf,
            "intent_source": c["source"],
            "original_topic": state.get("original_topic") or topic,
            "clarification_rounds": rounds,
        }
        decision = {"intent": intent, "confidence": conf,
                    "source": c["source"], "reason": c.get("reason", ""),
                    "low_confidence": bool(c.get("low_confidence"))}

        # --- delegate: ONLY confident research tasks go forward ---
        if intent == "research_task" and conf >= DELEGATE_MIN_CONFIDENCE \
                and not c.get("low_confidence"):
            return {**base, "route": "delegate", "delegated": True,
                    "handled_by": "workers", "task_type": "research",
                    "needs_user_input": False, "question_for_user": "",
                    "supervisor_decision": {**decision, "action": "delegate"},
                    "messages": [HumanMessage(content=(
                        f"[supervisor] research_task conf={conf} -> delegate"))]}

        # --- ask user: clarify / low confidence / weird ------------
        # Supervisor will not guess and will not delegate. Graph
        # pauses (interrupt) and resumes with the user's answer.
        if intent == "clarify" or c.get("low_confidence") \
                or intent == "research_task":  # research but weak conf
            question = c["reply"] or (
                "Samajh nahi aaya 🙏 Thoda saaf likh dijiye — aap kya "
                "karwana chahte hain?")
            if rounds < self.max_clarification_rounds:
                return {**base, "route": "ask_user", "delegated": False,
                        "handled_by": "supervisor",
                        "task_type": "clarification",
                        "draft": question, "report": question,
                        "reply": question, "sources": [], "findings": "",
                        "verdict": "clarification",
                        "needs_user_input": True,
                        "question_for_user": question,
                        "supervisor_decision": {**decision, "action": "ask_user"},
                        "messages": [HumanMessage(content=(
                            f"[supervisor] {intent} conf={conf} -> ask user, "
                            "no delegation"))]}
            # Rounds exhausted: supervisor closes it itself, still no
            # delegation on a guess.
            return self._handled(base, decision, "clarify", question,
                                 needs_user=True)

        # --- handle itself: greeting/capability/direct/injection ---
        if intent == "direct_question":
            try:
                reply = ask_llm(
                    self.llm,
                    "Answer briefly and truthfully in the user's language. "
                    "If unsure or it needs current facts, say so plainly.",
                    topic, call_type="direct")
            except Exception as exc:
                reply = user_facing_error(exc)
            return self._handled(base, decision, intent, reply)
        return self._handled(base, decision, intent, c["reply"],
                             needs_user=(intent == "clarify"))

    def _handled(self, base, decision, intent, reply, needs_user=False):
        return {**base, "route": "handled", "delegated": False,
                "handled_by": "supervisor",
                "task_type": _HANDLED_TASK_TYPE.get(intent, "clarification"),
                "goal": "Supervisor handled it directly; no delegation",
                "tasks": [], "eval_criteria": [],
                "draft": reply, "report": reply, "reply": reply,
                "sources": [], "findings": "",
                "verdict": "approved" if intent == "direct_question"
                           else "clarification",
                "needs_user_input": needs_user,
                "question_for_user": reply if needs_user else "",
                "supervisor_decision": {**decision, "action": "handle"},
                "messages": [HumanMessage(content=(
                    f"[supervisor] {intent} -> handled itself, "
                    "no delegation"))]}


def merge_clarification(original: str, answer) -> str:
    """User's clarification answer -> new topic for re-classification.

    A substantive answer replaces the vague original; a short
    affirmation ('haan', 'yes, research karo') keeps the original
    with the affirmation appended so intent can be re-judged.
    """
    ans = str(answer or "").strip()
    if not ans:
        return original
    affirmations = {"haan", "han", "yes", "ok", "okay", "theek", "thik",
                    "kar", "do", "kardo", "research", "aage", "badho"}
    words = {w.strip(".,!?").lower() for w in ans.split()}
    if words and words <= affirmations:
        return f"{original} — {ans}" if original else ans
    return ans
