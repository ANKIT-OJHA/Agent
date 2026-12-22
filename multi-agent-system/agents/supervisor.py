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
  - research_task with sufficient confidence (a NEW topic)
        -> delegates to orchestrator-plan + workers; old artifacts
           are cleared so a new topic never mixes with the old one.
  - followup_video / followup_review / followup_rewrite /
    followup_show (referencing work already done in this thread)
        -> routes to video/review/script-writer using the STORED
           script/sources/review from checkpoint state. NEVER new
           research, NEVER a regenerated script unless the user
           explicitly asked for a rewrite. No stored script -> ask
           for a topic first (pending_action remembers the video/
           review request so it completes after the script exists).

State/memory rule (Ankit defect 2026-12-22: elephant script ke baad
'iss script ka use krke vedio bano animetated' par system ne nayi
research karke Goa travel script invent kar diya): the canonical
artifact lives in state["script"] (+ sources/review/claims/video/
artifact_topic) keyed by thread_id in the checkpointer. Handled/
clarify turns update only the current reply — they must NEVER clear
script/sources/review/video.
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
    "followup_show": "direct_answer",
}

FOLLOWUP_INTENTS = ("followup_video", "followup_review",
                    "followup_rewrite", "followup_show")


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
    """Short prior-work summary for the intent classifier. No raw
    topic text (it can mislead routing); title/review/video only."""
    script = stored_script(state)
    if not script:
        return "Prior work: none yet in this conversation."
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


class SupervisorAgent:
    name = "supervisor"

    def __init__(self, llm=None, max_clarification_rounds=MAX_CLARIFICATION_ROUNDS):
        self.llm = llm
        self.max_clarification_rounds = max_clarification_rounds

    def decide(self, state: dict) -> dict:
        """Classify + gate. Returns a state update with route in
        {handled, ask_user, delegate, followup_video,
        followup_review, followup_rewrite}. Never calls workers."""
        topic = (state.get("topic") or "").strip()
        rounds = state.get("clarification_rounds", 0)
        c = classify_intent(topic, llm=self.llm,
                            context=context_summary(state))
        intent, conf = c["intent"], c["confidence"]
        base = {
            "intent": intent,
            "intent_confidence": conf,
            "intent_source": c["source"],
            "original_topic": state.get("original_topic") or topic,
            "clarification_rounds": rounds,
            "turn_count": state.get("turn_count", 0) + 1,
        }
        decision = {"intent": intent, "confidence": conf,
                    "source": c["source"], "reason": c.get("reason", ""),
                    "low_confidence": bool(c.get("low_confidence"))}
        confident = conf >= DELEGATE_MIN_CONFIDENCE \
            and not c.get("low_confidence")

        # --- follow-ups: stored artifact, no new research ----------
        if intent in FOLLOWUP_INTENTS and confident:
            return self._followup(state, base, decision, intent, topic)

        # --- delegate: ONLY confident NEW research tasks -----------
        if intent == "research_task" and confident:
            pending = state.get("pending_action", "")
            return {**base, "route": "delegate", "delegated": True,
                    "handled_by": "workers", "task_type": "research",
                    "needs_user_input": False, "question_for_user": "",
                    "last_action": "research",
                    # New topic resets artifacts — old script/sources/
                    # review/video must never leak into the new task.
                    "artifact_topic": topic, "script": "", "draft": "",
                    "report": "", "sources": [], "sources_dropped": 0,
                    "findings": "", "picked_topic": "", "topic_why": "",
                    "backup_topics": [], "review": {}, "claims": [],
                    "review_feedback": "", "video": {},
                    "verification": {}, "credibility": {},
                    "judgement": {}, "verdict": "", "judge_feedback": "",
                    "revision_count": 0,
                    # A remembered 'video banao' from before any script
                    # existed completes once this script is approved.
                    "pending_action": pending,
                    "make_video": bool(state.get("make_video")
                                       or pending == "video"),
                    "supervisor_decision": {**decision, "action": "delegate"},
                    "messages": [HumanMessage(content=(
                        f"[supervisor] research_task conf={conf} -> delegate "
                        "(new topic, old artifacts cleared)"))]}

        # --- ask user: clarify / low confidence / weird ------------
        if intent == "clarify" or c.get("low_confidence") \
                or intent in ("research_task",) + FOLLOWUP_INTENTS:
            question = c["reply"] or (
                "Samajh nahi aaya 🙏 Thoda saaf likh dijiye — aap kya "
                "karwana chahte hain?")
            if stored_script(state):
                question = (
                    "Samajh nahi aaya 🙏 Kya aap isi script par kuch "
                    "karwana chahte hain — video, review, ya badlav? "
                    "Ya koi naya topic hai to woh likh dijiye.")
            if rounds < self.max_clarification_rounds:
                return {**base, "route": "ask_user", "delegated": False,
                        "handled_by": "supervisor",
                        "task_type": "clarification",
                        "draft": question, "report": question,
                        "reply": question,
                        # NOTE: script/sources/review/video NOT cleared.
                        "verdict": "clarification",
                        "needs_user_input": True,
                        "question_for_user": question,
                        "supervisor_decision": {**decision, "action": "ask_user"},
                        "messages": [HumanMessage(content=(
                            f"[supervisor] {intent} conf={conf} -> ask user, "
                            "no delegation"))]}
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

    # ---------------------------------------------------------- followup
    def _followup(self, state, base, decision, intent, topic):
        script = stored_script(state)
        action = intent.replace("followup_", "")
        if not script:
            # Nothing stored yet: ask for a topic, remember the ask.
            question = (
                "Abhi is conversation mein koi script bani hi nahi hai 🙏 "
                "Pehle topic bata dijiye — main research karke script "
                "banaunga, review karunga, phir "
                + ("usi script ka animated video bana dunga."
                   if action == "video" else
                   "aapka kaam kar dunga."))
            return {**base, "route": "ask_user", "delegated": False,
                    "handled_by": "supervisor",
                    "task_type": "clarification",
                    "draft": question, "report": question,
                    "reply": question, "verdict": "clarification",
                    "needs_user_input": True,
                    "question_for_user": question,
                    "pending_action": action if action in
                    ("video", "review") else "",
                    "supervisor_decision": {**decision,
                                            "action": "ask_no_script"},
                    "messages": [HumanMessage(content=(
                        f"[supervisor] {intent} but no stored script "
                        "-> ask for topic"))]}
        if intent == "followup_show":
            return self._handled(base, decision, intent, script)
        common = {**base, "delegated": True, "handled_by": "workers",
                  "needs_user_input": False, "question_for_user": "",
                  "draft": script, "report": script,
                  "revision_count": 0, "verdict": "",
                  "last_action": action,
                  "supervisor_decision": {**decision,
                                          "action": intent}}
        if intent == "followup_video":
            approved = (state.get("review") or {}).get(
                "verdict") == "approved"
            if approved:
                route, pending = "followup_video", ""
            else:
                # Video sirf review-approved script se: pehle review,
                # judge approve kare to seedha video (pending_action).
                route, pending = "followup_review", "video"
            return {**common, "route": route, "task_type": "followup_video",
                    "make_video": True, "pending_action": pending,
                    "messages": [HumanMessage(content=(
                        "[supervisor] followup_video -> stored script "
                        f"reuse, route={route}, no new research/script"))]}
        if intent == "followup_review":
            return {**common, "route": "followup_review",
                    "task_type": "followup_review",
                    "make_video": False, "pending_action": "",
                    "messages": [HumanMessage(content=(
                        "[supervisor] followup_review -> stored script "
                        "review, no new research/script"))]}
        # followup_rewrite: user explicitly asked to change it.
        return {**common, "route": "followup_rewrite",
                "task_type": "followup_rewrite",
                "make_video": False, "pending_action": "",
                "judge_feedback": (
                    f"User ne purani script mein ye badlav manga hai: "
                    f"{topic}. Wahi script revise karo, facts aur "
                    f"citations sources se hi rakho, naya topic mat banao."),
                "messages": [HumanMessage(content=(
                    "[supervisor] followup_rewrite -> revise stored "
                    "script only"))]}

    def _handled(self, base, decision, intent, reply, needs_user=False):
        extra = {"pending_action": ""} if intent in (
            "greeting", "capability", "injection") else {}
        return {**base, **extra, "route": "handled", "delegated": False,
                "handled_by": "supervisor",
                "task_type": _HANDLED_TASK_TYPE.get(intent, "clarification"),
                "goal": "Supervisor handled it directly; no delegation",
                "tasks": [], "eval_criteria": [],
                "draft": reply, "report": reply, "reply": reply,
                # script/sources/review/video deliberately untouched:
                # a greeting must not erase the stored work.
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
