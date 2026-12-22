"""Streamlit UI formatting logic — pure, testable (no streamlit import).

Ankit's UI complaint (2026-12-22): on 'hello' the UI showed
"Report taiyaar hai, orchestrator ne kaam baanta, script writer
draft" — internal machinery the user never asked to see.

Rules:
  - greeting / capability / direct / clarify / injection / interrupt
    question  -> clean chat reply ONLY. No report header, no
    orchestrator/script steps, no scores, no sources.
  - research task -> clean final answer FIRST; sources after it;
    internal steps/scores ONLY inside a collapsed details expander.
"""
from __future__ import annotations

CLEAN_INTENTS = {"greeting", "capability", "direct_question",
                 "clarify", "injection"}


def is_clean_reply(state: dict) -> bool:
    """True when UI must show just a chat reply, nothing internal."""
    if not state:
        return True
    if state.get("interrupted") or state.get("route") == "ask_user":
        return True
    if state.get("handled_by") == "supervisor" and not state.get("delegated"):
        return True
    if state.get("intent") in CLEAN_INTENTS:
        return True
    if state.get("task_type") in ("clarification", "direct_answer"):
        return True
    return False


def format_result(state: dict) -> dict:
    """State -> {reply, sources, details|None, clean}.

    details (internal steps/scores) is None for clean replies, so the
    UI cannot accidentally render machinery for a greeting. For
    research, details is a list of markdown lines for a COLLAPSED
    expander — never the main message.
    """
    state = state or {}
    reply = (state.get("report") or state.get("reply")
             or state.get("draft") or state.get("question_for_user")
             or "(koi jawab nahi bana)")
    if is_clean_reply(state):
        return {"reply": reply, "sources": [], "details": None,
                "clean": True}
    details = []
    decision = state.get("supervisor_decision") or {}
    if decision:
        details.append(
            f"🧭 Supervisor: {decision.get('intent')} "
            f"(conf {decision.get('confidence')}) -> delegate")
    for t in state.get("tasks", []) or []:
        details.append(f"- {t.get('worker')}: {t.get('instruction', '')}")
    if state.get("eval_criteria"):
        details.append("📏 Evals: " + "; ".join(state["eval_criteria"]))
    if state.get("sources") is not None:
        details.append(
            f"🔎 Platform research: {len(state.get('sources') or [])} "
            f"relevant sources"
            + (f" ({state['sources_dropped']} irrelevant dropped)"
               if state.get("sources_dropped") else ""))
    if state.get("picked_topic"):
        details.append(f"🎯 Topic picked: {state['picked_topic']}")
    v = state.get("verification") or {}
    if v:
        details.append(f"✅ Verifier: {'passed' if v.get('passed') else 'issues mile'}")
        details += [f"- ⚠️ {i}" for i in v.get("issues", [])]
    c = state.get("credibility") or {}
    if c:
        details.append(f"🔍 Credibility: {c.get('score')}/10")
        details += [f"- ⚠️ {i}" for i in
                    (c.get("issues", []) + c.get("unsupported_claims", []))]
    j = state.get("judgement") or {}
    if j:
        details.append(f"⚖️ Judge: {j.get('verdict')} (avg {j.get('average')}/10)")
    return {"reply": reply, "sources": state.get("sources") or [],
            "details": details, "clean": False}
