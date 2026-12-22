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

CLEAN_LABELS = {"greeting", "capability", "direct_question",
                 "clarify", "injection", "followup_show"}


def artifact_context(state: dict) -> str | None:
    """One clean line: current stored work in this conversation."""
    art = (state or {}).get("artifact") or {}
    if not art.get("script"):
        # Derive from raw state (older states without artifact view).
        script = ((state or {}).get("script") or "").strip()
        if not script:
            return None
        art = {"title": script.splitlines()[0].strip(" #*-")[:90],
               "sources": len(state.get("sources") or []),
               "review_verdict": (state.get("review") or {}).get("verdict", ""),
               "video_status": (state.get("video") or {}).get("status", "")}
    bits = [f"📌 Current script: {art.get('title', '')}"]
    if art.get("review_verdict"):
        bits.append(f"review: {art['review_verdict']}")
    if art.get("sources"):
        bits.append(f"{art['sources']} sources")
    if art.get("video_status"):
        bits.append(f"video: {art['video_status']}")
    return " • ".join(bits)


def is_clean_reply(state: dict) -> bool:
    """True when UI must show just a chat reply, nothing internal."""
    if not state:
        return True
    if state.get("interrupted") or state.get("route") == "ask_user":
        return True
    if state.get("handled_by") == "supervisor" and not state.get("delegated"):
        return True
    if state.get("intent") in CLEAN_LABELS:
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
    context = artifact_context(state)
    if is_clean_reply(state):
        # Current turn's reply first — stored script/report must not
        # leak into a greeting/clarify answer.
        reply = (state.get("reply") or state.get("question_for_user")
                 or state.get("report") or "(koi jawab nahi bana)")
        return {"reply": reply, "sources": [], "details": None,
                "clean": True, "video": None, "context": context}
    reply = (state.get("reply") if state.get("reply") and (
                 str(state.get("task_type", "")).startswith("followup")
                 or state.get("last_action") == "video")
             else state.get("report") or state.get("reply")
             or state.get("draft") or state.get("question_for_user")
             or "(koi jawab nahi bana)")
    if state.get("last_action") == "review" and state.get("review"):
        r = state["review"]
        reply = (f"🛡️ Review ho gaya — verdict: {r.get('verdict')} "
                 f"({r.get('claims_supported', 0)}/"
                 f"{r.get('claims_total', 0)} claims supported).\n\n"
                 + reply)
    details = []
    decision = state.get("supervisor_decision") or {}
    if decision:
        details.append(
            f"🧭 Supervisor plan: "
            f"{' -> '.join(decision.get('agents') or [])} "
            f"(conf {decision.get('confidence')})")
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
    r = state.get("review") or {}
    if r:
        details.append(
            f"🛡️ Review agent: {r.get('verdict')} "
            f"({r.get('claims_supported', 0)}/{r.get('claims_total', 0)} "
            f"claims source se supported)")
        details += [f"- 🚫 {c.get('verdict')}: {c.get('claim', '')[:110]}"
                    for c in r.get("flagged", [])]
    v = state.get("verification") or {}
    if v and not r:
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
    video = state.get("video") or {}
    video_view = None
    if video:
        vv = video.get("verification") or {}
        details.append(f"🎬 Video: {video.get('status')} "
                       f"(verifier: {vv.get('verdict', '—')})")
        details += [f"- ⚠️ {i}" for i in vv.get("issues", [])]
        # Clean surface: video player ya scene pack, machinery nahi.
        video_view = {"status": video.get("status"),
                      "status_reason": video.get("status_reason", ""),
                      "video_path": video.get("video_path"),
                      "pack_md": video.get("pack_md"),
                      "scenes": video.get("scenes", []),
                      "total_duration_s": video.get("total_duration_s")}
    if state.get("needs_user_input") and state.get("question_for_user") \
            and state["question_for_user"] not in reply:
        reply = reply + "\n\n" + state["question_for_user"]
    return {"reply": reply, "sources": state.get("sources") or [],
            "details": details, "clean": False, "video": video_view,
            "context": context}
