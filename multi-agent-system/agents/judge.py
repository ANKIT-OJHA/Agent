"""Judge/Eval agent — scores the final solution against the orchestrator's
eval criteria, one score per criterion. Failure loops back to the writer
with concrete feedback (capped by graph revision limit). A judge that
cannot parse its own reply NEVER passes the draft."""
from __future__ import annotations
from langchain_core.messages import HumanMessage
from llm import ask_llm
from agents._json import parse_json, as_str_list

PASS_MARK = 7  # average /10

class JudgeAgent:
    def __init__(self, llm): self.llm = llm
    def judge(self, state: dict) -> dict:
        criteria = state.get("eval_criteria", [])
        raw = ask_llm(self.llm,
            "You are a strict judge. Score the solution against EACH eval "
            "criterion 0-10. Reply ONLY JSON: {\"scores\":[{\"criterion\":\"...\","
            "\"score\":0,\"reason\":\"...\"}],\"feedback\":\"what to fix\"}.",
            f"Eval criteria: {criteria}\nVerification: {state.get('verification')}\n"
            f"Credibility: {state.get('credibility')}\n\nSolution:\n{state.get('draft','')}", call_type="judge")
        data = parse_json(raw)
        scores = []
        if isinstance(data, dict):
            for item in data.get("scores", []) or []:
                if isinstance(item, dict):
                    try: s = max(0, min(10, int(item.get("score", 0))))
                    except (TypeError, ValueError): s = 0
                    scores.append({"criterion": str(item.get("criterion", "")), "score": s,
                                   "reason": str(item.get("reason", ""))})
        if not scores:  # unparseable judge reply must not pass
            scores = [{"criterion": c, "score": 0, "reason": "Judge reply unparseable"} for c in criteria] \
                     or [{"criterion": "overall", "score": 0, "reason": "Judge reply unparseable"}]
            feedback = "Judge could not score; rewrite clearly and completely."
        else:
            feedback = str(data.get("feedback", "")) if isinstance(data, dict) else ""
        average = round(sum(s["score"] for s in scores) / len(scores), 1)
        # Sanity caps: a judge cannot give 10/10 to an unverified or
        # source-less draft, however good the prose looks.
        cred = state.get("credibility", {}).get("score", 10)
        if not state.get("sources"):
            average = min(average, 2.0)
        elif cred < 5:
            average = min(average, float(cred + 2))
        if not state.get("verification", {}).get("passed", True):
            average = min(average, 6.0)
        # Hard gates: review/verifier/credibility failures block a pass.
        # The independent review agent is authoritative on authenticity:
        # judge scores quality, it can never overrule a failed review.
        review = state.get("review") or {}
        hard_fail = (not state.get("verification", {}).get("passed", True)
                     or state.get("credibility", {}).get("score", 10) < 5
                     or (review and review.get("verdict") != "approved"))
        verdict = "approved" if average >= PASS_MARK and not hard_fail else "needs_revision"
        if hard_fail and verdict != "approved":
            feedback = (feedback + " " + (state.get("review_feedback") or
                        "Fix review/credibility issues first.")).strip()
        return {"judgement": {"scores": scores, "average": average, "verdict": verdict, "feedback": feedback},
                "verdict": verdict, "judge_feedback": feedback if verdict != "approved" else "",
                "revision_count": state.get("revision_count", 0) + (0 if verdict == "approved" else 1),
                "messages": [HumanMessage(content=f"[judge] {verdict} avg {average}/10")]}
