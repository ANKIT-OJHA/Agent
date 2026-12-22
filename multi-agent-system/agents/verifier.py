"""Compatibility shim — verification now lives in the Review agent.

The old VerifierAgent (task/structure only) and CredibilityAgent
(free-text unsupported list, citations counted not validated) were
shallow and could bless invented claims. They are replaced by
agents/review_agent.py: independent claim<->source authenticity
review. These wrappers exist only so old imports keep working; the
graphs call ReviewAgent once (one LLM call, not two).
"""
from __future__ import annotations

from agents.review_agent import ReviewAgent


class VerifierAgent:
    def __init__(self, llm):
        self._review = ReviewAgent(llm)

    def verify(self, state: dict) -> dict:
        out = self._review.review(state)
        return {"verification": out["verification"],
                "claims": out["claims"], "review": out["review"],
                "messages": out["messages"]}


class CredibilityAgent:
    def __init__(self, llm):
        self._review = ReviewAgent(llm)

    def check(self, state: dict) -> dict:
        # If review already ran in this state, reuse it — never re-ask.
        if state.get("credibility") and state.get("review"):
            return {"credibility": state["credibility"], "messages": []}
        out = self._review.review(state)
        return {"credibility": out["credibility"],
                "review": out["review"], "messages": out["messages"]}
