"""Smoke tests for the critic loop — no API keys, no network.

A scripted fake LLM plays planner / synthesizer / critic, and a fake
search returns canned sources. Run either way:

    python tests/test_critic_loop.py     # plain asserts
    pytest tests/                        # if pytest is installed
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from graph import run_research

PLANNER_REPLY = json.dumps(["What is X?", "Why does X matter?"])
REPORT_V1 = "# X\nX is great and definitely the best [1]."
REPORT_V2 = "# X\nX helps with Y [1]. It matters because of Z [2]."
CRITIC_APPROVE = json.dumps(
    {
        "verdict": "approved",
        "score": 9,
        "issues": [],
        "revision_instructions": "",
        "extra_queries": [],
    }
)
CRITIC_REJECT = json.dumps(
    {
        "verdict": "needs_revision",
        "score": 4,
        "issues": ["'definitely the best' is unsupported", "Q2 unanswered"],
        "revision_instructions": "Drop the unsupported claim, answer Q2, cite claims.",
        "extra_queries": ["why X matters evidence"],
    }
)


def fake_search(query: str, max_results: int = 4) -> list[dict]:
    slug = query.lower().replace(" ", "-").strip("?")
    return [
        {
            "title": f"Source for {query}",
            "url": f"https://example.com/{slug}",
            "snippet": f"Evidence about {query}",
        }
    ]


def test_critic_approves_first_time():
    llm = FakeListChatModel(responses=[PLANNER_REPLY, REPORT_V1, CRITIC_APPROVE])
    state = run_research("X", llm=llm, search_fn=fake_search)
    assert state["verdict"] == "approved"
    assert state["revision_count"] == 0
    assert state["report"] == REPORT_V1


def test_critic_rejects_once_then_approves():
    # planner, report v1, critic rejects -> researcher (extra query)
    # -> report v2 -> critic approves. The loop must run exactly once.
    llm = FakeListChatModel(
        responses=[PLANNER_REPLY, REPORT_V1, CRITIC_REJECT, REPORT_V2, CRITIC_APPROVE]
    )
    state = run_research("X", llm=llm, search_fn=fake_search)
    assert state["verdict"] == "approved"
    assert state["revision_count"] == 1
    assert state["report"] == REPORT_V2
    # Extra-query source was merged in, old sources kept.
    urls = [s["url"] for s in state["sources"]]
    assert "https://example.com/why-x-matters-evidence" in urls
    assert len(urls) == 3


def test_loop_terminates_at_max_revisions():
    # Critic rejects forever; max_revisions=2 must stop the loop.
    responses = [PLANNER_REPLY]
    for _ in range(3):  # initial + 2 revisions, then router ends it
        responses += [REPORT_V1, CRITIC_REJECT]
    llm = FakeListChatModel(responses=responses)
    state = run_research("X", llm=llm, search_fn=fake_search, max_revisions=2)
    assert state["verdict"] == "needs_revision"
    assert state["revision_count"] == 2
    assert state["report"] == REPORT_V1  # latest report still returned


if __name__ == "__main__":
    test_critic_approves_first_time()
    print("PASS approve-first-time")
    test_critic_rejects_once_then_approves()
    print("PASS reject-once-then-approve (loop ran, revision_count=1)")
    test_loop_terminates_at_max_revisions()
    print("PASS loop terminates at max_revisions=2")
