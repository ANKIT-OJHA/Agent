"""Regression tests for the 2026-12-22 local-testing bugs.

No API keys, no network. Covers:
  1. Gemini content-block lists leaking as raw Python repr.
  2. Irrelevant search hits (typing sites) becoming "evidence".
  3. Critic fallback approving with score 0/10.
  4. Greetings ("HI") treated as research topics.

    python tests/test_bugfixes.py
    pytest tests/
"""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.critic_agent import CriticAgent, _parse_critique
from agents.research_agent import ResearchAgent
from llm import extract_text, small_talk_reply


class BlockLLM:
    """Fake LLM answering like newer Gemini: content is a block list."""

    def __init__(self, responses):
        self.responses = list(responses)

    def invoke(self, messages):
        if not self.responses:
            raise AssertionError("LLM called with no scripted response left")
        text = self.responses.pop(0)
        return SimpleNamespace(
            content=[
                {
                    "type": "text",
                    "text": text,
                    "extras": {"signature": "SECRET-SIGNATURE"},
                }
            ]
        )


def test_extract_text_unwraps_gemini_blocks():
    content = [
        {"type": "text", "text": "# Report\nHello", "extras": {"signature": "x"}}
    ]
    assert extract_text(content) == "# Report\nHello"
    assert "signature" not in extract_text(content)
    assert extract_text("plain") == "plain"
    assert extract_text(None) == ""


def test_planner_parses_block_reply():
    llm = BlockLLM(
        [json.dumps(["Popular kids YouTube video topics?", "Kids channel growth tips?"])]
    )
    agent = ResearchAgent(llm, search_fn=lambda q, n=4: [])
    out = agent.planner(
        {"topic": "mujhe apne you tube video ke liye topic chahiye Kids channel ke liye"}
    )
    assert out["sub_questions"] == [
        "Popular kids YouTube video topics?",
        "Kids channel growth tips?",
    ]


def test_researcher_drops_irrelevant_hits():
    def fake_search(query, max_results=4):
        return [
            {
                "title": "Learn to Type | Typing.com",
                "url": "https://www.typing.com/",
                "snippet": "Typing lessons and speed tests",
            },
            {
                "title": "Best YouTube video topics for kids channels",
                "url": "https://example.com/kids-youtube-topics",
                "snippet": "Kids channel video ideas that get views",
            },
        ]

    agent = ResearchAgent(BlockLLM([]), search_fn=fake_search)
    out = agent.researcher(
        {
            "topic": "kids YouTube channel video topics",
            "sub_questions": ["What YouTube video topics work for kids channels?"],
        }
    )
    urls = [s["url"] for s in out["sources"]]
    assert urls == ["https://example.com/kids-youtube-topics"]


def test_critic_never_approves_score_zero():
    assert _parse_critique("not json at all")["verdict"] == "needs_revision"
    low = _parse_critique(
        json.dumps({"verdict": "approved", "score": 0, "issues": []})
    )
    assert low["verdict"] == "needs_revision" and low["score"] == 0
    good = _parse_critique(
        json.dumps({"verdict": "approved", "score": 9, "issues": []})
    )
    assert good["verdict"] == "approved" and good["score"] == 9


def test_critic_without_sources_needs_revision():
    critic = CriticAgent(BlockLLM([]))  # LLM must not even be called
    out = critic.critic(
        {
            "topic": "kids channel topics",
            "sub_questions": ["q?"],
            "sources": [],
            "findings": "(no relevant sources found)",
            "report": "# Made up",
            "revision_count": 0,
        }
    )
    assert out["verdict"] == "needs_revision"
    assert out["critique"]["score"] == 0


def test_small_talk():
    assert small_talk_reply("HI")
    assert small_talk_reply("namaste")
    assert small_talk_reply("thanks")
    assert small_talk_reply(
        "mujhe apne you tube video ke liye topic chahiye Kids channel ke liye"
    ) is None
    assert small_talk_reply("How does RAG work?") is None


if __name__ == "__main__":
    test_extract_text_unwraps_gemini_blocks()
    print("PASS extract_text unwraps Gemini blocks")
    test_planner_parses_block_reply()
    print("PASS planner parses block reply")
    test_researcher_drops_irrelevant_hits()
    print("PASS researcher drops irrelevant hits")
    test_critic_never_approves_score_zero()
    print("PASS critic never approves score 0")
    test_critic_without_sources_needs_revision()
    print("PASS critic without sources needs revision")
    test_small_talk()
    print("PASS small talk handling")
