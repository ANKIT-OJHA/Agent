"""Worker agents — they do the actual personal tasks the orchestrator assigns.

platform_research: platform-targeted web search (X / YouTube / Instagram /
web / news) using site: queries through the existing search tool.
topic_picker:      chooses one specific topic + backups, with reasons.
script_writer:     drafts hook-first script (video) or cited answer.
"""
from __future__ import annotations
import re
from langchain_core.messages import HumanMessage
from llm import ask_llm
from agents._json import parse_json, as_str_list
from tools.search import search_web

PLATFORMS = [
    ("x", "site:x.com"),
    ("youtube", "site:youtube.com"),
    ("instagram", "site:instagram.com"),
    ("web", ""),
    ("news", "latest news"),
]

def _english_query(llm, topic: str) -> str:
    raw = ask_llm(llm,
        "Turn the user's Hindi/Hinglish/English request into ONE short "
        "English web-search query (max 8 words) capturing its theme. "
        "Reply with only the query.",
        topic)
    q = re.sub(r"\s+", " ", (raw or "")).strip().strip('"')[:120]
    return q if len(q) >= 5 else topic[:120]

class WorkerAgents:
    def __init__(self, llm, search_fn=search_web):
        self.llm = llm; self.search_fn = search_fn

    def platform_research(self, state: dict) -> dict:
        topic = state["topic"]
        base = _english_query(self.llm, topic)
        sources, seen = [], set()
        for platform, prefix in PLATFORMS:
            query = f"{prefix} {base}".strip()
            try:
                hits = self.search_fn(query[:200], 4)
            except Exception:
                hits = []
            if not hits and prefix.startswith("site:"):
                # site: queries sometimes return nothing; retry naming
                # the platform in plain words.
                try:
                    hits = self.search_fn(f"{base} {platform} trending"[:200], 4)
                except Exception:
                    hits = []
            for hit in hits or []:
                url = hit.get("url", "")
                if not url or url in seen:
                    continue
                seen.add(url)
                sources.append({"title": hit.get("title", ""), "url": url,
                                "snippet": hit.get("snippet", ""),
                                "query": query, "platform": platform})
        findings = "\n\n".join(
            f"[{i}] ({s['platform']}) {s['title']}\nURL: {s['url']}\n{s['snippet']}"
            for i, s in enumerate(sources, 1)) or "(no sources found)"
        return {"sources": sources, "findings": findings, "search_query": base,
                "messages": [HumanMessage(content=f"[platform_research] {len(sources)} sources across platforms")]}

    def topic_picker(self, state: dict) -> dict:
        if state.get("task_type") != "video_topic":
            return {"picked_topic": state["topic"], "backup_topics": [],
                    "messages": [HumanMessage(content="[topic_picker] skipped (not a video task)")]}
        raw = ask_llm(self.llm,
            "You pick ONE specific next-video topic from trend evidence. "
            "Reply ONLY JSON: {\"picked_topic\":\"...\",\"why\":\"...\","
            "\"backup_topics\":[\"...\",\"...\"]}. Topic must be filmable "
            "as one video, suited to the user's channel/audience, and "
            "grounded in the findings (cite like [1]).",
            f"User request: {state['topic']}\n\nFindings:\n{state.get('findings','')}")
        data = parse_json(raw)
        if not isinstance(data, dict) or not data.get("picked_topic"):
            data = {"picked_topic": state["topic"], "why": "Fallback: user request itself.", "backup_topics": []}
        return {"picked_topic": str(data["picked_topic"]),
                "topic_why": str(data.get("why", "")),
                "backup_topics": as_str_list(data.get("backup_topics"), 3),
                "messages": [HumanMessage(content=f"[topic_picker] {data['picked_topic']}")]}

    def script_writer(self, state: dict) -> dict:
        feedback = state.get("judge_feedback", "")
        is_video = state.get("task_type") == "video_topic"
        system = (
            "You are a script writer. Draft a hook-first short-video script: "
            "hook in first 2 seconds, scenes with voiceover lines, payoff, "
            "ending question/CTA, plus title + description + hashtags note "
            "(hashtags to be trending-checked at posting time). Use ONLY "
            "findings for facts, cite [1] style. Hindi/Hinglish if user used it."
            if is_video else
            "Write a clear final answer/report using ONLY the findings, "
            "citing sources [1] style. Say plainly if evidence is thin.")
        draft = ask_llm(self.llm, system,
            f"User request: {state['topic']}\nPicked topic: {state.get('picked_topic','')}\n"
            f"Why: {state.get('topic_why','')}\n\nFindings:\n{state.get('findings','')}"
            + (f"\n\nJudge feedback to fix:\n{feedback}" if feedback else ""))
        return {"draft": draft, "report": draft,
                "messages": [HumanMessage(content="[script_writer] draft written")]}
