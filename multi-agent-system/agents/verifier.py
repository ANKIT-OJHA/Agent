"""Verifier + Credibility agents — separate checkers, neither writes content.

Verifier: does the draft fulfil every orchestrator task + structure?
Credibility: are claims backed by real, relevant sources? Deterministic
source checks first (count, platforms, domains), LLM claim check second.
"""
from __future__ import annotations
import re, urllib.parse
from langchain_core.messages import HumanMessage
from llm import ask_llm
from agents._json import parse_json, as_str_list

class VerifierAgent:
    def __init__(self, llm): self.llm = llm
    def verify(self, state: dict) -> dict:
        raw = ask_llm(self.llm,
            "You verify a draft against the assigned tasks. Reply ONLY JSON: "
            '{"passed":true/false,"issues":["..."]}. Check: every task done, '
            "hook/structure present (video), completeness, no placeholders.",
            f"Tasks: {state.get('tasks')}\nPicked topic: {state.get('picked_topic')}\n\nDraft:\n{state.get('draft','')}", call_type="verifier")
        data = parse_json(raw)
        if not isinstance(data, dict) or "passed" not in data:
            draft = state.get("draft", "")
            passed = len(draft) > 200
            data = {"passed": passed, "issues": [] if passed else ["Draft too short/incomplete (fallback check)"]}
        return {"verification": {"passed": bool(data["passed"]), "issues": as_str_list(data.get("issues"))},
                "messages": [HumanMessage(content=f"[verifier] passed={bool(data['passed'])}")]}

class CredibilityAgent:
    def __init__(self, llm): self.llm = llm
    def check(self, state: dict) -> dict:
        sources = state.get("sources", [])
        domains = {urllib.parse.urlparse(s.get("url", "")).netloc for s in sources}
        platforms = {s.get("platform", "web") for s in sources}
        citations = len(re.findall(r"\[\d+\]", state.get("draft", "")))
        issues = []
        dropped = state.get("sources_dropped", 0)
        if not sources: issues.append("No relevant sources — nothing to verify against")
        elif len(sources) < 3: issues.append(f"Only {len(sources)} relevant sources — evidence thin")
        if dropped and len(sources) < 3:
            issues.append(f"{dropped} irrelevant results dropped; relevance is weak")
        if citations == 0 and sources: issues.append("Draft cites no sources")
        raw = ask_llm(self.llm,
            "You check credibility: list factual claims in the draft NOT "
            "supported by the findings. Reply ONLY JSON: "
            '{"unsupported_claims":["..."]}. Empty list if all supported.',
            f"Findings:\n{state.get('findings','')}\n\nDraft:\n{state.get('draft','')}", call_type="credibility")
        data = parse_json(raw)
        unsupported = as_str_list(data.get("unsupported_claims")) if isinstance(data, dict) else []
        # Score is anchored to relevant evidence, never to raw hit count:
        # 0 sources = 0, 1 = 2, 2 = 4, 3+ starts at 8 before deductions.
        base = {0: 0, 1: 2, 2: 4}.get(len(sources), 8)
        score = max(0, min(base, 10 - 2 * len(issues) - 2 * len(unsupported)))
        if not sources:
            score = 0
        return {"credibility": {"score": score, "source_count": len(sources),
                                 "platforms": sorted(platforms), "domains": sorted(d for d in domains if d),
                                 "citations_in_draft": citations, "sources_dropped": dropped,
                                 "issues": issues, "unsupported_claims": unsupported},
                "messages": [HumanMessage(content=f"[credibility] score {score}/10, {len(sources)} sources")]}
