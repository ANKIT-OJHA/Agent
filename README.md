# Agent — Personal Deep Research Assistant

Built by Ankit, for himself. For interview learning and personal use.
Not for any business.

Ask anything, get deep research — not just a surface answer.

## What it will do

Five agents working as a team:
1. **Planner** — breaks a big question into small sub-questions
2. **Searcher** — searches the web many times, different angles
3. **Reader** — opens pages, extracts facts + source links
4. **Checker** — checks if sources agree, removes weak facts
5. **Writer** — writes a clear report: short answer first, then a table, then sources

## What's in this repo

- `jarvis/jarvis_brain.py` — JARVIS Brain v1: smarter brain + memory in Python, no API key needed. Short-term memory (last 5 chats) and long-term memory in `memory.json`.
- `jarvis/README.md` — how to run it and what you learn in Python
- `deep-research-assistant/ROADMAP.md` — full 8-phase roadmap, 12-16 weeks: Python, LLM, tools, multi-agent with LangGraph, memory + RAG, FastAPI, Docker deployment, LLMOps
- `deep-research-assistant/INTERVIEW-PLUS-PERSONAL-PLAN.md` — how this one project helps for interviews and personal use

## How to run JARVIS Brain v1

```bash
cd jarvis
python3 jarvis_brain.py
```

Try:
```
hello
what do you know about me
remember that I like cricket
what do you know about me
plan my day
quit
```

## Next step

Phase 1: Connect the brain to a real LLM, then build the Planner Agent.
