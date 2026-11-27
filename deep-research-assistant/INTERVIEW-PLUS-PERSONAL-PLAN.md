# Multi-Agent System for Ankit — Interview + Personal Use
## One system, two jobs

You build ONE system. It helps you in two ways:
1. **Personal use:** Deep research on anything — phones, bikes, news, AI, travel, money.
2. **Interview learning:** Every part you build is an interview topic. You learn by building, then you can explain it in an interview.

## The system to build: Personal Deep Research Assistant

Not for Bhartiya Shringar. For you.

You ask a question. Five agents work together:

1. **Planner Agent** — breaks a big question into 5-8 small questions.
2. **Searcher Agent** — searches the web 10-20 times, different angles.
3. **Reader Agent** — opens pages, extracts facts + source links.
4. **Checker Agent** — checks if sources agree, removes weak or old facts.
5. **Writer Agent** — writes a clear report: short answer first, then table, then sources.

Example:
You: "Best phone under Rs 30,000 for camera?"
It gives: comparison table, pros/cons, price, final pick, with sources. Not a one-line Google answer.

## How this helps your interview

Interviewers for AI / Python / agentic AI roles ask these exact things:

- "What is an agent? What is multi-agent?" — You answer with your Planner + Searcher + Writer example.
- "What is LangGraph / LangChain?" — You used it to connect your agents.
- "How do you handle hallucination?" — Your Checker Agent + "say I don't know" rule.
- "How do you deploy an LLM app?" — FastAPI + Docker + Render, you did it live.
- "What is LLMOps?" — Evals, logging, cost tracking, prompt versioning. You built a small dashboard.
- "Show me your project" — You show GitHub + live link + a 2-minute demo.

So do not learn theory first, then build. Build first, then you automatically learn the interview answers.

## Suggested path — 12 weeks, 1 hour a day

**Weeks 1-2: Python basics**
Variables, functions, lists, dicts, JSON, APIs. You already started this with JARVIS Brain v1 in `~/workspace/jarvis/`.

**Week 3: LLM basics**
Connect to Gemini / OpenAI API. Learn prompts, tokens, temperature. Build Planner v1: LLM turns one question into sub-questions.

**Weeks 4-5: Single agent + tools**
Give an agent tools: `search_web()` and `read_page()`. Learn ReAct: Think -> Act -> Observe.

**Weeks 6-8: Multi-agent — the core**
Build all 5 agents with LangGraph. Supervisor decides who works next. This is your main interview story.

**Week 9: Memory + RAG**
Save past research in ChromaDB. Ask "what did I research last week on scooters?" and it remembers.

**Week 10: FastAPI**
Make it an API: `POST /research` returns a report. Any app can use it.

**Weeks 11-12: Deployment + LLMOps**
Docker + GitHub + Render for a live link.
LLMOps: 20 test questions for evals, log cost/time/errors, prompt versions in Git, guardrails — never invent a source link.

## Interview prep built into the project

Every week, do this 15-minute exercise:
1. Write in one paragraph: what did I build this week, and why?
2. Answer one interview question out loud about it.
3. Save it in `interview-notes.md`.

By week 12 you will have:
- A live project + GitHub repo
- 12 short explanations you can say in an interview
- A demo video

## What to do next

Start Phase 1: Build the Planner Agent.
It is the smallest, most useful first step. One LLM call that turns your question into a research plan.

Say "start Phase 1" and we will build it together, step by step, in simple Python.
