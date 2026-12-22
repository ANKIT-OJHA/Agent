# Multi-Agent System

A multi-agent system built with **Python + LangGraph**, designed so new
agents plug in one at a time. The first agent is a **Research Agent**:
give it a topic, it plans sub-questions, searches the web, and writes a
cited markdown report. The second is a **Critic Agent**: it reviews the
report against the evidence and either approves it or sends it back for
another research round — a **loop** in the graph.

## Architecture

```mermaid
flowchart LR
    U([User: topic]) --> P[Planner node]
    P -->|sub_questions| R[Researcher node]
    R -->|web search tool| W[(Tavily / DuckDuckGo)]
    R -->|sources + findings| S[Synthesizer node]
    S -->|report| C[Critic node]
    C -->|approved / max revisions| O([Cited markdown report])
    C -.->|needs_revision: extra queries + instructions| R

    subgraph Research Agent
        P
        R
        S
    end
    subgraph Critic Agent
        C
    end
```

Key idea: agents never call each other directly. They read and write a
**shared state** (`state.py`), and `graph.py` decides the order with
edges. Adding an agent = one new file in `agents/`, new state keys,
and new nodes/edges in `graph.py`. Nothing else changes.

## Project structure

```
multi-agent-system/
├── app.py                   # Chat UI: streamlit run app.py
├── main.py                  # CLI: python main.py "your topic"
├── graph.py                 # wires agents into the LangGraph graph
├── state.py                 # shared state (TypedDict) all agents use
├── llm.py                   # Google/Groq/NVIDIA/Azure/OpenAI factory from env
├── agents/
│   ├── research_agent.py    # Agent #1: planner, researcher, synthesizer
│   ├── critic_agent.py      # Agent #2: reviews report, verdict + loop
│   ├── __init__.py          # agent registry
│   └── README.md            # agent contract + roadmap
├── tools/
│   └── search.py            # web search: Tavily, DuckDuckGo fallback
├── tests/
│   └── test_critic_loop.py  # fake-LLM tests for the critic loop
├── requirements.txt
└── .env.example
```

## How to run (VS Code, Windows)

1. Clone the repo and open the `multi-agent-system` folder in VS Code:

   ```powershell
   git clone https://github.com/ANKIT-OJHA/Agent.git
   cd Agent\multi-agent-system
   code .
   ```

2. In the VS Code terminal (Terminal → New Terminal), create a virtual
   environment and install dependencies:

   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Copy the env template and paste your key(s) into `.env`:

   ```powershell
   copy .env.example .env
   ```

   Open `.env` in VS Code and fill in at least one free key:
   `GOOGLE_API_KEY=...`, `GROQ_API_KEY=...` or
   `NVIDIA_NIM_API_KEY=...`. That is the only edit you need — never
   commit `.env` (it is gitignored).

4. Run it — two ways:

   **Chat UI (recommended):** a ChatGPT-style page opens in your
   browser. Type a topic in the chat box; the agents' steps show
   live and the cited report appears as the bot's reply.

   ```powershell
   streamlit run app.py
   ```

   **CLI:** one topic per run, report printed in the terminal.

   ```powershell
   python main.py "How does retrieval-augmented generation work?"
   python main.py "LangGraph vs CrewAI" --output report.md
   ```

On macOS/Linux the same steps work with `source .venv/bin/activate`
and `cp .env.example .env`.

### Keys you need

- **LLM (any one):** free — Google Gemini (`GOOGLE_API_KEY`), Groq
  (`GROQ_API_KEY`), NVIDIA NIM (`NVIDIA_NIM_API_KEY`); or paid — Azure
  OpenAI (`AZURE_OPENAI_API_KEY` + `AZURE_OPENAI_ENDPOINT`) or OpenAI
  (`OPENAI_API_KEY`). If several keys are set, the first found wins:
  google > groq > nvidia > azure > openai. Force one with
  `LLM_PROVIDER=google|groq|nvidia|azure|openai` in `.env`, and
  override the model with `LLM_MODEL=...`.
  Default models (checked 2026-12-22): `gemini-3.8-flash` (Google),
  `openai/gpt-oss-120b` (Groq),
  `nvidia/nemotron-3.5-lightning-30b-a3b` (NVIDIA),
  `gpt-6-luna` (OpenAI). Azure uses your own deployment name
  (`AZURE_OPENAI_DEPLOYMENT`). Override with `LLM_MODEL` or per provider
  (`GOOGLE_MODEL` / `GROQ_MODEL` / `NVIDIA_MODEL` / `OPENAI_MODEL`).
  Providers retire model IDs regularly — a `404 model_not_found` means
  set the matching `*_MODEL` variable to a current model ID.
  **Groq free-tier rate limits (8000 tokens/minute):** intent routing
  uses the smaller `openai/gpt-oss-20b` (`GROQ_CLASSIFIER_MODEL` to
  override), every call has a `max_tokens` cap and a prompt-size
  budget, calls run sequentially, and a `429` is retried with
  exponential backoff + jitter honouring the provider's wait
  (`LLM_MAX_RETRIES` / `LLM_RETRY_BASE_S` to tune). If the limit
  still persists, the UI shows a clean "ek minute ruk kar dobara"
  message instead of the raw provider error.
- **Search (optional):** `TAVILY_API_KEY` for better results. Without
  it, search uses DuckDuckGo — free, no key needed.

## How it works, step by step

1. **Planner** — the LLM breaks the topic into 3–5 sub-questions.
2. **Researcher** — for each sub-question it runs a web search,
   deduplicates sources by URL, and builds a numbered findings block.
3. **Synthesizer** — the LLM writes the report using only those
   findings, citing sources inline as `[1]`, `[2]`, …
4. **Critic** — reviews the report against the findings: unsupported
   claims, missing/wrong citations, unanswered sub-questions. It
   writes a verdict (`approved` / `needs_revision`), a score, an
   issues list, revision instructions and extra search queries.
5. **The loop** — a conditional edge in `graph.py` reads the verdict.
   Approved → done. Needs revision → back to the researcher, which
   searches only the critic's extra queries (old sources and citation
   numbers are kept), the synthesizer rewrites with the critic's
   instructions, and the critic reviews again. Every rejection
   increments `revision_count`; at `max_revisions` (default 2, env
   `MAX_REVISIONS` or `--max-revisions`) the graph ends with the
   latest report even if the critic still objects — the loop can
   never run forever.

## Roadmap: next agents

| Agent | What it will do |
|---|---|
| ~~**Critic**~~ | ✅ Done — reviews the report, loops back to the researcher if weak. |
| **Writer** | Turn the report into a blog / LinkedIn post in a chosen tone. |
| **Coder** | Write and run Python to analyse numbers found in research. |
| **Supervisor** | LLM router that picks the next agent dynamically instead of a fixed pipeline. |

See `agents/README.md` for the agent contract and how to add one.

## Design choices (interview notes)

- **LangGraph over a plain chain:** explicit state + nodes + edges make
  loops, branching, and human-in-the-loop easy; a linear chain cannot
  express those. The critic loop proves it: one conditional edge
  (`route_after_critic`) turns a pipeline into a self-correcting system.
- **Loops need a brake:** `revision_count` in state + `max_revisions`
  cap guarantee termination; LangGraph's `recursion_limit` is only a
  backstop. The critic also approves by fallback if its own reply is
  unparseable, so a broken critic cannot hang the system.
- **Shared typed state:** each node returns only the keys it updates;
  LangGraph merges them. Agents stay decoupled and unit-testable.
- **Injectable LLM/search:** `build_graph(llm=..., search_fn=...)`
  accepts fakes, so the graph can be tested without API keys or network.
- **Provider-agnostic LLM:** Google Gemini, Groq, NVIDIA NIM, Azure
  OpenAI and OpenAI behind one `get_llm()` factory, selected purely by
  environment variables (`LLM_PROVIDER` / `LLM_MODEL`).
- **Free fallback search:** Tavily when a key exists, DuckDuckGo
  otherwise — the project runs with zero search cost.

## Research agent + harness (2026-12-22)

`research_harness.py` is the research stage of Ankit's pipeline
(topic -> research -> script -> video -> verifier), built as a full
harness, not a chatbot:

```
LLM intent router (classify_intent: greeting | capability | clarify |
  direct_question | research_task | injection | followup_video |
  followup_review | followup_rewrite | followup_show; structured JSON +
  confidence, low confidence -> clarify/ask. Intent LLM judge karta
  hai, word list nahi — user kuch bhi type kar sakta hai. Deterministic
  code sirf empty + obvious injection pre-check; word lists sirf
  OFFLINE fallback jab LLM na ho. Capability sawaal ka canned truthful
  jawab, research bilkul nahi.)
  -> route (clarify | direct | research)
  -> planner (sub-questions + English search query)
  -> platform research (web/news/YouTube/X/Instagram, relevance-filtered)
  -> analysis + script draft (every claim cited [n])
  -> REVIEW agent (independent authenticity: har claim cited source
     snippet se re-check, invented/unsupported/badly-cited claim draft
     se hat-ta hai, source quality+freshness; fail-closed)
  -> judge/evals (quality; review fail ko overrule nahi kar sakta)
  -> bounded revision loop (max 2) -> human ask on low confidence
  -> VIDEO agent (sirf review-approved script: scene breakdown +
     timing/voiceover/visual prompts/captions -> pluggable provider;
     provider na ho to ready-to-film scene pack + "generation pending",
     fake/photo-motion video kabhi nahi -> ffmpeg 9:16 assembly ->
     video verifier: real motion frame-diff, caption sync, audio
     full-length, unverified claim reject)
```

Output is a structured handoff (`schema_version: 1`): sources, claims
with citations, draft, credibility, verification, judgement, trace,
and `next_agent_input` for the script/video agents.

Run it (key in `.env`, e.g. `NVIDIA_NIM_API_KEY` + `LLM_PROVIDER=nvidia`):

```powershell
python research_harness.py "kids YouTube channel ke liye video topic chahiye"
python tests\test_research_harness.py   # golden tests, mock LLM, no key
python tests\test_guardrails.py
python tests\test_router.py   # LLM intent router + capability
```

Full design report: `RESEARCH-HARNESS-REPORT.md`.

## Conversation state / memory (2026-12-22 fix)

Ankit defect: script banne ke baad "iss script ka use krke vedio
bano animetated" par system bhool gaya, nayi research karke alag
script invent kar diya. Root causes: har message par naya
`thread_id`, supervisor ko prior work ka context hi nahi, aur
greeting/clarify stored script/sources mita dete the.

Fix: poori chat EK `thread_id` par chalti hai; canonical artifact
`state["script"]` (+ sources/review/claims/video/artifact_topic)
checkpoint mein persist hota hai (`checkpoint_store.py` sqlite
saver, app default `agent_state.sqlite`, restart ke baad bhi yaad).
Supervisor classifier ko prior-work summary deta hai aur follow-ups
("is script ka video banao", "isko review karo", "isko chhota
karo", "script dikhao") seedha video/review/script-writer ko stored
script ke saath route karta hai — nayi research/script kabhi nahi,
rewrite sirf jab user bole. Script hi na ho to topic poochhta hai
aur pending video request yaad rakhta hai. Naya topic purane
artifacts reset karta hai. Ambiguous ("wahi wala kar do") par
poochhta hai, guess nahi. UI mein current-script context line
dikhti hai. Ek kamzor source (sirf [1] Home-YouTube) review mein
weak-evidence flag + credibility cap ke saath aata hai.

Tests: `python tests/test_state_memory.py` (exact elephant-script
sequence included).
