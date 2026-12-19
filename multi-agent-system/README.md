# Multi-Agent System

A multi-agent system built with **Python + LangGraph**, designed so new
agents plug in one at a time. The first agent is a **Research Agent**:
give it a topic, it plans sub-questions, searches the web, and writes a
cited markdown report.

## Architecture

```mermaid
flowchart LR
    U([User: topic]) --> P[Planner node]
    P -->|sub_questions| R[Researcher node]
    R -->|web search tool| W[(Tavily / DuckDuckGo)]
    R -->|sources + findings| S[Synthesizer node]
    S -->|report| O([Cited markdown report])

    subgraph Research Agent
        P
        R
        S
    end
```

Key idea: agents never call each other directly. They read and write a
**shared state** (`state.py`), and `graph.py` decides the order with
edges. Adding an agent = one new file in `agents/`, new state keys,
and new nodes/edges in `graph.py`. Nothing else changes.

## Project structure

```
multi-agent-system/
├── main.py                  # CLI: python main.py "your topic"
├── graph.py                 # wires agents into the LangGraph graph
├── state.py                 # shared state (TypedDict) all agents use
├── llm.py                   # Azure OpenAI / OpenAI factory from env vars
├── agents/
│   ├── research_agent.py    # Agent #1: planner, researcher, synthesizer
│   ├── __init__.py          # agent registry
│   └── README.md            # agent contract + roadmap
├── tools/
│   └── search.py            # web search: Tavily, DuckDuckGo fallback
├── requirements.txt
└── .env.example
```

## How to run

```bash
cd multi-agent-system
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then edit .env, add your key
python main.py "How does retrieval-augmented generation work?"
python main.py "LangGraph vs CrewAI" --output report.md
```

### Keys you need

- **LLM (one of the two):** Azure OpenAI (`AZURE_OPENAI_API_KEY` +
  `AZURE_OPENAI_ENDPOINT` + deployment name) **or** OpenAI
  (`OPENAI_API_KEY`). Azure is checked first.
- **Search (optional):** `TAVILY_API_KEY` for better results. Without
  it, search uses DuckDuckGo — free, no key needed.

## How it works, step by step

1. **Planner** — the LLM breaks the topic into 3–5 sub-questions.
2. **Researcher** — for each sub-question it runs a web search,
   deduplicates sources by URL, and builds a numbered findings block.
3. **Synthesizer** — the LLM writes the final report using only those
   findings, citing sources inline as `[1]`, `[2]`, …

## Roadmap: next agents

| Agent | What it will do |
|---|---|
| **Critic** | Review the report for unsupported claims / missing citations; loop back to the researcher if weak (conditional edge). |
| **Writer** | Turn the report into a blog / LinkedIn post in a chosen tone. |
| **Coder** | Write and run Python to analyse numbers found in research. |
| **Supervisor** | LLM router that picks the next agent dynamically instead of a fixed pipeline. |

See `agents/README.md` for the agent contract and how to add one.

## Design choices (interview notes)

- **LangGraph over a plain chain:** explicit state + nodes + edges make
  loops (critic → researcher), branching, and human-in-the-loop easy to
  add later; a linear chain cannot express those.
- **Shared typed state:** each node returns only the keys it updates;
  LangGraph merges them. Agents stay decoupled and unit-testable.
- **Injectable LLM/search:** `build_graph(llm=..., search_fn=...)`
  accepts fakes, so the graph can be tested without API keys or network.
- **Provider-agnostic LLM:** Azure OpenAI and OpenAI behind one
  `get_llm()` factory, selected purely by environment variables.
- **Free fallback search:** Tavily when a key exists, DuckDuckGo
  otherwise — the project runs with zero search cost.
