# Agents

One file per agent. Every agent follows the same contract:

- It is a class that receives the shared LLM (and any tools it needs).
- Each step is a **node**: a method that takes the shared `AgentState`
  and returns a dict with only the keys it updates.
- It never calls other agents directly — `graph.py` decides the order
  by wiring nodes with edges. That keeps agents decoupled and testable.

## Current

| Agent | File | Nodes | Reads | Writes |
|---|---|---|---|---|
| Research | `research_agent.py` | planner → researcher → synthesizer | `topic` | `sub_questions`, `sources`, `findings`, `report` |

## Planned (roadmap)

| Agent | Job | Would read | Would write |
|---|---|---|---|
| Critic | Check the report: unsupported claims, missing citations, gaps. Send it back to the researcher if weak (conditional edge / loop in LangGraph). | `report`, `sources` | `critique`, `needs_more_research` |
| Writer | Turn the report into a blog post / LinkedIn post / summary in a chosen tone. | `report` | `article` |
| Coder | Write and run Python to analyse numbers found during research (charts, comparisons). | `findings` | `code_results` |
| Supervisor | An LLM router that decides which agent runs next instead of a fixed pipeline. | whole state | routing decision |

To add one: create `agents/<name>_agent.py`, add its keys to
`state.py`, register it in `agents/__init__.py`, and wire its nodes
in `graph.py`.
