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
| Critic | `critic_agent.py` | critic | `report`, `findings`, `sub_questions` | `critique`, `verdict`, `revision_count` |

## Planned (roadmap)

| Agent | Job | Would read | Would write |
|---|---|---|---|
| Writer | Turn the report into a blog post / LinkedIn post / summary in a chosen tone. | `report` | `article` |
| Coder | Write and run Python to analyse numbers found during research (charts, comparisons). | `findings` | `code_results` |
| Supervisor | An LLM router that decides which agent runs next instead of a fixed pipeline. | whole state | routing decision |

The critic loop: `graph.py` routes on the critic's `verdict` with a
conditional edge — approved (or `revision_count` hits
`max_revisions`, default 2) ends the graph; `needs_revision` loops
back to the researcher with the critic's `extra_queries`, and the
synthesizer rewrites using `revision_instructions`.

To add one: create `agents/<name>_agent.py`, add its keys to
`state.py`, register it in `agents/__init__.py`, and wire its nodes
in `graph.py`.
