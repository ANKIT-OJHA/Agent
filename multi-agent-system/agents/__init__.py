"""Agent registry.

Each agent is a class whose methods are LangGraph nodes
(state in -> partial state update out). Register new agents here
and wire their nodes in graph.py.

Current agents:
    research  -> agents/research_agent.py   (planner, researcher, synthesizer)
    critic    -> agents/critic_agent.py     (reviews report, verdict + loop)

Planned agents (see agents/README.md):
    writer    -> turns a report into a polished article / post
    coder     -> writes and runs code to analyse data found by research
    supervisor-> LLM router that picks the next agent dynamically
"""

from agents.critic_agent import CriticAgent
from agents.research_agent import ResearchAgent

# name -> agent class. graph.py builds the agents it needs from here.
AGENT_REGISTRY = {
    ResearchAgent.name: ResearchAgent,
    CriticAgent.name: CriticAgent,
}

__all__ = ["AGENT_REGISTRY", "CriticAgent", "ResearchAgent"]
