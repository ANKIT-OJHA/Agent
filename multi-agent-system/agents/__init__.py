"""Agents package.

Routing is by DESCRIPTION: agents/registry.py holds an AgentCard
(name, description, capabilities, inputs/outputs, requirements) for
every agent; the supervisor LLM reads those descriptions in its
system prompt and returns a plan of agents. Registering a new card
(+ handler) is all it takes for it to be routed to and executed.

Legacy research/critic agents (graph.py) are kept below.
"""

from agents.critic_agent import CriticAgent
from agents.registry import AgentCard, AgentRegistry, default_registry
from agents.research_agent import ResearchAgent

# name -> agent class. graph.py builds the agents it needs from here.
AGENT_REGISTRY = {
    ResearchAgent.name: ResearchAgent,
    CriticAgent.name: CriticAgent,
}

__all__ = ["AGENT_REGISTRY", "AgentCard", "AgentRegistry",
           "default_registry", "CriticAgent", "ResearchAgent"]
