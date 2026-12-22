"""Agent registry — routing by DESCRIPTION, not by intent categories.

Ankit (2026-12-22): "agents me description hote hai, jab kuch bhi
pucha jayega to wo agent ke description pe route hoga, jaise tumhara
system prompt hai — agents, tools aur different description diya gaya
hai tumhe, same usi tarah ka."

So every agent is an AgentCard: name + description + capabilities +
inputs/outputs + what state it requires/produces. The supervisor's
system prompt is GENERATED from this registry (like a system prompt
listing tools with descriptions) and the supervisor LLM picks the
agent(s)/pipeline whose description matches the request. There is no
hardcoded intent taxonomy and no word-list routing: adding an agent
= registering a card (+ its handler); the supervisor sees it in the
next prompt and the graph can execute it, no routing code changes.

Deterministic code keeps only what must not depend on a model:
empty input, obvious injection/secret requests, plan validation
(only registered agents), and gates declared on the cards
(e.g. video requires a review-approved script).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AgentCard:
    """One agent's public description — the routing surface.

    name:         unique id the supervisor returns in its plan.
    description:  what this agent is for, written for the routing LLM
                  (when to pick it, when not to). This is the ONLY
                  thing routing judgement is based on.
    capabilities: short bullet abilities (also shown to the user when
                  they ask what the system can do).
    inputs:       what it consumes (human-readable, for the router).
    outputs:      what it produces.
    requires:     state keys that must already exist (or be produced
                  by an earlier agent in the same plan) before it can
                  run. The supervisor prompt shows these, and code
                  enforces them as a gate.
    produces:    state keys it writes (lets code check a plan can
                  actually feed the next agent).
    limitations:  honest limits, shown to router and user.
    handler:      callable(state)->dict executing the agent in a
                  graph; None for agents the supervisor itself
                  fulfils (itself, direct answer) or that a graph
                  binds later via bind().
    """
    name: str
    description: str
    capabilities: tuple = ()
    inputs: tuple = ()
    outputs: tuple = ()
    requires: tuple = ()
    produces: tuple = ()
    limitations: str = ""
    handler: object = field(default=None, compare=False, repr=False)

    def describe(self) -> str:
        lines = [f"- {self.name}: {self.description}"]
        if self.capabilities:
            lines.append("  capabilities: " + "; ".join(self.capabilities))
        if self.inputs:
            lines.append("  inputs: " + ", ".join(self.inputs))
        if self.outputs:
            lines.append("  outputs: " + ", ".join(self.outputs))
        if self.requires:
            lines.append("  requires existing state: "
                         + ", ".join(self.requires))
        if self.limitations:
            lines.append(f"  limitations: {self.limitations}")
        return "\n".join(lines)


class AgentRegistry:
    """Ordered collection of AgentCards; the single source of truth
    for who exists and what each agent does."""

    def __init__(self, cards=()):
        self._cards = {}
        for card in cards:
            self.register(card)

    def register(self, card: AgentCard, handler=None) -> AgentCard:
        """Add/replace an agent. This is ALL it takes for the
        supervisor to start routing to it: its description appears
        in the next routing prompt automatically."""
        if handler is not None:
            card = AgentCard(**{**card.__dict__, "handler": handler})
        self._cards[card.name] = card
        return card

    def bind(self, name: str, handler) -> None:
        """Attach a graph-specific handler to an existing card."""
        card = self._cards[name]
        self._cards[name] = AgentCard(**{**card.__dict__,
                                         "handler": handler})

    def get(self, name: str) -> AgentCard | None:
        return self._cards.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._cards

    def names(self) -> list:
        return list(self._cards)

    def cards(self) -> list:
        return list(self._cards.values())

    def copy(self) -> "AgentRegistry":
        return AgentRegistry(self.cards())

    def describe_for_prompt(self) -> str:
        """The agents section of the supervisor's system prompt —
        generated from the cards, never hand-maintained."""
        return ("AVAILABLE AGENTS (route by these descriptions):\n"
                + "\n".join(c.describe() for c in self.cards()))

    def capability_reply(self) -> str:
        """Truthful 'what can you do' answer, generated from the
        same descriptions the router sees — a new agent appears
        here automatically, abilities are never invented."""
        lines = ["Main aapka multi-agent personal assistant hoon. "
                 "Mere agents ye kaam kar sakte hain:"]
        for i, card in enumerate(self.cards(), 1):
            caps = "; ".join(card.capabilities) or card.description
            lines.append(f"{i}. {card.name} — {caps}")
            if card.limitations:
                lines.append(f"   (limit: {card.limitations})")
        lines.append(
            "Isi conversation ka kaam yaad rehta hai — purani script "
            "par video/review/badlav bolne par wahi script use hogi, "
            "nayi research/script nahi banegi. Main internet par kuch "
            "post/upload nahi karta, aur bina sources ke current "
            "facts invent nahi karta. Koi topic dijiye, shuru karte "
            "hain!")
        return "\n".join(lines)


def default_registry(include_topic_picker: bool = True) -> AgentRegistry:
    """The built-in agents. Descriptions are written for the routing
    LLM: what the agent does, what it needs, what it must not be
    used for. No example user phrasings, no domain specifics."""
    cards = [
        AgentCard(
            name="supervisor",
            description=(
                "The assistant itself, answering conversationally "
                "without delegating: greetings and small talk, "
                "questions about what this system/agents can do, and "
                "showing/repeating work already produced in this "
                "conversation. Pick ONLY this when no other agent's "
                "work is needed."),
            capabilities=(
                "greeting/small-talk replies",
                "explain system capabilities from agent descriptions",
                "show existing work from this conversation"),
            inputs=("user message", "conversation state"),
            outputs=("chat reply",),
            produces=("reply",),
        ),
        AgentCard(
            name="direct_answer",
            description=(
                "Answers a question directly from general knowledge "
                "when no current/external facts, prices, trends or "
                "sourced evidence are needed (concepts, definitions, "
                "how something works, stable comparisons). Do NOT "
                "pick it when the answer depends on outside/current "
                "information — that is the research agent's job."),
            capabilities=("direct general-knowledge answers",),
            inputs=("user question",),
            outputs=("answer",),
            produces=("reply", "draft", "report"),
            limitations="no live/external facts; says so when unsure",
        ),
        AgentCard(
            name="orchestrator",
            description=(
                "Breaks a delegated multi-step task into worker "
                "assignments and writes checkable eval criteria for "
                "the judge. It never does the work itself. Put it "
                "first when a task needs research followed by "
                "writing/review, so the work is planned and judged "
                "against criteria."),
            capabilities=("task breakdown", "eval criteria"),
            inputs=("user task",),
            outputs=("task plan", "eval criteria"),
            produces=("goal", "tasks", "eval_criteria", "task_type"),
        ),
        AgentCard(
            name="research",
            description=(
                "Gathers current/external evidence: searches web, "
                "news and social/video platforms for facts, prices, "
                "trends and what people are discussing; drops "
                "irrelevant hits; returns cited sources and "
                "findings. Pick it whenever the result must be "
                "grounded in outside information, and before "
                "script_writer when a draft needs evidence."),
            capabilities=(
                "platform/web/news research with sources",
                "trend and current-fact gathering",
                "relevance filtering of search results"),
            inputs=("topic/task",),
            outputs=("sources with citations", "findings"),
            produces=("sources", "findings"),
            limitations="only relevant sources are kept; abstains "
                        "rather than inventing when none are found",
        ),
    ]
    if include_topic_picker:
        cards.append(AgentCard(
            name="topic_picker",
            description=(
                "Chooses ONE specific topic/option from research "
                "findings, with reasons and backups, when the user "
                "asked for ideas/options or what to make/do next. "
                "Needs research findings first."),
            capabilities=("pick best topic/option from evidence",
                          "backup options with reasons"),
            inputs=("research findings", "user request"),
            outputs=("picked topic", "backups"),
            requires=("sources",),
            produces=("picked_topic", "backup_topics"),
        ))
    cards += [
        AgentCard(
            name="script_writer",
            description=(
                "Writes the draft: a hook-first script, report or "
                "final answer, using ONLY the research findings and "
                "citing sources; also revises an existing stored "
                "script when the user asks to change/shorten/"
                "rewrite it (same script, feedback applied — never "
                "a new subject unless the user gave one). Needs "
                "sources; without evidence it abstains."),
            capabilities=(
                "hook-first script/report drafting with citations",
                "revise existing script from feedback"),
            inputs=("findings/sources or stored script",
                    "user request/feedback"),
            outputs=("script/draft",),
            requires=("sources",),
            produces=("script", "draft"),
            limitations="facts only from cited sources",
        ),
        AgentCard(
            name="review",
            description=(
                "Independent authenticity review of an existing "
                "draft/script: re-checks every claim against its "
                "cited source, flags invented/unsupported/badly-"
                "cited claims and removes them, scores credibility "
                "from source quality/freshness. Pick it when the "
                "user asks to verify/check existing work, and "
                "always after script_writer before a draft is "
                "trusted or turned into video. Needs a stored "
                "script and its sources."),
            capabilities=(
                "claim-by-claim source verification",
                "unsupported/invented claim removal",
                "credibility scoring"),
            inputs=("stored script", "stored sources"),
            outputs=("review verdict", "cleaned script", "claims"),
            requires=("script", "sources"),
            produces=("review", "claims", "credibility"),
        ),
        AgentCard(
            name="judge",
            description=(
                "Scores a reviewed draft against the orchestrator's "
                "eval criteria and decides approved vs needs "
                "revision. It cannot overrule a failed review. "
                "Internal quality gate after review; the user never "
                "needs to ask for it directly."),
            capabilities=("eval scoring", "approve/revise decision"),
            inputs=("draft", "review", "eval criteria"),
            outputs=("judgement", "verdict"),
            requires=("review",),
            produces=("judgement", "verdict"),
        ),
        AgentCard(
            name="video",
            description=(
                "Turns an existing review-approved script into a "
                "proper animated video: scene breakdown from the "
                "script, animated clips (never a static photo with "
                "audio), assembly with captions/voiceover, and "
                "motion/sync verification. Pick it when the user "
                "asks for a video/animation of work already done, "
                "or as the last step of a pipeline whose script "
                "will be written and reviewed first. It must never "
                "invent a new script."),
            capabilities=(
                "animated video from approved script",
                "scene pack when no video provider is configured",
                "motion/caption/audio verification"),
            inputs=("review-approved stored script",),
            outputs=("animated video or scene pack",),
            requires=("script", "review"),
            produces=("video",),
            limitations="only review-approved scripts; without a "
                        "configured provider it returns a scene pack "
                        "and says generation is pending",
        ),
    ]
    return AgentRegistry(cards)
