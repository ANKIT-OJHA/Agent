"""Registry/description routing tests. Run: python tests/test_registry_routing.py

Ankit (2026-12-22): "agents me description hote hai, jab kuch bhi
pucha jayega to wo agent ke description pe route hoga, jaise tumhara
system prompt hai — agents, tools aur different description diya gaya
hai tumhe, same usi tarah ka."

Mock supervisor LLM simulates reading the registry descriptions in
its system prompt and choosing agents by description match (it
literally searches the prompt for the capability phrase). No intent
categories anywhere: the prompt must not contain them, and a newly
registered agent must route + execute with zero routing code change.
"""
import json, os, re, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agents.registry import AgentCard, default_registry
from llm import route_request, router_system_prompt
from personal_graph import PersonalAgent

SCRIPT = ("Brave Little Elephant\nHook: haathi jungle bachayega? "
          "Kids animal moral stories mehnat sikhati hain [1]. "
          "Animal moral stories madad sikhate hain [2]. Payoff!")
SOURCES = [
    {"title": "Kids animal moral stories", "url": "https://example.com/1",
     "snippet": "kids animal moral stories mehnat"},
    {"title": "Animal moral stories", "url": "https://example.com/2",
     "snippet": "animal moral stories madad sikhate hain"},
    {"title": "Hindi moral stories kids",
     "url": "https://youtube.com/watch?v=3",
     "snippet": "hindi moral stories kids animal moral stories"},
]

class Resp:
    def __init__(self, c): self.content = c

def pick_by_description(system, phrase):
    """Find the agent whose registry description in the prompt
    contains `phrase` — routing by description, as the LLM would."""
    for name, desc in re.findall(r"- (\w+): ([^\n]+)", system):
        if phrase.lower() in desc.lower():
            return name
    return None

class DescriptionRouterLLM:
    def __init__(self):
        self.roles = []
        self.router_prompts = []
    def invoke(self, messages):
        system, user = messages[0].content, messages[1].content
        low = user.lower().split("user message:")[-1].strip()
        if "AVAILABLE AGENTS" in system:
            self.roles.append("router")
            self.router_prompts.append(system)
            def plan(agents, conf=0.95, **kw):
                return Resp(json.dumps(
                    {"action": "delegate", "agents": agents,
                     "confidence": conf, "reason": "description match",
                     "understood": low[:80], "reply": "", **kw}))
            # Poet only exists if registered (description in prompt).
            poet = pick_by_description(system, "original poem")
            if poet and ("kavita" in low or "poem" in low):
                return plan([poet])
            if "capability" in low or "kya kar sakte" in low:
                return plan(["supervisor"], asks_capabilities=True,
                            )
            if low in ("hello", "helllo ji", "namaste"):
                return Resp(json.dumps(
                    {"action": "delegate", "agents": ["supervisor"],
                     "confidence": 0.96, "reason": "small talk",
                     "understood": "greeting",
                     "reply": "Namaste! Main theek hoon, aap kaise hain?"}))
            if "rag kya hai" in low:
                return plan([pick_by_description(
                    system, "general knowledge")])
            if "vedio" in low or ("video" in low and "script" in low):
                return plan([pick_by_description(
                    system, "animated video")], uses_prior_work=True)
            if "review" in low and "isko" in low:
                return plan([pick_by_description(
                    system, "authenticity review"), "judge"],
                    uses_prior_work=True)
            if "chhota kar" in low:
                return plan([pick_by_description(
                    system, "revises an existing stored script")],
                    uses_prior_work=True)
            if "script dikhao" in low:
                return plan(["supervisor"], show_existing_work=True)
            if low in ("hjghg", "kuch bhi"):
                return Resp(json.dumps(
                    {"action": "ask", "agents": [], "confidence": 0.9,
                     "reason": "no subject", "understood": "",
                     "reply": ""}))
            # Anything else with a subject: research pipeline composed
            # from descriptions (evidence -> draft -> review -> judge).
            agents = [pick_by_description(system, "breaks a delegated"),
                      pick_by_description(system, "current/external evidence"),
                      pick_by_description(system, "chooses ONE specific"),
                      pick_by_description(system, "hook-first script"),
                      pick_by_description(system, "authenticity review"),
                      pick_by_description(system, "scores a reviewed draft")]
            return plan([a for a in agents if a],
                        account_creation=("kholo" in low or "banao" in low
                                          and "channel" in low))
        if "orchestrator" in system:
            self.roles.append("orchestrator")
            return Resp('{"task_type":"video_topic","goal":"g","tasks":[],'
                        '"eval_criteria":["sourced"]}')
        if "search query" in system:
            self.roles.append("research")
            return Resp("kids animal moral stories")
        if "pick ONE" in system:
            self.roles.append("topic_picker")
            return Resp('{"picked_topic":"Brave Little Elephant",'
                        '"why":"trend [1]","backup_topics":[]}')
        if "script writer" in system:
            self.roles.append("script_writer")
            return Resp(SCRIPT)
        if "independent review agent" in system.lower():
            self.roles.append("review")
            blocks = user.split("Claim ")[1:]
            out = []
            for i, block in enumerate(blocks, 1):
                claim = block.split("\n")[0]
                out.append({"i": i, "reason": "ok",
                            "verdict": "supported" if "[" in claim
                            else "not_factual"})
            return Resp(json.dumps({"claims": out}))
        if "judge" in system.lower():
            self.roles.append("judge")
            return Resp('{"scores":[{"criterion":"a","score":9,'
                        '"reason":"ok"}],"feedback":""}')
        if "Answer briefly" in system:
            return Resp("RAG matlab retrieval ke saath jawab.")
        return Resp("ok")

def make_agent(registry=None, **kw):
    llm = DescriptionRouterLLM(); searches = []
    def search(q, n=4):
        searches.append(q); return SOURCES
    return PersonalAgent(llm=llm, search_fn=search,
                         registry=registry, **kw), llm, searches

def test_prompt_is_registry_descriptions_no_categories():
    registry = default_registry()
    p = router_system_prompt(registry)
    for card in registry.cards():
        assert card.name in p and card.description in p
        for cap in card.capabilities:
            assert cap in p
    # No hardcoded intent taxonomy in the routing prompt.
    for banned in ("research_task", "followup_", "direct_question",
                   "intent classifier", "Categories:"):
        assert banned not in p, banned
    # Registering an agent changes the prompt automatically.
    registry.register(AgentCard(
        name="poet", description="Writes an original poem on a theme.",
        capabilities=("poetry writing",), inputs=("theme",),
        outputs=("poem",), produces=("draft", "report")))
    p2 = router_system_prompt(registry)
    assert "poet" in p2 and "original poem" in p2
    assert "poet" in registry.capability_reply()

def test_diverse_requests_route_by_description():
    agent, llm, searches = make_agent()
    out = agent.run("hello", thread_id="d1")
    assert out["route_plan"] == ["supervisor"] and not out["delegated"]
    out = agent.run("hi whats your capability", thread_id="d1")
    assert out["route_plan"] == ["supervisor"]
    assert "research —" in out["report"] and "video —" in out["report"]
    out = agent.run("RAG kya hai?", thread_id="d1")
    assert out["route_plan"] == ["direct_answer"] and not searches
    out = agent.run("hjghg", thread_id="d2")
    assert out["interrupted"] and not out["delegated"]
    out = agent.run("kids channel ke liye video topic chahiye",
                    thread_id="d3")
    assert out["route_plan"] == ["orchestrator", "research",
                                 "topic_picker", "script_writer",
                                 "review", "judge"], out["route_plan"]
    assert out["delegated"] and out["sources"] and searches
    # The prompt the router actually received was not truncated:
    # every agent description reached it.
    sent = llm.router_prompts[-1]
    for card in default_registry().cards():
        assert card.description in sent, card.name

def test_followup_video_and_review_use_stored_state():
    with tempfile.TemporaryDirectory() as td:
        agent, llm, searches = make_agent(video_output_dir=td)
        out = agent.run("kids channel ke liye video topic chahiye",
                        thread_id="f1")
        assert out["script"] == SCRIPT
        llm.roles.clear(); searches.clear()
        out = agent.run("iss script ka use krke vedio bano animetated",
                        thread_id="f1")
        assert out["route_plan"] == ["video"], out["route_plan"]
        assert "script_writer" not in llm.roles and searches == []
        assert out["video"]["script"] == SCRIPT
        assert out["video"]["scenes"]
        llm.roles.clear()
        out = agent.run("isko review karo", thread_id="f1")
        assert out["route_plan"] == ["review", "judge"]
        assert "script_writer" not in llm.roles and searches == []
        out = agent.run("script dikhao", thread_id="f1")
        assert out["route_plan"] == ["supervisor"]
        assert SCRIPT in out["report"]

def test_new_agent_routes_without_code_change():
    registry = default_registry()
    calls = []
    def poet(state):
        calls.append(state["topic"])
        poem = "Baarish aayi, boondein gaayein,\nmitti ki khushboo laayein."
        return {"draft": poem, "report": poem, "reply": poem,
                "last_action": "poet"}
    # ONLY registration: no routing/graph code changes.
    registry.register(AgentCard(
        name="poet",
        description="Writes an original poem/kavita on a given theme "
                    "in the user's language. Pick it for poetry "
                    "requests; it needs no research or sources.",
        capabilities=("original poem writing",),
        inputs=("theme",), outputs=("poem",),
        produces=("draft", "report")), handler=poet)
    agent, llm, searches = make_agent(registry=registry)
    out = agent.run("mujhe baarish par ek kavita likh do",
                    thread_id="poet-1")
    assert out["route_plan"] == ["poet"], out["route_plan"]
    assert calls and "kavita" in calls[0]
    assert "Baarish aayi" in out["report"]
    assert searches == [] and "research" not in llm.roles
    # Capability answer mentions the new agent automatically.
    out = agent.run("hi whats your capability", thread_id="poet-1")
    assert "poet" in out["report"]
    # Without registration, the same request cannot route to poet.
    plan = route_request("mujhe baarish par ek kavita likh do",
                         default_registry(),
                         llm=DescriptionRouterLLM())
    assert "poet" not in plan["agents"]

def test_gates_video_needs_approved_script():
    # Video plan with no stored script -> ask + pending remembered.
    with tempfile.TemporaryDirectory() as td:
        agent, llm, searches = make_agent(video_output_dir=td)
        out = agent.run("iss script ka vedio banao", thread_id="g1")
        assert out["interrupted"] and out["pending_agents"] == ["video"]
        out2 = agent.resume(
            "g1", "kids channel ke liye video topic chahiye")
        assert out2["video"]["scenes"]
        assert out2["video"]["script"] == out2["script"]

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
    print("ALL REGISTRY ROUTING TESTS PASS")
