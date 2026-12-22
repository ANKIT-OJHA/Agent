"""Clarify-loop regression tests. Run: python tests/test_clarify_loop.py

Ankit transcript (2026-12-22):
  'kids ke liye you tube chanel banao'      -> generic Samajh nahi aaya
  'Kids chanel ke liye ache topic btao'     -> same generic clarify
Fix: GENERAL routing principles (any language/mix/typos; judge
subject + desired output; clarify only gibberish/no subject) — the
prompt must NOT contain these exact inputs or domain-specific
few-shots. Plausible request proceeds at moderate confidence, clarify
at most once with a specific understood-reflecting question, then best
interpretation proceeds. 'channel banao' = topics/script/plan help +
honest account-creation capability note.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agents.registry import default_registry
from llm import has_plausible_topic, route_request, router_system_prompt
from personal_graph import PersonalAgent

EXACT_1 = "kids ke liye you tube chanel banao"
EXACT_2 = "Kids chanel ke liye ache topic btao"

def review_reply(user):
    import json as _json
    n = user.count("Claim ")
    return _json.dumps({"claims": [{"i": i + 1, "verdict": "supported",
                                    "reason": "snippet says so"}
                                   for i in range(n)]})

class Resp:
    def __init__(self, c): self.content = c

class VariantLLM:
    """Classifier behaviour variant + downstream agents.
    mode: low_research | clarify_best | clarify_hard | confident"""
    def __init__(self, mode):
        self.mode = mode
        self.roles = []
        self.router_prompts = []
    def invoke(self, messages):
        system, user = messages[0].content, messages[1].content
        low = user.lower().split("user message:")[-1].strip()
        if "AVAILABLE AGENTS" in system:
            self.roles.append("router")
            self.router_prompts.append(system)
            if "hjghg" in low or "kuch bhi" in low:
                return Resp('{"action":"ask","agents":[],"confidence":0.9,'
                            '"reason":"no subject","understood":"",'
                            '"reply":""}')
            if self.mode == "low_research":
                return Resp('{"action":"delegate","agents":["orchestrator","research","topic_picker","script_writer","review","judge","video"],"confidence":0.4,'
                            '"reason":"kids channel topics lagta hai",'
                            '"understood":"kids channel ke liye topics",'
                            ''
                            '"account_creation":true,"reply":""}')
            if self.mode == "clarify_best":
                return Resp('{"action":"ask","agents":["orchestrator","research","topic_picker","script_writer","review","judge","video"],"confidence":0.45,'
                            '"reason":"details kam hain",'
                            '"understood":"kids channel ke liye ache topics",'
                            ''
                            '"account_creation":true,"reply":"Samajh nahi aaya"}')
            if self.mode == "clarify_hard":
                return Resp('{"action":"ask","agents":[],"confidence":0.9,'
                            '"reason":"unclear",'
                            '"understood":"kids channel se related kuch",'
                            ''
                            '"account_creation":true,'
                            '"reply":"Samajh nahi aaya, saaf likh dijiye."}')
            return Resp('{"action":"delegate","agents":["orchestrator","research","topic_picker","script_writer","review","judge","video"],"confidence":0.95,'
                        '"reason":"clear Hinglish task",'
                        '"understood":"kids channel ke liye topics/plan",'
                        ''
                        '"account_creation":true,"reply":""}')
        if "orchestrator" in system:
            self.roles.append("orchestrator")
            return Resp('{"task_type":"video_topic","goal":"g","tasks":[{"worker":"research","instruction":"s"},{"worker":"topic_picker","instruction":"p"},{"worker":"script_writer","instruction":"w"}],"eval_criteria":["sourced"]}')
        if "plan research" in system:
            self.roles.append("planner")
            return Resp('{"search_query":"kids animal moral stories hindi","sub_questions":["a","b","c"]}')
        if "search query" in system:
            self.roles.append("platform_research")
            return Resp("kids animal moral stories hindi")
        if "pick ONE" in system:
            self.roles.append("topic_picker")
            return Resp('{"picked_topic":"Cheenti aur Tidda","why":"trend [1]","backup_topics":[]}')
        if "script writer" in system or "research+script" in system:
            self.roles.append("script_writer")
            return Resp("Channel main khud create nahi kar sakta, lekin "
                        "topics/script ready hai. Hook: Cheenti ne kya "
                        "sikhaya? Kids animal moral stories trend hain [1]. "
                        "Animal moral stories mehnat sikhati hain [2]. "
                        "Hindi moral stories chalti hain [3]. Payoff!")
        if "independent review agent" in system.lower():
            self.roles.append("review"); return Resp(review_reply(user))
        if "judge" in system.lower():
            self.roles.append("judge")
            return Resp('{"scores":[{"criterion":"a","score":9,"reason":"ok"}],"feedback":""}')
        return Resp("ok")

RELEVANT = [
    {"title": "Kids animal moral stories Hindi", "url": "https://youtube.com/watch?v=1",
     "snippet": "hindi kids animal moral stories cheenti tidda"},
    {"title": "Animal moral stories for children", "url": "https://youtube.com/watch?v=2",
     "snippet": "kids animal moral stories hindi channel"},
    {"title": "Hindi moral stories kids", "url": "https://example.com/3",
     "snippet": "moral stories hindi kids animal"},
]
search = lambda q, n=4: RELEVANT

def test_prompt_is_general_not_specific():
    registry = default_registry()
    p = router_system_prompt(registry)
    # Ankit: prompts were too specific. His exact lines and the
    # kids-channel domain must NOT be baked into the prompt; routing
    # knowledge is the agent descriptions, generated from registry.
    for banned in (EXACT_1, EXACT_2, "kids", "chanel", "btao",
                   "you tube", "youtube"):
        assert banned.lower() not in p.lower(), banned
    for needle in ("any language", "mix languages", "typos",
                   "SUBJECT", "desired OUTPUT/ACTION",
                   "gibberish", "no discernible subject",
                   "account_creation", "understood",
                   "AVAILABLE AGENTS", "description"):
        assert needle in p, needle
    for card in registry.cards():
        assert card.name in p and card.description in p, card.name

def test_exact_inputs_plausible():
    assert has_plausible_topic(EXACT_1) and has_plausible_topic(EXACT_2)
    assert not has_plausible_topic("hjghg")
    assert not has_plausible_topic("kuch bhi")

def test_exact_inputs_low_confidence_research_proceeds():
    for text in (EXACT_1, EXACT_2):
        c = route_request(text, default_registry(),
                          llm=VariantLLM("low_research"))
        assert c["action"] == "delegate" and "research" in c["agents"]
        assert c["plausible"] and c["confidence"] < 0.55, (text, c)
        agent = PersonalAgent(llm=VariantLLM("low_research"), search_fn=search)
        out = agent.run(text)
        assert out["delegated"] and out["sources"], (text, out.get("reply"))
        assert not out["interrupted"]

def test_exact_inputs_clarify_hedge_best_research_proceeds():
    for text in (EXACT_1, EXACT_2):
        c = route_request(text, default_registry(),
                          llm=VariantLLM("clarify_best"))
        assert c["action"] == "delegate" and "research" in c["agents"], (text, c)
        agent = PersonalAgent(llm=VariantLLM("clarify_best"), search_fn=search)
        out = agent.run(text)
        assert out["delegated"] and out["sources"], (text, out.get("reply"))

def test_clarify_once_then_best_interpretation_no_repeat():
    # Worst case: router hard-asks both times (the transcript).
    agent = PersonalAgent(llm=VariantLLM("clarify_hard"), search_fn=search)
    out = agent.run(EXACT_1, thread_id="loop-1")
    assert out["interrupted"] and not out["delegated"]
    q = out["question_for_user"]
    # Specific: reflects understood part, NOT the generic template.
    assert "kids channel" in q, q
    assert "jaise" not in q and "RAG kya hai" not in q, q
    out2 = agent.resume("loop-1", EXACT_2)
    assert not out2["interrupted"] and out2["delegated"], out2.get("reply")
    assert out2["sources"] and out2["clarification_rounds"] == 1
    assert "Samajh nahi aaya" not in (out2.get("reply") or "")

def test_clarify_once_fresh_turn_restate_proceeds():
    # Same loop, but user restates as a fresh turn instead of resume.
    agent = PersonalAgent(llm=VariantLLM("clarify_hard"), search_fn=search)
    out = agent.run(EXACT_1, thread_id="loop-2")
    assert out["interrupted"]
    # Simulate handled-clarify state then fresh restated turn: resume
    # with gibberish-free restate is covered above; here a second
    # fresh run on same thread with overlapping topic proceeds.
    out2 = agent.run(EXACT_2, thread_id="loop-2")
    # Graph was interrupted; a fresh invoke on same thread either
    # delegates via clarify-once or resumes — never generic clarify.
    assert out2["delegated"] or not out2["interrupted"], out2.get("reply")

def test_channel_banao_account_capability_note():
    agent = PersonalAgent(llm=VariantLLM("confident"), search_fn=search)
    out = agent.run(EXACT_1, thread_id="acct-1")
    assert out["delegated"] and out["sources"]
    assert out["artifact_topic"] == EXACT_1
    assert "account" in out["topic"] and "create" in out["topic"]
    assert out["supervisor_decision"]["account_creation"] is True

def test_gibberish_and_vague_still_clarify():
    for text in ("hjghg", "kuch bhi"):
        agent = PersonalAgent(llm=VariantLLM("confident"), search_fn=search)
        out = agent.run(text, thread_id=f"gib-{text}")
        assert out["interrupted"] and not out["delegated"], text
        assert not out.get("sources")

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
    print("ALL CLARIFY-LOOP TESTS PASS")
