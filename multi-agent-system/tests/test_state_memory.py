"""Conversation state/memory tests (Ankit defect, 2026-12-22).

Exact defect: kids script 'Brave Little Elephant Saves the Forest'
bani, phir Ankit ne bola 'iss script ka use krke vedio bano
animetated' — system bhool gaya, nayi research karke Goa travel
script invent kar diya aur script paste karne ko bola.

Fix jo ye tests pakadte hain:
  - ek thread_id = memory: topic/sources/script/review/video persist
  - follow-up video/review stored script reuse kare, script-writer
    aur research dobara NA chale, koi travel hallucination nahi
  - naya topic purane artifacts reset kare
  - ambiguous 'wahi wala kar do' -> poochhe, guess na kare
  - script hi nahi hai to topic poochhe, pending video yaad rakhe
  - greeting stored script na mitaye
  - sqlite checkpoint restart ke baad bhi yaad rakhe
  - ek kamzor source ([1] Home-YouTube) review mein flag ho
Run: python tests/test_state_memory.py
"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from personal_graph import PersonalAgent
from agents.review_agent import ReviewAgent
from llm import CAPABILITY_REPLY
from ui_format import format_result

ELEPHANT_SCRIPT = (
    "Brave Little Elephant Saves the Forest\n"
    "Hook: Chhota haathi jungle ko kaise bachayega? "
    "Kids animal moral stories mein mehnat aur himmat sikhti hai [1]. "
    "Animal moral stories bacchon ko doston ki madad sikhate hain [2]. "
    "Hindi moral stories kids channel par chalti hain [3]. "
    "Payoff: Haathi ne sabko bacha liya!")

SOURCES = [
    {"title": "Kids animal moral stories Hindi",
     "url": "https://youtube.com/watch?v=1",
     "snippet": "hindi kids animal moral stories mehnat himmat"},
    {"title": "Animal moral stories for children",
     "url": "https://example.com/2",
     "snippet": "animal moral stories bacchon madad doston"},
    {"title": "Hindi moral stories kids", "url": "https://example.com/3",
     "snippet": "hindi moral stories kids channel"},
]

class Resp:
    def __init__(self, c): self.content = c

class CountingLLM:
    """Mock LLM; roles record karta hai taaki 'script dobara bana'
    pakda ja sake. Classifier context-aware hai jaise asli LLM."""
    def __init__(self):
        self.roles = []
    def invoke(self, messages):
        system, user = messages[0].content, messages[1].content
        low = user.lower()
        msg = low.split("user message:")[-1]
        if "AVAILABLE AGENTS" in system:
            self.roles.append("router")
            if "vedio" in msg or ("video" in msg and
                                  ("is script" in msg or "iss script" in msg)):
                return Resp('{"action":"delegate","agents":["video"],"uses_prior_work":true,"confidence":0.95,'
                            '"reason":"stored script ka video","reply":""}')
            if "review" in msg and ("isko" in msg or "script" in msg):
                return Resp('{"action":"delegate","agents":["review","judge"],"uses_prior_work":true,"confidence":0.95,'
                            '"reason":"stored script review","reply":""}')
            if "wahi wala kar do" in msg:
                return Resp('{"action":"ask","agents":[],"confidence":0.3,'
                            '"reason":"ambiguous","reply":""}')
            if "capability" in msg:
                return Resp('{"action":"delegate","agents":["supervisor"],"asks_capabilities":true,"confidence":0.96,'
                            '"reason":"cap","reply":""}')
            if "topic" in msg or "research" in msg or "kids" in msg \
                    or "space" in msg:
                return Resp('{"action":"delegate","agents":["orchestrator","research","topic_picker","script_writer","review","judge","video"],"confidence":0.93,'
                            '"reason":"task","reply":""}')
            return Resp('{"action":"delegate","agents":["supervisor"],"confidence":0.95,'
                        '"reason":"greet","reply":"Namaste!"}')
        if "orchestrator" in system:
            self.roles.append("orchestrator")
            return Resp('{"task_type":"video_topic","goal":"g","tasks":[],'
                        '"eval_criteria":["sourced"]}')
        if "search query" in system:
            self.roles.append("platform_research")
            return Resp("kids animal moral stories hindi")
        if "pick ONE" in system:
            self.roles.append("topic_picker")
            return Resp('{"picked_topic":"Brave Little Elephant Saves '
                        'the Forest","why":"trend [1]","backup_topics":[]}')
        if "script writer" in system:
            self.roles.append("script_writer")
            return Resp(ELEPHANT_SCRIPT)
        if "independent review agent" in system.lower():
            self.roles.append("review")
            blocks = user.split("Claim ")[1:]
            out = []
            for i, block in enumerate(blocks, 1):
                claim = block.split("\n")[0]
                # Title/hook/payoff story lines = not_factual;
                # cited factual claims = supported (snippet check).
                verdict = "supported" if "[" in claim else "not_factual"
                out.append({"i": i, "verdict": verdict, "reason": "ok"})
            return Resp(json.dumps({"claims": out}))
        if "judge" in system.lower():
            self.roles.append("judge")
            return Resp('{"scores":[{"criterion":"a","score":9,'
                        '"reason":"ok"}],"feedback":""}')
        return Resp("ok")

def make_agent(**kw):
    llm = CountingLLM(); searches = []
    def search(q, n=4):
        searches.append(q); return SOURCES
    return PersonalAgent(llm=llm, search_fn=search, **kw), llm, searches

def elephant_turn(agent, thread="t-elephant"):
    out = agent.run("kids channel ke liye video topic aur script chahiye",
                    thread_id=thread)
    assert "haathi" in out["script"].lower(), out.get("script")
    assert out["review"]["verdict"] == "approved", out["review"]
    assert out["artifact"]["title"].startswith("Brave Little Elephant")
    return out

def test_exact_elephant_followup_video_reuses_script():
    with tempfile.TemporaryDirectory() as td:
        agent, llm, searches = make_agent(video_output_dir=td)
        elephant_turn(agent)
        llm.roles.clear(); searches.clear()
        out = agent.run("iss script ka use krke vedio bano animetated",
                        thread_id="t-elephant")
        # Wahi script, video agent, nayi research/script bilkul nahi.
        assert out["intent"] == "followup_video", out["intent"]
        assert out["route"] == "delegate"
        assert out["route_plan"] == ["video"]
        assert "script_writer" not in llm.roles, llm.roles
        assert "orchestrator" not in llm.roles and searches == []
        stored = out["script"]
        assert "haathi" in stored.lower()
        video = out["video"]
        assert video["script"] == stored  # exact stored script reuse
        assert video["scenes"], video
        scene_text = " ".join(s["voiceover"] for s in video["scenes"])
        assert "haathi" in scene_text.lower()
        for junk in ("goa", "travel", "paste", "pricing", "platform"):
            assert junk not in (out["reply"] + scene_text).lower(), junk
        view = format_result(out)
        assert "Brave Little Elephant" in (view["context"] or "")

def test_followup_review_reuses_script():
    agent, llm, searches = make_agent()
    elephant_turn(agent, "t-review")
    llm.roles.clear(); searches.clear()
    out = agent.run("isko review karo", thread_id="t-review")
    assert out["intent"] == "followup_review"
    assert "review" in llm.roles
    assert "script_writer" not in llm.roles and searches == []
    assert "haathi" in out["script"].lower()
    assert out["review"]["verdict"] == "approved"
    assert "Review ho gaya" in format_result(out)["reply"]

def test_greeting_does_not_erase_stored_script():
    agent, llm, searches = make_agent()
    elephant_turn(agent, "t-greet")
    out = agent.run("hello", thread_id="t-greet")
    assert out["intent"] == "greeting" and not out["delegated"]
    assert out["script"] == ELEPHANT_SCRIPT       # memory salamat
    assert out["sources"] and out["review"]
    view = format_result(out)
    assert view["clean"] and "Elephant" not in view["reply"]
    assert "Brave Little Elephant" in (view["context"] or "")

def test_new_topic_resets_artifacts():
    agent, llm, searches = make_agent()
    elephant_turn(agent, "t-new")
    out = agent.run("space research par naya topic chahiye",
                    thread_id="t-new")
    assert out["intent"] == "research_task" and out["delegated"]
    assert out["artifact_topic"].startswith("space research")
    assert "script_writer" in llm.roles  # naya topic = nayi script
    # Supervisor delegate par purane artifacts clear karta hai:
    from agents.supervisor import SupervisorAgent
    llm2 = CountingLLM()
    dec = SupervisorAgent(llm2).decide({
        "topic": "space research par naya topic chahiye",
        "script": ELEPHANT_SCRIPT, "sources": SOURCES,
        "review": {"verdict": "approved"}, "video": {"scenes": [1]}})
    assert dec["route"] == "delegate"
    assert dec["script"] == "" and dec["sources"] == []
    assert dec["review"] == {} and dec["video"] == {}

def test_ambiguous_followup_asks_not_guesses():
    agent, llm, searches = make_agent()
    elephant_turn(agent, "t-amb")
    llm.roles.clear(); searches.clear()
    out = agent.run("wahi wala kar do", thread_id="t-amb")
    assert out["interrupted"] and out["needs_user_input"]
    assert "script_writer" not in llm.roles and searches == []
    assert "haathi" in out["script"].lower()

def test_no_script_followup_asks_and_remembers():
    with tempfile.TemporaryDirectory() as td:
        agent, llm, searches = make_agent(video_output_dir=td)
        out = agent.run("iss script ka use krke vedio bano animetated",
                        thread_id="t-none")
        assert out["interrupted"] and out["needs_user_input"]
        assert "koi script bani hi nahi" in out["question_for_user"]
        assert searches == [] and "script_writer" not in llm.roles
        # Topic milte hi script + review + pending video poora ho.
        out2 = agent.resume(
            "t-none", "kids channel ke liye video topic aur script chahiye")
        assert "haathi" in out2["script"].lower()
        assert out2["video"]["scenes"], out2.get("video")
        assert out2["video"]["script"] == out2["script"]

def test_sqlite_checkpoint_survives_restart():
    with tempfile.TemporaryDirectory() as td:
        db = os.path.join(td, "state.sqlite")
        agent, llm, _ = make_agent(checkpoint_db=db,
                                   video_output_dir=td)
        elephant_turn(agent, "t-sqlite")
        # Naya process/agent, wahi DB + thread: yaad rehna chahiye.
        agent2, llm2, searches2 = make_agent(checkpoint_db=db,
                                             video_output_dir=td)
        art = agent2.get_artifact("t-sqlite")
        assert art["title"].startswith("Brave Little Elephant"), art
        out = agent2.run("iss script ka use krke vedio bano animetated",
                         thread_id="t-sqlite")
        assert out["intent"] == "followup_video"
        assert "script_writer" not in llm2.roles and searches2 == []
        assert out["video"]["script"] == out["script"]

def test_weak_single_source_flagged():
    class OkLLM:
        def invoke(self, m):
            n = m[1].content.count("Claim ")
            return Resp(json.dumps({"claims": [
                {"i": i + 1, "verdict": "supported", "reason": "ok"}
                for i in range(n)]}))
    out = ReviewAgent(OkLLM()).review({
        "draft": "Kids animal moral stories trend hain [1].",
        "sources": [{"title": "Home - YouTube",
                     "url": "https://youtube.com/",
                     "snippet": "kids animal moral stories"}]})
    assert out["credibility"]["score"] < 5, out["credibility"]
    joined = " ".join(out["review"]["issues"]
                      + out["credibility"]["issues"])
    assert "Weak" in joined and "Home - YouTube" in joined, joined

def test_capability_answer_updated():
    assert "video khud nahi banata" not in CAPABILITY_REPLY
    assert "animated video" in CAPABILITY_REPLY
    assert "video" in CAPABILITY_REPLY and "review" in CAPABILITY_REPLY

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
    print("ALL STATE MEMORY TESTS PASS")
