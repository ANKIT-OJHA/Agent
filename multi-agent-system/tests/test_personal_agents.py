"""Personal agent tests with a scripted fake LLM (no keys/network)."""
import json, sys, types
sys.path.insert(0, ".")
# Stub llm.ask_llm behaviour is provided by fake llm objects below via
# monkeypatching each agent module's ask_llm.
import agents.orchestrator as orch_mod
import agents.workers as workers_mod
import agents.verifier as verifier_mod
import agents.judge as judge_mod

def fake_ask(system, user):
    if "orchestrator" in system:
        return json.dumps({"task_type": "video_topic", "goal": "g",
            "tasks": [{"worker": "platform_research", "instruction": "search"}],
            "eval_criteria": ["specific", "sourced"]})
    if "search query" in system: return "kids youtube topics india"
    if "pick ONE" in system:
        return json.dumps({"picked_topic": "Cheenti aur Tidda", "why": "[1]", "backup_topics": ["Bandar"]})
    if "script writer" in system: return "Hook! script body [1] [2] " * 20
    if "verify a draft" in system: return json.dumps({"passed": True, "issues": []})
    if "credibility" in system: return json.dumps({"unsupported_claims": []})
    if "strict judge" in system:
        return json.dumps({"scores": [{"criterion": "specific", "score": 8, "reason": "ok"},
                                      {"criterion": "sourced", "score": 8, "reason": "ok"}], "feedback": ""})
    return "{}"

for mod in (orch_mod, workers_mod, verifier_mod, judge_mod):
    mod.ask_llm = lambda llm, system, user: fake_ask(system, user)

def fake_search(query, n):
    return [{"title": f"Kids topic {query}", "url": f"https://example.com/{abs(hash(query))%9999}",
             "snippet": "kids youtube hindi moral story"}]

def test_orchestrator_breakdown_and_evals():
    out = orch_mod.OrchestratorAgent(None).orchestrate({"topic": "kids video topic"})
    assert out["task_type"] == "video_topic" and out["tasks"] and len(out["eval_criteria"]) == 2

def test_orchestrator_fallback_on_garbage():
    orch_mod.ask_llm = lambda llm, s, u: "not json"
    out = orch_mod.OrchestratorAgent(None).orchestrate({"topic": "youtube video topic chahiye"})
    assert out["task_type"] == "video_topic" and len(out["eval_criteria"]) >= 3
    orch_mod.ask_llm = lambda llm, system, user: fake_ask(system, user)

def test_platform_research_queries_all_platforms():
    queries = []
    def spy(q, n): queries.append(q); return fake_search(q, n)
    out = workers_mod.WorkerAgents(None, search_fn=spy).platform_research({"topic": "kids channel topic"})
    joined = " ".join(queries)
    assert "site:x.com" in joined and "site:youtube.com" in joined and "site:instagram.com" in joined
    assert out["sources"]

def test_judge_never_passes_unparseable():
    judge_mod.ask_llm = lambda llm, s, u: "garbage"
    out = judge_mod.JudgeAgent(None).judge({"eval_criteria": ["x"], "draft": "d",
        "verification": {"passed": True}, "credibility": {"score": 10}, "revision_count": 0})
    assert out["verdict"] == "needs_revision"
    judge_mod.ask_llm = lambda llm, system, user: fake_ask(system, user)

def test_full_personal_graph():
    from personal_graph import run_personal_task
    final = run_personal_task("mujhe kids youtube video topic chahiye",
                              llm=object(), search_fn=fake_search)
    assert final["picked_topic"] == "Cheenti aur Tidda"
    assert final["verification"]["passed"] and final["credibility"]["score"] >= 5
    assert final["judgement"]["average"] == 8.0 and final["verdict"] == "approved"
