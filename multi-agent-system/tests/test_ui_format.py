"""UI formatting tests. Run: python tests/test_ui_format.py

Ankit's complaint: 'hello' par UI "Report taiyaar hai, orchestrator
ne kaam baanta, script writer draft" dikha raha tha. Greeting/
capability/direct/clarify = clean chat reply only. Research =
final answer first, internal steps/scores sirf collapsed details.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ui_format import format_result, is_clean_reply

def test_hello_clean_reply_only():
    state = {"intent": "greeting", "handled_by": "supervisor",
             "delegated": False, "route": "handled",
             "task_type": "clarification",
             "report": "Namaste! Main theek hoon, aap kaise hain?",
             "sources": [], "tasks": [], "judgement": {}}
    view = format_result(state)
    assert view["clean"] and view["details"] is None
    assert view["sources"] == []
    assert view["reply"].startswith("Namaste")
    for junk in ("Report taiyaar", "Orchestrator", "script", "Judge"):
        assert junk.lower() not in view["reply"].lower()

def test_capability_direct_clarify_injection_clean():
    for intent in ("capability", "direct_question", "clarify", "injection"):
        state = {"intent": intent, "handled_by": "supervisor",
                 "delegated": False, "report": "seedha jawab",
                 "sources": [{"title": "x", "url": "https://e.com"}],
                 "judgement": {"verdict": "approved", "average": 10}}
        view = format_result(state)
        assert view["clean"] and view["details"] is None, intent
        assert view["sources"] == [], intent  # scores/sources kabhi nahi

def test_interrupt_question_clean():
    state = {"interrupted": True, "route": "ask_user",
             "question_for_user": "Samajh nahi aaya, saaf likh dijiye.",
             "report": "Samajh nahi aaya, saaf likh dijiye."}
    view = format_result(state)
    assert view["clean"] and view["details"] is None
    assert "Samajh nahi" in view["reply"]

def test_research_answer_first_details_collapsed_data():
    state = {"intent": "research_task", "delegated": True,
             "handled_by": "workers", "route": "delegate",
             "report": "Final script draft [1].",
             "sources": [{"title": "S1", "url": "https://e.com/1"}],
             "sources_dropped": 3, "picked_topic": "Cheenti aur Tidda",
             "tasks": [{"worker": "platform_research", "instruction": "search"}],
             "eval_criteria": ["sourced"],
             "verification": {"passed": True, "issues": []},
             "credibility": {"score": 8},
             "judgement": {"verdict": "approved", "average": 9},
             "supervisor_decision": {"intent": "research_task",
                                     "confidence": 0.93}}
    view = format_result(state)
    assert not view["clean"]
    assert view["reply"] == "Final script draft [1]."  # answer first/clean
    assert view["sources"] and view["details"]
    joined = "\n".join(view["details"])
    assert "Judge" in joined and "Credibility" in joined
    assert "Judge" not in view["reply"]  # machinery reply mein nahi

def test_is_clean_reply_edges():
    assert is_clean_reply({})
    assert not is_clean_reply({"delegated": True, "handled_by": "workers",
                               "intent": "research_task"})

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
    print("ALL UI FORMAT TESTS PASS")
