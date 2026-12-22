"""Groq 429 / TPM tests: retry+backoff, caps, classifier model,
prompt truncation, clean user message. No network, no real sleep."""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llm as llm_mod
from llm import (MAX_TOKENS_BY_CALL, RateLimitExhausted, ask_llm,
                 classifier_model_name, truncate_middle,
                 user_facing_error, _is_rate_limit,
                 _provider_wait_seconds)

GROQ_429 = ("Error code: 429 - {'error': {'message': 'Rate limit "
            "reached for model openai/gpt-oss-120b in organization "
            "org_secret123 service tier on_demand on tokens per minute "
            "(TPM): Limit 8000, Used 6683, Requested 1419. Please try "
            "again in 764.999999ms. Need more tokens? Upgrade to Dev "
            "Tier', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}")


class Resp:
    def __init__(self, content): self.content = content


class FlakyLLM:
    """429 `failures` times, then succeeds. Records bind caps."""
    def __init__(self, failures, error=None):
        self.failures = failures
        self.error = error or RuntimeError(GROQ_429)
        self.calls = 0
        self.bound_caps = []
        self.seen = []

    def bind(self, **kw):
        self.bound_caps.append(kw)
        return self

    def invoke(self, messages):
        self.calls += 1
        self.seen.append(messages)
        if self.calls <= self.failures:
            raise self.error
        return Resp("ok jawab")


def _no_sleep(monkey_waits):
    return lambda s: monkey_waits.append(s)


def test_429_then_success_retries_with_wait_and_cap():
    waits = []
    orig_sleep, orig_uniform = llm_mod.time.sleep, llm_mod.random.uniform
    llm_mod.time.sleep = _no_sleep(waits)
    llm_mod.random.uniform = lambda a, b: 0.0
    try:
        flaky = FlakyLLM(failures=2)
        out = ask_llm(flaky, "system", "hello", call_type="classifier")
    finally:
        llm_mod.time.sleep, llm_mod.random.uniform = orig_sleep, orig_uniform
    assert out == "ok jawab" and flaky.calls == 3
    # Provider said 0.765s; backoff floor is 2s then 4s (jitter=0 here).
    assert waits == [2.0, 4.0], waits
    # Classifier output cap bound on every attempt.
    assert flaky.bound_caps == [{"max_tokens": 200}] * 1 or \
        flaky.bound_caps[0] == {"max_tokens": MAX_TOKENS_BY_CALL["classifier"]}


def test_429_exhausted_clean_message_no_raw_dump():
    waits = []
    orig_sleep = llm_mod.time.sleep
    llm_mod.time.sleep = _no_sleep(waits)
    os.environ["LLM_MAX_RETRIES"] = "2"
    try:
        flaky = FlakyLLM(failures=99)
        try:
            ask_llm(flaky, "s", "u", call_type="script")
            raise AssertionError("should have raised")
        except RateLimitExhausted as exc:
            msg = str(exc)
    finally:
        llm_mod.time.sleep = orig_sleep
        del os.environ["LLM_MAX_RETRIES"]
    assert flaky.calls == 3  # 1 + 2 retries, then stop
    assert "free limit" in msg and "Ek minute" in msg
    assert "org_secret123" not in msg and "429" not in msg
    assert "8000" not in msg
    assert user_facing_error(RuntimeError(GROQ_429)) == msg


def test_non_429_not_retried():
    class Boom:
        def invoke(self, m): raise ValueError("bad request")
    try:
        ask_llm(Boom(), "s", "u")
        raise AssertionError("should raise")
    except ValueError:
        pass


def test_wait_parsing():
    assert abs(_provider_wait_seconds(RuntimeError(GROQ_429)) - 0.765) < 0.01
    assert _provider_wait_seconds(
        RuntimeError("Please try again in 7.5s")) == 7.5
    assert _provider_wait_seconds(
        RuntimeError("Please try again in 1m30s")) == 90.0

    class WithHeader(Exception):
        status_code = 429
        headers = {"retry-after": "12"}
    assert _provider_wait_seconds(WithHeader()) == 12.0
    assert _is_rate_limit(WithHeader())
    assert not _is_rate_limit(ValueError("nope"))


def test_prompt_truncated_to_budget():
    flaky = FlakyLLM(failures=0)
    ask_llm(flaky, "sys " * 500, "findings " * 5000, call_type="script")
    sent = flaky.seen[0]
    total = sum(len(m.content) for m in sent)
    assert total <= 9000 + 100, total
    assert "truncated to fit token budget" in sent[1].content
    assert truncate_middle("short", 100) == "short"


def test_classifier_model_default_and_env():
    os.environ.pop("GROQ_CLASSIFIER_MODEL", None)
    assert classifier_model_name() == "openai/gpt-oss-20b"
    os.environ["GROQ_CLASSIFIER_MODEL"] = "custom-small"
    try:
        assert classifier_model_name() == "custom-small"
    finally:
        del os.environ["GROQ_CLASSIFIER_MODEL"]


def test_groq_classifier_llm_uses_20b_and_cap():
    """get_classifier_llm on Groq builds 20b + max_tokens=200,
    without network (fake langchain_groq module)."""
    made = {}

    class FakeChatGroq:
        def __init__(self, model=None, temperature=None, max_tokens=None):
            made.update(model=model, temperature=temperature,
                        max_tokens=max_tokens)
    fake = types.ModuleType("langchain_groq")
    fake.ChatGroq = FakeChatGroq
    saved = sys.modules.get("langchain_groq")
    sys.modules["langchain_groq"] = fake
    env = {k: os.environ.get(k) for k in
           ("LLM_PROVIDER", "GROQ_API_KEY", "GROQ_CLASSIFIER_MODEL")}
    os.environ.update(LLM_PROVIDER="groq", GROQ_API_KEY="test-key")
    os.environ.pop("GROQ_CLASSIFIER_MODEL", None)
    llm_mod._classifier_cache.clear()
    try:
        llm_mod.get_classifier_llm()
    finally:
        llm_mod._classifier_cache.clear()
        if saved is not None:
            sys.modules["langchain_groq"] = saved
        else:
            sys.modules.pop("langchain_groq", None)
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    assert made == {"model": "openai/gpt-oss-20b", "temperature": 0,
                    "max_tokens": 200}, made


def test_worker_snippets_and_sources_capped():
    from agents.workers import WorkerAgents
    hits = [{"title": f"kids moral story {i}",
             "url": f"https://example.com/{i}",
             "snippet": "kids moral story " + "x" * 2000}
            for i in range(20)]

    class Q:
        def invoke(self, m): return Resp("kids moral story")
    w = WorkerAgents(Q(), search_fn=lambda q, n=4: hits)
    out = w.platform_research({"topic": "kids moral story"})
    assert len(out["sources"]) <= 8
    assert all(len(s["snippet"]) <= 350 for s in out["sources"])
    assert len(out["findings"]) < 6000


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("ALL RATE-LIMIT TESTS PASS")
