"""Review agent + Video agent tests (Ankit, 2026-12-22).
Run: python tests/test_review_video.py
Mock LLM + ffmpeg fixtures, no keys/network. Catches: invented claim
with valid-looking citation, bad citation, number discrepancy vs
source, uncited fact, unbounded revision, static photo passed off as
video, fake video when no provider.
"""
import json, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agents.review_agent import ReviewAgent, enrich_source
from agents.video_agent import (MockProvider, NoneProvider, VideoAgent,
                                VideoVerifierAgent, frame_motion_score,
                                scene_breakdown)
from research_harness import run_research

class Resp:
    def __init__(self, c): self.content = c

SOURCES = [
    {"title": "Claude Sonnet 5.6 launch", "url": "https://anthropic.com/news",
     "platform": "web",
     "snippet": "Anthropic launched Claude Sonnet 5.6 on 21 Dec 2026. "
                "Sonnet 5.6 is free for all users."},
    {"title": "AI news India", "url": "https://example.com/ai",
     "platform": "news",
     "snippet": "Claude Sonnet 5.6 coding mein behtar hai, 2x usage "
                "3 Jan tak milega."},
    {"title": "Tech update", "url": "https://example.edu/tech",
     "platform": "web", "snippet": "Sonnet 5.6 free users ke liye hai."},
]

class ReviewLLM:
    """Honest mock reviewer: supported iff claim words appear in the
    cited snippet text it was shown; hook/question = not_factual."""
    def invoke(self, messages):
        system, user = messages[0].content, messages[1].content
        if "independent review agent" in system.lower():
            import re as _re
            out = []
            blocks = _re.split(r"(?m)^Claim ", user)[1:]
            for block in blocks:
                i = int(block.split(":")[0])
                claim = block.split("\n")[0].split(": ", 1)[-1].lower()
                cited = block.lower().split("cited sources:")[-1]
                key = [w for w in ("sonnet", "free", "coding", "usage")
                       if w in claim]
                ok = key and all(k in cited for k in key)
                out.append({"i": i,
                            "verdict": "supported" if ok else "unsupported",
                            "reason": "snippet check"})
            return Resp(json.dumps({"claims": out}))
        return Resp("ok")

def review(draft, sources=SOURCES, llm=None):
    return ReviewAgent(llm or ReviewLLM()).review(
        {"draft": draft, "sources": sources})

def test_authentic_passes():
    out = review("Hook: Free Claude smart ho gaya? "
                 "Anthropic ne Claude Sonnet 5.6 launch kiya [1]. "
                 "Sonnet 5.6 free users ke liye hai [1]. "
                 "Coding mein Sonnet behtar hai [2]. "
                 "Aap kya sochte ho?")
    assert out["review"]["verdict"] == "approved", out["review"]
    assert out["review"]["claims_supported"] == 3
    assert "Sonnet 5.6 free" in out["draft"]
    assert out["credibility"]["score"] >= 5

def test_invented_claim_caught_and_removed():
    # Valid-looking citation, but the fact/number is invented.
    out = review("Sonnet 5.6 free users ke liye hai [1]. "
                 "Claude ne 500 crore users bana liye hain [1].")
    assert out["review"]["verdict"] == "needs_revision"
    assert any(c["verdict"] in ("contradicted", "unsupported")
               for c in out["review"]["flagged"])
    assert "500 crore" not in out["draft"]       # removed, not shown
    assert "free users" in out["draft"]

def test_bad_citation_caught():
    out = review("Sonnet 5.6 free users ke liye hai [99].")
    assert out["review"]["verdict"] != "approved"
    assert out["review"]["flagged"][0]["verdict"] == "bad_citation"
    assert "Invalid citation" in out["verification"]["issues"][0]

def test_discrepancy_number_vs_source():
    # Source says 2x usage; draft says 5x -> discrepancy, deterministic.
    out = review("Paid users ko 5x usage milega [2].")
    assert out["review"]["verdict"] != "approved"
    assert out["review"]["flagged"], out["review"]
    assert "5" in out["review"]["flagged"][0]["reason"]

def test_uncited_fact_caught():
    out = review("Sonnet 5.6 duniya ka sabse tez model ban gaya hai.")
    assert out["review"]["verdict"] != "approved"
    assert out["review"]["flagged"]

def test_no_sources_abstains():
    out = review("Kuch bhi claim hai yahan par likha hua.", sources=[])
    assert out["review"]["verdict"] == "abstained"
    assert out["credibility"]["score"] == 0

def test_unparseable_reviewer_fails_closed():
    class Garbage:
        def invoke(self, m): return Resp("sab theek hai bhai")
    out = review("Sonnet 5.6 free users ke liye hai [1].", llm=Garbage())
    assert out["review"]["verdict"] != "approved"
    assert out["review"]["flagged"][0]["verdict"] == "unverified"

def test_freshness_and_quality():
    import datetime
    fresh = enrich_source(SOURCES[0], today=datetime.date(2026, 12, 22))
    assert fresh["published_date"] == "2026-12-21"
    assert fresh["freshness"] == "fresh" and fresh["quality"] == 1.0
    unknown = enrich_source({"title": "x", "url": "https://x.com/a",
                             "snippet": "koi date nahi"},
                            today=datetime.date(2026, 12, 22))
    assert unknown["freshness"] == "unknown" and unknown["quality"] == 0.4

# ------------------------------------------------------------- pipeline
class PipeLLM(ReviewLLM):
    def __init__(self, script):
        self.script = script; self.script_calls = 0
    def invoke(self, messages):
        system, user = messages[0].content, messages[1].content
        if "AVAILABLE AGENTS" in system:
            return Resp('{"action":"delegate","agents":["orchestrator","research","topic_picker","script_writer","review","judge","video"],"confidence":0.93,'
                        '"reason":"task","reply":""}')
        if "plan research" in system:
            return Resp('{"search_query":"claude sonnet 5.6 launch",'
                        '"sub_questions":["a","b","c"]}')
        if "research+script" in system:
            self.script_calls += 1
            return Resp(self.script)
        if "Strict judge" in system:
            return Resp('{"scores":[{"criterion":"a","score":10,'
                        '"reason":"ok"}],"feedback":""}')
        return super().invoke(messages)

HITS = [{"title": s["title"], "url": s["url"], "snippet": s["snippet"]}
        for s in SOURCES]

def test_revision_loop_bounded_and_asks_user():
    llm = PipeLLM("Claude ne 500 crore users bana liye hain [1]. "
                  "Sonnet 5.6 free users ke liye hai [1].")
    with tempfile.TemporaryDirectory() as td:
        out = run_research("claude sonnet par research karke script banao",
                           llm=llm, search_fn=lambda q, n=4: HITS,
                           max_revisions=2, video_output_dir=td)
    assert out["verdict"] != "approved"          # judge 10/10 bhi nahi bacha paya
    assert llm.script_calls <= 3                 # 1 + max 2 revisions
    assert out["needs_user_input"]
    assert "500 crore" not in out["analysis_and_script_draft"]

def test_approved_pipeline_gives_scene_pack_pending():
    llm = PipeLLM("Hook: Free Claude smart ho gaya? "
                  "Anthropic ne Claude Sonnet 5.6 launch kiya [1]. "
                  "Sonnet 5.6 free users ke liye hai [1]. "
                  "Aap kya sochte ho?")
    with tempfile.TemporaryDirectory() as td:
        out = run_research("claude sonnet par research karke script banao",
                           llm=llm, search_fn=lambda q, n=4: HITS,
                           video_output_dir=td)
        assert out["verdict"] == "approved", out["review"]
        video = out["video"]
        assert video["status"] == "generation_pending"   # no provider
        assert video["video_path"] is None               # no fake video
        assert video["scenes"] and os.path.isfile(video["pack_md"])
        assert "pending" in video["status_reason"].lower() or \
               "configured nahi" in video["status_reason"]

# ---------------------------------------------------------------- video
APPROVED = {"review": {"verdict": "approved"},
            "claims": [{"claim": "Sonnet 5.6 free users ke liye hai [1].",
                        "verdict": "supported"},
                       {"claim": "Hook: Free Claude smart ho gaya?",
                        "verdict": "not_factual"}],
            "draft": "Hook: Free Claude smart ho gaya? "
                     "Sonnet 5.6 free users ke liye hai [1]."}

def test_scene_breakdown_timing_captions():
    scenes = scene_breakdown(APPROVED["draft"])
    assert len(scenes) == 2 and scenes[0]["kind"] == "hook"
    assert scenes[0]["start_s"] == 0 and \
        scenes[1]["start_s"] == scenes[0]["end_s"]
    assert all(sc["caption"] and sc["visual_prompt"] for sc in scenes)
    assert "MOVING" in scenes[0]["visual_prompt"]
    assert scenes[1]["citations"] == [1]

def test_unverified_script_blocked():
    out = VideoAgent(provider=NoneProvider(),
                     output_dir=tempfile.mkdtemp()).make_video(
        {"review": {"verdict": "needs_revision"}, "draft": "kuch bhi"})
    assert out["video"]["status"] == "blocked_unverified"
    assert out["video"]["video_path"] is None

def test_no_provider_pending_not_fake():
    with tempfile.TemporaryDirectory() as td:
        out = VideoAgent(provider=NoneProvider(),
                         output_dir=td).make_video(APPROVED)
        v = out["video"]
        assert v["status"] == "generation_pending" and not v["video_path"]
        assert os.path.isfile(v["pack_json"]) and os.path.isfile(v["pack_md"])
        assert "photo" in open(v["pack_md"]).read().lower()

def _static_clip(path, dur=3):
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi",
                    "-i", f"color=c=blue:size=540x960:rate=30:duration={dur}",
                    "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}",
                    "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", path],
                   capture_output=True, check=True, timeout=120)

class StaticProvider:
    name = "static-photo"
    def generate(self, scene, out_path):
        _static_clip(out_path, scene["duration_s"]); return out_path

def test_static_photo_motion_rejected():
    with tempfile.TemporaryDirectory() as td:
        clip = os.path.join(td, "photo.mp4"); _static_clip(clip)
        assert frame_motion_score(clip) < 1.5    # photo + music = no motion
        out = VideoAgent(provider=StaticProvider(),
                         output_dir=td).make_video(APPROVED)
        v = out["video"]
        assert v["status"] == "rejected_static", v
        assert v["video_path"] is None
        assert not v["verification"]["passed"]

def test_mock_animated_assembles_and_verifies():
    with tempfile.TemporaryDirectory() as td:
        out = VideoAgent(provider=MockProvider(),
                         output_dir=td).make_video(APPROVED)
        v = out["video"]
        assert v["status"] == "ready", v["verification"]
        assert os.path.isfile(v["video_path"])
        assert "TEST" in v["status_reason"]      # mock labelled, not shipped
        checks = v["verification"]["checks"]
        assert checks["is_9_16"] and checks["has_audio"]
        assert checks["real_motion"] and checks["caption_sync"]
        assert v["verification"]["passed"]

def test_verifier_rejects_static_final():
    with tempfile.TemporaryDirectory() as td:
        clip = os.path.join(td, "final.mp4"); _static_clip(clip, 5)
        pack = {"scenes": scene_breakdown(APPROVED["draft"]),
                "total_duration_s": 5,
                "verified_claims": APPROVED["claims"]}
        verdict = VideoVerifierAgent().verify(pack, clip, clips=[clip])
        assert not verdict["passed"]
        assert any("static" in i for i in verdict["issues"])

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
    print("ALL REVIEW+VIDEO TESTS PASS")
