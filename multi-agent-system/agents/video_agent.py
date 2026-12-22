"""Video agent + Video verifier (Ankit, 2026-12-22).

Pipeline: research -> script -> REVIEW (authenticity) -> [THIS: video]
-> video verifier. Only a review-approved script may enter.

Ankit's hard rules:
  - Proper ANIMATED video only. A static photo with background music /
    audio over it is NOT a video and must be rejected.
  - No fake video: if no generation provider is configured, produce a
    ready-to-film scene pack and say "generation pending" plainly.
    Photo-motion is never presented as animation.
  - The verifier checks REAL MOTION in every clip (frame difference),
    script<->visual/caption sync, audio present for the full length,
    9:16, and no claim beyond the verified script.

Provider interface (pluggable, no invented vendor API):
  - VIDEO_PROVIDER=none            -> scene pack only, pending (default)
  - VIDEO_PROVIDER=command         -> VIDEO_PROVIDER_CMD template with
        {prompt} {duration} {out} placeholders, run WITHOUT shell
        (shlex split); the command is the user's own configured tool
        (e.g. a local model CLI). Output must be a real video file.
  - VIDEO_PROVIDER=mock            -> TESTS ONLY: ffmpeg testsrc2
        moving pattern, labelled mock everywhere; never a deliverable.
  - Any other value / missing key  -> pending with the reason stated.
Voiceover audio: state["voiceover_audio"] path if the user recorded
one; otherwise clips' own audio or an explicit silent track, and the
verifier flags audio_missing instead of pretending narration exists.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import uuid

from langchain_core.messages import HumanMessage

from agents.review_agent import split_claims

W, H, FPS = 1080, 1920, 30          # 9:16 Shorts/Reels
WORDS_PER_SECOND = 2.2              # ~132 wpm Hindi/Hinglish narration
MIN_SCENE_S, MAX_SCENE_S = 2.0, 10.0
MOTION_MIN_DIFF = 1.5               # mean abs frame diff (0-255) floor


# ------------------------------------------------------------ scene pack
def _clean_line(text: str) -> str:
    text = re.sub(r"\[\d+\]", "", str(text or ""))
    text = re.sub(r"^(hook|scene\s*\d*|voiceover|vo|payoff|ending( question)?|"
                   r"cta)\s*[:\-]\s*", "", text.strip(), flags=re.I)
    return re.sub(r"\s+", " ", text).strip(" -*")


def scene_breakdown(script: str, claims: list | None = None,
                    style: str = "bright 3D cartoon animation, Indian "
                                 "characters, expressive faces") -> list[dict]:
    """Verified script -> timed scenes. Deterministic: every scene's
    voiceover line comes from the script itself, so no new fact can
    sneak in at the video stage. Citations travel with the scene."""
    lines = [ln for ln in split_claims(script) if _clean_line(ln)]
    if not lines:
        lines = [_clean_line(script)] if _clean_line(script) else []
    scenes, t = [], 0.0
    for i, line in enumerate(lines):
        voice = _clean_line(line)
        words = max(1, len(voice.split()))
        dur = round(min(MAX_SCENE_S, max(MIN_SCENE_S,
                                         words / WORDS_PER_SECOND)), 1)
        kind = ("hook" if i == 0 else
                "cta" if i == len(lines) - 1 and voice.endswith("?")
                else "payoff" if i == len(lines) - 1 else "body")
        scenes.append({
            "index": i + 1, "kind": kind,
            "start_s": round(t, 1), "end_s": round(t + dur, 1),
            "duration_s": dur, "voiceover": voice,
            "caption": voice if len(voice) <= 90 else voice[:87] + "…",
            "visual_prompt": (
                f"{style}, vertical 9:16 animated scene, characters "
                f"MOVING and acting out: {voice} "
                f"No text, no watermark, no static photo, continuous "
                f"character motion, camera moves slowly."),
            "citations": [int(n) for n in re.findall(r"\[(\d+)\]", line)],
            "motion_required": True,
        })
        t += dur
    return scenes


def _srt_time(s: float) -> str:
    ms = int(round(s * 1000))
    h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000)
    sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def captions_srt(scenes: list[dict]) -> str:
    return "\n\n".join(
        f"{sc['index']}\n{_srt_time(sc['start_s'])} --> "
        f"{_srt_time(sc['end_s'])}\n{sc['caption']}" for sc in scenes) + "\n"


def scene_pack_markdown(pack: dict) -> str:
    rows = ["# Ready-to-film scene pack", "",
            f"Status: **{pack['status']}** — {pack['status_reason']}", "",
            f"Total duration: {pack['total_duration_s']}s, "
            f"{len(pack['scenes'])} scenes, 9:16 ({W}x{H})", ""]
    for sc in pack["scenes"]:
        rows += [f"## Scene {sc['index']} ({sc['kind']}) "
                 f"{sc['start_s']}–{sc['end_s']}s",
                 f"- Voiceover: {sc['voiceover']}",
                 f"- Caption: {sc['caption']}",
                 f"- Visual prompt: {sc['visual_prompt']}",
                 f"- Citations: {sc['citations'] or '—'}", ""]
    rows.append("Rule: proper animated clips only — static photo / "
                "photo-motion with music is rejected by the verifier.")
    return "\n".join(rows)


# -------------------------------------------------------------- providers
class ProviderUnavailable(RuntimeError):
    pass


class NoneProvider:
    name = "none"
    def generate(self, scene, out_path):
        raise ProviderUnavailable(
            "Koi video generation provider configured nahi hai "
            "(VIDEO_PROVIDER set karo) — generation pending hai, "
            "scene pack ready hai.")


class CommandProvider:
    """User-configured external generator CLI (their tool, their key).
    Template placeholders: {prompt} {duration} {out}. No shell."""
    name = "command"
    def __init__(self, template: str):
        self.template = template
    def generate(self, scene, out_path):
        if not self.template:
            raise ProviderUnavailable(
                "VIDEO_PROVIDER=command hai lekin VIDEO_PROVIDER_CMD "
                "set nahi — generation pending.")
        cmd = shlex.split(self.template.format(
            prompt=scene["visual_prompt"], duration=scene["duration_s"],
            out=out_path))
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=900)
        if proc.returncode != 0 or not os.path.isfile(out_path):
            raise ProviderUnavailable(
                f"Provider command fail hua (rc={proc.returncode}); "
                "generation pending, koi fake video nahi banaya.")
        return out_path


class MockProvider:
    """TESTS ONLY: real moving test pattern via ffmpeg. Labelled mock
    in every output; must never be shipped as the user's video."""
    name = "mock"
    def generate(self, scene, out_path):
        dur = scene["duration_s"]
        cmd = ["ffmpeg", "-y", "-f", "lavfi",
               "-i", f"testsrc2=size=540x960:rate={FPS}:duration={dur}",
               "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}",
               "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-c:a", "aac", out_path]
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=120)
        if proc.returncode != 0:
            raise ProviderUnavailable("mock ffmpeg fail: " + proc.stderr[-200:])
        return out_path


def get_provider(name: str | None = None):
    name = (name or os.getenv("VIDEO_PROVIDER", "none")).strip().lower()
    if name == "command":
        return CommandProvider(os.getenv("VIDEO_PROVIDER_CMD", ""))
    if name == "mock":
        return MockProvider()
    if name in ("", "none"):
        return NoneProvider()
    # Unknown vendor name: we do not invent an API for it.
    class _Unknown(NoneProvider):
        name = name
        def generate(self, scene, out_path):
            raise ProviderUnavailable(
                f"Provider '{name}' ke liye koi integration configured "
                "nahi hai — generation pending, scene pack ready hai.")
    return _Unknown()


# ---------------------------------------------------------------- ffmpeg
def _probe(path: str) -> dict:
    proc = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_format", "-show_streams", path],
        capture_output=True, text=True, timeout=60)
    try:
        return json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return {}


def _duration(path: str) -> float:
    try:
        return float(_probe(path).get("format", {}).get("duration", 0))
    except (TypeError, ValueError):
        return 0.0


def frame_motion_score(path: str) -> float:
    """Mean absolute difference between frames ~0.5s apart, sampled
    across the clip. A static photo (even with music, zoom excluded
    by sampling distant frames at small size) scores ~0; real
    animation scores well above MOTION_MIN_DIFF."""
    dur = _duration(path)
    if dur <= 0:
        return 0.0
    times = sorted({round(dur * f, 2) for f in (0.1, 0.35, 0.6, 0.85)})
    frames = []
    for t in times:
        proc = subprocess.run(
            ["ffmpeg", "-v", "quiet", "-ss", str(t), "-i", path,
             "-frames:v", "1", "-vf", "scale=64:114,format=gray",
             "-f", "rawvideo", "-"],
            capture_output=True, timeout=60)
        if len(proc.stdout) >= 64 * 114:
            frames.append(proc.stdout[:64 * 114])
    if len(frames) < 2:
        return 0.0
    diffs = []
    for a, b in zip(frames, frames[1:]):
        diffs.append(sum(abs(x - y) for x, y in zip(a, b)) / len(a))
    return round(sum(diffs) / len(diffs), 2)


def assemble(clips: list[str], scenes: list[dict], out_path: str,
             captions_path: str, voiceover_audio: str | None = None) -> str:
    """Normalise clips to 1080x1920/30fps, concat, burn captions,
    mux voiceover (or keep clip audio / explicit silent track)."""
    workdir = os.path.dirname(out_path) or "."
    norm = []
    for i, clip in enumerate(clips):
        dst = os.path.join(workdir, f"_norm_{i}.mp4")
        vf = (f"scale={W}:{H}:force_original_aspect_ratio=increase,"
              f"crop={W}:{H},fps={FPS},format=yuv420p")
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", clip, "-vf", vf,
             "-c:v", "libx264", "-preset", "veryfast",
             "-c:a", "aac", "-ar", "44100", "-ac", "2", dst],
            capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:      # clip may have no audio stream
            proc = subprocess.run(
                ["ffmpeg", "-y", "-i", clip, "-f", "lavfi",
                 "-i", "anullsrc=r=44100:cl=stereo", "-vf", vf,
                 "-map", "0:v", "-map", "1:a", "-shortest",
                 "-c:v", "libx264", "-preset", "veryfast",
                 "-c:a", "aac", dst],
                capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError("ffmpeg normalise fail: " + proc.stderr[-300:])
        norm.append(dst)
    list_path = os.path.join(workdir, "_concat.txt")
    with open(list_path, "w") as fh:
        fh.write("".join(f"file '{os.path.abspath(p)}'\n" for p in norm))
    joined = os.path.join(workdir, "_joined.mp4")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path,
         "-c", "copy", joined], capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg concat fail: " + proc.stderr[-300:])
    total = sum(sc["duration_s"] for sc in scenes)
    sub = (f"subtitles='{os.path.abspath(captions_path)}'"
           ":force_style='FontName=Noto Sans,FontSize=16,Bold=1,"
           "PrimaryColour=&HFFFFFF,OutlineColour=&H000000,Outline=2,"
           "Alignment=2,MarginV=60'")
    cmd = ["ffmpeg", "-y", "-i", joined]
    if voiceover_audio and os.path.isfile(voiceover_audio):
        cmd += ["-i", voiceover_audio, "-map", "0:v", "-map", "1:a",
                "-af", "apad", "-t", str(total)]
    else:
        cmd += ["-map", "0:v", "-map", "0:a"]
    cmd += ["-vf", sub, "-c:v", "libx264", "-preset", "veryfast",
            "-c:a", "aac", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart", out_path]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg captions/mux fail: " + proc.stderr[-300:])
    for p in norm + [list_path, joined]:
        try:
            os.remove(p)
        except OSError:
            pass
    return out_path


# ---------------------------------------------------------- video verifier
class VideoVerifierAgent:
    """Checks the finished video against the verified script. Static /
    photo-motion output is rejected, however nice the music is."""

    def verify(self, pack: dict, video_path: str | None,
               clips: list[str] | None = None,
               voiceover_expected: bool = False) -> dict:
        scenes = pack.get("scenes", [])
        issues, checks = [], {}
        # Script sync: captions must be the voiceover lines, in order,
        # covering the full timeline without gaps.
        checks["caption_sync"] = all(
            sc["caption"].rstrip("…") in sc["voiceover"]
            or sc["voiceover"].startswith(sc["caption"].rstrip("…"))
            for sc in scenes)
        if not checks["caption_sync"]:
            issues.append("Captions voiceover lines se sync nahi")
        timeline_ok = all(
            abs(scenes[i]["end_s"] - scenes[i + 1]["start_s"]) < 0.11
            for i in range(len(scenes) - 1)) if scenes else False
        checks["timeline_contiguous"] = timeline_ok
        if not timeline_ok:
            issues.append("Scene timeline mein gap/overlap hai")
        # Discrepancy: every scene line must come from verified claims
        # or be not-factual (hook/CTA); no new fact at video stage.
        verified = {re.sub(r"\[\d+\]", "", c.get("claim", "")).strip()
                    for c in pack.get("verified_claims", [])
                    if c.get("verdict") in ("supported", "not_factual")}
        stray = [sc["voiceover"] for sc in scenes
                 if verified and not any(
                     sc["voiceover"] in v or v in sc["voiceover"]
                     for v in verified)]
        checks["no_unverified_claims"] = not stray
        if stray:
            issues.append(f"Video mein unverified line(s): {stray[:2]}")
        # Motion: EVERY clip must really move.
        motion = {}
        for i, clip in enumerate(clips or [], 1):
            motion[i] = frame_motion_score(clip)
        checks["motion_scores"] = motion
        static = [i for i, s in motion.items() if s < MOTION_MIN_DIFF]
        checks["real_motion"] = bool(motion) and not static
        if static:
            issues.append(
                f"Scene {static} static/photo-motion hai (frame diff "
                f"< {MOTION_MIN_DIFF}) — proper animated clip chahiye, "
                "photo par music chalana video nahi hai")
        if video_path and os.path.isfile(video_path):
            info = _probe(video_path)
            streams = info.get("streams", [])
            video = next((s for s in streams
                          if s.get("codec_type") == "video"), {})
            audio = next((s for s in streams
                          if s.get("codec_type") == "audio"), None)
            dur = _duration(video_path)
            checks["duration_s"] = round(dur, 1)
            checks["expected_duration_s"] = pack.get("total_duration_s")
            checks["duration_ok"] = abs(
                dur - pack.get("total_duration_s", 0)) <= max(
                    1.5, 0.15 * pack.get("total_duration_s", 0))
            if not checks["duration_ok"]:
                issues.append(f"Video duration {dur:.1f}s script ke "
                              f"{pack.get('total_duration_s')}s se match nahi")
            w, h = video.get("width", 0), video.get("height", 0)
            checks["resolution"] = f"{w}x{h}"
            checks["is_9_16"] = bool(h) and abs(w / h - 9 / 16) < 0.02
            if not checks["is_9_16"]:
                issues.append(f"Resolution {w}x{h} 9:16 nahi hai")
            checks["has_audio"] = audio is not None
            if not audio:
                issues.append("Video mein audio stream hi nahi hai")
            elif voiceover_expected:
                adur = float(audio.get("duration", dur) or dur)
                checks["audio_duration_s"] = round(adur, 1)
                checks["audio_full_length"] = adur >= dur - 1.0
                if not checks["audio_full_length"]:
                    issues.append("Voiceover audio poori length ka nahi hai")
            if not clips:      # assembled file itself must move
                score = frame_motion_score(video_path)
                checks["motion_scores"] = {"final": score}
                checks["real_motion"] = score >= MOTION_MIN_DIFF
                if not checks["real_motion"]:
                    issues.append("Final video static/photo-motion hai — "
                                  "reject, proper animation chahiye")
        else:
            checks["has_audio"] = False
            issues.append("Video file bani hi nahi (generation pending)")
        passed = not issues
        return {"passed": passed, "issues": issues, "checks": checks,
                "verdict": "approved" if passed else "rejected"}


# -------------------------------------------------------------- video agent
class VideoAgent:
    def __init__(self, provider=None, output_dir: str | None = None):
        self.provider = provider if provider is not None else get_provider()
        self.output_dir = output_dir or os.getenv(
            "VIDEO_OUTPUT_DIR", "video_output")

    def make_video(self, state: dict) -> dict:
        """State in -> {video: {...}} out. Refuses unverified scripts."""
        review = state.get("review") or {}
        # Stored script is canonical; draft only as legacy fallback.
        script = (state.get("script") or state.get("draft", "") or "")
        if review.get("verdict") != "approved":
            video = {"status": "blocked_unverified",
                     "status_reason": "Script review-approved nahi hai; "
                     "pehle authenticity review pass karo, phir video.",
                     "scenes": [], "video_path": None}
            return {"video": video, "messages": [HumanMessage(
                content="[video] blocked: script not review-approved")]}
        scenes = scene_breakdown(script, state.get("claims"))
        pack = {"script": script,
                "script_topic": state.get("artifact_topic", ""),
                "scenes": scenes,
                "total_duration_s": round(
                    sum(s["duration_s"] for s in scenes), 1),
                "verified_claims": state.get("claims", []),
                "provider": getattr(self.provider, "name", "none"),
                "status": "generation_pending", "status_reason": "",
                "video_path": None, "clips": []}
        run_id = hashlib.sha1(
            (script + uuid.uuid4().hex).encode()).hexdigest()[:10]
        outdir = os.path.join(self.output_dir, run_id)
        os.makedirs(outdir, exist_ok=True)
        pack["pack_dir"] = outdir
        captions_path = os.path.join(outdir, "captions.srt")
        with open(captions_path, "w", encoding="utf-8") as fh:
            fh.write(captions_srt(scenes))
        pack["captions_path"] = captions_path
        clips = []
        try:
            for sc in scenes:
                clip = os.path.join(outdir, f"scene_{sc['index']:02d}.mp4")
                clips.append(self.provider.generate(sc, clip))
        except ProviderUnavailable as exc:
            pack["status_reason"] = str(exc)
            clips = []
        except Exception as exc:            # provider blew up: honest
            pack["status_reason"] = (f"Provider fail hua ({type(exc).__name__})"
                                     " — generation pending, koi fake "
                                     "video nahi banaya.")
            clips = []
        if clips and len(clips) == len(scenes):
            # Motion gate BEFORE assembly: static clips never assemble.
            motion = {i + 1: frame_motion_score(c)
                      for i, c in enumerate(clips)}
            static = [i for i, s in motion.items() if s < MOTION_MIN_DIFF]
            pack["motion_scores"] = motion
            if static:
                pack["status"] = "rejected_static"
                pack["status_reason"] = (
                    f"Scene {static} static/photo-motion nikla (frame "
                    f"diff < {MOTION_MIN_DIFF}) — reject kar diya. "
                    "Proper animated clip chahiye; photo par music/"
                    "audio chalana video nahi hai.")
                pack["clips"] = clips
            else:
                out_path = os.path.join(outdir, "final.mp4")
                voice = state.get("voiceover_audio")
                assemble(clips, scenes, out_path, captions_path, voice)
                pack.update(status="ready", video_path=out_path,
                            clips=clips,
                            status_reason=("Mock provider se bana TEST "
                                           "video hai, deliverable nahi."
                                           if pack["provider"] == "mock"
                                           else "Animated video ready hai."),
                            voiceover_audio=voice if voice and
                            os.path.isfile(voice) else None)
        pack["verification"] = VideoVerifierAgent().verify(
            pack, pack.get("video_path"), pack.get("clips") or clips,
            voiceover_expected=bool(pack.get("voiceover_audio")))
        if pack["status"] == "ready" and not pack["verification"]["passed"]:
            pack["status"] = "rejected_by_verifier"
            pack["status_reason"] = ("Video verifier ne reject kiya: "
                                     + "; ".join(
                                         pack["verification"]["issues"]))
        with open(os.path.join(outdir, "scene_pack.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(pack, fh, ensure_ascii=False, indent=2, default=str)
        with open(os.path.join(outdir, "scene_pack.md"), "w",
                  encoding="utf-8") as fh:
            fh.write(scene_pack_markdown(pack))
        pack["pack_json"] = os.path.join(outdir, "scene_pack.json")
        pack["pack_md"] = os.path.join(outdir, "scene_pack.md")
        return {"video": pack, "messages": [HumanMessage(
            content=f"[video] {pack['status']}: {len(scenes)} scenes, "
                    f"{pack['total_duration_s']}s")]}
