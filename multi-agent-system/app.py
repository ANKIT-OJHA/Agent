"""Streamlit chat UI for the multi-agent research system.

Run it:
    streamlit run app.py

Clean chat first (Ankit, 2026-12-22): greeting/capability/direct/
clarify = sirf chat reply — koi "Report taiyaar hai", orchestrator,
script-writer steps, scores ya sources nahi. Research task par bhi
pehle saaf final answer; internal steps/scores sirf collapsed
"Details" expander mein.

Supervisor gatekeeper hai: jo kaam aage bhejne layak nahi, woh
supervisor khud handle karta hai. Low confidence par graph
interrupt se rukta hai — agla message usi thread par resume hota hai.

State/memory: poori chat EK hi thread_id par chalti hai aur
checkpoint sqlite file mein save hota hai, isliye script/sources/
review/video yaad rehte hain — 'is script ka video banao' bolne par
wahi stored script use hogi, nayi research/script nahi banegi.

Keys come from .env exactly like the CLI (see .env.example):
GOOGLE_API_KEY / GROQ_API_KEY / NVIDIA_NIM_API_KEY (any one).
"""

from __future__ import annotations

import os
import uuid

import streamlit as st
from dotenv import load_dotenv

load_dotenv()  # read .env if present, before llm.py checks env vars

from agents.registry import default_registry  # noqa: E402
from llm import describe_provider, route_request, user_facing_error  # noqa: E402
from personal_graph import PersonalAgent  # noqa: E402
from ui_format import format_result  # noqa: E402

st.set_page_config(page_title="Multi-Agent Research Assistant",
                   page_icon="🤖", layout="centered")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🤖 Multi-Agent System")
    st.caption("Supervisor gatekeeper + workers sirf research par")
    try:
        provider, model = describe_provider()
        st.success(f"**Provider:** {provider}\n\n**Model:** `{model}`")
    except RuntimeError as exc:
        provider = model = None
        st.error(str(exc))
        st.markdown(
            "`.env` file mein ek free key daaliye:\n"
            "- `GOOGLE_API_KEY` (Gemini)\n"
            "- `GROQ_API_KEY`\n"
            "- `NVIDIA_NIM_API_KEY`\n\n"
            "Phir page refresh kijiye.")
    max_revisions = st.slider("Revision rounds (max)", 0, 4, 2)
    if st.button("🗑️ Chat saaf karein", use_container_width=True):
        # Purana thread checkpoint se bhi bhool jao, naya thread banao.
        agent = st.session_state.get("agent")
        if agent is not None and st.session_state.get("thread_id"):
            agent.reset_thread(st.session_state["thread_id"])
        for k in ("messages", "thread_id", "pending_thread",
                  "last_context"):
            st.session_state.pop(k, None)
        st.rerun()
    if st.session_state.get("last_context"):
        st.info(st.session_state["last_context"])
    st.divider()
    st.markdown(
        "**Kaise kaam karta hai?**\n"
        "1. **Supervisor** pehle decide karta hai — greeting/sawaal "
        "khud handle, research hi aage jata hai\n"
        "2. Samajh na aaye to woh ruk kar aapse poochhta hai\n"
        "3. Research par workers -> review agent (har claim source se "
        "verify) -> judge -> video agent; details band expander mein\n"
        "4. Script banne ke baad 'is script ka video banao' / 'isko "
        "review karo' — wahi script use hogi, nayi nahi banegi")

# ------------------------------------------------------------------- chat
st.title("💬 Research Assistant")
st.caption("Koi bhi topic ya sawaal likhiye.")

if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant",
        "content": ("Namaste! 🙏 Main aapka multi-agent research "
                    "assistant hoon. Koi topic dijiye — jaise "
                    "*\"LangGraph vs CrewAI\"* ya *\"How does RAG "
                    "work?\"* — main research karke jawab dunga."),
    }]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("video"):
            vid = message["video"]
            if vid.get("video_path"):
                st.video(vid["video_path"])
            elif vid.get("scenes"):
                st.caption(f"🎬 Video generation pending — "
                           f"{len(vid['scenes'])} scenes ka pack ready hai "
                           f"({vid.get('total_duration_s')}s). "
                           f"{vid.get('status_reason', '')}")
        if message.get("sources"):
            with st.expander(f"📚 Sources ({len(message['sources'])})"):
                for i, source in enumerate(message["sources"], start=1):
                    st.markdown(f"**[{i}]** [{source.get('title', 'Untitled')}]"
                                f"({source.get('url', '')})")
        if message.get("details"):
            with st.expander("🔍 Details (internal steps/scores)",
                             expanded=False):
                for line in message["details"]:
                    st.markdown(line)


def get_agent() -> PersonalAgent:
    if "agent" not in st.session_state:
        # Sqlite checkpoint: restart ke baad bhi thread ka kaam yaad.
        st.session_state.agent = PersonalAgent(
            max_revisions=max_revisions,
            checkpoint_db=os.getenv("AGENT_CHECKPOINT_DB",
                                    "agent_state.sqlite"))
    if "thread_id" not in st.session_state:
        # EK thread poori chat ke liye — yahi conversation memory hai.
        st.session_state.thread_id = uuid.uuid4().hex
    return st.session_state.agent


prompt = st.chat_input("Aapka sawaal / topic likhiye...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        offline = route_request(prompt, default_registry(),
                                llm=None) if provider is None else None
        if offline and (offline["action"] == "ask"
                        or offline["agents"] == ["supervisor"]):
            # No key: clean reply only, no machinery.
            st.markdown(offline["reply"])
            st.session_state.messages.append(
                {"role": "assistant", "content": offline["reply"]})
        elif provider is None:
            reply = ("⚠️ Pehle `.env` mein ek API key daaliye "
                     "(GOOGLE_API_KEY / GROQ_API_KEY / NVIDIA_NIM_API_KEY), "
                     "phir page refresh karke dobara poochhiye.")
            st.markdown(reply)
            st.session_state.messages.append(
                {"role": "assistant", "content": reply})
        else:
            try:
                agent = get_agent()
                pending = st.session_state.get("pending_thread")
                with st.spinner("Soch raha hoon..."):
                    if pending:
                        # Graph interrupt par ruka tha; ye message usi
                        # checkpoint/thread par resume hai.
                        state = agent.resume(pending, prompt)
                    else:
                        # SAME thread har turn: stored script/sources/
                        # review follow-ups mein reuse hote hain.
                        state = agent.run(
                            prompt,
                            thread_id=st.session_state.thread_id)
                st.session_state.pending_thread = (
                    state["thread_id"] if state.get("interrupted") else None)

                view = format_result(state)
                st.session_state.last_context = view.get("context")
                st.markdown(view["reply"])
                if view.get("context"):
                    st.caption(view["context"])
                if view.get("video"):
                    vid = view["video"]
                    if vid.get("video_path"):
                        st.video(vid["video_path"])
                    elif vid.get("scenes"):
                        st.caption(f"🎬 Video generation pending — "
                                   f"{len(vid['scenes'])} scenes ka pack "
                                   f"ready hai ({vid.get('total_duration_s')}s). "
                                   f"{vid.get('status_reason', '')}")
                if view["sources"]:
                    with st.expander(f"📚 Sources ({len(view['sources'])})"):
                        for i, source in enumerate(view["sources"], start=1):
                            st.markdown(
                                f"**[{i}]** [{source.get('title', 'Untitled')}]"
                                f"({source.get('url', '')})")
                if view["details"]:
                    with st.expander("🔍 Details (internal steps/scores)",
                                     expanded=False):
                        for line in view["details"]:
                            st.markdown(line)
                st.session_state.messages.append({
                    "role": "assistant", "content": view["reply"],
                    "sources": view["sources"], "details": view["details"],
                    "video": view.get("video"),
                })
            except Exception as exc:  # keep the chat alive on any failure
                reply = user_facing_error(exc)  # never dump raw provider errors
                st.markdown(reply)
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply})
