"""Streamlit chat UI for the multi-agent research system.

Run it:
    streamlit run app.py

Type a topic/question in the chat box at the bottom. The agents
(planner -> researcher -> synthesizer -> critic, with the revision
loop) work behind the scenes and the final cited report appears as
the bot's reply, with sources and the critic's verdict attached.

Keys come from .env exactly like the CLI (see .env.example):
GOOGLE_API_KEY / GROQ_API_KEY / NVIDIA_NIM_API_KEY (any one).
"""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

load_dotenv()  # read .env if present, before llm.py checks env vars

from graph import build_graph  # noqa: E402
from llm import describe_provider, small_talk_reply  # noqa: E402

st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🤖",
    layout="centered",
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🤖 Multi-Agent System")
    st.caption("Research Agent + Critic Agent, powered by LangGraph")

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
            "Phir page refresh kijiye."
        )

    max_revisions = st.slider(
        "Critic revision rounds (max)",
        min_value=0,
        max_value=4,
        value=2,
        help="Report pasand na aaye to critic kitni baar dobara research karwa sakta hai.",
    )

    if st.button("🗑️ Chat saaf karein", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown(
        "**Kaise kaam karta hai?**\n"
        "1. **Planner** — topic ko sub-questions mein todta hai\n"
        "2. **Researcher** — web search karke sources laata hai\n"
        "3. **Synthesizer** — cited report likhta hai\n"
        "4. **Critic** — report check karta hai; kamzori mili to "
        "dobara research ka loop chalta hai"
    )

# ------------------------------------------------------------------- chat
st.title("💬 Research Assistant")
st.caption(
    "Koi bhi topic ya sawaal likhiye — agents research karke "
    "sources ke saath report denge."
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Namaste! 🙏 Main aapka multi-agent research assistant hoon. "
                "Koi topic dijiye — jaise *\"LangGraph vs CrewAI\"* ya "
                "*\"How does RAG work?\"* — main web research karke "
                "cited report bana dunga."
            ),
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander(f"📚 Sources ({len(message['sources'])})"):
                for i, source in enumerate(message["sources"], start=1):
                    st.markdown(
                        f"**[{i}]** [{source.get('title', 'Untitled')}]"
                        f"({source.get('url', '')})"
                    )
        if message.get("critique"):
            critique = message["critique"]
            st.caption(
                f"🧐 Critic verdict: **{critique.get('verdict')}** "
                f"(score {critique.get('score')}/10)"
            )


def run_agents(topic: str) -> dict:
    """Stream the graph, showing each agent's step live in the UI."""
    graph = build_graph(max_revisions=max_revisions)
    final_state: dict = {}

    with st.status("🤖 Agents kaam kar rahe hain...", expanded=True) as status:
        for update in graph.stream(
            {"topic": topic, "messages": [], "revision_count": 0},
            config={"recursion_limit": 50},
        ):
            for node, changes in update.items():
                final_state.update(changes)
                if node == "planner":
                    questions = changes.get("sub_questions", [])
                    st.write("🧭 **Planner** ne sub-questions banaye:")
                    for question in questions:
                        st.write(f"- {question}")
                elif node == "researcher":
                    st.write(
                        "🔎 **Researcher** ne "
                        f"{len(changes.get('sources', []))} sources ikatthe kiye."
                    )
                elif node == "synthesizer":
                    st.write("✍️ **Synthesizer** ne report draft ki, critic ko bheja...")
                elif node == "critic":
                    critique = changes.get("critique", {})
                    st.write(
                        "🧐 **Critic** verdict: "
                        f"**{critique.get('verdict')}** "
                        f"(score {critique.get('score')}/10)"
                    )
                    for issue in critique.get("issues", []):
                        st.write(f"- ⚠️ {issue}")
                    if critique.get("verdict") == "needs_revision":
                        st.write("↩️ Report sudharne ke liye dobara research ho rahi hai...")
        status.update(label="✅ Report taiyaar hai!", state="complete", expanded=False)

    return final_state


prompt = st.chat_input("Aapka sawaal / topic likhiye...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        greeting = small_talk_reply(prompt)
        if greeting:
            # "HI" etc. is conversation, not a research topic.
            st.markdown(greeting)
            st.session_state.messages.append(
                {"role": "assistant", "content": greeting}
            )
        elif provider is None:
            reply = (
                "⚠️ Pehle `.env` mein ek API key daaliye "
                "(GOOGLE_API_KEY / GROQ_API_KEY / NVIDIA_NIM_API_KEY), "
                "phir page refresh karke dobara poochhiye."
            )
            st.markdown(reply)
            st.session_state.messages.append(
                {"role": "assistant", "content": reply}
            )
        else:
            try:
                final_state = run_agents(prompt)
                report = final_state.get("report") or "(koi report nahi bani)"
                st.markdown(report)

                sources = final_state.get("sources", [])
                if sources:
                    with st.expander(f"📚 Sources ({len(sources)})"):
                        for i, source in enumerate(sources, start=1):
                            st.markdown(
                                f"**[{i}]** [{source.get('title', 'Untitled')}]"
                                f"({source.get('url', '')})"
                            )
                critique = final_state.get("critique")
                if critique:
                    st.caption(
                        f"🧐 Critic verdict: **{critique.get('verdict')}** "
                        f"(score {critique.get('score')}/10)"
                    )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": report,
                        "sources": sources,
                        "critique": critique,
                    }
                )
            except Exception as exc:  # keep the chat alive on any failure
                reply = f"⚠️ Kuch gadbad ho gayi: `{exc}`"
                st.markdown(reply)
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply}
                )
