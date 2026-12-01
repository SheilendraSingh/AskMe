"""Streamlit chat UI.  Run with:  streamlit run app.py"""

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

import rag
from agent import MODEL, run_agent

load_dotenv()

st.set_page_config(page_title="Ask AI: Answers with Explanations", page_icon="🤖")
st.title("🤖 Ask AI")
st.caption(
    "Ask anything. The agent can search the web, calculate, and answer from your "
    "uploaded documents, then explains its answer."
)

if not os.getenv("ANTHROPIC_API_KEY"):
    st.error("ANTHROPIC_API_KEY is missing. Copy .env.example to .env and add your key.")
    st.stop()

with st.sidebar:
    st.subheader("About")
    st.write(f"Model: `{MODEL}`")
    st.write("Tools: calculator, web search, date/time, document search")
    if st.button("Clear chat"):
        st.session_state.clear()
        st.rerun()

    # ---- RAG: upload and index the user's documents ----
    st.divider()
    st.subheader("Your documents (RAG)")
    uploads = st.file_uploader(
        "Upload PDF, TXT or MD", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    if uploads and st.button("Index documents"):
        with st.spinner("Reading, chunking and embedding (first run downloads a model)..."):
            for up in uploads:
                try:
                    # Path(...).name strips any folder parts: blocks path traversal
                    target = Path(rag.DOCS_DIR) / Path(up.name).name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(up.getvalue())
                    count = rag.ingest_file(target)
                    st.success(f"{up.name}: {count} chunks indexed")
                except ImportError as exc:
                    st.error(f"Missing package: {exc.name}. Run pip install -r requirements.txt")
                    break
                except Exception as exc:
                    st.error(f"{up.name}: {exc}")

    try:
        indexed = rag.list_sources()
    except Exception:
        indexed = {}
    if indexed:
        st.caption("Indexed: " + ", ".join(f"{n} ({c} chunks)" for n, c in indexed.items()))
        if st.button("Clear indexed documents"):
            rag.clear_index()
            st.rerun()
    else:
        st.caption("No documents indexed yet.")

# Session state: "display" is what we draw, "history" is what Claude sees.
st.session_state.setdefault("display", [])
st.session_state.setdefault("history", [])


def render_final(final: dict):
    st.markdown("### Answer")
    st.write(final["answer"])
    if final.get("explanation"):
        st.markdown("### Explanation")
        st.write(final["explanation"])
    if final.get("key_points"):
        st.markdown("### Key points")
        for point in final["key_points"]:
            st.markdown(f"- {point}")


def render_steps(steps: list):
    with st.expander(f"Agent steps ({len(steps)})"):
        for s in steps:
            if s["type"] == "thought":
                st.markdown(f"💭 {s['text']}")
            elif s["type"] == "tool_call":
                st.markdown(f"🔧 **{s['name']}**")
                st.code(str(s["input"]))
            elif s["type"] == "tool_result":
                st.markdown(f"📥 result from **{s['name']}**")
                st.code(s["output"][:1000])


# Replay earlier turns
for turn in st.session_state["display"]:
    with st.chat_message(turn["role"]):
        if turn["role"] == "user":
            st.write(turn["text"])
        else:
            if turn["steps"]:
                render_steps(turn["steps"])
            render_final(turn["final"])

prompt = st.chat_input("Type your question...")

if prompt:
    with st.chat_message("user"):
        st.write(prompt)

    steps, final = [], None
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            for event in run_agent(prompt, st.session_state["history"]):
                if event["type"] == "final":
                    final = event
                elif event["type"] == "error":
                    st.error(event["text"])
                else:
                    steps.append(event)
        if final:
            if steps:
                render_steps(steps)
            render_final(final)

    if final:
        st.session_state["display"].append({"role": "user", "text": prompt})
        st.session_state["display"].append(
            {"role": "assistant", "steps": steps, "final": final}
        )
        # Keep a compact text history so follow-up questions have context.
        st.session_state["history"].append({"role": "user", "content": prompt})
        st.session_state["history"].append(
            {
                "role": "assistant",
                "content": f"{final['answer']}\n\n{final.get('explanation', '')}",
            }
        )
