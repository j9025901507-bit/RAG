"""Streamlit UI for the Context-Aware RAG Chatbot with Active Groq Fallbacks."""

from __future__ import annotations

import json
import os
from typing import Dict, List

from dotenv import load_dotenv
import streamlit as st

from llm_client import (
    DEFAULT_WINDOW_SIZE,
    MODELS_TO_TRY,
    build_retrieval_query,
    generate_chat_reply,
)
from rag_engine import RAGEngine, RetrievedChunk

load_dotenv()

st.set_page_config(
    page_title="Context-Aware RAG Chatbot",
    page_icon="🤖",
    layout="wide",
)


def _resolve_default_api_key() -> str:
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
        if isinstance(secret_key, str) and secret_key.strip():
            return secret_key.strip()
    except Exception:
        pass
    return ""


def _init_session_state() -> None:
    if "rag_engine" not in st.session_state:
        st.session_state.rag_engine = RAGEngine()
    if "indexed_file_keys" not in st.session_state:
        st.session_state.indexed_file_keys = set()
    if "history" not in st.session_state:
        # Clean LLM conversation memory: [{"role": "user"|"assistant", "content": "..."}]
        st.session_state.history = []
    if "ui_messages" not in st.session_state:
        # Rich UI display log including model metadata & retrieved sources
        st.session_state.ui_messages = []
    if "active_model" not in st.session_state:
        st.session_state.active_model = MODELS_TO_TRY[0]
    if "api_key" not in st.session_state:
        st.session_state.api_key = _resolve_default_api_key()


def _serialize_sources(retrieved: List[RetrievedChunk]) -> List[Dict]:
    items: List[Dict] = []
    for r in retrieved:
        items.append(
            {
                "source": r.chunk.source,
                "page": r.chunk.page,
                "chunk_id": r.chunk.chunk_id,
                "score": round(r.score, 3),
                "text": r.chunk.text,
            }
        )
    return items


def _render_message_metadata(msg: Dict) -> None:
    model_used = msg.get("model_used")
    warnings = msg.get("fallback_warnings", [])
    sources = msg.get("sources", [])
    thinking = msg.get("thinking")

    if model_used:
        st.caption(f"Model: `{model_used}`")

    for warn in warnings:
        st.warning(f"Fallback triggered: {warn}")

    if thinking:
        with st.expander("Model Reasoning", expanded=False):
            st.markdown(thinking)

    if sources:
        with st.expander(f"Retrieved Sources ({len(sources)})", expanded=False):
            for idx, src in enumerate(sources, start=1):
                loc = f"Page {src['page']}" if src.get("page") is not None else f"Chunk {src['chunk_id']}"
                st.markdown(
                    f"**{idx}. {src['source']}** ({loc} · Score: `{src['score']:.3f}`)"
                )
                st.code(src["text"], language=None)


def main() -> None:
    _init_session_state()
    rag: RAGEngine = st.session_state.rag_engine

    # ------------------------------------------------------------------
    # Sidebar: Credentials, Document Ingestion, Model & Memory Controls
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("Configuration")

        api_key_input = st.text_input(
            "Groq API Key",
            value=st.session_state.api_key,
            type="password",
            help="Reads GROQ_API_KEY from environment/.env automatically, or paste here.",
        )
        st.session_state.api_key = api_key_input.strip()
        if st.session_state.api_key:
            st.caption("✅ GROQ_API_KEY configured")
        else:
            st.warning("⚠️ Enter your GROQ_API_KEY above or set it in `.env`.")

        st.divider()
        st.subheader("Knowledge Base (RAG)")

        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "txt", "md", "csv", "json", "docx"],
            accept_multiple_files=True,
            help="Supported formats: PDF, TXT, Markdown, CSV, JSON, DOCX",
        )

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            chunk_size = st.number_input("Chunk size", min_value=200, max_value=2500, value=800, step=100)
        with col_c2:
            chunk_overlap = st.number_input("Overlap", min_value=0, max_value=500, value=150, step=50)

        top_k = st.slider("Top-K retrieved chunks", min_value=1, max_value=10, value=4)
        strict_rag = st.toggle(
            "Strict RAG grounding",
            value=True,
            help="When enabled and docs are loaded, the bot only answers from uploaded documents.",
        )

        if uploaded_files and st.button("Index Uploaded Documents", type="primary", use_container_width=True):
            added_total = 0
            newly_indexed = 0
            already_indexed = 0
            for uf in uploaded_files:
                file_bytes = uf.getvalue()
                file_key = f"{uf.name}:{len(file_bytes)}:{chunk_size}:{chunk_overlap}"
                if file_key in st.session_state.indexed_file_keys:
                    already_indexed += 1
                    continue
                try:
                    if uf.name in rag.sources:
                        rag.remove_source(uf.name)
                        st.session_state.indexed_file_keys = {
                            k for k in st.session_state.indexed_file_keys
                            if not k.startswith(f"{uf.name}:")
                        }
                    chunks_added = rag.add_document(
                        filename=uf.name,
                        raw_bytes=file_bytes,
                        chunk_size=int(chunk_size),
                        chunk_overlap=int(chunk_overlap),
                    )
                    if chunks_added == 0:
                        st.warning(f"No extractable text found in `{uf.name}`.")
                        continue
                    st.session_state.indexed_file_keys.add(file_key)
                    added_total += chunks_added
                    newly_indexed += 1
                except Exception as exc:
                    st.error(f"Failed to index `{uf.name}`: {exc}")

            if newly_indexed > 0:
                st.success(f"Indexed {newly_indexed} file(s) into {added_total} chunk(s).")
            elif already_indexed > 0:
                st.info("Selected files are already indexed with these settings.")

        if rag.sources:
            st.markdown("**Indexed Files:**")
            for src_name in rag.sources:
                count = sum(1 for c in rag.chunks if c.source == src_name)
                st.caption(f"• {src_name} ({count} chunks)")
            if st.button("Clear Knowledge Base", use_container_width=True):
                rag.clear()
                st.session_state.indexed_file_keys.clear()
                st.rerun()
        else:
            st.caption("No documents indexed yet.")

        st.divider()
        st.subheader("Model & Memory")

        primary_model = st.selectbox(
            "Primary Model",
            options=MODELS_TO_TRY,
            index=0,
            help="Fallback order tries the selected primary model first, then remaining models.",
        )
        ordered_models = [primary_model] + [m for m in MODELS_TO_TRY if m != primary_model]

        window_size = st.slider(
            "Context Window (turns)",
            min_value=0,
            max_value=10,
            value=DEFAULT_WINDOW_SIZE,
            help="Number of recent conversation turns remembered in context.",
        )
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.3, step=0.05)
        max_tokens = st.slider("Max completion tokens", min_value=128, max_value=2048, value=512, step=64)

        st.divider()
        st.subheader("Session Info")
        st.metric("Active Model", st.session_state.active_model)
        col_m1, col_m2 = st.columns(2)
        col_m1.metric("Turns Memorized", len(st.session_state.history) // 2)
        col_m2.metric("Indexed Chunks", len(rag.chunks))

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.history.clear()
                st.session_state.ui_messages.clear()
                st.rerun()
        with col_b2:
            export_data = json.dumps(st.session_state.history, indent=2)
            st.download_button(
                "Export Log",
                data=export_data,
                file_name="chat_history.json",
                mime="application/json",
                use_container_width=True,
            )

    # ------------------------------------------------------------------
    # Main Chat Area
    # ------------------------------------------------------------------
    st.title("Context-Aware RAG Chatbot")
    if rag.chunks:
        st.caption(
            f"RAG Active · {len(rag.sources)} document(s), {len(rag.chunks)} chunks indexed · "
            f"Groq fallback enabled"
        )
    else:
        st.caption(
            "Upload and index documents in the sidebar to enable RAG, or chat directly using "
            "sliding-window context memory."
        )

    for msg in st.session_state.ui_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_message_metadata(msg)

    prompt = st.chat_input("Ask a question about your documents or continue the conversation...")
    if not prompt:
        return

    if not st.session_state.api_key:
        st.error("Please enter your `GROQ_API_KEY` in the sidebar or `.env` file before chatting.")
        return

    # Append and render user message
    st.session_state.ui_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Retrieve relevant chunks if documents exist
    retrieved: List[RetrievedChunk] = []
    if rag.chunks:
        retrieval_query = build_retrieval_query(prompt, st.session_state.history)
        retrieved = rag.retrieve(retrieval_query, top_k=top_k, min_score=0.05)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating response..."):
            try:
                result = generate_chat_reply(
                    api_key=st.session_state.api_key,
                    question=prompt,
                    history=st.session_state.history,
                    models_to_try=ordered_models,
                    window_size=window_size,
                    retrieved_chunks=retrieved,
                    has_documents=bool(rag.chunks),
                    strict_rag=strict_rag,
                    temperature=temperature,
                    max_completion_tokens=max_tokens,
                )
            except Exception as exc:
                st.error(f"Error: {exc}")
                return

        st.session_state.active_model = result.model_used

        # Update sliding-window memory cleanly (without bloating history with full chunks)
        st.session_state.history.append({"role": "user", "content": prompt})
        st.session_state.history.append({"role": "assistant", "content": result.answer})

        assistant_record = {
            "role": "assistant",
            "content": result.answer,
            "model_used": result.model_used,
            "fallback_warnings": result.fallback_warnings,
            "thinking": result.thinking,
            "sources": _serialize_sources(retrieved),
        }
        st.session_state.ui_messages.append(assistant_record)

        st.markdown(result.answer)
        _render_message_metadata(assistant_record)


if __name__ == "__main__":
    main()
