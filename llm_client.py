"""Groq API client with active model fallbacks, sliding-window memory, and RAG prompt assembly."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Tuple

from groq import Groq

from rag_engine import RAGEngine, RetrievedChunk

MODELS_TO_TRY: List[str] = [
    "qwen/qwen3.8-27b",
    "allam-2-7b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

DEFAULT_WINDOW_SIZE = 3


@dataclass
class ChatResult:
    """Result from a Groq completion call with active fallback tracking."""

    answer: str
    thinking: Optional[str]
    model_used: str
    fallback_warnings: List[str]


_THINK_PATTERN = re.compile(r"<think>(.*?)</think>\s*", re.DOTALL)


def extract_thinking(raw_text: str) -> Tuple[str, Optional[str]]:
    """Separate optional <think>...</think> reasoning blocks from the final answer."""
    match = _THINK_PATTERN.search(raw_text)
    if not match:
        return raw_text.strip(), None
    thinking = match.group(1).strip()
    answer = _THINK_PATTERN.sub("", raw_text).strip()
    return answer or raw_text.strip(), thinking or None


def build_retrieval_query(
    question: str,
    history: List[Dict[str, str]],
) -> str:
    """Augment short follow-up questions with the previous user message for better retrieval."""
    words = question.strip().split()
    if len(words) <= 5 and history:
        recent_user_msgs = [m["content"] for m in history if m["role"] == "user"]
        if recent_user_msgs:
            return f"{recent_user_msgs[-1]} {question}".strip()
    return question.strip()


def build_context(
    question: str,
    history: List[Dict[str, str]],
    window_size: int = DEFAULT_WINDOW_SIZE,
    retrieved_chunks: Optional[List[RetrievedChunk]] = None,
    has_documents: bool = False,
    strict_rag: bool = True,
) -> List[Dict[str, str]]:
    """Build the message list with system instructions, sliding window history, and RAG context."""
    if has_documents and strict_rag:
        system_content = (
            "You are a helpful RAG assistant. "
            "Answer the user's question concisely and clearly using ONLY the provided "
            "document context and the recent conversation history. "
            "Cite sources inline like [Source: filename, Page X] when relevant. "
            "If the answer is not present in the provided context or conversation memory, "
            "say clearly that you do not have enough information in the uploaded documents—do not guess."
        )
    elif has_documents:
        system_content = (
            "You are a helpful RAG assistant. "
            "Give concise and clear answers. Prioritize the provided document context and "
            "cite sources inline like [Source: filename, Page X] when used. "
            "If you do not remember something or it is not in the context, do not guess."
        )
    else:
        system_content = (
            "You are a helpful assistant. "
            "Give concise and clear answers. "
            "If you do not remember something, do not guess."
        )

    system_prompt = {"role": "system", "content": system_content}
    recent_history = history[-(window_size * 2) :] if window_size > 0 else []

    if retrieved_chunks:
        context_block = RAGEngine.format_context(retrieved_chunks)
        user_content = (
            "Use the following retrieved document excerpts to answer the question.\n\n"
            f"### Retrieved Context\n{context_block}\n\n"
            f"### User Question\n{question}"
        )
    elif has_documents and strict_rag:
        user_content = (
            "No relevant excerpts were retrieved from the uploaded documents for this query.\n\n"
            f"### User Question\n{question}"
        )
    else:
        user_content = question

    return [system_prompt] + recent_history + [{"role": "user", "content": user_content}]


def generate_chat_reply(
    api_key: str,
    question: str,
    history: List[Dict[str, str]],
    models_to_try: Optional[List[str]] = None,
    window_size: int = DEFAULT_WINDOW_SIZE,
    retrieved_chunks: Optional[List[RetrievedChunk]] = None,
    has_documents: bool = False,
    strict_rag: bool = True,
    temperature: float = 0.3,
    max_completion_tokens: int = 512,
) -> ChatResult:
    """Call Groq chat completions with dynamic fallback across models_to_try."""
    if not api_key or not api_key.strip():
        raise ValueError("GROQ_API_KEY is missing. Provide it in the sidebar or .env file.")

    candidates = models_to_try or MODELS_TO_TRY
    if not candidates:
        raise ValueError("At least one Groq model must be configured.")

    client = Groq(api_key=api_key.strip())
    messages = build_context(
        question=question,
        history=history,
        window_size=window_size,
        retrieved_chunks=retrieved_chunks,
        has_documents=has_documents,
        strict_rag=strict_rag,
    )

    fallback_warnings: List[str] = []
    response = None
    active_model = candidates[0]

    for model_candidate in candidates:
        try:
            response = client.chat.completions.create(
                model=model_candidate,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=max_completion_tokens,
            )
            active_model = model_candidate
            break
        except Exception as exc:
            fallback_warnings.append(f"Model `{model_candidate}` failed ({exc}).")
            if model_candidate == candidates[-1]:
                raise RuntimeError(
                    "All fallback models failed to respond. "
                    + " | ".join(fallback_warnings)
                ) from exc

    if response is None or not response.choices:
        raise RuntimeError("All fallback models failed to return a valid response.")

    raw_content = response.choices[0].message.content or ""
    answer, thinking = extract_thinking(raw_content)

    return ChatResult(
        answer=answer,
        thinking=thinking,
        model_used=active_model,
        fallback_warnings=fallback_warnings,
    )
