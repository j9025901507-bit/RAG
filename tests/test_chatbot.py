"""Unit tests for RAG engine and Groq fallback client."""

from __future__ import annotations

from io import BytesIO
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import unittest
import zipfile

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from llm_client import (
    MODELS_TO_TRY,
    build_context,
    build_retrieval_query,
    extract_thinking,
    generate_chat_reply,
)
from rag_engine import RAGEngine, chunk_text


def _build_test_pdf(text: str) -> bytes:
    """Create a minimal single-page valid PDF containing extractable ASCII text."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)

    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font_dict)
    resources = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref}),
        }
    )
    page[NameObject("/Resources")] = resources

    safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)

    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestRAGEngine(unittest.TestCase):
    def test_chunk_text_respects_overlap_and_size(self) -> None:
        text = "\n\n".join(f"Paragraph {i}: " + ("alpha beta gamma " * 12) for i in range(5))
        chunks = chunk_text(text, chunk_size=300, chunk_overlap=50)
        self.assertGreater(len(chunks), 2)
        for piece in chunks:
            self.assertLessEqual(len(piece), 350)

    def test_add_document_and_retrieve_relevant_chunk(self) -> None:
        rag = RAGEngine()
        doc1 = (
            b"Groq LPU inference engine provides ultra-low latency token generation.\n\n"
            b"Streamlit makes it easy to build interactive Python web apps for data science."
        )
        doc2 = b"Bananas and apples are common fruits grown in orchards."

        count1 = rag.add_document("tech.txt", doc1, chunk_size=120, chunk_overlap=20)
        count2 = rag.add_document("fruits.txt", doc2, chunk_size=120, chunk_overlap=20)

        self.assertGreaterEqual(count1, 1)
        self.assertEqual(count2, 1)

        results = rag.retrieve("How does Groq LPU inference work?", top_k=2)
        self.assertTrue(len(results) >= 1)
        self.assertEqual(results[0].chunk.source, "tech.txt")
        self.assertIn("Groq", results[0].chunk.text)
        # Verify pure-Python TF-IDF vectors are populated when scikit-learn is absent
        if rag._tfidf_vectorizer is None:
            self.assertEqual(len(rag._py_tfidf_vecs), len(rag.chunks))

    def test_docx_ingestion_and_xml_fallback(self) -> None:
        from docx import Document

        real_buf = BytesIO()
        doc = Document()
        doc.add_paragraph("Annual roadmap milestone is Q4 launch.")
        doc.save(real_buf)

        rag = RAGEngine()
        added = rag.add_document("roadmap.docx", real_buf.getvalue(), chunk_size=200, chunk_overlap=0)
        self.assertEqual(added, 1)
        results = rag.retrieve("When is the Q4 launch?", top_k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk.source, "roadmap.docx")

        # Also verify stdlib ZIP/XML fallback when python-docx is unavailable.
        xml_buf = BytesIO()
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Fallback XML paragraph test.</w:t></w:r></w:p></w:body>"
            "</w:document>"
        )
        with zipfile.ZipFile(xml_buf, "w") as zf:
            zf.writestr("word/document.xml", doc_xml)

        with patch.dict("sys.modules", {"docx": None}):
            rag_fallback = RAGEngine()
            added_fb = rag_fallback.add_document("fallback.docx", xml_buf.getvalue(), chunk_size=200, chunk_overlap=0)
            self.assertEqual(added_fb, 1)
            self.assertIn("Fallback XML", rag_fallback.chunks[0].text)

    def test_remove_source_prevents_duplicates_and_renumbers(self) -> None:
        rag = RAGEngine()
        rag.add_document("a.txt", b"Alpha document content.", chunk_size=200, chunk_overlap=0)
        rag.add_document("b.txt", b"Beta document content.", chunk_size=200, chunk_overlap=0)
        self.assertEqual(len(rag.chunks), 2)

        removed = rag.remove_source("a.txt")
        self.assertEqual(removed, 1)
        self.assertEqual(rag.sources, ["b.txt"])
        self.assertEqual(len(rag.chunks), 1)
        self.assertEqual(rag.chunks[0].chunk_id, 1)

    def test_invalid_docx_raises_value_error(self) -> None:
        rag = RAGEngine()
        with self.assertRaises(ValueError):
            rag.add_document("broken.docx", b"not-a-zip-file")

    def test_pdf_ingestion_and_page_citation(self) -> None:
        pdf_bytes = _build_test_pdf("Quarterly revenue grew 25 percent in Q3.")
        rag = RAGEngine()
        added = rag.add_document("report.pdf", pdf_bytes, chunk_size=300, chunk_overlap=0)
        self.assertEqual(added, 1)
        self.assertEqual(rag.chunks[0].page, 1)

        results = rag.retrieve("What was Q3 revenue growth?", top_k=1)
        self.assertEqual(len(results), 1)
        formatted = RAGEngine.format_context(results)
        self.assertIn("[Source: report.pdf | Page 1", formatted)

    def test_csv_structured_ingestion_and_retrieval(self) -> None:
        csv_bytes = (
            b"Employee,Department,Location\n"
            b"Alice,Engineering,Bengaluru\n"
            b"Bob,Finance,Mumbai\n"
        )
        rag = RAGEngine()
        added = rag.add_document("staff.csv", csv_bytes, chunk_size=300, chunk_overlap=0)
        self.assertEqual(added, 1)
        self.assertIn("Department: Engineering", rag.chunks[0].text)

        results = rag.retrieve("Where does Alice work?", top_k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk.source, "staff.csv")

    def test_markdown_and_summary_fallback_retrieval(self) -> None:
        md_bytes = b"# Architecture\n\nThe backend uses FastAPI and PostgreSQL.\n"
        rag = RAGEngine()
        added = rag.add_document("arch.md", md_bytes, chunk_size=300, chunk_overlap=0)
        self.assertEqual(added, 1)

        results = rag.retrieve("Please summarize this document", top_k=1)
        self.assertEqual(len(results), 1)
        self.assertIn("FastAPI", results[0].chunk.text)


class TestLLMClient(unittest.TestCase):
    def test_extract_thinking(self) -> None:
        raw = "<think>Let me verify step by step.</think>\nFinal concise answer."
        answer, thinking = extract_thinking(raw)
        self.assertEqual(answer, "Final concise answer.")
        self.assertEqual(thinking, "Let me verify step by step.")

    def test_build_retrieval_query_expands_short_followup(self) -> None:
        history = [
            {"role": "user", "content": "What is the Groq fallback order?"},
            {"role": "assistant", "content": "It tries qwen first."},
        ]
        expanded = build_retrieval_query("explain more", history)
        self.assertIn("Groq fallback order", expanded)
        self.assertIn("explain more", expanded)

    def test_build_context_sliding_window_and_rag(self) -> None:
        rag = RAGEngine()
        rag.add_document("notes.md", b"The project deadline is Friday at 5 PM.", chunk_size=200, chunk_overlap=0)
        retrieved = rag.retrieve("When is the deadline?", top_k=1)

        history = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
            {"role": "user", "content": "u4"},
            {"role": "assistant", "content": "a4"},
        ]

        messages = build_context(
            question="When is the deadline?",
            history=history,
            window_size=2,
            retrieved_chunks=retrieved,
            has_documents=True,
            strict_rag=True,
        )
        # 1 system + 4 history (2 turns) + 1 current user
        self.assertEqual(len(messages), 6)
        self.assertEqual(messages[1]["content"], "u3")
        self.assertIn("Friday at 5 PM", messages[-1]["content"])

    @patch("llm_client.Groq")
    def test_generate_chat_reply_fallback(self, mock_groq_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_groq_cls.return_value = mock_client

        ok_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Fallback worked!"))]
        )
        mock_client.chat.completions.create.side_effect = [
            RuntimeError("rate limit"),
            ok_response,
        ]

        result = generate_chat_reply(
            api_key="test-key",
            question="Hello?",
            history=[],
            models_to_try=MODELS_TO_TRY[:3],
        )
        self.assertEqual(result.answer, "Fallback worked!")
        self.assertEqual(result.model_used, MODELS_TO_TRY[1])
        self.assertEqual(len(result.fallback_warnings), 1)

    def test_missing_api_key_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            generate_chat_reply(api_key="   ", question="Hi", history=[])

    @patch("llm_client.Groq")
    def test_all_models_failing_raises_runtime_error(self, mock_groq_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_groq_cls.return_value = mock_client
        mock_client.chat.completions.create.side_effect = RuntimeError("service down")

        with self.assertRaises(RuntimeError) as ctx:
            generate_chat_reply(
                api_key="test-key",
                question="Hello?",
                history=[],
                models_to_try=["m1", "m2"],
            )
        self.assertIn("All fallback models failed", str(ctx.exception))

    def test_env_api_key_resolution(self) -> None:
        import app

        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_env_key"}):
            self.assertEqual(app._resolve_default_api_key(), "gsk_test_env_key")


if __name__ == "__main__":
    unittest.main()
