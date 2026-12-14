"""Document ingestion, chunking, and hybrid retrieval engine for RAG."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
from io import BytesIO, StringIO
import math
import re
from typing import Dict, Iterable, List, Optional, Tuple
import xml.etree.ElementTree as ET
import zipfile


@dataclass
class DocumentChunk:
    """A single indexed text chunk with source metadata."""

    chunk_id: int
    source: str
    text: str
    page: Optional[int] = None


@dataclass
class RetrievedChunk:
    """A retrieved chunk paired with its normalized relevance score."""

    chunk: DocumentChunk
    score: float


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")
_SUMMARY_INTENT_RE = re.compile(
    r"\b(summar\w*|overview|about|main points?|key points?|topics?|contents?|tl;?dr)\b",
    re.IGNORECASE,
)


def _tokenize(text: str) -> List[str]:
    return [tok.lower() for tok in _TOKEN_PATTERN.findall(text)]


def _decode_text(raw_bytes: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def extract_pages_from_bytes(filename: str, raw_bytes: bytes) -> List[Tuple[Optional[int], str]]:
    """Extract (page_number, text) pairs from uploaded file bytes."""
    lower_name = filename.lower()

    if lower_name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "pypdf is required to read PDF files. Run `pip install pypdf`."
            ) from exc

        reader = PdfReader(BytesIO(raw_bytes))
        pages: List[Tuple[Optional[int], str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            content = (page.extract_text() or "").strip()
            if content:
                pages.append((idx, content))
        return pages

    if lower_name.endswith(".docx"):
        try:
            from docx import Document
        except ImportError:
            Document = None

        if Document is not None:
            try:
                doc = Document(BytesIO(raw_bytes))
            except Exception as exc:
                raise ValueError(f"Could not parse DOCX file '{filename}': {exc}") from exc
            paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            text = "\n\n".join(paragraphs)
            return [(None, text)] if text else []

        # Fallback to stdlib ZIP/XML extraction when python-docx is not installed.
        try:
            with zipfile.ZipFile(BytesIO(raw_bytes)) as archive:
                xml_bytes = archive.read("word/document.xml")
            root = ET.fromstring(xml_bytes)
        except (zipfile.BadZipFile, KeyError, ET.ParseError) as exc:
            raise ValueError(f"Could not parse DOCX file '{filename}': {exc}") from exc

        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        paragraphs = []
        for p_elem in root.iter(f"{ns}p"):
            runs = [t_elem.text for t_elem in p_elem.iter(f"{ns}t") if t_elem.text]
            line = "".join(runs).strip()
            if line:
                paragraphs.append(line)
        text = "\n\n".join(paragraphs)
        return [(None, text)] if text else []

    if lower_name.endswith(".csv"):
        raw_text = _decode_text(raw_bytes).strip()
        if not raw_text:
            return []
        try:
            rows = list(csv.reader(StringIO(raw_text)))
        except csv.Error:
            return [(None, raw_text)]
        if len(rows) >= 2 and any(cell.strip() for cell in rows[0]):
            headers = [h.strip() or f"col_{idx}" for idx, h in enumerate(rows[0], start=1)]
            formatted_rows: List[str] = []
            for row_idx, row in enumerate(rows[1:], start=1):
                pairs = [
                    f"{headers[i]}: {val.strip()}"
                    for i, val in enumerate(row)
                    if i < len(headers) and val.strip()
                ]
                if pairs:
                    formatted_rows.append(f"Row {row_idx}: " + " | ".join(pairs))
            if formatted_rows:
                return [(None, "\n".join(formatted_rows))]
        return [(None, raw_text)]

    text = _decode_text(raw_bytes).strip()
    return [(None, text)] if text else []


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> List[str]:
    """Split text into overlapping chunks while respecting paragraph/sentence boundaries."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []

    chunk_size = max(100, chunk_size)
    chunk_overlap = max(0, min(chunk_overlap, chunk_size - 20))

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking near paragraph, newline, sentence end, or whitespace.
            window_start = start + int(chunk_size * 0.5)
            split_at = -1
            for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
                candidate = cleaned.rfind(sep, window_start, end)
                if candidate != -1:
                    split_at = candidate + len(sep)
                    break
            if split_at > start:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def _ngrams(tokens: List[str]) -> List[str]:
    """Return unigrams and bigrams for TF-IDF vectorization."""
    if len(tokens) < 2:
        return list(tokens)
    bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


class RAGEngine:
    """In-memory hybrid BM25 + TF-IDF retriever over uploaded document chunks."""

    def __init__(self) -> None:
        self.chunks: List[DocumentChunk] = []
        self.sources: List[str] = []
        self._tokenized_chunks: List[List[str]] = []
        self._doc_freqs: Counter[str] = Counter()
        self._avg_doc_len: float = 0.0
        self._tfidf_vectorizer = None
        self._tfidf_matrix = None
        self._py_tfidf_idf: Dict[str, float] = {}
        self._py_tfidf_vecs: List[Dict[str, float]] = []

    def clear(self) -> None:
        """Remove all indexed documents and reset retrieval state."""
        self.chunks.clear()
        self.sources.clear()
        self._tokenized_chunks.clear()
        self._doc_freqs.clear()
        self._avg_doc_len = 0.0
        self._tfidf_vectorizer = None
        self._tfidf_matrix = None
        self._py_tfidf_idf.clear()
        self._py_tfidf_vecs.clear()

    def remove_source(self, filename: str) -> int:
        """Remove all chunks belonging to filename and rebuild the index."""
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.source != filename]
        removed = before - len(self.chunks)
        if removed > 0:
            self.sources = [s for s in self.sources if s != filename]
            for new_id, chunk in enumerate(self.chunks, start=1):
                chunk.chunk_id = new_id
            self._rebuild_index()
        return removed

    def add_document(
        self,
        filename: str,
        raw_bytes: bytes,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
    ) -> int:
        """Parse, chunk, and index a document. Returns number of chunks added."""
        pages = extract_pages_from_bytes(filename, raw_bytes)
        added = 0

        for page_num, page_text in pages:
            for piece in chunk_text(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
                chunk = DocumentChunk(
                    chunk_id=len(self.chunks) + 1,
                    source=filename,
                    text=piece,
                    page=page_num,
                )
                self.chunks.append(chunk)
                added += 1

        if added > 0:
            if filename not in self.sources:
                self.sources.append(filename)
            self._rebuild_index()

        return added

    def _rebuild_index(self) -> None:
        """Rebuild BM25 statistics and optional scikit-learn TF-IDF matrix."""
        self._tokenized_chunks = [_tokenize(c.text) for c in self.chunks]
        self._doc_freqs = Counter()
        total_len = 0
        for tokens in self._tokenized_chunks:
            total_len += len(tokens)
            for term in set(tokens):
                self._doc_freqs[term] += 1

        self._avg_doc_len = (
            total_len / len(self._tokenized_chunks) if self._tokenized_chunks else 0.0
        )

        # Try building bigram TF-IDF cosine matrix via scikit-learn, with pure-Python fallback.
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            vectorizer = TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                stop_words="english",
                sublinear_tf=True,
            )
            texts = [c.text for c in self.chunks]
            self._tfidf_matrix = vectorizer.fit_transform(texts)
            self._tfidf_vectorizer = vectorizer
            self._py_tfidf_idf.clear()
            self._py_tfidf_vecs.clear()
        except Exception:
            self._tfidf_vectorizer = None
            self._tfidf_matrix = None
            self._build_python_tfidf()

    @staticmethod
    def _to_tfidf_unit_vector(terms: List[str], idf_map: Dict[str, float]) -> Dict[str, float]:
        """Convert a list of terms into a sublinear L2-normalized TF-IDF vector."""
        if not terms:
            return {}
        tf_counts = Counter(terms)
        vec: Dict[str, float] = {}
        norm_sq = 0.0
        for term, count in tf_counts.items():
            idf = idf_map.get(term)
            if idf is None:
                continue
            weight = (1.0 + math.log(count)) * idf
            vec[term] = weight
            norm_sq += weight * weight
        norm = math.sqrt(norm_sq)
        if norm == 0.0:
            return {}
        return {t: w / norm for t, w in vec.items()}

    def _build_python_tfidf(self) -> None:
        """Build pure-Python sublinear unigram+bigram TF-IDF unit vectors."""
        n_docs = len(self._tokenized_chunks)
        self._py_tfidf_idf.clear()
        self._py_tfidf_vecs.clear()
        if n_docs == 0:
            return

        chunk_ngrams = [_ngrams(tokens) for tokens in self._tokenized_chunks]
        df_counts: Counter[str] = Counter()
        for terms in chunk_ngrams:
            for term in set(terms):
                df_counts[term] += 1

        self._py_tfidf_idf = {
            term: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for term, df in df_counts.items()
        }

        for terms in chunk_ngrams:
            self._py_tfidf_vecs.append(self._to_tfidf_unit_vector(terms, self._py_tfidf_idf))

    def _bm25_scores(self, query_tokens: List[str], k1: float = 1.5, b: float = 0.75) -> List[float]:
        """Compute BM25 scores across all indexed chunks."""
        n_docs = len(self._tokenized_chunks)
        if n_docs == 0 or not query_tokens:
            return [0.0] * n_docs

        avg_len = self._avg_doc_len or 1.0
        scores = [0.0] * n_docs

        for idx, doc_tokens in enumerate(self._tokenized_chunks):
            if not doc_tokens:
                continue
            tf_map = Counter(doc_tokens)
            doc_len = len(doc_tokens)
            score = 0.0
            for term in query_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = self._doc_freqs.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (doc_len / avg_len))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            scores[idx] = score

        return scores

    def _tfidf_scores(self, query: str) -> Optional[List[float]]:
        """Compute TF-IDF cosine similarity scores via scikit-learn or pure-Python vectors."""
        if self._tfidf_vectorizer is not None and self._tfidf_matrix is not None:
            try:
                from sklearn.metrics.pairwise import cosine_similarity

                q_vec = self._tfidf_vectorizer.transform([query])
                sims = cosine_similarity(q_vec, self._tfidf_matrix).flatten()
                return [float(s) for s in sims]
            except Exception:
                pass

        if not self._py_tfidf_vecs:
            return None

        q_unit = self._to_tfidf_unit_vector(_ngrams(_tokenize(query)), self._py_tfidf_idf)
        if not q_unit:
            return [0.0] * len(self._py_tfidf_vecs)

        return [
            sum(q_unit[t] * doc_vec[t] for t in q_unit if t in doc_vec)
            for doc_vec in self._py_tfidf_vecs
        ]

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.05,
    ) -> List[RetrievedChunk]:
        """Retrieve top_k most relevant chunks using hybrid BM25 + TF-IDF scoring."""
        if not self.chunks or not query.strip():
            return []

        query_tokens = _tokenize(query)
        bm25_raw = self._bm25_scores(query_tokens)
        max_bm25 = max(bm25_raw) if bm25_raw else 0.0
        bm25_norm = [s / max_bm25 if max_bm25 > 0 else 0.0 for s in bm25_raw]

        tfidf_raw = self._tfidf_scores(query)
        if tfidf_raw is not None:
            combined = [
                0.55 * tfidf_raw[i] + 0.45 * bm25_norm[i]
                for i in range(len(self.chunks))
            ]
        else:
            combined = bm25_norm

        ranked_indices = sorted(
            range(len(self.chunks)),
            key=lambda i: combined[i],
            reverse=True,
        )

        results: List[RetrievedChunk] = []
        for idx in ranked_indices[:top_k]:
            score = combined[idx]
            if score >= min_score:
                results.append(RetrievedChunk(chunk=self.chunks[idx], score=score))

        # Fall back to leading chunks when the user asks a broad summary/overview question.
        if not results and _SUMMARY_INTENT_RE.search(query):
            for idx in range(min(top_k, len(self.chunks))):
                results.append(RetrievedChunk(chunk=self.chunks[idx], score=combined[idx]))

        return results

    @staticmethod
    def format_context(retrieved: Iterable[RetrievedChunk]) -> str:
        """Format retrieved chunks into a clean citation-ready context block."""
        sections: List[str] = []
        for item in retrieved:
            c = item.chunk
            location = f"Page {c.page}" if c.page is not None else f"Chunk {c.chunk_id}"
            header = f"[Source: {c.source} | {location} | Relevance: {item.score:.2f}]"
            sections.append(f"{header}\n{c.text}")
        return "\n\n---\n\n".join(sections)
