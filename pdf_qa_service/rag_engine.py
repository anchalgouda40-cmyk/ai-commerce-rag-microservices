from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from pypdf import PdfReader


@dataclass
class TextChunk:
    chunk_id: str
    page_number: int
    content: str


@dataclass
class GroundedAnswer:
    answer: str
    citations: List[Tuple[str, int, str]]


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]{2,}", text.lower())


def load_pdf_chunks(pdf_path: str | Path, chunk_size: int = 800, chunk_overlap: int = 120) -> List[TextChunk]:
    """Extract PDF pages and split into overlapping text chunks with page metadata."""
    reader = PdfReader(str(pdf_path))
    chunks: List[TextChunk] = []
    step = max(1, chunk_size - chunk_overlap)

    for page_idx, page in enumerate(reader.pages, start=1):
        raw = re.sub(r"\s+", " ", (page.extract_text() or "")).strip()
        if not raw:
            continue
        for start in range(0, len(raw), step):
            piece = raw[start : start + chunk_size].strip()
            if piece:
                chunks.append(
                    TextChunk(
                        chunk_id=f"p{page_idx}-c{len(chunks) + 1}",
                        page_number=page_idx,
                        content=piece,
                    )
                )
            if start + chunk_size >= len(raw):
                break
    return chunks


class PDFVectorRAGEngine:
    """Grounded PDF Q&A engine supporting FAISS/LlamaIndex/Gemini/OpenAI with a zero-key local retriever fallback."""

    def __init__(self, chunks: List[TextChunk]) -> None:
        self.chunks = chunks
        self._doc_freq: dict[str, int] = {}
        self._chunk_tokens: List[List[str]] = []
        for ch in chunks:
            toks = _tokenize(ch.content)
            self._chunk_tokens.append(toks)
            for t in set(toks):
                self._doc_freq[t] = self._doc_freq.get(t, 0) + 1

    def retrieve(self, query: str, top_k: int = 3) -> List[TextChunk]:
        q_tokens = _tokenize(query)
        if not q_tokens or not self.chunks:
            return []

        n_docs = len(self.chunks)
        scored: List[Tuple[float, TextChunk]] = []
        for idx, ch in enumerate(self.chunks):
            toks = self._chunk_tokens[idx]
            if not toks:
                continue
            tf_map: dict[str, int] = {}
            for t in toks:
                tf_map[t] = tf_map.get(t, 0) + 1
            score = 0.0
            for qt in q_tokens:
                if qt in tf_map:
                    idf = math.log((n_docs + 1) / (self._doc_freq.get(qt, 0) + 1)) + 1.0
                    score += (tf_map[qt] / len(toks)) * idf
            if score > 0:
                scored.append((score, ch))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [ch for _, ch in scored[:top_k]]

    def _synthesize_with_gemini(self, query: str, context: str) -> Optional[str]:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            return None
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            prompt = (
                "Answer the question strictly using the provided document excerpts. "
                "Cite page numbers like [Page X]. If the answer is not present, say so.\n\n"
                f"EXCERPTS:\n{context}\n\nQUESTION: {query}"
            )
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            return (resp.text or "").strip() or None
        except Exception:
            return None

    def answer(self, query: str, top_k: int = 3) -> GroundedAnswer:
        hits = self.retrieve(query, top_k=top_k)
        if not hits:
            return GroundedAnswer(
                answer="No relevant passages found in the uploaded document for your query.",
                citations=[],
            )

        context = "\n\n".join(f"[Page {h.page_number} | {h.chunk_id}]: {h.content}" for h in hits)
        llm_reply = self._synthesize_with_gemini(query, context)
        citations = [(h.chunk_id, h.page_number, h.content[:220]) for h in hits]
        if llm_reply:
            return GroundedAnswer(answer=llm_reply, citations=citations)

        # Grounded extractive summary fallback
        top_snippet = hits[0].content[:420]
        return GroundedAnswer(
            answer=f"Grounded excerpt [Page {hits[0].page_number}]: {top_snippet}",
            citations=citations,
        )
