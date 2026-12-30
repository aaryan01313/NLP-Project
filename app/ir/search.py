"""Intelligent Information Retrieval engine implemented explicitly from scratch.

Implements:
- Inverted Index (term -> posting list of chunk IDs and term frequencies)
- TF-IDF + Cosine Similarity retrieval
- BM25 ranking (configurable k1 and b)
- Lexicon / synonym query expansion
- Hybrid weighted combination of normalized TF-IDF cosine + BM25 scores
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict

from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk, SearchHistory
from app.nlp.lexicon import get_synonyms_for_expansion
from app.nlp.preprocessing import PreprocessConfig, preprocess_text


def _tokenize_for_ir(text: str) -> list[str]:
    return list(preprocess_text(text, PreprocessConfig(remove_stopwords=True, use_lemmatization=True))["tokens"])  # type: ignore[arg-type]


class SearchIndex:
    """In-memory Inverted Index + TF-IDF + BM25 built over document chunks."""

    def __init__(self, chunks: list[dict[str, object]]) -> None:
        self.chunks = chunks
        self.doc_tokens: list[list[str]] = []
        self.inverted_index: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.df: Counter[str] = Counter()
        self.doc_lengths: list[int] = []
        self.n_docs = len(chunks)

        for idx, ch in enumerate(chunks):
            toks = _tokenize_for_ir(str(ch["text"]))
            self.doc_tokens.append(toks)
            self.doc_lengths.append(len(toks))
            tf = Counter(toks)
            for term, freq in tf.items():
                self.inverted_index[term].append((idx, freq))
                self.df[term] += 1

        self.avgdl = (sum(self.doc_lengths) / self.n_docs) if self.n_docs else 0.0
        self.idf_tfidf = {
            term: math.log((self.n_docs + 1) / (df + 1)) + 1.0 for term, df in self.df.items()
        }
        self.idf_bm25 = {
            term: math.log(((self.n_docs - df + 0.5) / (df + 0.5)) + 1.0)
            for term, df in self.df.items()
        }
        self._tfidf_vectors, self._tfidf_norms = self._build_tfidf_vectors()

    def _build_tfidf_vectors(self) -> tuple[list[dict[str, float]], list[float]]:
        vectors: list[dict[str, float]] = []
        norms: list[float] = []
        for toks in self.doc_tokens:
            if not toks:
                vectors.append({})
                norms.append(0.0)
                continue
            tf = Counter(toks)
            length = len(toks)
            vec = {term: (cnt / length) * self.idf_tfidf.get(term, 1.0) for term, cnt in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values()))
            vectors.append(vec)
            norms.append(norm)
        return vectors, norms

    def expand_query(self, query_tokens: list[str], db: Session | None = None) -> tuple[list[str], dict[str, list[str]]]:
        """Expand query tokens using synonyms from the custom lexicon and WordNet."""
        expanded = list(query_tokens)
        expansion_map: dict[str, list[str]] = {}
        seen = set(query_tokens)
        for tok in query_tokens:
            syns = get_synonyms_for_expansion(tok, db=db)
            added = []
            for s in syns:
                for sub in _tokenize_for_ir(s):
                    if sub not in seen:
                        seen.add(sub)
                        expanded.append(sub)
                        added.append(sub)
            if added:
                expansion_map[tok] = added
        return expanded, expansion_map

    def search_tfidf(self, query_tokens: list[str]) -> dict[int, float]:
        if not query_tokens or self.n_docs == 0:
            return {}
        q_tf = Counter(query_tokens)
        q_len = len(query_tokens)
        q_vec = {t: (c / q_len) * self.idf_tfidf.get(t, 1.0) for t, c in q_tf.items() if t in self.idf_tfidf}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if not q_norm:
            return {}

        scores: dict[int, float] = defaultdict(float)
        candidate_ids: set[int] = set()
        for t in q_vec:
            for doc_idx, _ in self.inverted_index.get(t, []):
                candidate_ids.add(doc_idx)

        for idx in candidate_ids:
            d_vec = self._tfidf_vectors[idx]
            d_norm = self._tfidf_norms[idx]
            if not d_norm:
                continue
            dot = sum(w * d_vec.get(t, 0.0) for t, w in q_vec.items())
            if dot > 0:
                scores[idx] = dot / (q_norm * d_norm)
        return dict(scores)

    def search_bm25(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> dict[int, float]:
        """Compute BM25 relevance scores using the inverted index."""
        if not query_tokens or self.n_docs == 0 or self.avgdl == 0:
            return {}
        scores: dict[int, float] = defaultdict(float)
        for term in set(query_tokens):
            postings = self.inverted_index.get(term)
            if not postings:
                continue
            idf = self.idf_bm25.get(term, 0.0)
            for doc_idx, freq in postings:
                dl = self.doc_lengths[doc_idx]
                denom = freq + k1 * (1.0 - b + b * (dl / self.avgdl))
                scores[doc_idx] += idf * ((freq * (k1 + 1.0)) / denom)
        return dict(scores)

    def get_index_stats(self) -> dict[str, object]:
        return {
            "total_chunks": self.n_docs,
            "vocabulary_size": len(self.inverted_index),
            "avg_chunk_length": round(self.avgdl, 2),
        }


def _normalize_scores(raw: dict[int, float]) -> dict[int, float]:
    if not raw:
        return {}
    max_val = max(raw.values())
    if max_val <= 0:
        return {k: 0.0 for k in raw}
    return {k: v / max_val for k, v in raw.items()}


def _make_snippet(text: str, query_terms: list[str], max_chars: int = 260) -> str:
    lower = text.lower()
    pos = -1
    for t in query_terms:
        idx = lower.find(t.lower())
        if idx != -1:
            pos = idx
            break
    if pos == -1:
        return text[:max_chars] + ("..." if len(text) > max_chars else "")
    start = max(0, pos - 60)
    end = min(len(text), pos + max_chars - 60)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end].strip()}{suffix}"


def execute_search(
    db: Session,
    query: str,
    mode: str = "bm25",
    top_k: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
    alpha: float = 0.65,
    beta: float = 0.35,
    expand_synonyms: bool = True,
    department: str | None = None,
    category: str | None = None,
) -> dict[str, object]:
    """Run keyword (TF-IDF), BM25, or hybrid (normalized BM25 + TF-IDF) search."""
    start_time = time.perf_counter()

    stmt = db.query(DocumentChunk, Document).join(Document, DocumentChunk.document_id == Document.id)
    if department:
        stmt = stmt.filter(Document.department == department)
    if category:
        stmt = stmt.filter(Document.category == category)
    rows = stmt.all()

    chunks_data = [
        {
            "chunk_id": chunk.id,
            "document_id": doc.id,
            "title": doc.title,
            "page_number": chunk.page_number,
            "department": doc.department,
            "category": doc.category,
            "version": doc.version,
            "status": doc.status,
            "text": chunk.text,
        }
        for chunk, doc in rows
    ]

    index = SearchIndex(chunks_data)
    q_tokens = _tokenize_for_ir(query)
    expansion_map: dict[str, list[str]] = {}
    search_tokens = q_tokens
    if expand_synonyms and q_tokens:
        search_tokens, expansion_map = index.expand_query(q_tokens, db=db)

    if mode == "tfidf":
        raw_scores = index.search_tfidf(search_tokens)
    elif mode == "hybrid":
        bm25_norm = _normalize_scores(index.search_bm25(search_tokens, k1=k1, b=b))
        tfidf_norm = _normalize_scores(index.search_tfidf(search_tokens))
        all_ids = set(bm25_norm) | set(tfidf_norm)
        raw_scores = {
            idx: alpha * bm25_norm.get(idx, 0.0) + beta * tfidf_norm.get(idx, 0.0)
            for idx in all_ids
        }
    else:
        raw_scores = index.search_bm25(search_tokens, k1=k1, b=b)

    ranked = sorted(raw_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    results = []
    for idx, score in ranked:
        ch = chunks_data[idx]
        results.append(
            {
                "document_id": ch["document_id"],
                "title": ch["title"],
                "page_number": ch["page_number"],
                "department": ch["department"],
                "category": ch["category"],
                "version": ch["version"],
                "status": ch["status"],
                "score": round(score, 4),
                "passage": _make_snippet(str(ch["text"]), search_tokens),
            }
        )

    latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    db.add(SearchHistory(query=query, mode=mode, result_count=len(results), latency_ms=latency_ms))
    db.commit()

    return {
        "query": query,
        "mode": mode,
        "query_tokens": q_tokens,
        "expanded_terms": expansion_map,
        "result_count": len(results),
        "latency_ms": latency_ms,
        "index_stats": index.get_index_stats(),
        "results": results,
    }
