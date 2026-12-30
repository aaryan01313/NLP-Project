"""Information Extraction: Named Entity Recognition + Keyword Extraction (RAKE, TextRank, TF-IDF).

All extracted entities retain character offsets (and optional page numbers) so every
result is traceable back to its source text.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from app.nlp.preprocessing import DEFAULT_STOPWORDS
from app.nlp.tokenization import rule_based_tokenize, sentence_tokenize

# Explicit regex patterns for enterprise entities.
ENTITY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("URL", re.compile(r"https?://\S+|www\.\S+")),
    ("MONEY", re.compile(r"(?:\$|USD\s?|INR\s?|EUR\s?|GBP\s?|₹|€|£)\s?\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?(?:\s?(?:million|billion|thousand|k|m|b))?\b", re.IGNORECASE)),
    ("PERCENT", re.compile(r"\b\d+(?:\.\d+)?%")),
    ("DATE", re.compile(
        r"\b(?:\d{4}-\d{2}-\d{2}"
        r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
        r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4})\b",
        re.IGNORECASE,
    )),
    ("DOC_ID", re.compile(r"\b[A-Z]{2,5}-\d{2,6}\b")),
    ("DURATION", re.compile(r"\b\d+(?:\.\d+)?\s+(?:day|days|week|weeks|month|months|year|years|hour|hours)\b", re.IGNORECASE)),
    ("ORG", re.compile(r"\b(?:[A-Z][a-zA-Z&]+\s+){0,3}(?:Inc\.|Ltd\.|LLC|Corp\.|Corporation|Bank|University|Department|Ministry|Committee|Technologies|Systems|Group|Solutions)\b")),
]

# Heuristic person-title pattern (e.g., "Dr. Jane Doe", "Mr. John Smith").
PERSON_PATTERN = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof)\.\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?")

# Simple known location cues after prepositions "in"/"at" (e.g., "in Mumbai", "in New York").
LOCATION_PATTERN = re.compile(r"\b(?:in|at|from)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)")


def extract_entities(text: str, page_number: int | None = None) -> list[dict[str, object]]:
    """Extract structured entities using explicit regex rules (plus optional spaCy if available)."""
    results: list[dict[str, object]] = []
    seen_spans: set[tuple[int, int, str]] = set()

    for label, pattern in ENTITY_PATTERNS:
        for m in pattern.finditer(text):
            span = (m.start(), m.end(), label)
            if span in seen_spans:
                continue
            seen_spans.add(span)
            results.append(
                {
                    "text": m.group(0).strip(),
                    "label": label,
                    "source": "regex",
                    "start_char": m.start(),
                    "end_char": m.end(),
                    "page_number": page_number,
                }
            )

    for m in PERSON_PATTERN.finditer(text):
        span = (m.start(), m.end(), "PERSON")
        if span not in seen_spans:
            seen_spans.add(span)
            results.append(
                {
                    "text": m.group(0).strip(),
                    "label": "PERSON",
                    "source": "rule",
                    "start_char": m.start(),
                    "end_char": m.end(),
                    "page_number": page_number,
                }
            )

    for m in LOCATION_PATTERN.finditer(text):
        loc = m.group(1)
        if loc.lower() in {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december", "accordance", "compliance", "addition", "general"}:
            continue
        start = m.start(1)
        end = m.end(1)
        span = (start, end, "GPE")
        if span not in seen_spans:
            seen_spans.add(span)
            results.append(
                {
                    "text": loc,
                    "label": "GPE",
                    "source": "rule",
                    "start_char": start,
                    "end_char": end,
                    "page_number": page_number,
                }
            )

    results.sort(key=lambda r: int(r["start_char"]))  # type: ignore[arg-type]
    return results


def rake_keywords(text: str, top_k: int = 10) -> list[dict[str, object]]:
    """Rapid Automatic Keyword Extraction (RAKE) implemented from scratch.

    Algorithm:
    1. Split text into candidate phrases using stopwords and punctuation as delimiters.
    2. Compute word degree (co-occurrences) and word frequency.
    3. Score each word as degree(w) / freq(w); sum word scores per candidate phrase.
    """
    raw_phrases = re.split(r"[,.;:!?\n\r()\[\]{}\"']+", text)
    candidates: list[list[str]] = []
    for chunk in raw_phrases:
        tokens = [t.lower() for t in rule_based_tokenize(chunk) if t.isalpha()]
        current: list[str] = []
        for tok in tokens:
            if tok in DEFAULT_STOPWORDS or len(tok) <= 2:
                if current:
                    candidates.append(current)
                    current = []
            else:
                current.append(tok)
        if current:
            candidates.append(current)

    word_freq: Counter[str] = Counter()
    word_degree: Counter[str] = Counter()
    for phrase in candidates:
        unique_len = len(phrase)
        for w in phrase:
            word_freq[w] += 1
            word_degree[w] += unique_len - 1

    word_score = {w: (word_degree[w] + word_freq[w]) / word_freq[w] for w in word_freq}
    phrase_scores: dict[str, float] = {}
    for phrase in candidates:
        joined = " ".join(phrase)
        phrase_scores[joined] = round(sum(word_score[w] for w in phrase), 4)

    ranked = sorted(phrase_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [{"keyword": kw, "score": sc, "method": "rake"} for kw, sc in ranked]


def textrank_keywords(text: str, top_k: int = 10, window: int = 3, damping: float = 0.85, iterations: int = 25) -> list[dict[str, object]]:
    """TextRank graph-based keyword extraction implemented from scratch using PageRank."""
    words = [
        t.lower()
        for t in rule_based_tokenize(text)
        if t.isalpha() and len(t) > 2 and t.lower() not in DEFAULT_STOPWORDS
    ]
    if not words:
        return []

    graph: dict[str, set[str]] = defaultdict(set)
    for i, w in enumerate(words):
        for j in range(i + 1, min(i + window, len(words))):
            if words[j] != w:
                graph[w].add(words[j])
                graph[words[j]].add(w)

    nodes = sorted(set(words))
    n = len(nodes)
    scores = {node: 1.0 / n for node in nodes}

    for _ in range(iterations):
        new_scores: dict[str, float] = {}
        for node in nodes:
            rank_sum = 0.0
            for neighbor in graph.get(node, set()):
                deg = len(graph[neighbor])
                if deg > 0:
                    rank_sum += scores[neighbor] / deg
            new_scores[node] = (1.0 - damping) / n + damping * rank_sum
        scores = new_scores

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [{"keyword": kw, "score": round(sc, 6), "method": "textrank"} for kw, sc in ranked]


def tfidf_keywords(text: str, corpus_texts: list[str] | None = None, top_k: int = 10) -> list[dict[str, object]]:
    """TF-IDF keyword ranking using sentences (or supplied corpus) for IDF."""
    docs = corpus_texts if corpus_texts and len(corpus_texts) > 1 else sentence_tokenize(text)
    if not docs:
        return []

    target_tokens = [
        t.lower()
        for t in rule_based_tokenize(text)
        if t.isalpha() and len(t) > 2 and t.lower() not in DEFAULT_STOPWORDS
    ]
    if not target_tokens:
        return []

    tf = Counter(target_tokens)
    total = len(target_tokens)
    num_docs = len(docs)
    doc_freq: Counter[str] = Counter()
    for d in docs:
        toks = {t.lower() for t in rule_based_tokenize(d) if t.isalpha() and len(t) > 2}
        doc_freq.update(toks)

    scores: dict[str, float] = {}
    for word, cnt in tf.items():
        idf = math.log((num_docs + 1) / (doc_freq.get(word, 0) + 1)) + 1.0
        scores[word] = (cnt / total) * idf

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [{"keyword": kw, "score": round(sc, 6), "method": "tfidf"} for kw, sc in ranked]


def extract_keywords(text: str, method: str = "all", top_k: int = 10) -> dict[str, object]:
    """Run one or all keyword extraction algorithms."""
    if method == "rake":
        return {"method": "rake", "keywords": rake_keywords(text, top_k=top_k)}
    if method == "textrank":
        return {"method": "textrank", "keywords": textrank_keywords(text, top_k=top_k)}
    if method == "tfidf":
        return {"method": "tfidf", "keywords": tfidf_keywords(text, top_k=top_k)}
    return {
        "rake": rake_keywords(text, top_k=top_k),
        "textrank": textrank_keywords(text, top_k=top_k),
        "tfidf": tfidf_keywords(text, top_k=top_k),
    }
