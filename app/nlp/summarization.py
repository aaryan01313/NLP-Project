"""Extractive text summarization using TF-IDF scoring and TextRank PageRank.

Selects the most informative original sentences without rewriting or fabricating text.
"""

from __future__ import annotations

import math
from collections import Counter

from app.nlp.preprocessing import DEFAULT_STOPWORDS
from app.nlp.tokenization import rule_based_tokenize, sentence_tokenize


def _sent_tokens(sentence: str) -> list[str]:
    return [
        t.lower()
        for t in rule_based_tokenize(sentence)
        if t.isalpha() and len(t) > 2 and t.lower() not in DEFAULT_STOPWORDS
    ]


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    dot = sum(a[w] * b[w] for w in common)
    mag_a = math.sqrt(sum(v * v for v in a.values()))
    mag_b = math.sqrt(sum(v * v for v in b.values()))
    return dot / (mag_a * mag_b) if mag_a and mag_b else 0.0


def summarize_text(text: str, num_sentences: int = 3, method: str = "textrank") -> dict[str, object]:
    """Produce an extractive summary preserving original sentence order."""
    sentences = sentence_tokenize(text)
    if not sentences:
        return {"method": method, "summary": "", "selected_sentences": [], "total_sentences": 0}
    if len(sentences) <= num_sentences:
        return {
            "method": method,
            "summary": " ".join(sentences),
            "selected_sentences": [
                {"index": i, "sentence": s, "score": 1.0} for i, s in enumerate(sentences)
            ],
            "total_sentences": len(sentences),
        }

    tokenized = [_sent_tokens(s) for s in sentences]
    n = len(sentences)

    if method == "tfidf":
        doc_freq: Counter[str] = Counter()
        for toks in tokenized:
            doc_freq.update(set(toks))
        scores = []
        for toks in tokenized:
            if not toks:
                scores.append(0.0)
                continue
            tf = Counter(toks)
            score = sum((cnt / len(toks)) * (math.log((n + 1) / (doc_freq[w] + 1)) + 1.0) for w, cnt in tf.items())
            scores.append(score)
    else:
        # TextRank over sentence cosine-similarity graph.
        counters = [Counter(toks) for toks in tokenized]
        sim = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                s = _cosine_counter(counters[i], counters[j])
                sim[i][j] = s
                sim[j][i] = s

        damping = 0.85
        scores = [1.0 / n] * n
        for _ in range(25):
            new_scores = [0.0] * n
            for i in range(n):
                rank_sum = 0.0
                for j in range(n):
                    if i == j or sim[j][i] == 0.0:
                        continue
                    row_sum = sum(sim[j])
                    if row_sum > 0:
                        rank_sum += (sim[j][i] / row_sum) * scores[j]
                new_scores[i] = (1.0 - damping) / n + damping * rank_sum
            scores = new_scores

    ranked_indices = sorted(range(n), key=lambda i: scores[i], reverse=True)[:num_sentences]
    ordered = sorted(ranked_indices)
    selected = [
        {"index": idx, "sentence": sentences[idx], "score": round(scores[idx], 6)}
        for idx in ordered
    ]
    return {
        "method": method,
        "summary": " ".join(item["sentence"] for item in selected),
        "selected_sentences": selected,
        "total_sentences": n,
    }
