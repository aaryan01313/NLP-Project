"""N-gram Language Model (Unigram, Bigram, Trigram) with Laplace smoothing.

Explicitly computes:
- Unigram / Bigram / Trigram frequency tables
- Maximum Likelihood Estimate (MLE) and Laplace-smoothed conditional probabilities
  P(w_n | w_{n-1}) = (count(w_{n-1}, w_n) + alpha) / (count(w_{n-1}) + alpha * V)
- Next-word probability prediction
- Corpus perplexity on held-out text
"""

from __future__ import annotations

import math
from collections import Counter

from app.nlp.tokenization import rule_based_tokenize, sentence_tokenize

BOS = "<BOS>"
EOS = "<EOS>"


class NGramLanguageModel:
    """Explicit statistical n-gram language model up to trigrams."""

    def __init__(self, smoothing_alpha: float = 1.0) -> None:
        self.alpha = smoothing_alpha
        self.unigrams: Counter[str] = Counter()
        self.bigrams: Counter[tuple[str, str]] = Counter()
        self.trigrams: Counter[tuple[str, str, str]] = Counter()
        self.total_tokens: int = 0

    def _tokenize_sentence(self, sentence: str) -> list[str]:
        tokens = [t.lower() for t in rule_based_tokenize(sentence) if any(ch.isalnum() for ch in t)]
        return tokens

    def fit(self, corpus: list[str] | str) -> NGramLanguageModel:
        """Train n-gram counts over a string or list of documents."""
        docs = [corpus] if isinstance(corpus, str) else corpus
        for doc in docs:
            for sent in sentence_tokenize(doc):
                toks = self._tokenize_sentence(sent)
                if not toks:
                    continue
                padded_bi = [BOS] + toks + [EOS]
                padded_tri = [BOS, BOS] + toks + [EOS]
                self.unigrams.update(toks + [EOS])
                self.total_tokens += len(toks) + 1
                for i in range(len(padded_bi) - 1):
                    self.bigrams[(padded_bi[i], padded_bi[i + 1])] += 1
                for i in range(len(padded_tri) - 2):
                    self.trigrams[(padded_tri[i], padded_tri[i + 1], padded_tri[i + 2])] += 1
        return self

    @property
    def vocab_size(self) -> int:
        return max(len(self.unigrams), 1)

    def unigram_probability(self, word: str, smoothed: bool = True) -> float:
        w = word.lower()
        c = self.unigrams.get(w, 0)
        if not smoothed:
            return c / self.total_tokens if self.total_tokens else 0.0
        return (c + self.alpha) / (self.total_tokens + self.alpha * self.vocab_size)

    def bigram_probability(self, prev_word: str, word: str, smoothed: bool = True) -> float:
        """Estimate P(word | prev_word) using MLE or Laplace (add-alpha) smoothing."""
        w1, w2 = prev_word.lower(), word.lower()
        if w1 == "<bos>":
            w1 = BOS
        if w2 == "<eos>":
            w2 = EOS
        joint = self.bigrams.get((w1, w2), 0)
        if w1 == BOS:
            denom = sum(cnt for (a, _), cnt in self.bigrams.items() if a == BOS)
        else:
            denom = self.unigrams.get(w1, 0)
        if not smoothed:
            return joint / denom if denom else 0.0
        return (joint + self.alpha) / (denom + self.alpha * self.vocab_size)

    def trigram_probability(self, w1: str, w2: str, w3: str, smoothed: bool = True) -> float:
        """Estimate P(w3 | w1, w2) using MLE or Laplace smoothing."""
        t1 = BOS if w1.lower() == "<bos>" else w1.lower()
        t2 = BOS if w2.lower() == "<bos>" else w2.lower()
        t3 = EOS if w3.lower() == "<eos>" else w3.lower()
        joint = self.trigrams.get((t1, t2, t3), 0)
        denom = self.bigrams.get((t1, t2), 0)
        if not smoothed:
            return joint / denom if denom else 0.0
        return (joint + self.alpha) / (denom + self.alpha * self.vocab_size)

    def predict_next(self, context: str, top_k: int = 5) -> list[dict[str, object]]:
        """Predict most likely next words using trigram backoff to bigram."""
        toks = self._tokenize_sentence(context)
        candidates: list[dict[str, object]] = []

        if len(toks) >= 2:
            w1, w2 = toks[-2], toks[-1]
            tri_hits = {w3: cnt for (a, b, w3), cnt in self.trigrams.items() if a == w1 and b == w2 and w3 != EOS}
            if tri_hits:
                for w3, cnt in sorted(tri_hits.items(), key=lambda x: x[1], reverse=True)[:top_k]:
                    candidates.append(
                        {
                            "word": w3,
                            "count": cnt,
                            "probability": round(self.trigram_probability(w1, w2, w3, smoothed=True), 6),
                            "model": "trigram",
                        }
                    )
                return candidates

        if len(toks) >= 1:
            w1 = toks[-1]
            bi_hits = {w2: cnt for (a, w2), cnt in self.bigrams.items() if a == w1 and w2 != EOS}
            for w2, cnt in sorted(bi_hits.items(), key=lambda x: x[1], reverse=True)[:top_k]:
                candidates.append(
                    {
                        "word": w2,
                        "count": cnt,
                        "probability": round(self.bigram_probability(w1, w2, smoothed=True), 6),
                        "model": "bigram",
                    }
                )
        return candidates

    def stats(self, top_k: int = 10) -> dict[str, object]:
        """Return summary statistics and top unigrams/bigrams/trigrams."""
        return {
            "total_tokens": self.total_tokens,
            "vocab_size": len(self.unigrams),
            "smoothing_alpha": self.alpha,
            "top_unigrams": [
                {"token": tok, "count": cnt, "probability": round(self.unigram_probability(tok), 6)}
                for tok, cnt in self.unigrams.most_common(top_k)
                if tok != EOS
            ][:top_k],
            "top_bigrams": [
                {
                    "bigram": f"{a} {b}",
                    "count": cnt,
                    "conditional_prob": round(self.bigram_probability(a, b, smoothed=True), 6),
                }
                for (a, b), cnt in self.bigrams.most_common(top_k * 2)
                if a != BOS and b != EOS
            ][:top_k],
            "top_trigrams": [
                {
                    "trigram": f"{a} {b} {c}",
                    "count": cnt,
                    "conditional_prob": round(self.trigram_probability(a, b, c, smoothed=True), 6),
                }
                for (a, b, c), cnt in self.trigrams.most_common(top_k * 2)
                if a != BOS and b != BOS and c != EOS
            ][:top_k],
        }

    def bigram_perplexity(self, text: str) -> float:
        """Compute Laplace-smoothed bigram perplexity on a text snippet."""
        log_prob_sum = 0.0
        n = 0
        for sent in sentence_tokenize(text):
            toks = self._tokenize_sentence(sent)
            if not toks:
                continue
            padded = [BOS] + toks + [EOS]
            for i in range(len(padded) - 1):
                p = self.bigram_probability(padded[i], padded[i + 1], smoothed=True)
                log_prob_sum += math.log(max(p, 1e-12))
                n += 1
        return round(math.exp(-log_prob_sum / n), 4) if n else 0.0
