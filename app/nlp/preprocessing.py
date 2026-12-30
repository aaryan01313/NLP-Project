"""Configurable text preprocessing pipeline.

Always preserves the original text and produces normalized/tokenized output according to
task-specific flags (search, classification, n-gram modeling, morphology, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass

from app.nlp.morphology import rule_based_lemmatize, simple_stem
from app.nlp.orthography import (
    normalize_punctuation,
    normalize_spelling_variants,
    normalize_whitespace,
    unicode_normalize,
)
from app.nlp.tokenization import rule_based_tokenize, sentence_tokenize

DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
        "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
        "will", "with", "this", "these", "those", "or", "but", "not", "if", "then",
        "into", "than", "such", "their", "there", "they", "them", "been", "being",
        "have", "had", "do", "does", "did", "can", "could", "should", "would", "may",
        "might", "shall", "we", "our", "you", "your", "i", "me", "my", "all", "any",
        "each", "also", "about", "after", "before", "between", "during", "over", "under",
    }
)


@dataclass
class PreprocessConfig:
    lowercase: bool = True
    remove_punctuation: bool = True
    remove_stopwords: bool = True
    use_stemming: bool = False
    use_lemmatization: bool = True
    normalize_dialect: str | None = "us"
    keep_numbers: bool = True


def generate_ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    """Generate contiguous n-grams from a token list."""
    if n <= 0 or len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def preprocess_text(text: str, config: PreprocessConfig | None = None) -> dict[str, object]:
    """Run the configurable preprocessing pipeline while preserving original text."""
    cfg = config or PreprocessConfig()
    original = text

    step = unicode_normalize(text)
    sentences = sentence_tokenize(step)

    if cfg.normalize_dialect in {"us", "uk"}:
        step, _ = normalize_spelling_variants(step, target_dialect=cfg.normalize_dialect)
    step = normalize_punctuation(step, remove_punctuation=cfg.remove_punctuation)
    if cfg.lowercase:
        step = step.lower()
    step = normalize_whitespace(step)

    tokens = rule_based_tokenize(step, split_contractions=True)

    filtered: list[str] = []
    for tok in tokens:
        if cfg.remove_punctuation and tok in {"'s", "s'"}:
            continue
        if cfg.remove_punctuation and not any(ch.isalnum() for ch in tok):
            continue
        if cfg.remove_punctuation and tok.lower() == "s":
            continue
        if not cfg.keep_numbers and tok.replace(".", "").replace(",", "").isdigit():
            continue
        if cfg.remove_stopwords and tok.lower() in DEFAULT_STOPWORDS:
            continue
        filtered.append(tok)

    processed_tokens: list[str] = []
    for tok in filtered:
        if tok.isalpha():
            if cfg.use_stemming:
                tok = simple_stem(tok)
            elif cfg.use_lemmatization:
                tok = rule_based_lemmatize(tok)
        processed_tokens.append(tok)

    return {
        "original_text": original,
        "sentences": sentences,
        "tokens": processed_tokens,
        "processed_text": " ".join(processed_tokens),
        "bigrams": [" ".join(bg) for bg in generate_ngrams(processed_tokens, 2)],
        "trigrams": [" ".join(tg) for tg in generate_ngrams(processed_tokens, 3)],
    }
