"""Tokenization module: sentence segmentation and tokenizer comparison.

Implements:
- Whitespace tokenization (baseline)
- Regex tokenization (word/number/punctuation aware)
- Rule-based tokenization (handles contractions, abbreviations, numbers, URLs/emails, punctuation)
- Sentence segmentation (abbreviation-aware boundary detection)
"""

from __future__ import annotations

import re

ABBREVIATIONS = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "vs",
        "etc",
        "e.g",
        "i.e",
        "fig",
        "no",
        "inc",
        "ltd",
        "co",
        "dept",
        "sec",
        "vol",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)

# Common English contraction expansions for rule-based splitting.
CONTRACTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(can)('t)\b", re.IGNORECASE), r"\1 n't"),
    (re.compile(r"\b(won)('t)\b", re.IGNORECASE), r"\1 n't"),
    (re.compile(r"\b(shan)('t)\b", re.IGNORECASE), r"\1 n't"),
    (re.compile(r"\b([a-zA-Z]+)(n't)\b"), r"\1 \2"),
    (re.compile(r"\b([a-zA-Z]+)('re|'ve|'ll|'d|'m|'s)\b"), r"\1 \2"),
]

REGEX_TOKEN_PATTERN = re.compile(
    r"""
    (?:https?://\S+|www\.\S+)                     # URLs
    | (?:[\w.+-]+@[\w-]+\.[\w.-]+)                # Emails
    | (?:\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?)       # Currency, numbers, percentages
    | (?:[A-Za-z]+(?:'[A-Za-z]+)?)                # Words & contractions
    | (?:[^\s\w])                                 # Individual punctuation marks
    """,
    re.VERBOSE,
)


def whitespace_tokenize(text: str) -> list[str]:
    """Baseline tokenizer splitting strictly on whitespace."""
    return text.split()


def regex_tokenize(text: str) -> list[str]:
    """Regular-expression tokenizer preserving URLs, emails, numbers, and punctuation."""
    return REGEX_TOKEN_PATTERN.findall(text)


def rule_based_tokenize(text: str, split_contractions: bool = True) -> list[str]:
    """Rule-based tokenizer handling contractions, decimals, currencies, and punctuation."""
    if not text or not text.strip():
        return []
    working = text
    if split_contractions:
        for pattern, replacement in CONTRACTION_PATTERNS:
            working = pattern.sub(replacement, working)

    # Separate punctuation while keeping decimals/emails/URLs/contraction pieces intact.
    raw_tokens = regex_tokenize(working)
    tokens: list[str] = []
    for tok in raw_tokens:
        # Handle split contraction markers such as "'s", "n't", "'re".
        if tok == "'" and tokens:
            tokens.append(tok)
        else:
            tokens.append(tok)
    return tokens


def sentence_tokenize(text: str) -> list[str]:
    """Abbreviation-aware rule-based sentence segmenter."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    sentences: list[str] = []
    start = 0
    length = len(cleaned)
    i = 0
    while i < length:
        ch = cleaned[i]
        if ch in ".!?":
            # Skip repeated terminal punctuation like "!!!" or "..."
            end = i + 1
            while end < length and cleaned[end] in ".!?":
                end += 1

            # Check whether this period belongs to a decimal number (e.g., 3.14).
            if ch == "." and i > 0 and end < length and cleaned[i - 1].isdigit() and cleaned[end].isdigit():
                i = end
                continue

            # Check whether this period closes a known abbreviation (e.g., Dr., e.g.).
            if ch == ".":
                prefix = cleaned[start:i].split()
                last_word = prefix[-1].lower().strip("([\"'") if prefix else ""
                if last_word in ABBREVIATIONS or (len(last_word) == 1 and last_word.isalpha()):
                    i = end
                    continue

            # Require whitespace or end-of-string after sentence boundary.
            if end == length or cleaned[end].isspace():
                # Include closing quotes/brackets immediately following punctuation.
                while end < length and cleaned[end] in "\"')]}":
                    end += 1
                sent = cleaned[start:end].strip()
                if sent:
                    sentences.append(sent)
                while end < length and cleaned[end].isspace():
                    end += 1
                start = end
                i = end
                continue
            i = end
            continue
        i += 1

    remainder = cleaned[start:].strip()
    if remainder:
        sentences.append(remainder)
    return sentences


def compare_tokenizers(text: str) -> dict[str, object]:
    """Compare whitespace, regex, and rule-based tokenization outputs side-by-side."""
    ws = whitespace_tokenize(text)
    rx = regex_tokenize(text)
    rb = rule_based_tokenize(text, split_contractions=True)
    return {
        "whitespace": {"count": len(ws), "tokens": ws},
        "regex": {"count": len(rx), "tokens": rx},
        "rule_based": {"count": len(rb), "tokens": rb},
        "sentences": sentence_tokenize(text),
    }
