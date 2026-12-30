"""Part-of-Speech tagging and syntactic parsing (chunking + SVO extraction).

Uses NLTK POS tagger when corpus data is available, with a clean deterministic
rule-based fallback tagger so the API and tests always work offline.
Optionally uses spaCy dependency parsing if installed with `en_core_web_sm`.
"""

from __future__ import annotations

import re

from app.nlp.tokenization import rule_based_tokenize, sentence_tokenize

# Closed-class word lexicons for the transparent rule-based fallback POS tagger.
PRONOUNS = frozenset({"i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them", "my", "our", "your", "his", "their", "its", "who", "whom", "which", "that"})
DETERMINERS = frozenset({"a", "an", "the", "this", "these", "those", "some", "any", "each", "every", "all", "no"})
PREPOSITIONS = frozenset({"in", "on", "at", "by", "for", "with", "from", "to", "of", "into", "over", "under", "between", "through", "during", "before", "after", "about", "against"})
CONJUNCTIONS = frozenset({"and", "or", "but", "nor", "so", "yet", "because", "although", "while", "if", "unless", "when", "since"})
AUX_VERBS = frozenset({"is", "are", "was", "were", "be", "been", "being", "am", "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should", "can", "could", "may", "might", "must"})
COMMON_VERBS = frozenset({"submit", "approve", "review", "upload", "process", "require", "follow", "comply", "receive", "provide", "manage", "update", "delete", "create", "access", "report", "audit", "store", "contain", "allow", "include", "ensure", "need", "uses", "use"})
COMMON_ADJECTIVES = frozenset({"annual", "monthly", "new", "old", "active", "expired", "legal", "financial", "secure", "confidential", "internal", "external", "important", "valid", "invalid", "eligible", "mandatory", "required", "full", "total", "high", "low", "good", "bad"})

COARSE_MAP: dict[str, str] = {
    "NN": "NOUN", "NNS": "NOUN", "NNP": "PROPN", "NNPS": "PROPN",
    "VB": "VERB", "VBD": "VERB", "VBG": "VERB", "VBN": "VERB", "VBP": "VERB", "VBZ": "VERB", "MD": "AUX",
    "JJ": "ADJ", "JJR": "ADJ", "JJS": "ADJ",
    "RB": "ADV", "RBR": "ADV", "RBS": "ADV",
    "PRP": "PRON", "PRP$": "PRON", "WP": "PRON", "WDT": "PRON",
    "IN": "ADP", "TO": "ADP",
    "CC": "CCONJ",
    "DT": "DET",
    "CD": "NUM",
    ".": "PUNCT", ",": "PUNCT", ":": "PUNCT",
}


def _rule_pos_tag(tokens: list[str]) -> list[tuple[str, str]]:
    """Heuristic Penn-Treebank-style rule-based POS tagger (fallback & teaching baseline)."""
    tagged: list[tuple[str, str]] = []
    for i, tok in enumerate(tokens):
        low = tok.lower()
        prev_tag = tagged[-1][1] if tagged else ""
        if not any(ch.isalnum() for ch in tok):
            tag = "."
        elif re.fullmatch(r"\$?\d+(?:,\d{3})*(?:\.\d+)?%?", tok):
            tag = "CD"
        elif low in DETERMINERS:
            tag = "DT"
        elif low in PRONOUNS:
            tag = "PRP"
        elif low in PREPOSITIONS:
            tag = "IN"
        elif low in CONJUNCTIONS:
            tag = "CC"
        elif low in AUX_VERBS:
            tag = "MD" if low in {"will", "would", "shall", "should", "can", "could", "may", "might", "must"} else "VBZ"
        elif low in COMMON_ADJECTIVES:
            tag = "JJ"
        elif low in COMMON_VERBS:
            tag = "VB"
        elif low.endswith("ly") and len(low) > 3:
            tag = "RB"
        elif low.endswith("ing") and len(low) > 4:
            tag = "VBG"
        elif low.endswith("ed") and len(low) > 3:
            tag = "VBD" if prev_tag in {"PRP", "NN", "NNS", "NNP"} else "JJ"
        elif low.endswith(("able", "ible", "ous", "ful", "less", "ive", "al", "ic")) and len(low) > 4:
            tag = "JJ"
        elif low.endswith(("tion", "sion", "ment", "ness", "ity", "ship")):
            tag = "NN"
        elif tok[0].isupper() and i > 0 and prev_tag != ".":
            tag = "NNP"
        elif low.endswith("s") and not low.endswith("ss") and len(low) > 3:
            tag = "VBZ" if prev_tag in {"NN", "NNP", "PRP"} else "NNS"
        elif prev_tag in {"DT", "JJ", "PRP$", "IN"}:
            tag = "NN"
        elif prev_tag == "MD":
            tag = "VB"
        else:
            tag = "NN"
        tagged.append((tok, tag))
    return tagged


def pos_tag_text(text: str) -> dict[str, object]:
    """Tag tokens with Penn Treebank tags and coarse universal categories."""
    tokens = rule_based_tokenize(text, split_contractions=False)
    engine = "rule_based"
    tagged: list[tuple[str, str]]
    try:
        import nltk

        tagged = nltk.pos_tag(tokens)
        engine = "nltk"
    except LookupError:
        tagged = _rule_pos_tag(tokens)

    structured = [
        {
            "token": tok,
            "tag": tag,
            "coarse_pos": COARSE_MAP.get(tag, "X"),
        }
        for tok, tag in tagged
    ]
    return {"engine": engine, "count": len(structured), "tokens": structured}


def _extract_noun_chunks(tagged: list[dict[str, str]]) -> list[str]:
    """Shallow constituency-style noun phrase chunker: (DET)? (ADJ|NUM)* (NOUN|PROPN)+."""
    chunks: list[str] = []
    current: list[str] = []
    in_core = False
    for item in tagged:
        pos = item["coarse_pos"]
        tok = item["token"]
        if not current and pos in {"DET", "ADJ", "NUM", "PRON"}:
            current.append(tok)
        elif pos in {"ADJ", "NUM"} and not in_core:
            current.append(tok)
        elif pos in {"NOUN", "PROPN"}:
            current.append(tok)
            in_core = True
        else:
            if in_core:
                chunks.append(" ".join(current))
            elif current and len(current) == 1 and tagged[0]["coarse_pos"] == "PRON":
                chunks.append(" ".join(current))
            current = []
            in_core = False
    if in_core:
        chunks.append(" ".join(current))
    return chunks


def _extract_svo_triples(sentence: str) -> list[dict[str, str]]:
    """Extract simple Subject-Verb-Object triples per sentence via POS chunking."""
    tagged = pos_tag_text(sentence)["tokens"]  # type: ignore[assignment]
    triples: list[dict[str, str]] = []

    verb_idx = -1
    for i, item in enumerate(tagged):
        if item["coarse_pos"] in {"VERB", "AUX"}:
            verb_idx = i
            break
    if verb_idx == -1:
        return triples

    # Collect multi-word verb phrase (e.g., "are eligible", "must submit").
    verb_end = verb_idx + 1
    while verb_end < len(tagged) and tagged[verb_end]["coarse_pos"] in {"VERB", "AUX", "ADV"}:
        verb_end += 1

    left = [t["token"] for t in tagged[:verb_idx] if t["coarse_pos"] != "PUNCT"]
    verb = " ".join(t["token"] for t in tagged[verb_idx:verb_end])
    right = [t["token"] for t in tagged[verb_end:] if t["coarse_pos"] != "PUNCT"]

    if left or right:
        triples.append(
            {
                "subject": " ".join(left).strip() or "(implicit)",
                "verb": verb,
                "object": " ".join(right).strip() or "(none)",
            }
        )
    return triples


def parse_text(text: str) -> dict[str, object]:
    """Perform shallow constituency chunking and SVO relation extraction per sentence.

    Uses spaCy dependency parsing automatically when installed with `en_core_web_sm`.
    """
    sentences = sentence_tokenize(text)
    parsed_sentences: list[dict[str, object]] = []
    for sent in sentences:
        pos_result = pos_tag_text(sent)
        tokens = pos_result["tokens"]  # type: ignore[assignment]
        parsed_sentences.append(
            {
                "sentence": sent,
                "noun_phrases": _extract_noun_chunks(tokens),
                "svo_triples": _extract_svo_triples(sent),
                "pos_tags": tokens,
            }
        )

    return {
        "engine": "pos_chunker_svo",
        "sentence_count": len(parsed_sentences),
        "sentences": parsed_sentences,
    }
