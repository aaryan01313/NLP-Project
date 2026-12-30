"""Lexical semantics module using WordNet (with transparent fallback).

Clearly distinguishes:
- Lexical similarity (taxonomy/synset overlap via WordNet Wu-Palmer / path similarity)
- Contextual semantic similarity (which requires distributional/embedding models)
"""

from __future__ import annotations

from app.nlp.lexicon import BUILTIN_RELATIONS


def get_lexical_relations(word: str) -> dict[str, object]:
    """Retrieve synonyms, antonyms, hypernyms, and word senses for a term."""
    lower = word.strip().lower()
    try:
        from nltk.corpus import wordnet as wn

        synsets = wn.synsets(lower)
        if synsets:
            synonyms: set[str] = set()
            antonyms: set[str] = set()
            hypernyms: set[str] = set()
            senses: list[dict[str, object]] = []
            for syn in synsets[:5]:
                senses.append(
                    {
                        "synset": syn.name(),
                        "pos": syn.pos(),
                        "definition": syn.definition(),
                        "examples": syn.examples()[:2],
                    }
                )
                for h in syn.hypernyms():
                    hypernyms.add(h.lemmas()[0].name().replace("_", " "))
                for lemma in syn.lemmas():
                    name = lemma.name().replace("_", " ")
                    if name.lower() != lower:
                        synonyms.add(name)
                    for ant in lemma.antonyms():
                        antonyms.add(ant.name().replace("_", " "))
            return {
                "word": lower,
                "source": "wordnet",
                "senses": senses,
                "synonyms": sorted(synonyms)[:15],
                "antonyms": sorted(antonyms)[:10],
                "hypernyms": sorted(hypernyms)[:10],
            }
    except LookupError:
        pass

    fallback = BUILTIN_RELATIONS.get(lower)
    if fallback:
        return {
            "word": lower,
            "source": "builtin_lexicon",
            "senses": [{"definition": fallback["definition"], "pos": fallback["part_of_speech"]}],
            "synonyms": fallback["synonyms"],
            "antonyms": fallback["antonyms"],
            "hypernyms": [],
        }

    return {
        "word": lower,
        "source": "none",
        "senses": [],
        "synonyms": [],
        "antonyms": [],
        "hypernyms": [],
        "note": "Install NLTK WordNet data (`nltk.download('wordnet')`) for full English coverage.",
    }


def compute_lexical_similarity(word_a: str, word_b: str) -> dict[str, object]:
    """Compute lexical taxonomy similarity (Wu-Palmer & path) between two words."""
    a, b = word_a.strip().lower(), word_b.strip().lower()
    if a == b:
        return {
            "word_a": a,
            "word_b": b,
            "similarity_type": "lexical",
            "wup_similarity": 1.0,
            "path_similarity": 1.0,
            "source": "identity",
        }

    try:
        from nltk.corpus import wordnet as wn

        syns_a = wn.synsets(a)
        syns_b = wn.synsets(b)
        if syns_a and syns_b:
            best_wup = 0.0
            best_path = 0.0
            for sa in syns_a[:4]:
                for sb in syns_b[:4]:
                    wup = sa.wup_similarity(sb)
                    path = sa.path_similarity(sb)
                    if wup is not None and wup > best_wup:
                        best_wup = float(wup)
                    if path is not None and path > best_path:
                        best_path = float(path)
            return {
                "word_a": a,
                "word_b": b,
                "similarity_type": "lexical (WordNet taxonomy)",
                "wup_similarity": round(best_wup, 4),
                "path_similarity": round(best_path, 4),
                "source": "wordnet",
                "note": "Measures taxonomy closeness in WordNet, not contextual embedding similarity.",
            }
    except LookupError:
        pass

    # Fallback: Jaccard overlap over built-in synonym sets + exact match.
    set_a = {a} | set(BUILTIN_RELATIONS.get(a, {}).get("synonyms", []))  # type: ignore[arg-type]
    set_b = {b} | set(BUILTIN_RELATIONS.get(b, {}).get("synonyms", []))  # type: ignore[arg-type]
    union = set_a | set_b
    overlap = len(set_a & set_b) / len(union) if union else 0.0
    return {
        "word_a": a,
        "word_b": b,
        "similarity_type": "lexical (synonym-set Jaccard)",
        "jaccard_similarity": round(overlap, 4),
        "source": "builtin_lexicon",
        "note": "WordNet unavailable; used built-in enterprise synonym overlap.",
    }
