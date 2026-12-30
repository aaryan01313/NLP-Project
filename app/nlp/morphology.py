"""Morphological analysis: affix decomposition, inflectional/derivational tagging,
custom Porter-style suffix stripping (stemming), and rule-based lemmatization.

Explicitly distinguishes between:
- Morphological decomposition (prefix + root + suffix using known lexicon/rules)
- Stemming (heuristic suffix stripping, may yield non-words like 'happi')
- Lemmatization (dictionary/rule-based reduction to valid base form like 'happy')
"""

from __future__ import annotations

# Known prefixes with rough semantic/derivational meanings.
PREFIX_LEXICON: dict[str, str] = {
    "un": "negation / reversal",
    "dis": "negation / opposite",
    "non": "negation",
    "in": "negation",
    "im": "negation (before p/b/m)",
    "il": "negation (before l)",
    "ir": "negation (before r)",
    "re": "again / back",
    "pre": "before",
    "post": "after",
    "mis": "wrongly",
    "over": "excessive",
    "under": "insufficient",
    "sub": "below / secondary",
    "inter": "between",
    "multi": "many",
    "auto": "self",
}

# Suffix metadata distinguishing inflectional vs derivational morphology.
SUFFIX_LEXICON: dict[str, dict[str, str]] = {
    # Inflectional (do not change word class)
    "ing": {"type": "inflectional", "function": "progressive/participle"},
    "ed": {"type": "inflectional", "function": "past tense/participle"},
    "es": {"type": "inflectional", "function": "plural/3rd person singular"},
    "s": {"type": "inflectional", "function": "plural/3rd person singular"},
    "er": {"type": "inflectional_or_derivational", "function": "comparative or agent noun"},
    "est": {"type": "inflectional", "function": "superlative"},
    # Derivational (often change word class)
    "iness": {"type": "derivational", "function": "adjective -> noun (y->i)"},
    "ness": {"type": "derivational", "function": "adjective -> noun"},
    "ment": {"type": "derivational", "function": "verb -> noun"},
    "tion": {"type": "derivational", "function": "verb -> noun"},
    "ation": {"type": "derivational", "function": "verb -> noun"},
    "sion": {"type": "derivational", "function": "verb -> noun"},
    "ity": {"type": "derivational", "function": "adjective -> noun"},
    "able": {"type": "derivational", "function": "verb -> adjective"},
    "ible": {"type": "derivational", "function": "verb -> adjective"},
    "ful": {"type": "derivational", "function": "noun -> adjective"},
    "less": {"type": "derivational", "function": "noun -> adjective"},
    "ous": {"type": "derivational", "function": "noun -> adjective"},
    "ive": {"type": "derivational", "function": "verb -> adjective"},
    "al": {"type": "derivational", "function": "noun -> adjective"},
    "ize": {"type": "derivational", "function": "noun/adj -> verb"},
    "ise": {"type": "derivational", "function": "noun/adj -> verb"},
    "ily": {"type": "derivational", "function": "adjective -> adverb (y->i)"},
    "ly": {"type": "derivational", "function": "adjective -> adverb"},
    "ship": {"type": "derivational", "function": "noun -> abstract noun"},
}

# Small built-in root vocabulary so decomposition prefers real roots over blind splitting.
KNOWN_ROOTS: frozenset[str] = frozenset(
    {
        "happy",
        "policy",
        "employ",
        "manage",
        "govern",
        "comply",
        "secure",
        "access",
        "doc",
        "document",
        "inform",
        "organ",
        "organize",
        "organise",
        "approve",
        "review",
        "audit",
        "report",
        "use",
        "read",
        "write",
        "create",
        "update",
        "delete",
        "search",
        "work",
        "help",
        "care",
        "legal",
        "finance",
        "operate",
        "analyze",
        "analyse",
        "classify",
        "normalize",
        "normalise",
        "depend",
        "accept",
        "allow",
        "kind",
        "clear",
        "quick",
        "safe",
        "trust",
        "fair",
        "valid",
        "regular",
        "possible",
        "agree",
        "pay",
        "run",
        "stop",
        "plan",
        "study",
        "apply",
        "box",
        "tax",
        "record",
        "active",
        "archive",
        "expire",
        "compare",
        "connect",
        "process",
        "train",
        "lead",
        "own",
    }
)

IRREGULAR_LEMMAS: dict[str, str] = {
    "am": "be",
    "is": "be",
    "are": "be",
    "was": "be",
    "were": "be",
    "been": "be",
    "being": "be",
    "has": "have",
    "have": "have",
    "had": "have",
    "does": "do",
    "did": "do",
    "done": "do",
    "went": "go",
    "gone": "go",
    "children": "child",
    "men": "man",
    "women": "woman",
    "people": "person",
    "mice": "mouse",
    "criteria": "criterion",
    "data": "datum",
    "analyses": "analysis",
    "policies": "policy",
    "better": "good",
    "best": "good",
    "worse": "bad",
    "worst": "bad",
    "paid": "pay",
    "written": "write",
    "wrote": "write",
    "leaves": "leave",
}

VOWELS = frozenset("aeiou")


def _restore_root(candidate: str, suffix: str) -> str:
    """Restore orthographic changes triggered by affixation (e.g., happi+ness -> happy)."""
    if suffix in {"iness", "ily", "ies", "ied"}:
        return candidate + "y"
    if suffix in {"ing", "ed"}:
        # Consonant undoubling (running -> run).
        if len(candidate) >= 3 and candidate[-1] == candidate[-2] and candidate[-1] not in VOWELS:
            return candidate[:-1]
        # Silent 'e' restoration for common roots (approv+ing -> approve).
        if candidate + "e" in KNOWN_ROOTS:
            return candidate + "e"
    if suffix in {"ation", "ition"} and candidate + "e" in KNOWN_ROOTS:
        return candidate + "e"
    if suffix == "ies":
        return candidate + "y"
    if suffix == "es" and candidate.endswith(("s", "x", "z", "ch", "sh")):
        return candidate
    if suffix == "ness" and candidate.endswith("i") and candidate[:-1] + "y" in KNOWN_ROOTS:
        return candidate[:-1] + "y"
    if suffix == "ly" and candidate.endswith("i") and candidate[:-1] + "y" in KNOWN_ROOTS:
        return candidate[:-1] + "y"
    return candidate


def simple_stem(word: str) -> str:
    """Lightweight Porter-inspired suffix stripper (educational implementation)."""
    w = word.lower().strip()
    if len(w) <= 3 or not w.isalpha():
        return w

    # Step 1: plurals and past/progressive endings.
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies") and len(w) > 4:
        w = w[:-2]
    elif w.endswith("ss"):
        pass
    elif w.endswith("s") and len(w) > 3:
        w = w[:-1]

    if w.endswith("ing") and len(w) > 5:
        w = w[:-3]
        if len(w) >= 3 and w[-1] == w[-2] and w[-1] not in VOWELS:
            w = w[:-1]
    elif w.endswith("ed") and len(w) > 4:
        w = w[:-2]
        if len(w) >= 3 and w[-1] == w[-2] and w[-1] not in VOWELS:
            w = w[:-1]

    # Step 2: common derivational suffixes.
    for suf in ("iness", "ation", "ition", "ment", "ness", "able", "ible", "tion", "sion", "ity", "ful", "less", "ous", "ize", "ise", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    return w


# Inflectional-only suffixes used by rule_based_lemmatize (derivational suffixes
# change the lexeme/part-of-speech and belong in morphological decomposition/stemming).
INFLECTIONAL_SUFFIXES: tuple[str, ...] = ("ies", "ied", "ing", "ed", "es", "s")


def rule_based_lemmatize(word: str) -> str:
    """Rule-based + irregular-dictionary lemmatizer producing dictionary base forms.

    Preserves derivational forms (e.g., 'organization' stays 'organization', not
    'organize') and normalizes inflectional endings (plurals, -ed, -ing).
    """
    w = word.lower().strip()
    if not w or not w.isalpha():
        return w
    if w in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[w]
    if w in KNOWN_ROOTS:
        return w

    # Try stripping inflectional suffixes with orthographic restoration against known roots.
    for suf in INFLECTIONAL_SUFFIXES:
        if suf == "s" and w.endswith(("ss", "is", "us")):
            continue
        if w.endswith(suf) and len(w) - len(suf) >= 2:
            raw_base = w[: -len(suf)]
            restored = _restore_root(raw_base, suf)
            if restored in KNOWN_ROOTS:
                return restored
            if raw_base in KNOWN_ROOTS:
                return raw_base

    # Fallback: safe inflectional normalization for general English words.
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ied") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("es") and len(w) > 4 and w[:-2].endswith(("s", "x", "z", "ch", "sh")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "is", "us")) and len(w) > 3:
        return w[:-1]
    if w.endswith("ing") and len(w) > 5:
        base = w[:-3]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in VOWELS:
            return base[:-1]
        return base
    if w.endswith("ed") and len(w) > 4:
        base = w[:-2]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in VOWELS:
            return base[:-1]
        return base
    return w


def analyze_word(word: str) -> dict[str, object]:
    """Perform full morphological decomposition of a single word.

    Avoids naive string splitting by checking known roots, orthographic restoration
    (e.g., 'happi' -> 'happy'), and guarding against false prefix splits (e.g., 'union').
    """
    clean = word.strip()
    lower = clean.lower()
    if not lower or not lower.isalpha():
        return {
            "word": clean,
            "prefixes": [],
            "root": lower,
            "suffixes": [],
            "lemma": lower,
            "stem": lower,
            "morphology_type": "non_alphabetic",
            "morpheme_breakdown": [lower],
        }

    # Check if the exact word is already an irregular form or atomic root.
    if lower in IRREGULAR_LEMMAS:
        lemma = IRREGULAR_LEMMAS[lower]
        return {
            "word": clean,
            "prefixes": [],
            "root": lemma,
            "suffixes": [],
            "lemma": lemma,
            "stem": simple_stem(lower),
            "morphology_type": "irregular",
            "morpheme_breakdown": [lower],
        }

    prefixes: list[dict[str, str]] = []
    suffixes: list[dict[str, str]] = []
    core = lower

    # Strip prefix only if remainder or suffix-stripped remainder is valid/long enough.
    for pref in sorted(PREFIX_LEXICON, key=len, reverse=True):
        if core.startswith(pref) and len(core) - len(pref) >= 4:
            remainder = core[len(pref) :]
            # Accept prefix split only if remainder looks morphologically motivated.
            if (
                remainder in KNOWN_ROOTS
                or any(remainder.endswith(s) for s in SUFFIX_LEXICON if len(s) >= 2)
            ):
                prefixes.append({"morpheme": pref, "meaning": PREFIX_LEXICON[pref]})
                core = remainder
                break

    # Strip up to two suffixes (e.g., "care" + "ful" + "ly" or "govern" + "ment" + "s").
    for _ in range(2):
        matched = False
        for suf in sorted(SUFFIX_LEXICON, key=len, reverse=True):
            if core.endswith(suf) and len(core) - len(suf) >= 2:
                # Prevent stripping 's' from words like 'access', 'analysis', 'process'.
                if suf == "s" and core.endswith(("ss", "is", "us")):
                    continue
                raw_base = core[: -len(suf)]
                restored = _restore_root(raw_base, suf)
                if len(restored) < 3 and restored not in KNOWN_ROOTS:
                    continue
                # Be conservative on second suffix strip unless base is a known root.
                if suffixes and restored not in KNOWN_ROOTS:
                    continue
                # If no prefix/suffix yet, prefer known roots or multi-char suffixes.
                if not suffixes and len(suf) == 1 and suf == "s" and restored not in KNOWN_ROOTS and len(core) <= 4:
                    continue
                # Normalize 'iness' display to 'ness' with restored 'y' root for clarity.
                display_suf = "ness" if suf == "iness" else ("ly" if suf == "ily" else suf)
                meta = SUFFIX_LEXICON[suf]
                suffixes.insert(
                    0,
                    {
                        "morpheme": display_suf,
                        "type": meta["type"],
                        "function": meta["function"],
                    },
                )
                core = restored
                matched = True
                break
        if not matched:
            break

    # Determine overall morphology category.
    suffix_types = {s["type"] for s in suffixes}
    if not prefixes and not suffixes:
        morph_type = "root_only"
    elif prefixes or any("derivational" in t for t in suffix_types):
        morph_type = "derivational" if "inflectional" not in suffix_types else "mixed (derivational + inflectional)"
    else:
        morph_type = "inflectional"

    # Build lemma: derivational-only base vs root.
    lemma = core if suffixes or prefixes else rule_based_lemmatize(lower)
    breakdown = [p["morpheme"] for p in prefixes] + [core] + [s["morpheme"] for s in suffixes]

    return {
        "word": clean,
        "prefixes": prefixes,
        "root": core,
        "suffixes": suffixes,
        "lemma": lemma,
        "stem": simple_stem(lower),
        "morphology_type": morph_type,
        "morpheme_breakdown": breakdown,
    }


def analyze_text(text: str) -> list[dict[str, object]]:
    """Run morphological analysis on all alphabetic words in text."""
    import re

    words = re.findall(r"\b[A-Za-z]+\b", text)
    return [analyze_word(w) for w in words]
