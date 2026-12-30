"""Orthographic normalization, spelling-variant unification, and edit-distance correction.

Implements:
- Unicode normalization (NFKC) and zero-width/smart-quote cleanup
- Case, whitespace, and punctuation normalization
- Configurable UK <-> US spelling variant normalization (skipping protected terms/proper nouns)
- Levenshtein edit distance for typo detection and basic spelling correction
"""

from __future__ import annotations

import re
import unicodedata

# UK -> US default normalization map (configurable direction).
UK_TO_US_VARIANTS: dict[str, str] = {
    "organisation": "organization",
    "organisations": "organizations",
    "organised": "organized",
    "organising": "organizing",
    "colour": "color",
    "colours": "colors",
    "analyse": "analyze",
    "analysed": "analyzed",
    "analysing": "analyzing",
    "behaviour": "behavior",
    "centre": "center",
    "favour": "favor",
    "honour": "honor",
    "labour": "labor",
    "licence": "license",
    "minimise": "minimize",
    "maximise": "maximize",
    "optimise": "optimize",
    "recognise": "recognize",
    "standardise": "standardize",
    "summarise": "summarize",
    "prioritise": "prioritize",
    "authorise": "authorize",
    "authorised": "authorized",
    "defence": "defense",
    "catalogue": "catalog",
    "programme": "program",
    "enrolment": "enrollment",
    "fulfil": "fulfill",
    "travelled": "traveled",
    "travelling": "traveling",
}

US_TO_UK_VARIANTS: dict[str, str] = {us: uk for uk, us in UK_TO_US_VARIANTS.items()}

# Small enterprise baseline vocabulary for typo detection/correction (augmented at runtime).
DEFAULT_VOCAB: frozenset[str] = frozenset(
    {
        "employee",
        "employees",
        "policy",
        "policies",
        "company",
        "organization",
        "organisation",
        "annual",
        "leave",
        "salary",
        "compliance",
        "security",
        "document",
        "documents",
        "approval",
        "department",
        "finance",
        "financial",
        "legal",
        "contract",
        "agreement",
        "audit",
        "report",
        "review",
        "manager",
        "privacy",
        "password",
        "access",
        "system",
        "data",
        "information",
        "analysis",
        "enterprise",
        "governance",
        "knowledge",
        "retrieval",
        "search",
        "eligible",
        "benefits",
        "insurance",
        "expense",
        "reimbursement",
        "budget",
        "invoice",
        "vendor",
        "training",
        "onboarding",
        "termination",
        "confidential",
        "retention",
        "schedule",
        "version",
        "update",
        "required",
        "regulation",
        "regulations",
        "standard",
        "standards",
    }
)

SMART_CHAR_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\u200b": "",
    }
)


def unicode_normalize(text: str) -> str:
    """Apply NFKC normalization and clean smart quotes/dashes/zero-width spaces."""
    return unicodedata.normalize("NFKC", text).translate(SMART_CHAR_MAP)


def normalize_whitespace(text: str) -> str:
    """Collapse consecutive whitespace into single spaces and strip ends."""
    return re.sub(r"\s+", " ", text).strip()


def normalize_punctuation(text: str, remove_punctuation: bool = False) -> str:
    """Collapse repeated punctuation or strip non-word punctuation."""
    if remove_punctuation:
        return re.sub(r"[^\w\s'-]", " ", text)
    # Collapse repeated punctuation like "!!!" -> "!" or "??" -> "?"
    return re.sub(r"([!?.,;:])\1+", r"\1", text)


def normalize_spelling_variants(
    text: str,
    target_dialect: str = "us",
    protected_terms: set[str] | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Convert UK/US spelling variants while preserving protected terms/acronyms."""
    mapping = UK_TO_US_VARIANTS if target_dialect.lower() == "us" else US_TO_UK_VARIANTS
    protected = {t.lower() for t in (protected_terms or set())}
    changes: list[dict[str, str]] = []

    def _replace(match: re.Match[str]) -> str:
        word = match.group(0)
        # Skip ALL-CAPS acronyms (e.g., IT, NLP, HR) and protected technical terms.
        if word.isupper() and len(word) <= 6:
            return word
        lower = word.lower()
        if lower in protected or lower not in mapping:
            return word
        replacement = mapping[lower]
        if word.istitle():
            replacement = replacement.title()
        changes.append({"original": word, "normalized": replacement})
        return replacement

    updated = re.sub(r"\b[A-Za-z]+\b", _replace, text)
    return updated, changes


def levenshtein_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance via dynamic programming (O(len(a)*len(b)))."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr[j] = min(
                prev[j] + 1,  # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[-1]


def detect_and_correct_typos(
    text: str,
    vocabulary: set[str] | frozenset[str] | None = None,
    max_distance: int = 2,
    protected_terms: set[str] | None = None,
) -> list[dict[str, object]]:
    """Detect probable typos against a vocabulary and suggest nearest edits."""
    vocab = {w.lower() for w in (vocabulary or DEFAULT_VOCAB)}
    protected = {t.lower() for t in (protected_terms or set())}
    suggestions: list[dict[str, object]] = []
    seen: set[str] = set()

    for word in re.findall(r"\b[A-Za-z]{4,}\b", text):
        # Do not alter acronyms or capitalized proper nouns mid-sentence.
        if word.isupper() or word.lower() in protected:
            continue
        lower = word.lower()
        if lower in vocab or lower in seen:
            continue
        seen.add(lower)

        best_match: str | None = None
        best_dist = max_distance + 1
        for candidate in vocab:
            if abs(len(candidate) - len(lower)) > max_distance:
                continue
            dist = levenshtein_distance(lower, candidate)
            if 0 < dist < best_dist:
                best_dist = dist
                best_match = candidate

        if best_match is not None:
            suggestions.append(
                {
                    "word": word,
                    "suggestion": best_match,
                    "edit_distance": best_dist,
                }
            )
    return suggestions


def normalize_orthography(
    text: str,
    lowercase: bool = True,
    remove_punctuation: bool = True,
    target_dialect: str | None = None,
    protected_terms: set[str] | None = None,
    check_typos: bool = True,
    vocabulary: set[str] | frozenset[str] | None = None,
) -> dict[str, object]:
    """Run full orthographic normalization pipeline and return audit details."""
    step = unicode_normalize(text)
    variant_changes: list[dict[str, str]] = []
    if target_dialect in {"us", "uk"}:
        step, variant_changes = normalize_spelling_variants(
            step, target_dialect=target_dialect, protected_terms=protected_terms
        )
    step = normalize_punctuation(step, remove_punctuation=remove_punctuation)
    if lowercase:
        step = step.lower()
    normalized = normalize_whitespace(step)

    typos = (
        detect_and_correct_typos(text, vocabulary=vocabulary, protected_terms=protected_terms)
        if check_typos
        else []
    )

    return {
        "original": text,
        "normalized": normalized,
        "spelling_variant_changes": variant_changes,
        "typo_suggestions": typos,
    }
