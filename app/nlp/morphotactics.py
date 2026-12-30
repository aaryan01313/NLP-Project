"""Morphotactics engine: defines and validates legal morpheme ordering rules.

Scope note:
This educational rule set covers common English prefix-root-suffix patterns
(e.g., [NEG/RE-prefix]? + ROOT + [DERIV-suffix]? + [INFL-suffix]?).
It does not attempt to model every irregular or opaque English formation.
"""

from __future__ import annotations

from app.nlp.automata import DFA
from app.nlp.morphology import KNOWN_ROOTS, PREFIX_LEXICON, SUFFIX_LEXICON, analyze_word

# Morpheme slot categories used by the morphotactics FSA.
VALID_PREFIX_SLOTS = frozenset(PREFIX_LEXICON.keys())
VALID_DERIVATIONAL_SUFFIXES = frozenset(
    k for k, v in SUFFIX_LEXICON.items() if "derivational" in v["type"]
) | {"ness", "ly"}
VALID_INFLECTIONAL_SUFFIXES = frozenset(
    k for k, v in SUFFIX_LEXICON.items() if v["type"] == "inflectional"
)

# Finite State Automaton encoding legal morpheme slot ordering:
#   start --(PREFIX)--> after_prefix --(ROOT)--> after_root
#   start --(ROOT)----> after_root
#   after_root --(DERIV)--> after_deriv --(INFL)--> done
#   after_root --(INFL)---> done
# Accepting states: after_root, after_deriv, done.
MORPHOTACTIC_FSA = DFA(
    name="english_morphotactics_fsa",
    states={"start", "after_prefix", "after_root", "after_deriv", "done"},
    alphabet={"PREFIX", "ROOT", "DERIV", "INFL"},
    transitions={
        "start": {"PREFIX": "after_prefix", "ROOT": "after_root"},
        "after_prefix": {"ROOT": "after_root"},
        "after_root": {"DERIV": "after_deriv", "INFL": "done"},
        "after_deriv": {"DERIV": "after_deriv", "INFL": "done"},
        "done": {},
    },
    start_state="start",
    accept_states={"after_root", "after_deriv", "done"},
)

# Explicit incompatible affix/ordering examples for validation feedback.
INVALID_COMBINATIONS: dict[tuple[str, str], str] = {
    ("s", "ness"): "Inflectional plural '-s' cannot precede derivational '-ness'.",
    ("ed", "ness"): "Inflectional past '-ed' cannot precede derivational '-ness'.",
    ("ing", "ment"): "Inflectional '-ing' cannot precede derivational '-ment'.",
    ("s", "ed"): "Two conflicting inflectional suffixes cannot be stacked ('-s' + '-ed').",
    ("ed", "ing"): "Conflicting inflectional tense/aspect suffixes ('-ed' + '-ing').",
    ("un", "s"): "Prefix 'un-' rarely pairs directly with plural '-s' unless stem is a valid noun/verb.",
}


def classify_morpheme_slot(morpheme: str, role_hint: str | None = None) -> str:
    """Map a morpheme string to its morphotactic slot: PREFIX, ROOT, DERIV, INFL, or UNKNOWN."""
    m = morpheme.strip().lower()
    if role_hint in {"PREFIX", "ROOT", "DERIV", "INFL"}:
        return role_hint
    if m in VALID_PREFIX_SLOTS:
        return "PREFIX"
    if m in VALID_INFLECTIONAL_SUFFIXES:
        return "INFL"
    if m in VALID_DERIVATIONAL_SUFFIXES:
        return "DERIV"
    if m in KNOWN_ROOTS or (m.isalpha() and len(m) >= 2):
        return "ROOT"
    return "UNKNOWN"


def validate_morpheme_sequence(
    morphemes: list[str],
    roles: list[str] | None = None,
) -> dict[str, object]:
    """Validate an explicit sequence of morphemes against English ordering rules."""
    if not morphemes:
        return {"valid": False, "morphemes": [], "pattern": [], "reason": "Empty morpheme sequence."}

    cleaned = [m.strip().lower() for m in morphemes if m.strip()]
    if roles and len(roles) == len(cleaned):
        pattern = [classify_morpheme_slot(m, r) for m, r in zip(cleaned, roles, strict=True)]
    else:
        # Infer role slots conservatively (assume a single central ROOT if ambiguous).
        pattern = []
        root_seen = False
        for i, m in enumerate(cleaned):
            if not root_seen and i < len(cleaned) - 1 and m in VALID_PREFIX_SLOTS:
                pattern.append("PREFIX")
            elif not root_seen:
                pattern.append("ROOT")
                root_seen = True
            elif m in VALID_INFLECTIONAL_SUFFIXES:
                pattern.append("INFL")
            elif m in VALID_DERIVATIONAL_SUFFIXES:
                pattern.append("DERIV")
            elif m in VALID_PREFIX_SLOTS:
                pattern.append("PREFIX")
            else:
                pattern.append("ROOT")

    # Check explicit pairwise violations first for descriptive error messages.
    for i in range(len(cleaned) - 1):
        pair = (cleaned[i], cleaned[i + 1])
        if pair in INVALID_COMBINATIONS:
            return {
                "valid": False,
                "morphemes": cleaned,
                "pattern": pattern,
                "reason": INVALID_COMBINATIONS[pair],
            }

    # Simulate the morphotactics FSA directly over the slot sequence.
    state = MORPHOTACTIC_FSA.start_state
    trace: list[dict[str, str]] = []
    for morph, slot in zip(cleaned, pattern, strict=True):
        next_state = MORPHOTACTIC_FSA.transitions.get(state, {}).get(slot)
        if next_state is None:
            return {
                "valid": False,
                "morphemes": cleaned,
                "pattern": pattern,
                "reason": f"Illegal morphotactic transition: '{morph}' ({slot}) cannot follow state '{state}'.",
                "trace": trace,
            }
        trace.append({"morpheme": morph, "slot": slot, "from": state, "to": next_state})
        state = next_state

    valid = state in MORPHOTACTIC_FSA.accept_states
    return {
        "valid": valid,
        "morphemes": cleaned,
        "pattern": pattern,
        "final_state": state,
        "reason": "Valid morpheme order." if valid else f"Incomplete formation ending in '{state}'.",
        "trace": trace,
    }


def analyze_morphotactics(word: str) -> dict[str, object]:
    """Decompose a word and validate its morpheme ordering via the morphotactics FSA."""
    morph = analyze_word(word)
    morphemes = list(morph["morpheme_breakdown"])  # type: ignore[arg-type]
    roles: list[str] = (
        ["PREFIX"] * len(morph["prefixes"])  # type: ignore[arg-type]
        + ["ROOT"]
        + [
            "INFL" if s["type"] == "inflectional" else "DERIV"
            for s in morph["suffixes"]  # type: ignore[attr-defined]
        ]
    )
    validation = validate_morpheme_sequence(morphemes, roles=roles)
    return {
        "word": word,
        "morphology": morph,
        "morphotactics": validation,
        "supported_scope": "Rule-based English subset: [PREFIX]? + ROOT + [DERIV]* + [INFL]?",
    }
