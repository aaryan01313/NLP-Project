"""Finite State Transducer (FST) for morphological analysis and generation.

Maps between:
- Surface form (e.g., "unhappiness", "boxes", "studies", "running")
- Lexical form (e.g., "un+happy+ness", "box+N+PL", "study+V+3SG", "run+V+PROG")

This explicit rule-based FST demonstrates two-level orthographic spelling rules
such as y->i before -es/-ness/-ed and consonant doubling before -ing/-ed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FSTTransition:
    """Single transition mapping input tape symbol/substring to output tape symbol/substring."""

    surface_suffix: str
    lexical_tag: str
    restore_char: str = ""
    drop_suffix: str = ""
    rule_name: str = ""


# Ordered from most specific orthographic rule to most general.
ANALYSIS_RULES: tuple[FSTTransition, ...] = (
    FSTTransition("ies", "+N+PL / +V+3SG", restore_char="y", rule_name="y_to_ies"),
    FSTTransition("iness", "+ADJ->N", restore_char="y", rule_name="y_to_iness"),
    FSTTransition("ily", "+ADJ->ADV", restore_char="y", rule_name="y_to_ily"),
    FSTTransition("ied", "+V+PAST", restore_char="y", rule_name="y_to_ied"),
    FSTTransition("sses", "+N+PL / +V+3SG", drop_suffix="es", rule_name="sibilant_es"),
    FSTTransition("shes", "+N+PL / +V+3SG", drop_suffix="es", rule_name="sibilant_es"),
    FSTTransition("ches", "+N+PL / +V+3SG", drop_suffix="es", rule_name="sibilant_es"),
    FSTTransition("xes", "+N+PL / +V+3SG", drop_suffix="es", rule_name="sibilant_es"),
    FSTTransition("zes", "+N+PL / +V+3SG", drop_suffix="es", rule_name="sibilant_es"),
    FSTTransition("ing", "+V+PROG", rule_name="progressive_ing"),
    FSTTransition("ness", "+ADJ->N", rule_name="deriv_ness"),
    FSTTransition("ment", "+V->N", rule_name="deriv_ment"),
    FSTTransition("tion", "+V->N", rule_name="deriv_tion"),
    FSTTransition("able", "+V->ADJ", rule_name="deriv_able"),
    FSTTransition("ed", "+V+PAST", rule_name="past_ed"),
    FSTTransition("ly", "+ADJ->ADV", rule_name="adverb_ly"),
    FSTTransition("s", "+N+PL / +V+3SG", rule_name="regular_s"),
)

KNOWN_PREFIXES: tuple[str, ...] = ("un", "re", "dis", "in", "im", "non", "pre", "mis", "over", "under")
VOWELS = frozenset("aeiou")
SIBILANTS = ("s", "x", "z", "ch", "sh")


class MorphologicalFST:
    """Two-way Finite State Transducer between surface words and lexical representations."""

    def analyze(self, word: str) -> dict[str, object]:
        """Transduce surface word -> lexical form with applied rules."""
        lower = word.strip().lower()
        if not lower or not lower.isalpha():
            return {"surface": word, "lexical": word, "rules_applied": [], "valid_alpha": False}

        prefix = ""
        stem = lower
        rules_applied: list[str] = []

        for p in KNOWN_PREFIXES:
            if stem.startswith(p) and len(stem) - len(p) >= 4:
                prefix = p
                stem = stem[len(p) :]
                rules_applied.append(f"prefix:{p}")
                break

        lexical_suffix = ""
        for rule in ANALYSIS_RULES:
            if stem.endswith(rule.surface_suffix) and len(stem) > len(rule.surface_suffix) + 1:
                base = stem[: -len(rule.surface_suffix)]
                if rule.restore_char:
                    base = base + rule.restore_char
                elif rule.drop_suffix:
                    base = stem[: -len(rule.drop_suffix)]
                # Handle consonant doubling (e.g., "running" -> "run", "stopped" -> "stop").
                if (
                    rule.surface_suffix in {"ing", "ed"}
                    and len(base) >= 3
                    and base[-1] == base[-2]
                    and base[-1] not in VOWELS
                ):
                    base = base[:-1]
                    rules_applied.append("undouble_consonant")
                stem = base
                lexical_suffix = rule.lexical_tag
                rules_applied.append(rule.rule_name)
                break

        parts = []
        if prefix:
            parts.append(f"{prefix}+")
        parts.append(stem)
        if lexical_suffix:
            parts.append(lexical_suffix)
        return {
            "surface": word,
            "lexical": "".join(parts),
            "prefix": prefix or None,
            "root": stem,
            "tag": lexical_suffix or "BASE",
            "rules_applied": rules_applied,
        }

    def generate(self, root: str, prefix: str = "", feature: str = "") -> dict[str, object]:
        """Transduce lexical (prefix + root + feature) -> surface word."""
        stem = root.strip().lower()
        pref = prefix.strip().lower()
        feat = feature.strip().upper()
        rules_applied: list[str] = []

        if feat in {"PL", "3SG"}:
            if stem.endswith("y") and len(stem) > 1 and stem[-2] not in VOWELS:
                stem = stem[:-1] + "ies"
                rules_applied.append("y_to_ies")
            elif stem.endswith(SIBILANTS):
                stem = stem + "es"
                rules_applied.append("sibilant_es")
            else:
                stem = stem + "s"
                rules_applied.append("regular_s")
        elif feat == "PROG":
            if stem.endswith("e") and not stem.endswith("ee") and len(stem) > 2:
                stem = stem[:-1] + "ing"
                rules_applied.append("drop_silent_e")
            elif (
                len(stem) == 3
                and stem[0] not in VOWELS
                and stem[1] in VOWELS
                and stem[2] not in (VOWELS | {"w", "x", "y"})
            ):
                stem = stem + stem[-1] + "ing"
                rules_applied.append("double_consonant")
            else:
                stem = stem + "ing"
                rules_applied.append("progressive_ing")
        elif feat == "PAST":
            if stem.endswith("e"):
                stem = stem + "d"
                rules_applied.append("past_d")
            elif stem.endswith("y") and len(stem) > 1 and stem[-2] not in VOWELS:
                stem = stem[:-1] + "ied"
                rules_applied.append("y_to_ied")
            elif (
                len(stem) == 3
                and stem[0] not in VOWELS
                and stem[1] in VOWELS
                and stem[2] not in (VOWELS | {"w", "x", "y"})
            ):
                stem = stem + stem[-1] + "ed"
                rules_applied.append("double_consonant")
            else:
                stem = stem + "ed"
                rules_applied.append("past_ed")
        elif feat == "NESS":
            if stem.endswith("y") and len(stem) > 1 and stem[-2] not in VOWELS:
                stem = stem[:-1] + "iness"
                rules_applied.append("y_to_iness")
            else:
                stem = stem + "ness"
                rules_applied.append("deriv_ness")
        elif feat == "MENT":
            stem = stem + "ment"
            rules_applied.append("deriv_ment")
        elif feat == "LY":
            if stem.endswith("y") and len(stem) > 1 and stem[-2] not in VOWELS:
                stem = stem[:-1] + "ily"
                rules_applied.append("y_to_ily")
            else:
                stem = stem + "ly"
                rules_applied.append("adverb_ly")

        surface = f"{pref}{stem}"
        if pref:
            rules_applied.insert(0, f"prefix:{pref}")

        return {
            "lexical": f"{pref + '+' if pref else ''}{root}{'+' + feat if feat else ''}",
            "surface": surface,
            "rules_applied": rules_applied,
        }


default_fst = MorphologicalFST()
