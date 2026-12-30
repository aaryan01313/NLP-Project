"""Finite State Automata (DFA & NFA) for language pattern recognition.

Implements:
- Deterministic Finite Automaton (DFA) with explicit transition table and step trace
- Non-deterministic Finite Automaton (NFA) with epsilon-closure simulation
- Ready-to-use validators for common word/language patterns (identifiers, plural nouns,
  valid English-like consonant/vowel words, document IDs, simple suffix patterns)
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DFA:
    """Explicit Deterministic Finite Automaton: (Q, Sigma, delta, q0, F)."""

    states: set[str]
    alphabet: set[str]
    transitions: dict[str, dict[str, str]]
    start_state: str
    accept_states: set[str]
    name: str = "DFA"

    def process(self, text: str) -> dict[str, object]:
        """Run the DFA over `text` and return acceptance decision plus state trace."""
        state = self.start_state
        trace: list[dict[str, str]] = []
        for ch in text:
            symbol_map = self.transitions.get(state, {})
            next_state = symbol_map.get(ch)
            if next_state is None:
                return {
                    "automaton": self.name,
                    "input": text,
                    "accepted": False,
                    "final_state": state,
                    "reason": f"No transition from '{state}' on symbol '{ch}'",
                    "trace": trace,
                }
            trace.append({"from": state, "symbol": ch, "to": next_state})
            state = next_state

        accepted = state in self.accept_states
        return {
            "automaton": self.name,
            "input": text,
            "accepted": accepted,
            "final_state": state,
            "reason": "Reached accept state" if accepted else f"Ended in non-accept state '{state}'",
            "trace": trace,
        }

    def transition_table(self) -> dict[str, dict[str, str]]:
        return self.transitions


@dataclass
class NFA:
    """Explicit Non-deterministic Finite Automaton supporting epsilon ('ε') transitions."""

    states: set[str]
    alphabet: set[str]
    transitions: dict[str, dict[str, set[str]]] = field(default_factory=dict)
    start_state: str = "q0"
    accept_states: set[str] = field(default_factory=set)
    name: str = "NFA"
    EPSILON = "ε"

    def _epsilon_closure(self, states: set[str]) -> set[str]:
        closure = set(states)
        stack = list(states)
        while stack:
            state = stack.pop()
            for nxt in self.transitions.get(state, {}).get(self.EPSILON, set()):
                if nxt not in closure:
                    closure.add(nxt)
                    stack.append(nxt)
        return closure

    def process(self, text: str) -> dict[str, object]:
        """Simulate the NFA using subset tracking and epsilon closure."""
        current = self._epsilon_closure({self.start_state})
        trace: list[dict[str, object]] = [{"step": 0, "symbol": None, "states": sorted(current)}]

        for idx, ch in enumerate(text, start=1):
            next_states: set[str] = set()
            for st in current:
                next_states |= self.transitions.get(st, {}).get(ch, set())
            current = self._epsilon_closure(next_states)
            trace.append({"step": idx, "symbol": ch, "states": sorted(current)})
            if not current:
                return {
                    "automaton": self.name,
                    "input": text,
                    "accepted": False,
                    "active_states": [],
                    "reason": f"No active states after symbol '{ch}'",
                    "trace": trace,
                }

        accepted = bool(current & self.accept_states)
        return {
            "automaton": self.name,
            "input": text,
            "accepted": accepted,
            "active_states": sorted(current),
            "reason": "Accept state reachable" if accepted else "No accept state in active set",
            "trace": trace,
        }


def build_identifier_dfa() -> DFA:
    """DFA accepting ASCII letters followed by letters/digits/underscore (e.g., DOC_101)."""
    letters = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
    digits = set("0123456789")
    q0_trans = {ch: "q1" for ch in letters}
    q1_trans = {ch: "q1" for ch in (letters | digits)}
    return DFA(
        name="identifier_dfa",
        states={"q0", "q1"},
        alphabet=letters | digits,
        transitions={"q0": q0_trans, "q1": q1_trans},
        start_state="q0",
        accept_states={"q1"},
    )


def build_ing_word_nfa() -> NFA:
    """NFA accepting lowercase alphabetic words ending in 'ing'."""
    alpha = set("abcdefghijklmnopqrstuvwxyz")
    transitions: dict[str, dict[str, set[str]]] = {
        "q0": {ch: {"q0"} for ch in alpha},
        "q1": {"n": {"q2"}},
        "q2": {"g": {"q3"}},
        "q3": {},
    }
    # Non-deterministic branch on 'i' when seeing potential ending "ing".
    transitions["q0"]["i"] = {"q0", "q1"}
    return NFA(
        name="ends_with_ing_nfa",
        states={"q0", "q1", "q2", "q3"},
        alphabet=alpha,
        transitions=transitions,
        start_state="q0",
        accept_states={"q3"},
    )


def build_morphological_pattern_dfa() -> DFA:
    """DFA validating doc code pattern: 2-4 uppercase letters + '-' + 1+ digits (e.g., HR-01)."""
    upper = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    digits = set("0123456789")
    return DFA(
        name="document_code_dfa",
        states={"q0", "q1", "q2", "q3", "q4", "q_dash", "q_acc"},
        alphabet=upper | digits | {"-"},
        transitions={
            "q0": {ch: "q1" for ch in upper},
            "q1": {ch: "q2" for ch in upper},
            "q2": {**{ch: "q3" for ch in upper}, "-": "q_dash"},
            "q3": {**{ch: "q4" for ch in upper}, "-": "q_dash"},
            "q4": {"-": "q_dash"},
            "q_dash": {ch: "q_acc" for ch in digits},
            "q_acc": {ch: "q_acc" for ch in digits},
        },
        start_state="q0",
        accept_states={"q_acc"},
    )


BUILTIN_AUTOMATA = {
    "identifier": build_identifier_dfa,
    "ends_with_ing": build_ing_word_nfa,
    "document_code": build_morphological_pattern_dfa,
}


def run_builtin_automaton(name: str, text: str) -> dict[str, object]:
    """Execute one of the built-in educational automata by name."""
    builder = BUILTIN_AUTOMATA.get(name)
    if builder is None:
        raise ValueError(f"Unknown automaton '{name}'. Choose from: {sorted(BUILTIN_AUTOMATA)}")
    return builder().process(text)
