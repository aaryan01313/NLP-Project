"""Unit tests for core custom NLP modules: tokenization, orthography, FSA, FST, morphology, morphotactics."""

from app.nlp.automata import (
    build_identifier_dfa,
    build_ing_word_nfa,
    build_morphological_pattern_dfa,
)
from app.nlp.fst import default_fst
from app.nlp.morphology import analyze_word, rule_based_lemmatize, simple_stem
from app.nlp.morphotactics import analyze_morphotactics, validate_morpheme_sequence
from app.nlp.orthography import levenshtein_distance, normalize_orthography
from app.nlp.preprocessing import PreprocessConfig, generate_ngrams, preprocess_text
from app.nlp.tokenization import compare_tokenizers, sentence_tokenize


def test_sentence_and_word_tokenization():
    text = "Dr. Smith doesn't spend $1,250.50 on policy v2.0. Employees read it!"
    sents = sentence_tokenize(text)
    assert len(sents) == 2
    comp = compare_tokenizers(text)
    assert comp["rule_based"]["count"] > comp["whitespace"]["count"]
    assert "$1,250.50" in comp["regex"]["tokens"]


def test_orthography_normalization_and_variants():
    res = normalize_orthography(
        "  ORGANISATION   policy!!!  analyse colour IT ",
        target_dialect="us",
        protected_terms={"colour"},
    )
    assert res["normalized"] == "organization policy analyze colour it"
    assert any(c["original"] == "analyse" for c in res["spelling_variant_changes"])
    assert not any(c["original"] == "colour" for c in res["spelling_variant_changes"])


def test_levenshtein_and_typo_detection():
    assert levenshtein_distance("policy", "polcy") == 1
    assert levenshtein_distance("kitten", "sitting") == 3
    res = normalize_orthography("employe polcy", check_typos=True)
    words = {t["word"]: t["suggestion"] for t in res["typo_suggestions"]}
    assert words["employe"] == "employee"
    assert words["polcy"] == "policy"


def test_dfa_and_nfa_automata():
    id_dfa = build_identifier_dfa()
    assert id_dfa.process("DOC_101")["accepted"] is True
    assert id_dfa.process("123_BAD")["accepted"] is False

    code_dfa = build_morphological_pattern_dfa()
    assert code_dfa.process("HR-01")["accepted"] is True
    assert code_dfa.process("POL-1024")["accepted"] is True
    assert code_dfa.process("H-1")["accepted"] is False
    assert code_dfa.process("HR01")["accepted"] is False

    ing_nfa = build_ing_word_nfa()
    assert ing_nfa.process("running")["accepted"] is True
    assert ing_nfa.process("runs")["accepted"] is False


def test_fst_analysis_and_generation():
    assert default_fst.analyze("unhappiness")["root"] == "happy"
    assert default_fst.analyze("running")["root"] == "run"
    assert default_fst.analyze("boxes")["root"] == "box"
    assert default_fst.generate("study", feature="PL")["surface"] == "studies"
    assert default_fst.generate("happy", prefix="un", feature="NESS")["surface"] == "unhappiness"
    assert default_fst.generate("run", feature="PROG")["surface"] == "running"


def test_morphology_decomposition_stem_lemma():
    res = analyze_word("Unhappiness")
    assert res["prefixes"][0]["morpheme"] == "un"
    assert res["root"] == "happy"
    assert res["suffixes"][0]["morpheme"] == "ness"
    assert res["lemma"] == "happy"
    assert res["morpheme_breakdown"] == ["un", "happy", "ness"]
    assert simple_stem("running") == "run"
    assert rule_based_lemmatize("policies") == "policy"
    assert rule_based_lemmatize("children") == "child"


def test_morphotactics_valid_and_invalid_rules():
    ok = analyze_morphotactics("unhappiness")
    assert ok["morphotactics"]["valid"] is True
    assert ok["morphotactics"]["pattern"] == ["PREFIX", "ROOT", "DERIV"]

    bad = validate_morpheme_sequence(["happy", "s", "ness"], roles=["ROOT", "INFL", "DERIV"])
    assert bad["valid"] is False

    bad_stack = validate_morpheme_sequence(["work", "s", "ed"], roles=["ROOT", "INFL", "INFL"])
    assert bad_stack["valid"] is False


def test_preprocessing_preserves_original_text():
    raw = "The Employees are reviewing the organisation's policies!"
    out = preprocess_text(raw, PreprocessConfig(use_lemmatization=True, normalize_dialect="us"))
    assert out["original_text"] == raw
    assert "employee" in out["tokens"]
    assert "organization" in out["tokens"]
    assert "policy" in out["tokens"]
    assert len(generate_ngrams(out["tokens"], 2)) == max(len(out["tokens"]) - 1, 0)
