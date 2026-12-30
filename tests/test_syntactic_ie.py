"""Unit tests for N-grams, POS tagging, parsing, lexical semantics, IE, and summarization."""

from app.nlp.info_extraction import extract_entities, extract_keywords
from app.nlp.ngrams import NGramLanguageModel
from app.nlp.pos_parsing import parse_text, pos_tag_text
from app.nlp.semantics import compute_lexical_similarity, get_lexical_relations
from app.nlp.summarization import summarize_text


def test_ngram_language_model():
    corpus = [
        "Employees submit annual leave requests.",
        "Employees submit expense reports.",
        "Managers approve annual leave requests.",
    ]
    lm = NGramLanguageModel(smoothing_alpha=1.0).fit(corpus)
    p_leave = lm.bigram_probability("annual", "leave", smoothed=True)
    p_unseen = lm.bigram_probability("annual", "rocket", smoothed=True)
    assert p_leave > p_unseen > 0.0
    preds = lm.predict_next("employees submit")
    assert len(preds) >= 1
    assert preds[0]["word"] in {"annual", "expense"}
    assert lm.bigram_perplexity("Employees submit annual leave requests.") > 0


def test_pos_tagging_and_parsing():
    text = "Employees must submit annual leave requests to Human Resources Department."
    pos = pos_tag_text(text)
    assert pos["count"] > 5
    tags = {t["token"]: t["coarse_pos"] for t in pos["tokens"]}
    assert tags["must"] in {"AUX", "VERB"}
    parsed = parse_text(text)
    assert parsed["sentence_count"] == 1
    assert len(parsed["sentences"][0]["svo_triples"]) >= 1


def test_lexical_semantics_fallback_or_wordnet():
    rel = get_lexical_relations("policy")
    assert "guideline" in [s.lower() for s in rel["synonyms"]] or len(rel["synonyms"]) > 0
    sim = compute_lexical_similarity("policy", "policy")
    assert sim["wup_similarity"] == 1.0
    sim2 = compute_lexical_similarity("policy", "guideline")
    score = sim2.get("wup_similarity", sim2.get("jaccard_similarity", 0.0))
    assert score > 0.0


def test_information_extraction_and_keywords():
    text = (
        "On January 15, 2026, Dr. Alice Rao from Acme Corporation approved policy HR-102 "
        "with a budget of $50,000 in Mumbai. Contact alice@acme.com for 20 days leave details."
    )
    ents = extract_entities(text)
    labels = {e["label"] for e in ents}
    assert {"DATE", "PERSON", "ORG", "DOC_ID", "MONEY", "EMAIL", "DURATION"}.issubset(labels)
    for e in ents:
        assert text[e["start_char"] : e["end_char"]] == e["text"]

    kws = extract_keywords(text, method="all", top_k=5)
    assert len(kws["rake"]) > 0
    assert len(kws["textrank"]) > 0
    assert len(kws["tfidf"]) > 0


def test_extractive_summarization():
    text = (
        "Enterprise policies govern employee conduct and security standards. "
        "Employees must complete annual compliance training every year. "
        "Password rotation and multi-factor authentication protect enterprise systems. "
        "Cafeteria menus are posted every Monday morning near the lobby. "
        "Security audits verify compliance across all enterprise departments."
    )
    res_tr = summarize_text(text, num_sentences=2, method="textrank")
    res_tf = summarize_text(text, num_sentences=2, method="tfidf")
    assert len(res_tr["selected_sentences"]) == 2
    assert len(res_tf["selected_sentences"]) == 2
    assert len(res_tr["summary"]) < len(text)
