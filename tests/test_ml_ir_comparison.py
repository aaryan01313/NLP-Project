"""Unit tests for ML classification, IR (Inverted Index/TF-IDF/BM25), similarity, and inconsistencies."""

from app.ir.comparison import compare_two_texts, detect_inconsistencies, jaccard_similarity
from app.ir.search import SearchIndex
from app.ml.classifier import predict_category, train_and_evaluate_all


def test_classifier_train_compare_and_predict(tmp_path, monkeypatch):
    from app import config

    monkeypatch.setattr(config.settings, "models_dir", tmp_path)
    report = train_and_evaluate_all(db=None, vectorizer_type="tfidf", ngram_range=(1, 2))
    algos = {m["algorithm"] for m in report["models"]}
    assert algos == {"naive_bayes", "logistic_regression", "linear_svm", "random_forest"}
    best_entry = max(report["models"], key=lambda m: m["f1_macro"])
    assert 0.5 <= best_entry["accuracy"] <= 1.0
    for m in report["models"]:
        assert 0.0 <= m["accuracy"] <= 1.0
        if m["algorithm"] == "linear_svm":
            assert m["supports_probabilities"] is False

    pred = predict_category("All servers must enable multi-factor authentication and encrypted backups.")
    assert pred["predicted_category"] == "Information Technology"
    if pred["score_type"] == "uncalibrated_decision_score":
        assert "decision_scores" in pred
    else:
        assert "class_probabilities" in pred


def test_inverted_index_tfidf_and_bm25():
    chunks = [
        {"text": "Employees are eligible for 20 days of annual paid leave."},
        {"text": "All servers require multi-factor authentication and SSH keys."},
        {"text": "Vendor invoices must be verified before releasing payments."},
    ]
    index = SearchIndex(chunks)
    assert "leave" in index.inverted_index
    tfidf_scores = index.search_tfidf(["annual", "leave"])
    bm25_scores = index.search_bm25(["annual", "leave"], k1=1.5, b=0.75)
    assert max(tfidf_scores, key=tfidf_scores.get) == 0
    assert max(bm25_scores, key=bm25_scores.get) == 0
    assert index.get_index_stats()["total_chunks"] == 3


def test_similarity_and_inconsistency_detection():
    doc_a = "Employees are eligible for 20 days of annual leave."
    doc_b = "Employees are eligible for 25 days of annual leave."
    cmp = compare_two_texts(doc_a, doc_b)
    assert cmp["cosine_similarity"] > 0.5
    assert jaccard_similarity(doc_a, doc_b) > 0.5
    assert "20 days" in cmp["numbers_only_in_a"]
    assert "25 days" in cmp["numbers_only_in_b"]

    findings = detect_inconsistencies(
        [
            {"id": 1, "title": "HR Policy v1", "version": "1.0", "text": doc_a},
            {"id": 2, "title": "HR Policy v2", "version": "2.0", "text": doc_b},
        ]
    )
    assert len(findings) == 1
    assert findings[0]["status"] == "needs_review"
    assert findings[0]["unit"] == "day"
