"""Classical ML document classification: BoW / TF-IDF (1-3 grams) + 4 classifiers.

Models compared:
1. Multinomial Naive Bayes (probabilistic baseline)
2. Logistic Regression (supports calibrated class probabilities)
3. Linear Support Vector Machine (LinearSVC - returns decision scores, NOT fake probabilities!)
4. Random Forest (ensemble tree baseline)
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sqlalchemy.orm import Session

from app.config import settings
from app.ml.sample_data import SAMPLE_DOCUMENTS
from app.models import ModelRegistry


def _build_vectorizer(vectorizer_type: str, ngram_range: tuple[int, int]):
    if vectorizer_type == "bow":
        return CountVectorizer(lowercase=True, stop_words="english", ngram_range=ngram_range)
    return TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=ngram_range, sublinear_tf=True)


def _build_classifier(algorithm: str):
    if algorithm == "naive_bayes":
        return MultinomialNB(alpha=0.5)
    if algorithm == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=42)
    if algorithm == "linear_svm":
        return LinearSVC(C=1.0, random_state=42)
    if algorithm == "random_forest":
        return RandomForestClassifier(n_estimators=200, max_features="sqrt", random_state=42)
    raise ValueError(f"Unsupported algorithm: {algorithm}")


ALGORITHMS = ("naive_bayes", "logistic_regression", "linear_svm", "random_forest")


def train_and_evaluate_all(
    db: Session | None = None,
    dataset: list[tuple[str, str]] | None = None,
    vectorizer_type: str = "tfidf",
    ngram_range: tuple[int, int] = (1, 2),
    test_size: float = 0.25,
) -> dict[str, object]:
    """Train all 4 classical ML models, evaluate them, persist the best via joblib."""
    data = dataset or SAMPLE_DOCUMENTS
    texts = [t for t, _ in data]
    labels = [y for _, y in data]
    class_names = sorted(set(labels))

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=42, stratify=labels
    )

    settings.ensure_directories()
    results: list[dict[str, object]] = []
    best_entry: dict[str, object] | None = None
    best_pipeline: Pipeline | None = None
    best_model_id = ""

    for algo in ALGORITHMS:
        pipeline = Pipeline(
            [
                ("vectorizer", _build_vectorizer(vectorizer_type, ngram_range)),
                ("classifier", _build_classifier(algo)),
            ]
        )
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        acc = float(accuracy_score(y_test, preds))
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average="macro", zero_division=0)
        cm = confusion_matrix(y_test, preds, labels=class_names).tolist()

        model_id = f"{algo}_{vectorizer_type}_{uuid.uuid4().hex[:8]}"
        metrics = {
            "accuracy": round(acc, 4),
            "precision_macro": round(float(prec), 4),
            "recall_macro": round(float(rec), 4),
            "f1_macro": round(float(f1), 4),
            "confusion_matrix": cm,
            "classes": class_names,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "ngram_range": list(ngram_range),
            "supports_probabilities": hasattr(pipeline.named_steps["classifier"], "predict_proba"),
        }

        entry = {
            "model_id": model_id,
            "algorithm": algo,
            "vectorizer": vectorizer_type,
            **metrics,
        }
        results.append(entry)

        if best_entry is None or metrics["f1_macro"] > best_entry["f1_macro"]:  # type: ignore[operator]
            best_entry = entry
            best_pipeline = pipeline
            best_model_id = model_id

    # Save best model artifact (and latest alias for easy prediction).
    artifact_path = settings.models_dir / f"{best_model_id}.joblib"
    latest_path = settings.models_dir / "latest_classifier.joblib"
    metrics_path = settings.models_dir / "latest_metrics.json"

    joblib.dump(
        {
            "model_id": best_model_id,
            "algorithm": best_entry["algorithm"],  # type: ignore[index]
            "vectorizer": vectorizer_type,
            "pipeline": best_pipeline,
            "classes": class_names,
        },
        artifact_path,
    )
    joblib.dump(
        {
            "model_id": best_model_id,
            "algorithm": best_entry["algorithm"],  # type: ignore[index]
            "vectorizer": vectorizer_type,
            "pipeline": best_pipeline,
            "classes": class_names,
        },
        latest_path,
    )

    report = {
        "best_model_id": best_model_id,
        "best_algorithm": best_entry["algorithm"],  # type: ignore[index]
        "vectorizer": vectorizer_type,
        "ngram_range": list(ngram_range),
        "models": results,
    }
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if db is not None and best_entry is not None:
        reg = ModelRegistry(
            model_id=best_model_id,
            algorithm=str(best_entry["algorithm"]),
            vectorizer=vectorizer_type,
            artifact_path=str(artifact_path),
            accuracy=float(best_entry["accuracy"]),  # type: ignore[arg-type]
            macro_f1=float(best_entry["f1_macro"]),  # type: ignore[arg-type]
            metrics_json=json.dumps(report),
        )
        db.add(reg)
        db.commit()

    return report


def predict_category(text: str, db: Session | None = None) -> dict[str, object]:
    """Predict document category using the persisted best classifier (auto-trains if missing)."""
    latest_path = settings.models_dir / "latest_classifier.joblib"
    if not latest_path.exists():
        train_and_evaluate_all(db=db)

    bundle = joblib.load(latest_path)
    pipeline: Pipeline = bundle["pipeline"]
    clf = pipeline.named_steps["classifier"]
    classes: list[str] = list(clf.classes_)

    predicted = str(pipeline.predict([text])[0])
    result: dict[str, object] = {
        "predicted_category": predicted,
        "model_id": bundle["model_id"],
        "algorithm": bundle["algorithm"],
        "vectorizer": bundle["vectorizer"],
    }

    if hasattr(clf, "predict_proba"):
        probs = pipeline.predict_proba([text])[0]
        class_probs = {cls: round(float(p), 4) for cls, p in zip(classes, probs, strict=True)}
        result["score_type"] = "probability"
        result["confidence"] = round(float(max(probs)), 4)
        result["class_probabilities"] = dict(sorted(class_probs.items(), key=lambda x: x[1], reverse=True))
    elif hasattr(clf, "decision_function"):
        raw = pipeline.decision_function([text])[0]
        # LinearSVC raw margins are NOT probabilities — label explicitly!
        scores = {cls: round(float(s), 4) for cls, s in zip(classes, raw, strict=True)}
        result["score_type"] = "uncalibrated_decision_score"
        result["decision_scores"] = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))
        result["note"] = "LinearSVC outputs uncalibrated hyperplane decision margins, not probabilities."

    return result


def get_latest_metrics(db: Session | None = None) -> dict[str, object]:
    """Return latest saved evaluation report (auto-trains once if missing)."""
    metrics_path: Path = settings.models_dir / "latest_metrics.json"
    if not metrics_path.exists():
        return train_and_evaluate_all(db=db)
    return json.loads(metrics_path.read_text(encoding="utf-8"))
