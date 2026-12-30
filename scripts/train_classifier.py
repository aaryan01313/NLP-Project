"""Train and compare all 4 classical ML classifiers, saving the best model via joblib."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database import SessionLocal, init_db
from app.ml.classifier import train_and_evaluate_all


def main() -> None:
    init_db()
    with SessionLocal() as db:
        report = train_and_evaluate_all(db=db, vectorizer_type="tfidf", ngram_range=(1, 2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
