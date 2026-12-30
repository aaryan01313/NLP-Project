"""Document similarity, duplicate detection, diff comparison, and rule-based inconsistency checking.

Note: High textual similarity does NOT imply contradiction or equivalence; flagged
inconsistencies always carry status='needs_review' for human verification.
"""

from __future__ import annotations

import difflib
import re
from collections import defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy.orm import Session

from app.models import Document, DocumentComparison
from app.nlp.info_extraction import extract_entities
from app.nlp.preprocessing import PreprocessConfig, preprocess_text
from app.nlp.tokenization import sentence_tokenize

NUMBER_PATTERN = re.compile(r"\b\$?\d+(?:,\d{3})*(?:\.\d+)?%?(?:\s+(?:day|days|week|weeks|month|months|year|years|hour|hours))?\b", re.IGNORECASE)


def jaccard_similarity(text_a: str, text_b: str) -> float:
    toks_a = set(preprocess_text(text_a, PreprocessConfig(use_lemmatization=True))["tokens"])  # type: ignore[arg-type]
    toks_b = set(preprocess_text(text_b, PreprocessConfig(use_lemmatization=True))["tokens"])  # type: ignore[arg-type]
    if not toks_a and not toks_b:
        return 1.0
    union = toks_a | toks_b
    return len(toks_a & toks_b) / len(union) if union else 0.0


def tfidf_cosine_similarity(text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0
    vec = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))
    matrix = vec.fit_transform([text_a, text_b])
    return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])


def compare_two_texts(
    text_a: str,
    text_b: str,
    label_a: str = "Document A",
    label_b: str = "Document B",
) -> dict[str, object]:
    """Compare two documents: cosine/Jaccard scores, line diff, and numeric/entity changes."""
    cos_sim = round(tfidf_cosine_similarity(text_a, text_b), 4)
    jac_sim = round(jaccard_similarity(text_a, text_b), 4)

    lines_a = [ln.strip() for ln in text_a.splitlines() if ln.strip()]
    lines_b = [ln.strip() for ln in text_b.splitlines() if ln.strip()]
    diff = list(difflib.unified_diff(lines_a, lines_b, fromfile=label_a, tofile=label_b, lineterm=""))
    added = [ln[1:].strip() for ln in diff if ln.startswith("+") and not ln.startswith("+++")]
    removed = [ln[1:].strip() for ln in diff if ln.startswith("-") and not ln.startswith("---")]

    nums_a = set(m.group(0).strip().lower() for m in NUMBER_PATTERN.finditer(text_a))
    nums_b = set(m.group(0).strip().lower() for m in NUMBER_PATTERN.finditer(text_b))

    ents_a = {(str(e["label"]), str(e["text"])) for e in extract_entities(text_a)}
    ents_b = {(str(e["label"]), str(e["text"])) for e in extract_entities(text_b)}

    return {
        "cosine_similarity": cos_sim,
        "jaccard_similarity": jac_sim,
        "added_lines": added,
        "removed_lines": removed,
        "numbers_only_in_a": sorted(nums_a - nums_b),
        "numbers_only_in_b": sorted(nums_b - nums_a),
        "entities_only_in_a": [{"label": lbl, "text": txt} for lbl, txt in sorted(ents_a - ents_b)],
        "entities_only_in_b": [{"label": lbl, "text": txt} for lbl, txt in sorted(ents_b - ents_a)],
        "diff": diff[:80],
    }


def find_duplicates(db: Session, threshold: float = 0.75) -> dict[str, object]:
    """Detect exact duplicates (SHA-256) and near-duplicates (TF-IDF cosine / Jaccard)."""
    docs = db.query(Document).order_by(Document.id).all()

    by_hash: dict[str, list[dict[str, object]]] = defaultdict(list)
    for d in docs:
        by_hash[d.sha256_hash].append({"id": d.id, "title": d.title, "filename": d.filename})
    exact_groups = [group for group in by_hash.values() if len(group) > 1]

    near_pairs: list[dict[str, object]] = []
    if len(docs) >= 2:
        vec = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))
        mat = vec.fit_transform([d.original_text for d in docs])
        sims = cosine_similarity(mat)
        for i in range(len(docs)):
            for j in range(i + 1, len(docs)):
                if docs[i].sha256_hash == docs[j].sha256_hash:
                    continue
                cos = float(sims[i, j])
                jac = jaccard_similarity(docs[i].original_text, docs[j].original_text)
                if cos >= threshold or jac >= threshold:
                    near_pairs.append(
                        {
                            "doc_a": {"id": docs[i].id, "title": docs[i].title},
                            "doc_b": {"id": docs[j].id, "title": docs[j].title},
                            "cosine_similarity": round(cos, 4),
                            "jaccard_similarity": round(jac, 4),
                        }
                    )

    return {
        "total_documents": len(docs),
        "threshold": threshold,
        "exact_duplicate_groups": exact_groups,
        "near_duplicate_pairs": near_pairs,
    }


def _extract_numeric_claims(sentence: str) -> list[dict[str, object]]:
    """Extract normalized key/unit numeric claims from a sentence for rule-based comparison."""
    claims: list[dict[str, object]] = []
    # Match e.g. "20 days", "72 hours", "$50,000", "15%"
    pattern = re.compile(
        r"(?P<money>\$\d{1,3}(?:,\d{3})*(?:\.\d+)?)"
        r"|(?P<percent>\d+(?:\.\d+)?%)"
        r"|(?P<qty>\d+(?:\.\d+)?)\s+(?P<unit>day|days|week|weeks|month|months|year|years|hour|hours)",
        re.IGNORECASE,
    )
    tokens = set(preprocess_text(sentence, PreprocessConfig(remove_stopwords=True, use_lemmatization=True))["tokens"])  # type: ignore[arg-type]
    topic_tokens = {t for t in tokens if t.isalpha() and len(t) > 2}
    for m in pattern.finditer(sentence):
        if m.group("money"):
            raw = m.group("money")
            unit = "usd"
            value = float(raw.replace("$", "").replace(",", ""))
        elif m.group("percent"):
            raw = m.group("percent")
            unit = "percent"
            value = float(raw.replace("%", ""))
        else:
            unit = m.group("unit").lower().rstrip("s")
            value = float(m.group("qty"))
            raw = f"{m.group('qty')} {m.group('unit')}"
        claims.append(
            {
                "raw": raw,
                "value": value,
                "unit": unit,
                "sentence": sentence,
                "topic_tokens": topic_tokens,
            }
        )
    return claims


def detect_inconsistencies(
    documents: list[dict[str, object]],
    min_topic_overlap: float = 0.4,
) -> list[dict[str, object]]:
    """Detect potential numerical/policy inconsistencies across documents.

    Example flagged:
      Doc A: "Employees are eligible for 20 days of annual leave."
      Doc B: "Employees are eligible for 25 days of annual leave."
    All findings are marked `needs_review` rather than confirmed contradictions.
    """
    all_claims: list[dict[str, object]] = []
    for doc in documents:
        for sent in sentence_tokenize(str(doc["text"])):
            for claim in _extract_numeric_claims(sent):
                claim["document_id"] = doc.get("id")
                claim["title"] = doc.get("title", "Untitled")
                claim["version"] = doc.get("version", "1.0")
                all_claims.append(claim)

    findings: list[dict[str, object]] = []
    seen_pairs: set[tuple[object, object, str, str]] = set()
    for i in range(len(all_claims)):
        for j in range(i + 1, len(all_claims)):
            a, b = all_claims[i], all_claims[j]
            if a["document_id"] == b["document_id"]:
                continue
            if a["unit"] != b["unit"] or a["value"] == b["value"]:
                continue
            ta: set[str] = a["topic_tokens"]  # type: ignore[assignment]
            tb: set[str] = b["topic_tokens"]  # type: ignore[assignment]
            union = ta | tb
            overlap = len(ta & tb) / len(union) if union else 0.0
            if overlap >= min_topic_overlap:
                key = (a["document_id"], b["document_id"], str(a["raw"]), str(b["raw"]))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                findings.append(
                    {
                        "status": "needs_review",
                        "unit": a["unit"],
                        "topic_overlap": round(overlap, 3),
                        "shared_terms": sorted(ta & tb),
                        "source_a": {
                            "document_id": a["document_id"],
                            "title": a["title"],
                            "version": a["version"],
                            "value": a["raw"],
                            "sentence": a["sentence"],
                        },
                        "source_b": {
                            "document_id": b["document_id"],
                            "title": b["title"],
                            "version": b["version"],
                            "value": b["raw"],
                            "sentence": b["sentence"],
                        },
                    }
                )
    return findings


def compare_db_documents(db: Session, doc_a_id: int, doc_b_id: int) -> dict[str, object]:
    doc_a = db.get(Document, doc_a_id)
    doc_b = db.get(Document, doc_b_id)
    if not doc_a or not doc_b:
        raise ValueError("One or both document IDs were not found.")
    result = compare_two_texts(
        doc_a.original_text,
        doc_b.original_text,
        label_a=f"{doc_a.title} (v{doc_a.version})",
        label_b=f"{doc_b.title} (v{doc_b.version})",
    )
    inconsistencies = detect_inconsistencies(
        [
            {"id": doc_a.id, "title": doc_a.title, "version": doc_a.version, "text": doc_a.original_text},
            {"id": doc_b.id, "title": doc_b.title, "version": doc_b.version, "text": doc_b.original_text},
        ]
    )
    db.add(
        DocumentComparison(
            document_a_id=doc_a.id,
            document_b_id=doc_b.id,
            cosine_similarity=float(result["cosine_similarity"]),  # type: ignore[arg-type]
            jaccard_similarity=float(result["jaccard_similarity"]),  # type: ignore[arg-type]
            summary=f"{len(result['added_lines'])} added, {len(result['removed_lines'])} removed, {len(inconsistencies)} potential inconsistencies",  # type: ignore[arg-type]
        )
    )
    db.commit()
    return {
        "document_a": {"id": doc_a.id, "title": doc_a.title, "version": doc_a.version},
        "document_b": {"id": doc_b.id, "title": doc_b.title, "version": doc_b.version},
        **result,
        "potential_inconsistencies": inconsistencies,
    }
