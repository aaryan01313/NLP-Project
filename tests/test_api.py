"""API integration tests using FastAPI TestClient and an isolated SQLite DB."""

from __future__ import annotations

from io import BytesIO

import pymupdf
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import config, database
from app.database import Base, get_db
from app.main import app
from app.nlp.lexicon import seed_default_lexicon


def _make_test_client(tmp_path, monkeypatch) -> TestClient:
    monkeypatch.setattr(config.settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(config.settings, "models_dir", tmp_path / "models")
    config.settings.ensure_directories()

    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    TestSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    Base.metadata.create_all(bind=test_engine)

    with TestSession() as db:
        seed_default_lexicon(db)

    def _override_get_db():
        db = TestSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    monkeypatch.setattr(database, "SessionLocal", TestSession)
    return TestClient(app)


def _make_pdf_bytes(pages: list[str]) -> bytes:
    pdf = pymupdf.open()
    for text in pages:
        page = pdf.new_page()
        page.insert_text((72, 72), text)
    out = pdf.tobytes()
    pdf.close()
    return out


def _make_docx_bytes(lines: list[str]) -> bytes:
    doc = DocxDocument()
    for line in lines:
        doc.add_paragraph(line)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_end_to_end_document_search_comparison_and_nlp(tmp_path, monkeypatch):
    client = _make_test_client(tmp_path, monkeypatch)
    try:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200

        # Upload TXT, PDF (2 pages), DOCX
        r_txt = client.post(
            "/api/v1/documents/upload",
            files={"file": ("leave_v1.txt", b"Employees are eligible for 20 days of annual leave.", "text/plain")},
            data={"title": "Leave Policy v1", "department": "HR", "version": "1.0"},
        )
        assert r_txt.status_code == 201
        doc1_id = r_txt.json()["id"]

        pdf_bytes = _make_pdf_bytes(
            [
                "Employees are eligible for 25 days of annual leave.",
                "Contact hr@company.com regarding policy HR-202 before 2026-12-31.",
            ]
        )
        r_pdf = client.post(
            "/api/v1/documents/upload",
            files={"file": ("leave_v2.pdf", pdf_bytes, "application/pdf")},
            data={"title": "Leave Policy v2", "department": "HR", "version": "2.0"},
        )
        assert r_pdf.status_code == 201
        assert r_pdf.json()["page_count"] == 2
        doc2_id = r_pdf.json()["id"]

        docx_bytes = _make_docx_bytes(["All production servers require multi-factor authentication."])
        r_docx = client.post(
            "/api/v1/documents/upload",
            files={"file": ("it_sec.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
            data={"title": "IT Security", "department": "IT"},
        )
        assert r_docx.status_code == 201

        # Exact duplicate upload detection
        r_dup_upload = client.post(
            "/api/v1/documents/upload",
            files={"file": ("leave_v1_copy.txt", b"Employees are eligible for 20 days of annual leave.", "text/plain")},
            data={"title": "Leave Policy Copy", "department": "HR"},
        )
        assert r_dup_upload.status_code == 201

        # Invalid/empty uploads fail cleanly
        assert client.post("/api/v1/documents/upload", files={"file": ("empty.txt", b"   ", "text/plain")}).status_code == 400
        assert client.post("/api/v1/documents/upload", files={"file": ("bad.pdf", b"not-a-pdf", "application/pdf")}).status_code == 400
        assert client.post("/api/v1/documents/upload", files={"file": ("bad.exe", b"mz", "application/octet-stream")}).status_code == 400

        # Search (BM25, TF-IDF, Hybrid) with synonym expansion
        sr = client.post("/api/v1/search/bm25", json={"query": "vacation leave", "top_k": 3})
        assert sr.status_code == 200
        assert sr.json()["result_count"] >= 1
        assert sr.json()["results"][0]["page_number"] == 1

        hr = client.post("/api/v1/search/hybrid", json={"query": "multi-factor authentication", "department": "IT"})
        assert hr.status_code == 200
        assert hr.json()["results"][0]["title"] == "IT Security"

        # Comparison, duplicates, and inconsistency detection
        cmp_res = client.post("/api/v1/documents/compare", json={"document_a_id": doc1_id, "document_b_id": doc2_id})
        assert cmp_res.status_code == 200
        assert len(cmp_res.json()["potential_inconsistencies"]) == 1

        dup_res = client.post("/api/v1/documents/duplicates", json={"threshold": 0.75})
        assert dup_res.status_code == 200
        assert len(dup_res.json()["exact_duplicate_groups"]) == 1

        inc_res = client.post("/api/v1/documents/inconsistencies", json={"min_topic_overlap": 0.4})
        assert inc_res.status_code == 200
        assert inc_res.json()["finding_count"] >= 1

        # Lexicon CRUD + lookup
        add_lex = client.post(
            "/api/v1/lexicon",
            json={"word": "kpi", "lemma": "kpi", "domain": "operations", "definition": "Key Performance Indicator", "synonyms": ["metric"]},
        )
        assert add_lex.status_code == 201
        assert client.get("/api/v1/lexicon/kpi").json()["found"] is True
        assert client.get("/api/v1/lexicon/search?q=vacation").json()["count"] >= 1

        # Core NLP endpoints smoke checks
        assert client.post("/api/v1/nlp/tokenize", json={"text": "Don't stop!"}).status_code == 200
        assert client.post("/api/v1/nlp/morphology", json={"text": "unhappiness"}).json()["root"] == "happy"
        assert client.post("/api/v1/nlp/morphotactics", json={"word": "unhappiness"}).json()["morphotactics"]["valid"] is True
        assert client.post("/api/v1/nlp/orthography", json={"text": "ORGANISATION!!!"}).json()["normalized"] == "organization"
        assert client.post("/api/v1/nlp/automata/test", json={"automaton": "document_code", "text": "HR-01"}).json()["accepted"] is True
        assert client.post("/api/v1/nlp/fst/generate", json={"root": "happy", "prefix": "un", "feature": "NESS"}).json()["surface"] == "unhappiness"
        assert client.post("/api/v1/nlp/ngrams", json={"context": "annual leave"}).status_code == 200
        assert client.post("/api/v1/nlp/pos-tag", json={"text": "Employees submit reports."}).status_code == 200
        assert client.post("/api/v1/nlp/parse", json={"text": "Employees submit reports."}).status_code == 200
        assert client.post("/api/v1/nlp/ner", json={"text": "Budget is $10,000 on 2026-05-01."}).json()["count"] >= 2
        assert client.post("/api/v1/nlp/keywords", json={"text": "Enterprise search uses BM25 and TF-IDF ranking."}).status_code == 200
        assert client.post("/api/v1/nlp/summarize", json={"text": "One sentence. Two sentence. Three sentence."}).status_code == 200

        # Classification endpoints
        assert client.post("/api/v1/classification/predict", json={"text": "Quarterly budget and vendor invoices"}).status_code == 200
        assert client.get("/api/v1/classification/metrics").status_code == 200
    finally:
        app.dependency_overrides.clear()
