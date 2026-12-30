"""Pytest suite for the simplified 19-table PostgreSQL database layer.

Runs against TEST_DATABASE_URL (never against your main development database).
Each test executes inside a rolled-back transaction for clean isolation.

Usage:
  1. Create a separate test DB: createdb enterprise_knowledge_test_db
  2. Set TEST_DATABASE_URL in .env (or env var)
  3. Run: pytest database/test_database.py -v
"""

from __future__ import annotations

import hashlib
import os

import pytest
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from database.config import db_settings
from database.models import (
    AuditLog,
    ClassificationModel,
    Department,
    Document,
    DocumentCategory,
    DocumentClassification,
    DocumentComparison,
    DocumentInconsistency,
    DocumentPermission,
    ExtractedEntity,
    LexiconEntry,
    MorphologicalResult,
    Role,
    SearchLog,
    User,
)
from database.repositories import (
    add_document_version,
    create_document_with_first_version,
    create_user,
    find_exact_duplicate_by_hash,
    full_text_search_chunks,
    log_audit_event,
    lookup_lexicon_with_relations,
    review_inconsistency,
    user_has_permission,
)
from database.seed import seed_all

TEST_URL = os.getenv("TEST_DATABASE_URL", db_settings.test_database_url)


@pytest.fixture(scope="session")
def pg_engine():
    if "USER:PASSWORD" in TEST_URL:
        pytest.skip("Set TEST_DATABASE_URL to a real local PostgreSQL test database.")
    engine = create_engine(TEST_URL, future=True)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"Local PostgreSQL test database unreachable: {exc}")
    yield engine
    engine.dispose()


@pytest.fixture()
def db(pg_engine) -> Session:
    """Provide an isolated transaction that always rolls back after each test."""
    connection = pg_engine.connect()
    outer_tx = connection.begin()
    TestSession = sessionmaker(bind=connection, join_transaction_mode="create_savepoint")
    session = TestSession()
    seed_all(session)
    try:
        yield session
    finally:
        session.close()
        outer_tx.rollback()
        connection.close()


def test_required_tables_exist(pg_engine):
    tables = set(inspect(pg_engine).get_table_names())
    expected = {
        "departments",
        "roles",
        "users",
        "user_roles",
        "document_categories",
        "documents",
        "document_versions",
        "document_chunks",
        "lexicon_entries",
        "lexical_relations",
        "morphological_results",
        "extracted_entities",
        "classification_models",
        "document_classifications",
        "search_logs",
        "document_comparisons",
        "document_inconsistencies",
        "document_permissions",
        "audit_logs",
    }
    assert expected.issubset(tables)


def test_user_roles_and_unique_email(db: Session):
    hr = db.scalar(select(Department).where(Department.name == "HR"))
    user = create_user(db, "Alice Verma", "alice@example.com", "hashed-pw", hr.id, ["Manager", "Employee"])
    assert len(user.user_roles) == 2

    with pytest.raises(IntegrityError):
        db.add(User(full_name="Duplicate", email="alice@example.com", password_hash="x"))
        db.flush()
    db.rollback()


def test_document_versioning_duplicate_hash_and_fts(db: Session):
    hr = db.scalar(select(Department).where(Department.name == "HR"))
    cat = db.scalar(select(DocumentCategory).where(DocumentCategory.name == "HR"))
    user = create_user(db, "Bob", "bob@example.com", "hashed-pw", hr.id, ["Manager"])

    raw = b"Employees are eligible for 20 days of annual leave."
    sha = hashlib.sha256(raw).hexdigest()
    doc, v1 = create_document_with_first_version(
        db,
        title="Leave Policy",
        original_filename="leave_v1.txt",
        stored_filename="leave_v1_test.txt",
        file_path="data/uploads/leave_v1_test.txt",
        file_type="txt",
        file_size=len(raw),
        file_hash=sha,
        extracted_text=raw.decode(),
        chunks=[(1, raw.decode())],
        uploaded_by=user.id,
        department_id=hr.id,
        category_id=cat.id,
    )
    assert doc.current_version_id == v1.id
    assert find_exact_duplicate_by_hash(db, sha).id == doc.id

    # Add version 2 without losing version 1.
    v2_text = "Employees are eligible for 25 days of annual leave."
    v2 = add_document_version(
        db,
        document=doc,
        file_path="data/uploads/leave_v2_test.txt",
        file_hash=hashlib.sha256(v2_text.encode()).hexdigest(),
        extracted_text=v2_text,
        chunks=[(1, v2_text)],
        uploaded_by=user.id,
        change_description="Updated annual leave quota",
    )
    assert v2.version_number == 2
    assert doc.current_version_id == v2.id

    # PostgreSQL full-text search trigger + GIN index check.
    hits = full_text_search_chunks(db, "annual leave", department_id=hr.id)
    assert len(hits) >= 1
    assert hits[0]["version_number"] == 2


def test_lexicon_relations_and_nlp_persistence(db: Session):
    res = lookup_lexicon_with_relations(db, "employee")
    assert res["found"] is True
    assert "staff" in res["entries"][0]["relations"]["Synonym"]

    hr = db.scalar(select(Department).where(Department.name == "HR"))
    doc, v1 = create_document_with_first_version(
        db,
        title="NLP Sample",
        original_filename="nlp.txt",
        stored_filename="nlp_test.txt",
        file_path="data/uploads/nlp_test.txt",
        file_type="txt",
        file_size=40,
        file_hash="a" * 64,
        extracted_text="Unhappiness costs $5000.",
        chunks=[(1, "Unhappiness costs $5000.")],
        department_id=hr.id,
    )

    db.add(
        MorphologicalResult(
            document_version_id=v1.id,
            original_word="unhappiness",
            root_word="happy",
            prefix="un",
            suffix="ness",
            lemma="unhappiness",
            morph_category="noun",
            is_morphotactics_valid=True,
        )
    )
    db.add(
        ExtractedEntity(
            document_version_id=v1.id,
            entity_text="$5000",
            entity_type="MONEY",
            start_position=18,
            end_position=23,
            confidence_score=0.95,
        )
    )
    db.commit()
    assert len(v1.morphological_results) == 1
    assert len(v1.entities) == 1


def test_classification_search_comparison_inconsistency_and_governance(db: Session):
    hr = db.scalar(select(Department).where(Department.name == "HR"))
    cat = db.scalar(select(DocumentCategory).where(DocumentCategory.name == "HR"))
    emp_role = db.scalar(select(Role).where(Role.name == "Employee"))
    reviewer = create_user(db, "Carol", "carol@example.com", "hashed-pw", hr.id, ["Manager", "Employee"])

    doc_a, va = create_document_with_first_version(
        db,
        title="Policy A",
        original_filename="a.txt",
        stored_filename="a_test.txt",
        file_path="data/uploads/a_test.txt",
        file_type="txt",
        file_size=10,
        file_hash="b" * 64,
        extracted_text="Annual leave is 20 days.",
        chunks=[(1, "Annual leave is 20 days.")],
        department_id=hr.id,
        category_id=cat.id,
    )
    _, vb = create_document_with_first_version(
        db,
        title="Policy B",
        original_filename="b.txt",
        stored_filename="b_test.txt",
        file_path="data/uploads/b_test.txt",
        file_type="txt",
        file_size=10,
        file_hash="c" * 64,
        extracted_text="Annual leave is 25 days.",
        chunks=[(1, "Annual leave is 25 days.")],
        department_id=hr.id,
        category_id=cat.id,
    )

    model = ClassificationModel(
        model_name="baseline_nb",
        algorithm="Naive Bayes",
        model_version="v1",
        model_file_path="data/models/latest_classifier.joblib",
        accuracy=0.62,
        precision_score=0.75,
        recall_score=0.62,
        f1_score=0.62,
        is_active=True,
    )
    db.add(model)
    db.flush()
    db.add(
        DocumentClassification(
            document_version_id=va.id,
            model_id=model.id,
            predicted_category_id=cat.id,
            confidence_score=0.81,
        )
    )
    db.add(SearchLog(user_id=reviewer.id, query_text="annual leave", search_type="bm25", result_count=2))
    db.add(
        DocumentComparison(
            source_version_id=va.id,
            target_version_id=vb.id,
            cosine_similarity=0.82,
            jaccard_similarity=0.67,
            is_near_duplicate=True,
        )
    )
    inc = DocumentInconsistency(
        source_version_id=va.id,
        target_version_id=vb.id,
        inconsistency_type="Numerical Difference",
        source_statement="Annual leave is 20 days.",
        target_statement="Annual leave is 25 days.",
        source_value="20 days",
        target_value="25 days",
        confidence_score=0.8,
    )
    db.add(inc)
    db.add(
        DocumentPermission(
            document_id=doc_a.id,
            role_id=emp_role.id,
            permission_type="READ",
            granted_by=reviewer.id,
        )
    )
    db.commit()

    reviewed = review_inconsistency(db, inc.id, reviewer.id, "confirmed")
    assert reviewed.review_status == "confirmed"
    assert user_has_permission(db, reviewer.id, doc_a.id, "READ") is True
    assert user_has_permission(db, reviewer.id, doc_a.id, "DELETE") is False

    audit = log_audit_event(
        db,
        action="DOCUMENT_READ",
        resource_type="document",
        user_id=reviewer.id,
        document_id=doc_a.id,
        details={"note": "checked", "password": "must-be-stripped"},
    )
    assert "password" not in audit.details
    assert isinstance(db.get(AuditLog, audit.id), AuditLog)


def test_seed_is_idempotent(db: Session):
    second = seed_all(db)
    assert all(count == 0 for count in second.values())
    assert db.query(LexiconEntry).count() >= 12


def test_permission_xor_constraint(db: Session):
    hr = db.scalar(select(Department).where(Department.name == "HR"))
    emp_role = db.scalar(select(Role).where(Role.name == "Employee"))
    user = create_user(db, "Dana", "dana@example.com", "hashed-pw", hr.id, ["Employee"])
    doc, _ = create_document_with_first_version(
        db,
        title="Protected",
        original_filename="p.txt",
        stored_filename="p_test.txt",
        file_path="data/uploads/p_test.txt",
        file_type="txt",
        file_size=5,
        file_hash="d" * 64,
        extracted_text="Secret.",
        chunks=[(1, "Secret.")],
        department_id=hr.id,
    )
    with pytest.raises(IntegrityError):
        db.add(
            DocumentPermission(
                document_id=doc.id,
                user_id=user.id,
                role_id=emp_role.id,  # violates XOR constraint
                permission_type="READ",
            )
        )
        db.flush()
    db.rollback()
