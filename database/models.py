"""Simplified, normalized (3NF) SQLAlchemy 2.x ORM models for PostgreSQL.

Designed specifically for a college-project scope: 19 clear, well-normalized
tables covering every domain of the Enterprise Knowledge Intelligence Platform
without unnecessary enterprise bloat.

Domains:
  1. Core & RBAC (4):         departments, roles, users, user_roles
  2. Documents (4):           document_categories, documents, document_versions, document_chunks
  3. NLP & Linguistics (4):   lexicon_entries, lexical_relations, morphological_results, extracted_entities
  4. ML & IR (3):             classification_models, document_classifications, search_logs
  5. Comparison (2):          document_comparisons, document_inconsistencies
  6. Governance & Audit (2):  document_permissions, audit_logs
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.session import Base


def _utcnow() -> datetime:
    return datetime.now(UTC)


# ---------------------------------------------------------------------------
# 1. Core Organisation & RBAC (4 tables)
# ---------------------------------------------------------------------------


class Department(Base):
    __tablename__ = "departments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )

    users: Mapped[list[User]] = relationship(back_populates="department")
    documents: Mapped[list[Document]] = relationship(back_populates="department")


class Role(Base):
    __tablename__ = "roles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )

    user_roles: Mapped[list[UserRole]] = relationship(
        back_populates="role", cascade="all, delete-orphan"
    )


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    full_name: Mapped[str] = mapped_column(String(150), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    department_id: Mapped[int | None] = mapped_column(
        ForeignKey("departments.id", ondelete="SET NULL"), nullable=True, index=True
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        onupdate=_utcnow,
        server_default=func.now(),
        nullable=False,
    )

    department: Mapped[Department | None] = relationship(back_populates="users")
    user_roles: Mapped[list[UserRole]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class UserRole(Base):
    __tablename__ = "user_roles"
    __table_args__ = (UniqueConstraint("user_id", "role_id", name="uq_user_role"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    role_id: Mapped[int] = mapped_column(
        ForeignKey("roles.id", ondelete="CASCADE"), nullable=False, index=True
    )
    assigned_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )

    user: Mapped[User] = relationship(back_populates="user_roles")
    role: Mapped[Role] = relationship(back_populates="user_roles")


# ---------------------------------------------------------------------------
# 2. Document Management & Versioning (4 tables)
# ---------------------------------------------------------------------------


class DocumentCategory(Base):
    __tablename__ = "document_categories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )

    documents: Mapped[list[Document]] = relationship(back_populates="category")


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(
            "status IN ('Draft', 'Under Review', 'Approved', 'Active', 'Archived', 'Expired')",
            name="ck_documents_status",
        ),
        CheckConstraint("file_size >= 0", name="ck_documents_file_size_nonneg"),
        Index("ix_documents_dept_cat_status", "department_id", "category_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_filename: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    file_path: Mapped[str] = mapped_column(String(500), nullable=False)
    file_type: Mapped[str] = mapped_column(String(16), nullable=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)  # SHA-256

    uploaded_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    department_id: Mapped[int | None] = mapped_column(
        ForeignKey("departments.id", ondelete="SET NULL"), nullable=True, index=True
    )
    category_id: Mapped[int | None] = mapped_column(
        ForeignKey("document_categories.id", ondelete="SET NULL"), nullable=True, index=True
    )
    # use_alter breaks the circular dependency between documents and document_versions cleanly.
    current_version_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            "document_versions.id",
            ondelete="SET NULL",
            use_alter=True,
            name="fk_documents_current_version",
        ),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(String(24), default="Draft", nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        onupdate=_utcnow,
        server_default=func.now(),
        nullable=False,
    )
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    department: Mapped[Department | None] = relationship(back_populates="documents")
    category: Mapped[DocumentCategory | None] = relationship(back_populates="documents")
    versions: Mapped[list[DocumentVersion]] = relationship(
        back_populates="document",
        foreign_keys="DocumentVersion.document_id",
        cascade="all, delete-orphan",
        order_by="DocumentVersion.version_number",
    )
    permissions: Mapped[list[DocumentPermission]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class DocumentVersion(Base):
    """Immutable version history + inline approval fields (keeps schema simple)."""

    __tablename__ = "document_versions"
    __table_args__ = (
        UniqueConstraint("document_id", "version_number", name="uq_document_version_number"),
        CheckConstraint("version_number >= 1", name="ck_version_number_positive"),
        CheckConstraint(
            "status IN ('Draft', 'Under Review', 'Approved', 'Active', 'Archived', 'Expired')",
            name="ck_document_versions_status",
        ),
        CheckConstraint(
            "approval_status IN ('Pending', 'Approved', 'Rejected')",
            name="ck_document_versions_approval_status",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    file_path: Mapped[str] = mapped_column(String(500), nullable=False)
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    extracted_text: Mapped[str] = mapped_column(Text, nullable=False)
    uploaded_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    change_description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="Draft", nullable=False, index=True)

    # Lightweight approval tracking (avoids a separate document_approvals table).
    approval_status: Mapped[str] = mapped_column(String(20), default="Pending", nullable=False)
    reviewed_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    review_comments: Mapped[str] = mapped_column(Text, default="", nullable=False)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )

    document: Mapped[Document] = relationship(
        back_populates="versions", foreign_keys=[document_id]
    )
    chunks: Mapped[list[DocumentChunk]] = relationship(
        back_populates="version",
        cascade="all, delete-orphan",
        order_by="DocumentChunk.chunk_index",
    )
    entities: Mapped[list[ExtractedEntity]] = relationship(
        back_populates="version", cascade="all, delete-orphan"
    )
    morphological_results: Mapped[list[MorphologicalResult]] = relationship(
        back_populates="version", cascade="all, delete-orphan"
    )
    classifications: Mapped[list[DocumentClassification]] = relationship(
        back_populates="version", cascade="all, delete-orphan"
    )


class DocumentChunk(Base):
    """Combines page tracking and retrieval chunking in one table."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_version_id", "chunk_index", name="uq_version_chunk_index"),
        CheckConstraint("page_number >= 1", name="ck_chunk_page_positive"),
        CheckConstraint("chunk_index >= 0", name="ck_chunk_index_nonneg"),
        Index("ix_document_chunks_fts", "search_vector", postgresql_using="gin"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_version_id: Mapped[int] = mapped_column(
        ForeignKey("document_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    page_number: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    start_position: Mapped[int | None] = mapped_column(Integer, nullable=True)
    end_position: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # PostgreSQL full-text search vector (populated automatically by trigger in schema.sql).
    search_vector: Mapped[str | None] = mapped_column(TSVECTOR, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )

    version: Mapped[DocumentVersion] = relationship(back_populates="chunks")


# ---------------------------------------------------------------------------
# 3. NLP & Linguistic Processing (4 tables)
# ---------------------------------------------------------------------------


class LexiconEntry(Base):
    """Custom enterprise dictionary (replaces comma-separated synonyms with lexical_relations)."""

    __tablename__ = "lexicon_entries"
    __table_args__ = (
        UniqueConstraint("word", "part_of_speech", "language", "domain", name="uq_lexicon_entry"),
        CheckConstraint("frequency >= 1", name="ck_lexicon_frequency_positive"),
        Index("ix_lexicon_word_lang_domain", "word", "language", "domain"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    word: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    lemma: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    part_of_speech: Mapped[str] = mapped_column(String(32), default="noun", nullable=False)
    language: Mapped[str] = mapped_column(String(16), default="en", nullable=False)
    domain: Mapped[str] = mapped_column(String(100), default="general", nullable=False, index=True)
    definition: Mapped[str] = mapped_column(Text, default="", nullable=False)
    source: Mapped[str] = mapped_column(String(100), default="custom", nullable=False)
    frequency: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        onupdate=_utcnow,
        server_default=func.now(),
        nullable=False,
    )


class LexicalRelation(Base):
    """Normalized 3NF relationships between lexicon entries."""

    __tablename__ = "lexical_relations"
    __table_args__ = (
        UniqueConstraint(
            "source_entry_id", "target_entry_id", "relation_type", name="uq_lexical_relation"
        ),
        CheckConstraint(
            "relation_type IN ('Synonym', 'Antonym', 'Hypernym', 'Hyponym', 'Related Word')",
            name="ck_lexical_relation_type",
        ),
        CheckConstraint("source_entry_id <> target_entry_id", name="ck_no_self_lexical_relation"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_entry_id: Mapped[int] = mapped_column(
        ForeignKey("lexicon_entries.id", ondelete="CASCADE"), nullable=False, index=True
    )
    target_entry_id: Mapped[int] = mapped_column(
        ForeignKey("lexicon_entries.id", ondelete="CASCADE"), nullable=False, index=True
    )
    relation_type: Mapped[str] = mapped_column(String(24), nullable=False)


class MorphologicalResult(Base):
    """Compact table storing morphology, morphotactics check, and spelling suggestion."""

    __tablename__ = "morphological_results"
    __table_args__ = (
        CheckConstraint(
            "correction_status IN ('None', 'Suggested', 'Accepted', 'Rejected')",
            name="ck_morph_correction_status",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_version_id: Mapped[int] = mapped_column(
        ForeignKey("document_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    chunk_id: Mapped[int | None] = mapped_column(
        ForeignKey("document_chunks.id", ondelete="SET NULL"), nullable=True
    )
    original_word: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    root_word: Mapped[str] = mapped_column(String(120), nullable=False)
    prefix: Mapped[str | None] = mapped_column(String(64), nullable=True)
    suffix: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lemma: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    morph_category: Mapped[str] = mapped_column(String(64), default="unknown", nullable=False)
    is_morphotactics_valid: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    validation_message: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    normalized_form: Mapped[str | None] = mapped_column(String(120), nullable=True)
    suggested_spelling: Mapped[str | None] = mapped_column(String(120), nullable=True)
    correction_status: Mapped[str] = mapped_column(String(20), default="None", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )

    version: Mapped[DocumentVersion] = relationship(back_populates="morphological_results")


class ExtractedEntity(Base):
    """Named entities traced back to document version, chunk, and character offsets."""

    __tablename__ = "extracted_entities"
    __table_args__ = (
        CheckConstraint(
            "entity_type IN ('PERSON', 'ORGANIZATION', 'LOCATION', 'DATE', 'MONEY', 'PRODUCT', 'DOC_ID', 'EMAIL', 'DURATION', 'OTHER')",
            name="ck_entity_type",
        ),
        CheckConstraint(
            "confidence_score >= 0.0 AND confidence_score <= 1.0",
            name="ck_entity_confidence_range",
        ),
        Index("ix_entities_version_type", "document_version_id", "entity_type"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_version_id: Mapped[int] = mapped_column(
        ForeignKey("document_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    chunk_id: Mapped[int | None] = mapped_column(
        ForeignKey("document_chunks.id", ondelete="SET NULL"), nullable=True
    )
    entity_text: Mapped[str] = mapped_column(String(255), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    start_position: Mapped[int | None] = mapped_column(Integer, nullable=True)
    end_position: Mapped[int | None] = mapped_column(Integer, nullable=True)
    confidence_score: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )

    version: Mapped[DocumentVersion] = relationship(back_populates="entities")


# ---------------------------------------------------------------------------
# 4. ML Classification & Information Retrieval (3 tables)
# ---------------------------------------------------------------------------


class ClassificationModel(Base):
    """Trained classical ML model metadata and evaluation metrics (joblib saved on disk)."""

    __tablename__ = "classification_models"
    __table_args__ = (
        CheckConstraint(
            "algorithm IN ('Naive Bayes', 'Logistic Regression', 'Linear SVM', 'Random Forest')",
            name="ck_model_algorithm",
        ),
        UniqueConstraint("model_name", "model_version", name="uq_model_name_version"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(40), nullable=False)
    model_version: Mapped[str] = mapped_column(String(40), nullable=False)
    training_dataset: Mapped[str] = mapped_column(String(150), default="sample_data", nullable=False)
    model_file_path: Mapped[str] = mapped_column(String(500), nullable=False)
    accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    precision_score: Mapped[float] = mapped_column(Float, nullable=False)
    recall_score: Mapped[float] = mapped_column(Float, nullable=False)
    f1_score: Mapped[float] = mapped_column(Float, nullable=False)
    # JSONB fits variable details like confusion matrix & per-class metrics.
    metrics: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )

    predictions: Mapped[list[DocumentClassification]] = relationship(back_populates="model")


class DocumentClassification(Base):
    __tablename__ = "document_classifications"
    __table_args__ = (
        CheckConstraint(
            "prediction_status IN ('Predicted', 'Accepted', 'Overridden')",
            name="ck_classification_status",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_version_id: Mapped[int] = mapped_column(
        ForeignKey("document_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    model_id: Mapped[int] = mapped_column(
        ForeignKey("classification_models.id", ondelete="CASCADE"), nullable=False, index=True
    )
    predicted_category_id: Mapped[int | None] = mapped_column(
        ForeignKey("document_categories.id", ondelete="SET NULL"), nullable=True
    )
    # Nullable for LinearSVC which produces decision margins rather than probabilities.
    confidence_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    prediction_status: Mapped[str] = mapped_column(String(20), default="Predicted", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )

    version: Mapped[DocumentVersion] = relationship(back_populates="classifications")
    model: Mapped[ClassificationModel] = relationship(back_populates="predictions")


class SearchLog(Base):
    """Query history + lightweight JSONB snapshot of top ranked citations."""

    __tablename__ = "search_logs"
    __table_args__ = (
        CheckConstraint(
            "search_type IN ('keyword', 'tfidf', 'bm25', 'hybrid', 'fts')",
            name="ck_search_type",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    query_text: Mapped[str] = mapped_column(String(500), nullable=False)
    search_type: Mapped[str] = mapped_column(String(20), default="bm25", nullable=False)
    result_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    top_results: Mapped[list] = mapped_column(JSONB, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False, index=True
    )


# ---------------------------------------------------------------------------
# 5. Comparison, Duplicate & Inconsistency Detection (2 tables)
# ---------------------------------------------------------------------------


class DocumentComparison(Base):
    __tablename__ = "document_comparisons"
    __table_args__ = (
        CheckConstraint(
            "source_version_id <> target_version_id", name="ck_comparison_distinct_versions"
        ),
        CheckConstraint(
            "cosine_similarity >= 0.0 AND cosine_similarity <= 1.0",
            name="ck_cosine_range",
        ),
        CheckConstraint(
            "jaccard_similarity >= 0.0 AND jaccard_similarity <= 1.0",
            name="ck_jaccard_range",
        ),
        UniqueConstraint("source_version_id", "target_version_id", name="uq_comparison_pair"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_version_id: Mapped[int] = mapped_column(
        ForeignKey("document_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    target_version_id: Mapped[int] = mapped_column(
        ForeignKey("document_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    cosine_similarity: Mapped[float] = mapped_column(Float, nullable=False)
    jaccard_similarity: Mapped[float] = mapped_column(Float, nullable=False)
    is_exact_duplicate: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_near_duplicate: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )


class DocumentInconsistency(Base):
    """Flagged discrepancies always require human review (never auto-treated as contradictions)."""

    __tablename__ = "document_inconsistencies"
    __table_args__ = (
        CheckConstraint(
            "inconsistency_type IN ('Numerical Difference', 'Date Difference', 'Entity Difference', 'Policy Difference', 'Potential Contradiction')",
            name="ck_inconsistency_type",
        ),
        CheckConstraint(
            "review_status IN ('needs_review', 'confirmed', 'rejected')",
            name="ck_inconsistency_review_status",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_version_id: Mapped[int] = mapped_column(
        ForeignKey("document_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    target_version_id: Mapped[int] = mapped_column(
        ForeignKey("document_versions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    inconsistency_type: Mapped[str] = mapped_column(String(40), nullable=False)
    source_statement: Mapped[str] = mapped_column(Text, nullable=False)
    target_statement: Mapped[str] = mapped_column(Text, nullable=False)
    source_value: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    target_value: Mapped[str] = mapped_column(String(120), default="", nullable=False)
    confidence_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    review_status: Mapped[str] = mapped_column(
        String(20), default="needs_review", nullable=False, index=True
    )
    reviewed_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )


# ---------------------------------------------------------------------------
# 6. Governance, Permissions & Audit Logging (2 tables)
# ---------------------------------------------------------------------------


class DocumentPermission(Base):
    __tablename__ = "document_permissions"
    __table_args__ = (
        CheckConstraint(
            "permission_type IN ('READ', 'WRITE', 'DELETE', 'APPROVE', 'MANAGE')",
            name="ck_permission_type",
        ),
        CheckConstraint(
            "(user_id IS NOT NULL) <> (role_id IS NOT NULL)",
            name="ck_permission_user_or_role_xor",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    role_id: Mapped[int | None] = mapped_column(
        ForeignKey("roles.id", ondelete="CASCADE"), nullable=True, index=True
    )
    permission_type: Mapped[str] = mapped_column(String(16), nullable=False)
    granted_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )

    document: Mapped[Document] = relationship(back_populates="permissions")


class AuditLog(Base):
    """Append-only governance log (never store passwords or tokens in details)."""

    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_logs_doc_created", "document_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    document_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"), nullable=True, index=True
    )
    action: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    ip_address: Mapped[str | None] = mapped_column(String(45), nullable=True)
    details: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False, index=True
    )
