"""Simple repository functions for PostgreSQL CRUD, FTS, permissions, and audit logs.

Keep SQL/ORM queries here instead of directly inside FastAPI route handlers.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from database.models import (
    AuditLog,
    Department,
    Document,
    DocumentCategory,
    DocumentChunk,
    DocumentInconsistency,
    DocumentPermission,
    DocumentVersion,
    LexicalRelation,
    LexiconEntry,
    Role,
    User,
    UserRole,
)


def _utcnow() -> datetime:
    return datetime.now(UTC)


# ---------------------------------------------------------------------------
# Users & Roles
# ---------------------------------------------------------------------------


def create_user(
    db: Session,
    full_name: str,
    email: str,
    password_hash: str,
    department_id: int | None = None,
    role_names: list[str] | None = None,
) -> User:
    user = User(
        full_name=full_name.strip(),
        email=email.strip().lower(),
        password_hash=password_hash,
        department_id=department_id,
    )
    db.add(user)
    db.flush()

    for rname in role_names or []:
        role = db.scalar(select(Role).where(Role.name == rname))
        if role:
            db.add(UserRole(user_id=user.id, role_id=role.id))

    db.commit()
    db.refresh(user)
    return user


def get_user_by_email(db: Session, email: str) -> User | None:
    stmt = (
        select(User)
        .options(selectinload(User.user_roles).selectinload(UserRole.role))
        .where(User.email == email.strip().lower())
    )
    return db.scalar(stmt)


# ---------------------------------------------------------------------------
# Documents & Versions
# ---------------------------------------------------------------------------


def find_exact_duplicate_by_hash(db: Session, file_hash: str) -> Document | None:
    """Detect exact duplicate file content using SHA-256 (do not silently overwrite)."""
    stmt = select(Document).where(
        Document.file_hash == file_hash,
        Document.deleted_at.is_(None),
    )
    return db.scalar(stmt)


def create_document_with_first_version(
    db: Session,
    *,
    title: str,
    original_filename: str,
    stored_filename: str,
    file_path: str,
    file_type: str,
    file_size: int,
    file_hash: str,
    extracted_text: str,
    chunks: list[tuple[int, str]],
    uploaded_by: uuid.UUID | None = None,
    department_id: int | None = None,
    category_id: int | None = None,
    status: str = "Draft",
) -> tuple[Document, DocumentVersion]:
    """Create a Document, version 1, and its page/chunk rows inside one transaction."""
    doc = Document(
        title=title.strip(),
        original_filename=original_filename,
        stored_filename=stored_filename,
        file_path=file_path,
        file_type=file_type,
        file_size=file_size,
        file_hash=file_hash,
        uploaded_by=uploaded_by,
        department_id=department_id,
        category_id=category_id,
        status=status,
    )
    db.add(doc)
    db.flush()

    version = DocumentVersion(
        document_id=doc.id,
        version_number=1,
        file_path=file_path,
        file_hash=file_hash,
        extracted_text=extracted_text,
        uploaded_by=uploaded_by,
        change_description="Initial upload",
        status=status,
    )
    db.add(version)
    db.flush()

    for idx, (page_num, text) in enumerate(chunks):
        db.add(
            DocumentChunk(
                document_version_id=version.id,
                page_number=page_num,
                chunk_index=idx,
                chunk_text=text,
                token_count=len(text.split()),
            )
        )

    doc.current_version_id = version.id
    db.commit()
    db.refresh(doc)
    db.refresh(version)
    return doc, version


def add_document_version(
    db: Session,
    *,
    document: Document,
    file_path: str,
    file_hash: str,
    extracted_text: str,
    chunks: list[tuple[int, str]],
    uploaded_by: uuid.UUID | None = None,
    change_description: str = "",
    set_as_current: bool = True,
) -> DocumentVersion:
    """Append a new immutable version without overwriting history."""
    max_num = (
        db.scalar(
            select(func.coalesce(func.max(DocumentVersion.version_number), 0)).where(
                DocumentVersion.document_id == document.id
            )
        )
        or 0
    )
    version = DocumentVersion(
        document_id=document.id,
        version_number=int(max_num) + 1,
        file_path=file_path,
        file_hash=file_hash,
        extracted_text=extracted_text,
        uploaded_by=uploaded_by,
        change_description=change_description,
        status="Draft",
    )
    db.add(version)
    db.flush()

    for idx, (page_num, text) in enumerate(chunks):
        db.add(
            DocumentChunk(
                document_version_id=version.id,
                page_number=page_num,
                chunk_index=idx,
                chunk_text=text,
                token_count=len(text.split()),
            )
        )

    if set_as_current:
        # Safe check guaranteeing the version belongs to this document.
        if version.document_id != document.id:
            raise ValueError("Version does not belong to the target document.")
        document.current_version_id = version.id
        document.file_hash = file_hash
        document.file_path = file_path

    db.commit()
    db.refresh(version)
    return version


def list_documents(
    db: Session,
    *,
    department_name: str | None = None,
    category_name: str | None = None,
    status: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> list[Document]:
    stmt = select(Document).where(Document.deleted_at.is_(None))
    if department_name:
        stmt = stmt.join(Department).where(Department.name == department_name)
    if category_name:
        stmt = stmt.join(DocumentCategory).where(DocumentCategory.name == category_name)
    if status:
        stmt = stmt.where(Document.status == status)
    stmt = stmt.order_by(Document.created_at.desc()).offset(offset).limit(limit)
    return list(db.scalars(stmt).all())


# ---------------------------------------------------------------------------
# PostgreSQL Full-Text Search (uses GIN index on document_chunks.search_vector)
# ---------------------------------------------------------------------------


def full_text_search_chunks(
    db: Session,
    query_text: str,
    *,
    department_id: int | None = None,
    category_id: int | None = None,
    limit: int = 10,
) -> list[dict[str, object]]:
    """Rank matching chunks using PostgreSQL ts_rank and plainto_tsquery."""
    ts_query = func.plainto_tsquery("english", query_text)
    rank = func.ts_rank(DocumentChunk.search_vector, ts_query).label("rank")

    stmt = (
        select(
            Document.id.label("document_id"),
            Document.title,
            DocumentVersion.version_number,
            DocumentChunk.id.label("chunk_id"),
            DocumentChunk.page_number,
            DocumentChunk.chunk_text,
            rank,
        )
        .join(DocumentVersion, DocumentChunk.document_version_id == DocumentVersion.id)
        .join(Document, Document.current_version_id == DocumentVersion.id)
        .where(
            Document.deleted_at.is_(None),
            DocumentChunk.search_vector.op("@@")(ts_query),
        )
    )
    if department_id is not None:
        stmt = stmt.where(Document.department_id == department_id)
    if category_id is not None:
        stmt = stmt.where(Document.category_id == category_id)

    stmt = stmt.order_by(rank.desc()).limit(limit)
    rows = db.execute(stmt).all()
    return [
        {
            "document_id": str(r.document_id),
            "title": r.title,
            "version_number": r.version_number,
            "chunk_id": r.chunk_id,
            "page_number": r.page_number,
            "snippet": r.chunk_text[:280],
            "score": round(float(r.rank), 4),
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Lexicon & Relations
# ---------------------------------------------------------------------------


def lookup_lexicon_with_relations(db: Session, word: str) -> dict[str, object]:
    lower = word.strip().lower()
    entries = list(
        db.scalars(select(LexiconEntry).where(LexiconEntry.word == lower)).all()
    )
    results = []
    for entry in entries:
        rel_stmt = (
            select(LexicalRelation.relation_type, LexiconEntry.word)
            .join(LexiconEntry, LexicalRelation.target_entry_id == LexiconEntry.id)
            .where(LexicalRelation.source_entry_id == entry.id)
        )
        relations: dict[str, list[str]] = {}
        for rel_type, target_word in db.execute(rel_stmt).all():
            relations.setdefault(rel_type, []).append(target_word)
        results.append(
            {
                "id": entry.id,
                "word": entry.word,
                "lemma": entry.lemma,
                "part_of_speech": entry.part_of_speech,
                "domain": entry.domain,
                "definition": entry.definition,
                "relations": relations,
            }
        )
    return {"word": lower, "found": bool(results), "entries": results}


# ---------------------------------------------------------------------------
# Inconsistency Review, Permissions & Audit Logs
# ---------------------------------------------------------------------------


def review_inconsistency(
    db: Session,
    inconsistency_id: int,
    reviewer_id: uuid.UUID,
    decision: str,
) -> DocumentInconsistency:
    if decision not in {"confirmed", "rejected"}:
        raise ValueError("Decision must be 'confirmed' or 'rejected'.")
    item = db.get(DocumentInconsistency, inconsistency_id)
    if not item:
        raise LookupError("Inconsistency record not found.")
    item.review_status = decision
    item.reviewed_by = reviewer_id
    item.reviewed_at = _utcnow()
    db.commit()
    db.refresh(item)
    return item


def user_has_permission(
    db: Session,
    user_id: uuid.UUID,
    document_id: uuid.UUID,
    permission_type: str,
) -> bool:
    """Check direct user permission or role-based permission on a document."""
    role_ids = list(
        db.scalars(select(UserRole.role_id).where(UserRole.user_id == user_id)).all()
    )
    now = _utcnow()
    conditions = [DocumentPermission.user_id == user_id]
    if role_ids:
        conditions.append(DocumentPermission.role_id.in_(role_ids))
    stmt = select(DocumentPermission.id).where(
        DocumentPermission.document_id == document_id,
        DocumentPermission.permission_type == permission_type,
        or_(
            DocumentPermission.expires_at.is_(None),
            DocumentPermission.expires_at > now,
        ),
        or_(*conditions),
    )
    return db.scalar(stmt) is not None


def log_audit_event(
    db: Session,
    *,
    action: str,
    resource_type: str,
    user_id: uuid.UUID | None = None,
    document_id: uuid.UUID | None = None,
    resource_id: str | None = None,
    ip_address: str | None = None,
    details: dict | None = None,
) -> AuditLog:
    """Record a safe governance audit event (strip sensitive keys automatically)."""
    blocked = {"password", "password_hash", "token", "secret", "authorization"}
    safe_details = {
        k: v for k, v in (details or {}).items() if k.lower() not in blocked
    }
    entry = AuditLog(
        user_id=user_id,
        document_id=document_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        ip_address=ip_address,
        details=safe_details,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry
