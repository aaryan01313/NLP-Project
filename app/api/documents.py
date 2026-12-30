"""Document ingestion & CRUD endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Document
from app.services.document_service import ingest_upload

router = APIRouter(prefix="/api/v1/documents", tags=["Documents"])


@router.post("/upload", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    title: str | None = Form(None),
    department: str = Form("General"),
    category: str | None = Form(None),
    version: str = Form("1.0"),
    status: str = Form("Active"),
    db: Session = Depends(get_db),
):
    doc = await ingest_upload(
        db=db,
        upload=file,
        title=title,
        department=department,
        category=category,
        version=version,
        status=status,
    )
    return {
        "id": doc.id,
        "title": doc.title,
        "filename": doc.filename,
        "file_type": doc.file_type,
        "sha256_hash": doc.sha256_hash,
        "page_count": doc.page_count,
        "word_count": doc.word_count,
        "department": doc.department,
        "category": doc.category,
        "version": doc.version,
        "status": doc.status,
        "entity_count": len(doc.entities),
        "chunk_count": len(doc.chunks),
        "created_at": doc.created_at,
    }


@router.get("")
def list_documents(
    department: str | None = Query(None),
    category: str | None = Query(None),
    status: str | None = Query(None),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    stmt = db.query(Document)
    if department:
        stmt = stmt.filter(Document.department == department)
    if category:
        stmt = stmt.filter(Document.category == category)
    if status:
        stmt = stmt.filter(Document.status == status)
    total = stmt.count()
    docs = stmt.order_by(Document.id.desc()).offset(offset).limit(limit).all()
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [
            {
                "id": d.id,
                "title": d.title,
                "filename": d.filename,
                "file_type": d.file_type,
                "page_count": d.page_count,
                "word_count": d.word_count,
                "department": d.department,
                "category": d.category,
                "version": d.version,
                "status": d.status,
                "sha256_hash": d.sha256_hash,
                "created_at": d.created_at,
            }
            for d in docs
        ],
    }


@router.get("/{document_id}")
def get_document(document_id: int, db: Session = Depends(get_db)):
    doc = db.get(Document, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {
        "id": doc.id,
        "title": doc.title,
        "filename": doc.filename,
        "file_type": doc.file_type,
        "sha256_hash": doc.sha256_hash,
        "file_size_bytes": doc.file_size_bytes,
        "page_count": doc.page_count,
        "word_count": doc.word_count,
        "department": doc.department,
        "category": doc.category,
        "version": doc.version,
        "status": doc.status,
        "original_text": doc.original_text,
        "processed_text": doc.processed_text,
        "chunks": [
            {"chunk_index": c.chunk_index, "page_number": c.page_number, "text": c.text}
            for c in doc.chunks
        ],
        "entities": [
            {
                "text": e.text,
                "label": e.label,
                "source": e.source,
                "page_number": e.page_number,
                "start_char": e.start_char,
                "end_char": e.end_char,
            }
            for e in doc.entities
        ],
        "created_at": doc.created_at,
        "updated_at": doc.updated_at,
    }


@router.delete("/{document_id}")
def delete_document(document_id: int, db: Session = Depends(get_db)):
    doc = db.get(Document, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    stored = Path(doc.storage_path)
    db.delete(doc)
    db.commit()
    if stored.exists():
        stored.unlink(missing_ok=True)
    return {"deleted": True, "id": document_id}
