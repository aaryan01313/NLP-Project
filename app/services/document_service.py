"""Document ingestion service supporting PDF, DOCX, and TXT with page tracking.

Preserves both original extracted text and preprocessed text, validates file types
and sizes, detects empty or corrupted documents, computes SHA-256 hashes, stores
page-level chunks, and persists extracted entities.
"""

from __future__ import annotations

import hashlib
import uuid
from io import BytesIO
from pathlib import Path

from fastapi import HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.config import settings
from app.models import Document, DocumentChunk, ExtractedEntity
from app.nlp.info_extraction import extract_entities
from app.nlp.preprocessing import PreprocessConfig, preprocess_text

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_pages_from_bytes(data: bytes, extension: str) -> list[tuple[int, str]]:
    """Extract list of (page_number, text) tuples from PDF, DOCX, or TXT bytes."""
    ext = extension.lower()
    if ext == ".txt":
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("latin-1", errors="replace")
        if not text.strip():
            raise HTTPException(status_code=400, detail="Uploaded TXT document is empty.")
        # Split long TXT files on form-feed if present; otherwise keep as page 1.
        pages = [(i + 1, part.strip()) for i, part in enumerate(text.split("\f")) if part.strip()]
        return pages or [(1, text.strip())]

    if ext == ".pdf":
        import pymupdf

        try:
            pdf = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Corrupted or unreadable PDF: {exc}") from exc
        try:
            pages = []
            for idx, page in enumerate(pdf, start=1):
                page_text = page.get_text("text").strip()
                if page_text:
                    pages.append((idx, page_text))
        finally:
            pdf.close()
        if not pages:
            raise HTTPException(status_code=400, detail="PDF contains no extractable text.")
        return pages

    if ext == ".docx":
        from docx import Document as DocxDocument

        try:
            doc = DocxDocument(BytesIO(data))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Corrupted or unreadable DOCX: {exc}") from exc
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)
        if not paragraphs:
            raise HTTPException(status_code=400, detail="DOCX document contains no extractable text.")
        # Group paragraphs into pseudo-pages (~25 paragraphs per page).
        pages = []
        page_size = 25
        for i in range(0, len(paragraphs), page_size):
            page_num = (i // page_size) + 1
            pages.append((page_num, "\n".join(paragraphs[i : i + page_size])))
        return pages

    raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'. Allowed: PDF, DOCX, TXT.")


def save_uploaded_file(data: bytes, extension: str) -> Path:
    """Save original uploaded file under a safe UUID filename."""
    settings.ensure_directories()
    stored_name = f"{uuid.uuid4().hex}{extension.lower()}"
    target = settings.upload_dir / stored_name
    target.write_bytes(data)
    return target


def ingest_bytes(
    db: Session,
    data: bytes,
    filename: str,
    title: str | None = None,
    department: str = "General",
    category: str | None = None,
    version: str = "1.0",
    status: str = "Active",
) -> Document:
    """Core ingestion pipeline callable from both API upload and tests/scripts."""
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_mb} MB.",
        )

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}.",
        )

    pages = extract_pages_from_bytes(data, ext)
    original_text = "\n\n".join(text for _, text in pages)
    prep = preprocess_text(original_text, PreprocessConfig())
    processed_text = str(prep["processed_text"])
    word_count = len(original_text.split())

    sha256_hash = compute_sha256(data)
    storage_path = save_uploaded_file(data, ext)

    doc = Document(
        title=(title or Path(filename).stem).strip(),
        filename=Path(filename).name,
        file_type=ext.lstrip("."),
        storage_path=str(storage_path),
        sha256_hash=sha256_hash,
        file_size_bytes=len(data),
        page_count=len(pages),
        department=department,
        category=category,
        version=version,
        status=status,
        original_text=original_text,
        processed_text=processed_text,
        word_count=word_count,
    )
    db.add(doc)
    db.flush()

    for idx, (page_num, page_text) in enumerate(pages):
        page_prep = preprocess_text(page_text, PreprocessConfig())
        db.add(
            DocumentChunk(
                document_id=doc.id,
                chunk_index=idx,
                page_number=page_num,
                text=page_text,
                processed_text=str(page_prep["processed_text"]),
            )
        )
        for ent in extract_entities(page_text, page_number=page_num):
            db.add(
                ExtractedEntity(
                    document_id=doc.id,
                    text=str(ent["text"]),
                    label=str(ent["label"]),
                    source=str(ent["source"]),
                    page_number=page_num,
                    start_char=int(ent["start_char"]),  # type: ignore[arg-type]
                    end_char=int(ent["end_char"]),  # type: ignore[arg-type]
                )
            )

    db.commit()
    db.refresh(doc)
    return doc


async def ingest_upload(
    db: Session,
    upload: UploadFile,
    title: str | None = None,
    department: str = "General",
    category: str | None = None,
    version: str = "1.0",
    status: str = "Active",
) -> Document:
    data = await upload.read()
    return ingest_bytes(
        db=db,
        data=data,
        filename=upload.filename or "document.txt",
        title=title,
        department=department,
        category=category,
        version=version,
        status=status,
    )
