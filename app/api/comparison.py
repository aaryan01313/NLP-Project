"""Document similarity, duplicate detection, and policy inconsistency endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import get_db
from app.ir.comparison import (
    compare_db_documents,
    compare_two_texts,
    detect_inconsistencies,
    find_duplicates,
)
from app.models import Document

router = APIRouter(prefix="/api/v1/documents", tags=["Comparison"])


class CompareRequest(BaseModel):
    document_a_id: int | None = None
    document_b_id: int | None = None
    text_a: str | None = None
    text_b: str | None = None


class DuplicatesRequest(BaseModel):
    threshold: float = Field(0.75, ge=0.1, le=1.0)


class InconsistencyRequest(BaseModel):
    min_topic_overlap: float = Field(0.4, ge=0.1, le=1.0)


@router.post("/compare")
def api_compare(req: CompareRequest, db: Session = Depends(get_db)):
    if req.document_a_id is not None and req.document_b_id is not None:
        try:
            return compare_db_documents(db, req.document_a_id, req.document_b_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    if req.text_a and req.text_b:
        result = compare_two_texts(req.text_a, req.text_b)
        result["potential_inconsistencies"] = detect_inconsistencies(
            [
                {"id": "A", "title": "Text A", "version": "1.0", "text": req.text_a},
                {"id": "B", "title": "Text B", "version": "1.0", "text": req.text_b},
            ]
        )
        return result
    raise HTTPException(
        status_code=400,
        detail="Provide either (document_a_id, document_b_id) or (text_a, text_b).",
    )


@router.post("/duplicates")
def api_duplicates(req: DuplicatesRequest, db: Session = Depends(get_db)):
    return find_duplicates(db, threshold=req.threshold)


@router.post("/inconsistencies")
def api_inconsistencies(req: InconsistencyRequest, db: Session = Depends(get_db)):
    docs = db.query(Document).order_by(Document.id).all()
    payload = [
        {"id": d.id, "title": d.title, "version": d.version, "text": d.original_text}
        for d in docs
    ]
    findings = detect_inconsistencies(payload, min_topic_overlap=req.min_topic_overlap)
    return {"total_documents": len(docs), "finding_count": len(findings), "findings": findings}
