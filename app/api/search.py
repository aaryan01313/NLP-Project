"""Information Retrieval search endpoints (Inverted Index, TF-IDF, BM25, Hybrid)."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import get_db
from app.ir.search import execute_search
from app.models import SearchHistory

router = APIRouter(prefix="/api/v1/search", tags=["Search"])


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=50)
    k1: float = Field(1.5, gt=0)
    b: float = Field(0.75, ge=0, le=1)
    alpha: float = Field(0.65, ge=0, le=1)
    beta: float = Field(0.35, ge=0, le=1)
    expand_synonyms: bool = True
    department: str | None = None
    category: str | None = None


@router.post("/keyword")
def api_keyword_search(req: SearchRequest, db: Session = Depends(get_db)):
    return execute_search(
        db=db,
        query=req.query,
        mode="tfidf",
        top_k=req.top_k,
        expand_synonyms=req.expand_synonyms,
        department=req.department,
        category=req.category,
    )


@router.post("/bm25")
def api_bm25_search(req: SearchRequest, db: Session = Depends(get_db)):
    return execute_search(
        db=db,
        query=req.query,
        mode="bm25",
        top_k=req.top_k,
        k1=req.k1,
        b=req.b,
        expand_synonyms=req.expand_synonyms,
        department=req.department,
        category=req.category,
    )


@router.post("/hybrid")
def api_hybrid_search(req: SearchRequest, db: Session = Depends(get_db)):
    return execute_search(
        db=db,
        query=req.query,
        mode="hybrid",
        top_k=req.top_k,
        k1=req.k1,
        b=req.b,
        alpha=req.alpha,
        beta=req.beta,
        expand_synonyms=req.expand_synonyms,
        department=req.department,
        category=req.category,
    )


@router.get("/history")
def api_search_history(limit: int = 20, db: Session = Depends(get_db)):
    rows = db.query(SearchHistory).order_by(SearchHistory.id.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "query": r.query,
            "mode": r.mode,
            "result_count": r.result_count,
            "latency_ms": r.latency_ms,
            "created_at": r.created_at,
        }
        for r in rows
    ]
