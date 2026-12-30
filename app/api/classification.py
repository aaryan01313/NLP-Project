"""Classical ML document classification endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import get_db
from app.ml.classifier import get_latest_metrics, predict_category, train_and_evaluate_all

router = APIRouter(prefix="/api/v1/classification", tags=["Classification"])


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=3)


class TrainRequest(BaseModel):
    vectorizer: str = Field("tfidf", description="tfidf | bow")
    ngram_min: int = Field(1, ge=1, le=3)
    ngram_max: int = Field(2, ge=1, le=3)


@router.post("/train")
def api_train(req: TrainRequest, db: Session = Depends(get_db)):
    ngram_range = (req.ngram_min, max(req.ngram_min, req.ngram_max))
    return train_and_evaluate_all(db=db, vectorizer_type=req.vectorizer, ngram_range=ngram_range)


@router.post("/predict")
def api_predict(req: ClassifyRequest, db: Session = Depends(get_db)):
    return predict_category(req.text, db=db)


@router.get("/metrics")
def api_metrics(db: Session = Depends(get_db)):
    return get_latest_metrics(db=db)
