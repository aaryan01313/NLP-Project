"""FastAPI entrypoint for the Enterprise Knowledge Intelligence Platform."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import classification, comparison, documents, lexicon, nlp, search
from app.config import settings
from app.database import SessionLocal, init_db
from app.nlp.lexicon import seed_default_lexicon


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.ensure_directories()
    init_db()
    with SessionLocal() as db:
        seed_default_lexicon(db)
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Academic NLP backend demonstrating traditional NLP (lexicon, morphology, "
        "morphotactics, orthography, FSA, FST, tokenization, n-grams, POS, parsing, "
        "lexical semantics, IE, summarization), classical ML classification, custom "
        "Information Retrieval (Inverted Index, TF-IDF, BM25, Hybrid), similarity, "
        "and rule-based policy inconsistency detection."
    ),
    lifespan=lifespan,
)

app.include_router(documents.router)
app.include_router(nlp.router)
app.include_router(lexicon.router)
app.include_router(classification.router)
app.include_router(search.router)
app.include_router(comparison.router)


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok", "app": settings.app_name, "version": settings.app_version}


@app.get("/ready", tags=["Health"])
def ready():
    return {"status": "ready"}
