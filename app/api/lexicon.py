"""Database-backed Lexicon CRUD & lookup endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import LexiconEntry
from app.nlp.lexicon import lookup_word, search_lexicon

router = APIRouter(prefix="/api/v1/lexicon", tags=["Lexicon"])


class LexiconCreate(BaseModel):
    word: str = Field(..., min_length=1)
    lemma: str | None = None
    part_of_speech: str = "noun"
    language: str = "en"
    domain: str = "general"
    definition: str = ""
    synonyms: list[str] = Field(default_factory=list)
    antonyms: list[str] = Field(default_factory=list)
    frequency: int = Field(1, ge=1)


@router.get("/search")
def api_search_lexicon(
    q: str = Query(..., min_length=1),
    domain: str | None = Query(None),
    db: Session = Depends(get_db),
):
    rows = search_lexicon(db, query=q, domain=domain)
    return {
        "query": q,
        "count": len(rows),
        "items": [
            {
                "id": r.id,
                "word": r.word,
                "lemma": r.lemma,
                "part_of_speech": r.part_of_speech,
                "domain": r.domain,
                "definition": r.definition,
                "synonyms": [s for s in r.synonyms.split(",") if s.strip()],
                "antonyms": [a for a in r.antonyms.split(",") if a.strip()],
                "frequency": r.frequency,
            }
            for r in rows
        ],
    }


@router.post("", status_code=201)
def api_add_lexicon_entry(payload: LexiconCreate, db: Session = Depends(get_db)):
    word = payload.word.strip().lower()
    entry = LexiconEntry(
        word=word,
        lemma=(payload.lemma or word).strip().lower(),
        part_of_speech=payload.part_of_speech.strip().lower(),
        language=payload.language.strip().lower(),
        domain=payload.domain.strip().lower(),
        definition=payload.definition.strip(),
        synonyms=",".join(s.strip().lower() for s in payload.synonyms if s.strip()),
        antonyms=",".join(a.strip().lower() for a in payload.antonyms if a.strip()),
        frequency=payload.frequency,
    )
    db.add(entry)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="Lexicon entry already exists for this word/POS/domain.") from exc
    db.refresh(entry)
    return {
        "id": entry.id,
        "word": entry.word,
        "lemma": entry.lemma,
        "part_of_speech": entry.part_of_speech,
        "domain": entry.domain,
        "definition": entry.definition,
        "synonyms": [s for s in entry.synonyms.split(",") if s.strip()],
        "antonyms": [a for a in entry.antonyms.split(",") if a.strip()],
    }


@router.get("/{word}")
def api_get_word(word: str, db: Session = Depends(get_db)):
    return lookup_word(db, word)
