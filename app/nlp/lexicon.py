"""Lexicon management combining SQLite-backed custom entries with optional WordNet support."""

from __future__ import annotations

from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.models import LexiconEntry

# Built-in fallback enterprise lexical relations (used even without WordNet data downloaded).
BUILTIN_RELATIONS: dict[str, dict[str, object]] = {
    "employee": {
        "lemma": "employee",
        "part_of_speech": "noun",
        "domain": "hr",
        "definition": "A person employed by an organization for wages or salary.",
        "synonyms": ["staff", "worker", "personnel", "team member"],
        "antonyms": ["employer"],
    },
    "leave": {
        "lemma": "leave",
        "part_of_speech": "noun",
        "domain": "hr",
        "definition": "Authorized time off from work duty.",
        "synonyms": ["vacation", "time off", "absence", "holiday"],
        "antonyms": ["attendance", "duty"],
    },
    "policy": {
        "lemma": "policy",
        "part_of_speech": "noun",
        "domain": "governance",
        "definition": "A formal principle or rule guiding organizational decisions.",
        "synonyms": ["guideline", "rule", "directive", "regulation", "procedure"],
        "antonyms": [],
    },
    "security": {
        "lemma": "security",
        "part_of_speech": "noun",
        "domain": "it",
        "definition": "Measures taken to protect systems, data, and assets from threats.",
        "synonyms": ["protection", "safety", "safeguard", "defense"],
        "antonyms": ["vulnerability", "insecurity"],
    },
    "salary": {
        "lemma": "salary",
        "part_of_speech": "noun",
        "domain": "finance",
        "definition": "Fixed regular payment made by an employer to an employee.",
        "synonyms": ["compensation", "pay", "wage", "remuneration"],
        "antonyms": [],
    },
    "audit": {
        "lemma": "audit",
        "part_of_speech": "noun",
        "domain": "compliance",
        "definition": "Systematic inspection and verification of records or processes.",
        "synonyms": ["inspection", "review", "examination", "assessment"],
        "antonyms": [],
    },
    "contract": {
        "lemma": "contract",
        "part_of_speech": "noun",
        "domain": "legal",
        "definition": "A legally binding agreement between two or more parties.",
        "synonyms": ["agreement", "pact", "deed", "accord"],
        "antonyms": [],
    },
    "budget": {
        "lemma": "budget",
        "part_of_speech": "noun",
        "domain": "finance",
        "definition": "An estimate of income and expenditure for a set period.",
        "synonyms": ["allocation", "financial plan", "estimate", "forecast"],
        "antonyms": [],
    },
}


def seed_default_lexicon(db: Session) -> int:
    """Seed baseline enterprise vocabulary if the lexicon table is empty."""
    existing = db.query(LexiconEntry).count()
    if existing > 0:
        return 0
    added = 0
    for word, meta in BUILTIN_RELATIONS.items():
        entry = LexiconEntry(
            word=word,
            lemma=str(meta["lemma"]),
            part_of_speech=str(meta["part_of_speech"]),
            domain=str(meta["domain"]),
            definition=str(meta["definition"]),
            synonyms=",".join(meta["synonyms"]),  # type: ignore[arg-type]
            antonyms=",".join(meta["antonyms"]),  # type: ignore[arg-type]
            frequency=1,
        )
        db.add(entry)
        added += 1
    db.commit()
    return added


def _wordnet_lookup(word: str) -> dict[str, object] | None:
    """Gracefully fetch WordNet synsets/synonyms/antonyms if corpus is locally available."""
    try:
        from nltk.corpus import wordnet as wn

        synsets = wn.synsets(word)
        if not synsets:
            return None
        synonyms: set[str] = set()
        antonyms: set[str] = set()
        senses: list[dict[str, str]] = []
        for syn in synsets[:5]:
            senses.append({"synset": syn.name(), "pos": syn.pos(), "definition": syn.definition()})
            for lemma in syn.lemmas():
                name = lemma.name().replace("_", " ")
                if name.lower() != word.lower():
                    synonyms.add(name)
                for ant in lemma.antonyms():
                    antonyms.add(ant.name().replace("_", " "))
        return {
            "source": "wordnet",
            "word": word,
            "senses": senses,
            "synonyms": sorted(synonyms)[:15],
            "antonyms": sorted(antonyms)[:10],
        }
    except LookupError:
        return None


def lookup_word(db: Session, word: str) -> dict[str, object]:
    """Look up a word across the custom DB lexicon, built-in fallback, and WordNet."""
    lower = word.strip().lower()
    db_entries = db.query(LexiconEntry).filter(LexiconEntry.word == lower).all()

    custom_results = [
        {
            "id": e.id,
            "word": e.word,
            "lemma": e.lemma,
            "part_of_speech": e.part_of_speech,
            "language": e.language,
            "frequency": e.frequency,
            "domain": e.domain,
            "definition": e.definition,
            "synonyms": [s for s in e.synonyms.split(",") if s.strip()],
            "antonyms": [a for a in e.antonyms.split(",") if a.strip()],
        }
        for e in db_entries
    ]
    wn_data = _wordnet_lookup(lower)
    return {
        "word": lower,
        "custom_entries": custom_results,
        "wordnet": wn_data,
        "found": bool(custom_results or wn_data),
    }


def search_lexicon(db: Session, query: str, domain: str | None = None) -> list[LexiconEntry]:
    """Search custom lexicon entries by substring across word, lemma, definition, and synonyms."""
    q = f"%{query.strip().lower()}%"
    stmt = db.query(LexiconEntry).filter(
        or_(
            LexiconEntry.word.ilike(q),
            LexiconEntry.lemma.ilike(q),
            LexiconEntry.definition.ilike(q),
            LexiconEntry.synonyms.ilike(q),
        )
    )
    if domain:
        stmt = stmt.filter(LexiconEntry.domain == domain.strip().lower())
    return stmt.order_by(LexiconEntry.word).all()


def get_synonyms_for_expansion(word: str, db: Session | None = None) -> list[str]:
    """Return synonyms for query expansion from DB lexicon, built-ins, and WordNet."""
    lower = word.strip().lower()
    syns: set[str] = set()
    if db is not None:
        for e in db.query(LexiconEntry).filter(LexiconEntry.word == lower).all():
            syns.update(s.strip().lower() for s in e.synonyms.split(",") if s.strip())
    if lower in BUILTIN_RELATIONS:
        syns.update(s.lower() for s in BUILTIN_RELATIONS[lower]["synonyms"])  # type: ignore[union-attr]
    wn_data = _wordnet_lookup(lower)
    if wn_data:
        syns.update(s.lower() for s in wn_data["synonyms"])  # type: ignore[union-attr]
    syns.discard(lower)
    return sorted(syns)[:5]
