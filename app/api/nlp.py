"""NLP analysis endpoints covering all syllabus modules."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Document
from app.nlp.automata import BUILTIN_AUTOMATA, run_builtin_automaton
from app.nlp.fst import default_fst
from app.nlp.info_extraction import extract_entities, extract_keywords
from app.nlp.morphology import analyze_text, analyze_word
from app.nlp.morphotactics import analyze_morphotactics, validate_morpheme_sequence
from app.nlp.ngrams import NGramLanguageModel
from app.nlp.orthography import normalize_orthography
from app.nlp.pos_parsing import parse_text, pos_tag_text
from app.nlp.preprocessing import PreprocessConfig, preprocess_text
from app.nlp.semantics import compute_lexical_similarity, get_lexical_relations
from app.nlp.summarization import summarize_text
from app.nlp.tokenization import compare_tokenizers

router = APIRouter(prefix="/api/v1/nlp", tags=["NLP"])


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1)


class PreprocessRequest(TextRequest):
    lowercase: bool = True
    remove_punctuation: bool = True
    remove_stopwords: bool = True
    use_stemming: bool = False
    use_lemmatization: bool = True
    normalize_dialect: str | None = "us"


class OrthographyRequest(TextRequest):
    lowercase: bool = True
    remove_punctuation: bool = True
    target_dialect: str | None = "us"
    protected_terms: list[str] = Field(default_factory=list)
    check_typos: bool = True


class WordRequest(BaseModel):
    word: str = Field(..., min_length=1)


class MorphotacticsSequenceRequest(BaseModel):
    morphemes: list[str] = Field(..., min_length=1)
    roles: list[str] | None = None


class AutomatonRequest(BaseModel):
    automaton: str = Field("document_code", description=f"One of: {sorted(BUILTIN_AUTOMATA)}")
    text: str = Field(..., min_length=1)


class FSTGenerateRequest(BaseModel):
    root: str = Field(..., min_length=1)
    prefix: str = ""
    feature: str = Field("", description="PL, 3SG, PROG, PAST, NESS, MENT, LY")


class NGramRequest(BaseModel):
    text: str | None = None
    context: str | None = None
    top_k: int = Field(10, ge=1, le=50)
    smoothing_alpha: float = Field(1.0, gt=0)


class KeywordRequest(TextRequest):
    method: str = Field("all", description="rake | textrank | tfidf | all")
    top_k: int = Field(10, ge=1, le=50)


class SummarizeRequest(TextRequest):
    num_sentences: int = Field(3, ge=1, le=20)
    method: str = Field("textrank", description="textrank | tfidf")


class SimilarityRequest(BaseModel):
    word_a: str = Field(..., min_length=1)
    word_b: str = Field(..., min_length=1)


@router.post("/tokenize")
def api_tokenize(req: TextRequest):
    return compare_tokenizers(req.text)


@router.post("/preprocess")
def api_preprocess(req: PreprocessRequest):
    cfg = PreprocessConfig(
        lowercase=req.lowercase,
        remove_punctuation=req.remove_punctuation,
        remove_stopwords=req.remove_stopwords,
        use_stemming=req.use_stemming,
        use_lemmatization=req.use_lemmatization,
        normalize_dialect=req.normalize_dialect,
    )
    return preprocess_text(req.text, cfg)


@router.post("/orthography")
def api_orthography(req: OrthographyRequest):
    return normalize_orthography(
        req.text,
        lowercase=req.lowercase,
        remove_punctuation=req.remove_punctuation,
        target_dialect=req.target_dialect,
        protected_terms=set(req.protected_terms),
        check_typos=req.check_typos,
    )


@router.post("/morphology")
def api_morphology(req: TextRequest):
    words = req.text.split()
    if len(words) == 1:
        return analyze_word(words[0])
    return {"count": len(words), "analyses": analyze_text(req.text)}


@router.post("/morphotactics")
def api_morphotactics(req: WordRequest):
    return analyze_morphotactics(req.word)


@router.post("/morphotactics/validate")
def api_morphotactics_validate(req: MorphotacticsSequenceRequest):
    return validate_morpheme_sequence(req.morphemes, roles=req.roles)


@router.post("/automata/test")
def api_automata(req: AutomatonRequest):
    try:
        return run_builtin_automaton(req.automaton, req.text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/fst/analyze")
def api_fst_analyze(req: WordRequest):
    return default_fst.analyze(req.word)


@router.post("/fst/generate")
def api_fst_generate(req: FSTGenerateRequest):
    return default_fst.generate(root=req.root, prefix=req.prefix, feature=req.feature)


@router.post("/ngrams")
def api_ngrams(req: NGramRequest, db: Session = Depends(get_db)):
    if req.text:
        corpus: list[str] = [req.text]
    else:
        docs = db.query(Document).all()
        corpus = [d.original_text for d in docs]
        if not corpus:
            raise HTTPException(status_code=400, detail="Provide 'text' or upload at least one document.")
    lm = NGramLanguageModel(smoothing_alpha=req.smoothing_alpha).fit(corpus)
    response: dict[str, object] = {"stats": lm.stats(top_k=req.top_k)}
    if req.context:
        response["predictions"] = lm.predict_next(req.context, top_k=min(req.top_k, 10))
    return response


@router.post("/pos-tag")
def api_pos_tag(req: TextRequest):
    return pos_tag_text(req.text)


@router.post("/parse")
def api_parse(req: TextRequest):
    return parse_text(req.text)


@router.post("/ner")
def api_ner(req: TextRequest):
    entities = extract_entities(req.text)
    return {"count": len(entities), "entities": entities}


@router.post("/keywords")
def api_keywords(req: KeywordRequest):
    return extract_keywords(req.text, method=req.method, top_k=req.top_k)


@router.post("/summarize")
def api_summarize(req: SummarizeRequest):
    return summarize_text(req.text, num_sentences=req.num_sentences, method=req.method)


@router.get("/semantics/{word}")
def api_semantics(word: str):
    return get_lexical_relations(word)


@router.post("/semantics/similarity")
def api_semantic_similarity(req: SimilarityRequest):
    return compute_lexical_similarity(req.word_a, req.word_b)
