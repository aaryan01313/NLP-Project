# Enterprise Knowledge Intelligence Platform

A clean, modular **FastAPI + SQLite** backend focused on **traditional NLP, classical Machine Learning, and Information Retrieval** — designed to be simple to run locally, easy to explain in a viva/demo, and free of Docker or heavy infrastructure setup.

> **Interactive API Docs:** Start the server and open `http://127.0.0.1:8000/docs` to test every NLP, search, classification, and comparison endpoint live.

---

## Quick Start (No Docker Required)

```powershell
# 1. Create virtual environment & install dependencies (using uv or pip)
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 2. (Optional) Download NLTK WordNet & POS tagger data for richer offline results
#    Note: Every module already has a clean built-in fallback if skipped.
.venv\Scripts\python.exe -c "import nltk; nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger_eng')"

# 3. (Optional) Train & compare all 4 classical ML classifiers
.venv\Scripts\python.exe scripts\train_classifier.py

# 4. Run the FastAPI server
.venv\Scripts\uvicorn.exe app.main:app --reload
```

Run tests and linter:
```powershell
.venv\Scripts\pytest.exe -v
.venv\Scripts\ruff.exe check app tests scripts
```

---

## Project Structure

```text
app/
├── main.py                    # FastAPI app, lifespan DB init, default lexicon seeding
├── config.py                  # Paths & settings (.env supported)
├── database.py                # SQLite + SQLAlchemy engine & session
├── models.py                  # ORM tables (Document, DocumentChunk, LexiconEntry, etc.)
├── api/                       # REST routers (documents, nlp, lexicon, classification, search, comparison)
├── services/
│   └── document_service.py    # PDF (PyMuPDF), DOCX (python-docx), TXT ingestion + page tracking
├── nlp/
│   ├── tokenization.py        # Sentence segmentation + whitespace vs regex vs rule-based comparison
│   ├── orthography.py         # Unicode/case/punct norm, UK/US variants, Levenshtein typo suggestions
│   ├── automata.py            # Explicit DFA & NFA with transition tables & execution trace
│   ├── fst.py                 # Two-way Finite State Transducer (analysis & surface generation)
│   ├── morphology.py          # Prefix/root/suffix decomposition, inflectional/derivational, stemmer, lemmatizer
│   ├── morphotactics.py       # Morpheme ordering rules + FSA validator
│   ├── preprocessing.py       # Configurable pipeline preserving original text + n-gram generation
│   ├── lexicon.py             # SQLite custom lexicon + WordNet lookup + synonym expansion
│   ├── ngrams.py              # Unigram/Bigram/Trigram LM, Laplace smoothing, next-word prediction, perplexity
│   ├── pos_parsing.py         # POS tagging (NLTK / rule fallback), noun-phrase chunking, SVO triples
│   ├── semantics.py           # WordNet synsets/synonyms/antonyms/hypernyms & Wu-Palmer lexical similarity
│   ├── info_extraction.py     # Regex/rule NER with char offsets + RAKE, TextRank, TF-IDF keywords
│   └── summarization.py       # Extractive summarization (TextRank & TF-IDF sentence scoring)
├── ml/
│   ├── sample_data.py         # 84-document, 7-category enterprise corpus
│   └── classifier.py          # NB, Logistic Regression, LinearSVC, Random Forest + joblib persistence
└── ir/
    ├── search.py              # Inverted Index, TF-IDF cosine, BM25 (k1, b), synonym expansion, hybrid ranking
    └── comparison.py          # SHA-256 exact dupes, TF-IDF/Jaccard near-dupes, diff, inconsistency checker
scripts/
└── train_classifier.py        # Reproducible training & evaluation CLI
tests/                         # 17 unit & FastAPI integration tests
```

---

## Core Modules & API Endpoints

| Module | Algorithm / Approach | Endpoint(s) |
| --- | --- | --- |
| **Health** | Liveness / readiness | `GET /health`, `GET /ready` |
| **Documents** | PyMuPDF, `python-docx`, TXT; SHA-256; page-level chunks; auto entity extraction | `POST /api/v1/documents/upload`, `GET /api/v1/documents`, `GET/DELETE /api/v1/documents/{id}` |
| **Tokenization** | Abbreviation-aware sentence split; whitespace vs regex vs rule-based (contractions, numbers, URLs) | `POST /api/v1/nlp/tokenize` |
| **Preprocessing** | Configurable normalization, stop-words, stemming vs lemmatization, preserves original text | `POST /api/v1/nlp/preprocess` |
| **Orthography** | NFKC Unicode, UK↔US spelling map (with protected terms), DP Levenshtein edit distance | `POST /api/v1/nlp/orthography` |
| **Morphology** | Affix lexicon + orthographic restoration (e.g., `unhappiness → un + happy + ness`), inflectional lemmatizer vs Porter-style stemmer | `POST /api/v1/nlp/morphology` |
| **Morphotactics** | Rule-based ordering grammar validated via explicit slot FSA (`[PREFIX]? + ROOT + [DERIV]* + [INFL]?`) | `POST /api/v1/nlp/morphotactics`, `POST /api/v1/nlp/morphotactics/validate` |
| **FSA (DFA / NFA)** | Transition tables, epsilon closure, step-by-step state trace (`identifier`, `document_code`, `ends_with_ing`) | `POST /api/v1/nlp/automata/test` |
| **FST** | Two-way morphological transducer (surface ↔ lexical) with spelling rules (`y→ies`, consonant doubling) | `POST /api/v1/nlp/fst/analyze`, `POST /api/v1/nlp/fst/generate` |
| **Lexicon** | SQLite custom enterprise dictionary + optional WordNet senses/synonyms/antonyms | `GET /api/v1/lexicon/search`, `POST /api/v1/lexicon`, `GET /api/v1/lexicon/{word}` |
| **N-gram LM** | Unigram/Bigram/Trigram counts, Laplace smoothing, backoff next-word prediction, perplexity | `POST /api/v1/nlp/ngrams` |
| **POS & Parsing** | Penn Treebank POS tags (NLTK or rule fallback), NP chunking, SVO triple extraction | `POST /api/v1/nlp/pos-tag`, `POST /api/v1/nlp/parse` |
| **Lexical Semantics** | WordNet Wu-Palmer / path taxonomy similarity (distinct from contextual embeddings) | `GET /api/v1/nlp/semantics/{word}`, `POST /api/v1/nlp/semantics/similarity` |
| **IE & Keywords** | Regex/rule NER (`DATE`, `MONEY`, `EMAIL`, `ORG`, `PERSON`, `GPE`, `DOC_ID`, `DURATION`) + RAKE, TextRank, TF-IDF | `POST /api/v1/nlp/ner`, `POST /api/v1/nlp/keywords` |
| **Summarization** | Extractive TextRank (PageRank over sentence cosine graph) & TF-IDF scoring | `POST /api/v1/nlp/summarize` |
| **ML Classification** | BoW / TF-IDF (1–3 grams) with Multinomial NB, Logistic Regression, LinearSVC, Random Forest | `POST /api/v1/classification/train`, `POST /api/v1/classification/predict`, `GET /api/v1/classification/metrics` |
| **IR Search** | Explicit Inverted Index, TF-IDF cosine, BM25 (`k1`, `b`), normalized hybrid, lexicon synonym expansion | `POST /api/v1/search/keyword`, `POST /api/v1/search/bm25`, `POST /api/v1/search/hybrid`, `GET /api/v1/search/history` |
| **Similarity & Inconsistency** | SHA-256 exact match, TF-IDF cosine + Jaccard near-dupes, line diff, numeric policy discrepancy flagging (`needs_review`) | `POST /api/v1/documents/compare`, `POST /api/v1/documents/duplicates`, `POST /api/v1/documents/inconsistencies` |

---

## Classifier Benchmark (Measured)

Trained via `python scripts/train_classifier.py` on the built-in 84-document, 7-category dataset (stratified split: 63 train / 21 test, TF-IDF `ngram_range=(1, 2)`):

| Algorithm | Accuracy | Macro Precision | Macro Recall | Macro F1 | Probabilities? |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Multinomial Naive Bayes** | **0.6190** | **0.7500** | **0.6190** | **0.6200** | Yes |
| Logistic Regression | 0.5714 | 0.7071 | 0.5714 | 0.5786 | Yes |
| Linear SVM (`LinearSVC`) | 0.5714 | 0.7119 | 0.5714 | 0.5717 | No (decision scores) |
| Random Forest | 0.2381 | 0.2395 | 0.2381 | 0.1714 | Yes |

> **Why Naive Bayes outperforms Random Forest here:** With only 9 training snippets per class across a high-dimensional sparse TF-IDF n-gram space, generative/linear models generalize much better than axis-aligned decision trees. `LinearSVC` returns raw uncalibrated hyperplane margins labeled `uncalibrated_decision_score` instead of fake probabilities.
>
> **Note:** Expand `app/ml/sample_data.py` or pass your own labeled dataset to `train_and_evaluate_all()` for higher accuracy in larger evaluations.

---

## Limitations & Scope Notes

- **Language & Rules:** Morphology, morphotactics, FST, and POS fallbacks are rule-based educational subsets focused on English (`[PREFIX]? + ROOT + [DERIV]* + [INFL]?`).
- **Inconsistency Detection:** Flags numeric/monetary/duration discrepancies across sentences sharing topic terms with `status: "needs_review"` — always verify with a human rather than treating flagged items as confirmed contradictions.
- **Database:** SQLite (`data/app.db`) is used by default for zero-setup college demos; swap `DATABASE_URL` in `.env` to point at PostgreSQL if needed later.
