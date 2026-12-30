# PostgreSQL Database Layer (Simplified College-Project Edition)

A clean, normalized (**3NF**), local **PostgreSQL** database layer for the **Enterprise Knowledge Intelligence & Governance Platform** — simplified from the 35+ table master spec down to **19 easy-to-understand tables** that cover every syllabus topic and viva requirement without enterprise bloat.

> **Important:** Your existing working FastAPI + SQLite demo in `app/` was **not modified or overwritten**. All PostgreSQL code lives cleanly in `database/`.

---

## Why 19 Tables Instead of 35+?

| Master Prompt Section | Simplified Design | How It Was Simplified |
| --- | --- | --- |
| Users, Roles, Departments | `departments`, `roles`, `users`, `user_roles` (4) | Kept intact — classic 3NF + M:N junction table |
| Documents, Versions, Pages, Chunks, Approvals | `document_categories`, `documents`, `document_versions`, `document_chunks` (4) | Merged `page_number` into `document_chunks` and approval fields into `document_versions` |
| Lexicon & Sources | `lexicon_entries`, `lexical_relations` (2) | Replaced comma-separated synonyms with proper 3NF `lexical_relations`; stored `source` as a column |
| Morphology, Morphotactics, Orthography | `morphological_results` (1) | Combined analysis, morphotactics check, and spelling suggestion into one readable table |
| Tokens, POS, N-grams | Computed dynamically in `app/nlp/` | Avoided storing millions of redundant token/n-gram rows in PostgreSQL |
| NER | `extracted_entities` (1) | Kept with `document_version_id`, `chunk_id`, offsets, and confidence |
| ML Classification | `classification_models`, `document_classifications` (2) | Merged evaluation metrics (`accuracy`, `precision`, `recall`, `f1`, `metrics` JSONB) into `classification_models` |
| IR Search | `search_logs` + PostgreSQL `tsvector` GIN index (1) | Uses PostgreSQL native FTS (`search_vector`) + existing in-memory BM25/TF-IDF; logs queries with lightweight `top_results` JSONB |
| Duplicates & Inconsistencies | `document_comparisons`, `document_inconsistencies` (2) | Kept human review workflow (`needs_review` → `confirmed` / `rejected`) |
| Permissions & Audit | `document_permissions`, `audit_logs` (2) | Kept XOR (`user_id` vs `role_id`) RBAC permissions and append-only audit trail |

---

## ER Diagram (19 Tables)

```mermaid
erDiagram
    departments ||--o{ users : contains
    departments ||--o{ documents : owns
    users ||--o{ user_roles : assigned
    roles ||--o{ user_roles : grants

    document_categories ||--o{ documents : classifies
    users ||--o{ documents : uploads
    documents ||--o{ document_versions : tracks
    document_versions ||--o{ document_chunks : splits_into

    document_versions ||--o{ morphological_results : analyzed_in
    document_versions ||--o{ extracted_entities : contains
    document_chunks ||--o{ morphological_results : contextualizes
    document_chunks ||--o{ extracted_entities : locates

    lexicon_entries ||--o{ lexical_relations : source
    lexicon_entries ||--o{ lexical_relations : target

    classification_models ||--o{ document_classifications : predicts
    document_versions ||--o{ document_classifications : classified_as
    document_categories ||--o{ document_classifications : predicted_category

    users ||--o{ search_logs : executes

    document_versions ||--o{ document_comparisons : source
    document_versions ||--o{ document_comparisons : target
    document_versions ||--o{ document_inconsistencies : source
    document_versions ||--o{ document_inconsistencies : target
    users ||--o{ document_inconsistencies : reviews

    documents ||--o{ document_permissions : restricts
    users ||--o{ document_permissions : granted_to
    roles ||--o{ document_permissions : granted_to_role

    users ||--o{ audit_logs : performs
    documents ||--o{ audit_logs : audited_for
```

---

## Normalization Summary

- **1NF (Atomic values):** Removed comma-separated `synonyms`/`antonyms` strings from the old SQLite `lexicon_entries` table and moved them into `lexical_relations`.
- **2NF (No partial dependencies):** Every junction table (`user_roles`, `lexical_relations`, `document_comparisons`) uses a single surrogate key with `UNIQUE` constraints on natural keys.
- **3NF (No transitive dependencies):** Department, role, and category names/descriptions live once in lookup tables (`departments`, `roles`, `document_categories`). Document metadata is separated from version text and chunk text. Model metadata is separated from predictions.
- **Controlled JSONB usage:** Used *only* where structure genuinely varies (`classification_models.metrics`, `search_logs.top_results`, `audit_logs.details`).

---

## Key Indexes & Why They Exist

| Index | Table | Purpose |
| --- | --- | --- |
| `ix_users_email` | `users` | Fast login/email lookups |
| `ix_documents_file_hash` | `documents` | Instant SHA-256 exact duplicate detection |
| `ix_documents_dept_cat_status` | `documents` | Composite filter for dashboard listings |
| `ix_document_chunks_fts` (GIN) | `document_chunks` | Fast PostgreSQL `tsvector` full-text search |
| `ix_lexicon_word_lang_domain` | `lexicon_entries` | Fast lexicon lookup & query expansion |
| `ix_entities_version_type` | `extracted_entities` | Filter extracted entities by version & type |
| `ix_audit_logs_doc_created` | `audit_logs` | Time-ordered audit trail per document |

---

## Local Setup (Windows PowerShell — No Docker)

### 1. Install PostgreSQL locally
Install PostgreSQL 16+ from the official installer (adds `psql`, `pg_dump`, `pg_restore`).

### 2. Create databases and least-privilege user
```sql
-- Run inside psql as superuser (postgres):
CREATE USER eki_user WITH PASSWORD 'CHANGE_ME_STRONG_PASSWORD';
CREATE DATABASE enterprise_knowledge_db OWNER eki_user;
CREATE DATABASE enterprise_knowledge_test_db OWNER eki_user;
GRANT ALL PRIVILEGES ON DATABASE enterprise_knowledge_db TO eki_user;
GRANT ALL PRIVILEGES ON DATABASE enterprise_knowledge_test_db TO eki_user;
```

### 3. Install Python PostgreSQL packages
```powershell
pip install -r database/requirements-postgres.txt
```

### 4. Configure `.env`
Copy `database/.env.example` to `.env` in the project root and fill in your local password:
```powershell
Copy-Item database\.env.example .env
```

### 5. Verify connection
```powershell
python -c "from database import check_connection; print(check_connection())"
```

### 6. Run Alembic migrations (preferred) — or raw SQL
```powershell
# Preferred: Alembic migration
alembic -c database/alembic.ini upgrade head

# Alternative: Run SQL directly
psql -U eki_user -d enterprise_knowledge_db -f database/schema.sql
```

Migrate the test database too:
```powershell
$env:DATABASE_URL="postgresql+psycopg://eki_user:YOUR_PASSWORD@localhost:5432/enterprise_knowledge_test_db"
alembic -c database/alembic.ini upgrade head
```

### 7. Seed initial data (idempotent)
```powershell
python -m database.seed
# Optional: create initial Admin securely via interactive prompt
python -m database.seed --create-admin
```

### 8. Run PostgreSQL tests
```powershell
pytest database/test_database.py -v
```

---

## Backup & Recovery (Local Only)

Do **not** commit `.backup` / `.sql` dump files to Git.

```powershell
# Backup database (custom compressed format)
pg_dump -U eki_user -F c -f enterprise_knowledge_backup.dump enterprise_knowledge_db

# Restore database into a clean DB
pg_restore -U eki_user -d enterprise_knowledge_db --clean --if-exists enterprise_knowledge_backup.dump

# Backup uploaded files and ML model binaries
Compress-Archive -Path .\data\uploads, .\data\models -DestinationPath .\data_files_backup.zip
```

---

## Example SQL Queries & Query Optimization

### Full-text search ranked with `ts_rank` (uses GIN index)
```sql
EXPLAIN ANALYZE
SELECT d.title, v.version_number, c.page_number,
       ts_rank(c.search_vector, plainto_tsquery('english', 'annual leave')) AS score
FROM document_chunks c
JOIN document_versions v ON v.id = c.document_version_id
JOIN documents d ON d.current_version_id = v.id
WHERE d.deleted_at IS NULL
  AND c.search_vector @@ plainto_tsquery('english', 'annual leave')
ORDER BY score DESC
LIMIT 10;
```

### Find exact duplicate files by SHA-256
```sql
SELECT file_hash, COUNT(*) AS copies, ARRAY_AGG(title) AS titles
FROM documents
WHERE deleted_at IS NULL
GROUP BY file_hash
HAVING COUNT(*) > 1;
```

### Pending human-review inconsistencies
```sql
SELECT i.id, i.inconsistency_type, i.source_value, i.target_value, i.review_status
FROM document_inconsistencies i
WHERE i.review_status = 'needs_review'
ORDER BY i.created_at DESC;
```

---

## Connecting to FastAPI Later

When you're ready to switch the existing FastAPI routers from SQLite (`app/database.py`) to PostgreSQL (`database/session.py`), replace the dependency import:

```python
from database.session import get_db
```

and call repository helpers from `database/repositories.py` inside your services/routers instead of writing raw ORM queries directly in route handlers.
