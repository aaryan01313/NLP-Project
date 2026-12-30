-- Simplified, Normalized (3NF) PostgreSQL Schema
-- Enterprise Knowledge Intelligence & Governance Platform (College Project Edition)
-- 19 Tables | PostgreSQL 16+ | No Docker / No Cloud
--
-- Usage:
--   psql -U postgres -d enterprise_knowledge_db -f database/schema.sql

BEGIN;

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- ---------------------------------------------------------------------------
-- 1. Core Organisation & RBAC (4 tables)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS departments (
    id          SERIAL PRIMARY KEY,
    name        VARCHAR(100) NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS roles (
    id          SERIAL PRIMARY KEY,
    name        VARCHAR(50) NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS users (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    full_name     VARCHAR(150) NOT NULL,
    email         VARCHAR(255) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    department_id INTEGER REFERENCES departments(id) ON DELETE SET NULL,
    is_active     BOOLEAN NOT NULL DEFAULT TRUE,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_users_email ON users (email);
CREATE INDEX IF NOT EXISTS ix_users_department_id ON users (department_id);

CREATE TABLE IF NOT EXISTS user_roles (
    id          SERIAL PRIMARY KEY,
    user_id     UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    role_id     INTEGER NOT NULL REFERENCES roles(id) ON DELETE CASCADE,
    assigned_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_user_role UNIQUE (user_id, role_id)
);

CREATE INDEX IF NOT EXISTS ix_user_roles_user_id ON user_roles (user_id);
CREATE INDEX IF NOT EXISTS ix_user_roles_role_id ON user_roles (role_id);

-- ---------------------------------------------------------------------------
-- 2. Document Management & Versioning (4 tables)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS document_categories (
    id          SERIAL PRIMARY KEY,
    name        VARCHAR(100) NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS documents (
    id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title              VARCHAR(255) NOT NULL,
    original_filename  VARCHAR(255) NOT NULL,
    stored_filename    VARCHAR(255) NOT NULL UNIQUE,
    file_path          VARCHAR(500) NOT NULL,
    file_type          VARCHAR(16) NOT NULL,
    file_size          BIGINT NOT NULL,
    file_hash          VARCHAR(64) NOT NULL,
    uploaded_by        UUID REFERENCES users(id) ON DELETE SET NULL,
    department_id      INTEGER REFERENCES departments(id) ON DELETE SET NULL,
    category_id        INTEGER REFERENCES document_categories(id) ON DELETE SET NULL,
    current_version_id INTEGER,
    status             VARCHAR(24) NOT NULL DEFAULT 'Draft',
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deleted_at         TIMESTAMPTZ,
    CONSTRAINT ck_documents_status CHECK (
        status IN ('Draft', 'Under Review', 'Approved', 'Active', 'Archived', 'Expired')
    ),
    CONSTRAINT ck_documents_file_size_nonneg CHECK (file_size >= 0)
);

CREATE INDEX IF NOT EXISTS ix_documents_file_hash ON documents (file_hash);
CREATE INDEX IF NOT EXISTS ix_documents_uploaded_by ON documents (uploaded_by);
CREATE INDEX IF NOT EXISTS ix_documents_department_id ON documents (department_id);
CREATE INDEX IF NOT EXISTS ix_documents_category_id ON documents (category_id);
CREATE INDEX IF NOT EXISTS ix_documents_status ON documents (status);
CREATE INDEX IF NOT EXISTS ix_documents_dept_cat_status ON documents (department_id, category_id, status);

CREATE TABLE IF NOT EXISTS document_versions (
    id                 SERIAL PRIMARY KEY,
    document_id        UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    version_number     INTEGER NOT NULL,
    file_path          VARCHAR(500) NOT NULL,
    file_hash          VARCHAR(64) NOT NULL,
    extracted_text     TEXT NOT NULL,
    uploaded_by        UUID REFERENCES users(id) ON DELETE SET NULL,
    change_description TEXT NOT NULL DEFAULT '',
    status             VARCHAR(24) NOT NULL DEFAULT 'Draft',
    approval_status    VARCHAR(20) NOT NULL DEFAULT 'Pending',
    reviewed_by        UUID REFERENCES users(id) ON DELETE SET NULL,
    review_comments    TEXT NOT NULL DEFAULT '',
    reviewed_at        TIMESTAMPTZ,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_document_version_number UNIQUE (document_id, version_number),
    CONSTRAINT ck_version_number_positive CHECK (version_number >= 1),
    CONSTRAINT ck_document_versions_status CHECK (
        status IN ('Draft', 'Under Review', 'Approved', 'Active', 'Archived', 'Expired')
    ),
    CONSTRAINT ck_document_versions_approval_status CHECK (
        approval_status IN ('Pending', 'Approved', 'Rejected')
    )
);

CREATE INDEX IF NOT EXISTS ix_document_versions_document_id ON document_versions (document_id);
CREATE INDEX IF NOT EXISTS ix_document_versions_file_hash ON document_versions (file_hash);
CREATE INDEX IF NOT EXISTS ix_document_versions_status ON document_versions (status);

-- Add deferred FK for documents.current_version_id now that document_versions exists.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'fk_documents_current_version'
    ) THEN
        ALTER TABLE documents
            ADD CONSTRAINT fk_documents_current_version
            FOREIGN KEY (current_version_id) REFERENCES document_versions(id)
            ON DELETE SET NULL;
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS document_chunks (
    id                  SERIAL PRIMARY KEY,
    document_version_id INTEGER NOT NULL REFERENCES document_versions(id) ON DELETE CASCADE,
    page_number         INTEGER NOT NULL DEFAULT 1,
    chunk_index         INTEGER NOT NULL,
    chunk_text          TEXT NOT NULL,
    token_count         INTEGER NOT NULL DEFAULT 0,
    start_position      INTEGER,
    end_position        INTEGER,
    search_vector       TSVECTOR,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_version_chunk_index UNIQUE (document_version_id, chunk_index),
    CONSTRAINT ck_chunk_page_positive CHECK (page_number >= 1),
    CONSTRAINT ck_chunk_index_nonneg CHECK (chunk_index >= 0)
);

CREATE INDEX IF NOT EXISTS ix_document_chunks_version_id ON document_chunks (document_version_id);
CREATE INDEX IF NOT EXISTS ix_document_chunks_fts ON document_chunks USING GIN (search_vector);

-- Auto-update PostgreSQL full-text search vector on insert/update.
CREATE OR REPLACE FUNCTION update_chunk_search_vector()
RETURNS TRIGGER AS $$
BEGIN
    NEW.search_vector := to_tsvector('english', COALESCE(NEW.chunk_text, ''));
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_document_chunks_fts ON document_chunks;
CREATE TRIGGER trg_document_chunks_fts
    BEFORE INSERT OR UPDATE OF chunk_text
    ON document_chunks
    FOR EACH ROW
    EXECUTE FUNCTION update_chunk_search_vector();

-- ---------------------------------------------------------------------------
-- 3. NLP & Linguistic Processing (4 tables)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS lexicon_entries (
    id             SERIAL PRIMARY KEY,
    word           VARCHAR(120) NOT NULL,
    lemma          VARCHAR(120) NOT NULL,
    part_of_speech VARCHAR(32) NOT NULL DEFAULT 'noun',
    language       VARCHAR(16) NOT NULL DEFAULT 'en',
    domain         VARCHAR(100) NOT NULL DEFAULT 'general',
    definition     TEXT NOT NULL DEFAULT '',
    source         VARCHAR(100) NOT NULL DEFAULT 'custom',
    frequency      INTEGER NOT NULL DEFAULT 1,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_lexicon_entry UNIQUE (word, part_of_speech, language, domain),
    CONSTRAINT ck_lexicon_frequency_positive CHECK (frequency >= 1)
);

CREATE INDEX IF NOT EXISTS ix_lexicon_entries_word ON lexicon_entries (word);
CREATE INDEX IF NOT EXISTS ix_lexicon_entries_lemma ON lexicon_entries (lemma);
CREATE INDEX IF NOT EXISTS ix_lexicon_entries_domain ON lexicon_entries (domain);
CREATE INDEX IF NOT EXISTS ix_lexicon_word_lang_domain ON lexicon_entries (word, language, domain);

CREATE TABLE IF NOT EXISTS lexical_relations (
    id              SERIAL PRIMARY KEY,
    source_entry_id INTEGER NOT NULL REFERENCES lexicon_entries(id) ON DELETE CASCADE,
    target_entry_id INTEGER NOT NULL REFERENCES lexicon_entries(id) ON DELETE CASCADE,
    relation_type   VARCHAR(24) NOT NULL,
    CONSTRAINT uq_lexical_relation UNIQUE (source_entry_id, target_entry_id, relation_type),
    CONSTRAINT ck_lexical_relation_type CHECK (
        relation_type IN ('Synonym', 'Antonym', 'Hypernym', 'Hyponym', 'Related Word')
    ),
    CONSTRAINT ck_no_self_lexical_relation CHECK (source_entry_id <> target_entry_id)
);

CREATE INDEX IF NOT EXISTS ix_lexical_relations_source ON lexical_relations (source_entry_id);
CREATE INDEX IF NOT EXISTS ix_lexical_relations_target ON lexical_relations (target_entry_id);

CREATE TABLE IF NOT EXISTS morphological_results (
    id                     SERIAL PRIMARY KEY,
    document_version_id    INTEGER NOT NULL REFERENCES document_versions(id) ON DELETE CASCADE,
    chunk_id               INTEGER REFERENCES document_chunks(id) ON DELETE SET NULL,
    original_word          VARCHAR(120) NOT NULL,
    root_word              VARCHAR(120) NOT NULL,
    prefix                 VARCHAR(64),
    suffix                 VARCHAR(64),
    lemma                  VARCHAR(120) NOT NULL,
    morph_category         VARCHAR(64) NOT NULL DEFAULT 'unknown',
    is_morphotactics_valid BOOLEAN NOT NULL DEFAULT TRUE,
    validation_message     VARCHAR(255) NOT NULL DEFAULT '',
    normalized_form        VARCHAR(120),
    suggested_spelling     VARCHAR(120),
    correction_status      VARCHAR(20) NOT NULL DEFAULT 'None',
    created_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_morph_correction_status CHECK (
        correction_status IN ('None', 'Suggested', 'Accepted', 'Rejected')
    )
);

CREATE INDEX IF NOT EXISTS ix_morph_version_id ON morphological_results (document_version_id);
CREATE INDEX IF NOT EXISTS ix_morph_original_word ON morphological_results (original_word);
CREATE INDEX IF NOT EXISTS ix_morph_lemma ON morphological_results (lemma);

CREATE TABLE IF NOT EXISTS extracted_entities (
    id                  SERIAL PRIMARY KEY,
    document_version_id INTEGER NOT NULL REFERENCES document_versions(id) ON DELETE CASCADE,
    chunk_id            INTEGER REFERENCES document_chunks(id) ON DELETE SET NULL,
    entity_text         VARCHAR(255) NOT NULL,
    entity_type         VARCHAR(32) NOT NULL,
    start_position      INTEGER,
    end_position        INTEGER,
    confidence_score    DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_entity_type CHECK (
        entity_type IN (
            'PERSON', 'ORGANIZATION', 'LOCATION', 'DATE', 'MONEY',
            'PRODUCT', 'DOC_ID', 'EMAIL', 'DURATION', 'OTHER'
        )
    ),
    CONSTRAINT ck_entity_confidence_range CHECK (
        confidence_score >= 0.0 AND confidence_score <= 1.0
    )
);

CREATE INDEX IF NOT EXISTS ix_entities_version_id ON extracted_entities (document_version_id);
CREATE INDEX IF NOT EXISTS ix_entities_type ON extracted_entities (entity_type);
CREATE INDEX IF NOT EXISTS ix_entities_version_type ON extracted_entities (document_version_id, entity_type);

-- ---------------------------------------------------------------------------
-- 4. ML Classification & Information Retrieval (3 tables)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS classification_models (
    id               SERIAL PRIMARY KEY,
    model_name       VARCHAR(120) NOT NULL,
    algorithm        VARCHAR(40) NOT NULL,
    model_version    VARCHAR(40) NOT NULL,
    training_dataset VARCHAR(150) NOT NULL DEFAULT 'sample_data',
    model_file_path  VARCHAR(500) NOT NULL,
    accuracy         DOUBLE PRECISION NOT NULL,
    precision_score  DOUBLE PRECISION NOT NULL,
    recall_score     DOUBLE PRECISION NOT NULL,
    f1_score         DOUBLE PRECISION NOT NULL,
    metrics          JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_active        BOOLEAN NOT NULL DEFAULT FALSE,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_model_algorithm CHECK (
        algorithm IN ('Naive Bayes', 'Logistic Regression', 'Linear SVM', 'Random Forest')
    ),
    CONSTRAINT uq_model_name_version UNIQUE (model_name, model_version)
);

CREATE INDEX IF NOT EXISTS ix_classification_models_active ON classification_models (is_active);

CREATE TABLE IF NOT EXISTS document_classifications (
    id                    SERIAL PRIMARY KEY,
    document_version_id   INTEGER NOT NULL REFERENCES document_versions(id) ON DELETE CASCADE,
    model_id              INTEGER NOT NULL REFERENCES classification_models(id) ON DELETE CASCADE,
    predicted_category_id INTEGER REFERENCES document_categories(id) ON DELETE SET NULL,
    confidence_score      DOUBLE PRECISION,
    prediction_status     VARCHAR(20) NOT NULL DEFAULT 'Predicted',
    created_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_classification_status CHECK (
        prediction_status IN ('Predicted', 'Accepted', 'Overridden')
    )
);

CREATE INDEX IF NOT EXISTS ix_doc_classifications_version_id ON document_classifications (document_version_id);
CREATE INDEX IF NOT EXISTS ix_doc_classifications_model_id ON document_classifications (model_id);

CREATE TABLE IF NOT EXISTS search_logs (
    id           SERIAL PRIMARY KEY,
    user_id      UUID REFERENCES users(id) ON DELETE SET NULL,
    query_text   VARCHAR(500) NOT NULL,
    search_type  VARCHAR(20) NOT NULL DEFAULT 'bm25',
    result_count INTEGER NOT NULL DEFAULT 0,
    latency_ms   DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    top_results  JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_search_type CHECK (
        search_type IN ('keyword', 'tfidf', 'bm25', 'hybrid', 'fts')
    )
);

CREATE INDEX IF NOT EXISTS ix_search_logs_user_id ON search_logs (user_id);
CREATE INDEX IF NOT EXISTS ix_search_logs_created_at ON search_logs (created_at);

-- ---------------------------------------------------------------------------
-- 5. Comparison, Duplicate & Inconsistency Detection (2 tables)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS document_comparisons (
    id                 SERIAL PRIMARY KEY,
    source_version_id  INTEGER NOT NULL REFERENCES document_versions(id) ON DELETE CASCADE,
    target_version_id  INTEGER NOT NULL REFERENCES document_versions(id) ON DELETE CASCADE,
    cosine_similarity  DOUBLE PRECISION NOT NULL,
    jaccard_similarity DOUBLE PRECISION NOT NULL,
    is_exact_duplicate BOOLEAN NOT NULL DEFAULT FALSE,
    is_near_duplicate  BOOLEAN NOT NULL DEFAULT FALSE,
    summary            TEXT NOT NULL DEFAULT '',
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_comparison_distinct_versions CHECK (source_version_id <> target_version_id),
    CONSTRAINT ck_cosine_range CHECK (cosine_similarity >= 0.0 AND cosine_similarity <= 1.0),
    CONSTRAINT ck_jaccard_range CHECK (jaccard_similarity >= 0.0 AND jaccard_similarity <= 1.0),
    CONSTRAINT uq_comparison_pair UNIQUE (source_version_id, target_version_id)
);

CREATE INDEX IF NOT EXISTS ix_doc_comparisons_source ON document_comparisons (source_version_id);
CREATE INDEX IF NOT EXISTS ix_doc_comparisons_target ON document_comparisons (target_version_id);

CREATE TABLE IF NOT EXISTS document_inconsistencies (
    id                 SERIAL PRIMARY KEY,
    source_version_id  INTEGER NOT NULL REFERENCES document_versions(id) ON DELETE CASCADE,
    target_version_id  INTEGER NOT NULL REFERENCES document_versions(id) ON DELETE CASCADE,
    inconsistency_type VARCHAR(40) NOT NULL,
    source_statement   TEXT NOT NULL,
    target_statement   TEXT NOT NULL,
    source_value       VARCHAR(120) NOT NULL DEFAULT '',
    target_value       VARCHAR(120) NOT NULL DEFAULT '',
    confidence_score   DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    review_status      VARCHAR(20) NOT NULL DEFAULT 'needs_review',
    reviewed_by        UUID REFERENCES users(id) ON DELETE SET NULL,
    reviewed_at        TIMESTAMPTZ,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_inconsistency_type CHECK (
        inconsistency_type IN (
            'Numerical Difference', 'Date Difference', 'Entity Difference',
            'Policy Difference', 'Potential Contradiction'
        )
    ),
    CONSTRAINT ck_inconsistency_review_status CHECK (
        review_status IN ('needs_review', 'confirmed', 'rejected')
    )
);

CREATE INDEX IF NOT EXISTS ix_doc_inconsistencies_source ON document_inconsistencies (source_version_id);
CREATE INDEX IF NOT EXISTS ix_doc_inconsistencies_target ON document_inconsistencies (target_version_id);
CREATE INDEX IF NOT EXISTS ix_doc_inconsistencies_review_status ON document_inconsistencies (review_status);

-- ---------------------------------------------------------------------------
-- 6. Governance, Permissions & Audit Logging (2 tables)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS document_permissions (
    id              SERIAL PRIMARY KEY,
    document_id     UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    user_id         UUID REFERENCES users(id) ON DELETE CASCADE,
    role_id         INTEGER REFERENCES roles(id) ON DELETE CASCADE,
    permission_type VARCHAR(16) NOT NULL,
    granted_by      UUID REFERENCES users(id) ON DELETE SET NULL,
    expires_at      TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_permission_type CHECK (
        permission_type IN ('READ', 'WRITE', 'DELETE', 'APPROVE', 'MANAGE')
    ),
    CONSTRAINT ck_permission_user_or_role_xor CHECK (
        (user_id IS NOT NULL) <> (role_id IS NOT NULL)
    )
);

CREATE INDEX IF NOT EXISTS ix_doc_permissions_doc_id ON document_permissions (document_id);
CREATE INDEX IF NOT EXISTS ix_doc_permissions_user_id ON document_permissions (user_id);
CREATE INDEX IF NOT EXISTS ix_doc_permissions_role_id ON document_permissions (role_id);

CREATE TABLE IF NOT EXISTS audit_logs (
    id            BIGSERIAL PRIMARY KEY,
    user_id       UUID REFERENCES users(id) ON DELETE SET NULL,
    document_id   UUID REFERENCES documents(id) ON DELETE SET NULL,
    action        VARCHAR(64) NOT NULL,
    resource_type VARCHAR(64) NOT NULL,
    resource_id   VARCHAR(100),
    ip_address    VARCHAR(45),
    details       JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_audit_logs_user_id ON audit_logs (user_id);
CREATE INDEX IF NOT EXISTS ix_audit_logs_document_id ON audit_logs (document_id);
CREATE INDEX IF NOT EXISTS ix_audit_logs_action ON audit_logs (action);
CREATE INDEX IF NOT EXISTS ix_audit_logs_created_at ON audit_logs (created_at);
CREATE INDEX IF NOT EXISTS ix_audit_logs_doc_created ON audit_logs (document_id, created_at);

COMMIT;
