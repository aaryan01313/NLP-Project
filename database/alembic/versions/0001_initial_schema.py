"""Initial simplified 19-table PostgreSQL schema with FTS trigger.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-30
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

from alembic import op

revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA_FILE = Path(__file__).resolve().parent.parent.parent / "schema.sql"


def upgrade() -> None:
    sql = SCHEMA_FILE.read_text(encoding="utf-8")
    # Strip outer BEGIN;/COMMIT; because Alembic manages the migration transaction.
    lines = [
        line
        for line in sql.splitlines()
        if line.strip().upper() not in {"BEGIN;", "COMMIT;"}
    ]
    op.execute("\n".join(lines))


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_document_chunks_fts ON document_chunks;")
    op.execute("DROP FUNCTION IF EXISTS update_chunk_search_vector();")
    op.execute("ALTER TABLE IF EXISTS documents DROP CONSTRAINT IF EXISTS fk_documents_current_version;")
    for table in [
        "audit_logs",
        "document_permissions",
        "document_inconsistencies",
        "document_comparisons",
        "search_logs",
        "document_classifications",
        "classification_models",
        "extracted_entities",
        "morphological_results",
        "lexical_relations",
        "lexicon_entries",
        "document_chunks",
        "document_versions",
        "documents",
        "document_categories",
        "user_roles",
        "users",
        "roles",
        "departments",
    ]:
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE;")
