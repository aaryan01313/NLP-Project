"""Idempotent database seed script for local PostgreSQL.

Safe to run multiple times — will NOT create duplicate rows.
Does NOT hardcode any administrator password. To bootstrap an Admin user:
  - Set ADMIN_EMAIL, ADMIN_NAME, and ADMIN_PASSWORD in your environment, OR
  - Pass --create-admin to be prompted interactively.

Usage:
  python -m database.seed
  python -m database.seed --create-admin
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import os
import secrets

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import (
    Department,
    DocumentCategory,
    LexicalRelation,
    LexiconEntry,
    Role,
    User,
    UserRole,
)
from database.session import SessionLocal

DEPARTMENTS = [
    ("HR", "Human Resources and employee policies"),
    ("Finance", "Budgeting, accounting, and payroll"),
    ("Legal", "Contracts, agreements, and legal counsel"),
    ("IT", "Information Technology and security"),
    ("Operations", "Day-to-day operational procedures"),
    ("Compliance", "Regulatory compliance and internal audits"),
    ("General", "Cross-department general documentation"),
]

ROLES = [
    ("Admin", "Full system administration and permission management"),
    ("Manager", "Upload, review, approve, and manage department documents"),
    ("Employee", "Search and read authorized documents"),
]

CATEGORIES = [
    ("HR", "Human Resources policies and handbooks"),
    ("Finance", "Financial reports, budgets, and invoices"),
    ("Legal", "Legal contracts, NDAs, and terms"),
    ("IT", "IT policies, security standards, and runbooks"),
    ("Operations", "SOPs and operational guides"),
    ("Compliance", "Audit reports and compliance checklists"),
    ("General", "Uncategorized or general knowledge documents"),
]

LEXICON_SEED = [
    ("employee", "employee", "noun", "hr", "A person employed for wages or salary."),
    ("staff", "staff", "noun", "hr", "Employees working for an organization."),
    ("employer", "employer", "noun", "hr", "An organization or person that employs staff."),
    ("leave", "leave", "noun", "hr", "Authorized time off from work duty."),
    ("vacation", "vacation", "noun", "hr", "Paid or approved holiday time off."),
    ("policy", "policy", "noun", "compliance", "A formal rule guiding organizational decisions."),
    ("guideline", "guideline", "noun", "compliance", "A recommended principle or procedure."),
    ("security", "security", "noun", "it", "Measures taken to protect systems and data."),
    ("audit", "audit", "noun", "compliance", "Systematic inspection of records or processes."),
    ("contract", "contract", "noun", "legal", "A legally binding agreement between parties."),
    ("agreement", "agreement", "noun", "legal", "A mutual arrangement accepted by parties."),
    ("budget", "budget", "noun", "finance", "An estimate of income and expenditure."),
]

LEXICAL_RELATIONS_SEED = [
    ("employee", "staff", "Synonym"),
    ("employee", "employer", "Antonym"),
    ("leave", "vacation", "Synonym"),
    ("policy", "guideline", "Synonym"),
    ("contract", "agreement", "Synonym"),
]


def _hash_password_stdlib(password: str) -> str:
    """Hash password using Python stdlib scrypt (zero extra dependencies)."""
    salt = secrets.token_hex(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt.encode("utf-8"), n=2**14, r=8, p=1)
    return f"scrypt${salt}${digest.hex()}"


def _get_or_create_by_name(db: Session, model, name: str, description: str) -> bool:
    exists = db.scalar(select(model).where(model.name == name))
    if exists:
        return False
    db.add(model(name=name, description=description))
    return True


def seed_all(db: Session) -> dict[str, int]:
    counts = {"departments": 0, "roles": 0, "categories": 0, "lexicon": 0, "relations": 0}

    for name, desc in DEPARTMENTS:
        if _get_or_create_by_name(db, Department, name, desc):
            counts["departments"] += 1

    for name, desc in ROLES:
        if _get_or_create_by_name(db, Role, name, desc):
            counts["roles"] += 1

    for name, desc in CATEGORIES:
        if _get_or_create_by_name(db, DocumentCategory, name, desc):
            counts["categories"] += 1

    db.flush()

    word_to_id: dict[str, int] = {}
    for word, lemma, pos, domain, definition in LEXICON_SEED:
        entry = db.scalar(
            select(LexiconEntry).where(
                LexiconEntry.word == word,
                LexiconEntry.part_of_speech == pos,
                LexiconEntry.language == "en",
                LexiconEntry.domain == domain,
            )
        )
        if not entry:
            entry = LexiconEntry(
                word=word,
                lemma=lemma,
                part_of_speech=pos,
                language="en",
                domain=domain,
                definition=definition,
                source="seed",
                frequency=1,
            )
            db.add(entry)
            db.flush()
            counts["lexicon"] += 1
        word_to_id[word] = entry.id

    for src, tgt, rel_type in LEXICAL_RELATIONS_SEED:
        src_id, tgt_id = word_to_id.get(src), word_to_id.get(tgt)
        if not src_id or not tgt_id:
            continue
        exists = db.scalar(
            select(LexicalRelation).where(
                LexicalRelation.source_entry_id == src_id,
                LexicalRelation.target_entry_id == tgt_id,
                LexicalRelation.relation_type == rel_type,
            )
        )
        if not exists:
            db.add(LexicalRelation(source_entry_id=src_id, target_entry_id=tgt_id, relation_type=rel_type))
            counts["relations"] += 1

    db.commit()
    return counts


def ensure_admin_user(db: Session, email: str, full_name: str, password: str) -> bool:
    if len(password) < 8:
        raise ValueError("Admin password must be at least 8 characters.")
    existing = db.scalar(select(User).where(User.email == email.strip().lower()))
    if existing:
        return False

    it_dept = db.scalar(select(Department).where(Department.name == "IT"))
    admin_role = db.scalar(select(Role).where(Role.name == "Admin"))
    user = User(
        full_name=full_name.strip(),
        email=email.strip().lower(),
        password_hash=_hash_password_stdlib(password),
        department_id=it_dept.id if it_dept else None,
        is_active=True,
    )
    db.add(user)
    db.flush()
    if admin_role:
        db.add(UserRole(user_id=user.id, role_id=admin_role.id))
    db.commit()
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed the PostgreSQL database idempotently.")
    parser.add_argument("--create-admin", action="store_true", help="Prompt to create an Admin user.")
    args = parser.parse_args()

    with SessionLocal() as db:
        counts = seed_all(db)
        print(f"Seed complete (new rows inserted): {counts}")

        env_email = os.getenv("ADMIN_EMAIL")
        env_password = os.getenv("ADMIN_PASSWORD")
        env_name = os.getenv("ADMIN_NAME", "Platform Administrator")

        if env_email and env_password:
            created = ensure_admin_user(db, env_email, env_name, env_password)
            print("Admin user created from environment." if created else "Admin user already exists.")
        elif args.create_admin:
            email = input("Admin email: ").strip()
            name = input("Admin full name [Platform Administrator]: ").strip() or "Platform Administrator"
            password = getpass.getpass("Admin password (min 8 chars): ")
            created = ensure_admin_user(db, email, name, password)
            print("Admin user created." if created else "Admin user already exists.")


if __name__ == "__main__":
    main()
