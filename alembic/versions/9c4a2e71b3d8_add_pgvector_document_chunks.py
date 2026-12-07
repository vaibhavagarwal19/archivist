"""add pgvector document_chunks table

Revision ID: 9c4a2e71b3d8
Revises: 540e7625cdd1
Create Date: 2026-12-07 12:50:00.000000

"""
from typing import Sequence, Union

from alembic import op
from pgvector.sqlalchemy import Vector
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "9c4a2e71b3d8"
down_revision: Union[str, None] = "540e7625cdd1"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    is_postgres = bind.dialect.name == "postgresql"

    if is_postgres:
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    embedding_col_type = Vector(384) if is_postgres else sa.JSON()

    op.create_table(
        "document_chunks",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=False),
        sa.Column("owner_id", sa.Integer(), nullable=False),
        sa.Column("file_name", sa.String(length=255), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", embedding_col_type, nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("document_chunks", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_document_chunks_id"), ["id"], unique=False)
        batch_op.create_index(batch_op.f("ix_document_chunks_document_id"), ["document_id"], unique=False)
        batch_op.create_index(batch_op.f("ix_document_chunks_owner_id"), ["owner_id"], unique=False)
        batch_op.create_index("ix_document_chunks_owner_doc", ["owner_id", "document_id"], unique=False)

    if is_postgres:
        op.execute(
            "CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding_hnsw "
            "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("DROP INDEX IF EXISTS ix_document_chunks_embedding_hnsw")

    with op.batch_alter_table("document_chunks", schema=None) as batch_op:
        batch_op.drop_index("ix_document_chunks_owner_doc")
        batch_op.drop_index(batch_op.f("ix_document_chunks_owner_id"))
        batch_op.drop_index(batch_op.f("ix_document_chunks_document_id"))
        batch_op.drop_index(batch_op.f("ix_document_chunks_id"))

    op.drop_table("document_chunks")
