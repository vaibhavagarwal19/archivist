"""Unit tests for the pgvector backend, schema dialect compilation, and tenant isolation."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy import select
from sqlalchemy.dialects import postgresql, sqlite

from app.db.session import SessionLocal
from app.models.document import Document
from app.models.document_chunk import DocumentChunk, EmbeddingVector
from app.models.user import User
from app.services.vector_store import VectorStoreService, resolve_vector_backend


class _FakeEmbeddings:
    """Deterministic orthogonal embeddings for offline cosine-distance tests."""

    _VECTORS = {
        "leave policy": [1.0, 0.0, 0.0],
        "expense limits": [0.0, 1.0, 0.0],
        "incident runbook": [0.0, 0.0, 1.0],
    }

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        for key, vec in self._VECTORS.items():
            if key in lowered:
                return vec
        return [0.5, 0.5, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


def _seed_user_and_doc(email: str, file_name: str, content: str) -> tuple[int, int]:
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.email == email))
        if user is None:
            user = User(email=email, full_name=email, hashed_password="x")
            db.add(user)
            db.commit()
            db.refresh(user)
        doc = Document(
            file_name=file_name,
            file_path=f"/tmp/{file_name}",
            content=content,
            owner_id=user.id,
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)
        return user.id, doc.id


class TestBackendResolution:
    def test_auto_selects_pgvector_for_postgresql(self):
        settings = SimpleNamespace(
            vector_store_backend="auto",
            database_url="postgresql+psycopg://postgres:postgres@localhost:5432/archivist",
        )
        assert resolve_vector_backend(settings) == "pgvector"

    def test_auto_selects_faiss_for_sqlite(self):
        settings = SimpleNamespace(
            vector_store_backend="auto",
            database_url="sqlite:///./archivist.db",
        )
        assert resolve_vector_backend(settings) == "faiss"

    def test_explicit_override_takes_precedence(self):
        settings = SimpleNamespace(
            vector_store_backend="faiss",
            database_url="postgresql+psycopg://postgres:postgres@localhost:5432/archivist",
        )
        assert resolve_vector_backend(settings) == "faiss"
        assert resolve_vector_backend(settings, explicit_backend="pgvector") == "pgvector"

    def test_invalid_backend_raises(self):
        settings = SimpleNamespace(
            vector_store_backend="unknown_db",
            database_url="sqlite:///./archivist.db",
        )
        with pytest.raises(ValueError, match="Unsupported VECTOR_STORE_BACKEND"):
            resolve_vector_backend(settings)


class TestEmbeddingVectorColumnType:
    def test_compiles_to_pgvector_on_postgresql(self):
        col_type = EmbeddingVector(384)
        compiled = col_type.compile(dialect=postgresql.dialect())
        assert str(compiled) == "VECTOR(384)"

    def test_compiles_to_json_on_sqlite(self):
        col_type = EmbeddingVector(384)
        compiled = col_type.compile(dialect=sqlite.dialect())
        assert str(compiled) == "JSON"


class TestPgVectorOperations:
    def _make_service(self, monkeypatch) -> VectorStoreService:
        monkeypatch.setattr("app.services.vector_store.get_embeddings", lambda: _FakeEmbeddings())
        return VectorStoreService(
            backend="pgvector",
            hybrid_enabled=False,
            reranker_enabled=False,
        )

    def test_add_and_search_ranks_by_cosine_similarity(self, monkeypatch):
        service = self._make_service(monkeypatch)
        owner_id, doc_id = _seed_user_and_doc("u1@example.com", "handbook.txt", "policies")

        service.add_documents(
            [
                "Our leave policy grants 20 days per year.",
                "Our expense limits cap meals at 50 USD.",
                "Follow the incident runbook for SEV1 alerts.",
            ],
            [
                {"document_id": doc_id, "file_name": "handbook.txt", "owner_id": owner_id}
                for _ in range(3)
            ],
        )

        results = service.search_chunks("expense limits", k=2, owner_id=owner_id)
        assert len(results) == 2
        assert "expense limits" in results[0]["content"]
        assert results[0]["score"] == pytest.approx(0.0, abs=1e-6)
        assert results[0]["document_id"] == doc_id
        assert results[0]["file_name"] == "handbook.txt"

    def test_search_enforces_owner_and_document_isolation(self, monkeypatch):
        service = self._make_service(monkeypatch)
        u1, d1 = _seed_user_and_doc("owner1@example.com", "u1_a.txt", "a")
        _, d2 = _seed_user_and_doc("owner1@example.com", "u1_b.txt", "b")
        u2, d3 = _seed_user_and_doc("owner2@example.com", "u2_secret.txt", "c")

        service.add_documents(
            ["User 1 leave policy doc A"],
            [{"document_id": d1, "file_name": "u1_a.txt", "owner_id": u1}],
        )
        service.add_documents(
            ["User 1 leave policy doc B"],
            [{"document_id": d2, "file_name": "u1_b.txt", "owner_id": u1}],
        )
        service.add_documents(
            ["User 2 leave policy secret"],
            [{"document_id": d3, "file_name": "u2_secret.txt", "owner_id": u2}],
        )

        u1_results = service.search_chunks("leave policy", k=4, owner_id=u1)
        assert {r["file_name"] for r in u1_results} == {"u1_a.txt", "u1_b.txt"}

        scoped_results = service.search_chunks("leave policy", k=4, owner_id=u1, document_id=d2)
        assert [r["file_name"] for r in scoped_results] == ["u1_b.txt"]

    def test_delete_document_removes_only_target_chunks(self, monkeypatch):
        service = self._make_service(monkeypatch)
        u1, d1 = _seed_user_and_doc("del@example.com", "keep.txt", "keep")
        _, d2 = _seed_user_and_doc("del@example.com", "drop.txt", "drop")

        service.add_documents(
            ["keep chunk 1"],
            [{"document_id": d1, "file_name": "keep.txt", "owner_id": u1}],
        )
        service.add_documents(
            ["drop chunk 1", "drop chunk 2"],
            [
                {"document_id": d2, "file_name": "drop.txt", "owner_id": u1},
                {"document_id": d2, "file_name": "drop.txt", "owner_id": u1},
            ],
        )

        removed = service.delete_document(d2)
        assert removed == 2

        with SessionLocal() as db:
            remaining = list(db.scalars(select(DocumentChunk)))
        assert len(remaining) == 1
        assert remaining[0].document_id == d1

    def test_clear_scopes_by_owner_id(self, monkeypatch):
        service = self._make_service(monkeypatch)
        u1, d1 = _seed_user_and_doc("clear1@example.com", "a.txt", "a")
        u2, d2 = _seed_user_and_doc("clear2@example.com", "b.txt", "b")

        service.add_documents(
            ["chunk a"],
            [{"document_id": d1, "file_name": "a.txt", "owner_id": u1}],
        )
        service.add_documents(
            ["chunk b"],
            [{"document_id": d2, "file_name": "b.txt", "owner_id": u2}],
        )

        assert service.clear(owner_id=u1) == 1
        with SessionLocal() as db:
            remaining = list(db.scalars(select(DocumentChunk)))
        assert len(remaining) == 1
        assert remaining[0].owner_id == u2
