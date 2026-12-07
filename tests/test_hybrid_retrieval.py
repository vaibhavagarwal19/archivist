"""Offline unit tests for BM25, Reciprocal Rank Fusion, and ONNX reranking."""
from __future__ import annotations

from sqlalchemy import select

from app.db.session import SessionLocal
from app.models.document import Document
from app.models.user import User
from app.services.hybrid_retrieval import (
    bm25_rank,
    reciprocal_rank_fusion,
    rerank_candidates,
)
from app.services.vector_store import VectorStoreService


class _FlatEmbeddings:
    """Returns identical vectors so dense ranking alone cannot distinguish chunks."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]


def _seed_doc(email: str, file_name: str, content: str) -> tuple[int, int]:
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


class TestBM25AndRRF:
    def test_bm25_prioritises_exact_identifiers(self):
        candidates = [
            {"document_id": 1, "file_name": "sev2.txt", "content": "SEV2 incidents require a response within 4 hours."},
            {"document_id": 2, "file_name": "sev1.txt", "content": "SEV1 incidents page the primary on-call within 15 minutes."},
            {"document_id": 3, "file_name": "leave.txt", "content": "Annual leave requests go through HR."},
        ]
        ranked = bm25_rank("SEV1 on-call escalation", candidates, top_k=2)
        assert len(ranked) >= 1
        assert ranked[0]["file_name"] == "sev1.txt"
        assert ranked[0]["bm25_score"] > 0

    def test_bm25_handles_empty_query(self):
        candidates = [{"document_id": 1, "file_name": "a.txt", "content": "hello world"}]
        assert bm25_rank("", candidates) == []
        assert bm25_rank("   ", candidates) == []

    def test_rrf_combines_dense_and_lexical_ranks_without_duplicates(self):
        dense = [
            {"document_id": 1, "file_name": "a.txt", "content": "chunk a", "score": 0.1},
            {"document_id": 2, "file_name": "b.txt", "content": "chunk b", "score": 0.2},
            {"document_id": 3, "file_name": "c.txt", "content": "chunk c", "score": 0.3},
        ]
        lexical = [
            {"document_id": 2, "file_name": "b.txt", "content": "chunk b", "score": 5.0},
            {"document_id": 4, "file_name": "d.txt", "content": "chunk d", "score": 4.0},
        ]
        fused = reciprocal_rank_fusion(dense, lexical, top_k=4)
        # Chunk b appears near the top of both lists so it wins RRF.
        assert fused[0]["file_name"] == "b.txt"
        assert len({(r["document_id"], r["content"]) for r in fused}) == len(fused)
        assert "rrf_score" in fused[0]


class TestReranker:
    def test_reranker_reorders_by_cross_encoder_score(self, monkeypatch):
        class FakeReranker:
            def rerank(self, query, candidates, *, top_k=4):
                # Reverse order to prove reranker scores control final ranking.
                return list(reversed(candidates))[:top_k]

        monkeypatch.setattr("app.services.hybrid_retrieval.get_reranker", lambda model_name: FakeReranker())
        candidates = [
            {"document_id": 1, "file_name": "first.txt", "content": "weak match"},
            {"document_id": 2, "file_name": "second.txt", "content": "strong match"},
        ]
        reranked = rerank_candidates("query", candidates, top_k=2)
        assert [r["file_name"] for r in reranked] == ["second.txt", "first.txt"]

    def test_reranker_falls_back_cleanly_on_error(self, monkeypatch):
        def broken_reranker(model_name):
            raise RuntimeError("ONNX model unavailable")

        monkeypatch.setattr("app.services.hybrid_retrieval.get_reranker", broken_reranker)
        candidates = [
            {"document_id": 1, "file_name": "first.txt", "content": "a"},
            {"document_id": 2, "file_name": "second.txt", "content": "b"},
        ]
        result = rerank_candidates("query", candidates, top_k=2)
        assert [r["file_name"] for r in result] == ["first.txt", "second.txt"]


class TestPgVectorHybridIntegration:
    def test_hybrid_search_surfaces_exact_keyword_match_with_tenant_isolation(self, monkeypatch):
        monkeypatch.setattr("app.services.vector_store.get_embeddings", lambda: _FlatEmbeddings())
        service = VectorStoreService(backend="pgvector", hybrid_enabled=True, reranker_enabled=False)

        u1, d1 = _seed_doc("hybrid1@example.com", "generic.txt", "general info")
        _, d2 = _seed_doc("hybrid1@example.com", "contract_borealis.txt", "borealis")
        u2, d3 = _seed_doc("hybrid2@example.com", "other_tenant.txt", "borealis secret")

        service.add_documents(
            ["General company overview and team directory."],
            [{"document_id": d1, "file_name": "generic.txt", "owner_id": u1}],
        )
        service.add_documents(
            ["Borealis Cold Logistics SLA guarantees 99.5% temperature compliance."],
            [{"document_id": d2, "file_name": "contract_borealis.txt", "owner_id": u1}],
        )
        service.add_documents(
            ["Borealis Cold Logistics confidential pricing for tenant 2."],
            [{"document_id": d3, "file_name": "other_tenant.txt", "owner_id": u2}],
        )

        results = service.search_chunks("Borealis SLA temperature", k=2, owner_id=u1)
        assert results[0]["file_name"] == "contract_borealis.txt"
        assert all(r["file_name"] != "other_tenant.txt" for r in results)
