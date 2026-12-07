from __future__ import annotations

import math
import shutil
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain.docstore.document import Document as LCDocument
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings
from sqlalchemy import delete, select

from app.core.config import get_settings
from app.core.exceptions import ServiceConfigurationError
from app.db.session import SessionLocal
from app.models.document_chunk import DocumentChunk
from app.services.hybrid_retrieval import (
    bm25_rank,
    reciprocal_rank_fusion,
    rerank_candidates,
)


def build_embeddings(settings=None):
    """Construct the configured embedding backend.

    Embeddings are deliberately independent of the chat provider: the default
    chat provider (Groq) exposes no embeddings endpoint, so reusing its
    base URL and key - as this used to - could never work.
    """
    settings = settings or get_settings()
    provider = settings.embedding_provider.lower()

    if provider == "fastembed":
        # Runs a small quantised ONNX model in-process. No API key, no network
        # call, and identical behaviour locally and in a container.
        return FastEmbedEmbeddings(model_name=settings.embedding_model)

    if provider == "ollama":
        return OllamaEmbeddings(
            model=settings.embedding_model,
            base_url=settings.embedding_base_url or settings.ollama_base_url,
        )

    api_key = settings.embedding_api_key.strip() or settings.llm_api_key.strip()
    if not api_key:
        raise ServiceConfigurationError(
            f"Embedding provider is set to hosted '{settings.embedding_provider}', but no API key is "
            "configured. Set EMBEDDING_API_KEY in .env, or use EMBEDDING_PROVIDER=fastembed to run "
            "embeddings locally with no key."
        )
    return OpenAIEmbeddings(
        api_key=api_key,
        model=settings.embedding_model,
        base_url=settings.embedding_base_url or None,
    )


@lru_cache(maxsize=1)
def get_embeddings():
    """Build the embedding backend once per process.

    fastembed loads ONNX weights on construction (~2.7s). Services are
    instantiated per request, so without this cache every upload and every
    retrieval paid that cost again.
    """
    return build_embeddings(get_settings())


def resolve_vector_backend(settings=None, explicit_backend: str | None = None) -> str:
    """Resolve the active vector store backend ('pgvector' or 'faiss').

    'auto' selects pgvector when connected to PostgreSQL and falls back to
    FAISS on SQLite (offline tests, local SQLite dev, and throwaway evals).
    """
    settings = settings or get_settings()
    configured = (explicit_backend or settings.vector_store_backend or "auto").strip().lower()
    if configured in {"pgvector", "faiss"}:
        return configured
    if configured == "auto":
        return "pgvector" if settings.database_url.startswith("postgresql") else "faiss"
    raise ValueError(
        f"Unsupported VECTOR_STORE_BACKEND '{configured}'. Expected 'auto', 'pgvector', or 'faiss'."
    )


def _cosine_distance(a: list[float], b: list[float]) -> float:
    """Fallback cosine distance used only when pgvector queries run against SQLite in tests."""
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    return 1.0 - (dot / (norm_a * norm_b))


# Serialize in-process reads/writes to the local FAISS files so concurrent
# uploads, deletes, and searches do not race on disk.
_INDEX_LOCK = threading.RLock()


class VectorStoreService:
    def __init__(
        self,
        backend: str | None = None,
        *,
        hybrid_enabled: bool | None = None,
        reranker_enabled: bool | None = None,
    ) -> None:
        settings = get_settings()
        self.backend = resolve_vector_backend(settings, explicit_backend=backend)
        self.hybrid_enabled = (
            settings.hybrid_search_enabled if hybrid_enabled is None else hybrid_enabled
        )
        self.reranker_enabled = (
            settings.reranker_enabled if reranker_enabled is None else reranker_enabled
        )
        self.reranker_model = settings.reranker_model
        self.candidate_k = settings.retrieval_candidate_k
        self.index_path = Path(settings.faiss_index_path)
        if self.backend == "faiss":
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.embeddings = get_embeddings()

    @property
    def _active_backend(self) -> str:
        # Tests occasionally monkeypatch __init__ to a no-op and stub _load_store.
        # Defaulting to 'faiss' when self.backend was never initialised keeps
        # those unit tests working without modification.
        return getattr(self, "backend", "faiss")

    # ------------------------------------------------------------------
    # FAISS backend helpers
    # ------------------------------------------------------------------
    def _load_store(self) -> FAISS | None:
        if not self.index_path.exists():
            return None
        return FAISS.load_local(
            folder_path=str(self.index_path),
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True,
        )

    def _faiss_add_documents(self, texts: list[str], metadatas: list[dict]) -> None:
        documents = [
            LCDocument(page_content=text, metadata=metadata)
            for text, metadata in zip(texts, metadatas, strict=False)
        ]
        with _INDEX_LOCK:
            store = self._load_store()
            if store is None:
                store = FAISS.from_documents(documents, self.embeddings)
            else:
                store.add_documents(documents)
            store.save_local(str(self.index_path))

    def _faiss_delete_document(self, document_id: int) -> int:
        with _INDEX_LOCK:
            store = self._load_store()
            if store is None:
                return 0

            doomed = [
                docstore_id
                for docstore_id in store.index_to_docstore_id.values()
                if str(getattr(store.docstore.search(docstore_id), "metadata", {}).get("document_id", ""))
                == str(document_id)
            ]
            if not doomed:
                return 0

            store.delete(doomed)
            store.save_local(str(self.index_path))
            return len(doomed)

    def _faiss_search_chunks(
        self,
        query: str,
        k: int = 4,
        owner_id: int | None = None,
        document_id: int | None = None,
        *,
        use_hybrid: bool = False,
        candidate_k: int = 16,
    ) -> list[dict[str, Any]]:
        fetch_limit = max(k, candidate_k) if use_hybrid else k

        with _INDEX_LOCK:
            store = self._load_store()
            if store is None:
                return []

            # Filtering has to happen inside the search, not after it. Fetching the
            # global top-N and then discarding other users' chunks returned nothing
            # whenever a caller's documents fell outside that global window.
            def matches(metadata: dict) -> bool:
                if owner_id is not None and str(metadata.get("owner_id", "")) != str(owner_id):
                    return False
                if document_id is not None and str(metadata.get("document_id", "")) != str(document_id):
                    return False
                return True

            raw_results = store.similarity_search_with_score(
                query,
                k=fetch_limit,
                filter=matches,
                # Widen the candidate pool the filter is applied to; without this
                # FAISS still only considers its own small default window.
                fetch_k=max(fetch_limit * 25, 100),
            )
            dense_results = [
                {
                    "document_id": int(doc.metadata.get("document_id", 0) or 0),
                    "file_name": doc.metadata.get("file_name", "unknown"),
                    "content": doc.page_content,
                    "score": float(score),
                }
                for doc, score in raw_results
            ][:fetch_limit]

            if not use_hybrid:
                return dense_results[:k]

            # Gather all tenant-scoped chunks from the FAISS docstore for BM25.
            docstore_pool: list[dict[str, Any]] = []
            index_map = getattr(store, "index_to_docstore_id", None)
            docstore = getattr(store, "docstore", None)
            if index_map and docstore is not None:
                for docstore_id in index_map.values():
                    doc = docstore.search(docstore_id)
                    metadata = getattr(doc, "metadata", None)
                    if not isinstance(metadata, dict) or not matches(metadata):
                        continue
                    docstore_pool.append(
                        {
                            "document_id": int(metadata.get("document_id", 0) or 0),
                            "file_name": metadata.get("file_name", "unknown"),
                            "content": getattr(doc, "page_content", ""),
                            "score": 0.0,
                        }
                    )

        if not docstore_pool:
            return dense_results[:fetch_limit]

        lexical_results = bm25_rank(query, docstore_pool, top_k=fetch_limit)
        return reciprocal_rank_fusion(
            dense_results,
            lexical_results,
            top_k=fetch_limit,
        )

    # ------------------------------------------------------------------
    # pgvector (PostgreSQL) backend helpers
    # ------------------------------------------------------------------
    def _pg_add_documents(self, texts: list[str], metadatas: list[dict]) -> None:
        if not texts:
            return
        vectors = self.embeddings.embed_documents(texts)
        rows = [
            DocumentChunk(
                document_id=int(meta["document_id"]),
                owner_id=int(meta["owner_id"]),
                file_name=str(meta.get("file_name", "unknown")),
                chunk_index=idx,
                content=text,
                embedding=[float(v) for v in vector],
            )
            for idx, (text, meta, vector) in enumerate(zip(texts, metadatas, vectors, strict=False))
        ]
        with SessionLocal() as db:
            db.add_all(rows)
            db.commit()

    def _pg_delete_document(self, document_id: int) -> int:
        with SessionLocal() as db:
            result = db.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
            db.commit()
            return int(result.rowcount or 0)

    def _pg_clear(self, owner_id: int | None = None) -> int:
        with SessionLocal() as db:
            stmt = delete(DocumentChunk)
            if owner_id is not None:
                stmt = stmt.where(DocumentChunk.owner_id == owner_id)
            result = db.execute(stmt)
            db.commit()
            return int(result.rowcount or 0)

    def _pg_search_chunks(
        self,
        query: str,
        k: int = 4,
        owner_id: int | None = None,
        document_id: int | None = None,
        *,
        use_hybrid: bool = False,
        candidate_k: int = 16,
    ) -> list[dict[str, Any]]:
        fetch_limit = max(k, candidate_k) if use_hybrid else k
        query_vector = [float(v) for v in self.embeddings.embed_query(query)]

        with SessionLocal() as db:
            dialect_name = db.bind.dialect.name if db.bind is not None else ""
            if dialect_name == "postgresql":
                distance_expr = DocumentChunk.embedding.cosine_distance(query_vector)
                stmt = select(DocumentChunk, distance_expr.label("distance"))
                if owner_id is not None:
                    stmt = stmt.where(DocumentChunk.owner_id == owner_id)
                if document_id is not None:
                    stmt = stmt.where(DocumentChunk.document_id == document_id)
                stmt = stmt.order_by(distance_expr.asc()).limit(fetch_limit)
                rows = db.execute(stmt).all()
                dense_results = [
                    {
                        "document_id": int(chunk.document_id),
                        "file_name": chunk.file_name,
                        "content": chunk.content,
                        "score": float(distance),
                    }
                    for chunk, distance in rows
                ]
            else:
                # SQLite fallback when pgvector backend is explicitly exercised in tests.
                stmt = select(DocumentChunk)
                if owner_id is not None:
                    stmt = stmt.where(DocumentChunk.owner_id == owner_id)
                if document_id is not None:
                    stmt = stmt.where(DocumentChunk.document_id == document_id)
                chunks = list(db.scalars(stmt))
                scored = [
                    (chunk, _cosine_distance(query_vector, chunk.embedding))
                    for chunk in chunks
                ]
                scored.sort(key=lambda item: item[1])
                dense_results = [
                    {
                        "document_id": int(chunk.document_id),
                        "file_name": chunk.file_name,
                        "content": chunk.content,
                        "score": float(distance),
                    }
                    for chunk, distance in scored[:fetch_limit]
                ]

            if not use_hybrid:
                return dense_results[:k]

            # Tenant-scoped lexical pool for BM25 fusion.
            lexical_stmt = select(
                DocumentChunk.document_id,
                DocumentChunk.file_name,
                DocumentChunk.content,
            )
            if owner_id is not None:
                lexical_stmt = lexical_stmt.where(DocumentChunk.owner_id == owner_id)
            if document_id is not None:
                lexical_stmt = lexical_stmt.where(DocumentChunk.document_id == document_id)
            lexical_rows = db.execute(lexical_stmt.limit(2000)).all()

        lexical_pool = [
            {
                "document_id": int(doc_id),
                "file_name": file_name,
                "content": content,
                "score": 0.0,
            }
            for doc_id, file_name, content in lexical_rows
        ]
        if not lexical_pool:
            return dense_results[:fetch_limit]

        lexical_results = bm25_rank(query, lexical_pool, top_k=fetch_limit)
        return reciprocal_rank_fusion(
            dense_results,
            lexical_results,
            top_k=fetch_limit,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------
    def add_documents(self, texts: list[str], metadatas: list[dict]) -> None:
        if not texts:
            return
        if self._active_backend == "pgvector":
            self._pg_add_documents(texts, metadatas)
            return
        self._faiss_add_documents(texts, metadatas)

    def delete_document(self, document_id: int) -> int:
        """Remove every chunk belonging to one document. Returns the count.

        Without this, deleting a document would leave its text retrievable -
        and quotable in answers - long after the user removed it.
        """
        if self._active_backend == "pgvector":
            return self._pg_delete_document(document_id)
        return self._faiss_delete_document(document_id)

    def clear(self, owner_id: int | None = None) -> int:
        """Remove all stored chunks (or only one owner's chunks on pgvector)."""
        if self._active_backend == "pgvector":
            return self._pg_clear(owner_id=owner_id)
        with _INDEX_LOCK:
            if self.index_path.exists():
                shutil.rmtree(self.index_path)
                return 1
        return 0

    def search_chunks(
        self,
        query: str,
        k: int = 4,
        owner_id: int | None = None,
        document_id: int | None = None,
        *,
        use_hybrid: bool | None = None,
        use_reranker: bool | None = None,
    ) -> list[dict[str, Any]]:
        if k <= 0 or not (query or "").strip():
            return []
        # Default to False when tests monkeypatch __init__ to a no-op so
        # unit tests stubbing _load_store keep deterministic dense behaviour.
        hybrid = getattr(self, "hybrid_enabled", False) if use_hybrid is None else use_hybrid
        rerank = getattr(self, "reranker_enabled", False) if use_reranker is None else use_reranker
        candidate_k = max(k, getattr(self, "candidate_k", 16)) if (hybrid or rerank) else k
        reranker_model = getattr(self, "reranker_model", "Xenova/ms-marco-MiniLM-L-6-v2")

        if self._active_backend == "pgvector":
            candidates = self._pg_search_chunks(
                query,
                k=candidate_k,
                owner_id=owner_id,
                document_id=document_id,
                use_hybrid=hybrid,
                candidate_k=candidate_k,
            )
        else:
            candidates = self._faiss_search_chunks(
                query,
                k=candidate_k,
                owner_id=owner_id,
                document_id=document_id,
                use_hybrid=hybrid,
                candidate_k=candidate_k,
            )

        if rerank and len(candidates) > 1:
            return rerank_candidates(
                query,
                candidates,
                top_k=k,
                model_name=reranker_model,
            )
        return candidates[:k]
