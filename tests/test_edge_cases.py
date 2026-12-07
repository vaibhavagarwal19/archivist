"""Edge-case regression tests covering bugs discovered during pre-production audit."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest
from sqlalchemy import select

from app.api.routes import chat as chat_routes
from app.db.session import SessionLocal
from app.models.conversation import ConversationMessage
from app.services.hybrid_retrieval import bm25_rank
from app.services.langgraph_agent import ActionPlan, LangGraphAgentService
from app.services.vector_store import VectorStoreService


class TestStructuredOutputRuntimeFallback:
    @pytest.mark.asyncio
    async def test_json_schema_runtime_error_falls_back_to_function_calling(self):
        """Providers like Groq can reject json_schema at ainvoke() time on open dicts."""
        service = LangGraphAgentService.__new__(LangGraphAgentService)
        attempted: list[str] = []

        class FakeStructured:
            def __init__(self, method: str) -> None:
                self.method = method

            async def ainvoke(self, messages):
                if self.method == "json_schema":
                    raise RuntimeError("400 Bad Request: additionalProperties must be false")
                return {
                    "raw": None,
                    "parsed": ActionPlan(should_execute_tools=False, reasoning="ok", steps=[]),
                    "parsing_error": None,
                }

        class FakeModel:
            def with_structured_output(self, schema, *, method="json_schema", include_raw=True):
                attempted.append(method)
                return FakeStructured(method)

            async def ainvoke(self, messages):
                attempted.append("raw_fallback")
                raise AssertionError("Should succeed via function_calling before raw fallback")

        service.model = FakeModel()
        result = await service._invoke_json_model(ActionPlan, "Plan actions.", "Hi")
        assert isinstance(result, ActionPlan)
        assert attempted == ["json_schema", "function_calling"]


class TestVectorStoreEdgeCases:
    def test_empty_texts_is_noop_on_faiss_and_pgvector(self):
        for backend in ("faiss", "pgvector"):
            svc = VectorStoreService.__new__(VectorStoreService)
            svc.backend = backend
            svc.index_path = Path(tempfile.mkdtemp()) / "index"
            svc.embeddings = None
            svc.add_documents([], [])

    def test_non_positive_k_and_blank_query_return_empty_list(self):
        svc = VectorStoreService.__new__(VectorStoreService)
        svc.backend = "faiss"
        svc._load_store = lambda: (_ for _ in ()).throw(AssertionError("Should not touch store"))

        assert svc.search_chunks("valid query", k=0) == []
        assert svc.search_chunks("valid query", k=-3) == []
        assert svc.search_chunks("   ", k=4) == []

    def test_bm25_handles_punctuation_only_query(self):
        candidates = [{"document_id": 1, "file_name": "a.txt", "content": "Policy text"}]
        assert bm25_rank("??? --- !!!", candidates) == []


class TestSSEPersistenceAndParserEdgeCases:
    def test_sse_persists_messages_before_done_event_is_consumed(
        self, client, auth_headers, monkeypatch
    ):
        """Conversation history must be committed before the client sees `done`."""

        class StubAgent:
            async def run_stream(self, query, **kwargs):
                yield {"event": "token", "data": {"token": "Saved reply."}}
                yield {
                    "event": "done",
                    "data": {
                        "thread_id": kwargs.get("thread_id") or "",
                        "intent": "general_chat",
                        "confidence": 0.9,
                        "intent_reason": "ok",
                        "answer": "Saved reply.",
                        "clarification_needed": False,
                        "candidate_documents": [],
                        "approval_required": False,
                        "pending_actions": [],
                        "context": [],
                        "plan": [],
                        "tool_calls": [],
                        "injection_flags": [],
                        "usage": {},
                    },
                }

        monkeypatch.setattr(chat_routes, "get_agent_service", lambda: StubAgent())
        response = client.post(
            "/api/v1/chat/stream",
            headers=auth_headers,
            json={"query": "Persist me", "use_rag": False, "thread_id": "sse-persist-1"},
        )
        assert response.status_code == 200

        with SessionLocal() as db:
            rows = list(
                db.scalars(
                    select(ConversationMessage)
                    .where(ConversationMessage.thread_id == "sse-persist-1")
                    .order_by(ConversationMessage.id)
                )
            )
        assert [(r.role, r.content) for r in rows] == [
            ("user", "Persist me"),
            ("assistant", "Saved reply."),
        ]

    def test_streamlit_sse_parser_tolerates_comments_and_malformed_json(self):
        sys.path.insert(0, "frontend")
        from streamlit_app import iter_sse_events

        lines = [
            ": keepalive heartbeat",
            "event: token",
            'data: {"token": "Hi"}',
            "",
            "event: status",
            "data: not-valid-json",
            "",
        ]
        events = list(iter_sse_events(iter(lines)))
        assert events == [
            ("token", {"token": "Hi"}),
            ("status", {"raw": "not-valid-json"}),
        ]
