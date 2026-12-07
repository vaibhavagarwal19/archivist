"""Tests for persistent SQLAlchemy-backed LangGraph checkpointing."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from sqlalchemy import func, select

from app.db.session import SessionLocal
from app.models.langgraph_checkpoint import (
    LangGraphCheckpoint,
    LangGraphCheckpointBlob,
    LangGraphCheckpointWrite,
)
from app.models.user import User
from app.services.checkpoint_saver import SQLAlchemyCheckpointSaver
from app.services.langgraph_agent import LangGraphAgentService


class _ApprovalScriptedModel:
    def __init__(self, *, action_tool: str = "create_ticket") -> None:
        self._action_tool = action_tool

    async def ainvoke(self, messages):
        system = messages[0].content
        if "Classify the user's request" in system:
            return SimpleNamespace(
                content='{"intent":"workflow","reason":"Action requested","confidence":0.95}'
            )
        if "Decide whether internal document retrieval" in system:
            return SimpleNamespace(
                content='{"should_retrieve":false,"reason":"Direct workflow action"}'
            )
        if "Plan internal assistant actions" in system:
            return SimpleNamespace(
                content=(
                    '{"should_execute_tools":true,"reasoning":"Create ticket requested",'
                    f'"steps":[{{"tool_name":"{self._action_tool}",'
                    '"args":{"team":"ops","issue":"Payroll outage","priority":"high"},'
                    '"rationale":"Escalate payroll outage"}]}}'
                )
            )
        return SimpleNamespace(content="Ticket has been created for the ops team.")


class _DummyVectorStore:
    def search_chunks(self, *args, **kwargs):
        return []


def _patch_agent_deps(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.services.langgraph_agent.get_langchain_chat_model",
        lambda **kwargs: _ApprovalScriptedModel(),
    )
    monkeypatch.setattr(
        "app.services.langgraph_agent.VectorStoreService",
        lambda *args, **kwargs: _DummyVectorStore(),
    )


def _create_user() -> int:
    with SessionLocal() as db:
        user = User(
            email="persist-test@example.com",
            full_name="Persist Tester",
            hashed_password="hashed-password",
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        return user.id


def test_hitl_approval_survives_agent_restart(monkeypatch) -> None:
    """An interrupted HITL run can be resumed by a brand-new agent instance."""
    user_id = _create_user()
    _patch_agent_deps(monkeypatch)

    first_agent = LangGraphAgentService()
    paused = asyncio.run(
        first_agent.run(
            "Create a high priority ticket for payroll outage",
            use_rag=False,
            user_id=user_id,
            thread_id="restart-thread-1",
        )
    )
    assert paused.approval_required is True
    assert [a.tool_name for a in paused.pending_actions] == ["create_ticket"]

    # Simulate a server restart / different worker by instantiating a fresh service
    # that shares only the database, not any in-memory state.
    restarted_agent = LangGraphAgentService()
    resumed = asyncio.run(
        restarted_agent.resume_approval(
            user_id=user_id,
            thread_id="restart-thread-1",
            approved=True,
        )
    )
    assert resumed.approval_required is False
    assert [call.name for call in resumed.tool_calls] == ["get_data", "create_ticket"]
    assert "ops team" in resumed.answer


def test_hitl_rejection_survives_agent_restart(monkeypatch) -> None:
    """Rejecting an interrupted run on a new agent instance skips side-effecting tools."""
    user_id = _create_user()
    _patch_agent_deps(monkeypatch)

    first_agent = LangGraphAgentService()
    paused = asyncio.run(
        first_agent.run(
            "Create a high priority ticket for payroll outage",
            use_rag=False,
            user_id=user_id,
            thread_id="restart-thread-2",
        )
    )
    assert paused.approval_required is True

    restarted_agent = LangGraphAgentService()
    rejected = asyncio.run(
        restarted_agent.resume_approval(
            user_id=user_id,
            thread_id="restart-thread-2",
            approved=False,
            note="Handled manually",
        )
    )
    assert rejected.approval_required is False
    assert [call.name for call in rejected.tool_calls] == ["get_data"]


def test_delete_thread_cleans_up_all_checkpoint_tables(monkeypatch) -> None:
    user_id = _create_user()
    _patch_agent_deps(monkeypatch)

    agent = LangGraphAgentService()
    asyncio.run(
        agent.run(
            "Create a high priority ticket for payroll outage",
            use_rag=False,
            user_id=user_id,
            thread_id="cleanup-thread",
        )
    )

    full_thread_id = f"user-{user_id}:cleanup-thread"
    saver = SQLAlchemyCheckpointSaver()
    saver.delete_thread(full_thread_id)

    with SessionLocal() as db:
        ckpt_count = db.scalar(
            select(func.count())
            .select_from(LangGraphCheckpoint)
            .where(LangGraphCheckpoint.thread_id == full_thread_id)
        )
        blob_count = db.scalar(
            select(func.count())
            .select_from(LangGraphCheckpointBlob)
            .where(LangGraphCheckpointBlob.thread_id == full_thread_id)
        )
        write_count = db.scalar(
            select(func.count())
            .select_from(LangGraphCheckpointWrite)
            .where(LangGraphCheckpointWrite.thread_id == full_thread_id)
        )
        assert ckpt_count == 0
        assert blob_count == 0
        assert write_count == 0
