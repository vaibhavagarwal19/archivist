from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    SerializerProtocol,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from sqlalchemy import delete, desc, select
from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.models.langgraph_checkpoint import (
    LangGraphCheckpoint,
    LangGraphCheckpointBlob,
    LangGraphCheckpointWrite,
)


class SQLAlchemyCheckpointSaver(BaseCheckpointSaver[str]):
    """Persistent LangGraph checkpointer backed by SQLAlchemy (SQLite or PostgreSQL).

    Replaces LangGraph's in-memory ``MemorySaver`` so interrupted HITL approval
    threads survive process restarts, deployments, and multi-worker setups.
    """

    def __init__(
        self,
        session_factory: Callable[[], Session] = SessionLocal,
        *,
        serde: SerializerProtocol | None = None,
    ) -> None:
        super().__init__(serde=serde)
        self._session_factory = session_factory

    def _load_blobs(
        self,
        db: Session,
        thread_id: str,
        checkpoint_ns: str,
        versions: ChannelVersions,
    ) -> dict[str, Any]:
        if not versions:
            return {}

        rows = db.scalars(
            select(LangGraphCheckpointBlob).where(
                LangGraphCheckpointBlob.thread_id == thread_id,
                LangGraphCheckpointBlob.checkpoint_ns == checkpoint_ns,
                LangGraphCheckpointBlob.channel.in_(list(versions.keys())),
            )
        ).all()
        by_key = {(row.channel, row.version): row for row in rows}
        channel_values: dict[str, Any] = {}
        for channel, version in versions.items():
            row = by_key.get((channel, str(version)))
            if row is not None and row.type != "empty" and row.blob is not None:
                channel_values[channel] = self.serde.loads_typed((row.type, row.blob))
        return channel_values

    def _build_tuple(
        self,
        db: Session,
        row: LangGraphCheckpoint,
    ) -> CheckpointTuple:
        checkpoint_data: Checkpoint = self.serde.loads_typed(
            (row.type or "msgpack", row.checkpoint)
        )
        metadata: CheckpointMetadata = self.serde.loads_typed(
            (row.metadata_type, row.metadata_blob)
        )
        writes = db.scalars(
            select(LangGraphCheckpointWrite)
            .where(
                LangGraphCheckpointWrite.thread_id == row.thread_id,
                LangGraphCheckpointWrite.checkpoint_ns == row.checkpoint_ns,
                LangGraphCheckpointWrite.checkpoint_id == row.checkpoint_id,
            )
            .order_by(LangGraphCheckpointWrite.idx)
        ).all()

        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": row.thread_id,
                    "checkpoint_ns": row.checkpoint_ns,
                    "checkpoint_id": row.checkpoint_id,
                }
            },
            checkpoint={
                **checkpoint_data,
                "channel_values": self._load_blobs(
                    db,
                    row.thread_id,
                    row.checkpoint_ns,
                    checkpoint_data.get("channel_versions", {}),
                ),
            },
            metadata=metadata,
            parent_config=(
                {
                    "configurable": {
                        "thread_id": row.thread_id,
                        "checkpoint_ns": row.checkpoint_ns,
                        "checkpoint_id": row.parent_checkpoint_id,
                    }
                }
                if row.parent_checkpoint_id
                else None
            ),
            pending_writes=[
                (
                    w.task_id,
                    w.channel,
                    self.serde.loads_typed((w.type or "msgpack", w.blob)),
                )
                for w in writes
            ],
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)

        with self._session_factory() as db:
            stmt = select(LangGraphCheckpoint).where(
                LangGraphCheckpoint.thread_id == thread_id,
                LangGraphCheckpoint.checkpoint_ns == checkpoint_ns,
            )
            if checkpoint_id:
                stmt = stmt.where(LangGraphCheckpoint.checkpoint_id == checkpoint_id)
            else:
                stmt = stmt.order_by(desc(LangGraphCheckpoint.checkpoint_id)).limit(1)

            row = db.scalars(stmt).first()
            if row is None:
                return None
            return self._build_tuple(db, row)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        with self._session_factory() as db:
            stmt = select(LangGraphCheckpoint)
            if config is not None:
                configurable = config.get("configurable", {})
                if "thread_id" in configurable:
                    stmt = stmt.where(
                        LangGraphCheckpoint.thread_id == str(configurable["thread_id"])
                    )
                if "checkpoint_ns" in configurable:
                    stmt = stmt.where(
                        LangGraphCheckpoint.checkpoint_ns == str(configurable["checkpoint_ns"])
                    )
                if checkpoint_id := get_checkpoint_id(config):
                    stmt = stmt.where(LangGraphCheckpoint.checkpoint_id == checkpoint_id)

            if before is not None and (before_id := get_checkpoint_id(before)):
                stmt = stmt.where(LangGraphCheckpoint.checkpoint_id < before_id)

            stmt = stmt.order_by(desc(LangGraphCheckpoint.checkpoint_id))
            if limit is not None and not filter:
                stmt = stmt.limit(limit)

            rows = db.scalars(stmt).all()
            yielded = 0
            for row in rows:
                tup = self._build_tuple(db, row)
                if filter and not all(tup.metadata.get(k) == v for k, v in filter.items()):
                    continue
                yield tup
                yielded += 1
                if limit is not None and yielded >= limit:
                    break

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        c = checkpoint.copy()
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        parent_checkpoint_id = config["configurable"].get("checkpoint_id")
        values: dict[str, Any] = c.pop("channel_values", {})  # type: ignore[misc]

        ckpt_type, ckpt_bytes = self.serde.dumps_typed(c)
        meta_type, meta_bytes = self.serde.dumps_typed(
            get_checkpoint_metadata(config, metadata)
        )

        with self._session_factory() as db:
            for channel, version in new_versions.items():
                if channel in values:
                    blob_type, blob_bytes = self.serde.dumps_typed(values[channel])
                else:
                    blob_type, blob_bytes = "empty", b""
                db.merge(
                    LangGraphCheckpointBlob(
                        thread_id=thread_id,
                        checkpoint_ns=checkpoint_ns,
                        channel=channel,
                        version=str(version),
                        type=blob_type,
                        blob=blob_bytes,
                    )
                )

            db.merge(
                LangGraphCheckpoint(
                    thread_id=thread_id,
                    checkpoint_ns=checkpoint_ns,
                    checkpoint_id=checkpoint["id"],
                    parent_checkpoint_id=(
                        str(parent_checkpoint_id) if parent_checkpoint_id else None
                    ),
                    type=ckpt_type,
                    checkpoint=ckpt_bytes,
                    metadata_type=meta_type,
                    metadata_blob=meta_bytes,
                )
            )
            db.commit()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(config["configurable"]["checkpoint_id"])

        with self._session_factory() as db:
            for idx, (channel, value) in enumerate(writes):
                mapped_idx = WRITES_IDX_MAP.get(channel, idx)
                if mapped_idx >= 0:
                    existing = db.get(
                        LangGraphCheckpointWrite,
                        (thread_id, checkpoint_ns, checkpoint_id, task_id, mapped_idx),
                    )
                    if existing is not None:
                        continue

                val_type, val_bytes = self.serde.dumps_typed(value)
                db.merge(
                    LangGraphCheckpointWrite(
                        thread_id=thread_id,
                        checkpoint_ns=checkpoint_ns,
                        checkpoint_id=checkpoint_id,
                        task_id=task_id,
                        idx=mapped_idx,
                        channel=channel,
                        type=val_type,
                        blob=val_bytes,
                        task_path=task_path,
                    )
                )
            db.commit()

    def delete_thread(self, thread_id: str) -> None:
        with self._session_factory() as db:
            db.execute(
                delete(LangGraphCheckpointWrite).where(
                    LangGraphCheckpointWrite.thread_id == thread_id
                )
            )
            db.execute(
                delete(LangGraphCheckpointBlob).where(
                    LangGraphCheckpointBlob.thread_id == thread_id
                )
            )
            db.execute(
                delete(LangGraphCheckpoint).where(
                    LangGraphCheckpoint.thread_id == thread_id
                )
            )
            db.commit()

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(
            self.put, config, checkpoint, metadata, new_versions
        )

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)
