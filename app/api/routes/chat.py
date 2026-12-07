import json
from collections.abc import AsyncIterator
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.db.session import get_db
from app.models.user import User
from app.schemas.chat import ApprovalDecisionRequest, ChatRequest, ChatResponse
from app.services.conversation_service import ConversationService, new_thread_id
from app.services.langgraph_agent import LangGraphAgentService

router = APIRouter(prefix="/chat")


@lru_cache(maxsize=1)
def get_agent_service() -> LangGraphAgentService:
    """Build the agent once per process.

    Constructing it compiles the LangGraph, instantiates the chat model and
    loads the embedding model, so doing it per request added avoidable latency
    to every message. The service holds no per-request state - the caller's
    identity is passed into run() - so a single instance is safe to share.
    """
    return LangGraphAgentService()


def _format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("", response_model=ChatResponse)
async def chat_with_agent(
    payload: ChatRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChatResponse:
    conversations = ConversationService()
    thread_id = payload.thread_id or new_thread_id()

    # History is loaded server-side and scoped to the caller, so a client
    # cannot inject turns it never had by editing the request body.
    history = conversations.recent_messages(db, current_user, thread_id)

    response = await get_agent_service().run(
        payload.query,
        use_rag=payload.use_rag,
        user_id=current_user.id,
        document_id=payload.document_id,
        history=history,
        thread_id=thread_id,
    )
    response.thread_id = thread_id

    conversations.append(db, current_user, thread_id, "user", payload.query)
    if not response.approval_required:
        conversations.append(db, current_user, thread_id, "assistant", response.answer)
    return response


@router.post("/stream")
async def stream_chat_with_agent(
    payload: ChatRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> StreamingResponse:
    """Stream agent progress and response tokens over Server-Sent Events (SSE)."""
    conversations = ConversationService()
    thread_id = payload.thread_id or new_thread_id()
    history = conversations.recent_messages(db, current_user, thread_id)

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for item in get_agent_service().run_stream(
                payload.query,
                use_rag=payload.use_rag,
                user_id=current_user.id,
                document_id=payload.document_id,
                history=history,
                thread_id=thread_id,
            ):
                event_name = item["event"]
                data = item["data"]
                if event_name in {"done", "approval_required"}:
                    data["thread_id"] = thread_id
                    # Persist BEFORE yielding the terminal SSE event so history is
                    # committed even if the client disconnects immediately on `done`
                    # or fires an immediate follow-up / approve call.
                    conversations.append(db, current_user, thread_id, "user", payload.query)
                    if event_name == "done":
                        conversations.append(
                            db,
                            current_user,
                            thread_id,
                            "assistant",
                            str(data.get("answer", "")),
                        )
                yield _format_sse(event_name, data)
        except Exception as exc:
            yield _format_sse("error", {"detail": str(exc)})
            return

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/{thread_id}/approve", response_model=ChatResponse)
async def approve_pending_actions(
    thread_id: str,
    payload: ApprovalDecisionRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChatResponse:
    try:
        response = await get_agent_service().resume_approval(
            user_id=current_user.id,
            thread_id=thread_id,
            approved=payload.approved,
            note=payload.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    response.thread_id = thread_id
    ConversationService().append(db, current_user, thread_id, "assistant", response.answer)
    return response


@router.delete("/{thread_id}", status_code=204)
async def clear_conversation(
    thread_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> None:
    ConversationService().clear(db, current_user, thread_id)
