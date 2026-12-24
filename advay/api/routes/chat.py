"""Public session-scoped FastAPI v1 routes for ADVAY Conversational Intelligence."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from advay.intelligence.intake import validate_answer
from advay.api.rate_limit import SlidingWindowRateLimiter
from advay.conversation.session import SessionRecord
from advay.conversation_store.repository import SessionRepository
from advay.intelligence.orchestrator import ChatTurnResult, ConversationOrchestrator
from advay.safety.privacy import redact_sensitive_text

_session_bearer = HTTPBearer(auto_error=False)


class CreateSessionRequest(BaseModel):
    title: str = Field(default="New conversation", max_length=80)


class CreateSessionResponse(BaseModel):
    session_id: str
    owner_token: str
    session: SessionRecord


class StructuredAnswer(BaseModel):
    question_id: str = Field(..., max_length=64)
    value: str = Field(..., max_length=200)


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=4000)
    locale: str = Field(default="en-IN", max_length=20)
    structured_answer: StructuredAnswer | None = None


class FeedbackRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    response_id: str | None = Field(default=None, max_length=128)
    rating: Literal["helpful", "not_helpful", "safety_concern"]
    comment: str | None = Field(default=None, max_length=500)


class RenameSessionRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=80)


def _extract_bearer(
    credentials: HTTPAuthorizationCredentials | None = Depends(_session_bearer),  # noqa: B008
) -> str | None:
    if credentials is None or credentials.scheme.lower() != "bearer":
        return None
    return credentials.credentials


def build_chat_router(
    *,
    repository: SessionRepository,
    orchestrator: ConversationOrchestrator,
    session_limiter: SlidingWindowRateLimiter,
    ip_limiter: SlidingWindowRateLimiter,
) -> APIRouter:
    """Build `/api/v1` router using per-session bearer ownership (never shared token)."""
    router = APIRouter(prefix="/api/v1", tags=["conversation"])

    def _enforce_rate_limit(request: Request, session_id: str | None = None) -> None:
        client_host = request.client.host if request.client is not None else "unknown"
        if not ip_limiter.allow(f"ip:{client_host}"):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please wait before sending more requests.",
            )
        if session_id and not session_limiter.allow(f"sess:{session_id}"):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Session message rate limit exceeded. Please wait briefly.",
            )

    def _authorize_session(session_id: str, owner_token: str | None) -> SessionRecord:
        if not owner_token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing session owner Bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        session = repository.get_session_if_authorized(session_id, owner_token)
        if session is None:
            # Uniform 403 prevents probing which session IDs exist
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied for this session.",
            )
        return session

    @router.get("/health")
    def api_v1_health() -> dict[str, Any]:
        provider = orchestrator.llm_provider
        return {
            "status": "ok",
            "engine": "advay",
            "version": "2.0.0-prototype",
            "experimental_research_only": True,
            "llm_provider_configured": provider is not None,
            "llm_provider": provider.provider_name if provider is not None else None,
            "knowledge_version": orchestrator.retriever.knowledge_version,
            "conversational_models": orchestrator.ml_registry.metadata(),
        }

    @router.post(
        "/sessions",
        response_model=CreateSessionResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def create_session(
        payload: CreateSessionRequest,
        request: Request,
    ) -> CreateSessionResponse:
        _enforce_rate_limit(request)
        record, owner_token = repository.create_session(title=payload.title.strip() or "New chat")
        return CreateSessionResponse(
            session_id=record.session_id,
            owner_token=owner_token,
            session=record,
        )

    @router.get("/sessions/{session_id}", response_model=SessionRecord)
    def get_session(
        session_id: str,
        owner_token: str | None = Depends(_extract_bearer),
    ) -> SessionRecord:
        return _authorize_session(session_id, owner_token)

    @router.patch("/sessions/{session_id}", response_model=SessionRecord)
    def rename_session(
        session_id: str,
        payload: RenameSessionRequest,
        owner_token: str | None = Depends(_extract_bearer),
    ) -> SessionRecord:
        session = _authorize_session(session_id, owner_token)
        session.title = payload.title.strip()[:80]
        repository.save_session(session)
        return session

    @router.delete("/sessions/{session_id}")
    def delete_session(
        session_id: str,
        owner_token: str | None = Depends(_extract_bearer),
    ) -> dict[str, Any]:
        _authorize_session(session_id, owner_token)
        deleted = repository.delete_session_if_authorized(session_id, owner_token)
        return {"deleted": deleted, "session_id": session_id}

    @router.post("/chat", response_model=ChatTurnResult)
    async def chat(
        payload: ChatRequest,
        request: Request,
        owner_token: str | None = Depends(_extract_bearer),
    ) -> ChatTurnResult:
        _enforce_rate_limit(request, session_id=payload.session_id)
        session = _authorize_session(payload.session_id, owner_token)
        cleaned = payload.message.strip()
        if not cleaned:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Message must not be blank.",
            )
        answer = payload.structured_answer
        if answer is not None:
            try:
                cleaned = validate_answer(
                    session.pending_question, answer.question_id, answer.value.strip()
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        return await orchestrator.process_turn(session=session, user_message=cleaned)

    @router.post("/chat/stream")
    async def chat_stream(
        payload: ChatRequest,
        request: Request,
        owner_token: str | None = Depends(_extract_bearer),
    ) -> StreamingResponse:
        _enforce_rate_limit(request, session_id=payload.session_id)
        session = _authorize_session(payload.session_id, owner_token)
        cleaned = payload.message.strip()
        if not cleaned:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Message must not be blank.",
            )
        answer = payload.structured_answer
        if answer is not None:
            try:
                cleaned = validate_answer(
                    session.pending_question, answer.question_id, answer.value.strip()
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        async def event_gen() -> AsyncIterator[str]:
            async for item in orchestrator.stream_turn_events(
                session=session, user_message=cleaned
            ):
                event_name = item["event"]
                data_json = json.dumps(item["data"])
                yield f"event: {event_name}\ndata: {data_json}\n\n"

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @router.post("/feedback")
    def submit_feedback(
        payload: FeedbackRequest,
        request: Request,
        owner_token: str | None = Depends(_extract_bearer),
    ) -> dict[str, Any]:
        _enforce_rate_limit(request, session_id=payload.session_id)
        _authorize_session(payload.session_id, owner_token)
        comment_safe: str | None = None
        if payload.comment:
            comment_safe, _ = redact_sensitive_text(payload.comment.strip())
        feedback_id = repository.save_feedback(
            session_id=payload.session_id,
            rating=payload.rating,
            response_id=payload.response_id,
            comment=comment_safe,
        )
        return {"recorded": True, "feedback_id": feedback_id}

    return router
