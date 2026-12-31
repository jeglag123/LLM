"""Application factory and lazy production ASGI entry point."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from ..agent.conversation import ConversationAgent
from ..agent.session_store import SessionStore
from .routes import router
from .schemas import ErrorResponse
from .services import Services

logger = logging.getLogger(__name__)
PROJECT_DIR = Path(__file__).resolve().parents[2]

_PUBLIC_ERRORS = {
    "conversation_not_found": "会话不存在",
    "memory_not_found": "记忆不存在",
    "archived_memory_not_found": "归档记忆不存在",
    "reserved_tag": "会话归属请使用 conversation_id",
    "empty_effective_weights": "至少一个开启信号需要正权重",
    "invalid_recall_counts": "召回次数必须是逗号分隔的非负整数",
    "chat_failed": "对话调用或写入失败",
    "distill_failed": "语义蒸馏失败",
    "evaluation_failed": "评测运行失败",
}


def public_error(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    """Encode the same sanitized error envelope across JSON endpoints."""
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status, headers=headers)


def create_app(
    agent: ConversationAgent | None = None,
    session_store: SessionStore | None = None,
    eval_dir: str | Path | None = None,
) -> FastAPI:
    """Create an app with optional injected dependencies and no import-time data I/O."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        active = agent if agent is not None else ConversationAgent()
        state = Services(
            agent=active,
            sessions=session_store if session_store is not None else SessionStore(),
            eval_dir=Path(eval_dir) if eval_dir is not None else PROJECT_DIR / "output" / "evaluations",
        )
        application.state.services = state
        try:
            yield
        finally:
            await active.flush_pending_writes()
            if state.evaluations:
                await asyncio.gather(*state.evaluations, return_exceptions=True)
            if agent is None and active._store is not None:
                close = getattr(active._store.client, "close", None)
                if close:
                    await asyncio.to_thread(close)

    application = FastAPI(
        title="LongMem Agent API", version="0.2.0", lifespan=lifespan,
        responses={
            404: {"model": ErrorResponse}, 422: {"model": ErrorResponse},
            500: {"model": ErrorResponse}, 502: {"model": ErrorResponse},
        },
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173",
                       "http://localhost:3000", "http://127.0.0.1:3000"],
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
        expose_headers=["X-Conversation-ID"],
    )

    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
        return public_error(422, "validation_error", "请求参数无效")

    @application.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException) -> JSONResponse:
        if isinstance(error.detail, str) and error.detail in _PUBLIC_ERRORS:
            return public_error(error.status_code, error.detail, _PUBLIC_ERRORS[error.detail], error.headers)
        if error.status_code == 404:
            return public_error(404, "not_found", "资源不存在")
        return public_error(error.status_code, "http_error", "请求未完成", error.headers)

    @application.exception_handler(Exception)
    async def unexpected_error(request: Request, error: Exception) -> JSONResponse:
        logger.error("API 请求失败 (%s)", type(error).__name__)
        return public_error(500, "internal_error", "服务暂时无法完成请求")

    application.include_router(router)
    return application


app = create_app()
