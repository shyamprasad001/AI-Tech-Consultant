"""Request correlation ID context, HTTP middleware, and structured JSON logging for Task 3."""

from __future__ import annotations

from contextvars import ContextVar
import json
import logging
import time
from uuid import uuid4

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

_request_id_var: ContextVar[str | None] = ContextVar("task3_request_id", default=None)
logger = logging.getLogger("task3.observability")


def get_current_request_id() -> str | None:
    """Return the active correlation/request ID for the current async context."""
    return _request_id_var.get()


class RequestCorrelationMiddleware(BaseHTTPMiddleware):
    """Propagate or assign `X-Request-ID` across requests and emit structured access logs."""

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        incoming_id = request.headers.get("X-Request-ID")
        request_id = incoming_id.strip() if incoming_id and incoming_id.strip() else str(uuid4())
        token = _request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            _request_id_var.reset(token)

        response.headers["X-Request-ID"] = request_id
        logger.info(
            json.dumps(
                {
                    "service": "task3-meeting-to-scope",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                }
            )
        )
        return response
