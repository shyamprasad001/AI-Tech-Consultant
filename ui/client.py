"""Typed async HTTP gateway connecting the UI strictly to Task 1, Task 2, and Task 3 APIs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import httpx

from ui.config import UISettings


@dataclass(slots=True)
class ApiResult:
    """Normalized HTTP response wrapper exposing explicit errors and unavailability."""

    ok: bool
    status_code: int
    data: Any = None
    error_message: str | None = None
    unavailable: bool = False


class BackendGateway:
    """Async HTTP-only client talking to Task 1, Task 2, and Task 3 services."""

    def __init__(
        self,
        settings: UISettings,
        *,
        task1_transport: httpx.AsyncBaseTransport | None = None,
        task2_transport: httpx.AsyncBaseTransport | None = None,
        task3_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.transports = {
            "task1": task1_transport,
            "task2": task2_transport,
            "task3": task3_transport,
        }
        self.base_urls = {
            "task1": settings.task1_base_url or "http://127.0.0.1:8001",
            "task2": settings.task2_base_url or "http://127.0.0.1:8002",
            "task3": settings.task3_base_url or "http://127.0.0.1:8003",
        }
        self.labels = {
            "task1": "Knowledge service",
            "task2": "Inbox service",
            "task3": "Scope service",
        }

    async def request(
        self,
        service: str,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        request_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> ApiResult:
        """Execute an HTTP call to a backend service with explicit failure normalization."""
        base_url = self.base_urls[service]
        label = self.labels[service]
        headers = {"X-Request-ID": request_id or str(uuid4())}
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key

        try:
            async with httpx.AsyncClient(
                base_url=base_url,
                timeout=self.settings.ui_timeout_seconds,
                transport=self.transports[service],
            ) as client:
                resp = await client.request(
                    method=method,
                    url=path,
                    json=json_body,
                    params=params,
                    headers=headers,
                )
        except httpx.TimeoutException as exc:
            return ApiResult(
                ok=False,
                status_code=504,
                error_message=f"{label} unavailable: request timed out ({exc}).",
                unavailable=True,
            )
        except httpx.HTTPError as exc:
            return ApiResult(
                ok=False,
                status_code=503,
                error_message=f"{label} unavailable: {exc}",
                unavailable=True,
            )

        payload: Any = None
        try:
            payload = resp.json()
        except ValueError:
            payload = resp.text

        if resp.status_code >= 400:
            detail = ""
            if isinstance(payload, dict):
                detail = str(payload.get("detail") or payload.get("message") or payload)
            else:
                detail = str(payload or resp.reason_phrase)

            if resp.status_code in {502, 503, 504} and "unavailable" not in detail.lower():
                msg = f"{label} unavailable (HTTP {resp.status_code}): {detail}"
            else:
                msg = detail
            return ApiResult(
                ok=False,
                status_code=resp.status_code,
                data=payload,
                error_message=msg,
                unavailable=resp.status_code in {502, 503, 504},
            )

        return ApiResult(ok=True, status_code=resp.status_code, data=payload)

    async def service_health_summary(self, *, request_id: str | None = None) -> dict[str, dict[str, Any]]:
        """Query /health on Task 1, Task 2, and Task 3 for navigation status badges."""
        summary: dict[str, dict[str, Any]] = {}
        for key in ("task1", "task2", "task3"):
            res = await self.request(key, "GET", "/health", request_id=request_id)
            if res.ok and isinstance(res.data, dict):
                status_val = str(res.data.get("status", "ok"))
                summary[key] = {
                    "ok": status_val == "ok",
                    "status": status_val,
                    "detail": None,
                }
            else:
                summary[key] = {
                    "ok": False,
                    "status": "unavailable",
                    "detail": res.error_message or f"{self.labels[key]} unavailable",
                }
        return summary
