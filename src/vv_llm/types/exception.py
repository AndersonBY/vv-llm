from __future__ import annotations

import math
import sys
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from enum import Enum
from typing import TYPE_CHECKING, Any

from .._lazy import lazy_exports

if TYPE_CHECKING:
    from openai import APIConnectionError, APIStatusError

__getattr__, __dir__ = lazy_exports(__name__, {"APIConnectionError": "openai", "APIStatusError": "openai", "APITimeoutError": "openai"})


class ErrorKind(str, Enum):
    AUTHENTICATION = "authentication"
    RATE_LIMITED = "rate_limited"
    NETWORK = "network"
    TIMEOUT = "timeout"
    INVALID_REQUEST = "invalid_request"
    CONTEXT_LENGTH = "context_length"
    CONTENT_POLICY = "content_policy"
    MODEL_NOT_FOUND = "model_not_found"
    PROVIDER_INTERNAL = "provider_internal"
    SERIALIZATION = "serialization"
    CONFIGURATION = "configuration"
    UNKNOWN = "unknown"


class VvLlmError(Exception):
    def __init__(
        self,
        message: str,
        *,
        kind: ErrorKind = ErrorKind.UNKNOWN,
        provider: str | None = None,
        model: str | None = None,
        status_code: int | None = None,
        provider_code: str | None = None,
        retry_after: float | None = None,
        request_id: str | None = None,
        raw_body: str | None = None,
        source: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.provider = provider
        self.model = model
        self.status_code = status_code
        self.provider_code = provider_code
        self.retry_after = retry_after
        self.request_id = request_id
        self.raw_body = raw_body
        self.source = source

    @property
    def retryable(self) -> bool:
        return self.kind in {
            ErrorKind.RATE_LIMITED,
            ErrorKind.NETWORK,
            ErrorKind.TIMEOUT,
            ErrorKind.PROVIDER_INTERNAL,
        }


def classify_exception(
    exception: BaseException,
    *,
    provider: str | None = None,
    model: str | None = None,
) -> VvLlmError:
    if isinstance(exception, VvLlmError):
        return exception

    # Only an already loaded transport can have raised the exception.
    if "openai" in sys.modules:
        import openai

        if isinstance(exception, openai.APIStatusError):
            return _status_error(exception, provider, model)
        if isinstance(exception, openai.APIConnectionError):
            kind = ErrorKind.TIMEOUT if isinstance(exception, openai.APITimeoutError) else ErrorKind.NETWORK
            return VvLlmError(str(exception), kind=kind, provider=provider, model=model, source=exception)
    if "httpx2" in sys.modules:
        import httpx2

        if isinstance(exception, (httpx2.TimeoutException, httpx2.NetworkError)):
            kind = ErrorKind.TIMEOUT if isinstance(exception, httpx2.TimeoutException) else ErrorKind.NETWORK
            return VvLlmError(str(exception), kind=kind, provider=provider, model=model, source=exception)

    kind = ErrorKind.INVALID_REQUEST if isinstance(exception, (ValueError, TypeError)) else ErrorKind.UNKNOWN
    return VvLlmError(str(exception), kind=kind, provider=provider, model=model, source=exception)


def _status_error(exception: APIStatusError, provider: str | None, model: str | None) -> VvLlmError:
    status_code = int(exception.status_code)
    provider_code = _provider_code(exception.body)
    return VvLlmError(
        str(exception),
        kind=_status_error_kind(status_code, provider_code, str(exception)),
        provider=provider,
        model=model,
        status_code=status_code,
        provider_code=provider_code,
        retry_after=_retry_after(exception.response),
        request_id=exception.request_id,
        source=exception,
    )


def _provider_code(body: Any) -> str | None:
    if not isinstance(body, dict):
        return None
    error = body.get("error", body)
    if not isinstance(error, dict):
        return None
    code = error.get("code") or error.get("type")
    return str(code) if code is not None else None


def _status_error_kind(status_code: int, provider_code: str | None, message: str) -> ErrorKind:
    normalized = f"{provider_code or ''} {message}".lower()
    if status_code in {401, 403}:
        return ErrorKind.AUTHENTICATION
    if status_code == 404:
        return ErrorKind.MODEL_NOT_FOUND
    if status_code == 429:
        return ErrorKind.RATE_LIMITED
    if "context" in normalized and ("length" in normalized or "token" in normalized):
        return ErrorKind.CONTEXT_LENGTH
    if "content" in normalized and ("policy" in normalized or "filter" in normalized):
        return ErrorKind.CONTENT_POLICY
    if 400 <= status_code < 500:
        return ErrorKind.INVALID_REQUEST
    if status_code >= 500:
        return ErrorKind.PROVIDER_INTERNAL
    return ErrorKind.UNKNOWN


def _retry_after(response: Any, *, now: datetime | None = None) -> float | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None

    milliseconds = _nonnegative_number(headers.get("retry-after-ms"))
    if milliseconds is not None:
        return milliseconds / 1000.0

    value = headers.get("retry-after")
    if value is None:
        return None

    seconds = _nonnegative_number(value)
    if seconds is not None:
        return seconds

    try:
        retry_at = parsedate_to_datetime(str(value))
    except (TypeError, ValueError, OverflowError):
        return None
    if retry_at is None:
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)

    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return max(0.0, (retry_at - current).total_seconds())


def _nonnegative_number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return max(0.0, number)


__all__ = [
    "APIConnectionError",
    "APIStatusError",
    "ErrorKind",
    "VvLlmError",
    "classify_exception",
]
