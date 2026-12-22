"""Anthropic Messages over httpx2, including Vertex and Bedrock routing."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import dataclass
from urllib.parse import quote
from typing import TYPE_CHECKING

import httpx2

from ..types._anthropic import ANTHROPIC_NOT_GIVEN, AnthropicNotGiven
from ..types.exception import VvLlmError, _provider_code, _retry_after, _status_error_kind
from ..types.llm_parameters import EndpointSetting
from ..utilities.gcp_token import get_token_with_cache
from ..utilities.retry_executor import RetryPolicy, execute_with_retry, execute_with_retry_async

if TYPE_CHECKING:
    from httpx2._types import QueryParamTypes


_VERSION = "2026-10-21"
_TIMEOUT = httpx2.Timeout(600, connect=5)
_RETRY = RetryPolicy()


@dataclass(frozen=True)
class Request:
    body: dict | None
    headers: Mapping[str, str] | None = None
    query: QueryParamTypes | None = None
    timeout: httpx2.Timeout | float | None | AnthropicNotGiven = ANTHROPIC_NOT_GIVEN
    count_tokens: bool = False

    @property
    def stream(self) -> bool:
        return self.body is not None and self.body.get("stream") is True


def _segment(value: str) -> str:
    if not value or value in (".", ".."):
        raise ValueError("Invalid empty or relative path segment")
    return quote(value, safe=":@")


def _vertex(endpoint: EndpointSetting, body: dict, headers: httpx2.Headers, count_tokens: bool) -> str:
    credentials = endpoint.credentials
    if credentials is None:
        raise ValueError("Anthropic Vertex endpoint requires credentials")
    region = endpoint.region or os.environ.get("CLOUD_ML_REGION")
    project = credentials.get("quota_project_id") or credentials.get("project_id") or os.environ.get("ANTHROPIC_VERTEX_PROJECT_ID")
    if not region or not project:
        raise ValueError("Anthropic Vertex requires a region and project ID")
    token, expires = get_token_with_cache(credentials=credentials, proxy=endpoint.proxy, cached_token=endpoint.access_token, cached_expires_at=endpoint.access_token_expires_at)
    endpoint.access_token, endpoint.access_token_expires_at = token, expires
    headers["Authorization"] = f"Bearer {token}"
    # Custom gateway prefixes follow the existing regional proxy convention.
    base = f"{endpoint.api_base}{region}-aiplatform/v1" if endpoint.api_base else os.environ.get("ANTHROPIC_VERTEX_BASE_URL")
    if not base:
        host = {"global": "aiplatform.googleapis.com", "us": "aiplatform.us.rep.googleapis.com", "eu": "aiplatform.eu.rep.googleapis.com"}.get(
            region, f"{region}-aiplatform.googleapis.com"
        )
        base = f"https://{host}/v1"
    body.setdefault("anthropic_version", _VERSION)
    action = "streamRawPredict" if body.get("stream") else "rawPredict"
    model = "count-tokens" if count_tokens else _segment(body.pop("model"))
    return f"{base.rstrip('/')}/projects/{_segment(project)}/locations/{_segment(region)}/publishers/anthropic/models/{model}:{action}"


def _bedrock(endpoint: EndpointSetting, body: dict, headers: httpx2.Headers, count_tokens: bool, region: str) -> str:
    base = endpoint.api_base or os.environ.get("ANTHROPIC_BEDROCK_BASE_URL") or f"https://bedrock-runtime.{region}.amazonaws.com"
    model = _segment(body.pop("model"))
    action = "invoke-with-response-stream" if body.pop("stream", False) else "invoke"
    body.setdefault("anthropic_version", _VERSION)
    betas = headers.pop("anthropic-beta", "")
    if betas:
        body["anthropic_beta"] = list(dict.fromkeys([*body.get("anthropic_beta", []), *(b.strip() for b in betas.split(",") if b.strip())]))
    if count_tokens:
        # CountTokens targets the foundation model. Inference keeps the routing profile.
        scope, _, foundation = model.partition(".")
        if scope in {"us", "eu", "apac", "global"} and foundation.startswith("anthropic."):
            model = foundation
        action = "count-tokens"
        body.setdefault("max_tokens", 1024)
        encoded = base64.b64encode(json.dumps(body).encode()).decode()
        body.clear()
        body["input"] = {"invokeModel": {"body": encoded}}
    return f"{base.rstrip('/')}/model/{model}/{action}"


def _sign_bedrock(request: httpx2.Request, endpoint: EndpointSetting, region: str) -> None:
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest
    from botocore.credentials import Credentials

    credentials = endpoint.credentials
    if not credentials or not credentials.get("access_key") or not credentials.get("secret_key"):
        raise ValueError("Anthropic Bedrock requires AWS credentials")
    keys = Credentials(credentials["access_key"], credentials["secret_key"], credentials.get("session_token"))
    aws = AWSRequest(method=request.method, url=str(request.url), data=request.content, headers=dict(request.headers))
    SigV4Auth(keys, "bedrock", region).add_auth(aws)
    request.headers.update(dict(aws.headers))


def _build(client: httpx2.Client | httpx2.AsyncClient, endpoint: EndpointSetting, options: Request) -> httpx2.Request:
    headers = httpx2.Headers({"anthropic-version": _VERSION, "accept": "text/event-stream" if options.stream else "application/json"})
    headers.update(options.headers or {})
    body = None if options.body is None else options.body.copy()
    vertex = endpoint.is_vertex or endpoint.endpoint_type == "anthropic_vertex"
    bedrock = endpoint.is_bedrock or endpoint.endpoint_type == "anthropic_bedrock"
    if vertex and bedrock:
        raise ValueError("Conflicting Vertex and Bedrock endpoint settings")
    if body is None and (vertex or bedrock):
        raise ValueError("Listing models requires an Anthropic API endpoint")
    region = None
    if vertex and body is not None:
        url = _vertex(endpoint, body, headers, options.count_tokens)
    elif bedrock and body is not None:
        region = endpoint.region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        if not region:
            raise ValueError("Anthropic Bedrock requires an AWS region")
        headers["accept"] = "application/json"
        url = _bedrock(endpoint, body, headers, options.count_tokens, region)
    else:
        base = (endpoint.api_base or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        path = "models" if body is None else "messages/count_tokens" if options.count_tokens else "messages"
        url = f"{base}/{path}"
        if "authorization" not in headers and "x-api-key" not in headers:
            key = endpoint.api_key or os.environ.get("ANTHROPIC_API_KEY")
            token = os.environ.get("ANTHROPIC_AUTH_TOKEN")
            if key:
                headers["x-api-key"] = key
            elif token:
                headers["authorization"] = f"Bearer {token}"
            elif "x-api-key" not in client.headers and "authorization" not in client.headers:
                raise ValueError("Anthropic requires an API key or Authorization header")
    request = client.build_request(
        "GET" if body is None else "POST",
        url,
        json=body,
        params=options.query,
        headers=headers,
        timeout=client.timeout if isinstance(options.timeout, AnthropicNotGiven) else options.timeout,
    )
    if region:
        _sign_bedrock(request, endpoint, region)
    return request


class APIStatusError(VvLlmError):
    """Preserve provider error details even when an SSE error follows HTTP 200."""

    def __init__(self, response: httpx2.Response, body: dict | str, *, status: int | None = None):
        self.body = body
        self.response = response
        code = _provider_code(body)
        status = status or response.status_code
        detail = body.get("error", body) if isinstance(body, dict) else body
        message = str(detail.get("message", detail) if isinstance(detail, dict) else detail)
        super().__init__(
            message,
            kind=_status_error_kind(status, code, message),
            provider="anthropic",
            status_code=status,
            provider_code=code,
            request_id=response.headers.get("request-id") or response.headers.get("x-request-id"),
            retry_after=_retry_after(response),
        )


def _http_error(response: httpx2.Response) -> APIStatusError:
    try:
        body = response.json()
    except ValueError:
        return APIStatusError(response, response.text)
    return APIStatusError(response, body if isinstance(body, dict) else response.text)


def _event(response: httpx2.Response, data: str | bytes, name: str = "") -> dict:
    event = json.loads(data)
    if not isinstance(event, dict):
        raise ValueError("Expected an Anthropic event object")
    if name:
        event.setdefault("type", name)
    if event["type"] == "error" or name == "error":
        status = {"overloaded_error": 529, "rate_limit_error": 429, "invalid_request_error": 400, "authentication_error": 401, "permission_error": 403}.get(
            _provider_code(event) or "", 500
        )
        raise APIStatusError(response, event, status=status)
    return event


class _SSE:
    def __init__(self, response: httpx2.Response):
        if response.headers.get("content-type", "").partition(";")[0].strip().lower() != "text/event-stream":
            raise ValueError("Expected an Anthropic text/event-stream response")
        self.response = response
        self.name = ""
        self.data: list[str] = []

    def feed(self, line: str) -> dict | None:
        if not line:
            name, self.name = self.name, ""
            if not self.data:
                return None
            data = "\n".join(self.data)
            self.data.clear()
            return _event(self.response, data, name)
        field, _, value = line.partition(":")
        if field == "data":
            self.data.append(value.removeprefix(" "))
        elif field == "event":
            self.name = value.removeprefix(" ")
        return None


class _BedrockEvents:
    def __init__(self, response: httpx2.Response):
        from botocore.eventstream import EventStreamBuffer

        self.response = response
        self.buffer = EventStreamBuffer()

    def feed(self, data: bytes) -> Iterator[dict]:
        self.buffer.add_data(data)
        for frame in self.buffer:
            payload = json.loads(frame.payload)
            if frame.headers.get(":event-type") != "chunk":
                raise APIStatusError(self.response, payload, status=500)
            yield _event(self.response, base64.b64decode(payload["bytes"], validate=True))


def events(response: httpx2.Response) -> Iterator[dict]:
    if response.headers.get("content-type", "").startswith("application/vnd.amazon.eventstream"):
        frames = _BedrockEvents(response)
        for chunk in response.iter_bytes():
            yield from frames.feed(chunk)
    else:
        decoder = _SSE(response)
        for line in response.iter_lines():
            if (event := decoder.feed(line)) is not None:
                yield event


async def async_events(response: httpx2.Response) -> AsyncIterator[dict]:
    if response.headers.get("content-type", "").startswith("application/vnd.amazon.eventstream"):
        frames = _BedrockEvents(response)
        async for chunk in response.aiter_bytes():
            for event in frames.feed(chunk):
                yield event
    else:
        decoder = _SSE(response)
        async for line in response.aiter_lines():
            if (event := decoder.feed(line)) is not None:
                yield event


def _count(response: httpx2.Response, endpoint: EndpointSetting) -> int:
    field = "inputTokens" if endpoint.is_bedrock or endpoint.endpoint_type == "anthropic_bedrock" else "input_tokens"
    return response.json()[field]


class AnthropicHTTPClient:
    def __init__(self, endpoint: EndpointSetting, http_client: httpx2.Client | None = None):
        self.endpoint = endpoint
        self._client = http_client if http_client is not None else httpx2.Client(proxy=endpoint.proxy, timeout=_TIMEOUT)
        self._owned = http_client is None

    def close(self) -> None:
        if self._owned:
            self._client.close()

    def send(self, options: Request) -> httpx2.Response:
        def attempt() -> httpx2.Response:
            response = self._client.send(_build(self._client, self.endpoint, options), stream=options.stream)
            if not response.is_success:
                try:
                    response.read()
                    raise _http_error(response)
                finally:
                    response.close()
            return response

        return execute_with_retry(attempt, _RETRY, provider="anthropic")

    def model_list(self) -> dict:
        return self.send(Request(None, query={"limit": "1000"})).json()

    def count_tokens(self, model: str, messages: list) -> int:
        return _count(self.send(Request({"model": model, "messages": messages}, count_tokens=True)), self.endpoint)


class AsyncAnthropicHTTPClient:
    def __init__(self, endpoint: EndpointSetting, http_client: httpx2.AsyncClient | None = None):
        self.endpoint = endpoint
        self._client = http_client if http_client is not None else httpx2.AsyncClient(proxy=endpoint.proxy, timeout=_TIMEOUT)
        self._owned = http_client is None

    async def close(self) -> None:
        if self._owned:
            await self._client.aclose()

    async def send(self, options: Request) -> httpx2.Response:
        async def attempt() -> httpx2.Response:
            if self.endpoint.is_vertex or self.endpoint.is_bedrock or self.endpoint.endpoint_type in ("anthropic_vertex", "anthropic_bedrock"):
                request = await asyncio.to_thread(_build, self._client, self.endpoint, options)
            else:
                request = _build(self._client, self.endpoint, options)
            response = await self._client.send(request, stream=options.stream)
            if not response.is_success:
                try:
                    await response.aread()
                    raise _http_error(response)
                finally:
                    await response.aclose()
            return response

        return await execute_with_retry_async(attempt, _RETRY, provider="anthropic")

    async def model_list(self) -> dict:
        return (await self.send(Request(None, query={"limit": "1000"}))).json()

    async def count_tokens(self, model: str, messages: list) -> int:
        return _count(await self.send(Request({"model": model, "messages": messages}, count_tokens=True)), self.endpoint)
