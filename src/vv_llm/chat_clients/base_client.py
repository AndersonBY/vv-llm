from __future__ import annotations

import sys
import time
import asyncio
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterable
from functools import cached_property
from typing import TYPE_CHECKING, Any, overload, Literal, cast

import httpx2

if TYPE_CHECKING:
    from openai import OpenAI, AsyncOpenAI, AzureOpenAI, AsyncAzureOpenAI
    from openai._types import Headers, Query, Body
    from openai.types.shared_params.metadata import Metadata
    from openai.types.chat.completion_create_params import ResponseFormat
    from openai.types.chat.chat_completion_modality import ChatCompletionModality
    from openai.types.chat.chat_completion_audio_param import ChatCompletionAudioParam
    from openai.types.chat.chat_completion_stream_options_param import ChatCompletionStreamOptionsParam
    from openai.types.chat.chat_completion_prediction_content_param import ChatCompletionPredictionContentParam

    from ..types.llm_parameters import NotGiven, ToolParam, ToolChoice, OpenAINotGiven
    from ._anthropic_http import AnthropicHTTPClient, AsyncAnthropicHTTPClient
    from ..types._anthropic import ThinkingConfigParam

from .finish_evidence import CompletionStream, AsyncCompletionStream
from ..settings import Settings, normalize_settings, order_endpoints
from ..types import defaults as defs
from ..types.settings import EndpointOptionDict, SettingsDict
from ..types.enums import ContextLengthControlType, BackendType
from ..types.chat_request import CapabilityPolicy, ChatRequest, ModelCapabilities
from ..types.llm_parameters import EndpointSetting, ModelSetting, ChatCompletionMessage
from .reasoning import NOT_GIVEN, is_not_given
from ..utilities.rate_limiter import SyncMemoryRateLimiter, SyncRedisRateLimiter, SyncDiskCacheRateLimiter
from ..utilities.rate_limiter import AsyncMemoryRateLimiter, AsyncRedisRateLimiter, AsyncDiskCacheRateLimiter
from ..retrieval_clients.common import render_template


def _stringify_headers(headers: Any) -> dict[str, str]:
    if not isinstance(headers, dict):
        return {}
    normalized: dict[str, str] = {}
    for key, value in headers.items():
        header_name = str(key or "").strip()
        if not header_name or value is None:
            continue
        normalized[header_name] = str(value)
    return normalized


def _build_header_context(
    *,
    backend_name: BackendType,
    endpoint: EndpointSetting | None,
    model: str,
    model_id: str,
    user: Any,
    header_context: dict[str, Any] | None,
) -> dict[str, Any]:
    context: dict[str, Any] = {
        "backend": backend_name.value,
        "model": str(model or ""),
        "model_id": str(model_id or model or ""),
        "endpoint_id": str(getattr(endpoint, "id", "") or ""),
        "api_base": str(getattr(endpoint, "api_base", "") or ""),
    }
    if user is not NOT_GIVEN and user is not None and not is_not_given(user):
        context["user"] = user
    if header_context:
        context.update(header_context)
    return context


def _prepare_model(client: Any, model: str | None) -> tuple[EndpointSetting, str]:
    if model is not None and model != client.model:
        client.model = model
        if client.random_endpoint:
            client.endpoint = None
            client.__dict__.pop("raw_client", None)
    client.model_setting = client.backend_settings.get_model_setting(client.model)
    client.model_id = client.model_setting.id
    client.endpoint, client.model_id = client._set_endpoint()
    return client.endpoint, client.model_id


def _effective_capabilities(client: Any) -> ModelCapabilities:
    model_setting = client.backend_settings.get_model_setting(client.model)
    capabilities = model_setting.capabilities or ModelCapabilities()
    endpoint = getattr(client, "endpoint", None)
    endpoint_id = getattr(endpoint, "id", None) or getattr(client, "endpoint_id", None)
    bindings = order_endpoints(client._get_available_endpoints(model_setting.endpoints))
    for binding in bindings:
        binding_id = binding["endpoint_id"] if isinstance(binding, dict) else binding
        if not endpoint_id or binding_id == endpoint_id:
            if isinstance(binding, dict):
                return ModelCapabilities.model_validate({**capabilities.model_dump(), **binding.get("capabilities", {})})
            return capabilities
    return capabilities


def _endpoint_option_enabled(endpoint_option: str | EndpointOptionDict | dict[str, Any]) -> bool:
    return not (isinstance(endpoint_option, dict) and endpoint_option.get("enabled") is False)


class _ChatDefaults:
    backend_name: BackendType

    @property
    def temperature(self) -> float | None | NotGiven:
        # Public callers can compare the default with the provider's singleton.
        if self._temperature is NOT_GIVEN and self.backend_name is not BackendType.Anthropic:
            from openai import NOT_GIVEN as default

            return default
        return self._temperature

    @temperature.setter
    def temperature(self, value: float | None | NotGiven) -> None:
        self._temperature = value


class BaseChatClient(_ChatDefaults, ABC):
    DEFAULT_MODEL: str
    BACKEND_NAME: BackendType
    model_setting: ModelSetting
    endpoint_id: str

    def __init__(
        self,
        model: str = "",
        stream: bool = False,
        temperature: float | None | NotGiven = NOT_GIVEN,
        context_length_control: ContextLengthControlType = defs.CONTEXT_LENGTH_CONTROL,
        random_endpoint: bool = True,
        endpoint_id: str = "",
        http_client: httpx2.Client | None = None,
        backend_name: str | None = None,
        settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    ):
        self.model = model or self.DEFAULT_MODEL
        self.stream = stream
        self.temperature = temperature
        if context_length_control != ContextLengthControlType.Provider:
            raise ValueError("Automatic truncation was removed. Manage history before sending messages and omit context_length_control.")
        self.context_length_control = context_length_control
        self.random_endpoint = random_endpoint
        self.endpoint_id = endpoint_id
        self.http_client = http_client

        if backend_name is not None:
            self.backend_name = BackendType(backend_name)
        else:
            self.backend_name = self.BACKEND_NAME

        self.settings: Settings = normalize_settings(settings)

        self.backend_settings = self.settings.get_backend(self.backend_name)

        self.rate_limiter = self._init_rate_limiter()
        self.active_requests = defaultdict(int)
        self.rpm = None
        self.tpm = None
        self.concurrent_requests = None

        if endpoint_id:
            self.endpoint_id = endpoint_id
            self.random_endpoint = False
            self.endpoint = self.settings.get_endpoint(self.endpoint_id)

    def _init_rate_limiter(self):
        if not self.settings.rate_limit:
            return None
        if not self.settings.rate_limit.enabled:
            return None

        if self.settings.rate_limit.backend == "memory":
            return SyncMemoryRateLimiter()
        elif self.settings.rate_limit.backend == "redis":
            if not self.settings.rate_limit.redis:
                raise ValueError("Redis settings must be provided if Redis backend is selected.")
            return SyncRedisRateLimiter(
                host=self.settings.rate_limit.redis.host,
                port=self.settings.rate_limit.redis.port,
                db=self.settings.rate_limit.redis.db,
            )
        elif self.settings.rate_limit.backend == "diskcache":
            if not self.settings.rate_limit.diskcache:
                raise ValueError("Diskcache settings must be provided if Diskcache backend is selected.")
            return SyncDiskCacheRateLimiter(
                cache_dir=self.settings.rate_limit.diskcache.cache_dir,
            )
        return None

    def _acquire_rate_limit(self, endpoint: EndpointSetting | None, model: str, messages: list):
        if endpoint is None:
            return

        key = f"{endpoint.id}:{model}"

        # Get rate limit parameters
        # Priority: parameters in model.endpoints > parameters in endpoint > default parameters
        rpm = self.rpm or endpoint.rpm or (self.settings.rate_limit.default_rpm if self.settings.rate_limit else 60)
        tpm = self.tpm or endpoint.tpm or (self.settings.rate_limit.default_tpm if self.settings.rate_limit else 1000000)

        while self.rate_limiter:
            allowed, wait_time = self.rate_limiter.check_limit(key, rpm, tpm, self._estimate_request_tokens(messages))
            if allowed:
                break
            time.sleep(wait_time)

    def _estimate_request_tokens(self, messages: list) -> int:
        """Roughly estimate the number of tokens in the request.
        Uses higher ratio for CJK characters which typically consume more tokens.
        """
        tokens = 0
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, str):
                cjk_chars = sum(1 for c in content if "\u4e00" <= c <= "\u9fff" or "\u3000" <= c <= "\u303f" or "\uff00" <= c <= "\uffef")
                ascii_chars = len(content) - cjk_chars
                tokens += int(cjk_chars * 1.5 + ascii_chars * 0.25)
        return max(tokens, 1)

    def _get_available_endpoints(self, model_endpoints: list) -> list:
        """Get list of available (enabled) endpoints for the model"""
        available_endpoints = []
        for endpoint_option in model_endpoints:
            if not _endpoint_option_enabled(endpoint_option):
                continue
            if isinstance(endpoint_option, dict):
                endpoint_id = endpoint_option["endpoint_id"]
                try:
                    endpoint = self.settings.get_endpoint(endpoint_id)
                    if endpoint.enabled:
                        available_endpoints.append(endpoint_option)
                except ValueError:
                    continue
            else:
                try:
                    endpoint = self.settings.get_endpoint(endpoint_option)
                    if endpoint.enabled:
                        available_endpoints.append(endpoint_option)
                except ValueError:
                    continue
        return available_endpoints

    def _model_endpoint_binding_enabled(self, endpoint_id: str) -> bool:
        bindings = [
            binding for binding in self.backend_settings.models[self.model].endpoints if (binding.get("endpoint_id") if isinstance(binding, dict) else binding) == endpoint_id
        ]
        return not bindings or any(_endpoint_option_enabled(binding) for binding in bindings)

    def set_model_id_by_endpoint_id(self, endpoint_id: str):
        for endpoint_option in order_endpoints(self._get_available_endpoints(self.backend_settings.models[self.model].endpoints)):
            if isinstance(endpoint_option, dict) and endpoint_id == endpoint_option["endpoint_id"]:
                self.model_id = endpoint_option.get("model_id") or self.backend_settings.models[self.model].id
                break
        return self.model_id

    def _set_endpoint(self):
        if self.endpoint is None:
            if self.random_endpoint:
                available_endpoints = self._get_available_endpoints(self.backend_settings.models[self.model].endpoints)
                if not available_endpoints:
                    raise ValueError(f"No enabled endpoints available for model {self.model}")

                endpoint = order_endpoints(available_endpoints)[0]
                if isinstance(endpoint, str):
                    self.endpoint_id = endpoint
                else:
                    self.endpoint_id = endpoint["endpoint_id"]
                    self.model_id = endpoint.get("model_id") or self.backend_settings.models[self.model].id
                    self.rpm = endpoint.get("rpm", None)
                    self.tpm = endpoint.get("tpm", None)
                    self.concurrent_requests = endpoint.get("concurrent_requests", None)
                self.endpoint = self.settings.get_endpoint(self.endpoint_id)
            else:
                self.endpoint = self.settings.get_endpoint(self.endpoint_id)
                if not self.endpoint.enabled:
                    raise ValueError(f"Endpoint {self.endpoint_id} is disabled")
                if not self._model_endpoint_binding_enabled(self.endpoint_id):
                    raise ValueError(f"Endpoint {self.endpoint_id} is disabled for model {self.model}")
                self.set_model_id_by_endpoint_id(self.endpoint_id)
        elif isinstance(self.endpoint, EndpointSetting):
            if not self.endpoint.enabled:
                raise ValueError(f"Endpoint {self.endpoint.id} is disabled")
            self.endpoint_id = self.endpoint.id
            if not self._model_endpoint_binding_enabled(self.endpoint_id):
                raise ValueError(f"Endpoint {self.endpoint_id} is disabled for model {self.model}")
            self.set_model_id_by_endpoint_id(self.endpoint_id)
        else:
            raise ValueError("Invalid endpoint")

        return self.endpoint, self.model_id

    def _resolve_request_headers(
        self,
        *,
        extra_headers: Headers | None = None,
        header_context: dict[str, Any] | None = None,
        model: str | None = None,
        user: Any = NOT_GIVEN,
    ) -> Headers | None:
        resolved = _stringify_headers(extra_headers)
        endpoint_headers = getattr(getattr(self, "endpoint", None), "headers", None)
        if endpoint_headers:
            rendered = render_template(
                endpoint_headers,
                _build_header_context(
                    backend_name=self.backend_name,
                    endpoint=getattr(self, "endpoint", None),
                    model=str(model or self.model or ""),
                    model_id=str(getattr(self, "model_id", "") or model or self.model or ""),
                    user=user,
                    header_context=header_context,
                ),
            )
            merged = _stringify_headers(rendered)
            if resolved:
                merged.update(resolved)
            resolved = merged
        return resolved or None

    @cached_property
    @abstractmethod
    def raw_client(
        self,
    ) -> OpenAI | AzureOpenAI | AnthropicHTTPClient | httpx2.Client | None:
        pass

    @overload
    @abstractmethod
    def create_completion(
        self,
        *,
        messages: list,
        model: str | None = None,
        stream: Literal[False] = False,
        temperature: float | None | NotGiven = NOT_GIVEN,
        max_tokens: int | None | NotGiven = None,
        tools: Iterable[ToolParam] | NotGiven = NOT_GIVEN,
        tool_choice: ToolChoice | NotGiven = NOT_GIVEN,
        response_format: ResponseFormat | NotGiven = NOT_GIVEN,
        stream_options: ChatCompletionStreamOptionsParam | NotGiven = NOT_GIVEN,
        top_p: float | NotGiven | None = NOT_GIVEN,
        skip_cutoff: bool = False,
        audio: ChatCompletionAudioParam | OpenAINotGiven | None = NOT_GIVEN,
        frequency_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | OpenAINotGiven | None = NOT_GIVEN,
        logprobs: bool | OpenAINotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | OpenAINotGiven | None = NOT_GIVEN,
        metadata: Metadata | OpenAINotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | OpenAINotGiven | None = NOT_GIVEN,
        n: int | OpenAINotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | OpenAINotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | OpenAINotGiven | None = NOT_GIVEN,
        presence_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        reasoning_effort: str | OpenAINotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | OpenAINotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | OpenAINotGiven | None = NOT_GIVEN,
        stop: str | list[str] | OpenAINotGiven | None = NOT_GIVEN,
        store: bool | OpenAINotGiven | None = NOT_GIVEN,
        top_logprobs: int | OpenAINotGiven | None = NOT_GIVEN,
        user: str | OpenAINotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | OpenAINotGiven = NOT_GIVEN,
    ) -> ChatCompletionMessage:
        pass

    @overload
    @abstractmethod
    def create_completion(
        self,
        *,
        messages: list,
        model: str | None = None,
        stream: Literal[True],
        temperature: float | None | NotGiven = NOT_GIVEN,
        max_tokens: int | None | NotGiven = None,
        tools: Iterable[ToolParam] | NotGiven = NOT_GIVEN,
        tool_choice: ToolChoice | NotGiven = NOT_GIVEN,
        response_format: ResponseFormat | NotGiven = NOT_GIVEN,
        stream_options: ChatCompletionStreamOptionsParam | NotGiven = NOT_GIVEN,
        top_p: float | NotGiven | None = NOT_GIVEN,
        skip_cutoff: bool = False,
        audio: ChatCompletionAudioParam | OpenAINotGiven | None = NOT_GIVEN,
        frequency_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | OpenAINotGiven | None = NOT_GIVEN,
        logprobs: bool | OpenAINotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | OpenAINotGiven | None = NOT_GIVEN,
        metadata: Metadata | OpenAINotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | OpenAINotGiven | None = NOT_GIVEN,
        n: int | OpenAINotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | OpenAINotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | OpenAINotGiven | None = NOT_GIVEN,
        presence_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        reasoning_effort: str | OpenAINotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | OpenAINotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | OpenAINotGiven | None = NOT_GIVEN,
        stop: str | list[str] | OpenAINotGiven | None = NOT_GIVEN,
        store: bool | OpenAINotGiven | None = NOT_GIVEN,
        top_logprobs: int | OpenAINotGiven | None = NOT_GIVEN,
        user: str | OpenAINotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | OpenAINotGiven = NOT_GIVEN,
    ) -> CompletionStream:
        pass

    @overload
    @abstractmethod
    def create_completion(
        self,
        *,
        messages: list,
        model: str | None = None,
        stream: bool,
        temperature: float | None | NotGiven = NOT_GIVEN,
        max_tokens: int | None | NotGiven = None,
        tools: Iterable[ToolParam] | NotGiven = NOT_GIVEN,
        tool_choice: ToolChoice | NotGiven = NOT_GIVEN,
        response_format: ResponseFormat | NotGiven = NOT_GIVEN,
        stream_options: ChatCompletionStreamOptionsParam | NotGiven = NOT_GIVEN,
        top_p: float | NotGiven | None = NOT_GIVEN,
        skip_cutoff: bool = False,
        audio: ChatCompletionAudioParam | OpenAINotGiven | None = NOT_GIVEN,
        frequency_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | OpenAINotGiven | None = NOT_GIVEN,
        logprobs: bool | OpenAINotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | OpenAINotGiven | None = NOT_GIVEN,
        metadata: Metadata | OpenAINotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | OpenAINotGiven | None = NOT_GIVEN,
        n: int | OpenAINotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | OpenAINotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | OpenAINotGiven | None = NOT_GIVEN,
        presence_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        reasoning_effort: str | OpenAINotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | OpenAINotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | OpenAINotGiven | None = NOT_GIVEN,
        stop: str | list[str] | OpenAINotGiven | None = NOT_GIVEN,
        store: bool | OpenAINotGiven | None = NOT_GIVEN,
        top_logprobs: int | OpenAINotGiven | None = NOT_GIVEN,
        user: str | OpenAINotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | OpenAINotGiven = NOT_GIVEN,
    ) -> ChatCompletionMessage | CompletionStream:
        pass

    @abstractmethod
    def create_completion(
        self,
        *,
        messages: list,
        model: str | None = None,
        stream: Literal[False] | Literal[True] = False,
        temperature: float | None | NotGiven = NOT_GIVEN,
        max_tokens: int | None | NotGiven = None,
        tools: Iterable[ToolParam] | NotGiven = NOT_GIVEN,
        tool_choice: ToolChoice | NotGiven = NOT_GIVEN,
        response_format: ResponseFormat | NotGiven = NOT_GIVEN,
        stream_options: ChatCompletionStreamOptionsParam | NotGiven = NOT_GIVEN,
        top_p: float | NotGiven | None = NOT_GIVEN,
        skip_cutoff: bool = False,
        audio: ChatCompletionAudioParam | OpenAINotGiven | None = NOT_GIVEN,
        frequency_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | OpenAINotGiven | None = NOT_GIVEN,
        logprobs: bool | OpenAINotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | OpenAINotGiven | None = NOT_GIVEN,
        metadata: Metadata | OpenAINotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | OpenAINotGiven | None = NOT_GIVEN,
        n: int | OpenAINotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | OpenAINotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | OpenAINotGiven | None = NOT_GIVEN,
        presence_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        reasoning_effort: str | OpenAINotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | OpenAINotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | OpenAINotGiven | None = NOT_GIVEN,
        stop: str | list[str] | OpenAINotGiven | None = NOT_GIVEN,
        store: bool | OpenAINotGiven | None = NOT_GIVEN,
        top_logprobs: int | OpenAINotGiven | None = NOT_GIVEN,
        user: str | OpenAINotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | OpenAINotGiven = NOT_GIVEN,
    ) -> ChatCompletionMessage | CompletionStream:
        pass

    def create_stream(
        self,
        *,
        messages: list,
        model: str | None = None,
        temperature: float | None | NotGiven = NOT_GIVEN,
        max_tokens: int | None | NotGiven = None,
        tools: Iterable[ToolParam] | NotGiven = NOT_GIVEN,
        tool_choice: ToolChoice | NotGiven = NOT_GIVEN,
        response_format: ResponseFormat | NotGiven = NOT_GIVEN,
        stream_options: ChatCompletionStreamOptionsParam | NotGiven = NOT_GIVEN,
        top_p: float | NotGiven | None = NOT_GIVEN,
        skip_cutoff: bool = False,
        audio: ChatCompletionAudioParam | OpenAINotGiven | None = NOT_GIVEN,
        frequency_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | OpenAINotGiven | None = NOT_GIVEN,
        logprobs: bool | OpenAINotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | OpenAINotGiven | None = NOT_GIVEN,
        metadata: Metadata | OpenAINotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | OpenAINotGiven | None = NOT_GIVEN,
        n: int | OpenAINotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | OpenAINotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | OpenAINotGiven | None = NOT_GIVEN,
        presence_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        reasoning_effort: str | OpenAINotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | OpenAINotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | OpenAINotGiven | None = NOT_GIVEN,
        stop: str | list[str] | OpenAINotGiven | None = NOT_GIVEN,
        store: bool | OpenAINotGiven | None = NOT_GIVEN,
        top_logprobs: int | OpenAINotGiven | None = NOT_GIVEN,
        user: str | OpenAINotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        header_context: dict[str, Any] | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | OpenAINotGiven = NOT_GIVEN,
    ) -> CompletionStream:
        options = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "tools": tools,
            "tool_choice": tool_choice,
            "response_format": response_format,
            "stream_options": stream_options,
            "top_p": top_p,
            "skip_cutoff": skip_cutoff,
            "audio": audio,
            "frequency_penalty": frequency_penalty,
            "logit_bias": logit_bias,
            "logprobs": logprobs,
            "max_completion_tokens": max_completion_tokens,
            "metadata": metadata,
            "modalities": modalities,
            "n": n,
            "parallel_tool_calls": parallel_tool_calls,
            "prediction": prediction,
            "presence_penalty": presence_penalty,
            "reasoning_effort": reasoning_effort,
            "capability_policy": capability_policy,
            "thinking": thinking,
            "seed": seed,
            "service_tier": service_tier,
            "stop": stop,
            "store": store,
            "top_logprobs": top_logprobs,
            "user": user,
            "extra_headers": extra_headers,
            "header_context": header_context,
            "extra_query": extra_query,
            "extra_body": extra_body,
            "timeout": timeout,
        }
        create_completion = cast(Any, self.create_completion)
        return cast(CompletionStream, create_completion(messages=messages, stream=True, **{key: value for key, value in options.items() if value is not NOT_GIVEN}))

    @property
    def capabilities(self) -> ModelCapabilities:
        return _effective_capabilities(self)

    def create(
        self,
        request: ChatRequest,
        *,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
    ) -> ChatCompletionMessage | CompletionStream:
        _prepare_model(self, request.model)
        capabilities = self.capabilities
        request.validate_capabilities(capabilities, capability_policy, backend_name=self.backend_name.value)
        create_completion = cast(Any, self.create_completion)
        return cast(
            ChatCompletionMessage | CompletionStream,
            create_completion(**request.to_completion_kwargs(self.backend_name.value), capability_policy=CapabilityPolicy.PASSTHROUGH),
        )

    def model_list(self):
        _raw_client = self.raw_client
        if "openai" in sys.modules:
            from openai import OpenAI, AzureOpenAI

            if isinstance(_raw_client, OpenAI | AzureOpenAI):
                return _raw_client.models.list().model_dump()
        from ._anthropic_http import AnthropicHTTPClient

        if isinstance(_raw_client, AnthropicHTTPClient):
            return _raw_client.model_list()
        raise ValueError(f"Unsupported client type: {type(_raw_client)}")


class BaseAsyncChatClient(_ChatDefaults, ABC):
    DEFAULT_MODEL: str
    BACKEND_NAME: BackendType
    model_setting: ModelSetting
    endpoint_id: str

    def __init__(
        self,
        model: str = "",
        stream: bool = False,
        temperature: float | None | NotGiven = NOT_GIVEN,
        context_length_control: ContextLengthControlType = defs.CONTEXT_LENGTH_CONTROL,
        random_endpoint: bool = True,
        endpoint_id: str = "",
        http_client: httpx2.AsyncClient | None = None,
        backend_name: str | None = None,
        settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    ):
        self.model = model or self.DEFAULT_MODEL
        self.stream = stream
        self.temperature = temperature
        if context_length_control != ContextLengthControlType.Provider:
            raise ValueError("Automatic truncation was removed. Manage history before sending messages and omit context_length_control.")
        self.context_length_control = context_length_control
        self.random_endpoint = random_endpoint
        self.endpoint_id = endpoint_id
        self.http_client = http_client

        if backend_name is not None:
            self.backend_name = BackendType(backend_name)
        else:
            self.backend_name = self.BACKEND_NAME

        self.settings: Settings = normalize_settings(settings)

        self.backend_settings = self.settings.get_backend(self.backend_name)

        self.rate_limiter = self._init_rate_limiter()
        self.active_requests = defaultdict(int)
        self.rpm = None
        self.tpm = None
        self.concurrent_requests = None

        if endpoint_id:
            self.endpoint_id = endpoint_id
            self.random_endpoint = False
            self.endpoint = self.settings.get_endpoint(self.endpoint_id)

    def _init_rate_limiter(self):
        if not self.settings.rate_limit:
            return None
        if not self.settings.rate_limit.enabled:
            return None

        if self.settings.rate_limit.backend == "memory":
            return AsyncMemoryRateLimiter()
        elif self.settings.rate_limit.backend == "redis":
            if not self.settings.rate_limit.redis:
                raise ValueError("Redis settings must be provided if Redis backend is selected.")
            return AsyncRedisRateLimiter(
                host=self.settings.rate_limit.redis.host,
                port=self.settings.rate_limit.redis.port,
                db=self.settings.rate_limit.redis.db,
            )
        elif self.settings.rate_limit.backend == "diskcache":
            if not self.settings.rate_limit.diskcache:
                raise ValueError("Diskcache settings must be provided if Diskcache backend is selected.")
            return AsyncDiskCacheRateLimiter(
                cache_dir=self.settings.rate_limit.diskcache.cache_dir,
            )
        return None

    async def _acquire_rate_limit(self, endpoint: EndpointSetting | None, model: str, messages: list):
        if endpoint is None:
            return

        key = f"{endpoint.id}:{model}"

        # Get rate limit parameters
        # Priority: parameters in model.endpoints > parameters in endpoint > default parameters
        rpm = self.rpm or endpoint.rpm or (self.settings.rate_limit.default_rpm if self.settings.rate_limit else 60)
        tpm = self.tpm or endpoint.tpm or (self.settings.rate_limit.default_tpm if self.settings.rate_limit else 1000000)

        while self.rate_limiter:
            allowed, wait_time = await self.rate_limiter.check_limit(key, rpm, tpm, self._estimate_request_tokens(messages))
            if allowed:
                break
            await asyncio.sleep(wait_time)

    def _estimate_request_tokens(self, messages: list) -> int:
        """Roughly estimate the number of tokens in the request.
        Uses higher ratio for CJK characters which typically consume more tokens.
        """
        tokens = 0
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, str):
                cjk_chars = sum(1 for c in content if "\u4e00" <= c <= "\u9fff" or "\u3000" <= c <= "\u303f" or "\uff00" <= c <= "\uffef")
                ascii_chars = len(content) - cjk_chars
                tokens += int(cjk_chars * 1.5 + ascii_chars * 0.25)
        return max(tokens, 1)

    def _get_available_endpoints(self, model_endpoints: list) -> list:
        """Get list of available (enabled) endpoints for the model"""
        available_endpoints = []
        for endpoint_option in model_endpoints:
            if not _endpoint_option_enabled(endpoint_option):
                continue
            if isinstance(endpoint_option, dict):
                # For endpoint with specific config, check if the endpoint is enabled
                endpoint_id = endpoint_option["endpoint_id"]
                try:
                    endpoint = self.settings.get_endpoint(endpoint_id)
                    if endpoint.enabled:
                        available_endpoints.append(endpoint_option)
                except ValueError:
                    # Endpoint not found, skip it
                    continue
            else:
                # For simple endpoint ID string, check if the endpoint is enabled
                try:
                    endpoint = self.settings.get_endpoint(endpoint_option)
                    if endpoint.enabled:
                        available_endpoints.append(endpoint_option)
                except ValueError:
                    # Endpoint not found, skip it
                    continue
        return available_endpoints

    def _model_endpoint_binding_enabled(self, endpoint_id: str) -> bool:
        bindings = [
            binding for binding in self.backend_settings.models[self.model].endpoints if (binding.get("endpoint_id") if isinstance(binding, dict) else binding) == endpoint_id
        ]
        return not bindings or any(_endpoint_option_enabled(binding) for binding in bindings)

    def set_model_id_by_endpoint_id(self, endpoint_id: str):
        for endpoint_option in order_endpoints(self._get_available_endpoints(self.backend_settings.models[self.model].endpoints)):
            if isinstance(endpoint_option, dict) and endpoint_id == endpoint_option["endpoint_id"]:
                self.model_id = endpoint_option.get("model_id") or self.backend_settings.models[self.model].id
                break
        return self.model_id

    def _set_endpoint(self):
        if self.endpoint is None:
            if self.random_endpoint:
                # Get available (enabled) endpoints
                available_endpoints = self._get_available_endpoints(self.backend_settings.models[self.model].endpoints)
                if not available_endpoints:
                    raise ValueError(f"No enabled endpoints available for model {self.model}")

                endpoint = order_endpoints(available_endpoints)[0]
                if isinstance(endpoint, str):
                    self.endpoint_id = endpoint
                else:
                    self.endpoint_id = endpoint["endpoint_id"]
                    self.model_id = endpoint.get("model_id") or self.backend_settings.models[self.model].id
                    self.rpm = endpoint.get("rpm", None)
                    self.tpm = endpoint.get("tpm", None)
                    self.concurrent_requests = endpoint.get("concurrent_requests", None)
                self.endpoint = self.settings.get_endpoint(self.endpoint_id)
            else:
                self.endpoint = self.settings.get_endpoint(self.endpoint_id)
                # Check if the specified endpoint is enabled
                if not self.endpoint.enabled:
                    raise ValueError(f"Endpoint {self.endpoint_id} is disabled")
                if not self._model_endpoint_binding_enabled(self.endpoint_id):
                    raise ValueError(f"Endpoint {self.endpoint_id} is disabled for model {self.model}")
                self.set_model_id_by_endpoint_id(self.endpoint_id)
        elif isinstance(self.endpoint, EndpointSetting):
            # Check if the endpoint is enabled
            if not self.endpoint.enabled:
                raise ValueError(f"Endpoint {self.endpoint.id} is disabled")
            self.endpoint_id = self.endpoint.id
            if not self._model_endpoint_binding_enabled(self.endpoint_id):
                raise ValueError(f"Endpoint {self.endpoint_id} is disabled for model {self.model}")
            self.set_model_id_by_endpoint_id(self.endpoint_id)
        else:
            raise ValueError("Invalid endpoint")

        return self.endpoint, self.model_id

    def _resolve_request_headers(
        self,
        *,
        extra_headers: Headers | None = None,
        header_context: dict[str, Any] | None = None,
        model: str | None = None,
        user: Any = NOT_GIVEN,
    ) -> Headers | None:
        resolved = _stringify_headers(extra_headers)
        endpoint_headers = getattr(getattr(self, "endpoint", None), "headers", None)
        if endpoint_headers:
            rendered = render_template(
                endpoint_headers,
                _build_header_context(
                    backend_name=self.backend_name,
                    endpoint=getattr(self, "endpoint", None),
                    model=str(model or self.model or ""),
                    model_id=str(getattr(self, "model_id", "") or model or self.model or ""),
                    user=user,
                    header_context=header_context,
                ),
            )
            merged = _stringify_headers(rendered)
            if resolved:
                merged.update(resolved)
            resolved = merged
        return resolved or None

    @cached_property
    @abstractmethod
    def raw_client(
        self,
    ) -> AsyncOpenAI | AsyncAzureOpenAI | AsyncAnthropicHTTPClient | httpx2.AsyncClient | None:
        pass

    @overload
    @abstractmethod
    async def create_completion(
        self,
        *,
        messages: list,
        model: str | None = None,
        stream: Literal[False] = False,
        temperature: float | None | NotGiven = NOT_GIVEN,
        max_tokens: int | None | NotGiven = None,
        tools: Iterable[ToolParam] | NotGiven = NOT_GIVEN,
        tool_choice: ToolChoice | NotGiven = NOT_GIVEN,
        response_format: ResponseFormat | NotGiven = NOT_GIVEN,
        stream_options: ChatCompletionStreamOptionsParam | NotGiven = NOT_GIVEN,
        top_p: float | NotGiven | None = NOT_GIVEN,
        skip_cutoff: bool = False,
        audio: ChatCompletionAudioParam | OpenAINotGiven | None = NOT_GIVEN,
        frequency_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | OpenAINotGiven | None = NOT_GIVEN,
        logprobs: bool | OpenAINotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | OpenAINotGiven | None = NOT_GIVEN,
        metadata: Metadata | OpenAINotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | OpenAINotGiven | None = NOT_GIVEN,
        n: int | OpenAINotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | OpenAINotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | OpenAINotGiven | None = NOT_GIVEN,
        presence_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        reasoning_effort: str | OpenAINotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | OpenAINotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | OpenAINotGiven | None = NOT_GIVEN,
        stop: str | list[str] | OpenAINotGiven | None = NOT_GIVEN,
        store: bool | OpenAINotGiven | None = NOT_GIVEN,
        top_logprobs: int | OpenAINotGiven | None = NOT_GIVEN,
        user: str | OpenAINotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | OpenAINotGiven = NOT_GIVEN,
    ) -> ChatCompletionMessage:
        pass

    @overload
    @abstractmethod
    async def create_completion(
        self,
        *,
        messages: list,
        model: str | None = None,
        stream: Literal[True],
        temperature: float | None | NotGiven = NOT_GIVEN,
        max_tokens: int | None | NotGiven = None,
        tools: Iterable[ToolParam] | NotGiven = NOT_GIVEN,
        tool_choice: ToolChoice | NotGiven = NOT_GIVEN,
        response_format: ResponseFormat | NotGiven = NOT_GIVEN,
        stream_options: ChatCompletionStreamOptionsParam | NotGiven = NOT_GIVEN,
        top_p: float | NotGiven | None = NOT_GIVEN,
        skip_cutoff: bool = False,
        audio: ChatCompletionAudioParam | OpenAINotGiven | None = NOT_GIVEN,
        frequency_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | OpenAINotGiven | None = NOT_GIVEN,
        logprobs: bool | OpenAINotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | OpenAINotGiven | None = NOT_GIVEN,
        metadata: Metadata | OpenAINotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | OpenAINotGiven | None = NOT_GIVEN,
        n: int | OpenAINotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | OpenAINotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | OpenAINotGiven | None = NOT_GIVEN,
        presence_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        reasoning_effort: str | OpenAINotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | OpenAINotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | OpenAINotGiven | None = NOT_GIVEN,
        stop: str | list[str] | OpenAINotGiven | None = NOT_GIVEN,
        store: bool | OpenAINotGiven | None = NOT_GIVEN,
        top_logprobs: int | OpenAINotGiven | None = NOT_GIVEN,
        user: str | OpenAINotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | OpenAINotGiven = NOT_GIVEN,
    ) -> AsyncCompletionStream:
        pass

    @overload
    @abstractmethod
    async def create_completion(
        self,
        *,
        messages: list,
        model: str | None = None,
        stream: bool,
        temperature: float | None | NotGiven = NOT_GIVEN,
        max_tokens: int | None | NotGiven = None,
        tools: Iterable[ToolParam] | NotGiven = NOT_GIVEN,
        tool_choice: ToolChoice | NotGiven = NOT_GIVEN,
        response_format: ResponseFormat | NotGiven = NOT_GIVEN,
        stream_options: ChatCompletionStreamOptionsParam | NotGiven = NOT_GIVEN,
        top_p: float | NotGiven | None = NOT_GIVEN,
        skip_cutoff: bool = False,
        audio: ChatCompletionAudioParam | OpenAINotGiven | None = NOT_GIVEN,
        frequency_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | OpenAINotGiven | None = NOT_GIVEN,
        logprobs: bool | OpenAINotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | OpenAINotGiven | None = NOT_GIVEN,
        metadata: Metadata | OpenAINotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | OpenAINotGiven | None = NOT_GIVEN,
        n: int | OpenAINotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | OpenAINotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | OpenAINotGiven | None = NOT_GIVEN,
        presence_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        reasoning_effort: str | OpenAINotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | OpenAINotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | OpenAINotGiven | None = NOT_GIVEN,
        stop: str | list[str] | OpenAINotGiven | None = NOT_GIVEN,
        store: bool | OpenAINotGiven | None = NOT_GIVEN,
        top_logprobs: int | OpenAINotGiven | None = NOT_GIVEN,
        user: str | OpenAINotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | OpenAINotGiven = NOT_GIVEN,
    ) -> ChatCompletionMessage | AsyncCompletionStream:
        pass

    @abstractmethod
    async def create_completion(
        self,
        *,
        messages: list,
        model: str | None = None,
        stream: Literal[False] | Literal[True] = False,
        temperature: float | None | NotGiven = NOT_GIVEN,
        max_tokens: int | None | NotGiven = None,
        tools: Iterable[ToolParam] | NotGiven = NOT_GIVEN,
        tool_choice: ToolChoice | NotGiven = NOT_GIVEN,
        response_format: ResponseFormat | NotGiven = NOT_GIVEN,
        stream_options: ChatCompletionStreamOptionsParam | NotGiven = NOT_GIVEN,
        top_p: float | NotGiven | None = NOT_GIVEN,
        skip_cutoff: bool = False,
        audio: ChatCompletionAudioParam | OpenAINotGiven | None = NOT_GIVEN,
        frequency_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | OpenAINotGiven | None = NOT_GIVEN,
        logprobs: bool | OpenAINotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | OpenAINotGiven | None = NOT_GIVEN,
        metadata: Metadata | OpenAINotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | OpenAINotGiven | None = NOT_GIVEN,
        n: int | OpenAINotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | OpenAINotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | OpenAINotGiven | None = NOT_GIVEN,
        presence_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        reasoning_effort: str | OpenAINotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | OpenAINotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | OpenAINotGiven | None = NOT_GIVEN,
        stop: str | list[str] | OpenAINotGiven | None = NOT_GIVEN,
        store: bool | OpenAINotGiven | None = NOT_GIVEN,
        top_logprobs: int | OpenAINotGiven | None = NOT_GIVEN,
        user: str | OpenAINotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | OpenAINotGiven = NOT_GIVEN,
    ) -> ChatCompletionMessage | AsyncCompletionStream:
        pass

    async def create_stream(
        self,
        *,
        messages: list,
        model: str | None = None,
        temperature: float | None | NotGiven = NOT_GIVEN,
        max_tokens: int | None | NotGiven = None,
        tools: Iterable[ToolParam] | NotGiven = NOT_GIVEN,
        tool_choice: ToolChoice | NotGiven = NOT_GIVEN,
        response_format: ResponseFormat | NotGiven = NOT_GIVEN,
        stream_options: ChatCompletionStreamOptionsParam | NotGiven = NOT_GIVEN,
        top_p: float | NotGiven | None = NOT_GIVEN,
        skip_cutoff: bool = False,
        audio: ChatCompletionAudioParam | OpenAINotGiven | None = NOT_GIVEN,
        frequency_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | OpenAINotGiven | None = NOT_GIVEN,
        logprobs: bool | OpenAINotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | OpenAINotGiven | None = NOT_GIVEN,
        metadata: Metadata | OpenAINotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | OpenAINotGiven | None = NOT_GIVEN,
        n: int | OpenAINotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | OpenAINotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | OpenAINotGiven | None = NOT_GIVEN,
        presence_penalty: float | OpenAINotGiven | None = NOT_GIVEN,
        reasoning_effort: str | OpenAINotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | OpenAINotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | OpenAINotGiven | None = NOT_GIVEN,
        stop: str | list[str] | OpenAINotGiven | None = NOT_GIVEN,
        store: bool | OpenAINotGiven | None = NOT_GIVEN,
        top_logprobs: int | OpenAINotGiven | None = NOT_GIVEN,
        user: str | OpenAINotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        header_context: dict[str, Any] | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | OpenAINotGiven = NOT_GIVEN,
    ) -> AsyncCompletionStream:
        options = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "tools": tools,
            "tool_choice": tool_choice,
            "response_format": response_format,
            "stream_options": stream_options,
            "top_p": top_p,
            "skip_cutoff": skip_cutoff,
            "audio": audio,
            "frequency_penalty": frequency_penalty,
            "logit_bias": logit_bias,
            "logprobs": logprobs,
            "max_completion_tokens": max_completion_tokens,
            "metadata": metadata,
            "modalities": modalities,
            "n": n,
            "parallel_tool_calls": parallel_tool_calls,
            "prediction": prediction,
            "presence_penalty": presence_penalty,
            "reasoning_effort": reasoning_effort,
            "capability_policy": capability_policy,
            "thinking": thinking,
            "seed": seed,
            "service_tier": service_tier,
            "stop": stop,
            "store": store,
            "top_logprobs": top_logprobs,
            "user": user,
            "extra_headers": extra_headers,
            "header_context": header_context,
            "extra_query": extra_query,
            "extra_body": extra_body,
            "timeout": timeout,
        }
        create_completion = cast(Any, self.create_completion)
        return cast(AsyncCompletionStream, await create_completion(messages=messages, stream=True, **{key: value for key, value in options.items() if value is not NOT_GIVEN}))

    @property
    def capabilities(self) -> ModelCapabilities:
        return _effective_capabilities(self)

    async def create(
        self,
        request: ChatRequest,
        *,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
    ) -> ChatCompletionMessage | AsyncCompletionStream:
        _prepare_model(self, request.model)
        capabilities = self.capabilities
        request.validate_capabilities(capabilities, capability_policy, backend_name=self.backend_name.value)
        create_completion = cast(Any, self.create_completion)
        return cast(
            ChatCompletionMessage | AsyncCompletionStream,
            await create_completion(**request.to_completion_kwargs(self.backend_name.value), capability_policy=CapabilityPolicy.PASSTHROUGH),
        )

    async def model_list(self):
        _raw_client = self.raw_client
        if "openai" in sys.modules:
            from openai import AsyncOpenAI, AsyncAzureOpenAI

            if isinstance(_raw_client, AsyncOpenAI | AsyncAzureOpenAI):
                return (await _raw_client.models.list()).model_dump()
        from ._anthropic_http import AsyncAnthropicHTTPClient

        if isinstance(_raw_client, AsyncAnthropicHTTPClient):
            return await _raw_client.model_list()
        raise ValueError(f"Unsupported client type: {type(_raw_client)}")
