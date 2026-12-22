from __future__ import annotations

# @Author: Bi Ying
# @Date:   2024-07-26 14:48:55
from collections.abc import Iterable, Mapping
from typing import Any, TYPE_CHECKING, overload, Literal, cast

import httpx2

from ..types import defaults as defs
from .utils import cutoff_messages, get_message_token_counts
from ..types.chat_request import CapabilityPolicy
from .reasoning import NOT_GIVEN, is_not_given, merge_reasoning_body, resolve_reasoning_effort
from .base_client import _prepare_model, BaseChatClient, BaseAsyncChatClient
from .message_normalizer import format_messages_alternate, refactor_into_openai_messages
from ..types.response import ChatCompletionMessage, ResponseMetadata
from .finish_evidence import CompletionStream, AsyncCompletionStream, stream_metadata, set_finish_reason, observe_anthropic_event
from .stream_event_adapter import (
    adapt_anthropic_stream_event,
    build_anthropic_completion_message,
    init_anthropic_stream_state,
)
from .tool_call_parser import refactor_tool_choice, refactor_tool_use_params
from ..types.enums import ContextLengthControlType, BackendType
from ._anthropic_http import AnthropicHTTPClient, AsyncAnthropicHTTPClient, Request, async_events, events
from ..types._anthropic import ANTHROPIC_NOT_GIVEN

if TYPE_CHECKING:
    from httpx2._types import QueryParamTypes
    from ..types._anthropic import ThinkingConfigParam
    from openai._types import Headers, Query, Body
    from openai.types.shared_params.metadata import Metadata
    from openai.types.chat.completion_create_params import ResponseFormat
    from openai.types.chat.chat_completion_modality import ChatCompletionModality
    from openai.types.chat.chat_completion_audio_param import ChatCompletionAudioParam
    from openai.types.chat.chat_completion_stream_options_param import ChatCompletionStreamOptionsParam
    from openai.types.chat.chat_completion_prediction_content_param import ChatCompletionPredictionContentParam
    from ..types.llm_parameters import NotGiven, ToolParam, ToolChoice, ModelSetting
    from ..settings import Settings
    from ..types.settings import SettingsDict


def _messages_request(
    *,
    model: str,
    model_id: str,
    setting: ModelSetting,
    messages: list,
    stream: bool,
    cutoff: bool,
    temperature: object,
    top_p: object,
    max_tokens: int | None | NotGiven,
    tools: Iterable[ToolParam] | NotGiven,
    tool_choice: ToolChoice | NotGiven,
    extra_body: dict,
    headers: Headers | None,
    query: Query | None,
    timeout: float | httpx2.Timeout | None | NotGiven,
) -> Request:
    if not messages:
        raise ValueError("Anthropic requires at least one message")
    if messages[0]["role"] == "system":
        extra_body.setdefault("system", messages[0]["content"])
        messages = messages[1:]
    if cutoff:
        messages = cutoff_messages(messages, max_count=setting.context_length, backend=BackendType.Anthropic, model=model)
    messages = format_messages_alternate(messages)
    if tools and not is_not_given(tools):
        tools = list(tools)
        extra_body.setdefault("tools", refactor_tool_use_params(tools))
    if not is_not_given(tool_choice):
        extra_body.setdefault("tool_choice", refactor_tool_choice(tool_choice))
    if not max_tokens:
        used = get_message_token_counts(messages=messages, tools=tools, model=model, native_multimodal=setting.native_multimodal)
        max_tokens = max(1, setting.context_length - used)
        if setting.max_output_tokens is not None:
            max_tokens = min(max_tokens, setting.max_output_tokens)
    for key, value in (("temperature", temperature), ("top_p", top_p)):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            extra_body.setdefault(key, value)
    if "stream" in extra_body and extra_body["stream"] is not stream:
        raise ValueError("Conflicting stream values")
    body = {"max_tokens": max_tokens, "messages": messages, **extra_body, "model": model_id, "stream": stream}
    return Request(body, cast("Mapping[str, str] | None", headers), cast("QueryParamTypes | None", query), ANTHROPIC_NOT_GIVEN if is_not_given(timeout) else timeout)


def _completion(response: httpx2.Response, evidence: ResponseMetadata) -> ChatCompletionMessage:
    data = response.json()
    set_finish_reason(evidence, data.get("stop_reason"))
    evidence.request_id = response.headers.get("request-id")
    evidence.response_id = data.get("id")
    result = build_anthropic_completion_message(data["content"], data["usage"])
    result.metadata = evidence
    return result


class AnthropicChatClient(BaseChatClient):
    DEFAULT_MODEL: str = defs.ANTHROPIC_DEFAULT_MODEL
    BACKEND_NAME: BackendType = BackendType.Anthropic

    def __init__(
        self,
        model: str = defs.ANTHROPIC_DEFAULT_MODEL,
        stream: bool = True,
        temperature: float | None | NotGiven = NOT_GIVEN,
        context_length_control: ContextLengthControlType = defs.CONTEXT_LENGTH_CONTROL,
        random_endpoint: bool = True,
        endpoint_id: str = "",
        http_client: httpx2.Client | None = None,
        backend_name: str | None = None,
        settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    ):
        super().__init__(
            model,
            stream,
            temperature,
            context_length_control,
            random_endpoint,
            endpoint_id,
            http_client,
            backend_name,
            settings,
        )
        self.model_id = None
        self.endpoint = None
        self._cached_raw_client = None
        self._delegate = None

    def _openai_client(self):
        from .openai_compatible_client import OpenAICompatibleChatClient

        # Keep the SDK connection pool tied to the selected model and endpoint.
        client = self._delegate
        if client is None or client.endpoint_id != self.endpoint_id or client.model != self.model:
            client = OpenAICompatibleChatClient(
                model=self.model,
                stream=self.stream,
                temperature=self._temperature,
                context_length_control=self.context_length_control,
                endpoint_id=self.endpoint_id,
                http_client=self.http_client,
                backend_name=self.BACKEND_NAME.value,
                settings=self.settings,
            )
            self._delegate = client
        return client

    @property
    def raw_client(self):
        if self.http_client is not None and not isinstance(self.http_client, httpx2.Client):
            raise TypeError("http_client must be an httpx2.Client; legacy httpx.Client instances are not supported")
        self.endpoint, self.model_id = self._set_endpoint()
        if self.endpoint.endpoint_type and self.endpoint.endpoint_type.startswith("openai"):
            return self._openai_client().raw_client
        if self._cached_raw_client is None or self._cached_raw_client.endpoint is not self.endpoint:
            self._cached_raw_client = AnthropicHTTPClient(self.endpoint, self.http_client)
        return self._cached_raw_client

    @overload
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
        audio: ChatCompletionAudioParam | NotGiven | None = NOT_GIVEN,
        frequency_penalty: float | NotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | NotGiven | None = NOT_GIVEN,
        logprobs: bool | NotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | NotGiven | None = NOT_GIVEN,
        metadata: Metadata | NotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | NotGiven | None = NOT_GIVEN,
        n: int | NotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | NotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | NotGiven | None = NOT_GIVEN,
        presence_penalty: float | NotGiven | None = NOT_GIVEN,
        reasoning_effort: str | NotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | NotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | NotGiven | None = NOT_GIVEN,
        stop: str | list[str] | NotGiven | None = NOT_GIVEN,
        store: bool | NotGiven | None = NOT_GIVEN,
        top_logprobs: int | NotGiven | None = NOT_GIVEN,
        user: str | NotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        header_context: dict[str, Any] | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | NotGiven = NOT_GIVEN,
    ) -> ChatCompletionMessage:
        pass

    @overload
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
        audio: ChatCompletionAudioParam | NotGiven | None = NOT_GIVEN,
        frequency_penalty: float | NotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | NotGiven | None = NOT_GIVEN,
        logprobs: bool | NotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | NotGiven | None = NOT_GIVEN,
        metadata: Metadata | NotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | NotGiven | None = NOT_GIVEN,
        n: int | NotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | NotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | NotGiven | None = NOT_GIVEN,
        presence_penalty: float | NotGiven | None = NOT_GIVEN,
        reasoning_effort: str | NotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | NotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | NotGiven | None = NOT_GIVEN,
        stop: str | list[str] | NotGiven | None = NOT_GIVEN,
        store: bool | NotGiven | None = NOT_GIVEN,
        top_logprobs: int | NotGiven | None = NOT_GIVEN,
        user: str | NotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        header_context: dict[str, Any] | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | NotGiven = NOT_GIVEN,
    ) -> CompletionStream:
        pass

    @overload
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
        audio: ChatCompletionAudioParam | NotGiven | None = NOT_GIVEN,
        frequency_penalty: float | NotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | NotGiven | None = NOT_GIVEN,
        logprobs: bool | NotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | NotGiven | None = NOT_GIVEN,
        metadata: Metadata | NotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | NotGiven | None = NOT_GIVEN,
        n: int | NotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | NotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | NotGiven | None = NOT_GIVEN,
        presence_penalty: float | NotGiven | None = NOT_GIVEN,
        reasoning_effort: str | NotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | NotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | NotGiven | None = NOT_GIVEN,
        stop: str | list[str] | NotGiven | None = NOT_GIVEN,
        store: bool | NotGiven | None = NOT_GIVEN,
        top_logprobs: int | NotGiven | None = NOT_GIVEN,
        user: str | NotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        header_context: dict[str, Any] | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | NotGiven = NOT_GIVEN,
    ) -> ChatCompletionMessage | CompletionStream:
        pass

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
        audio: ChatCompletionAudioParam | NotGiven | None = NOT_GIVEN,
        frequency_penalty: float | NotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | NotGiven | None = NOT_GIVEN,
        logprobs: bool | NotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | NotGiven | None = NOT_GIVEN,
        metadata: Metadata | NotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | NotGiven | None = NOT_GIVEN,
        n: int | NotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | NotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | NotGiven | None = NOT_GIVEN,
        presence_penalty: float | NotGiven | None = NOT_GIVEN,
        reasoning_effort: str | NotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | NotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | NotGiven | None = NOT_GIVEN,
        stop: str | list[str] | NotGiven | None = NOT_GIVEN,
        store: bool | NotGiven | None = NOT_GIVEN,
        top_logprobs: int | NotGiven | None = NOT_GIVEN,
        user: str | NotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        header_context: dict[str, Any] | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | NotGiven = NOT_GIVEN,
    ):
        endpoint, model_id = _prepare_model(self, model)
        if stream is not None:
            self.stream = stream
        if temperature is not None:
            self.temperature = temperature

        extra_headers = self._resolve_request_headers(
            extra_headers=extra_headers,
            header_context=header_context,
            model=model,
            user=user,
        )

        if endpoint.endpoint_type and endpoint.endpoint_type.startswith("openai"):
            client = self._openai_client()
            formatted_messages = refactor_into_openai_messages(messages)
            options = {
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
            options = {key: value for key, value in options.items() if not is_not_given(value)}
            if not self.stream:
                options.pop("stream_options", None)

            if self.stream:
                evidence = stream_metadata(self.backend_name.value, model_id)

                def _generator():
                    response = client.create_completion(messages=formatted_messages, model=model, stream=True, **options)
                    yield from CompletionStream(response, evidence)

                return CompletionStream(_generator(), evidence)
            return client.create_completion(messages=formatted_messages, model=model, stream=False, **options)

        effort, body = resolve_reasoning_effort(reasoning_effort, cast("Mapping | None", extra_body), "anthropic", self.backend_name.value, model_id)
        self.capabilities.validate_reasoning_effort(effort, self.model, capability_policy)
        if thinking is not None and not is_not_given(thinking):
            body = merge_reasoning_body(body, {"thinking": thinking})

        request = _messages_request(
            model=self.model,
            model_id=model_id,
            setting=self.model_setting,
            messages=messages,
            stream=self.stream,
            cutoff=not skip_cutoff and self.context_length_control == ContextLengthControlType.Latest,
            temperature=self._temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            extra_body=body,
            headers=extra_headers,
            query=extra_query,
            timeout=timeout,
        )
        raw_client = self.raw_client
        assert request.body is not None
        self._acquire_rate_limit(endpoint, self.model, request.body["messages"])
        if not self.stream:
            evidence = ResponseMetadata(provider=self.backend_name.value, model=model_id)
            return _completion(raw_client.send(request), evidence)

        evidence = stream_metadata(self.backend_name.value, model_id)

        def generator():
            response = raw_client.send(request)
            try:
                evidence.request_id = response.headers.get("request-id")
                state = init_anthropic_stream_state(capture_raw=False)
                for chunk in events(response):
                    observe_anthropic_event(evidence, chunk)
                    message = adapt_anthropic_stream_event(chunk, state)
                    if message is not None:
                        yield message
            finally:
                response.close()

        return CompletionStream(generator(), evidence)


class AsyncAnthropicChatClient(BaseAsyncChatClient):
    DEFAULT_MODEL: str = defs.ANTHROPIC_DEFAULT_MODEL
    BACKEND_NAME: BackendType = BackendType.Anthropic

    def __init__(
        self,
        model: str = defs.ANTHROPIC_DEFAULT_MODEL,
        stream: bool = True,
        temperature: float | None | NotGiven = NOT_GIVEN,
        context_length_control: ContextLengthControlType = defs.CONTEXT_LENGTH_CONTROL,
        random_endpoint: bool = True,
        endpoint_id: str = "",
        http_client: httpx2.AsyncClient | None = None,
        backend_name: str | None = None,
        settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    ):
        super().__init__(
            model,
            stream,
            temperature,
            context_length_control,
            random_endpoint,
            endpoint_id,
            http_client,
            backend_name,
            settings,
        )
        self.model_id = None
        self.endpoint = None
        self._cached_raw_client = None
        self._delegate = None

    def _openai_client(self):
        from .openai_compatible_client import AsyncOpenAICompatibleChatClient

        # Keep the SDK connection pool tied to the selected model and endpoint.
        client = self._delegate
        if client is None or client.endpoint_id != self.endpoint_id or client.model != self.model:
            client = AsyncOpenAICompatibleChatClient(
                model=self.model,
                stream=self.stream,
                temperature=self._temperature,
                context_length_control=self.context_length_control,
                endpoint_id=self.endpoint_id,
                http_client=self.http_client,
                backend_name=self.BACKEND_NAME.value,
                settings=self.settings,
            )
            self._delegate = client
        return client

    @property
    def raw_client(self):
        if self.http_client is not None and not isinstance(self.http_client, httpx2.AsyncClient):
            raise TypeError("http_client must be an httpx2.AsyncClient; legacy httpx.Client instances are not supported")
        self.endpoint, self.model_id = self._set_endpoint()
        if self.endpoint.endpoint_type and self.endpoint.endpoint_type.startswith("openai"):
            return self._openai_client().raw_client
        if self._cached_raw_client is None or self._cached_raw_client.endpoint is not self.endpoint:
            self._cached_raw_client = AsyncAnthropicHTTPClient(self.endpoint, self.http_client)
        return self._cached_raw_client

    @overload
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
        audio: ChatCompletionAudioParam | NotGiven | None = NOT_GIVEN,
        frequency_penalty: float | NotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | NotGiven | None = NOT_GIVEN,
        logprobs: bool | NotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | NotGiven | None = NOT_GIVEN,
        metadata: Metadata | NotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | NotGiven | None = NOT_GIVEN,
        n: int | NotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | NotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | NotGiven | None = NOT_GIVEN,
        presence_penalty: float | NotGiven | None = NOT_GIVEN,
        reasoning_effort: str | NotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | NotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | NotGiven | None = NOT_GIVEN,
        stop: str | list[str] | NotGiven | None = NOT_GIVEN,
        store: bool | NotGiven | None = NOT_GIVEN,
        top_logprobs: int | NotGiven | None = NOT_GIVEN,
        user: str | NotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        header_context: dict[str, Any] | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | NotGiven = NOT_GIVEN,
    ) -> ChatCompletionMessage:
        pass

    @overload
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
        audio: ChatCompletionAudioParam | NotGiven | None = NOT_GIVEN,
        frequency_penalty: float | NotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | NotGiven | None = NOT_GIVEN,
        logprobs: bool | NotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | NotGiven | None = NOT_GIVEN,
        metadata: Metadata | NotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | NotGiven | None = NOT_GIVEN,
        n: int | NotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | NotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | NotGiven | None = NOT_GIVEN,
        presence_penalty: float | NotGiven | None = NOT_GIVEN,
        reasoning_effort: str | NotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | NotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | NotGiven | None = NOT_GIVEN,
        stop: str | list[str] | NotGiven | None = NOT_GIVEN,
        store: bool | NotGiven | None = NOT_GIVEN,
        top_logprobs: int | NotGiven | None = NOT_GIVEN,
        user: str | NotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        header_context: dict[str, Any] | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | NotGiven = NOT_GIVEN,
    ) -> AsyncCompletionStream:
        pass

    @overload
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
        audio: ChatCompletionAudioParam | NotGiven | None = NOT_GIVEN,
        frequency_penalty: float | NotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | NotGiven | None = NOT_GIVEN,
        logprobs: bool | NotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | NotGiven | None = NOT_GIVEN,
        metadata: Metadata | NotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | NotGiven | None = NOT_GIVEN,
        n: int | NotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | NotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | NotGiven | None = NOT_GIVEN,
        presence_penalty: float | NotGiven | None = NOT_GIVEN,
        reasoning_effort: str | NotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | NotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | NotGiven | None = NOT_GIVEN,
        stop: str | list[str] | NotGiven | None = NOT_GIVEN,
        store: bool | NotGiven | None = NOT_GIVEN,
        top_logprobs: int | NotGiven | None = NOT_GIVEN,
        user: str | NotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        header_context: dict[str, Any] | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | NotGiven = NOT_GIVEN,
    ) -> ChatCompletionMessage | AsyncCompletionStream:
        pass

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
        audio: ChatCompletionAudioParam | NotGiven | None = NOT_GIVEN,
        frequency_penalty: float | NotGiven | None = NOT_GIVEN,
        logit_bias: dict[str, int] | NotGiven | None = NOT_GIVEN,
        logprobs: bool | NotGiven | None = NOT_GIVEN,
        max_completion_tokens: int | NotGiven | None = NOT_GIVEN,
        metadata: Metadata | NotGiven | None = NOT_GIVEN,
        modalities: list[ChatCompletionModality] | NotGiven | None = NOT_GIVEN,
        n: int | NotGiven | None = NOT_GIVEN,
        parallel_tool_calls: bool | NotGiven = NOT_GIVEN,
        prediction: ChatCompletionPredictionContentParam | NotGiven | None = NOT_GIVEN,
        presence_penalty: float | NotGiven | None = NOT_GIVEN,
        reasoning_effort: str | NotGiven | None = NOT_GIVEN,
        capability_policy: CapabilityPolicy = CapabilityPolicy.WARN,
        thinking: ThinkingConfigParam | None | NotGiven = NOT_GIVEN,
        seed: int | NotGiven | None = NOT_GIVEN,
        service_tier: Literal["auto", "default"] | NotGiven | None = NOT_GIVEN,
        stop: str | list[str] | NotGiven | None = NOT_GIVEN,
        store: bool | NotGiven | None = NOT_GIVEN,
        top_logprobs: int | NotGiven | None = NOT_GIVEN,
        user: str | NotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        header_context: dict[str, Any] | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | NotGiven = NOT_GIVEN,
    ) -> ChatCompletionMessage | AsyncCompletionStream:
        endpoint, model_id = _prepare_model(self, model)
        if stream is not None:
            self.stream = stream
        if temperature is not None:
            self.temperature = temperature

        extra_headers = self._resolve_request_headers(
            extra_headers=extra_headers,
            header_context=header_context,
            model=model,
            user=user,
        )

        if endpoint.endpoint_type and endpoint.endpoint_type.startswith("openai"):
            client = self._openai_client()
            formatted_messages = refactor_into_openai_messages(messages)
            options = {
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
            options = {key: value for key, value in options.items() if not is_not_given(value)}
            if not self.stream:
                options.pop("stream_options", None)

            if self.stream:
                evidence = stream_metadata(self.backend_name.value, model_id)

                async def _generator():
                    response = await client.create_completion(messages=formatted_messages, model=model, stream=True, **options)
                    delegated = AsyncCompletionStream(response, evidence)
                    try:
                        async for chunk in delegated:
                            yield chunk
                    finally:
                        await delegated.aclose()

                return AsyncCompletionStream(_generator(), evidence)
            return await client.create_completion(messages=formatted_messages, model=model, stream=False, **options)

        effort, body = resolve_reasoning_effort(reasoning_effort, cast("Mapping | None", extra_body), "anthropic", self.backend_name.value, model_id)
        self.capabilities.validate_reasoning_effort(effort, self.model, capability_policy)
        if thinking is not None and not is_not_given(thinking):
            body = merge_reasoning_body(body, {"thinking": thinking})

        request = _messages_request(
            model=self.model,
            model_id=model_id,
            setting=self.model_setting,
            messages=messages,
            stream=self.stream,
            cutoff=not skip_cutoff and self.context_length_control == ContextLengthControlType.Latest,
            temperature=self._temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            extra_body=body,
            headers=extra_headers,
            query=extra_query,
            timeout=timeout,
        )
        raw_client = self.raw_client
        assert request.body is not None
        await self._acquire_rate_limit(endpoint, self.model, request.body["messages"])
        if not self.stream:
            evidence = ResponseMetadata(provider=self.backend_name.value, model=model_id)
            return _completion(await raw_client.send(request), evidence)

        evidence = stream_metadata(self.backend_name.value, model_id)

        async def generator():
            response = await raw_client.send(request)
            try:
                evidence.request_id = response.headers.get("request-id")
                state = init_anthropic_stream_state(capture_raw=False)
                async for chunk in async_events(response):
                    observe_anthropic_event(evidence, chunk)
                    message = adapt_anthropic_stream_event(chunk, state)
                    if message is not None:
                        yield message
            finally:
                await response.aclose()

        return AsyncCompletionStream(generator(), evidence)
