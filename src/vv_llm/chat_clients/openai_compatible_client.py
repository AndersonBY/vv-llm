# @Author: Bi Ying
# @Date:   2024-07-26 14:48:55
import json
from asyncio import CancelledError
from functools import cached_property
from collections.abc import Iterable, Mapping
from typing import Any, TYPE_CHECKING, overload, Literal, cast

import httpx2
from openai import OpenAI, AsyncOpenAI, AzureOpenAI, AsyncAzureOpenAI, DefaultHttpx2Client, DefaultAsyncHttpx2Client
from openai._types import Headers, Query, Body
from openai.types.shared_params.metadata import Metadata
from openai.types.completion_usage import PromptTokensDetails
from openai.types.chat.completion_create_params import ResponseFormat
from openai.types.chat.chat_completion_modality import ChatCompletionModality
from openai.types.chat.chat_completion_audio_param import ChatCompletionAudioParam
from openai.types.chat.chat_completion_stream_options_param import ChatCompletionStreamOptionsParam
from openai.types.chat.chat_completion_prediction_content_param import ChatCompletionPredictionContentParam
from anthropic.types.thinking_config_param import ThinkingConfigParam

from ..types.chat_request import CapabilityPolicy, ModelCapabilities, ThinkingCapability
from .reasoning import merge_reasoning_body, resolve_reasoning_effort, normalize_gemini_body, uses_gemini_thinking_levels
from .base_client import _effective_capabilities, _prepare_model, BaseChatClient, BaseAsyncChatClient
from .utils import (
    cutoff_messages,
    get_message_token_counts,
    ToolCallContentProcessor,
    generate_tool_use_system_prompt,
)
from .message_normalizer import (
    extract_reasoning_tagged_content,
    get_thinking_tags,
    is_gemini_3_model,
    messages_for_response_api,
    process_reasoning_content,
    process_thinking_content,
    strip_reasoning_tags,
)
from ..types.response import ResponseMetadata
from .finish_evidence import (
    CompletionStream,
    AsyncCompletionStream,
    stream_metadata,
    observe_chat_chunk,
    observe_chat_response,
    observe_openai_done,
    observe_response,
    observe_response_event,
)
from .stream_event_adapter import adapt_response_api_stream_event, normalize_response_api_usage
from .tool_call_parser import tool_schema_for_response_api
from ..types import defaults as defs
from ..utilities.gcp_token import get_token_with_cache
from ..types.enums import ContextLengthControlType, BackendType
from ..types.llm_parameters import (
    NotGiven,
    NOT_GIVEN,
    OPENAI_NOT_GIVEN,
    ToolParam,
    ToolChoice,
    OpenAINotGiven,
    AnthropicNotGiven,
    Usage,
    ChatCompletionMessage,
    ChatCompletionDeltaMessage,
)

if TYPE_CHECKING:
    from ..settings import Settings
    from ..types.settings import SettingsDict


_MISSING = object()
_REASONING_THINKING_MODES = frozenset({ThinkingCapability.CONFIGURABLE, ThinkingCapability.ALWAYS_ENABLED})
_REASONING_THINKING_STRINGS = frozenset({"configurable", "always_enabled"})


def _capabilities_use_max_completion_tokens(capabilities: ModelCapabilities | Mapping[str, Any] | None) -> bool:
    if capabilities is None:
        return False
    if isinstance(capabilities, ModelCapabilities):
        return capabilities.reasoning_efforts is not None or capabilities.thinking in _REASONING_THINKING_MODES
    if isinstance(capabilities, Mapping):
        return capabilities.get("reasoning_efforts") is not None or capabilities.get("thinking") in _REASONING_THINKING_STRINGS
    return False


def _uses_max_completion_tokens(
    model_id: str | None,
    *,
    capabilities: ModelCapabilities | Mapping[str, Any] | None = None,
    backend_name: BackendType | None = None,
) -> bool:
    """Determine Chat Completions max_completion_tokens requirement from vv-llm-contract catalog metadata."""
    if (backend_name is None or backend_name is BackendType.OpenAI) and _capabilities_use_max_completion_tokens(capabilities):
        return True
    if not model_id or (backend_name is not None and backend_name is not BackendType.OpenAI):
        return False
    normalized = model_id.strip()
    if normalized.lower().startswith("openai/"):
        normalized = normalized.split("/", 1)[1]
    elif "/" in normalized:
        return False
    catalog_entry = defs.OPENAI_MODELS.get(normalized)
    if not isinstance(catalog_entry, Mapping):
        return False
    return _capabilities_use_max_completion_tokens(catalog_entry.get("capabilities"))


def _get_explicit_field(value: Any, field_name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(field_name, _MISSING)

    fields_set = getattr(value, "model_fields_set", None)
    if fields_set is not None:
        if field_name not in fields_set:
            return _MISSING
        return getattr(value, field_name, _MISSING)

    try:
        return vars(value).get(field_name, _MISSING)
    except TypeError:
        return _MISSING


def _is_valid_token_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _copy_prompt_tokens_details(value: Any) -> PromptTokensDetails | None:
    if isinstance(value, PromptTokensDetails):
        return value.model_copy()
    if isinstance(value, Mapping):
        try:
            return PromptTokensDetails.model_validate(value)
        except ValueError:
            return None
    return None


def _merge_thinking_into_extra_body(
    extra_body: Body | None,
    thinking: ThinkingConfigParam | None | NotGiven,
) -> Body | None:
    if thinking is None or isinstance(thinking, (AnthropicNotGiven, OpenAINotGiven)):
        return extra_body

    merged_extra_body = dict(cast(Mapping[str, Any], extra_body)) if extra_body is not None else {}
    merged_extra_body = merge_reasoning_body(merged_extra_body, {"thinking": thinking})
    return cast(Body, merged_extra_body)


def _cache_creation_tokens(raw_usage: Any, raw_prompt_tokens_details: Any) -> int | None:
    """Return cache writes from the top level or from ``prompt_tokens_details.cache_write_tokens``."""
    top_level = getattr(raw_usage, "cache_creation_tokens", None)  # noqa: B009
    if top_level is not None:
        return top_level
    if raw_prompt_tokens_details is _MISSING or raw_prompt_tokens_details is None:
        return None
    nested = _get_explicit_field(raw_prompt_tokens_details, "cache_write_tokens")
    return cast(int, nested) if _is_valid_token_count(nested) else None


def _normalize_openai_compatible_usage(raw_usage: Any, backend_name: BackendType | str) -> Usage | None:
    """Normalize cache reads while preserving omitted versus observed-zero semantics."""
    if raw_usage is None:
        return None

    top_level_cached_tokens = _get_explicit_field(raw_usage, "cached_tokens")
    raw_prompt_tokens_details = _get_explicit_field(raw_usage, "prompt_tokens_details")
    nested_cached_tokens = _MISSING
    prompt_tokens_details = None

    if raw_prompt_tokens_details is not _MISSING and raw_prompt_tokens_details is not None:
        nested_cached_tokens = _get_explicit_field(raw_prompt_tokens_details, "cached_tokens")
        prompt_tokens_details = _copy_prompt_tokens_details(raw_prompt_tokens_details)
        if prompt_tokens_details is not None and nested_cached_tokens is not _MISSING and not _is_valid_token_count(nested_cached_tokens):
            prompt_tokens_details = prompt_tokens_details.model_copy(update={"cached_tokens": None})

    cached_tokens = _MISSING
    for candidate in (top_level_cached_tokens, nested_cached_tokens):
        if _is_valid_token_count(candidate):
            cached_tokens = cast(int, candidate)
            break

    # Moonshot only reports cache reads on a hit; kimi-k3 also sends
    # prompt_tokens_details with cache_write_tokens alone, so an omitted read
    # count means zero unless the provider sent an explicit null/invalid value.
    if (
        cached_tokens is _MISSING
        and backend_name == BackendType.Moonshot
        and top_level_cached_tokens is _MISSING
        and nested_cached_tokens is _MISSING
        and raw_prompt_tokens_details is not None
        and (raw_prompt_tokens_details is _MISSING or prompt_tokens_details is not None)
    ):
        cached_tokens = 0

    if cached_tokens is not _MISSING:
        if prompt_tokens_details is None:
            prompt_tokens_details = PromptTokensDetails(cached_tokens=cast(int, cached_tokens))
        else:
            prompt_tokens_details = prompt_tokens_details.model_copy(update={"cached_tokens": cast(int, cached_tokens)})

    return Usage(
        completion_tokens=raw_usage.completion_tokens or 0,
        prompt_tokens=raw_usage.prompt_tokens or 0,
        total_tokens=raw_usage.total_tokens or 0,
        cache_creation_tokens=_cache_creation_tokens(raw_usage, raw_prompt_tokens_details),
        completion_tokens_details=raw_usage.completion_tokens_details,
        prompt_tokens_details=prompt_tokens_details,
    )


class OpenAICompatibleChatClient(BaseChatClient):
    DEFAULT_MODEL: str = ""
    BACKEND_NAME: BackendType

    def __init__(
        self,
        model: str = "",
        stream: bool = True,
        temperature: float | None | NotGiven = NOT_GIVEN,
        context_length_control: ContextLengthControlType = defs.CONTEXT_LENGTH_CONTROL,
        random_endpoint: bool = True,
        endpoint_id: str = "",
        http_client: httpx2.Client | None = None,
        backend_name: str | None = None,
        settings: "Settings | SettingsDict | None" = None,  # Use default settings if not provided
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

    @cached_property
    def raw_client(self) -> OpenAI | AzureOpenAI:
        if self.http_client is not None and not isinstance(self.http_client, httpx2.Client):
            raise TypeError("http_client must be an httpx2.Client; legacy httpx.Client instances are not supported")
        self.endpoint, self.model_id = self._set_endpoint()

        if self.endpoint.proxy and self.http_client is None:
            self.http_client = DefaultHttpx2Client(proxy=self.endpoint.proxy)

        if self.endpoint.is_azure or self.endpoint.endpoint_type == "openai_azure":
            if self.endpoint.api_base is None:
                raise ValueError("Azure endpoint is not set")
            return AzureOpenAI(
                azure_endpoint=self.endpoint.api_base,
                api_key=self.endpoint.api_key,
                api_version="2025-04-01-preview",
                http_client=self.http_client,
            )
        elif self.endpoint.endpoint_type == "openai_vertex":
            if self.endpoint.credentials is None:
                raise ValueError("OpenAI Vertex endpoint requires credentials")
            access_token, expires_at = get_token_with_cache(
                credentials=self.endpoint.credentials,
                proxy=self.endpoint.proxy,
                cached_token=self.endpoint.access_token,
                cached_expires_at=self.endpoint.access_token_expires_at,
            )
            self.endpoint.access_token = access_token
            self.endpoint.access_token_expires_at = expires_at
            return OpenAI(
                api_key=access_token,
                base_url=self.endpoint.api_base,
                http_client=self.http_client,
            )
        else:
            return OpenAI(
                api_key=self.endpoint.api_key,
                base_url=self.endpoint.api_base,
                http_client=self.http_client,
            )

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
    ):
        _prepare_model(self, model)
        if stream is not None:
            self.stream = stream
        if isinstance(temperature, AnthropicNotGiven):
            temperature = NOT_GIVEN
        if temperature is not None:
            self.temperature = temperature
        if isinstance(top_p, AnthropicNotGiven):
            top_p = NOT_GIVEN
        if isinstance(max_tokens, AnthropicNotGiven):
            max_tokens = NOT_GIVEN
        if isinstance(stream_options, AnthropicNotGiven):
            stream_options = NOT_GIVEN
        extra_body = _merge_thinking_into_extra_body(extra_body, thinking)

        effort, extra_body = resolve_reasoning_effort(reasoning_effort, extra_body, "responses" if self.endpoint.response_api else "chat", self.backend_name.value, self.model_id)
        self.capabilities.validate_reasoning_effort(effort, self.model, capability_policy)
        if not self.endpoint.response_api:
            extra_body.pop("reasoning_effort", None)
            reasoning_effort = effort if effort is not None else NOT_GIVEN

        raw_client = self.raw_client  # 调用完 self.raw_client 后，self.model_id 会被赋值
        self.model_setting = self.backend_settings.models[self.model]
        if self.model_id is None:
            self.model_id = self.model_setting.id
        request_temperature = self.temperature
        if uses_gemini_thinking_levels(self.model_id):
            request_temperature = top_p = NOT_GIVEN
            extra_body = normalize_gemini_body(extra_body)
        extra_headers = self._resolve_request_headers(
            extra_headers=extra_headers,
            header_context=header_context,
            model=model,
            user=user,
        )

        is_gemini3 = is_gemini_3_model(self.model, self.backend_name)

        # Get thinking tags for the current backend
        start_tag, end_tag = get_thinking_tags(self.backend_name)

        if not skip_cutoff and self.context_length_control == ContextLengthControlType.Latest:
            messages = cutoff_messages(
                messages,
                max_count=self.model_setting.context_length,
                backend=self.backend_name,
                model=self.model,
            )

        if tools:
            if self.model_setting.function_call_available:
                tools_params = {"tools": tools, "tool_choice": tool_choice}
            else:
                tools_str = json.dumps(tools, ensure_ascii=False, indent=None)
                additional_system_prompt = generate_tool_use_system_prompt(tools=tools_str)
                if messages and messages[0].get("role") == "system":
                    messages[0]["content"] += "\n\n" + additional_system_prompt
                else:
                    messages.insert(0, {"role": "system", "content": additional_system_prompt})
                tools_params = {}
        else:
            tools_params = {}

        # 只有 None 的时候才自动计算，否则就设置为 NOT_GIVEN
        if max_tokens is None and not max_completion_tokens:
            max_output_tokens = self.model_setting.max_output_tokens
            native_multimodal = self.model_setting.native_multimodal
            token_counts = get_message_token_counts(messages=messages, tools=tools, model=self.model, native_multimodal=native_multimodal)
            if max_output_tokens is not None:
                max_tokens = self.model_setting.context_length - token_counts - 64
                max_tokens = min(max(max_tokens, 1), max_output_tokens)
            else:
                max_tokens = self.model_setting.context_length - token_counts - 64

        if _uses_max_completion_tokens(
            self.model_id,
            capabilities=_effective_capabilities(self) if self.backend_name is BackendType.OpenAI else None,
            backend_name=self.backend_name,
        ):
            if max_completion_tokens is NOT_GIVEN:
                max_completion_tokens = max_tokens
            max_tokens = NOT_GIVEN

        if self.endpoint is None:
            raise ValueError("Endpoint is not set")
        endpoint = self.endpoint
        model_id = cast(str, self.model_id)
        raw_client = cast(Any, raw_client)
        self._acquire_rate_limit(endpoint, self.model, messages)

        # When endpoint is configured to use the new Responses API
        evidence = stream_metadata(self.backend_name.value, model_id) if self.stream else ResponseMetadata(provider=self.backend_name.value, model=model_id)

        if endpoint.response_api:
            response_input = messages_for_response_api(messages)
            # Compute max_output_tokens for Responses API
            req_max_output_tokens = None
            if max_completion_tokens is not NOT_GIVEN and max_completion_tokens is not None:
                req_max_output_tokens = cast(int, max_completion_tokens)
            elif max_tokens is not NOT_GIVEN and max_tokens is not None:
                req_max_output_tokens = cast(int, max_tokens)

            if tools_params.get("tools", []):
                tools_params["tools"] = [tool_schema_for_response_api(tool) for tool in cast(list[Any], tools_params["tools"])]

            if self.stream:
                # Streaming via Responses API
                def generator():
                    stream_ctx = raw_client.responses.stream(
                        model=model_id,
                        input=response_input,
                        temperature=None if request_temperature is NOT_GIVEN else request_temperature,
                        top_p=None if top_p is NOT_GIVEN else top_p,
                        max_output_tokens=req_max_output_tokens,
                        extra_body=extra_body,
                        **tools_params,
                    )

                    usage = None
                    final_tool_calls: dict[int, dict] = {}
                    refusals: dict[tuple[int, int], str] = {}
                    with stream_ctx as stream_response:
                        for event in stream_response:
                            observe_response_event(evidence, event, refusals)
                            messages_to_yield, usage_from_event = adapt_response_api_stream_event(
                                event=event,
                                final_tool_calls=final_tool_calls,
                                is_gemini3=is_gemini3,
                            )
                            if usage_from_event is not None:
                                usage = usage_from_event
                            yield from messages_to_yield

                        if usage:
                            yield ChatCompletionDeltaMessage(usage=usage)

                return CompletionStream(generator(), evidence)
            else:
                # Non-streaming via Responses API
                response = raw_client.responses.create(
                    model=model_id,
                    input=response_input,
                    temperature=None if request_temperature is NOT_GIVEN else request_temperature,
                    top_p=None if top_p is NOT_GIVEN else top_p,
                    max_output_tokens=req_max_output_tokens,
                    extra_body=extra_body,
                    **tools_params,
                )

                # Build ChatCompletion-like message
                observe_response(evidence, response)
                content_text = response.output_text
                tool_calls = []
                for item in response.output or []:
                    if item.type == "function_call":
                        tool_calls.append(
                            {
                                "id": item.call_id or item.id,
                                "type": "function",
                                "function": {
                                    "name": item.name,
                                    "arguments": item.arguments,
                                },
                            }
                        )

                usage = normalize_response_api_usage(response.usage)

                result = {
                    "content": content_text,
                    "tool_calls": tool_calls or None,
                    "usage": usage,
                }
                return ChatCompletionMessage(**cast(dict[str, Any], result), metadata=evidence)

        if self.stream:
            stream_response = raw_client.chat.completions.create(
                model=model_id,
                messages=messages,
                stream=True,
                temperature=request_temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                audio=audio,
                frequency_penalty=frequency_penalty,
                logit_bias=logit_bias,
                logprobs=logprobs,
                max_completion_tokens=max_completion_tokens,
                metadata=metadata,
                modalities=modalities,
                n=n,
                parallel_tool_calls=parallel_tool_calls,
                prediction=prediction,
                presence_penalty=presence_penalty,
                reasoning_effort=reasoning_effort,
                seed=seed,
                service_tier=service_tier,
                stop=stop,
                store=store,
                top_logprobs=top_logprobs,
                user=user,
                extra_headers=extra_headers,
                extra_query=extra_query,
                extra_body=extra_body,
                timeout=timeout,
                stream_options=stream_options,
                response_format=response_format if response_format and self.model_setting.response_format_available else OPENAI_NOT_GIVEN,
                **tools_params,
            )

            observe_openai_done(stream_response, evidence)

            def generator():
                full_content = ""
                result = {}
                usage = None
                buffer = ""
                in_reasoning = False
                accumulated_reasoning = []
                accumulated_content = []

                for chunk in stream_response:
                    observe_chat_chunk(evidence, chunk)
                    if chunk.usage is not None:
                        usage = _normalize_openai_compatible_usage(chunk.usage, self.backend_name)

                    if not chunk.choices or len(chunk.choices) == 0 or not chunk.choices[0].delta:
                        if usage is not None:
                            yield ChatCompletionDeltaMessage(usage=usage)
                        continue

                    if self.model_setting.function_call_available:
                        if chunk.choices[0].delta.tool_calls:
                            for index, tool_call in enumerate(chunk.choices[0].delta.tool_calls):
                                # Provider indices identify calls across chunks, not positions in this chunk.
                                if tool_call.index is None:
                                    tool_call.index = index
                                tool_call.type = "function"  # 也是 MiniMax 的不规范导致的问题

                        # 即使支持 function call，也要处理思考标签
                        message = chunk.choices[0].delta.model_dump()
                        if "reasoning" in message and not message.get("reasoning_content"):
                            message["reasoning_content"] = message["reasoning"]
                        if is_gemini3 and chunk.choices[0].delta.tool_calls:
                            google_extras: list[dict] = []
                            for tool_call in chunk.choices[0].delta.tool_calls:
                                extra_content = getattr(tool_call, "extra_content", None)
                                if isinstance(extra_content, dict) and extra_content.get("google"):
                                    google_extras.append(extra_content["google"])
                            if google_extras:
                                message["raw_content"] = {"google": google_extras}

                        # Check for Gemini-3 thought content via extra_content
                        delta_extra_content = getattr(chunk.choices[0].delta, "extra_content", None)
                        is_thought_chunk = is_gemini3 and isinstance(delta_extra_content, dict) and delta_extra_content.get("google", {}).get("thought") is True

                        delta_content = message.get("content", "")
                        delta_reasoning_raw = cast(str | None, message.get("reasoning_content")) or ""
                        _, delta_reasoning, in_reasoning = process_reasoning_content(delta_reasoning_raw, in_reasoning, start_tag, end_tag)
                        has_reasoning_output = False
                        if delta_reasoning:
                            accumulated_reasoning.append(delta_reasoning)
                            message["reasoning_content"] = delta_reasoning
                            if not delta_content:
                                message["content"] = ""
                            has_reasoning_output = True

                        if delta_content:
                            if is_thought_chunk:
                                # Gemini-3 thought content via extra_content, treat as reasoning directly
                                _, current_reasoning_content, in_reasoning = process_reasoning_content(delta_content, in_reasoning, start_tag, end_tag)
                                if current_reasoning_content:
                                    accumulated_reasoning.append(current_reasoning_content)
                                    message["reasoning_content"] = current_reasoning_content
                                    has_reasoning_output = True
                                else:
                                    message["reasoning_content"] = ""
                                message["content"] = ""
                            else:
                                buffer += delta_content

                                # 处理缓冲区中的内容，提取思考标签
                                buffer, current_output_content, current_reasoning_content, in_reasoning = process_thinking_content(buffer, in_reasoning, start_tag, end_tag)

                                # 累积内容
                                if current_output_content:
                                    accumulated_content.append(current_output_content)
                                if current_reasoning_content:
                                    accumulated_reasoning.append(current_reasoning_content)

                                # 只要有内容变化就产生 delta
                                if current_output_content or current_reasoning_content:
                                    if current_output_content:
                                        message["content"] = current_output_content
                                    elif current_reasoning_content:
                                        message["reasoning_content"] = current_reasoning_content
                                        message["content"] = ""  # 推理时不输出普通内容
                                        has_reasoning_output = True
                                else:
                                    # 处理后没有产生任何内容（如仅包含 </thought> 标签）
                                    # 清空 content 避免标签泄露到输出
                                    message["content"] = ""
                                    if not message.get("tool_calls") and not has_reasoning_output:
                                        # 如果没有任何内容且没有 tool_calls，则跳过这个消息
                                        continue

                        yield ChatCompletionDeltaMessage(**message, usage=usage)
                    else:
                        message = chunk.choices[0].delta.model_dump()
                        if "reasoning" in message and not message.get("reasoning_content"):
                            message["reasoning_content"] = message["reasoning"]

                        # Check for Gemini-3 thought content via extra_content
                        delta_extra_content = getattr(chunk.choices[0].delta, "extra_content", None)
                        is_thought_chunk = is_gemini3 and isinstance(delta_extra_content, dict) and delta_extra_content.get("google", {}).get("thought") is True

                        delta_content = message.get("content", "")
                        delta_reasoning_raw = cast(str | None, message.get("reasoning_content")) or ""
                        _, delta_reasoning, in_reasoning = process_reasoning_content(delta_reasoning_raw, in_reasoning, start_tag, end_tag)
                        has_reasoning_output = False
                        yielded = False
                        if delta_reasoning:
                            accumulated_reasoning.append(delta_reasoning)
                            message["reasoning_content"] = delta_reasoning
                            if not delta_content:
                                message["content"] = ""
                                yield ChatCompletionDeltaMessage(**message, usage=usage)
                                continue
                            has_reasoning_output = True

                        if delta_content:
                            if is_thought_chunk:
                                # Gemini-3 thought content via extra_content, treat as reasoning directly
                                _, current_reasoning_content, in_reasoning = process_reasoning_content(delta_content, in_reasoning, start_tag, end_tag)
                                if current_reasoning_content:
                                    accumulated_reasoning.append(current_reasoning_content)
                                    message["reasoning_content"] = current_reasoning_content
                                    has_reasoning_output = True
                                else:
                                    message["reasoning_content"] = ""
                                message["content"] = ""
                                yield ChatCompletionDeltaMessage(**message, usage=usage)
                            else:
                                buffer += delta_content

                                # 处理缓冲区中的内容，提取思考标签
                                buffer, current_output_content, current_reasoning_content, in_reasoning = process_thinking_content(buffer, in_reasoning, start_tag, end_tag)

                                # 累积内容
                                if current_output_content:
                                    accumulated_content.append(current_output_content)
                                if current_reasoning_content:
                                    accumulated_reasoning.append(current_reasoning_content)
                                    has_reasoning_output = True

                                # 只要有内容变化就产生 delta
                                if current_output_content or current_reasoning_content:
                                    if current_output_content:
                                        message["content"] = current_output_content
                                    elif current_reasoning_content:
                                        message["reasoning_content"] = current_reasoning_content
                                        message["content"] = ""  # 推理时不输出普通内容

                                    if tools:
                                        full_content += current_output_content
                                        tool_call_data = ToolCallContentProcessor(full_content).tool_calls
                                        if tool_call_data:
                                            message["tool_calls"] = tool_call_data["tool_calls"]

                                    if full_content in ("<", "<|", "<|▶", "<|▶|") or full_content.startswith("<|▶|>"):
                                        message["content"] = ""
                                        result = message
                                        continue

                                    yield ChatCompletionDeltaMessage(**message, usage=usage)
                                    yielded = True
                                elif delta_content and not has_reasoning_output:
                                    # 有原始内容但处理后没有产生任何内容（如仅包含 </thought> 标签）
                                    # 清空并跳过，避免标签泄露到输出
                                    pass
                                elif delta_reasoning and not yielded:
                                    # 有 reasoning_content，但内容处理后没有产生输出（如仅包含结束标签）
                                    yield ChatCompletionDeltaMessage(**message, usage=usage)

                # 处理最后剩余的缓冲区内容
                if buffer:
                    if in_reasoning:
                        accumulated_reasoning.append(buffer)
                    else:
                        accumulated_content.append(buffer)

                    final_message: dict[str, Any] = {}
                    if accumulated_content:
                        final_content = "".join(accumulated_content)
                        if final_content.strip():  # 只有当内容非空时才输出
                            final_message["content"] = final_content

                    if accumulated_reasoning:
                        final_reasoning = "".join(accumulated_reasoning)
                        if final_reasoning.strip():  # 只有当推理内容非空时才输出
                            final_message["reasoning_content"] = final_reasoning

                    if final_message:
                        yield ChatCompletionDeltaMessage(**final_message, usage=usage)

                if result:
                    yield ChatCompletionDeltaMessage(**result, usage=usage)

            return CompletionStream(generator(), evidence)
        else:
            response = raw_client.chat.completions.create(
                model=model_id,
                messages=messages,
                stream=False,
                temperature=request_temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                audio=audio,
                frequency_penalty=frequency_penalty,
                logit_bias=logit_bias,
                logprobs=logprobs,
                max_completion_tokens=max_completion_tokens,
                metadata=metadata,
                modalities=modalities,
                n=n,
                parallel_tool_calls=parallel_tool_calls,
                prediction=prediction,
                presence_penalty=presence_penalty,
                reasoning_effort=reasoning_effort,
                seed=seed,
                service_tier=service_tier,
                stop=stop,
                store=store,
                top_logprobs=top_logprobs,
                user=user,
                extra_headers=extra_headers,
                extra_query=extra_query,
                extra_body=extra_body,
                timeout=timeout,
                stream_options=stream_options,
                response_format=response_format if response_format and self.model_setting.response_format_available else OPENAI_NOT_GIVEN,
                **tools_params,
            )

            if not response.choices:
                raise ValueError(f"No response choices: {response}")

            observe_chat_response(evidence, response)
            message_obj = response.choices[0].message
            reasoning_content = getattr(message_obj, "reasoning_content", None)
            if reasoning_content is None:
                reasoning_content = getattr(message_obj, "reasoning", None)
            reasoning_content = strip_reasoning_tags(reasoning_content, start_tag, end_tag)
            result = {
                "content": message_obj.content,
                "reasoning_content": reasoning_content,
                "usage": _normalize_openai_compatible_usage(response.usage, self.backend_name),
            }

            if not result["reasoning_content"] and result["content"]:
                result["content"], extracted_reasoning = extract_reasoning_tagged_content(result["content"])
                if extracted_reasoning:
                    result["reasoning_content"] = extracted_reasoning

            if tools:
                if self.model_setting.function_call_available:
                    if response.choices[0].message.tool_calls:
                        result["tool_calls"] = [{**tool_call.model_dump(), "type": "function"} for tool_call in response.choices[0].message.tool_calls]
                else:
                    tool_call_content_processor = ToolCallContentProcessor(result["content"])
                    tool_call_data = tool_call_content_processor.tool_calls
                    if tool_call_data:
                        result["tool_calls"] = tool_call_data["tool_calls"]
                        result["content"] = tool_call_content_processor.non_tool_content

            # 对 Gemini 3 模型保留 Google 扩展信息（如 thought_signature），以便上层可以按文档转发
            if is_gemini3 and getattr(response.choices[0].message, "tool_calls", None):
                google_extras: list[dict] = []
                for tool_call in response.choices[0].message.tool_calls:
                    extra_content = getattr(tool_call, "extra_content", None)
                    if isinstance(extra_content, dict) and extra_content.get("google"):
                        google_extras.append(extra_content["google"])
                if google_extras:
                    result["raw_content"] = [{"google": google_extras}]

            return ChatCompletionMessage(**cast(dict[str, Any], result), metadata=evidence)


class AsyncOpenAICompatibleChatClient(BaseAsyncChatClient):
    DEFAULT_MODEL: str = ""
    BACKEND_NAME: BackendType

    def __init__(
        self,
        model: str = "",
        stream: bool = True,
        temperature: float | None | NotGiven = NOT_GIVEN,
        context_length_control: ContextLengthControlType = defs.CONTEXT_LENGTH_CONTROL,
        random_endpoint: bool = True,
        endpoint_id: str = "",
        http_client: httpx2.AsyncClient | None = None,
        backend_name: str | None = None,
        settings: "Settings | SettingsDict | None" = None,  # Use default settings if not provided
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

    @cached_property
    def raw_client(self):
        if self.http_client is not None and not isinstance(self.http_client, httpx2.AsyncClient):
            raise TypeError("http_client must be an httpx2.AsyncClient; legacy httpx.AsyncClient instances are not supported")
        self.endpoint, self.model_id = self._set_endpoint()

        if self.endpoint.proxy and self.http_client is None:
            self.http_client = DefaultAsyncHttpx2Client(proxy=self.endpoint.proxy)

        if self.endpoint.is_azure or self.endpoint.endpoint_type == "openai_azure":
            if self.endpoint.api_base is None:
                raise ValueError("Azure endpoint is not set")
            return AsyncAzureOpenAI(
                azure_endpoint=self.endpoint.api_base,
                api_key=self.endpoint.api_key,
                api_version="2025-04-01-preview",
                http_client=self.http_client,
            )
        elif self.endpoint.endpoint_type == "openai_vertex":
            if self.endpoint.credentials is None:
                raise ValueError("OpenAI Vertex endpoint requires credentials")
            access_token, expires_at = get_token_with_cache(
                credentials=self.endpoint.credentials,
                proxy=self.endpoint.proxy,
                cached_token=self.endpoint.access_token,
                cached_expires_at=self.endpoint.access_token_expires_at,
            )
            self.endpoint.access_token = access_token
            self.endpoint.access_token_expires_at = expires_at
            return AsyncOpenAI(
                api_key=access_token,
                base_url=self.endpoint.api_base,
                http_client=self.http_client,
            )
        else:
            return AsyncOpenAI(
                api_key=self.endpoint.api_key,
                base_url=self.endpoint.api_base,
                http_client=self.http_client,
            )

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
    ) -> ChatCompletionMessage | AsyncCompletionStream:
        _prepare_model(self, model)
        if stream is not None:
            self.stream = stream
        if isinstance(temperature, AnthropicNotGiven):
            temperature = NOT_GIVEN
        if temperature is not None:
            self.temperature = temperature
        if isinstance(top_p, AnthropicNotGiven):
            top_p = NOT_GIVEN
        if isinstance(max_tokens, AnthropicNotGiven):
            max_tokens = NOT_GIVEN
        if isinstance(stream_options, AnthropicNotGiven):
            stream_options = NOT_GIVEN
        extra_body = _merge_thinking_into_extra_body(extra_body, thinking)

        effort, extra_body = resolve_reasoning_effort(reasoning_effort, extra_body, "responses" if self.endpoint.response_api else "chat", self.backend_name.value, self.model_id)
        self.capabilities.validate_reasoning_effort(effort, self.model, capability_policy)
        if not self.endpoint.response_api:
            extra_body.pop("reasoning_effort", None)
            reasoning_effort = effort if effort is not None else NOT_GIVEN

        raw_client = self.raw_client  # 调用完 self.raw_client 后，self.model_id 会被赋值
        self.model_setting = self.backend_settings.models[self.model]
        if self.model_id is None:
            self.model_id = self.model_setting.id
        request_temperature = self.temperature
        if uses_gemini_thinking_levels(self.model_id):
            request_temperature = top_p = NOT_GIVEN
            extra_body = normalize_gemini_body(extra_body)
        extra_headers = self._resolve_request_headers(
            extra_headers=extra_headers,
            header_context=header_context,
            model=model,
            user=user,
        )

        is_gemini3 = is_gemini_3_model(self.model, self.backend_name)

        # Get thinking tags for the current backend
        start_tag, end_tag = get_thinking_tags(self.backend_name)

        if not skip_cutoff and self.context_length_control == ContextLengthControlType.Latest:
            messages = cutoff_messages(
                messages,
                max_count=self.model_setting.context_length,
                backend=self.backend_name,
                model=self.model,
            )

        if tools:
            if self.model_setting.function_call_available:
                tools_params = {"tools": tools, "tool_choice": tool_choice}
            else:
                tools_str = json.dumps(tools, ensure_ascii=False, indent=None)
                additional_system_prompt = generate_tool_use_system_prompt(tools=tools_str)
                if messages and messages[0].get("role") == "system":
                    messages[0]["content"] += "\n\n" + additional_system_prompt
                else:
                    messages.insert(0, {"role": "system", "content": additional_system_prompt})
                tools_params = {}
        else:
            tools_params = {}

        # 只有 None 的时候才自动计算，否则就设置为 NOT_GIVEN
        if max_tokens is None and not max_completion_tokens:
            max_output_tokens = self.model_setting.max_output_tokens
            native_multimodal = self.model_setting.native_multimodal
            token_counts = get_message_token_counts(messages=messages, tools=tools, model=self.model, native_multimodal=native_multimodal)
            if max_output_tokens is not None:
                max_tokens = self.model_setting.context_length - token_counts - 64
                max_tokens = min(max(max_tokens, 1), max_output_tokens)
            else:
                max_tokens = self.model_setting.context_length - token_counts - 64

        if _uses_max_completion_tokens(
            self.model_id,
            capabilities=_effective_capabilities(self) if self.backend_name is BackendType.OpenAI else None,
            backend_name=self.backend_name,
        ):
            if max_completion_tokens is NOT_GIVEN:
                max_completion_tokens = max_tokens
            max_tokens = NOT_GIVEN

        if self.endpoint is None:
            raise ValueError("Endpoint is not set")
        endpoint = self.endpoint
        model_id = cast(str, self.model_id)
        raw_client = cast(Any, raw_client)
        await self._acquire_rate_limit(endpoint, self.model, messages)

        # When endpoint is configured to use the new Responses API
        evidence = stream_metadata(self.backend_name.value, model_id) if self.stream else ResponseMetadata(provider=self.backend_name.value, model=model_id)

        if endpoint.response_api:
            response_input = messages_for_response_api(messages)
            req_max_output_tokens = None
            if max_completion_tokens is not NOT_GIVEN and max_completion_tokens is not None:
                req_max_output_tokens = cast(int, max_completion_tokens)
            elif max_tokens is not NOT_GIVEN and max_tokens is not None:
                req_max_output_tokens = cast(int, max_tokens)

            if tools_params.get("tools", []):
                tools_params["tools"] = [tool_schema_for_response_api(tool) for tool in cast(list[Any], tools_params["tools"])]

            if self.stream:

                async def _generator():
                    usage = None
                    final_tool_calls: dict[int, dict] = {}
                    refusals: dict[tuple[int, int], str] = {}
                    closing = False
                    try:
                        # Async streaming via Responses API
                        async with raw_client.responses.stream(
                            model=model_id,
                            input=response_input,
                            temperature=None if request_temperature is NOT_GIVEN else request_temperature,
                            top_p=None if top_p is NOT_GIVEN else top_p,
                            max_output_tokens=req_max_output_tokens,
                            extra_body=extra_body,
                            **tools_params,
                        ) as stream_response:
                            async for event in stream_response:
                                observe_response_event(evidence, event, refusals)
                                messages_to_yield, usage_from_event = adapt_response_api_stream_event(
                                    event=event,
                                    final_tool_calls=final_tool_calls,
                                    is_gemini3=is_gemini3,
                                )
                                if usage_from_event is not None:
                                    usage = usage_from_event
                                for message in messages_to_yield:
                                    yield message

                    except (GeneratorExit, CancelledError):
                        closing = True
                        raise
                    finally:
                        if usage and not closing:
                            yield ChatCompletionDeltaMessage(usage=usage)

                return AsyncCompletionStream(_generator(), evidence)
            else:
                response = await raw_client.responses.create(
                    model=model_id,
                    input=response_input,
                    temperature=None if request_temperature is NOT_GIVEN else request_temperature,
                    top_p=None if top_p is NOT_GIVEN else top_p,
                    max_output_tokens=req_max_output_tokens,
                    extra_body=extra_body,
                    **tools_params,
                )

                observe_response(evidence, response)
                content_text = response.output_text
                tool_calls = []
                for item in response.output or []:
                    if item.type == "function_call":
                        tool_calls.append(
                            {
                                "id": item.call_id or item.id,
                                "type": "function",
                                "function": {
                                    "name": item.name,
                                    "arguments": item.arguments,
                                },
                            }
                        )

                usage = normalize_response_api_usage(response.usage)

                result = {
                    "content": content_text,
                    "tool_calls": tool_calls or None,
                    "usage": usage,
                }
                return ChatCompletionMessage(**cast(dict[str, Any], result), metadata=evidence)

        if self.stream:
            stream_response = await raw_client.chat.completions.create(
                model=model_id,
                messages=messages,
                stream=self.stream,
                temperature=request_temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                audio=audio,
                frequency_penalty=frequency_penalty,
                logit_bias=logit_bias,
                logprobs=logprobs,
                max_completion_tokens=max_completion_tokens,
                metadata=metadata,
                modalities=modalities,
                n=n,
                parallel_tool_calls=parallel_tool_calls,
                prediction=prediction,
                presence_penalty=presence_penalty,
                reasoning_effort=reasoning_effort,
                seed=seed,
                service_tier=service_tier,
                stop=stop,
                store=store,
                top_logprobs=top_logprobs,
                user=user,
                extra_headers=extra_headers,
                extra_query=extra_query,
                extra_body=extra_body,
                timeout=timeout,
                stream_options=stream_options,
                response_format=response_format if response_format and self.model_setting.response_format_available else OPENAI_NOT_GIVEN,
                **tools_params,
            )

            observe_openai_done(stream_response, evidence)

            async def _generator():
                full_content = ""
                result = {}
                usage = None
                buffer = ""
                in_reasoning = False
                accumulated_reasoning = []
                accumulated_content = []

                try:
                    async for chunk in stream_response:
                        observe_chat_chunk(evidence, chunk)
                        if chunk.usage is not None:
                            usage = _normalize_openai_compatible_usage(chunk.usage, self.backend_name)

                        if not chunk.choices or len(chunk.choices) == 0 or not chunk.choices[0].delta:
                            if usage is not None:
                                yield ChatCompletionDeltaMessage(usage=usage)
                            continue

                        if self.model_setting.function_call_available:
                            if chunk.choices[0].delta.tool_calls:
                                for index, tool_call in enumerate(chunk.choices[0].delta.tool_calls):
                                    # Provider indices identify calls across chunks, not positions in this chunk.
                                    if tool_call.index is None:
                                        tool_call.index = index
                                    tool_call.type = "function"

                            # 即使支持 function call，也要处理思考标签
                            message = chunk.choices[0].delta.model_dump()
                            if "reasoning" in message and not message.get("reasoning_content"):
                                message["reasoning_content"] = message["reasoning"]
                            if is_gemini3 and chunk.choices[0].delta.tool_calls:
                                google_extras: list[dict] = []
                                for tool_call in chunk.choices[0].delta.tool_calls:
                                    extra_content = getattr(tool_call, "extra_content", None)
                                    if isinstance(extra_content, dict) and extra_content.get("google"):
                                        google_extras.append(extra_content["google"])
                                if google_extras:
                                    message["raw_content"] = {"google": google_extras}

                            # Check for Gemini-3 thought content via extra_content
                            delta_extra_content = getattr(chunk.choices[0].delta, "extra_content", None)
                            is_thought_chunk = is_gemini3 and isinstance(delta_extra_content, dict) and delta_extra_content.get("google", {}).get("thought") is True

                            delta_content = message.get("content", "")
                            delta_reasoning_raw = cast(str | None, message.get("reasoning_content")) or ""
                            _, delta_reasoning, in_reasoning = process_reasoning_content(delta_reasoning_raw, in_reasoning, start_tag, end_tag)
                            has_reasoning_output = False
                            if delta_reasoning:
                                accumulated_reasoning.append(delta_reasoning)
                                message["reasoning_content"] = delta_reasoning
                                if not delta_content:
                                    message["content"] = ""
                                has_reasoning_output = True

                            if delta_content:
                                if is_thought_chunk:
                                    # Gemini-3 thought content via extra_content, treat as reasoning directly
                                    _, current_reasoning_content, in_reasoning = process_reasoning_content(delta_content, in_reasoning, start_tag, end_tag)
                                    if current_reasoning_content:
                                        accumulated_reasoning.append(current_reasoning_content)
                                        message["reasoning_content"] = current_reasoning_content
                                        has_reasoning_output = True
                                    else:
                                        message["reasoning_content"] = ""
                                    message["content"] = ""
                                else:
                                    buffer += delta_content

                                    # 处理缓冲区中的内容，提取思考标签
                                    buffer, current_output_content, current_reasoning_content, in_reasoning = process_thinking_content(buffer, in_reasoning, start_tag, end_tag)

                                    # 累积内容
                                    if current_output_content:
                                        accumulated_content.append(current_output_content)
                                    if current_reasoning_content:
                                        accumulated_reasoning.append(current_reasoning_content)

                                    # 只要有内容变化就产生 delta
                                    if current_output_content or current_reasoning_content:
                                        if current_output_content:
                                            message["content"] = current_output_content
                                        elif current_reasoning_content:
                                            message["reasoning_content"] = current_reasoning_content
                                            message["content"] = ""  # 推理时不输出普通内容
                                            has_reasoning_output = True
                                    else:
                                        # 处理后没有产生任何内容（如仅包含 </thought> 标签）
                                        # 清空 content 避免标签泄露到输出
                                        message["content"] = ""
                                        if not message.get("tool_calls") and not has_reasoning_output:
                                            # 如果没有任何内容且没有 tool_calls，则跳过这个消息
                                            continue

                            yield ChatCompletionDeltaMessage(**message, usage=usage)
                        else:
                            message = chunk.choices[0].delta.model_dump()
                            if "reasoning" in message and not message.get("reasoning_content"):
                                message["reasoning_content"] = message["reasoning"]

                            # Check for Gemini-3 thought content via extra_content
                            delta_extra_content = getattr(chunk.choices[0].delta, "extra_content", None)
                            is_thought_chunk = is_gemini3 and isinstance(delta_extra_content, dict) and delta_extra_content.get("google", {}).get("thought") is True

                            delta_content = message.get("content", "")
                            delta_reasoning_raw = cast(str | None, message.get("reasoning_content")) or ""
                            _, delta_reasoning, in_reasoning = process_reasoning_content(delta_reasoning_raw, in_reasoning, start_tag, end_tag)
                            has_reasoning_output = False
                            yielded = False
                            if delta_reasoning:
                                accumulated_reasoning.append(delta_reasoning)
                                message["reasoning_content"] = delta_reasoning
                                if not delta_content:
                                    message["content"] = ""
                                    yield ChatCompletionDeltaMessage(**message, usage=usage)
                                    continue
                                has_reasoning_output = True

                            if delta_content:
                                if is_thought_chunk:
                                    # Gemini-3 thought content via extra_content, treat as reasoning directly
                                    _, current_reasoning_content, in_reasoning = process_reasoning_content(delta_content, in_reasoning, start_tag, end_tag)
                                    if current_reasoning_content:
                                        accumulated_reasoning.append(current_reasoning_content)
                                        message["reasoning_content"] = current_reasoning_content
                                        has_reasoning_output = True
                                    else:
                                        message["reasoning_content"] = ""
                                    message["content"] = ""
                                    yield ChatCompletionDeltaMessage(**message, usage=usage)
                                else:
                                    buffer += delta_content

                                    # 处理缓冲区中的内容，提取思考标签
                                    buffer, current_output_content, current_reasoning_content, in_reasoning = process_thinking_content(buffer, in_reasoning, start_tag, end_tag)

                                    # 累积内容
                                    if current_output_content:
                                        accumulated_content.append(current_output_content)
                                    if current_reasoning_content:
                                        accumulated_reasoning.append(current_reasoning_content)
                                        has_reasoning_output = True

                                    # 只要有内容变化就产生 delta
                                    if current_output_content or current_reasoning_content:
                                        if current_output_content:
                                            message["content"] = current_output_content
                                        elif current_reasoning_content:
                                            message["reasoning_content"] = current_reasoning_content
                                            message["content"] = ""  # 推理时不输出普通内容

                                        if tools:
                                            full_content += current_output_content
                                            tool_call_data = ToolCallContentProcessor(full_content).tool_calls
                                            if tool_call_data:
                                                message["tool_calls"] = tool_call_data["tool_calls"]

                                        if full_content in ("<", "<|", "<|▶", "<|▶|") or full_content.startswith("<|▶|>"):
                                            message["content"] = ""
                                            result = message
                                            continue

                                        yield ChatCompletionDeltaMessage(**message, usage=usage)
                                        yielded = True
                                    elif delta_content and not has_reasoning_output:
                                        # 有原始内容但处理后没有产生任何内容（如仅包含 </thought> 标签）
                                        # 清空并跳过，避免标签泄露到输出
                                        pass
                                    elif delta_reasoning and not yielded:
                                        # 有 reasoning_content，但内容处理后没有产生输出（如仅包含结束标签）
                                        yield ChatCompletionDeltaMessage(**message, usage=usage)

                    # 处理最后剩余的缓冲区内容
                    if buffer:
                        if in_reasoning:
                            accumulated_reasoning.append(buffer)
                        else:
                            accumulated_content.append(buffer)

                        final_message: dict[str, Any] = {}
                        if accumulated_content:
                            final_content = "".join(accumulated_content)
                            if final_content.strip():  # 只有当内容非空时才输出
                                final_message["content"] = final_content

                        if accumulated_reasoning:
                            final_reasoning = "".join(accumulated_reasoning)
                            if final_reasoning.strip():  # 只有当推理内容非空时才输出
                                final_message["reasoning_content"] = final_reasoning

                        if final_message:
                            yield ChatCompletionDeltaMessage(**final_message, usage=usage)

                    if result:
                        yield ChatCompletionDeltaMessage(**result, usage=usage)
                finally:
                    close = getattr(stream_response, "close", None) or getattr(stream_response, "aclose", None)
                    if close is not None:
                        await close()

            return AsyncCompletionStream(_generator(), evidence)
        else:
            response = await raw_client.chat.completions.create(
                model=model_id,
                messages=messages,
                stream=self.stream,
                temperature=request_temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                audio=audio,
                frequency_penalty=frequency_penalty,
                logit_bias=logit_bias,
                logprobs=logprobs,
                max_completion_tokens=max_completion_tokens,
                metadata=metadata,
                modalities=modalities,
                n=n,
                parallel_tool_calls=parallel_tool_calls,
                prediction=prediction,
                presence_penalty=presence_penalty,
                reasoning_effort=reasoning_effort,
                seed=seed,
                service_tier=service_tier,
                stop=stop,
                store=store,
                top_logprobs=top_logprobs,
                user=user,
                extra_headers=extra_headers,
                extra_query=extra_query,
                extra_body=extra_body,
                timeout=timeout,
                stream_options=stream_options,
                response_format=response_format if response_format and self.model_setting.response_format_available else OPENAI_NOT_GIVEN,
                **tools_params,
            )

            if not response.choices:
                raise ValueError(f"No response choices: {response}")

            observe_chat_response(evidence, response)
            message_obj = response.choices[0].message
            reasoning_content = getattr(message_obj, "reasoning_content", None)
            if reasoning_content is None:
                reasoning_content = getattr(message_obj, "reasoning", None)
            reasoning_content = strip_reasoning_tags(reasoning_content, start_tag, end_tag)
            result = {
                "content": message_obj.content,
                "reasoning_content": reasoning_content,
                "usage": _normalize_openai_compatible_usage(response.usage, self.backend_name),
            }

            if not result["reasoning_content"] and result["content"]:
                result["content"], extracted_reasoning = extract_reasoning_tagged_content(result["content"])
                if extracted_reasoning:
                    result["reasoning_content"] = extracted_reasoning

            if tools:
                if self.model_setting.function_call_available:
                    if response.choices[0].message.tool_calls:
                        result["tool_calls"] = [{**tool_call.model_dump(), "type": "function"} for tool_call in response.choices[0].message.tool_calls]
                else:
                    tool_call_content_processor = ToolCallContentProcessor(result["content"])
                    tool_call_data = tool_call_content_processor.tool_calls
                    if tool_call_data:
                        result["tool_calls"] = tool_call_data["tool_calls"]
                        result["content"] = tool_call_content_processor.non_tool_content

            # 对 Gemini 3 模型保留 Google 扩展信息（如 thought_signature），以便上层可以按文档转发
            if is_gemini3 and getattr(response.choices[0].message, "tool_calls", None):
                google_extras: list[dict] = []
                for tool_call in response.choices[0].message.tool_calls:
                    extra_content = getattr(tool_call, "extra_content", None)
                    if isinstance(extra_content, dict) and extra_content.get("google"):
                        google_extras.append(extra_content["google"])
                if google_extras:
                    result["raw_content"] = [{"google": google_extras}]

            return ChatCompletionMessage(**cast(dict[str, Any], result), metadata=evidence)
