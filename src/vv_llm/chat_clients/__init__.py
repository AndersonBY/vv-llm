from __future__ import annotations

from types import EllipsisType
from typing import TYPE_CHECKING, Literal, cast, overload

from .._lazy import lazy_exports
from ..types.enums import BackendType, ContextLengthControlType, CONTEXT_LENGTH_CONTROL

if TYPE_CHECKING:
    import httpx2
    from ..settings import Settings
    from ..types.settings import SettingsDict
    from ..types.llm_parameters import NotGiven
    from .base_client import BaseChatClient, BaseAsyncChatClient

    from .yi_client import YiChatClient, AsyncYiChatClient
    from .xai_client import XAIChatClient, AsyncXAIChatClient
    from .xiaomi_client import XiaomiChatClient, AsyncXiaomiChatClient
    from .groq_client import GroqChatClient, AsyncGroqChatClient
    from .qwen_client import QwenChatClient, AsyncQwenChatClient
    from .local_client import LocalChatClient, AsyncLocalChatClient
    from .ernie_client import ErnieChatClient, AsyncErnieChatClient
    from .gemini_client import GeminiChatClient, AsyncGeminiChatClient
    from .openai_client import OpenAIChatClient, AsyncOpenAIChatClient
    from .zhipuai_client import ZhiPuAIChatClient, AsyncZhiPuAIChatClient
    from .minimax_client import MiniMaxChatClient, AsyncMiniMaxChatClient
    from .mistral_client import MistralChatClient, AsyncMistralChatClient
    from .stepfun_client import StepFunChatClient, AsyncStepFunChatClient
    from .baichuan_client import BaichuanChatClient, AsyncBaichuanChatClient
    from .moonshot_client import MoonshotChatClient, AsyncMoonshotChatClient
    from .deepseek_client import DeepSeekChatClient, AsyncDeepSeekChatClient

    from .anthropic_client import AnthropicChatClient, AsyncAnthropicChatClient
    from .utils import format_messages, get_token_counts, get_message_token_counts, ToolCallContentProcessor

    SyncClientFactory = type[BaseChatClient]
    AsyncClientFactory = type[BaseAsyncChatClient]
    SYNC_BACKEND_MAP: dict[BackendType, SyncClientFactory]
    ASYNC_BACKEND_MAP: dict[BackendType, AsyncClientFactory]


_CLIENT_MODULES = {f"{prefix}{backend.name}ChatClient": f".{backend.value}_client" for backend in BackendType for prefix in ("", "Async")}
_resolve, _names = lazy_exports(
    __name__,
    {
        **_CLIENT_MODULES,
        "BaseChatClient": ".base_client",
        "BaseAsyncChatClient": ".base_client",
        "format_messages": ".utils",
        "get_token_counts": ".utils",
        "get_message_token_counts": ".utils",
        "ToolCallContentProcessor": ".utils",
        "NOT_GIVEN": "..types._openai",
        "NotGiven": "..types._sentinels",
    },
)


def __getattr__(name: str) -> object:
    if name in ("SYNC_BACKEND_MAP", "ASYNC_BACKEND_MAP"):
        prefix = "Async" if name == "ASYNC_BACKEND_MAP" else ""
        clients = {backend: _resolve(f"{prefix}{backend.name}ChatClient") for backend in BackendType}
        return globals().setdefault(name, clients)
    if name in ("SyncClientFactory", "AsyncClientFactory"):
        from .base_client import BaseChatClient, BaseAsyncChatClient

        return type[BaseChatClient] if name == "SyncClientFactory" else type[BaseAsyncChatClient]
    return _resolve(name)


def __dir__() -> list[str]:
    return sorted(set(_names()) | {"SYNC_BACKEND_MAP", "ASYNC_BACKEND_MAP", "SyncClientFactory", "AsyncClientFactory"})


def _client_class(backend: BackendType, *, asynchronous: bool) -> object:
    # Explicit access to the original dictionaries still allows custom registrations.
    registered = globals().get("ASYNC_BACKEND_MAP" if asynchronous else "SYNC_BACKEND_MAP")
    if registered is not None:
        if backend not in registered:
            raise ValueError(f"Unsupported backend: {backend}")
        return registered[backend]
    try:
        backend = BackendType(backend)
    except ValueError:
        raise ValueError(f"Unsupported backend: {backend}") from None
    prefix = "Async" if asynchronous else ""
    return _resolve(f"{prefix}{backend.name}ChatClient")


@overload
def create_chat_client(
    backend: Literal[BackendType.Anthropic],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AnthropicChatClient: ...


@overload
def create_chat_client(
    backend: Literal[BackendType.DeepSeek],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> DeepSeekChatClient: ...


@overload
def create_chat_client(
    backend: Literal[BackendType.Gemini],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> GeminiChatClient: ...


@overload
def create_chat_client(
    backend: Literal[BackendType.Groq],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> GroqChatClient: ...


@overload
def create_chat_client(
    backend: Literal[BackendType.Local],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> LocalChatClient: ...


@overload
def create_chat_client(
    backend: Literal[BackendType.MiniMax],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> MiniMaxChatClient: ...


@overload
def create_chat_client(
    backend: Literal[BackendType.Mistral],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> MistralChatClient: ...


@overload
def create_chat_client(
    backend: Literal[BackendType.Moonshot],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> MoonshotChatClient: ...


@overload
def create_chat_client(
    backend: Literal[BackendType.OpenAI],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> OpenAIChatClient: ...


@overload
def create_chat_client(
    backend: Literal[BackendType.Qwen],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> QwenChatClient: ...


@overload
def create_chat_client(
    backend: Literal[BackendType.Yi],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> YiChatClient: ...


@overload
def create_chat_client(
    backend: Literal[BackendType.ZhiPuAI],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> ZhiPuAIChatClient: ...


@overload
def create_chat_client(
    backend: Literal[BackendType.Baichuan],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> BaichuanChatClient: ...


@overload
def create_chat_client(
    backend: Literal[BackendType.StepFun],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> StepFunChatClient: ...


@overload
def create_chat_client(
    backend: Literal[BackendType.XAI],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> XAIChatClient: ...


@overload
def create_chat_client(
    backend: Literal[BackendType.Xiaomi],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> XiaomiChatClient: ...


@overload
def create_chat_client(
    backend: Literal[BackendType.Ernie],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> ErnieChatClient: ...


@overload
def create_chat_client(
    backend: BackendType,
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> BaseChatClient: ...


def create_chat_client(
    backend: BackendType,
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven | EllipsisType = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.Client | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> BaseChatClient:
    ClientClass = cast("SyncClientFactory", _client_class(backend, asynchronous=False))
    if temperature is not ...:
        kwargs["temperature"] = temperature
    if model is None:
        model = ClientClass.DEFAULT_MODEL
    return ClientClass(
        model=model,
        stream=stream,
        context_length_control=context_length_control,
        random_endpoint=random_endpoint,
        endpoint_id=endpoint_id,
        http_client=http_client,
        settings=settings,
        **kwargs,
    )


@overload
def create_async_chat_client(
    backend: Literal[BackendType.Anthropic],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncAnthropicChatClient: ...


@overload
def create_async_chat_client(
    backend: Literal[BackendType.DeepSeek],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncDeepSeekChatClient: ...


@overload
def create_async_chat_client(
    backend: Literal[BackendType.Gemini],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncGeminiChatClient: ...


@overload
def create_async_chat_client(
    backend: Literal[BackendType.Groq],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncGroqChatClient: ...


@overload
def create_async_chat_client(
    backend: Literal[BackendType.Local],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncLocalChatClient: ...


@overload
def create_async_chat_client(
    backend: Literal[BackendType.MiniMax],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncMiniMaxChatClient: ...


@overload
def create_async_chat_client(
    backend: Literal[BackendType.Mistral],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncMistralChatClient: ...


@overload
def create_async_chat_client(
    backend: Literal[BackendType.Moonshot],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncMoonshotChatClient: ...


@overload
def create_async_chat_client(
    backend: Literal[BackendType.OpenAI],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncOpenAIChatClient: ...


@overload
def create_async_chat_client(
    backend: Literal[BackendType.Qwen],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncQwenChatClient: ...


@overload
def create_async_chat_client(
    backend: Literal[BackendType.Yi],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncYiChatClient: ...


@overload
def create_async_chat_client(
    backend: Literal[BackendType.ZhiPuAI],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncZhiPuAIChatClient: ...


@overload
def create_async_chat_client(
    backend: Literal[BackendType.Baichuan],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncBaichuanChatClient: ...


@overload
def create_async_chat_client(
    backend: Literal[BackendType.StepFun],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncStepFunChatClient: ...


@overload
def create_async_chat_client(
    backend: Literal[BackendType.XAI],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncXAIChatClient: ...


@overload
def create_async_chat_client(
    backend: Literal[BackendType.Xiaomi],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncXiaomiChatClient: ...


@overload
def create_async_chat_client(
    backend: Literal[BackendType.Ernie],
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> AsyncErnieChatClient: ...


@overload
def create_async_chat_client(
    backend: BackendType,
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> BaseAsyncChatClient: ...


def create_async_chat_client(
    backend: BackendType,
    model: str | None = None,
    stream: bool = False,
    temperature: float | None | NotGiven | EllipsisType = ...,
    context_length_control: ContextLengthControlType = CONTEXT_LENGTH_CONTROL,
    random_endpoint: bool = True,
    endpoint_id: str = "",
    http_client: httpx2.AsyncClient | None = None,
    settings: Settings | SettingsDict | None = None,  # Use default settings if not provided
    **kwargs,
) -> BaseAsyncChatClient:
    ClientClass = cast("AsyncClientFactory", _client_class(backend, asynchronous=True))
    if temperature is not ...:
        kwargs["temperature"] = temperature
    if model is None:
        model = ClientClass.DEFAULT_MODEL
    return ClientClass(
        model=model,
        stream=stream,
        context_length_control=context_length_control,
        random_endpoint=random_endpoint,
        endpoint_id=endpoint_id,
        http_client=http_client,
        settings=settings,
        **kwargs,
    )


__all__ = [
    "BackendType",
    "format_messages",
    "get_token_counts",
    "create_chat_client",
    "create_async_chat_client",
    "get_message_token_counts",
    "ToolCallContentProcessor",
]
