from typing import TYPE_CHECKING

from ._lazy import lazy_exports

if TYPE_CHECKING:
    from .chat_clients.finish_evidence import (
        CompletionStream as CompletionStream,
        AsyncCompletionStream as AsyncCompletionStream,
    )
    from .decision_clients import (
        DecisionClient as DecisionClient,
        AsyncDecisionClient as AsyncDecisionClient,
        create_decision_client as create_decision_client,
        create_async_decision_client as create_async_decision_client,
    )
    from .types.decision import (
        DecisionRequest as DecisionRequest,
        DecisionResponse as DecisionResponse,
        PredicateQuestion as PredicateQuestion,
        ChoiceQuestion as ChoiceQuestion,
        ScoreQuestion as ScoreQuestion,
        DecisionLevel as DecisionLevel,
        DecisionMessage as DecisionMessage,
        DecisionText as DecisionText,
        DecisionImage as DecisionImage,
        DecisionChoice as DecisionChoice,
        PredicateAnswer as PredicateAnswer,
        ChoiceAnswer as ChoiceAnswer,
        ScoreAnswer as ScoreAnswer,
        RefusalAnswer as RefusalAnswer,
        DecisionUsage as DecisionUsage,
    )
    from .types.chat_request import (
        CapabilityPolicy as CapabilityPolicy,
        ChatRequest as ChatRequest,
        ChatRequestOptions as ChatRequestOptions,
        Modality as Modality,
        ModelCapabilities as ModelCapabilities,
        StructuredOutputCapability as StructuredOutputCapability,
        ThinkingCapability as ThinkingCapability,
        ThinkingMode as ThinkingMode,
        ThinkingPreference as ThinkingPreference,
    )
    from .types.exception import (
        ErrorKind as ErrorKind,
        VvLlmError as VvLlmError,
        classify_exception as classify_exception,
    )
    from .types.response import (
        CompletionResult as CompletionResult,
        FinishReason as FinishReason,
        ResponseMetadata as ResponseMetadata,
    )
    from .utilities.retry_executor import (
        RetryPolicy as RetryPolicy,
        execute_with_retry as execute_with_retry,
        execute_with_retry_async as execute_with_retry_async,
    )
    from .middleware import (
        AsyncMiddlewareChatClient as AsyncMiddlewareChatClient,
        ChatMiddlewareV1 as ChatMiddlewareV1,
        MiddlewareChatClient as MiddlewareChatClient,
        MiddlewareContext as MiddlewareContext,
    )
    from .testing import (
        AsyncScriptedChatClient as AsyncScriptedChatClient,
        ScriptedChatClient as ScriptedChatClient,
        ScriptedStream as ScriptedStream,
    )
    from .registry import (
        AsyncFallbackChatClient as AsyncFallbackChatClient,
        FallbackChatClient as FallbackChatClient,
        FallbackRoute as FallbackRoute,
        ProviderRegistration as ProviderRegistration,
        ProviderRegistry as ProviderRegistry,
    )

_EXPORTS = {
    "CompletionStream": ".chat_clients.finish_evidence",
    "AsyncCompletionStream": ".chat_clients.finish_evidence",
    "DecisionClient": ".decision_clients",
    "AsyncDecisionClient": ".decision_clients",
    "create_decision_client": ".decision_clients",
    "create_async_decision_client": ".decision_clients",
    "DecisionRequest": ".types.decision",
    "DecisionResponse": ".types.decision",
    "PredicateQuestion": ".types.decision",
    "ChoiceQuestion": ".types.decision",
    "ScoreQuestion": ".types.decision",
    "DecisionLevel": ".types.decision",
    "DecisionMessage": ".types.decision",
    "DecisionText": ".types.decision",
    "DecisionImage": ".types.decision",
    "DecisionChoice": ".types.decision",
    "PredicateAnswer": ".types.decision",
    "ChoiceAnswer": ".types.decision",
    "ScoreAnswer": ".types.decision",
    "RefusalAnswer": ".types.decision",
    "DecisionUsage": ".types.decision",
    "CapabilityPolicy": ".types.chat_request",
    "ChatRequest": ".types.chat_request",
    "ChatRequestOptions": ".types.chat_request",
    "Modality": ".types.chat_request",
    "ModelCapabilities": ".types.chat_request",
    "StructuredOutputCapability": ".types.chat_request",
    "ThinkingCapability": ".types.chat_request",
    "ThinkingMode": ".types.chat_request",
    "ThinkingPreference": ".types.chat_request",
    "ErrorKind": ".types.exception",
    "VvLlmError": ".types.exception",
    "classify_exception": ".types.exception",
    "CompletionResult": ".types.response",
    "FinishReason": ".types.response",
    "ResponseMetadata": ".types.response",
    "RetryPolicy": ".utilities.retry_executor",
    "execute_with_retry": ".utilities.retry_executor",
    "execute_with_retry_async": ".utilities.retry_executor",
    "AsyncMiddlewareChatClient": ".middleware",
    "ChatMiddlewareV1": ".middleware",
    "MiddlewareChatClient": ".middleware",
    "MiddlewareContext": ".middleware",
    "AsyncScriptedChatClient": ".testing",
    "ScriptedChatClient": ".testing",
    "ScriptedStream": ".testing",
    "AsyncFallbackChatClient": ".registry",
    "FallbackChatClient": ".registry",
    "FallbackRoute": ".registry",
    "ProviderRegistration": ".registry",
    "ProviderRegistry": ".registry",
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = lazy_exports(
    __name__, _EXPORTS, ("chat_clients", "contract", "decision_clients", "middleware", "registry", "settings", "testing", "types", "utilities", "retrieval_clients")
)
