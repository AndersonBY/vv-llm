"""Import boundaries must hold independently of the modules loaded by pytest."""

import subprocess
import sys
from pathlib import Path
from textwrap import dedent


def _run_isolated(source: str) -> None:
    src = Path(__file__).resolve().parents[2] / "src"
    subprocess.run([sys.executable, "-c", dedent(source)], cwd=src, check=True)


def test_provider_neutral_imports() -> None:
    _run_isolated("""
        import sys
        import vv_llm
        assert not {"pydantic", "httpx2", "vv_llm.chat_clients", "vv_llm.settings"} & sys.modules.keys()

        assert vv_llm.types.ChatRequest is vv_llm.ChatRequest
        from vv_llm.contract import load_catalog
        assert load_catalog()["backends"]
        from vv_llm import ChatRequest, ErrorKind, classify_exception, ProviderRegistry, RetryPolicy
        from vv_llm.types import ChatCompletionDeltaMessage, ChatCompletionMessage, Usage
        assert ChatCompletionMessage(content="hello").content == "hello"
        assert ChatCompletionDeltaMessage(content="hi").content == "hi"
        from vv_llm.types import ChatRequest as Request
        assert ChatRequest is Request
        assert classify_exception(ValueError()).kind == ErrorKind.INVALID_REQUEST
        assert "vv_llm.settings" not in sys.modules

        from vv_llm.chat_clients import create_chat_client, create_async_chat_client, format_messages
        from vv_llm.embedding_clients import create_embedding_client
        from vv_llm.rerank_clients import create_rerank_client
        from vv_llm.settings import settings
        messages = [{"role": "user", "content": "hello"}]
        assert format_messages(messages) == messages
        ChatRequest(messages=messages).to_completion_kwargs("openai")
        assert not {"openai", "anthropic", "tiktoken", "qwen_tokenizer", "deepseek_tokenizer"} & sys.modules.keys()
    """)


def test_openai_factory_does_not_load_anthropic() -> None:
    _run_isolated("""
        import sys
        from vv_llm.chat_clients import BackendType, create_chat_client, create_async_chat_client
        assert not {"openai", "anthropic", "vv_llm.chat_clients.base_client", "vv_llm.contract", "vv_llm.types.defaults"} & sys.modules.keys()
        sync = create_chat_client(BackendType.OpenAI)
        async_client = create_async_chat_client(BackendType.OpenAI, temperature=None)
        from vv_llm.chat_clients import OpenAIChatClient, AsyncOpenAIChatClient
        assert not {"openai", "anthropic"} & sys.modules.keys()
        from openai import NOT_GIVEN
        assert type(sync) is OpenAIChatClient and sync.temperature is NOT_GIVEN
        assert type(async_client) is AsyncOpenAIChatClient and async_client.temperature is None
        assert not {"anthropic", "tiktoken", "vv_llm.chat_clients.gemini_client"} & sys.modules.keys()
    """)


def test_anthropic_clients_and_responses_do_not_import_openai() -> None:
    _run_isolated("""
        import sys
        from vv_llm.chat_clients import BackendType, create_chat_client, create_async_chat_client
        sync = create_chat_client(BackendType.Anthropic)
        async_client = create_async_chat_client(BackendType.Anthropic)
        assert not {"openai", "anthropic"} & sys.modules.keys()
        from vv_llm.types import AnthropicToolParam, ANTHROPIC_NOT_GIVEN
        from vv_llm.chat_clients.stream_event_adapter import build_anthropic_completion_message

        assert sync.temperature is async_client.temperature is ANTHROPIC_NOT_GIVEN
        result = build_anthropic_completion_message(
            [dict(type="text", text="ok"), dict(type="tool_use", id="abc", name="get", input={"x": 1})],
            dict(input_tokens=2, output_tokens=3),
        )
        assert result.tool_calls[0].function.name == "get"
        assert result.usage.total_tokens == 5
        assert not {"openai", "anthropic", "vv_llm.chat_clients.openai_compatible_client", "tiktoken"} & sys.modules.keys()
    """)


def test_native_anthropic_roundtrip_does_not_import_either_sdk() -> None:
    from unit.test_finish_evidence import server, settings

    with server("anthropic", "end_turn", True) as (base, requests):
        config = settings("anthropic", base, "anthropic")
        _run_isolated(f"""
            import asyncio
            import sys
            import httpx2
            from vv_llm.chat_clients import BackendType, create_chat_client, create_async_chat_client
            from vv_llm.types import ANTHROPIC_NOT_GIVEN, ThinkingConfigParam

            config = {config!r}
            messages = [dict(role="user", content="hello")]
            with httpx2.Client(trust_env=False) as http:
                client = create_chat_client(BackendType.Anthropic, model="test-model", settings=config, http_client=http)
                assert client.temperature is ANTHROPIC_NOT_GIVEN
                stream = client.create_completion(messages=messages, stream=True)
                assert "".join(chunk.content or "" for chunk in stream) == "answer"

            async def run():
                async with httpx2.AsyncClient(trust_env=False) as http:
                    client = create_async_chat_client(BackendType.Anthropic, model="test-model", settings=config, http_client=http)
                    stream = await client.create_completion(messages=messages, stream=True)
                    assert "".join([chunk.content or "" async for chunk in stream]) == "answer"

            asyncio.run(run())
            assert not {"openai", "anthropic", "tiktoken", "qwen_tokenizer", "deepseek_tokenizer"} & sys.modules.keys()
        """)
        assert [body["max_tokens"] for body in requests] == [32, 32]


def test_anthropic_compatible_endpoint_reuses_only_openai() -> None:
    from unit.test_finish_evidence import server, settings

    with server("openai", "stop", False) as (base, requests):
        config = settings("anthropic", base, "openai")
        _run_isolated(f"""
            import asyncio
            import sys
            import httpx2
            from vv_llm.chat_clients import BackendType, create_chat_client, create_async_chat_client

            config = {config!r}
            messages = [dict(role="user", content=[dict(type="text", text="hello")])]
            with httpx2.Client(trust_env=False) as http:
                client = create_chat_client(BackendType.Anthropic, model="test-model", settings=config, http_client=http)
                raw = client.raw_client
                for limit in (12, 24):
                    result = client.create_completion(messages=messages, max_tokens=limit, skip_cutoff=True)
                    assert result.content == "answer"
                    assert client._delegate.raw_client is raw

            async def run():
                async with httpx2.AsyncClient(trust_env=False) as http:
                    client = create_async_chat_client(BackendType.Anthropic, model="test-model", settings=config, http_client=http)
                    raw = client.raw_client
                    for limit in (12, 24):
                        result = await client.create_completion(messages=messages, max_tokens=limit, skip_cutoff=True)
                        assert result.content == "answer"
                        assert client._delegate.raw_client is raw

            asyncio.run(run())
            assert "openai" in sys.modules and "anthropic" not in sys.modules
        """)
        assert [body["max_tokens"] for body in requests] == [12, 24, 12, 24]
        assert all("temperature" not in body and "tools" not in body for body in requests)


def test_response_fields_accept_sdk_objects_and_keep_provider_extras() -> None:
    from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall
    from openai.types.completion_usage import CompletionTokensDetails, PromptTokensDetails
    from vv_llm.types import ChatCompletionDeltaMessage

    call = ChoiceDeltaToolCall.model_validate({"index": 2, "type": "function", "function": {"arguments": "{}", "name": "look_up"}, "extra_content": {"trace": "abc"}})
    usage = {
        "prompt_tokens": 4,
        "completion_tokens": 2,
        "total_tokens": 6,
        "prompt_tokens_details": PromptTokensDetails.model_validate({"cached_tokens": 0, "vendor_tokens": 3}),
        "completion_tokens_details": CompletionTokensDetails(reasoning_tokens=1),
    }
    delta = ChatCompletionDeltaMessage.model_validate({"tool_calls": [call], "usage": usage})
    output = delta.model_dump(exclude_unset=True)
    assert output["tool_calls"] == [call.model_dump(exclude_unset=True)]
    assert output["usage"]["prompt_tokens_details"] == {"cached_tokens": 0, "vendor_tokens": 3}
    assert output["usage"]["completion_tokens_details"] == {"reasoning_tokens": 1}


def test_public_exports_and_backend_maps() -> None:
    import vv_llm
    from vv_llm import chat_clients, types
    from vv_llm.types import llm_parameters

    for module in (vv_llm, types, llm_parameters, chat_clients):
        assert set(module.__all__) <= set(dir(module))
        for name in module.__all__:
            assert getattr(module, name) is vars(module)[name]
    for clients in (chat_clients.SYNC_BACKEND_MAP, chat_clients.ASYNC_BACKEND_MAP):
        assert set(clients) == set(chat_clients.BackendType)
        for backend, cls in clients.items():
            assert cls.BACKEND_NAME == backend
            assert vars(chat_clients)[cls.__name__] is cls


def test_sdk_exception_classification() -> None:
    import httpx2
    import openai

    from vv_llm import ErrorKind, classify_exception

    request = httpx2.Request("POST", "https://example.test")
    assert classify_exception(openai.APITimeoutError(request)).kind == ErrorKind.TIMEOUT
    assert classify_exception(openai.APIConnectionError(request=request)).kind == ErrorKind.NETWORK
    response = httpx2.Response(429, request=request, headers={"retry-after": "3"})
    error = classify_exception(openai.APIStatusError("limited", response=response, body={"code": "busy"}))
    assert (error.kind, error.status_code, error.provider_code, error.retry_after) == (ErrorKind.RATE_LIMITED, 429, "busy", 3)
