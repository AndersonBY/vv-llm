"""Inspect serialized requests after protocol conversion on local HTTP connections."""

import asyncio
from copy import deepcopy

import httpx2
import pytest
from openai import BadRequestError

from unit.test_finish_evidence import server, settings
from vv_llm.chat_clients import BackendType, create_chat_client, create_async_chat_client
from vv_llm.chat_clients._anthropic_http import APIStatusError
from vv_llm.types import ChatRequest, ContextLengthControlType


@pytest.mark.parametrize(
    "protocol,backend,model",
    [
        ("openai", "openai", "gpt-5"),
        ("openai", "qwen", "qwen-plus"),
        ("openai", "deepseek", "deepseek-chat"),
        ("responses", "openai", "gpt-5"),
        ("anthropic", "anthropic", "claude-haiku-4-5-20251001"),
    ],
)
@pytest.mark.parametrize("is_async", [False, True])
def test_context_error_preserves_full_history_and_is_not_retried(protocol, backend, model, is_async):
    history = [
        {"role": "system", "content": "important instructions " * 40},
        {"role": "user", "content": "original task " * 60},
        {"role": "assistant", "content": "previous answer"},
        {"role": "user", "content": "latest question " * 80},
    ]
    request = ChatRequest(messages=deepcopy(history), model=model)
    with server(protocol, "context_length_exceeded", False) as (base, requests):
        config = settings(backend, base, protocol)
        config["backends"][backend]["models"] = {model: {"id": model, "endpoints": ["test"], "context_length": 16, "max_output_tokens": 12}}

        async def send_async():
            async with httpx2.AsyncClient(trust_env=False) as http:
                client = create_async_chat_client(BackendType(backend), model=model, settings=config, http_client=http)
                await client.create(request)

        with pytest.raises(APIStatusError if protocol == "anthropic" else BadRequestError) as error:
            if is_async:
                asyncio.run(send_async())
            else:
                with httpx2.Client(trust_env=False) as http:
                    client = create_chat_client(BackendType(backend), model=model, settings=config, http_client=http)
                    client.create(request)

    assert error.value.status_code == 400
    detail = error.value.body["error"] if protocol == "anthropic" else error.value.body
    assert detail["code"] == "context_length_exceeded"
    assert request.messages == history
    assert len(requests) == 1
    body = requests[0]
    if protocol == "anthropic":
        assert body["system"] == history[0]["content"]
        assert body["messages"] == [{"role": msg["role"], "content": [{"type": "text", "text": msg["content"]}]} for msg in history[1:]]
        assert body["max_tokens"] == 12
    else:
        assert body["input" if protocol == "responses" else "messages"] == history
        assert {"max_tokens", "max_output_tokens", "max_completion_tokens"}.isdisjoint(body)


def test_custom_anthropic_requires_an_output_limit():
    with server("anthropic", "end_turn", False) as (base, requests), httpx2.Client(trust_env=False) as http:
        config = settings("anthropic", base, "anthropic")
        del config["backends"]["anthropic"]["models"]["test-model"]["max_output_tokens"]
        client = create_chat_client(BackendType.Anthropic, model="test-model", settings=config, http_client=http)
        messages = [{"role": "user", "content": "hello"}]
        with pytest.raises(ValueError, match="max_tokens"):
            client.create_completion(messages=messages)
        assert not requests
        client.create_completion(messages=messages, max_tokens=17, stream=False)
        client.create_completion(messages=messages, extra_body={"max_tokens": 19}, stream=False)
        client.create_completion(messages=messages, max_completion_tokens=21, stream=False)
        assert [body["max_tokens"] for body in requests] == [17, 19, 21]


@pytest.mark.parametrize("backend,model", [("openai", "gpt-5"), ("openai", "gpt-4o"), ("deepseek", "deepseek-chat")])
def test_explicit_limits_use_only_the_protocol_field(backend, model):
    with server("openai", "stop", False) as (base, requests), httpx2.Client(trust_env=False) as http:
        config = settings(backend, base, "openai")
        config["backends"][backend]["models"] = {model: {"id": model, "endpoints": ["test"]}}
        client = create_chat_client(BackendType(backend), model=model, settings=config, http_client=http)
        client.create_completion(messages=[{"role": "user", "content": "hello"}], max_tokens=123, stream=False)
        expected = "max_completion_tokens" if model == "gpt-5" else "max_tokens"
        assert {k: v for k, v in requests[0].items() if k.startswith("max_")} == {expected: 123}


def test_responses_explicit_output_limit():
    with server("responses", "completed", False) as (base, requests), httpx2.Client(trust_env=False) as http:
        config = settings("openai", base, "responses")
        client = create_chat_client(BackendType.OpenAI, model="test-model", settings=config, http_client=http)
        messages = [{"role": "user", "content": "hello"}]
        client.create_completion(messages=messages, stream=False, max_tokens=99)
        client.create_completion(messages=messages, stream=False, max_completion_tokens=100)
        assert [body["max_output_tokens"] for body in requests] == [99, 100]


def test_legacy_truncation_policy_fails_before_sending():
    with pytest.raises(ValueError, match="Automatic truncation"):
        create_chat_client(BackendType.OpenAI, context_length_control=ContextLengthControlType.Latest)


@pytest.mark.parametrize("with_system", [False, True])
def test_tool_prompt_does_not_modify_history(with_system):
    with server("openai", "stop", False) as (base, requests), httpx2.Client(trust_env=False) as http:
        config = settings("openai", base, "openai")
        config["backends"]["openai"]["models"]["test-model"]["function_call_available"] = False
        client = create_chat_client(BackendType.OpenAI, model="test-model", settings=config, http_client=http)
        messages = [{"role": "user", "content": "hello"}]
        if with_system:
            messages.insert(0, {"role": "system", "content": "instructions"})
        original = deepcopy(messages)
        tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
        client.create_completion(messages=messages, tools=iter(tools), stream=False)
        assert messages == original
        assert "lookup" in requests[0]["messages"][0]["content"]
