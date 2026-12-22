from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import httpx2
import pytest

from vv_llm.chat_clients import BackendType, create_chat_client, create_async_chat_client
from vv_llm.chat_clients.stream_event_adapter import adapt_anthropic_stream_event, build_anthropic_completion_message, init_anthropic_stream_state
from vv_llm.chat_clients._anthropic_http import APIStatusError
from vv_llm import ErrorKind
from unit.test_finish_evidence import settings


def test_build_anthropic_completion_message_tracks_cache_creation_tokens() -> None:
    message = build_anthropic_completion_message(
        [{"type": "text", "text": "hello"}],
        {"input_tokens": 10, "output_tokens": 4, "cache_read_input_tokens": 3, "cache_creation_input_tokens": 7},
    )
    assert message.content == "hello"
    assert message.usage is not None
    assert message.usage.prompt_tokens == 20
    assert message.usage.completion_tokens == 4
    assert message.usage.total_tokens == 24
    assert message.usage.cache_creation_tokens == 7
    assert message.usage.prompt_tokens_details.cached_tokens == 3


def test_adapt_anthropic_stream_event_tracks_cache_creation_tokens() -> None:
    state = init_anthropic_stream_state()
    usage = {"input_tokens": 10, "output_tokens": 0, "cache_read_input_tokens": 3, "cache_creation_input_tokens": 7}
    assert adapt_anthropic_stream_event({"type": "message_start", "message": {"usage": usage}}, state) is None
    message = adapt_anthropic_stream_event({"type": "message_delta", "delta": {"stop_reason": None}, "usage": {"output_tokens": 4}}, state)
    assert message.usage.prompt_tokens == 20
    assert message.usage.completion_tokens == 4
    assert message.usage.total_tokens == 24
    assert message.usage.cache_creation_tokens == 7
    assert message.usage.prompt_tokens_details.cached_tokens == 3


def _tool_stream_events():

    def start(index, call_id, name):
        return {"type": "content_block_start", "index": index, "content_block": {"type": "tool_use", "id": call_id, "name": name, "input": {}}}

    def delta(index, text):
        return {"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": text}}

    return [
        {"type": "content_block_start", "index": 3, "content_block": {"type": "text", "text": "preface"}},
        start(7, "call_a", "f"),
        {"type": "content_block_start", "index": 5, "content_block": {"type": "thinking", "thinking": "plan", "signature": "sig"}},
        start(0, "call_b", "g"),
        delta(7, '{"x":'),
        delta(0, '{"y":'),
        delta(7, "1}"),
        delta(0, "2}"),
        {"type": "content_block_stop", "index": 7},
        {"type": "content_block_stop", "index": 0},
    ]


def _assert_tool_stream(messages):
    calls = [call for message in messages if message is not None for call in message.tool_calls or []]
    assert [call.index for call in calls] == [7, 0, 7, 0, 7, 0]
    assert [call.id for call in calls] == ["call_a", "call_b", "call_a", "call_b", "call_a", "call_b"]
    assert [call.function.name for call in calls] == ["f", "g", "f", "g", "f", "g"]
    assert [call.function.arguments for call in calls] == ["", "", '{"x":', '{"y":', "1}", "2}"]


def test_anthropic_adapter_tracks_interleaved_tool_blocks_by_provider_index():
    state = init_anthropic_stream_state()
    messages = [adapt_anthropic_stream_event(event, state) for event in _tool_stream_events()]
    _assert_tool_stream(messages)
    assert [block["input"] for block in state["raw_content"] if block["type"] == "tool_use"] == [{"x": 1}, {"y": 2}]


def test_streaming_forwards_identical_deltas_without_buffering_the_payload():

    state = init_anthropic_stream_state(capture_raw=False)
    capture = init_anthropic_stream_state()
    for event in _tool_stream_events():
        actual = adapt_anthropic_stream_event(event, state)
        expected = adapt_anthropic_stream_event(event, capture)
        assert actual == expected
        assert all(call["function"]["arguments"] == "" for call in state["tool_calls"].values())

    assert "raw_content" not in state
    assert not state["tool_calls"]


def test_anthropic_adapter_does_not_attach_unknown_block_delta_to_last_tool():

    state = init_anthropic_stream_state()
    adapt_anthropic_stream_event(_tool_stream_events()[1], state)
    message = adapt_anthropic_stream_event({"type": "content_block_delta", "index": 99, "delta": {"type": "input_json_delta", "partial_json": "{}"}}, state)
    assert not message.tool_calls
    assert state["raw_content"][0]["input"] == {}
    # A malformed missing/null index must not guess ownership from the last call.
    anonymous = {"type": "content_block_delta", "index": None, "delta": {"type": "input_json_delta", "partial_json": "{}"}}
    assert not adapt_anthropic_stream_event(anonymous, state).tool_calls


@contextmanager
def _api(status=200):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.path, self.headers, None))
            self.reply({"data": [{"id": "test-model"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers, body))
            if status != 200:
                self.reply({"error": {"type": "invalid_request_error", "message": "invalid format"}})
            elif self.path.endswith("count_tokens"):
                self.reply({"input_tokens": 17})
            elif body["stream"]:
                records = [": heartbeat", 'event: ping\r\ndata: {"type":\r\ndata: "ping"}']
                records.extend("data: " + json.dumps(event) for event in _tool_stream_events())
                records.append('event: message_stop\r\ndata: {"type": "message_stop"}')
                self.send_response(status)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(("\r\n\r\n".join(records) + "\r\n\r\n").encode())
            else:
                self.reply(
                    {
                        "id": "m",
                        "content": [{"type": "thinking", "thinking": "plan", "signature": "s"}, {"type": "tool_use", "name": "f", "id": "c", "input": {"x": 1}}],
                        "usage": {"input_tokens": 2, "output_tokens": 1},
                        "stop_reason": "tool_use",
                    }
                )

        def reply(self, data):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("request-id", "req_test")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=lambda: server.serve_forever(poll_interval=0.01))
        thread.start()
        try:
            yield settings("anthropic", f"http://127.0.0.1:{server.server_port}", "anthropic"), requests
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_messages_over_http(is_async, stream):
    with _api() as (config, requests):
        cache = {"type": "ephemeral"}
        system = [{"type": "text", "text": "instructions", "cache_control": cache}]
        options = {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": "hello"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}, "cache_control": cache}],
            "tool_choice": "required",
            "stream": stream,
            "skip_cutoff": True,
            "max_tokens": 32,
            "temperature": 0.2,
            "top_p": 0.7,
            "extra_query": {"trace": "1"},
            "extra_headers": {"anthropic-beta": "example"},
            "timeout": 12,
            "extra_body": {"cache_control": cache, "temperature": 0.9},
        }
        sent = []

        async def record(request):
            sent.append(request)

        async def run():
            async with httpx2.AsyncClient(trust_env=False, event_hooks={"request": [record]}) as http:
                client = create_async_chat_client(BackendType.Anthropic, model="test-model", settings=config, http_client=http)
                result = await client.create_completion(**options)
                if stream:
                    _assert_tool_stream([item async for item in result])
                assert (await client.model_list())["data"][0]["id"] == "test-model"
                assert await client.raw_client.count_tokens("test-model", options["messages"][1:]) == 17
                assert requests[-1][0] == "/v1/messages/count_tokens"
                assert (await client.endpoint.amodel_list())["data"][0]["id"] == "test-model"
                await client.raw_client.close()
                assert not http.is_closed
                return result

        if is_async:
            result = asyncio.run(run())
        else:
            with httpx2.Client(trust_env=False, event_hooks={"request": [sent.append]}) as http:
                client = create_chat_client(BackendType.Anthropic, model="test-model", settings=config, http_client=http)
                result = client.create_completion(**options)
                if stream:
                    _assert_tool_stream(list(result))
                assert client.model_list()["data"][0]["id"] == "test-model"
                assert client.raw_client.count_tokens("test-model", options["messages"][1:]) == 17
                assert requests[-1][0] == "/v1/messages/count_tokens"
                assert client.endpoint.model_list()["data"][0]["id"] == "test-model"
                client.raw_client.close()
                assert not http.is_closed
        if stream:
            assert result.metadata.stream_terminated and result.metadata.stream_exhausted
        else:
            assert result.reasoning_content == "plan" and result.usage.total_tokens == 3
            assert json.loads(result.tool_calls[0].function.arguments) == {"x": 1}
            assert result.metadata.request_id == "req_test"
        path, headers, body = requests[0]
        assert path == "/v1/messages?trace=1"
        assert headers["x-api-key"] == config["endpoints"][0]["api_key"]
        assert headers["anthropic-version"] and headers["anthropic-beta"] == "example"
        assert body["system"] == system and body["tools"][0]["cache_control"] == cache
        assert body["tool_choice"] == {"type": "any"}
        assert (body["cache_control"], body["temperature"], body["top_p"]) == (cache, 0.9, 0.7)
        assert sent[0].extensions["timeout"]["read"] == 12
        assert requests[1][0] == "/v1/models?limit=1000"


@pytest.mark.parametrize("stream", [False, True])
def test_http_error_preserves_provider_details_and_is_not_replayed(stream):
    with _api(400) as (config, requests), httpx2.Client(trust_env=False) as http:
        client = create_chat_client(BackendType.Anthropic, model="test-model", settings=config, http_client=http)
        with pytest.raises(APIStatusError) as caught:
            result = client.create_completion(messages=[{"role": "user", "content": "hello"}], max_tokens=4, skip_cutoff=True, stream=stream)
            if stream:
                next(result)
        error = caught.value
        assert error.kind == ErrorKind.INVALID_REQUEST and error.status_code == 400
        assert error.request_id == "req_test" and error.provider_code == "invalid_request_error"
        assert error.response.is_closed and len(requests) == 1


@pytest.mark.parametrize("prefix", ["", "us.", "eu.", "apac.", "global."])
def test_bedrock_count_uses_foundation_model_without_changing_inference_route(prefix):
    from vv_llm.chat_clients._anthropic_http import _bedrock
    from vv_llm.types.llm_parameters import EndpointSetting

    endpoint = EndpointSetting(id="bedrock", api_base="https://example.test", endpoint_type="anthropic_bedrock")
    foundation = "anthropic.claude-haiku-4-5-20251001-v1:0"
    model = prefix + foundation
    for action in ("count-tokens", "invoke", "invoke-with-response-stream"):
        body = {"model": model, "stream": action == "invoke-with-response-stream", "messages": []}
        url = _bedrock(endpoint, body, httpx2.Headers(), action == "count-tokens", "us-east-1")
        target = foundation if action == "count-tokens" else model
        assert url == f"https://example.test/model/{target}/{action}"
