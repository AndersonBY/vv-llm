import json
from typing import Any, cast

from ..types.response import ChatCompletionDeltaMessage, ChatCompletionMessage, PromptTokensDetails, Usage
from .tool_call_parser import refactor_tool_calls


class ResponseStreamError(RuntimeError):
    """A provider error event, preserving its code for caller retry policy."""

    def __init__(self, event: Any):
        payload = getattr(event, "error", None) or event
        if isinstance(payload, dict):
            self.code = payload.get("code")
            message = payload.get("message")
        else:
            self.code = getattr(payload, "code", None)
            message = getattr(payload, "message", None)
        self.body = {"code": self.code, "message": message}
        super().__init__(f"Responses stream error: {self.code}: {message}")


def _response_tool_call_id(item: Any) -> str | None:
    """Prefer the provider ``call_id`` so tool results can be correlated."""

    return getattr(item, "call_id", None) or getattr(item, "id", None)


def _response_tool_call_delta(
    output_index: int,
    tool_call: dict[str, Any],
    arguments: str,
    *,
    include_header: bool,
    raw_content: dict[str, Any] | None = None,
) -> ChatCompletionDeltaMessage:
    """Emit one incremental tool-call delta; only the first delta carries id/name."""

    function: dict[str, Any] = {"arguments": arguments}
    call: dict[str, Any] = {"index": output_index, "type": "function", "function": function}
    if include_header:
        function["name"] = tool_call.get("name")
        call["id"] = tool_call.get("id")
    tool_call["started"] = True
    return ChatCompletionDeltaMessage(tool_calls=cast(Any, [call]), raw_content=raw_content)


def _response_tool_call_remainder(tool_call: dict[str, Any], full_arguments: str | None) -> str:
    """Return the arguments that were not streamed incrementally."""

    full = full_arguments or ""
    streamed = "".join(tool_call["arguments"])
    if not full or full == streamed:
        return ""
    remainder = full[len(streamed) :] if streamed and full.startswith(streamed) else full
    tool_call["arguments"] = [streamed + remainder]
    return remainder


def _gemini3_tool_call_raw_content(tool_call: dict[str, Any]) -> dict[str, Any] | None:
    extra_content = tool_call.get("extra_content")
    if isinstance(extra_content, dict) and extra_content.get("google"):
        return {"google": extra_content["google"]}
    return None


def normalize_response_api_usage(usage: Any) -> Usage | None:
    """Map Responses usage to the shared Chat Completions usage shape."""
    if usage is None:
        return None

    input_tokens_details = getattr(usage, "input_tokens_details", None)
    cached_tokens = getattr(input_tokens_details, "cached_tokens", None)
    return Usage(
        completion_tokens=usage.output_tokens or 0,
        prompt_tokens=usage.input_tokens or 0,
        total_tokens=(usage.input_tokens or 0) + (usage.output_tokens or 0),
        prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_tokens) if cached_tokens is not None else None,
    )


def adapt_response_api_stream_event(event: Any, final_tool_calls: dict[int, dict[str, Any]], is_gemini3: bool) -> tuple[list[ChatCompletionDeltaMessage], Usage | None]:
    """Convert a Responses API stream event into ChatCompletionDeltaMessage objects.

    Tool-call arguments are emitted exactly once: the first delta carries the
    call header, argument deltas carry their own fragment, and the terminal
    ``*.done`` events only append a fragment that was never streamed.
    """

    event_type = event.type

    if event_type == "response.output_text.delta":
        if event.delta:
            return [ChatCompletionDeltaMessage(content=event.delta)], None
        return [], None

    if event_type == "response.output_item.added":
        item = event.item
        output_index = event.output_index
        if item and item.type == "function_call" and output_index is not None:
            tool_call = final_tool_calls[output_index] = {
                "id": _response_tool_call_id(item),
                "name": item.name,
                "arguments": [getattr(item, "arguments", None) or ""],
                "extra_content": getattr(item, "extra_content", None),
                "started": False,
            }
            return [
                _response_tool_call_delta(
                    output_index,
                    tool_call,
                    tool_call["arguments"][0],
                    include_header=True,
                )
            ], None
        return [], None

    if event_type == "response.function_call_arguments.delta":
        output_index = event.output_index
        delta = event.delta
        if output_index is not None and delta is not None:
            tool_call = final_tool_calls.setdefault(output_index, {"id": None, "name": None, "arguments": [], "extra_content": None, "started": False})
            tool_call["arguments"].append(delta)
            return [
                _response_tool_call_delta(
                    output_index,
                    tool_call,
                    delta,
                    include_header=not tool_call["started"],
                )
            ], None
        return [], None

    if event_type == "response.function_call_arguments.done":
        output_index = event.output_index
        if output_index is not None:
            tool_call = final_tool_calls.setdefault(output_index, {"id": None, "name": None, "arguments": [], "extra_content": None, "started": False})
            raw_content = _gemini3_tool_call_raw_content(tool_call) if is_gemini3 else None
            remainder = _response_tool_call_remainder(tool_call, getattr(event, "arguments", None))
            if remainder:
                return [
                    _response_tool_call_delta(
                        output_index,
                        tool_call,
                        remainder,
                        include_header=not tool_call["started"],
                        raw_content=raw_content,
                    )
                ], None
            if raw_content is not None:
                return [ChatCompletionDeltaMessage(raw_content=raw_content)], None
        return [], None

    if event_type == "response.output_item.done":
        item = event.item
        output_index = event.output_index
        if item and item.type == "function_call" and output_index is not None:
            tool_call = final_tool_calls.setdefault(
                output_index,
                {
                    "id": _response_tool_call_id(item),
                    "name": item.name,
                    "arguments": [],
                    "extra_content": getattr(item, "extra_content", None),
                    "started": False,
                },
            )
            remainder = _response_tool_call_remainder(tool_call, getattr(item, "arguments", None))
            if remainder:
                return [
                    _response_tool_call_delta(
                        output_index,
                        tool_call,
                        remainder,
                        include_header=not tool_call["started"],
                    )
                ], None
        return [], None

    if event_type == "response.completed":
        final_resp = event.response
        return [], normalize_response_api_usage(final_resp.usage if final_resp else None)

    if event_type in ("response.error", "error"):
        raise ResponseStreamError(event)

    return [], None


def init_anthropic_stream_state(*, capture_raw: bool = True) -> dict:
    # Chat clients forward deltas directly. Only callers inspecting the assembled
    # provider blocks need a second copy of the output.
    if not capture_raw:
        return {"usage": {}, "tool_calls": {}}
    return {
        "content": "",
        "reasoning_content": "",
        "usage": {},
        "tool_calls": {},
        "blocks": {},
        "arguments": {},
        "raw_content": [],
    }


def _block(block: dict) -> dict:
    # Preserve the normalized public shape of optional fields in raw_content.
    if block["type"] == "text":
        return {"citations": None, **block}
    if block["type"] == "tool_use":
        return {"caller": None, "toolset_name": None, **block}
    return block.copy()


def _capture_anthropic_delta(delta: dict, index: int | None, state: dict) -> None:
    block = state["blocks"].get(index)
    if block is None:
        return
    kind = delta["type"]
    if kind == "text_delta":
        state["content"] += delta["text"]
        block["text"] += delta["text"]
    elif kind == "thinking_delta":
        state["reasoning_content"] += delta["thinking"]
        block["thinking"] += delta["thinking"]
    elif kind == "signature_delta":
        block["signature"] = block.get("signature", "") + delta["signature"]
    elif kind == "redacted_thinking_delta":
        block["data"] = block.get("data", "") + delta["data"]
    elif kind == "citations_delta":
        if block.get("citations") is None:
            block["citations"] = []
        block["citations"].append(delta["citation"])
    elif kind == "input_json_delta" and index in state["tool_calls"]:
        state["arguments"][index].append(delta["partial_json"])


def _prompt_usage(usage: dict, *, stream: bool) -> dict:
    cached = usage.get("cache_read_input_tokens") or 0
    created = usage.get("cache_creation_input_tokens") or 0
    result: dict = {"prompt_tokens": usage["input_tokens"] + cached + created}
    if cached or not stream:
        result["prompt_tokens_details"] = {"cached_tokens": cached}
    if created or not stream:
        result["cache_creation_tokens"] = created
    return result


def adapt_anthropic_stream_event(chunk: dict, stream_state: dict) -> ChatCompletionDeltaMessage | None:
    capture = "raw_content" in stream_state
    kind = chunk["type"]
    index = chunk.get("index")
    if kind == "message_start":
        stream_state["usage"] = _prompt_usage(chunk["message"]["usage"], stream=True)
    elif kind == "content_block_start":
        block = _block(chunk["content_block"])
        if capture:
            stream_state["raw_content"].append(block)
            stream_state["blocks"][index] = block
        calls = []
        if block["type"] == "tool_use":
            call = {"index": index, "id": block["id"], "function": {"arguments": "", "name": block["name"]}, "type": "function"}
            stream_state["tool_calls"][index] = call
            calls.append(call)
            if capture:
                stream_state["arguments"][index] = []
        return ChatCompletionDeltaMessage.model_validate(
            {
                "content": block["text"] if block["type"] == "text" else "",
                "reasoning_content": block.get("thinking"),
                "tool_calls": calls,
                "raw_content": block,
            }
        )
    elif kind == "content_block_delta":
        delta = chunk["delta"]
        calls = []
        if delta["type"] == "input_json_delta" and index is not None and index in stream_state["tool_calls"]:
            call = stream_state["tool_calls"][index]
            calls.append({**call, "function": {"arguments": delta["partial_json"], "name": call["function"]["name"]}})
        if capture:
            _capture_anthropic_delta(delta, index, stream_state)
        return ChatCompletionDeltaMessage.model_validate(
            {
                "content": delta["text"] if delta["type"] == "text_delta" else "",
                "reasoning_content": delta.get("thinking"),
                "tool_calls": calls,
                "raw_content": delta,
            }
        )
    elif kind == "message_delta":
        usage = stream_state["usage"]
        output = chunk["usage"]["output_tokens"]
        usage.update(completion_tokens=output, total_tokens=usage["prompt_tokens"] + output)
        return ChatCompletionDeltaMessage(usage=Usage.model_validate(usage))
    elif kind == "content_block_stop":
        stream_state["tool_calls"].pop(index, None)
        if capture:
            block = stream_state["blocks"].pop(index, None)
            parts = stream_state["arguments"].pop(index, None)
            if parts and block is not None:
                block["input"] = json.loads("".join(parts))
    return None


def build_anthropic_completion_message(content_blocks: list[dict], usage: dict) -> ChatCompletionMessage:
    counts = _prompt_usage(usage, stream=False)
    counts.update(completion_tokens=usage["output_tokens"], total_tokens=counts["prompt_tokens"] + usage["output_tokens"])
    calls = [block for block in content_blocks if block["type"] == "tool_use"]
    return ChatCompletionMessage.model_validate(
        {
            "content": "".join(block["text"] for block in content_blocks if block["type"] == "text"),
            "reasoning_content": "".join(block["thinking"] for block in content_blocks if block["type"] == "thinking"),
            "raw_content": [_block(block) for block in content_blocks],
            "usage": counts,
            "tool_calls": refactor_tool_calls(calls) if calls else None,
        }
    )
