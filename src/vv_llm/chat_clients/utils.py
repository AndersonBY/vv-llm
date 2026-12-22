from __future__ import annotations

# @Author: Bi Ying
# @Date:   2024-07-26 14:48:55
import re
import json
import uuid
import warnings
import logging
from functools import lru_cache
from math import ceil
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, cast

import httpx2

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessageParam
    from ..types.llm_parameters import NotGiven, ToolParam

from ..settings import settings, order_endpoints
from ..types.enums import BackendType
from ..types.llm_parameters import (
    VectorVeinMessage,
    VectorVeinWorkflowMessage,
)
from ..types.settings import EndpointOptionDict


logger = logging.getLogger(__name__)


def _endpoint_choice_enabled(endpoint_choice: str | EndpointOptionDict | dict[str, Any]) -> bool:
    return not (isinstance(endpoint_choice, dict) and endpoint_choice.get("enabled") is False)


def _encoding(model: str):
    import tiktoken

    return tiktoken.encoding_for_model(model)


@lru_cache(maxsize=1)
def _get_qwen_tokenizer(model: str):
    # Qwen vocabularies vary by model. Retain only the most recent tokenizer.
    from qwen_tokenizer import get_tokenizer

    return get_tokenizer(model)


class ToolCallContentProcessor:
    tool_use_re = re.compile(r"<\|▶\|>(.*?)<\|◀\|>", re.DOTALL)

    def __init__(self, content: str):
        self.content = content

    @property
    def non_tool_content(self):
        return re.sub(self.tool_use_re, "", self.content).strip()

    @property
    def tool_calls(self):
        if "<|▶|>" not in self.content or "<|◀|>" not in self.content:
            return {}
        tool_calls_matches = re.findall(self.tool_use_re, self.content)
        if tool_calls_matches:
            tool_calls = []
            for idx, match in enumerate(tool_calls_matches):
                try:
                    tool_call_data = json.loads(match)
                    arguments = json.dumps(tool_call_data["arguments"], ensure_ascii=False)
                    tool_calls.append(
                        {
                            "index": idx,
                            "id": f"tool_call_{uuid.uuid4()}",
                            "function": {
                                "arguments": arguments,
                                "name": tool_call_data["name"],
                            },
                            "type": "function",
                        }
                    )
                except json.JSONDecodeError:
                    logger.warning("Failed to parse tool call data. content=%s match=%s", self.content, match)

            if not tool_calls:
                return {}

            return {"tool_calls": tool_calls}
        else:
            return {}


def _get_first_enabled_endpoint(backend_setting, settings):
    """Get the first enabled endpoint from backend settings"""
    for endpoint_choice in order_endpoints(backend_setting.endpoints):
        if not _endpoint_choice_enabled(endpoint_choice):
            continue
        if isinstance(endpoint_choice, dict):
            endpoint_id = endpoint_choice["endpoint_id"]
        else:
            endpoint_id = endpoint_choice

        try:
            endpoint = settings.get_endpoint(endpoint_id)
            if endpoint.enabled:
                return endpoint
        except ValueError:
            # Endpoint not found, skip it
            continue
    return None


def get_token_counts(text: str | dict, model: str = "", use_token_server_first: bool = True) -> int:
    """Count text on demand. Chat requests never invoke this utility."""
    if use_token_server_first and settings.token_server is not None:
        server = settings.token_server
        base_url = server.url if server.url is not None else f"http://{server.host}:{server.port}"
        response = httpx2.post(f"{base_url}/count_tokens", json={"text": text, "model": model})
        response.raise_for_status()
        return response.json()["total_tokens"]

    try:
        return _count_tokens(text, model)
    except ModuleNotFoundError as exc:
        if exc.name not in {"tiktoken", "deepseek_tokenizer", "qwen_tokenizer"}:
            raise
        raise ModuleNotFoundError("Local token counting requires pip install 'vv-llm[tokenizers]'", name=exc.name) from exc


def _count_tokens(text: str | dict, model: str) -> int:
    if not isinstance(text, str):
        text = str(text)
    if model == "gpt-3.5-turbo":
        return len(_encoding("gpt-3.5-turbo").encode(text))
    elif model.startswith(("gpt-4o", "o1-", "o3-")):
        return len(_encoding("gpt-4o").encode(text))
    elif model.startswith(("abab", "MiniMax")):
        backend_setting = settings.get_backend(BackendType.MiniMax).models[model]
        if len(backend_setting.endpoints) == 0:
            return int(len(text) / 1.33)
        endpoint = _get_first_enabled_endpoint(backend_setting, settings)
        if endpoint is None:
            return int(len(text) / 1.33)
        tokenize_url = "https://api.minimax.chat/v1/tokenize"
        headers = {"Authorization": f"Bearer {endpoint.api_key}", "Content-Type": "application/json"}
        request_body = {
            "model": model,
            "tokens_to_generate": 128,
            "temperature": 0.2,
            "messages": [
                {"sender_type": "USER", "text": text},
            ],
        }

        response = httpx2.post(tokenize_url, headers=headers, json=request_body, proxy=endpoint.proxy or None)
        response.raise_for_status()
        result = response.json()
        return result["segments_num"]
    elif model.startswith(("moonshot", "kimi")):
        backend_setting = settings.get_backend(BackendType.Moonshot).models[model]
        if len(backend_setting.endpoints) == 0:
            return len(_encoding("gpt-3.5-turbo").encode(text))
        endpoint = _get_first_enabled_endpoint(backend_setting, settings)
        if endpoint is None:
            return len(_encoding("gpt-3.5-turbo").encode(text))
        tokenize_url = f"{endpoint.api_base}/tokenizers/estimate-token-count"
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {endpoint.api_key}"}
        request_body = {
            "model": model,
            "messages": [
                {"role": "user", "content": text},
            ],
        }
        response = httpx2.post(tokenize_url, headers=headers, json=request_body, proxy=endpoint.proxy or None)
        response.raise_for_status()
        result = response.json()
        return result["data"]["total_tokens"]
    elif model.startswith("gemini"):
        backend_setting = settings.get_backend(BackendType.Gemini).models[model]
        if len(backend_setting.endpoints) == 0:
            return len(_encoding("gpt-3.5-turbo").encode(text))
        endpoint = _get_first_enabled_endpoint(backend_setting, settings)
        if endpoint is None:
            return len(_encoding("gpt-3.5-turbo").encode(text))

        api_base = endpoint.api_base.removesuffix("/openai/") if endpoint.api_base else "https://generativelanguage.googleapis.com/v1beta"
        if backend_setting.id.startswith("gemini-3"):
            base_url = f"{api_base}/models/gemini-2.5-pro:countTokens"
        else:
            base_url = f"{api_base}/models/{backend_setting.id}:countTokens"
        params = {"key": endpoint.api_key}
        request_body = {
            "contents": {
                "role": "USER",
                "parts": [
                    {"text": text},
                ],
            },
        }
        response = httpx2.post(base_url, params=params, json=request_body, proxy=endpoint.proxy or None)
        response.raise_for_status()
        result = response.json()
        return result["totalTokens"]
    elif model.startswith("claude"):
        backend_setting = settings.get_backend(BackendType.Anthropic)
        from ._anthropic_http import AnthropicHTTPClient

        setting = backend_setting.models.get(model)
        if setting is not None:
            for binding in order_endpoints(setting.endpoints):
                if not _endpoint_choice_enabled(binding):
                    continue
                endpoint_id = binding if isinstance(binding, str) else binding["endpoint_id"]
                endpoint = settings.get_endpoint(endpoint_id)
                if not endpoint.enabled or (endpoint.endpoint_type or "").startswith("openai"):
                    continue
                model_id = (binding.get("model_id") if isinstance(binding, dict) else None) or setting.id
                client = AnthropicHTTPClient(endpoint)
                try:
                    return client.count_tokens(model_id, [{"role": "user", "content": text}])
                finally:
                    client.close()

        warnings.warn("Fallback to GPT-4o token counting", stacklevel=2)
        return len(_encoding("gpt-4o").encode(text))
    elif model.startswith("deepseek"):
        from deepseek_tokenizer import deepseek_tokenizer

        return len(deepseek_tokenizer.encode(text))
    elif model.startswith("qwen"):
        qwen_tokenizer = _get_qwen_tokenizer(model)
        return len(qwen_tokenizer.encode(text))
    elif model.startswith("stepfun"):
        backend_setting = settings.get_backend(BackendType.StepFun).models[model]
        if len(backend_setting.endpoints) == 0:
            return len(_encoding("gpt-3.5-turbo").encode(text))
        endpoint = _get_first_enabled_endpoint(backend_setting, settings)
        if endpoint is None:
            return len(_encoding("gpt-3.5-turbo").encode(text))
        tokenize_url = f"{endpoint.api_base}/token/count"
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {endpoint.api_key}"}
        request_body = {
            "model": model,
            "messages": [
                {"role": "user", "content": text},
            ],
        }
        response = httpx2.post(tokenize_url, headers=headers, json=request_body, proxy=endpoint.proxy or None)
        response.raise_for_status()
        result = response.json()
        return result["data"]["total_tokens"]
    elif model.startswith("glm"):
        backend_setting = settings.get_backend(BackendType.ZhiPuAI).models[model]
        if len(backend_setting.endpoints) == 0:
            return len(_encoding("gpt-3.5-turbo").encode(text))
        endpoint = _get_first_enabled_endpoint(backend_setting, settings)
        if endpoint is None:
            return len(_encoding("gpt-3.5-turbo").encode(text))
        if model not in ("glm-4-plus", "glm-4-long", "glm-4-0520", "glm-4-air", "glm-4-flash"):
            model = "glm-4-plus"
        tokenize_url = f"{endpoint.api_base or 'https://open.bigmodel.cn/api/paas/v4'}/tokenizer"
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {endpoint.api_key}"}
        request_body = {
            "model": model,
            "messages": [
                {"role": "user", "content": text},
            ],
        }
        response = httpx2.post(tokenize_url, headers=headers, json=request_body, proxy=endpoint.proxy or None)
        response.raise_for_status()
        result = response.json()
        return result["usage"]["prompt_tokens"]
    else:
        return len(_encoding("gpt-4o").encode(text))


def calculate_image_tokens(width: int, height: int, model: str = "gpt-4o"):
    if model.startswith("moonshot"):
        return 1024

    if width > 2048 or height > 2048:
        aspect_ratio = width / height
        if aspect_ratio > 1:
            width, height = 2048, int(2048 / aspect_ratio)
        else:
            width, height = int(2048 * aspect_ratio), 2048

    if width >= height and height > 768:
        width, height = int((768 / height) * width), 768
    elif height > width and width > 768:
        width, height = 768, int((768 / width) * height)

    tiles_width = ceil(width / 512)
    tiles_height = ceil(height / 512)
    total_tokens = 85 + 170 * (tiles_width * tiles_height)

    return total_tokens


def get_message_token_counts(
    messages: list,
    tools: list | Iterable[ToolParam] | NotGiven | None = None,
    model: str = "gpt-4o",
    native_multimodal: bool = True,
) -> int:
    formatted_messages = format_messages(messages, backend=BackendType.OpenAI, native_multimodal=native_multimodal)

    # 合并所有文本内容
    all_text_content = []
    image_count = 0

    for message in formatted_messages:
        content = message["content"]
        if isinstance(content, str):
            all_text_content.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item["type"] == "text":
                    all_text_content.append(item["text"])
                elif isinstance(item, dict) and item["type"].startswith("image"):
                    image_count += 1

    # 一次性计算所有文本的 tokens
    combined_text = "\n".join(all_text_content)
    tokens = get_token_counts(combined_text, model) if combined_text else 0

    # 一次性计算所有图片的 tokens
    if image_count > 0:
        if native_multimodal:
            # TODO: Get real image size
            tokens += image_count * calculate_image_tokens(2048, 2048, model)
        else:
            tokens += image_count

    # 计算 tools tokens
    if isinstance(tools, Iterable) and tools:
        tokens += get_token_counts(str(list(tools)), model)

    return tokens


def format_image_message(
    image: str,
    backend: BackendType = BackendType.OpenAI,
    process_image: bool = True,
    cache_control: dict | None = None,
    max_image_dimension: int | None = None,
) -> dict:
    if process_image:
        from ..utilities.media_processing import ImageProcessor

        image_processor = ImageProcessor(image_source=image, max_image_dimension=max_image_dimension)
        if backend == BackendType.OpenAI:
            result = {
                "type": "image_url",
                "image_url": {"url": image_processor.data_url},
            }
        elif backend == BackendType.Anthropic:
            result = {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": image_processor.mime_type,
                    "data": image_processor.base64_image,
                },
            }
        else:
            result = {
                "type": "image_url",
                "image_url": {"url": image_processor.data_url},
            }
    else:
        if backend == BackendType.Anthropic:
            result = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image}}
        else:
            result = {"type": "image_url", "image_url": {"url": image}}

    # Preserve cache_control if provided
    if cache_control is not None:
        result["cache_control"] = cache_control

    return result


def format_workflow_messages(message: VectorVeinWorkflowMessage, content: str, backend: BackendType):
    formatted_messages = []
    metadata = message.get("metadata", {}) if isinstance(message, dict) else {}
    selected_workflow = metadata.get("selected_workflow", {}) if isinstance(metadata, dict) else {}

    # 尝试保留原始 tool_calls（其中可能包含 Gemini 的 thought_signature）
    preserved_tool_calls: list[dict] = []
    if isinstance(metadata, dict) and isinstance(metadata.get("tool_calls"), list):
        preserved_tool_calls = [tc for tc in metadata["tool_calls"] if isinstance(tc, dict)]
    if not preserved_tool_calls:
        content_block = message.get("content", {}) if isinstance(message, dict) else {}
        if isinstance(content_block, dict) and isinstance(content_block.get("tool_calls"), list):
            preserved_tool_calls = [tc for tc in content_block["tool_calls"] if isinstance(tc, dict)]

    preserved_tool_call = preserved_tool_calls[0] if preserved_tool_calls else None
    preserved_func = preserved_tool_call.get("function") if isinstance(preserved_tool_call, dict) else {}

    tool_call_id = None
    if isinstance(preserved_tool_call, dict) and preserved_tool_call.get("id"):
        tool_call_id = preserved_tool_call["id"]
    if tool_call_id is None and isinstance(selected_workflow, dict):
        tool_call_id = selected_workflow.get("tool_call_id") or metadata.get("record_id")

    tool_name = None
    if isinstance(preserved_func, dict) and preserved_func.get("name"):
        tool_name = preserved_func["name"]
    if tool_name is None and isinstance(selected_workflow, dict):
        tool_name = selected_workflow.get("function_name")

    tool_arguments = None
    if isinstance(preserved_func, dict) and preserved_func.get("arguments"):
        tool_arguments = preserved_func["arguments"]
    if tool_arguments is None and isinstance(selected_workflow, dict):
        tool_arguments = json.dumps(selected_workflow.get("params", {}), ensure_ascii=False)

    extra_content = preserved_tool_call.get("extra_content") if isinstance(preserved_tool_call, dict) else None

    # Extract cache_control from preserved_tool_call if present
    tool_cache_control = preserved_tool_call.get("cache_control") if isinstance(preserved_tool_call, dict) else None

    # 工具调用消息
    if backend in (BackendType.OpenAI, BackendType.ZhiPuAI, BackendType.Mistral, BackendType.Yi, BackendType.Gemini, BackendType.DeepSeek, BackendType.Xiaomi):
        tool_call_entry = {
            "id": tool_call_id,
            "type": "function",
            "function": {
                "name": tool_name,
                "arguments": tool_arguments,
            },
        }
        if extra_content:
            tool_call_entry["extra_content"] = extra_content
        if tool_cache_control:
            tool_call_entry["cache_control"] = tool_cache_control
        tool_call_message = {
            "content": content,
            "role": "assistant",
            "tool_calls": [tool_call_entry],
        }
    elif backend == BackendType.Anthropic:
        tool_use_block = {
            "type": "tool_use",
            "id": tool_call_id,
            "name": tool_name,
            "input": selected_workflow.get("params", {}),
        }
        # Preserve cache_control for tool_use block
        if tool_cache_control:
            tool_use_block["cache_control"] = tool_cache_control
        tool_call_message = {
            "role": "assistant",
            "content": [tool_use_block],
        }
        if content:
            tool_call_message["content"].insert(0, {"type": "text", "text": content})
    else:
        tool_call_message = {
            "content": json.dumps(
                {
                    "name": message["metadata"]["selected_workflow"]["function_name"],
                    "arguments": json.dumps(message["metadata"]["selected_workflow"]["params"], ensure_ascii=False),
                },
                ensure_ascii=False,
            ),
            "role": "assistant",
        }
    formatted_messages.append(tool_call_message)

    # 工具调用结果消息
    if backend in (BackendType.OpenAI, BackendType.ZhiPuAI, BackendType.Mistral, BackendType.Yi, BackendType.Gemini, BackendType.DeepSeek, BackendType.Xiaomi):
        tool_call_result_message = {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": message["metadata"].get("workflow_result", ""),
        }
    elif backend == BackendType.Anthropic:
        tool_result_block = {
            "type": "tool_result",
            "tool_use_id": message["metadata"]["selected_workflow"]["tool_call_id"],
            "content": message["metadata"].get("workflow_result", ""),
        }
        tool_call_result_message = {
            "role": "user",
            "content": [tool_result_block],
        }
    else:
        tool_call_result_message = {
            "role": "user",
            "content": json.dumps(
                {
                    "function": message["metadata"]["selected_workflow"]["function_name"],
                    "result": message["metadata"].get("workflow_result", ""),
                },
                ensure_ascii=False,
            ),
        }
    formatted_messages.append(tool_call_result_message)

    # if content and backend not in (BackendType.Mistral, BackendType.Anthropic):
    #     formatted_messages.append({"role": "assistant", "content": content})

    return formatted_messages


def transform_from_openai_message(
    message: ChatCompletionMessageParam,
    backend: BackendType,
    native_multimodal: bool = False,
    function_call_available: bool = False,
    process_image: bool = True,
    max_image_dimension: int | None = None,
):
    message_dict = cast(dict[str, Any], message)
    role = message.get("role", "user")
    content = message.get("content", "")
    tool_calls = message.get("tool_calls", [])

    if backend == BackendType.Anthropic:
        if role == "tool":
            tool_result_block = {
                "type": "tool_result",
                "tool_use_id": message_dict.get("tool_call_id"),
                "content": message_dict.get("content"),
            }
            # Preserve cache_control if present in message
            if "cache_control" in message_dict:
                tool_result_block["cache_control"] = message_dict["cache_control"]
            return {
                "role": "user",
                "content": [tool_result_block],
            }
        if isinstance(content, list):
            formatted_content = []
            for item in content:
                if isinstance(item, str):
                    formatted_content.append({"type": "text", "text": item})
                elif isinstance(item, dict) and "type" in item:
                    if item["type"] == "image_url":
                        # Extract cache_control from image item if present
                        item_cache_control = item.get("cache_control")
                        formatted_content.append(
                            format_image_message(
                                item["image_url"]["url"],
                                backend,
                                process_image,
                                cache_control=item_cache_control,
                                max_image_dimension=max_image_dimension,
                            )
                        )
                    else:
                        # Preserve the item as-is (including cache_control)
                        formatted_content.append(item)
            if tool_calls:
                for tool_call in tool_calls:
                    if isinstance(tool_call, dict) and "function" in tool_call:
                        tool_call_dict = cast(dict[str, Any], tool_call)
                        function_info = tool_call_dict["function"]
                        if isinstance(function_info, dict):
                            tool_use_block = {
                                "type": "tool_use",
                                "id": tool_call_dict["id"],
                                "name": function_info["name"],
                                "input": json.loads(function_info["arguments"]) if function_info.get("arguments") else {},
                            }
                            # Preserve cache_control from tool_call if present
                            if "cache_control" in tool_call_dict:
                                tool_use_block["cache_control"] = tool_call_dict["cache_control"]
                            formatted_content.append(tool_use_block)
            return {"role": role, "content": formatted_content}
        else:
            if tool_calls:
                formatted_content = [{"type": "text", "text": content}] if content else []
                for tool_call in tool_calls:
                    if isinstance(tool_call, dict) and "function" in tool_call:
                        tool_call_dict = cast(dict[str, Any], tool_call)
                        function_info = tool_call_dict["function"]
                        if isinstance(function_info, dict):
                            tool_use_block = {
                                "type": "tool_use",
                                "id": tool_call_dict["id"],
                                "name": function_info["name"],
                                "input": json.loads(function_info["arguments"]) if function_info.get("arguments") else {},
                            }
                            # Preserve cache_control from tool_call if present
                            if "cache_control" in tool_call_dict:
                                tool_use_block["cache_control"] = tool_call_dict["cache_control"]
                            formatted_content.append(tool_use_block)
                return {"role": role, "content": formatted_content}
            else:
                return {"role": role, "content": content}
    else:
        if isinstance(content, str):
            if not function_call_available:
                if message["role"] == "tool":
                    return {
                        "role": "user",
                        "content": f"Tool<tool_call_id: {message['tool_call_id']}> Call result: {content}",
                    }
                elif message["role"] == "assistant":
                    if tool_calls:
                        tool_calls_content = json.dumps(tool_calls, ensure_ascii=False)
                        content += f"Tool calls: {tool_calls_content}"
                    return {"role": role, "content": content}

            return message
        elif isinstance(content, list):
            formatted_content = []
            for item in content:
                if item["type"] == "image_url" and not native_multimodal:
                    formatted_content.append({"type": "text", "text": f"Image<image_url: {item['image_url']['url']}>"})
                elif item["type"] == "image_url" and process_image and max_image_dimension is not None:
                    formatted_image = format_image_message(
                        item["image_url"]["url"],
                        backend,
                        process_image=True,
                        cache_control=item.get("cache_control"),
                        max_image_dimension=max_image_dimension,
                    )
                    if "detail" in item["image_url"] and isinstance(formatted_image.get("image_url"), dict):
                        formatted_image["image_url"]["detail"] = item["image_url"]["detail"]
                    formatted_content.append(formatted_image)
                else:
                    # Preserve item as-is (including cache_control)
                    formatted_content.append(item)

            if not function_call_available:
                if message["role"] == "tool":
                    role = "user"
                    formatted_content = [
                        {
                            "type": "text",
                            "text": f"Tool<tool_call_id: {message['tool_call_id']}> Call result: {formatted_content}",
                        }
                    ]
                elif message["role"] == "assistant":
                    if tool_calls:
                        tool_calls_content = json.dumps(tool_calls, ensure_ascii=False)
                        formatted_content.append({"type": "text", "text": f"Tool calls: {tool_calls_content}"})

                return {"role": role, "content": formatted_content}

            if tool_calls:
                return {"role": role, "content": formatted_content, "tool_calls": tool_calls}
            else:
                return {"role": role, "content": formatted_content}
        else:
            return message


def format_messages(
    messages: Iterable[ChatCompletionMessageParam | VectorVeinMessage],
    backend: BackendType = BackendType.OpenAI,
    native_multimodal: bool = False,
    function_call_available: bool = False,
    process_image: bool = True,
    max_image_dimension: int | None = None,
) -> list:
    """将 VectorVein 和 OpenAI 的 Message 序列化后的格式转换为不同模型支持的格式

    Args:
        messages (list): VectorVein Or OpenAI messages list.
        backend (str, optional): Messages format target backend. Defaults to BackendType.OpenAI.
        native_multimodal (bool, optional): Use native multimodal ability. Defaults to False.
        function_call_available (bool, optional): Use function call ability. Defaults to False.
        process_image (bool, optional): Process image. Defaults to True.
        max_image_dimension (int, optional): Maximum width or height for model image inputs. Defaults to None.

    Returns:
        list: 转换后的消息列表
    """

    def is_vectorvein_message(message):
        return "content_type" in message

    formatted_messages = []

    for message in messages:
        if is_vectorvein_message(message):
            vectorvein_message = cast(dict[str, Any], message)
            match vectorvein_message.get("content_type"):
                case "TXT":
                    pass
                case "WKF":
                    pass
                case _:
                    content_type = vectorvein_message.get("content_type", "unknown")
                    raise ValueError(f"Unsupported message type: {content_type}")
            # 处理 VectorVein 格式的消息
            content_dict = vectorvein_message.get("content")
            if isinstance(content_dict, dict) and "text" in content_dict:
                content = cast(str, content_dict["text"])
            else:
                content = ""
            if vectorvein_message.get("content_type") == "TXT":
                role = "user" if vectorvein_message.get("author_type") == "U" else "assistant"
                formatted_message = format_text_message(
                    content,
                    role,
                    vectorvein_message.get("attachments", []),
                    backend,
                    native_multimodal,
                    process_image,
                    max_image_dimension=max_image_dimension,
                )
                formatted_messages.append(formatted_message)
            elif vectorvein_message.get("content_type") == "WKF" and vectorvein_message.get("status") in ("S", "R"):
                formatted_messages.extend(format_workflow_messages(cast(VectorVeinWorkflowMessage, vectorvein_message), content, backend))
        else:
            # 处理 OpenAI 格式的消息
            message = cast("ChatCompletionMessageParam", message)
            formatted_message = transform_from_openai_message(
                message,
                backend,
                native_multimodal,
                function_call_available,
                process_image,
                max_image_dimension,
            )
            formatted_messages.append(formatted_message)

    return formatted_messages


def format_text_message(
    content: str,
    role: str,
    attachments: list,
    backend: BackendType,
    native_multimodal: bool,
    process_image: bool = True,
    cache_control: dict | None = None,
    max_image_dimension: int | None = None,
):
    images_extensions = ("jpg", "jpeg", "png", "bmp")
    has_images = any(attachment.lower().endswith(images_extensions) for attachment in attachments)

    if attachments:
        content += "\n# Attachments:\n"
        content += "\n".join([f"- {attachment}" for attachment in attachments])

    if native_multimodal and has_images:
        text_block = {"type": "text", "text": content}
        # Add cache_control to the text block if provided
        if cache_control is not None:
            text_block["cache_control"] = cache_control
        return {
            "role": role,
            "content": [
                text_block,
                *[
                    format_image_message(
                        image=attachment,
                        backend=backend,
                        process_image=process_image,
                        max_image_dimension=max_image_dimension,
                    )
                    for attachment in attachments
                    if attachment.lower().endswith(images_extensions)
                ],
            ],
        }
    else:
        # If cache_control is provided, we need to use list format for content
        if cache_control is not None:
            text_block = {"type": "text", "text": content, "cache_control": cache_control}
            return {"role": role, "content": [text_block]}
        return {"role": role, "content": content}


def generate_tool_use_system_prompt(tools: list | str, format_type: str = "json") -> str:
    if format_type == "json":
        return (
            "You have access to the following tools. Use them if required and wait for the tool call result. Stop output after calling a tool.\n\n"
            f"# Tools\n{tools}\n\n"
            "# Requirements when using tools\n"
            "Must starts with <|▶|> and ends with <|◀|>\n"
            "Must be valid JSON format and pay attention to escape characters.\n"
            '## Output format\n<|▶|>{"name": "<function name:str>", "arguments": <arguments:dict>}<|◀|>\n\n'
            '## Example output\n<|▶|>{"name": "get_current_weather", "arguments": {"location": "San Francisco, CA"}}<|◀|>'
        )
    elif format_type == "xml":
        return (
            "You have access to the following tools. Use them if required and wait for the tool call result. Stop output after calling a tool.\n\n"
            f"# Tools\n{tools}\n\n"
            "# Requirements when using tools\n"
            "Must starts with <|▶|> and ends with <|◀|>\n"
            "Must be valid XML format.\n"
            "## Output format\n<|▶|><invoke><tool_name>[function name:str]</tool_name><parameters><parameter_1_name>[parameter_1_value]</parameter_1_name><parameter_2_name>[parameter_2_value]</parameter_2_name>...</parameters></invoke><|◀|>\n\n"
            "## Example output\n<|▶|><invoke><tool_name>calculator</tool_name><parameters><first_operand>1984135</first_operand><second_operand>9343116</second_operand><operator>*</operator></parameters></invoke><|◀|>"
        )
    else:
        return ""
