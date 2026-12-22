# vv-llm

[English README](./README.md)

面向多模型场景的统一 LLM 接口层。一套 API，17 种后端，同步 & 异步。

需要 Python 3.11 或更新版本。

```
pip install vv-llm
```

## 支持的后端

OpenAI | Anthropic | DeepSeek | Gemini | Qwen | Groq | Mistral | Moonshot | MiniMax | Yi | ZhiPuAI | Baichuan | StepFun | xAI | Xiaomi | Ernie | Local

同时支持 Azure OpenAI、Vertex AI 和 AWS Bedrock 部署。

## 快速开始

### 加载配置

```python
from vv_llm.settings import settings

settings.load({
    "endpoints": [
        {
            "id": "openai-default",
            "api_base": "https://api.openai.com/v1",
            "api_key": "sk-...",
        }
    ],
    "backends": {
        "openai": {
            "models": {
                "gpt-4o": {
                    "id": "gpt-4o",
                    "endpoints": ["openai-default"],
                }
            }
        }
    }
})
```

### 类型化同步调用（规范化请求）

```python
from vv_llm.chat_clients import create_chat_client, BackendType
from vv_llm import ChatRequest, ChatRequestOptions, ThinkingPreference

client = create_chat_client(BackendType.OpenAI, model="gpt-4o")
resp = client.create(
    ChatRequest(
        model="gpt-4o",
        messages=[{"role": "user", "content": "用一句话解释 RAG"}],
        options=ChatRequestOptions(
            thinking=ThinkingPreference.default(),
            max_tokens=512,
        ),
    )
)
print(resp.content)
```

`ChatRequest` 是规范化的运行时请求。跨 contract 边界时，使用
`ChatRequest.from_contract(...)` 解码 canonical JSON（其中 `model` 必填且
`options.stream` 嵌套在 options 内），使用 `to_contract()` 编码；headers、query
等运行时传输控制不会进入 canonical JSON。

`ThinkingPreference.default()` 保留 provider 默认行为，`enabled()` 或
`enabled(budget_tokens=...)` 显式开启，`disabled()` 显式关闭。

### 关键字参数 API

`create_completion(...)` 接受关键字参数。支持 Anthropic 风格 thinking 控制的
provider 可显式传入 `thinking`；不传时使用 provider 默认值：

```python
resp = client.create_completion(
    messages=[{"role": "user", "content": "直接回答"}],
    thinking={"type": "disabled"},
)
```

### Middleware、重试与 Metadata

需要 middleware hook、分类重试或执行 metadata 时，用
`MiddlewareChatClient` 包装 client：

```python
from vv_llm import ChatMiddlewareV1, ChatRequest, MiddlewareChatClient, RetryPolicy

class TraceMiddleware(ChatMiddlewareV1):
    def on_request(self, context, request):
        context.attributes["trace_id"] = "request-42"
        return request

runtime = MiddlewareChatClient(
    client,
    [TraceMiddleware()],
    retry_policy=RetryPolicy(max_attempts=3, total_timeout=20),
)
result = runtime.create_with_metadata(
    ChatRequest(messages=[{"role": "user", "content": "直接回答"}])
)

print(result.response.content)
print(result.metadata.provider, result.metadata.attempts, result.metadata.latency_ms)
```

`ErrorKind` 统一区分认证、限流、网络、超时、无效请求、上下文长度、内容策略、
模型不存在、provider 内部错误、序列化和配置错误。默认策略只重试瞬时错误，
并支持优先级更高的 `retry-after-ms`、秒数或 HTTP-date 格式的 `Retry-After`、
指数退避、抖动和可选的总 deadline。

### 显式 Registry 与 Fallback

Fallback 必须显式启用并声明顺序。每个注册项都声明模型能力，不兼容的 route
会在发请求之前跳过：

```python
from vv_llm import FallbackChatClient, FallbackRoute, ProviderRegistry

registry = ProviderRegistry()
registry.register(
    "primary",
    lambda: primary_client,
    capabilities=primary_client.capabilities,
)
registry.register(
    "secondary",
    lambda: secondary_client,
    capabilities=secondary_client.capabilities,
)
runtime = FallbackChatClient(
    registry,
    [
        FallbackRoute("primary", "primary-model"),
        FallbackRoute("secondary", "secondary-model"),
    ],
)
```

默认不会对认证和无效请求错误执行 fallback。流式调用只能在建立 stream 或首个
可见 chunk 之前切换 route；一旦已有输出，后续错误会直接返回，不会重放请求。

### 流式调用

```python
from vv_llm import ChatRequest

for chunk in client.create(ChatRequest(
    model="gpt-4o",
    messages=[{"role": "user", "content": "写一首四行诗"}],
    stream=True,
)):
    if chunk.content:
        print(chunk.content, end="")
```

### 异步调用

```python
import asyncio
from vv_llm.chat_clients import create_async_chat_client, BackendType
from vv_llm import ChatRequest

async def main():
    client = create_async_chat_client(BackendType.OpenAI, model="gpt-4o")
    resp = await client.create(ChatRequest(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hello"}],
    ))
    print(resp.content)

asyncio.run(main())
```

### HTTP 传输 client

`http_client` 参数同步调用接受 `httpx2.Client`，异步调用接受
`httpx2.AsyncClient`。应用可以注入自定义传输（例如离线
`MockTransport`），同时让 OpenAI 与 Anthropic SDK 使用同一套 HTTPX2
运行时：

```python
import httpx2
from vv_llm.chat_clients import BackendType, create_chat_client

transport = httpx2.MockTransport(
    lambda request: httpx2.Response(200, json={"choices": []}, request=request)
)
http_client = httpx2.Client(transport=transport)
client = create_chat_client(BackendType.OpenAI, model="gpt-4o", http_client=http_client)
```

需要由 vv-llm 自动创建传输 client 时，在 endpoint 中配置 `proxy`。旧版
`httpx.Client` 与 `httpx.AsyncClient` 不再接受，请改用对应的 HTTPX2 类型。

### Embedding 与 Rerank

```python
from vv_llm.settings import settings

settings.load({
    "endpoints": [
        {
            "id": "siliconflow",
            "api_base": "https://api.siliconflow.cn/v1",
            "api_key": "sk-...",
        }
    ],
    "backends": {},
    "embedding_backends": {
        "siliconflow": {
            "models": {
                "BAAI/bge-large-zh-v1.5": {
                    "id": "BAAI/bge-large-zh-v1.5",
                    "endpoints": ["siliconflow"],
                    "protocol": "openai_embeddings",
                }
            }
        }
    },
    "rerank_backends": {
        "siliconflow": {
            "models": {
                "BAAI/bge-reranker-v2-m3": {
                    "id": "BAAI/bge-reranker-v2-m3",
                    "endpoints": ["siliconflow"],
                    "protocol": "custom_json_http",
                    "request_mapping": {
                        "method": "POST",
                        "path": "/rerank",
                        "body_template": {
                            "model": "${model_id}",
                            "query": "${query}",
                            "documents": "${documents}",
                        },
                    },
                    "response_mapping": {
                        "results_path": "$.results[*]",
                        "field_map": {
                            "index": "$.index",
                            "relevance_score": "$.relevance_score",
                        },
                    },
                }
            }
        }
    },
})
```

```python
from vv_llm.embedding_clients import create_embedding_client
from vv_llm.rerank_clients import create_rerank_client

embedding_client = create_embedding_client("siliconflow", model="BAAI/bge-large-zh-v1.5")
embedding_resp = embedding_client.create_embeddings(input="hello world")
print(len(embedding_resp.data[0].embedding))

rerank_client = create_rerank_client("siliconflow", model="BAAI/bge-reranker-v2-m3")
rerank_resp = rerank_client.rerank(
    query="Apple",
    documents=["apple", "banana", "fruit", "vegetable"],
)
print(rerank_resp.results[0].index, rerank_resp.results[0].relevance_score)
```

```python
import asyncio
from vv_llm.embedding_clients import create_async_embedding_client
from vv_llm.rerank_clients import create_async_rerank_client

async def main():
    embedding_client = create_async_embedding_client("siliconflow", model="BAAI/bge-large-zh-v1.5")
    rerank_client = create_async_rerank_client("siliconflow", model="BAAI/bge-reranker-v2-m3")

    emb = await embedding_client.create_embeddings(input=["a", "b"])
    rr = await rerank_client.rerank(query="Apple", documents=["apple", "banana"])
    print(len(emb.data), len(rr.results))

asyncio.run(main())
```

## 推理强度

模型能力的 `reasoning_efforts` 缺省或为 null 表示未知，空列表表示不支持，非空列表声明实际选项。请求省略 `reasoning_effort` 使用服务端默认值；`none` 是显式值。

切换模型请使用请求的 `model` 或端点绑定的 `model_id`。`extra_body.model`
与选中的实际模型冲突时，即使使用 passthrough 也会报错。

`create` 和旧 `create_completion` 都支持 `capability_policy=CapabilityPolicy.STRICT`，默认 WARN，PASSTHROUGH 跳过模型范围校验，参数冲突始终报错。Responses 映射为 `reasoning.effort`，Anthropic 映射为 `output_config.effort`。绑定中的 `capabilities` 局部覆盖模型能力；registry 的 `model_capabilities` 按模型声明 fallback 能力，不自动降档。

现有关键字调用和类型化调用可以继续使用，不传 effort 仍使用服务端默认值。以前传入
未确认或不支持的档位，现在默认会发出警告并继续请求；显式选用 STRICT 后，未知
能力和非法档位都会在发送前报错。同步、异步、普通响应和流式响应使用同一套规则。

在 settings 中绑定 DeepSeek Flash 端点后：

```python
from vv_llm import CapabilityPolicy, ChatRequest, ChatRequestOptions
from vv_llm.chat_clients import BackendType, create_chat_client

client = create_chat_client(BackendType.DeepSeek, model="deepseek-flash")
print(client.capabilities.reasoning_efforts)
print(client.capabilities.reasoning_effort_aliases)

response = client.create(
    ChatRequest(
        model=client.model,
        messages=[{"role": "user", "content": "计算 37 * 19。"}],
        options=ChatRequestOptions(reasoning_effort="xhigh", max_tokens=256),
    ),
    capability_policy=CapabilityPolicy.STRICT,
)
# 请求仍传 xhigh，由服务商按文档映射为 high。
```

原来的关键字参数 API 同样支持严格校验：

```python
response = client.create_completion(
    messages=[{"role": "user", "content": "计算 37 * 19。"}],
    reasoning_effort="high",
    capability_policy=CapabilityPolicy.STRICT,
    max_tokens=256,
)
```

模型选择器展示实际档位，兼容输入不作为额外档位展示；列表中的 none 单独表示
关闭。effort 和 thinking 是两个控制：省略 effort 不会自动开启或关闭 thinking，
使用 `ThinkingPreference` 控制开关。GLM-5.3/FLASH 的 xhigh 会被严格校验拒绝，
这两个型号也不支持关闭 thinking；GLM-5.2 支持显式关闭。已记录的 GLM-5.2 实测中，
none/minimal 仍返回推理内容，而显式 disabled 没有返回推理内容。

新增的[离线能力/校验/fallback 示例](examples/reasoning_capabilities.py)和
[真实请求/开关/流式示例](examples/reasoning_effort.py)见[示例指南](examples/README.md#reasoning-effort)。

`reasoning_effort_aliases` 单独记录兼容输入及其实际目标。只有目标仍在 `reasoning_efforts` 中时才接受别名，请求原值由服务商映射。绑定中的档位列表和别名映射均整体替换。DeepSeek 实际为 low/high/max 三档，none 表示关闭；minimal → low，medium/xhigh → high，ultra → max。兼容别名不作为独立档位展示。

## 核心特性

- **统一接口** — 所有后端共享规范化 `ChatRequest` 执行入口，同时兼容 `create_completion` / `create_stream`
- **Embedding 与 rerank** — 提供统一的同步/异步检索客户端与标准化输出
- **类型安全的工厂** — `create_chat_client(BackendType.X)` 返回对应的客户端类型
- **多端点管理** — 按优先级数值升序选择可用端点，同级保持配置顺序
- **工具调用** — 跨后端标准化的 tool/function calling
- **多模态** — 支持文本 + 图片输入
- **思维链/推理** — 获取 Claude、DeepSeek Reasoner 等模型的推理过程
- **按需统计 Token** — 支持本地分词器、提供商计数接口和 Token Server
- **速率限制** — RPM/TPM 控制，支持 memory、Redis、DiskCache 后端
- **上下文窗口** — 将完整对话交给提供商判断是否超限
- **Prompt 缓存** — 支持 Anthropic prompt caching
- **重试与退避** — 可配置的重试逻辑
- **版本化 middleware** — provider adapter 外稳定的 `v1` 请求、响应和错误 hook
- **统一错误分类** — 带重试语义和请求上下文的 provider-neutral 错误
- **显式 fallback** — 只按注册顺序执行 capability-aware route，不隐式切换 provider
- **Scripted 测试** — 用确定性的响应、错误和 stream 脚本进行契约测试

模型端点绑定支持可选 `priority`，必须为大于等于 1 的整数，默认按 1 处理。
显式指定 `endpoint_id` 时使用指定端点。
`from vv_llm.settings import order_endpoints` 提供统一排序函数：
`order_endpoints(endpoints, preferred_endpoint_id=None)` 返回新列表，
偏好端点仅在同优先级内提前。

本包包含锁定的 `vv-llm-contract` 1.3.14 发布版。通过 `vv_llm.contract` 读取 contract
metadata、模型目录和完整性状态：

```python
from vv_llm.contract import contract_info, load_catalog, verify_contract

assert contract_info().contract_version == "1.3.14"
assert verify_contract().ok
catalog = load_catalog()
```

维护者可用 `pdm run contract-check` 校验包内副本，并用
`pdm run contract-sync --source PATH` 从已校验的 release 目录更新。

## 结束和拒绝证据（0.10.1）

Anthropic 原生路径和全部 OpenAI 兼容 chat client（包括 Gemini、Local）新增可选的
`response.metadata`、`chunk.metadata`，复用 `ResponseMetadata`。同步和异步字段相同：

| 字段 | 含义 |
| --- | --- |
| `finish_reason` | provider 原始 finish/stop reason；Responses 优先保留 `incomplete_details.reason`，缺失时保留 `status` |
| `finish_reason_normalized` | `stop`、`length`、`tool_calls`、`content_filter`、`refusal`、`other`；没有原值时为 `None` |
| `refusal` | provider 明确给出的拒绝文字；流中按顺序拼接，不根据结束原因或普通正文编造文字 |
| `stream_terminated` | 观察到终结信号为 `True`；观测可用但未见信号为 `False`；非流式、观测降级或不可用且未见其他终结信号为 `None` |
| `stream_exhausted` | 正常迭代耗尽后为 True；迭代中、提前关闭、流异常时为 False；非流式为 `None` |
| `termination_signals` | 实际观察到的信号，如 `finish_reason`、`[DONE]`、`message_delta.stop_reason`、`message_stop`、`response.completed` / `response.incomplete` / `response.failed` |

```python
stream = client.create_stream(messages=[{"role": "user", "content": "你好"}])
for chunk in stream:
    print(chunk.content or "", end="")
evidence = stream.metadata  # 一个 chunk 都没输出时也能查询
print(evidence.finish_reason, evidence.refusal, evidence.stream_terminated)
```

异步调用使用 `stream = await client.create_stream(...)` 和 `async for`。
返回对象保留 generator 协议（`send` / `throw` / `close`，异步对应
`asend` / `athrow` / `aclose`），新增 `metadata`；它不再是 Python 原生 generator 对象。
已有 chunk 引用这份**共享、持续更新的 metadata**。应在完整消费 stream 后读取或序列化
`stream.metadata`；循环内已经生成的字典不会包含后来到达的信号。不增发终结 chunk，
也不缓存正文等待终结。middleware 和 fallback 的 `create_with_metadata()` 保留同一份证据对象。
fallback 预读后的回放从未耗尽开始计数，调用方完整消费回放后才标为耗尽。
异步适配器在关闭、抛入异常、取消及异步生成器回收时等待其所属 SDK 流关闭；
GC 清理依赖仍在运行的事件循环。

`stream_terminated` 初始为 `False`。迭代中一旦观测降级，若此前没有终结信号，立即改为
`None`；任何已观察到的终结信号都会将其设为 `True`，包括降级后到达的信号。
后续降级不会清除已有的 `True`。读完之前，这些共享中间值仍可能变化，应完整消费后再判断。
`stream_exhausted=True` 且 `stream_terminated=False` 表示观测未降级、EOF 前未见终结信号；
若 `stream_terminated=None`，则终结情况不知道。
终结不等于成功：长度限制、过滤、拒绝和 Responses 失败也能终结流。未知 reason 原样保留、
归一为 `other`；原值缺失保持 `None`。Anthropic 的 `stop_reason="refusal"` 归一为
`refusal`，不会虚构拒绝文字。`model_context_window_exceeded` 归为 `length`，
`pause_turn` 继续归为 `other`。Responses 的 `status`、`incomplete_details`、`error`
另存于 `metadata.attributes`。Chat Completions 的结束和拒绝证据固定按 **choice.index=0**
选择，不受数组重排影响；provider 完全没有 index 字段时退回数组第一项。
旧正文适配器仍取数组第一项，本次不增加多候选正文聚合。
OpenAI 的 `[DONE]` 只在识别 SDK 内部 SSE decoder 接口后观察。不认识的接口保持原样，
写一条 warning，并在 `metadata.attributes["openai_done_observer"]` 留下诊断值：
`unsupported_stream`、`unsupported_decoder` 或 `observation_failed`。
0.10.1 中，降级后即使正常读完，`stream_terminated` 也保持 `None`，除非观察到
finish_reason 等其他终结信号将其设为 `True`。只有 DONE 的流因此可能读完但终结证据未知。
observer 自身异常不中断 SDK 消费，SDK 原有网络、解析异常继续抛出，不重发请求。
MockTransport 与本地 HTTP 回归包含同步、异步接口缺失和签名变化。

这些是 Python 运行时 metadata，与 vendored 1.3.14 的 canonical response JSON 分开。
`model_dump()` 不是 canonical response 编码器。需要跨语言传递时，调用方可显式使用现有
`x_*` 扩展（例如 `x_response_metadata`）保存 metadata dump；本次不改 schema、fixture、
catalog、lock 或 contract 版本。

## Python 能力矩阵

| 能力面 | Python 支持 | 边界 |
|---|---|---|
| Middleware | `MiddlewareChatClient` / `AsyncMiddlewareChatClient`；v1 request/response/error hook 与 metadata | 需要显式包装 chat client |
| Fallback | `FallbackChatClient` / `AsyncFallbackChatClient`；按顺序、按 capability 路由 | 流式只在建立阶段或首个可见 chunk 前切换 |
| Retry | `RetryPolicy` 与同步/异步执行器；错误分类、`Retry-After`、退避、jitter、deadline | 默认不重试认证和无效请求错误 |
| 确定性测试 | Scripted client、vendored protocol fixture、unit tests | 不访问网络；在线检查必须显式 opt-in |
| Chat provider | Anthropic 原生 adapter；15 个 OpenAI-compatible adapter；Local adapter | 同步/异步和流式统一；tool、结构化输出、多模态、thinking 由模型/provider 决定 |
| Embedding | 同步/异步配置型 client | 支持 OpenAI embeddings、SiliconFlow、Cohere、Voyage、自定义 JSON HTTP protocol |
| Rerank | 同步/异步配置型 client | 支持 OpenAI-compatible、Cohere、Jina、Voyage、SiliconFlow、自定义 JSON HTTP protocol |

### Chat Provider 矩阵

| Adapter | Provider | 传输与共同行为 |
|---|---|---|
| Native | Anthropic | 原生同步/异步 chat、stream、tools、vision、thinking、prompt cache 处理 |
| OpenAI-compatible | OpenAI、DeepSeek、Gemini、Groq、MiniMax、Mistral、Moonshot、Qwen、Yi、ZhiPuAI、Baichuan、StepFun、xAI、Xiaomi、Ernie | 共用同步/异步请求与 stream 标准化；tools、结构化输出、多模态、reasoning 以 vendored model catalog 和 provider endpoint 为准 |
| Local | Local | 同样的同步/异步与 stream adapter 形状；具体能力由部署 endpoint 决定 |

## 使用示例

可运行示例位于 [`examples/`](examples/README.md)：`basic_chat.py`、
`streaming.py`、`tools.py`、`multimodal.py` 和 `contract_json.py` 覆盖主要的
类型化请求路径；`async_streaming.py`、`typed_thinking.py`、
`middleware_metadata.py` 与 `registry_fallback.py` 覆盖扩展能力，其中最后一个
完全离线且使用确定性 scripted client。新增的 `reasoning_capabilities.py` 也完全
离线；`reasoning_effort.py` 使用本地配置发送一次请求，并支持流式输出。

## 缓存 Usage 语义

OpenAI-compatible chat completion 通过 `usage.prompt_tokens_details.cached_tokens` 表示缓存读取量。`usage.prompt_tokens` 始终是总输入 token 数，因此调用方可用 `prompt_tokens - cached_tokens` 计算未缓存输入。该路径不会填充 Anthropic 的 `cache_read_input_tokens` 字段，因为 Anthropic 将其基础 `input_tokens` 定义为未缓存输入，两者口径不同。

对通用 OpenAI-compatible 后端，缓存读取字段省略时仍保持未知，显式的 `cached_tokens: 0` 则保留为观测零。Moonshot 的冷请求可能同时省略顶层 `cached_tokens` 和 `prompt_tokens_details`；仅在两者都完全省略时，vv-llm 才依据 provider 契约投影 `prompt_tokens_details.cached_tokens = 0`。显式 `null` 或无效缓存值继续保持未知。

## 上下文窗口与输出上限

聊天客户端在转换协议时保留完整历史，发送前不会分词、调用 Token Server 或截断消息。提供商因上下文超限拒绝请求时，调用方会收到错误。需要压缩历史时，请在应用层处理，保留配对的工具调用和结果。可选的 TPM 限流仍会独立估算用量。

OpenAI 兼容的 Chat Completions 和 Responses 请求默认省略输出上限。如需指定预算，传入 `max_tokens`，客户端会映射到对应的协议字段。原生 Anthropic Messages 必须指定输出上限，未传时使用模型配置的 `max_output_tokens`。自定义模型缺少此配置时，请显式传入 `max_tokens`。

升级时请移除显式传入的 `context_length_control="latest"`，该选项现在会触发 `ValueError`。旧参数 `skip_cutoff` 仍可传入，已不影响请求。

## 工具函数

```python
from vv_llm.chat_clients import (
    format_messages,
    get_token_counts,
    get_message_token_counts,
)
```

| 函数 | 说明 |
|---|---|
| `format_messages` | 多模态/工具消息格式标准化 |
| `get_token_counts` | 文本 token 统计 |
| `get_message_token_counts` | 估算消息、工具和图片的 token 数 |

本地计数需安装 `vv-llm[tokenizers]`。使用已配置的 Token Server 或提供商计数接口时无需安装本地分词器。计数请求失败会抛出异常。实际用量以响应中的 `usage` 为准。

## 可选依赖

```bash
pip install 'vv-llm[redis]'      # Redis 限流后端
pip install 'vv-llm[diskcache]'  # DiskCache 限流后端
pip install 'vv-llm[tokenizers]' # 本地分词计数
pip install 'vv-llm[server]'     # FastAPI 计数服务，包含本地分词器
pip install 'vv-llm[vertex]'     # Google Vertex AI
pip install 'vv-llm[bedrock]'    # AWS Bedrock
```

## 目录结构

```
src/vv_llm/
  _contract/      # 版本化 schema、fixture、catalog 与 consumer lock
  chat_clients/    # 各后端 client + 工厂
  embedding_clients/  # embedding client + 工厂
  rerank_clients/     # rerank client + 工厂
  retrieval_clients/  # retrieval 共享底层能力
  settings/        # 配置管理
  types/           # 类型定义与枚举
  utilities/       # 限流、重试、多媒体处理、token 统计
  server/          # 可选的 token 统计服务

tests/unit/        # 单元测试
tests/live/        # 在线连通测试（需要真实 API key）
```

## 用户、维护者与发布流程

### 用户

安装包后通过公开 `Settings` API 配置 endpoint。contract artifact 从已安装包
内资源读取，运行时不要求额外源码来源。

### 维护者

```bash
pdm install -d          # 安装开发依赖
pdm run contract-check  # 只校验包内 vendored contract lock
pdm run contract-sync --source PATH  # 从显式 source tree 同步
# 或：VV_LLM_CONTRACT_SOURCE=PATH pdm run contract-sync
# 比较显式 source 与包内 vendor：
python scripts/sync_contract.py --check --source PATH
pdm run lint            # Ruff 检查
pdm run format-check    # Ruff 格式检查
pdm run type-check      # Ty 类型检查
pdm run test            # 单元测试
```

如需有意执行在线 smoke，可通过现有 `tests/dev_settings.py` 机制提供私有配置，
并显式 opt-in：

```bash
VV_LLM_RUN_LIVE_TESTS=1 python tests/live/run_live_tests.py test_deepseek_contract_smoke.py
```

smoke 只输出 provider/model、响应形状、usage 计数和退出状态，不输出凭据或响应正文。

#### 推理强度在线检查

显式选择私有配置进行推理参数在线烟测：

```bash
python tests/live/reasoning_effort_smoke.py --settings /secure/path/llm_settings.json \
  --backend deepseek --aliases --invalid-probe --limit 18
```

按有凭据的模型/协议路由逐档调用，默认最多 80 个请求。`--aliases` 包含兼容输入，`--invalid-probe` 探测非法值，`--model backend:model` 筛选模型，`--report` 保存脱敏结果。`--include-catalog` 才会包含本地未列出、通过默认端点绑定的目录模型。返回成功只能证明请求被接受；SDK timeout 不代表整个流程的墙钟时限。

[已记录的在线结果](tests/live/reasoning-effort-report.md) 区分接受、拒绝、未验证和网络/配置失败。

### 发布者

```bash
pdm build
python scripts/smoke_wheel.py
```

发布 CI 会执行 contract-check、单元测试、lint、构建和隔离 wheel smoke 后才
发布。在线 API 检查不属于发布 CI。

## 许可证

MIT


### Gemini 生成参数

Gemini 3 及后续模型的请求会省略 `temperature`、`top_p`、`top_k` 和旧的
`thinking_budget`，包括驼峰拼写与嵌套 provider 参数。只设置 budget 时使用模型默认值，
不会猜测数值到档位的映射。需要指定思考强度时使用 `reasoning_effort` 或
Google 的 `thinking_config.thinking_level`，不要同时设置两者。3.7 Flash 和 3.8 Flash
支持 low/medium/high，不支持 minimal；Gemini 2.5 保留原有预算与采样行为。

## Decisions

Decision 客户端与聊天、嵌入和重排客户端并列，使用独立的
`decision_backends` 配置，并复用端点设置。共享目录声明 `gpt-6-luna`
支持 predicate、choice 和 score 三种问题。

```python
from vv_llm import create_decision_client, DecisionRequest, PredicateQuestion
from vv_llm.settings import settings

settings.load({
    "endpoints": [{"id": "openai", "api_base": "https://api.openai.com/v1", "api_key": "YOUR_KEY"}],
    "decision_backends": {"openai": {"default_endpoint": "openai"}},
})
with create_decision_client(model="gpt-6-luna") as client:
    result = client.create(DecisionRequest(
        input="The screen arrived broken.",
        questions=[PredicateQuestion(name="damaged", instructions="Does the customer report damage?")],
    ))
```

`create_async_decision_client` 使用相同的请求和响应类型。choice 通过
`choices` 提供选项，score 通过 `rubric` 提供评分标准，返回
`score`、`confidence` 和 `probabilities`。客户端保留概率、拒答和
token 用量，由调用方选择阈值。图片仅支持内联 base64；未知或不支持的能力
会在发送请求前报错。`from_contract`/`to_contract` 支持跨语言 JSON。
适配器复用 OpenAI SDK 的 POST 方法，无需升级 SDK 或增加依赖。

真实测试需要显式指定本地配置并开启网络测试：

```powershell
$env:VV_LLM_RUN_LIVE_TESTS = "1"
$env:VV_LLM_SETTINGS_JSON = "C:\secure\llm-settings.json"
python tests/live/test_decisions.py
```

测试同时执行同步和异步调用，只输出结构、用量及错误类型。
