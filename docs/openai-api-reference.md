# OpenAI API 参考（Chat Completions + Responses）

> **来源**：OpenAI 官方 OpenAPI 规范 `openai/openai-openapi`（`openapi.json`，OpenAPI 3.1.0，
> `info.version` = **2.3.0**，2240 schemas / 245 paths），
> 抓取自该仓库最新 commit（`9543835`，2026-11-04），
> 抓取日期 **2026-11-04**。
> 原始规范已存：`docs/openai-api-spec.json`。
> 官方交互式参考：<https://platform.openai.com/docs/api-reference/chat/create>、<https://platform.openai.com/docs/api-reference/responses/create>

## 目录
- [Chat Completions API](#chat-completions-api)
  - 请求 `CreateChatCompletionRequest`（allOf 展开）
  - 响应 `CreateChatCompletionResponse`
  - 流式 `CreateChatCompletionStreamResponse` / `ChatCompletionStreamOptions`
- [Responses API](#responses-api)
  - 请求 `CreateResponse`（allOf 展开）
  - 响应 `Response`（allOf 展开）+ `ResponseUsage`
  - 流式事件 `ResponseStreamEvent`
- [与 llmproxy 相关的关键结论](#与-llmproxy-相关的关键结论)
- [与 2026-08-09 快照的差异](#与-2026-08-09-快照的差异)

---

## Chat Completions API

### `CreateChatCompletionRequest` 请求（allOf = CreateModelResponseProperties + 内联）

当前共 **37** 个参数；必填：`model`、`messages`。

| 字段 | 类型 | 必选 | 描述 |
|---|---|---|---|
| `metadata` | Metadata | — |  |
| `top_logprobs` | ['integer', 'null'] | — | An integer between 0 and 20 specifying the maximum number of most likely |
| `temperature` | number | — |  |
| `top_p` | number | — |  |
| `user` | ['string', 'null'] | — | This field is being replaced by `safety_identifier` and `prompt_cache_key`. Use `prompt_cache_key` instead to maintain c |
| `safety_identifier` | string | — |  |
| `prompt_cache_key` | string | — |  |
| `prompt_cache_retention` | string | — |  |
| `prompt_cache_options` | PromptCacheOptionsParam | — |  |
| `messages` | array<ChatCompletionRequestMessage> | ✅ | A list of messages comprising the conversation so far. Depending on the |
| `model` | ModelIdsShared | ✅ | Model ID used to generate the response, like `gpt-6-astra` or `o3`. OpenAI |
| `service_tier` | ServiceTier | — |  |
| `modalities` | ResponseModalities | — |  |
| `verbosity` | Verbosity | — |  |
| `reasoning_effort` | ReasoningEffort | — |  |
| `max_completion_tokens` | ['integer', 'null'] | — | An upper bound for the number of tokens that can be generated for a completion, including visible output tokens and [rea |
| `frequency_penalty` | ['number', 'null'] | — | Number between -2.0 and 2.0. Positive values penalize new tokens based on |
| `presence_penalty` | ['number', 'null'] | — | Number between -2.0 and 2.0. Positive values penalize new tokens based on |
| `web_search_options` | object | — | This tool searches the web for relevant results to use in a response. |
| `response_format` | ? | — | An object specifying the format that the model must output. |
| `audio` | ['object', 'null'] | — | Parameters for audio output. Required when audio output is requested with |
| `store` | ['boolean', 'null'] | — | Whether or not to store the output of this chat completion request for |
| `moderation` | ModerationParam | — |  |
| `stream` | ['boolean', 'null'] | — | If set to true, the model response data will be streamed to the client |
| `stop` | StopConfiguration | — |  |
| `logit_bias` | ['object', 'null'] | — | Modify the likelihood of specified tokens appearing in the completion. |
| `logprobs` | ['boolean', 'null'] | — | Whether to return log probabilities of the output tokens or not. If true, |
| `max_tokens` | ['integer', 'null'] | — | The maximum number of [tokens](https://platform.openai.com/tokenizer) that can be generated in the |
| `n` | ['integer', 'null'] | — | How many chat completion choices to generate for each input message. Note that you will be charged based on the number o |
| `prediction` | PredictionContent | — | Configuration for a [Predicted Output](https://developers.openai.com/api/docs/guides/predicted-outputs), |
| `seed` | ['integer', 'null'] | — | This feature is in Beta. |
| `stream_options` | ChatCompletionStreamOptions | — |  |
| `tools` | array<?> | — | A list of tools the model may call. You can provide either |
| `tool_choice` | ChatCompletionToolChoiceOption | — |  |
| `parallel_tool_calls` | ParallelToolCalls | — |  |
| `function_call` | ? | — | Deprecated in favor of `tool_choice`. |
| `functions` | array<ChatCompletionFunctions> | — | Deprecated in favor of `tools`. |

### `CreateChatCompletionResponse` 响应

见 `docs/openai-api-spec.json` → `components/schemas/CreateChatCompletionResponse`。
`usage` 字段为 `CompletionUsage`（`prompt_tokens` / `completion_tokens` / `total_tokens`，
含 `prompt_tokens_details.cached_tokens` 与 `completion_tokens_details.reasoning_tokens`）。

### `CreateChatCompletionStreamResponse` 流式 chunk

见 `components/schemas/CreateChatCompletionStreamResponse`（`choices[].delta` +
`choices[].finish_reason`）；`stream_options.include_usage` 为 true 时最后一个 chunk 带 `usage`。

### `ChatCompletionStreamOptions` stream_options

| 字段 | 类型 | 描述 |
|---|---|---|
| `include_usage` | boolean | 是否在流末尾附带 usage 统计。 |

---

## Responses API

### `CreateResponse` 请求（allOf = CreateModelResponseProperties + ResponseProperties + 内联）

当前共 **33** 个参数。

| 字段 | 类型 | 必选 | 描述 |
|---|---|---|---|
| `metadata` | Metadata | — |  |
| `top_logprobs` | integer | — | An integer between 0 and 20 specifying the maximum number of most likely |
| `temperature` | number | — |  |
| `top_p` | number | — |  |
| `user` | ['string', 'null'] | — | This field is being replaced by `safety_identifier` and `prompt_cache_key`. Use `prompt_cache_key` instead to maintain c |
| `safety_identifier` | string | — |  |
| `prompt_cache_key` | string | — |  |
| `prompt_cache_retention` | string | — |  |
| `previous_response_id` | string | — |  |
| `model` | ModelIdsResponses | — | Model ID used to generate the response, like `gpt-6-astra`. OpenAI |
| `background` | boolean | — |  |
| `max_tool_calls` | integer | — |  |
| `text` | ResponseTextParam | — |  |
| `tools` | ToolsArray | — |  |
| `tool_choice` | ToolChoiceParam | — |  |
| `prompt` | Prompt | — |  |
| `access_programs` | AccessProgramsParam | — |  |
| `image` | ImageOptionsParam | — |  |
| `prompt_cache_options` | ResponsePromptCacheOptionsParam | — |  |
| `service_tier` | ServiceTierResponses | — |  |
| `truncation` | string | — |  |
| `reasoning` | Reasoning | — |  |
| `input` | InputParam | — |  |
| `include` | array | — |  |
| `parallel_tool_calls` | boolean | — |  |
| `store` | boolean | — |  |
| `instructions` | string | — |  |
| `moderation` | ModerationParam | — |  |
| `stream` | boolean | — |  |
| `stream_options` | ResponseStreamOptions | — |  |
| `conversation` | ConversationParam | — |  |
| `context_management` | array | — |  |
| `max_output_tokens` | integer | — |  |

### `Response` 响应对象

见 `components/schemas/Response`（allOf = `ResponseProperties` + 内联）；
`output` 为 `OutputItem` 数组，`usage` 为 `ResponseUsage`
（`input_tokens` / `output_tokens` / `total_tokens`，含
`input_tokens_details.cached_tokens` 与 `output_tokens_details.reasoning_tokens`）。

### `ResponseStreamEvent` 流式事件

见 `components/schemas/ResponseStreamEvent`（anyOf 变体集合）；
推理相关事件包括 `ResponseReasoningTextDeltaEvent` / `ResponseReasoningTextDoneEvent` /
`ResponseReasoningSummaryTextDeltaEvent` / `ResponseReasoningSummaryTextDoneEvent`。

---

## 与 llmproxy 相关的关键结论

以本次抓取的**最新**官方规范为准：

| 能力 | Chat Completions | Responses | 备注 |
|---|---|---|---|
| `models` 数组（模型级回退） | ✗ | ✗ | OpenAI **没有** OpenRouter 那种模型级回退数组。 |
| `fallbacks` 数组（模型级回退） | ✗ | ✗ | 同上。OpenAI 只在**服务端**处理回退，客户端侧无此参数。 |
| `provider` 路由偏好对象 | ✗ | ✗ | OpenAI 没有 provider 选择层；未知顶层参数会 400。 |
| 429 的 `retry-after` | ✓（规范中多处声明） | ✓ | 官方文档要求 “wait the seconds in `retry-after`, then retry”。 |

因此：**OpenRouter 的 `models` / `provider` / `fallbacks` 是 OpenRouter 独有**，
不能原样透传给 Anthropic / OpenAI；但 `retry-after` 是**厂商中立**的，
应在 llmproxy 核心层统一采集与使用。

## 与 2026-08-09 快照的差异

| 变化 | 说明 |
|---|---|
| ✅ Responses 新增 `access_programs` | 请求级访问计划参数。 |
| ✅ Responses 新增 `image` | 请求级图像参数（供 context compression 使用）。 |
| ➖ Chat Completions 参数**无变化** | 37 个参数，与 2026-08-09 快照完全一致（新增/删除均为空）。 |
| 📌 抓取源从 `openapi.yaml` 改为 `openapi.json` | 同一仓库同一 commit 的两种格式；仓库仍在活跃更新（最新 commit 2026-11-04）。 |
