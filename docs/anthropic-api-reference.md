# Anthropic API 参考（Messages API）

> **来源**：Anthropic 官方文档站（<https://platform.claude.com/docs/en/api/messages>），
> 经全量文档 markdown `https://platform.claude.com/llms-full.txt`（约 48 MB）抓取，
> 抓取日期 **2026-11-04**。
>
> **⚠️ 上游变更**：上一版引用的 Stainless OpenAPI 规范桶
> `storage.googleapis.com/stainless-sdk-openapi-specs` **已下线**（`NoSuchBucket`），
> 原始 spec 无法再刷新。历史快照保留在 `docs/anthropic-api-spec.json`
> （2026-08-09 抓取，OpenAPI 3.1.0，943 schemas / 89 paths），
> **仅作历史对照，不代表当前 API**。
>
> 官方交互式参考：<https://platform.claude.com/docs/en/api/messages>

## 目录
- [请求 `POST /v1/messages`（稳定版）](#请求-post-v1messages稳定版)
- [请求 `POST /v1/beta/messages`（beta）](#请求-post-v1betamessagesbeta)
- [与 2026-08-09 快照的差异](#与-2026-08-09-快照的差异)
- [回退（fallbacks）语义](#回退fallbacks语义)
- [错误与限速](#错误与限速)
- [历史快照](#历史快照)

---

## 请求 `POST /v1/messages`（稳定版）

当前稳定版共 **17** 个顶层参数（抓取自官方文档页 `api/messages/create`）：

| 字段 | 类型 | 描述 |
|---|---|---|
| `max_tokens` | number | The maximum number of tokens to generate before stopping. |
| `messages` | array of MessageParam | Input messages. |
| `model` | Model | The model that will complete your prompt. |
| `cache_control` | optional CacheControlEphemeral or null | Top-level cache control automatically applies a cache_control marker to the last cacheable block in the request. |
| `container` | optional MessageCreateParamsContainer or null | Container identifier for reuse across requests. |
| `diagnostics` | optional DiagnosticsParam or null | Request-level diagnostics. |
| `inference_geo` | optional string or null | Specifies the geographic region for inference processing. |
| `metadata` | optional Metadata | An object describing metadata about the request. |
| `output_config` | optional OutputConfig | Configuration options for the model's output, such as the output format. |
| `service_tier` | optional `"auto"` or `"standard_only"` | Determines whether to use priority capacity (if available) or standard capacity for this request. |
| `speed` | optional `"standard"` or `"fast"` or null | The inference speed mode for this request. |
| `stop_sequences` | optional array of string | Custom text sequences that will cause the model to stop generating. |
| `stream` | optional boolean | Whether to incrementally stream the response using server-sent events. |
| `system` | optional string or array of TextBlockParam | System prompt. |
| `thinking` | optional ThinkingConfigParam | Configuration for Claude's thinking. |
| `tool_choice` | optional ToolChoice | How the model should use the provided tools. |
| `tools` | optional array of ToolUnion | Definitions of tools that the model may use. |

返回：`Message object`，流式时为 `RawMessageStreamEvent`（`RawMessageStartEvent` / `RawMessageDeltaEvent` / `RawMessageStopEvent`）。

## 请求 `POST /v1/beta/messages`（beta）

beta 版共 **24** 个顶层参数（抓取自官方文档页 `api/beta/messages/create`）：

| 字段 | 类型 | 描述 |
|---|---|---|
| `max_tokens` | number | The maximum number of tokens to generate before stopping. |
| `messages` | array of BetaMessageParam | Input messages. |
| `model` | Model | The model that will complete your prompt. |
| `cache_control` | optional BetaCacheControlEphemeral or null | Top-level cache control automatically applies a cache_control marker to the last cacheable block in the request. |
| `compaction` | optional BetaCompactionConfig or null | Compaction configuration. |
| `container` | optional BetaContainerParams or string or null | Container identifier for reuse across requests. |
| `context_management` | optional BetaContextManagementConfig or null | Context management configuration. |
| `diagnostics` | optional DiagnosticsParam or null | Request-level diagnostics. |
| `fallback_credit_token` | optional string or BetaFallbackCreditTokenParam or null | The `fallback_credit_token` from a prior refusal's `stop_details`. |
| `fallbacks` | optional BetaFallbacksParam or null | Opt-in server-side retry on one or more substitute models **when the requested model declines for policy reasons**. |
| `inference_geo` | optional string or null | Specifies the geographic region for inference processing. |
| `mcp_servers` | optional array of BetaRequestMCPServerURLDefinition | MCP servers to be utilized in this request（maxItems: 20）。 |
| `metadata` | optional BetaMetadata | An object describing metadata about the request. |
| `output_config` | optional BetaOutputConfig | Configuration options for the model's output, such as the output format. |
| `service_tier` | optional `"auto"` or `"standard_only"` | Determines whether to use priority capacity (if available) or standard capacity for this request. |
| `speed` | optional `"standard"` or `"fast"` or null | The inference speed mode for this request. |
| `stop_sequences` | optional array of string | Custom text sequences that will cause the model to stop generating. |
| `stream` | optional boolean | Whether to incrementally stream the response using server-sent events. |
| `system` | optional string or array of BetaTextBlockParam | System prompt. |
| `thinking` | optional BetaThinkingConfigParam | Configuration for Claude's thinking. |
| `thread` | optional BetaMessageThreadParam or null | Server-held conversation state (a Thread). |
| `tool_choice` | optional BetaToolChoice | How the model should use the provided tools. |
| `tools` | optional array of BetaToolUnion | Definitions of tools that the model may use. |
| `output_format` | optional BetaJSONOutputFormat or null | **Deprecated** — use `output_config.format` instead. |

### 与 2026-08-09 快照的差异

| 变化 | 说明 |
|---|---|
| ✗ 稳定版不再列出 `temperature` / `top_k` / `top_p` | 2026-08-09 的 spec 里三者都在 `CreateMessageParams` 中；当前官方文档页（**稳定版与 beta 版都没有**）已不再列出。以官方文档为准。 |
| ✗ `service_tier` 取值变化 | 旧 spec 为自由 string；现文档为枚举 `"auto"` / `"standard_only"`。 |
| ✓ 新增 `diagnostics` | 请求级诊断（stable + beta 都有）。 |
| ✓ 新增 `speed` | 推理速度模式 `"standard"` / `"fast"`（stable + beta 都有）；fast mode 有独立的 rate limit。 |
| ✓ beta 新增 `compaction` / `thread` / `mcp_servers` | 上下文压缩、服务端会话状态、MCP 服务器。 |
| ✓ beta 新增 `fallbacks` / `fallback_credit_token` | server-side fallback 与其缓存计费补偿（见下节）。 |
| ⚠️ beta `output_format` 已废弃 | 改用 `output_config.format`。 |

## 回退（fallbacks）语义

**结论：Anthropic 原生的 fallback 只处理「策略拒答」，不处理限速（429）/宕机。**

官方原文（beta `fallbacks` 字段描述）：

> Opt-in server-side retry on one or more substitute models **when the requested model declines for policy reasons**. Tried in order: if the first entry also declines, the second is tried, and so on.

要点：

- 触发条件是**模型因安全分类器拒答**（classifier refusal），**不是** 429/限速/宕机。
- 需要 beta header `server-side-fallback-2026-07-01`（`fallback-credit-2026-07-01` 是其子集，也单独授权 `fallback_credit_token`）。
- 每条 fallback 只能覆盖 `model` / `max_tokens` / `thinking` / `output_config` / `speed`；最多 3 条。
- 官方另有 **client-side fallback**（SDK middleware 自行在 fallback 模型上重试）和 **fallback credit**
  （拒答后换模型重试时，按新模型的上下文从头计费，避免重复付 prompt-cache 写入费用——
  需要在重试体里带 `fallback_credit_token`）。
- 官方文档明确列出的错误分类里，**限速属于“客户端自行重试”类**，与 fallback 机制无关。

> **对 llmproxy 的意义**：Anthropic 官方**没有**“被限速时自动换模型/换后端”的能力，
> 所以 llmproxy 的 provider 级 fallback 链（`src/router.rs`）不可替代，
> 也不能指望把 Anthropic 的 `fallbacks` 透传上去来解决 429。

## 错误与限速

- 429 响应带 **`retry-after`** 头（秒数），官方反复强调 “honor `retry-after`”；
  缺头时官方建议指数退避（1 秒起，倍增到 60 秒）。
- 同时带 `anthropic-ratelimit-requests-limit` / `-remaining` / `-reset` 头；
  `retry-after` 可能比 `-reset` 多一点安全余量。
- fast mode 有**独立的 rate limit**，超出时返回 429 且 `retry-after` 指示容量恢复时间；
  官方 SDK 默认自动重试 2 次，每次按 `retry-after` 等待。

> **对 llmproxy 的意义**：`retry-after` 是**厂商中立**的信号——Anthropic、OpenAI、OpenRouter 都在 429 上返回它。
> llmproxy 当前丢弃了上游响应头（`ProxyError::Upstream` 只保留 `status`/`body`，`src/error.rs:54`），
> 429/402 的冷却 TTL 一律取配置值 `cooldown_seconds`（`src/router.rs:566-575`）。
> 应当采集并优先采用 `retry-after`。

## 历史快照

`docs/anthropic-api-spec.json`（2026-08-09，OpenAPI 3.1.0，943 schemas / 89 paths）。
其 `BetaCreateMessageParams.fallbacks` 的描述与今天的官方文档**语义一致**：

> Opt-in server-side retry on one or more substitute models when the requested model declines for policy reasons.

该文件里的 `fallbacks` 上限为 `maxItems: 3`，与今天的 beta 文档一致。
其余字段请以本文档（2026-11-04 抓取）为准。
