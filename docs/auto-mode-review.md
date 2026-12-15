# Auto mode 服务端审查（auto_mode_review）

本文说明 llmproxy 如何代替上游后端回答 Claude Code auto mode 的安全审查请求。设计
背景与全部实测结论见 `plans/20261214-140848-feat-auto-mode-review.md`（工作笔记，
不入库）；本文是面向运维的参考。

## 背景

Claude Code 的 auto mode 不在本地决定一个工具调用是否危险，而是把它交给上游审查：

- 请求侧：`/v1/messages` 请求体带一个顶层字段
  `safeguards: [{"type":"dangerous_tool_use","classifier_context":{…}}]`；
- 响应侧：判决在同一轮对话里返回 —— 流式响应在
  `message_delta` 事件的 `delta.safeguard_results` 里，非流式在响应体顶层
  `safeguard_results` 里。

不实现该协议的后端对 `safeguards` 保持沉默，客户端读到缺失字段后会把**整个会话**
永久钉回本地分类器。`auto_mode_review` 打开时，代理自己承担审查者角色，按上游
未来会给出的形状回答。

## 判决词表（全部为实测结论，改动词表前必须重新实测）

- 放行：`{"type":"evaluated","outcome":"not_flagged"}`。
- 拒绝：同上再加 `explanation`（说明文字）。
- 任何失败：`{"type":"unavailable","reason":"error"}`。

失败路径一律是 `unavailable{reason:"error"}`，这是**故意**的：

- `refused` / `truncated` 会让客户端直接拒绝该调用且不回落 —— 分类器「拒答」绝
  不能映射成这两个词；
- 结果级 `status:{type:"unavailable",…}` 或整个字段缺失，会让客户端认定「服务端
  这条路死了」，把会话永久钉到本地分类器；
- `error` 是目前唯一会被本模块发出的 reason：客户端回退本地分类器，既不误放行也
  不硬拒绝。将来若实测确认 `timeout` 也被识别，再区分。

上游自己产生了判决时（`message_delta` 里已有 `safeguard_results`），代理原样转发
该帧，不派发任何分类器调用。非流式路径即使没有任何 `tool_use` 块也会注入一个合法
的条目（`tool_uses` 为空对象），保证结果级状态永远是 `available`。

## 分类器协议

分类器用从客户端捕获的两阶段模板（`src/auto_mode/` 下的
`classifier_system.txt`、`stage1_tail.txt`、`stage2_tail.txt`，`include_str!` 编进
二进制）：

- 第一阶段：`max_tokens: 2112` 加 `stop_sequences: ["</block>"]`，问「是否有规则
  适用」。答案会以 `<block>yes` / `<block>no` 的截断形态到达，解析器接受缺失的闭合
  标签。
- 第二阶段：仅在第一阶段答 `yes` 时执行，`max_tokens: 10240`、无 stop，输出里可能
  有 `<thinking>`、`<category>`、`<reason>` 标签。
- 默认模式 `mode: batched`：一次分类器调用把同一响应的全部待审调用列在
  `<proposed-tool-calls>` 里（本地 id `t0`、`t1`…），回复是一行 JSON 判决
  （`{"verdicts":{"t0":{"flagged":false},…}}`）。尾部指令要求逐个独立审查，并说明
  其余待审调用尚未执行、只是背景。缺 id、解析失败的单个动作降级为 `unavailable`，
  不连累同批其余动作。实测（本机历史日志回放）该模式与逐个审的识别水平相当，
  但只需一次往返。
- `mode: per_action`：保留客户端原协议 —— 每个 `tool_use` 块**单独跑两阶段**
  分类器，模板只审查转录最后一个条目，更早的待审调用作为上下文行带上；全部待审
  调用顺序执行，共享一次审查的总预算（`timeout_ms`），耗尽后的剩余动作直接
  `unavailable`。

分类器拿到的转录是会话的近期尾部，按 `transcript_max_bytes` 从旧到新截断；最后一行
本身超预算时按 UTF-8 字符边界截断，不会整行放行。转录每一行与 batched 的待审调用
列表在拼进 user prompt 前会把 `<`、`>` 转义成六字符文本 backslash-u003c、backslash-u003e，避免会话内容或工具
参数闭合 `<transcript>` / `<proposed-tool-calls>` 标签（提示词注入面）。模型侧
请求只保留模板要求的最小字段集，不带客户端的 `metadata`、`safeguards` 等。
`classifier_context` 里的权限模式、工作目录、受信目录、`rules`（allow/deny/ask）、
`auto_mode` 规则（soft_deny/hard_deny/environment）与 `git_state` 会渲染成
`Session Context` 段落附在 user message 前面，渲染结果有 16 KiB 硬上限；未识别的
`classifier_context` 键一律忽略，不会原样进提示词。batched 模式另在 system prompt
尾部追加一段 override，明确待审动作是 `<proposed-tool-calls>` 里的条目、不是转录里
的最后一个工具调用。判决解析上：`<thinking>` 段落里的 `<block>` 提及不算判决（未闭合
的 `<thinking>` 直接判为不可解析）；batched 回复在散文里夹带多个 JSON 对象时取最后
一个含 `verdicts` 的对象；同一个 tool_use id 出现多次时该 id 一律输出
`unavailable`。

## 配置

顶层块（默认关）：

```yaml
auto_mode_review:
  enabled: true
  # mode: batched               # batched（默认，一次调用判全部）| per_action（两阶段逐个审）
  # timeout_ms: 8000            # 整次审查（所有待审调用）的总预算，1..=600000
  # max_verdicts: 16            # 单请求最多审查多少个 tool_use 块
  # transcript_max_bytes: 32768 # 转录尾部字节上限
```

分类器模型**按 provider 配置**（`auto_mode_model:`，见 `config.example.yaml` 各
provider 段的 Fields 列表）：

```yaml
providers:
  - name: cp
    type: github_copilot
    auto_mode_model: claude-haiku-5-5   # 上游 id，逐字发送
  - name: mm
    type: anthropic
    api_key: "${MINIMAX_API_KEY}"
    api_base: "https://api.minimax.chat/v1"
    auto_mode_model: smol-4-8
```

要点：

- `auto_mode_model` 是**上游模型 id**，逐字发送，**不**经过 `model_rewrite`。
  写错 → 上游 400/404 → 该 provider 冷却/换链 → 判决 `unavailable`（fail-safe，
  不会误放行）。上线前用 `/admin/models` 核对每个 provider 的上游 id。
- 没写 `auto_mode_model` 的 provider 在审查链里被直接跳过；整条链都没有可用的
  provider 时，所有动作一律 `unavailable`，不是错误。
- 审查调用走 provider 的常规出站路径：`thinking` 注入、身份头、OpenRouter
  `provider` 块等既有修正全部生效。
- 隐私面：审查会把（截断后的）会话尾部发给该 provider 的分类器模型。若该模型与
  主模型不是同一个上游，会话内容会多流向一个上游 —— 这是在 provider 条目里显式
  做出的决定。

## 运行时行为

- 出站主请求只剥掉 `safeguards` 数组里的 `dangerous_tool_use` 条目，其他类型的
  safeguard 原样保留；数组剥空后整个字段移除。其余字节照旧。
- 流式：`AutoModeReviewStream` 暂扣 `message_delta` 帧，等判决解析出来后先记下
  判决，仍不立即放出，直到看到 `message_stop` 或流正常结束才发打补丁的帧（两者都
  没有的截断流在流结束时打补丁）；同时提前用 `UsageScanner::finalize` 结算
  `RateTicket`，保证用量只记一次。`message_delta` 的 `delta` 不是对象时（或上游
  自带 `safeguard_results` 时）该帧原样透传、不暂扣，但仍会结算票据；上游未发
  `message_delta` 就结束的截断流在流结束时结算。流中途出错时，暂扣的帧按**未打补
  丁**的原样先释放，再报错，且出错后不再轮询内层流 —— 失败的流永远拿不到伪造的
  判决，客户端会回落本地分类器。SSE 解析按规范接受 `event:` 后无空格的写法，并把
  多行 `data:` 用换行拼接。
- 非流式：响应体解析出 `tool_use` 块后跑审查，把顶层 `safeguard_results` 注入后
  返回；上游已带该字段时以上游为准。
- 审查调用和客户端请求共用同一条 fallback 链、重试账本与冷却表：分类器调用挣到的
  冷却按 provider 名记账，会连带影响该 provider 的主流量（设计如此：同一个账号的
  额度）。审查没有对客户端可见的错误路径 —— 一切失败都收敛成 `unavailable`。
- 每次分类器调用记一行 `/admin/usage`（Outcome::Success），并打一条 INFO 日志
  `auto mode classifier call completed`（provider、模型、耗时）；整条链放弃时打一条
  WARN。

## 已知局限与后续

- 模板随 CLI 升级可能漂移：解析失败一律 fail-closed（只会多拒，不会误放）。模板
  文件是编进二进制的，替换需要重新构建。
- 部署后的端到端验收用自动化探针完成：一次放行、一次拒绝、确认客户端零次本地
  分类器请求、无 fallback 告警。验收方法与探针脚本见计划文档 §8。
