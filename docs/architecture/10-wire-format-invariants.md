# 10. Wire-format invariants

Part of the [architecture index](../architecture.md).


### Unmodelled content blocks round-trip verbatim

`ContentBlock` and `ResponseBlock` carry the raw JSON in `Unknown(Value)`; a
private serde mirror (`ContentBlockWire`/`ResponseBlockWire`) keeps the modelled
variants' exact field attributes, and deserialisation/serialisation convert
through it.

This is load-bearing for the Anthropic passthrough, which rebuilds the request
with `serde_json::to_value`: a unit `#[serde(other)]` placeholder rewrote an
unmodelled block (e.g. `mcp_tool_use`) as `{"type":"unknown"}` on the way out,
so "body verbatim" did not hold for those blocks.

### Chat dialect tool-call invariants

For a *completed* turn (finish_reason `stop`, `tool_calls`, or absent), the
presence of tool calls forces `stop_reason: tool_use` in both the non-streaming
and streaming Chat→Messages translators — Claude Code ignores a `tool_use` block
whose turn ends with `end_turn` (the same stop-reason rule the Responses
translator already applies).

A truncated (`length` → `max_tokens`) or filtered (`content_filter` → `refusal`)
turn keeps its reason: the tool call is partial, and forcing `tool_use` would
execute it with the arguments that happened to arrive (often `{}`).

`tool_result` content the target protocol cannot express is never dropped
silently:

- the Responses converter maps images/documents to `input_image`/`input_file`
  parts inside `function_call_output.output` (text-only results keep the
  plain-string shape) and turns any unrepresentable part into an explicit
  `input_text` placeholder
- Chat's `role: tool` string cannot carry them, so it inserts a placeholder and
  logs a WARN; a user-turn `Document` block (user content, not an
  assistant-only block) is treated the same way
