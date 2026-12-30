//! Role-specific classification of Anthropic content blocks.

use serde_json::Value;

use crate::anthropic::{ContentBlock, ImageSource, ToolResultContent};

/// A user-role block reduced to the fields request converters consume.
pub(crate) enum UserBlock<'a> {
    Text(&'a str),
    Image(&'a ImageSource),
    Document {
        source: &'a Value,
        title: Option<&'a str>,
    },
    ToolResult {
        tool_use_id: &'a str,
        content: &'a ToolResultContent,
    },
    /// Not representable in this conversion direction, or intentionally
    /// omitted (including unknown future blocks).
    Omitted,
}

/// An assistant-role block reduced to the fields request converters consume.
pub(crate) enum AssistantBlock<'a> {
    Text(&'a str),
    Thinking(&'a str),
    ToolUse {
        id: &'a str,
        name: &'a str,
        input: &'a Value,
    },
    /// Not representable in this conversion direction, or intentionally
    /// omitted (including unknown future blocks).
    Omitted,
}

pub(crate) fn classify_user_block(block: &ContentBlock) -> UserBlock<'_> {
    match block {
        ContentBlock::Text { text, .. } => UserBlock::Text(text),
        ContentBlock::Image { source, .. } => UserBlock::Image(source),
        ContentBlock::Document { source, title, .. } => UserBlock::Document {
            source,
            title: title.as_deref(),
        },
        ContentBlock::ToolResult {
            tool_use_id,
            content,
            ..
        } => UserBlock::ToolResult {
            tool_use_id,
            content,
        },
        ContentBlock::SearchResult { .. }
        | ContentBlock::Thinking { .. }
        | ContentBlock::RedactedThinking { .. }
        | ContentBlock::ToolUse { .. }
        | ContentBlock::ServerToolUse { .. }
        | ContentBlock::WebSearchToolResult { .. }
        | ContentBlock::WebFetchToolResult { .. }
        | ContentBlock::CodeExecutionToolResult { .. }
        | ContentBlock::BashCodeExecutionToolResult { .. }
        | ContentBlock::TextEditorCodeExecutionToolResult { .. }
        | ContentBlock::ToolSearchToolResult { .. }
        | ContentBlock::ContainerUpload { .. }
        | ContentBlock::MidConversationSystem { .. }
        | ContentBlock::Unknown(_) => UserBlock::Omitted,
    }
}

pub(crate) fn classify_assistant_block(block: &ContentBlock) -> AssistantBlock<'_> {
    match block {
        ContentBlock::Text { text, .. } => AssistantBlock::Text(text),
        ContentBlock::Thinking { thinking, .. } => AssistantBlock::Thinking(thinking),
        ContentBlock::ToolUse {
            id, name, input, ..
        } => AssistantBlock::ToolUse { id, name, input },
        ContentBlock::Image { .. }
        | ContentBlock::Document { .. }
        | ContentBlock::SearchResult { .. }
        | ContentBlock::RedactedThinking { .. }
        | ContentBlock::ToolResult { .. }
        | ContentBlock::ServerToolUse { .. }
        | ContentBlock::WebSearchToolResult { .. }
        | ContentBlock::WebFetchToolResult { .. }
        | ContentBlock::CodeExecutionToolResult { .. }
        | ContentBlock::BashCodeExecutionToolResult { .. }
        | ContentBlock::TextEditorCodeExecutionToolResult { .. }
        | ContentBlock::ToolSearchToolResult { .. }
        | ContentBlock::ContainerUpload { .. }
        | ContentBlock::MidConversationSystem { .. }
        | ContentBlock::Unknown(_) => AssistantBlock::Omitted,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn image() -> ContentBlock {
        ContentBlock::Image {
            source: ImageSource {
                kind: "base64".into(),
                media_type: "image/png".into(),
                data: "AAAA".into(),
                url: None,
            },
            cache_control: None,
        }
    }

    fn search_result() -> ContentBlock {
        ContentBlock::WebSearchToolResult {
            tool_use_id: "sr1".into(),
            content: json!([]),
            cache_control: None,
        }
    }

    #[test]
    fn user_classifier_handles_text_image_document_tool_result() {
        match classify_user_block(&ContentBlock::Text {
            text: "hi".into(),
            cache_control: None,
            citations: None,
        }) {
            UserBlock::Text(text) => assert_eq!(text, "hi"),
            _ => panic!("expected text"),
        }
        match classify_user_block(&image()) {
            UserBlock::Image(source) => {
                assert_eq!(source.media_type, "image/png");
                assert_eq!(source.data, "AAAA");
            }
            _ => panic!("expected image"),
        }
        let doc = ContentBlock::Document {
            source: json!({"type": "base64", "media_type": "application/pdf", "data": "QQ=="}),
            cache_control: None,
            citations: None,
            context: Some("ignored".into()),
            title: Some("report".into()),
        };
        match classify_user_block(&doc) {
            UserBlock::Document { source, title } => {
                assert_eq!(source["media_type"], "application/pdf");
                assert_eq!(title, Some("report"));
            }
            _ => panic!("expected document"),
        }
        let no_title = ContentBlock::Document {
            source: json!({"type": "text", "media_type": "text/plain", "data": "x"}),
            cache_control: None,
            citations: None,
            context: None,
            title: None,
        };
        match classify_user_block(&no_title) {
            UserBlock::Document { title, .. } => assert_eq!(title, None),
            _ => panic!("expected document"),
        }
        let result = ContentBlock::ToolResult {
            tool_use_id: "t1".into(),
            content: ToolResultContent::Text("out".into()),
            cache_control: None,
            is_error: None,
        };
        match classify_user_block(&result) {
            UserBlock::ToolResult {
                tool_use_id,
                content,
            } => {
                assert_eq!(tool_use_id, "t1");
                assert!(matches!(content, ToolResultContent::Text(t) if t == "out"));
            }
            _ => panic!("expected tool result"),
        }
    }

    #[test]
    fn user_classifier_omits_assistant_and_structured_blocks() {
        let blocks = vec![
            ContentBlock::SearchResult {
                source: json!(null),
                cache_control: None,
                title: None,
                content: None,
            },
            ContentBlock::Thinking {
                thinking: "t".into(),
                signature: None,
            },
            ContentBlock::RedactedThinking { data: "r".into() },
            ContentBlock::ToolUse {
                id: "id".into(),
                name: "fn".into(),
                input: json!({}),
                cache_control: None,
                caller: None,
            },
            ContentBlock::ServerToolUse {
                id: "sid".into(),
                name: "web_search".into(),
                input: json!({}),
                cache_control: None,
                caller: None,
            },
            search_result(),
            ContentBlock::WebFetchToolResult {
                tool_use_id: "f".into(),
                content: json!([]),
                cache_control: None,
            },
            ContentBlock::CodeExecutionToolResult {
                tool_use_id: "c".into(),
                content: json!([]),
                cache_control: None,
            },
            ContentBlock::BashCodeExecutionToolResult {
                tool_use_id: "b".into(),
                content: json!([]),
                cache_control: None,
            },
            ContentBlock::TextEditorCodeExecutionToolResult {
                tool_use_id: "e".into(),
                content: json!([]),
                cache_control: None,
            },
            ContentBlock::ToolSearchToolResult {
                tool_use_id: "ts".into(),
                content: json!([]),
                cache_control: None,
            },
            ContentBlock::ContainerUpload {
                file_id: "file".into(),
                cache_control: None,
            },
            ContentBlock::MidConversationSystem {
                content: "sys".into(),
                cache_control: None,
            },
            ContentBlock::Unknown(json!({"type": "future"})),
        ];
        for block in &blocks {
            assert!(
                matches!(classify_user_block(block), UserBlock::Omitted),
                "expected user omission for {block:?}"
            );
        }
    }

    #[test]
    fn assistant_classifier_handles_text_thinking_tool_use() {
        match classify_assistant_block(&ContentBlock::Text {
            text: "answer".into(),
            cache_control: None,
            citations: None,
        }) {
            AssistantBlock::Text(text) => assert_eq!(text, "answer"),
            _ => panic!("expected text"),
        }
        match classify_assistant_block(&ContentBlock::Thinking {
            thinking: "reason".into(),
            signature: Some("sig".into()),
        }) {
            AssistantBlock::Thinking(thinking) => assert_eq!(thinking, "reason"),
            _ => panic!("expected thinking"),
        }
        match classify_assistant_block(&ContentBlock::ToolUse {
            id: "toolu".into(),
            name: "read".into(),
            input: json!({"path": "a"}),
            cache_control: None,
            caller: None,
        }) {
            AssistantBlock::ToolUse { id, name, input } => {
                assert_eq!(id, "toolu");
                assert_eq!(name, "read");
                assert_eq!(input["path"], "a");
            }
            _ => panic!("expected tool use"),
        }
    }

    #[test]
    fn assistant_classifier_omits_other_and_unknown_blocks() {
        let blocks = vec![
            image(),
            ContentBlock::Document {
                source: json!({}),
                cache_control: None,
                citations: None,
                context: None,
                title: None,
            },
            ContentBlock::SearchResult {
                source: json!(null),
                cache_control: None,
                title: None,
                content: None,
            },
            ContentBlock::RedactedThinking { data: "r".into() },
            ContentBlock::ToolResult {
                tool_use_id: "t".into(),
                content: ToolResultContent::Blocks(vec![]),
                cache_control: None,
                is_error: Some(true),
            },
            ContentBlock::ServerToolUse {
                id: "sid".into(),
                name: "web_search".into(),
                input: json!({}),
                cache_control: None,
                caller: None,
            },
            search_result(),
            ContentBlock::WebFetchToolResult {
                tool_use_id: "f".into(),
                content: json!([]),
                cache_control: None,
            },
            ContentBlock::CodeExecutionToolResult {
                tool_use_id: "c".into(),
                content: json!([]),
                cache_control: None,
            },
            ContentBlock::BashCodeExecutionToolResult {
                tool_use_id: "b".into(),
                content: json!([]),
                cache_control: None,
            },
            ContentBlock::TextEditorCodeExecutionToolResult {
                tool_use_id: "e".into(),
                content: json!([]),
                cache_control: None,
            },
            ContentBlock::ToolSearchToolResult {
                tool_use_id: "ts".into(),
                content: json!([]),
                cache_control: None,
            },
            ContentBlock::ContainerUpload {
                file_id: "file".into(),
                cache_control: None,
            },
            ContentBlock::MidConversationSystem {
                content: "sys".into(),
                cache_control: None,
            },
            ContentBlock::Unknown(json!({"type": "future"})),
        ];
        for block in &blocks {
            assert!(
                matches!(classify_assistant_block(block), AssistantBlock::Omitted),
                "expected assistant omission for {block:?}"
            );
        }
    }
}
