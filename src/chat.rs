//! Client-facing OpenAI Chat Completions inbound request view.
//!
//! The `/v1/chat/completions` route is a **passthrough** route: the client
//! body is a raw [`serde_json::Value`] and providers forward it verbatim
//! (patched only for `model`/`stream` plus their own outbound fixes). The
//! router therefore needs just three things from the body — the
//! client-facing model name, the stream flag, and the raw bytes — plus the
//! client session id extracted from headers.
//!
//! Deliberately **not** a typed `ChatRequest` (which is `Serialize`-only for
//! the Messages→Chat conversion): round-tripping a client's chat body
//! through our types would silently drop unmodelled/vendor fields, which is
//! exactly what passthrough must not do.

use serde_json::Value;

use crate::error::{ProxyError, Result};

/// One validated inbound Chat Completions request.
#[derive(Debug)]
pub struct ChatInbound<'a> {
    /// The untouched client body. Providers clone-and-patch, never
    /// re-serialize through a typed request.
    pub raw: &'a Value,
    /// Client-facing model name (`raw["model"]`), used for routing and the
    /// response `model` echo.
    pub model: &'a str,
    /// `raw["stream"]`: absent/`null` reads as `false`.
    pub stream: bool,
    /// Inbound conversation id (`x-claude-code-session-id`, then
    /// `x-session-id`, then `x-conversation-id`), for providers whose
    /// identity headers use the `"client-session"` sentinel. Never reaches
    /// an outbound body.
    pub client_session: Option<String>,
}

impl<'a> ChatInbound<'a> {
    /// Validate the request body's routing-relevant fields.
    ///
    /// `model` and `messages` are required by the spec, so they are checked
    /// here — a malformed body must not cost an upstream round-trip.
    /// Everything else (`temperature`, `tools`, vendor extensions, …) is the
    /// upstream's business and is forwarded untouched.
    pub fn from_raw(raw: &'a Value, client_session: Option<String>) -> Result<Self> {
        let Some(obj) = raw.as_object() else {
            return Err(ProxyError::BadRequest(
                "request body must be a JSON object".to_string(),
            ));
        };
        let model = match obj.get("model") {
            Some(Value::String(s)) if !s.is_empty() => s.as_str(),
            Some(_) => {
                return Err(ProxyError::BadRequest(
                    "`model` must be a non-empty string".to_string(),
                ))
            }
            None => {
                return Err(ProxyError::BadRequest(
                    "missing required field: `model`".to_string(),
                ))
            }
        };
        if !crate::util::model_name_in_bounds(model) {
            return Err(ProxyError::BadRequest(format!(
                "`model` must not exceed {} bytes",
                crate::util::MAX_MODEL_NAME_LEN
            )));
        }
        match obj.get("messages") {
            Some(Value::Array(_)) => {}
            Some(_) => {
                return Err(ProxyError::BadRequest(
                    "`messages` must be an array".to_string(),
                ))
            }
            None => {
                return Err(ProxyError::BadRequest(
                    "missing required field: `messages`".to_string(),
                ))
            }
        }
        // `stream: null` reads as false — the same tolerance the Responses
        // wire types apply to `stream`.
        let stream = match obj.get("stream") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => {
                return Err(ProxyError::BadRequest(
                    "`stream` must be a boolean".to_string(),
                ))
            }
        };
        Ok(Self {
            raw,
            model,
            stream,
            client_session,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expect_variant;
    use serde_json::json;

    fn parse(body: &Value) -> Result<ChatInbound<'_>> {
        ChatInbound::from_raw(body, None)
    }

    #[test]
    fn accepts_a_minimal_body_and_defaults_stream_to_false() {
        let body = json!({"model": "m", "messages": []});
        let req = parse(&body).unwrap();
        assert_eq!(req.model, "m");
        assert!(!req.stream);
        assert!(req.client_session.is_none());
    }

    #[test]
    fn stream_null_reads_as_false_and_true_passes_through() {
        let body = json!({"model": "m", "messages": [], "stream": null});
        assert!(!parse(&body).unwrap().stream);
        let body = json!({"model": "m", "messages": [], "stream": true});
        assert!(parse(&body).unwrap().stream);
    }

    #[test]
    fn missing_model_is_a_bad_request() {
        let body = json!({"messages": []});
        let err = parse(&body).unwrap_err();
        expect_variant!(err, ProxyError::BadRequest(msg) => {
            assert!(msg.contains("model"), "{msg}");
        });
    }

    #[test]
    fn over_long_model_is_a_bad_request() {
        let long = "m".repeat(crate::util::MAX_MODEL_NAME_LEN + 1);
        let body = json!({"model": long, "messages": []});
        let err = parse(&body).unwrap_err();
        expect_variant!(err, ProxyError::BadRequest(msg) => {
            assert!(msg.contains("must not exceed"), "{msg}");
        });
        // Exactly at the cap is accepted.
        let ok = "m".repeat(crate::util::MAX_MODEL_NAME_LEN);
        let body = json!({"model": ok, "messages": []});
        assert!(parse(&body).is_ok());
    }

    #[test]
    fn non_string_and_empty_model_are_bad_requests() {
        let body = json!({"model": 7, "messages": []});
        let err = parse(&body).unwrap_err();
        expect_variant!(err, ProxyError::BadRequest(msg) => {
            assert!(msg.contains("non-empty string"), "{msg}");
        });
        let body = json!({"model": "", "messages": []});
        let err = parse(&body).unwrap_err();
        expect_variant!(err, ProxyError::BadRequest(msg) => {
            assert!(msg.contains("non-empty string"), "{msg}");
        });
    }

    #[test]
    fn missing_or_non_array_messages_are_bad_requests() {
        let body = json!({"model": "m"});
        let err = parse(&body).unwrap_err();
        expect_variant!(err, ProxyError::BadRequest(msg) => {
            assert!(msg.contains("messages"), "{msg}");
        });
        let body = json!({"model": "m", "messages": "hi"});
        let err = parse(&body).unwrap_err();
        expect_variant!(err, ProxyError::BadRequest(msg) => {
            assert!(msg.contains("array"), "{msg}");
        });
    }

    #[test]
    fn non_bool_stream_is_a_bad_request() {
        let body = json!({"model": "m", "messages": [], "stream": "yes"});
        let err = parse(&body).unwrap_err();
        expect_variant!(err, ProxyError::BadRequest(msg) => {
            assert!(msg.contains("boolean"), "{msg}");
        });
    }

    #[test]
    fn non_object_body_is_a_bad_request() {
        let body = json!(["not", "an", "object"]);
        let err = parse(&body).unwrap_err();
        expect_variant!(err, ProxyError::BadRequest(msg) => {
            assert!(msg.contains("JSON object"), "{msg}");
        });
    }

    #[test]
    fn unmodelled_fields_survive_in_raw() {
        let body = json!({
            "model": "m",
            "messages": [],
            "vendor_extension": {"keep": true}
        });
        let req = parse(&body).unwrap();
        assert_eq!(req.raw["vendor_extension"]["keep"], json!(true));
    }
}