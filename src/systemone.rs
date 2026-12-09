//! Client-facing Jev / TypeSafe System One inbound request view.
//!
//! `POST /v1/systemone` is a **passthrough** route: the client body is a raw
//! [`serde_json::Value`] and providers forward it verbatim (patching only
//! `model` through their rewrite table, plus their own outbound fixes). The
//! router therefore needs only the client-facing model name, the client
//! session id (for identity headers) and the two `TypeSafe-Danger-Zone-*`
//! capability flags.
//!
//! Deliberately **not** a typed request: round-tripping a client's System One
//! body through our types would silently drop unmodelled/vendor fields, which
//! is exactly what passthrough must not do.

use axum::http::HeaderMap;
use serde_json::{json, Value};

use crate::error::{ProxyError, Result};

/// The header that enables assets and `box` questions upstream.
pub const DANGER_ZONE_IMAGES: &str = "typesafe-danger-zone-images";

/// The header that raises the upstream context limits to 262k tokens.
pub const DANGER_ZONE_LONG_CONTEXT: &str = "typesafe-danger-zone-long-context";

/// One validated inbound System One request.
#[derive(Debug)]
pub struct SystemOneInbound<'a> {
    /// The untouched client body. Providers clone-and-patch, never
    /// re-serialize through a typed request.
    pub raw: &'a Value,
    /// Client-facing model name (`raw["model"]`), used for routing and the
    /// `model_rewrite` lookup.
    pub model: &'a str,
    /// Inbound conversation id (`x-claude-code-session-id`, then
    /// `x-session-id`, then `x-conversation-id`), for providers whose
    /// identity headers use the `"client-session"` sentinel. Never reaches
    /// an outbound body.
    pub client_session: Option<String>,
    /// The client sent `TypeSafe-Danger-Zone-Images: true`.
    pub danger_zone_images: bool,
    /// The client sent `TypeSafe-Danger-Zone-Long-Context: true`.
    pub danger_zone_long_context: bool,
}

impl<'a> SystemOneInbound<'a> {
    /// Validate the request body's routing-relevant fields and read the
    /// capability headers.
    ///
    /// Only the three fields the spec marks required are checked here — a
    /// malformed body must not cost an upstream round-trip. Every other
    /// limit (question count, criteria shapes, field lengths) belongs to the
    /// upstream, whose 422 is forwarded verbatim; freezing any of them
    /// locally would reject requests one upstream legitimately accepts.
    ///
    /// Schema-class failures use the upstream's 422 envelope shape
    /// (`{"detail":[{loc,msg,type}]}`) rather than the proxy's usual 400
    /// string, so SDK clients map them to the same exception class they use
    /// for the upstream's own validation errors.
    pub fn from_raw(
        raw: &'a Value,
        client_session: Option<String>,
        headers: &HeaderMap,
    ) -> Result<Self> {
        let Some(obj) = raw.as_object() else {
            return Err(invalid(vec!["body"], "Input should be a valid object", "type_error"));
        };
        let model = match obj.get("model") {
            Some(Value::String(s)) if !s.is_empty() => s.as_str(),
            Some(Value::String(_)) => {
                return Err(invalid(
                    vec!["body", "model"],
                    "String should have at least 1 character",
                    "string_too_short",
                ))
            }
            Some(_) => {
                return Err(invalid(
                    vec!["body", "model"],
                    "Input should be a valid string",
                    "string_type",
                ))
            }
            None => {
                return Err(invalid(vec!["body", "model"], "Field required", "missing"));
            }
        };
        if !crate::util::model_name_in_bounds(model) {
            return Err(invalid(
                vec!["body", "model"],
                "String should have at most 256 characters",
                "string_too_long",
            ));
        }
        if !obj.contains_key("state") {
            return Err(invalid(vec!["body", "state"], "Field required", "missing"));
        }
        match obj.get("questions") {
            Some(Value::Object(questions)) if !questions.is_empty() => {}
            Some(Value::Object(_)) => {
                return Err(invalid(
                    vec!["body", "questions"],
                    "Object should have at least 1 item",
                    "too_short",
                ))
            }
            Some(_) => {
                return Err(invalid(
                    vec!["body", "questions"],
                    "Input should be a valid object",
                    "dict_type",
                ))
            }
            None => {
                return Err(invalid(
                    vec!["body", "questions"],
                    "Field required",
                    "missing",
                ));
            }
        }
        Ok(Self {
            raw,
            model,
            client_session,
            danger_zone_images: header_is_true(headers, DANGER_ZONE_IMAGES),
            danger_zone_long_context: header_is_true(headers, DANGER_ZONE_LONG_CONTEXT),
        })
    }

    /// Whether the body itself requires the images capability header: a
    /// non-empty `assets` object or any `box` question.
    ///
    /// The provider sends the header when this is true **or** when the
    /// client already sent it, so a client-sent `false` cannot suppress the
    /// mandatory capability declaration.
    pub fn body_requires_images(&self) -> bool {
        body_requires_images(self.raw)
    }
}

/// Body-level image detection, shared with the provider (which may be handed
/// a body whose headers were never inspected in tests).
///
/// Recognises the TypeSafe shape (`assets`, `box`) and the Qwen decision-model
/// dialect's single/multi-image fields (`image`, `images`) — the two speak the
/// same protocol, and the token estimator already treats all three as image
/// payloads.
pub fn body_requires_images(raw: &Value) -> bool {
    let Some(obj) = raw.as_object() else {
        return false;
    };
    if obj
        .get("assets")
        .and_then(Value::as_object)
        .is_some_and(|assets| !assets.is_empty())
    {
        return true;
    }
    if obj.get("image").is_some_and(|image| !image.is_null()) {
        return true;
    }
    if obj
        .get("images")
        .and_then(Value::as_array)
        .is_some_and(|images| !images.is_empty())
    {
        return true;
    }
    obj.get("questions")
        .and_then(Value::as_object)
        .is_some_and(|questions| {
            questions
                .values()
                .any(|q| q.get("type").and_then(Value::as_str) == Some("box"))
        })
}

fn header_is_true(headers: &HeaderMap, name: &str) -> bool {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.trim().eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

fn invalid(loc: Vec<&str>, msg: &str, kind: &str) -> ProxyError {
    ProxyError::SystemOneValidation {
        detail: vec![json!({
            "loc": loc,
            "msg": msg,
            "type": kind,
        })],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expect_variant;
    use axum::http::HeaderValue;

    fn parse<'a>(raw: &'a Value, headers: &HeaderMap) -> Result<SystemOneInbound<'a>> {
        SystemOneInbound::from_raw(raw, None, headers)
    }

    fn body() -> Value {
        json!({
            "model": "jev-1.14",
            "state": "The customer was billed twice.",
            "questions": {
                "escalate": {"type": "noul", "instructions": "Needs a human?"}
            }
        })
    }

    #[test]
    fn accepts_a_minimal_body() {
        let raw = body();
        let req = parse(&raw, &HeaderMap::new()).unwrap();
        assert_eq!(req.model, "jev-1.14");
        assert!(req.client_session.is_none());
        assert!(!req.danger_zone_images);
        assert!(!req.danger_zone_long_context);
    }

    #[test]
    fn missing_model_is_a_422_array_detail() {
        let raw = json!({"state": "x", "questions": {"q": {"type": "noul"}}});
        let err = parse(&raw, &HeaderMap::new()).unwrap_err();
        expect_variant!(err, ProxyError::SystemOneValidation { detail } => {
            assert_eq!(detail[0]["loc"], json!(["body", "model"]));
            assert_eq!(detail[0]["type"], "missing");
        });
        assert_eq!(
            parse(&raw, &HeaderMap::new()).unwrap_err().status_code(),
            axum::http::StatusCode::UNPROCESSABLE_ENTITY
        );
    }

    #[test]
    fn empty_model_is_rejected() {
        let mut raw = body();
        raw["model"] = json!("");
        expect_variant!(parse(&raw, &HeaderMap::new()).unwrap_err(),
            ProxyError::SystemOneValidation { detail } => {
                assert_eq!(detail[0]["type"], "string_too_short");
            });
    }

    #[test]
    fn non_string_model_is_rejected() {
        let mut raw = body();
        raw["model"] = json!(7);
        expect_variant!(parse(&raw, &HeaderMap::new()).unwrap_err(),
            ProxyError::SystemOneValidation { detail } => {
                assert_eq!(detail[0]["loc"], json!(["body", "model"]));
                assert_eq!(detail[0]["type"], "string_type");
            });
    }

    #[test]
    fn over_long_model_is_a_schema_failure() {
        let mut raw = body();
        raw["model"] = json!("m".repeat(crate::util::MAX_MODEL_NAME_LEN + 1));
        expect_variant!(parse(&raw, &HeaderMap::new()).unwrap_err(),
            ProxyError::SystemOneValidation { detail } => {
                assert_eq!(detail[0]["loc"], json!(["body", "model"]));
                assert_eq!(detail[0]["type"], "string_too_long");
            });
        // Exactly at the cap is accepted.
        let mut raw = body();
        raw["model"] = json!("m".repeat(crate::util::MAX_MODEL_NAME_LEN));
        assert!(parse(&raw, &HeaderMap::new()).is_ok());
    }

    #[test]
    fn state_is_required_but_accepts_any_json_shape() {
        let mut raw = body();
        raw.as_object_mut().unwrap().remove("state");
        expect_variant!(parse(&raw, &HeaderMap::new()).unwrap_err(),
            ProxyError::SystemOneValidation { detail } => {
                assert_eq!(detail[0]["loc"], json!(["body", "state"]));
            });
        for state in [json!("text"), json!({"a": 1}), json!([1, 2])] {
            let mut raw = body();
            raw["state"] = state;
            assert!(parse(&raw, &HeaderMap::new()).is_ok());
        }
    }

    #[test]
    fn questions_must_be_a_non_empty_object() {
        let mut raw = body();
        raw.as_object_mut().unwrap().remove("questions");
        assert!(parse(&raw, &HeaderMap::new()).is_err());
        raw["questions"] = json!({});
        expect_variant!(parse(&raw, &HeaderMap::new()).unwrap_err(),
            ProxyError::SystemOneValidation { detail } => {
                assert_eq!(detail[0]["type"], "too_short");
            });
        raw["questions"] = json!([]);
        expect_variant!(parse(&raw, &HeaderMap::new()).unwrap_err(),
            ProxyError::SystemOneValidation { detail } => {
                assert_eq!(detail[0]["type"], "dict_type");
            });
    }

    #[test]
    fn non_object_body_is_rejected() {
        let raw = json!("not an object");
        expect_variant!(parse(&raw, &HeaderMap::new()).unwrap_err(),
            ProxyError::SystemOneValidation { detail } => {
                assert_eq!(detail[0]["loc"], json!(["body"]));
            });
    }

    #[test]
    fn many_questions_are_not_locally_capped() {
        let mut questions = serde_json::Map::new();
        for i in 0..13 {
            questions.insert(format!("q{i}"), json!({"type": "noul"}));
        }
        let raw = json!({"model": "m", "state": "x", "questions": questions});
        assert!(parse(&raw, &HeaderMap::new()).is_ok());
    }

    #[test]
    fn danger_zone_headers_require_exact_true() {
        let raw = body();
        for (value, expected) in [
            ("true", true),
            ("TRUE", true),
            (" true ", true),
            ("false", false),
            ("1", false),
        ] {
            let mut headers = HeaderMap::new();
            headers.insert(DANGER_ZONE_IMAGES, HeaderValue::from_str(value).unwrap());
            headers.insert(
                DANGER_ZONE_LONG_CONTEXT,
                HeaderValue::from_str(value).unwrap(),
            );
            let req = parse(&raw, &headers).unwrap();
            assert_eq!(req.danger_zone_images, expected, "value={value}");
            assert_eq!(req.danger_zone_long_context, expected, "value={value}");
        }
    }

    #[test]
    fn body_requires_images_on_assets_image_images_or_box() {
        let mut raw = body();
        assert!(!body_requires_images(&raw));
        raw["assets"] = json!({"img-1": {"type": "image", "format": "png", "data_base64": ""}});
        assert!(body_requires_images(&raw));
        raw["assets"] = json!({});
        assert!(!body_requires_images(&raw));
        // Qwen dialect single/multi image fields.
        raw["image"] = json!({"url": "https://example.test/a.png"});
        assert!(body_requires_images(&raw));
        raw["image"] = Value::Null;
        assert!(!body_requires_images(&raw));
        raw["images"] = json!([{"url": "https://example.test/a.png"}]);
        assert!(body_requires_images(&raw));
        raw["images"] = json!([]);
        assert!(!body_requires_images(&raw));
        raw.as_object_mut().unwrap().remove("images");
        let raw = json!({
            "model": "m", "state": "x",
            "questions": {"where": {"type": "box", "instructions": "find it"}}
        });
        assert!(body_requires_images(&raw));
    }

    #[test]
    fn client_session_is_carried_through() {
        let raw = body();
        let req =
            SystemOneInbound::from_raw(&raw, Some("sess-1".into()), &HeaderMap::new()).unwrap();
        assert_eq!(req.client_session.as_deref(), Some("sess-1"));
    }
}
