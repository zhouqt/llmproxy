//! Axum server: routes for /v1/messages, /v1/responses,
//! /v1/chat/completions, /v1/models, /health, /v1/messages/count_tokens,
//! and /admin/copilot/auth (Copilot OAuth bootstrap trigger).

use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Instant;

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{middleware, Json, Router as AxumRouter};
use bytes::Bytes;
use futures_util::Stream;
use serde::Deserialize;
use serde_json::json;

use crate::anthropic::{MessagesRequest, MessagesResponse};
use crate::chat::ChatInbound;
use crate::error::{OpenAiError, ProxyError, Result, SystemOneError};
use crate::extractor::{AppJson, AppMessages, AppQuery, InboundBodyLimit, OpenAiJson, SystemOneJson};
use crate::providers::{ChatOutput, ProviderOutput, ResponsesOutput};
use crate::rate_limit::RateTicket;
use crate::responses::{ResponsesRequest, ResponsesResponse};
use crate::state::AppState;
use crate::systemone::SystemOneInbound;
use crate::timestamp::Timestamp;
use crate::tokenize::estimate_request_tokens;
use crate::usage::{
    ChatUsageScanner, Outcome, ResponsesUsageScanner, StreamUsage, UsageRecord, UsageScanner,
    UsageStats, DEFAULT_LIMIT, MAX_LIMIT,
};

pub fn build_router(state: AppState) -> AxumRouter {
    // axum's `DefaultBodyLimit` defaults to 2 MiB, and every extractor
    // built on `Bytes` (which includes `Json`) honours it — so a long
    // Claude Code session used to be rejected by the proxy itself,
    // before it ever reached a provider, with nothing in the log. The
    // limit is now the operator's `server.max_request_bytes`.
    //
    // `InboundBodyLimit` travels next to it as a request extension so
    // the extractor can name the limit in its 413 and in its log line.
    let max_body = state.config.server.max_request_bytes;
    let api = AxumRouter::new()
        .route("/v1/messages", post(messages_handler))
        // The OpenAI Responses route lives in the same sub-router so it
        // inherits the body limit, the `InboundBodyLimit` extension and
        // the shared bearer-token auth — all three are protocol-neutral.
        .route("/v1/responses", post(responses_handler))
        // The client-facing OpenAI Chat Completions route shares the same
        // protocol-neutral layers (body limit, InboundBodyLimit extension,
        // bearer auth) by living in this sub-router.
        .route("/v1/chat/completions", post(chat_completions_handler))
        // The Jev / TypeSafe System One route shares the same
        // protocol-neutral layers (body limit, InboundBodyLimit extension,
        // bearer auth) by living in this sub-router.
        .route("/v1/systemone", post(systemone_handler))
        .route("/v1/messages/count_tokens", post(count_tokens_handler))
        .route("/v1/models", get(list_models_handler))
        .layer(axum::extract::DefaultBodyLimit::max(max_body))
        .layer(axum::Extension(InboundBodyLimit(max_body)))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            crate::auth::require_auth,
        ));

    // Admin routes are gated behind the same auth as the v1 API. Operators
    // trigger Copilot OAuth bootstrap by POSTing here; the proxy prints
    // the user code in stdout and the device flow runs in the background.
    let admin = AxumRouter::new()
        .route("/admin/copilot/auth", post(admin_copilot_auth_handler))
        .route("/admin/status", get(admin_status_handler))
        .route("/admin/models", get(all_models_handler))
        .route("/admin/usage", get(admin_usage_handler))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            crate::auth::require_auth,
        ));

    AxumRouter::new()
        .route("/health", get(health_handler))
        .merge(api)
        .merge(admin)
        .with_state(state)
}

async fn health_handler() -> &'static str {
    "ok"
}

async fn messages_handler(
    State(state): State<AppState>,
    AppMessages(req): AppMessages,
) -> Result<Response> {
    // The `expose_upstream_details` switch is applied here, at the one
    // place every client-visible error passes through. The inner
    // handler keeps the full detail in the logs and in the usage rows;
    // only what leaves the process is stripped.
    messages_inner(&state, req).await.map_err(|e| {
        if state.expose_upstream_details {
            e
        } else {
            e.without_upstream_details()
        }
    })
}

async fn messages_inner(state: &AppState, req: MessagesRequest) -> Result<Response> {
    // StartedAt must be captured before find_model so even an
    // "unknown model" early-return can record a row.
    // The model label is what we have, so use it directly with no
    // resolved provider — `served_by` is None on this path.
    let start = StartedAt::now();

    let model_cfg = match state.router.find_model(&req.model) {
        Some(c) => c.clone(),
        None => {
            // Emit `request started` even on the 4xx path so
            // operators see every request that reached the handler.
            // Without this, unknown-model requests vanish from the
            // log entirely (only the terminal 400 surfaces). The
            // `provider=unknown` literal distinguishes this from the
            // normal path's `provider=<primary>` so the start+finish
            // pair is always differentiable.
            tracing::info!(
                model = %req.model,
                provider = "unknown",
                stream = req.stream,
                "request started"
            );
            record_errored(
                &state.usage,
                &start,
                ErroredRequest {
                    provider: "<router>",
                    model: &req.model,
                    failed_providers: &[],
                    is_stream: req.stream,
                    is_all_providers_failed: false,
                },
                format!("unknown model: {}", req.model),
            );
            return Err(ProxyError::BadRequest(format!(
                "unknown model: {}",
                req.model
            )));
        }
    };

    // Emit `request started` on the success path. Placed
    // BEFORE any router call so a long fallback chain can't push the
    // start line past the finish line in the log tail. `provider` is
    // the *intended* primary (not the eventual `served_by`) so the
    // start+finish pair aligns via the model label rather than
    // promising a specific provider will serve the request.
    tracing::info!(
        model = %req.model,
        provider = %model_cfg.primary,
        stream = req.stream,
        "request started"
    );

    // Auto mode review: when enabled and the request carries the review
    // safeguard, capture everything the review needs NOW — the transcript
    // must reflect the conversation exactly as the client sent it — and
    // then strip the field from the outbound body. Local synthesis owns
    // the verdicts; forwarding the field would only invite a compat
    // backend to 400 it, and an upstream 400 that names the safeguard
    // makes the client retire the whole beta for the session.
    // With the feature off (or no safeguard on the request) the body
    // moves byte-identical to before.
    let review = crate::auto_mode::ReviewPlan::capture(
        &state.config,
        state.router.clone(),
        &model_cfg,
        &req,
        state.usage.clone(),
    );
    let mut req = req;
    // Strip whenever the feature is enabled and the field is present,
    // even when capture failed (a usable review entry was not found):
    // with local synthesis owning the verdicts the field has no
    // outbound reason, and a compat backend 400 naming it would make
    // the client retire the whole server-review beta for the session.
    if state.config.auto_mode_review.enabled && req.extra.contains_key("safeguards") {
        crate::auto_mode::strip_review_request(&mut req);
    }

    if req.stream {
        let stream_result = state.router.stream(&model_cfg, &req).await;
        // The rate-limit ticket (4th element) rides with the stream:
        // `MappedStream` settles the token-window estimate at the
        // terminal frame and releases the concurrency slot when the
        // stream ends (a client disconnect drops the ticket with the
        // body — the slot returns either way).
        let (provider, output, attempts, ticket) = match stream_result {
            Ok(t) => t,
            Err(e) => {
                // Router-level failure (e.g. AllProvidersCoolingDown)
                // must still leave a row in /admin/usage — without
                // this, the failure case disappears from rollups. Carry
                // the per-provider attempts so the row shows who failed.
                let failed = extract_failed_providers(&e);
                let is_all_providers_failed = matches!(
                    e,
                    ProxyError::AllProvidersFailed { .. }
                        | ProxyError::AllProvidersCoolingDown { .. }
                        | ProxyError::RouterBadRequest { .. }
                );
                emit_all_providers_failed_warn(&e, &req.model, true);
                record_errored(
                    &state.usage,
                    &start,
                    ErroredRequest {
                        provider: &extract_provider_label(&e),
                        model: &req.model,
                        failed_providers: &failed,
                        is_stream: req.stream,
                        is_all_providers_failed,
                    },
                    format!("router.stream failed: {e}"),
                );
                return Err(e);
            }
        };
        // The streaming path does not emit its own `request completed`
        // INFO line — that vocabulary is reserved for the non-streaming
        // handler below. The streaming terminal lines (`streaming fallback` /
        // `streaming completed` / `streaming aborted`) are emitted from `stream_response` /
        // `MappedStream::finalize_and_record` so the log order
        // mirrors the wire timeline (header → first byte → last byte
        // → done).
        return Ok(stream_response(
            StreamResponseContext {
                provider_name: provider.name(),
                model: req.model.as_str(),
                attempts,
                start,
                stats: state.usage.clone(),
                expose_upstream_details: state.expose_upstream_details,
                ticket,
            },
            output,
            review,
        ));
    }

    let complete_result = state.router.complete(&model_cfg, &req).await;
    let (output, attempts, served_by) = match complete_result {
        Ok(t) => t,
        Err(e) => {
            // Router-level failure (e.g. AllProvidersFailed) must
            // still leave a row in /admin/usage — every error path
            // below this point calls `record_errored` too. Carry the
            // per-provider attempts so the row shows who failed.
            let failed = extract_failed_providers(&e);
            let is_all_providers_failed = matches!(
                e,
                ProxyError::AllProvidersFailed { .. }
                    | ProxyError::AllProvidersCoolingDown { .. }
                    | ProxyError::RouterBadRequest { .. }
            );
            emit_all_providers_failed_warn(&e, &req.model, false);
            record_errored(
                &state.usage,
                &start,
                ErroredRequest {
                    provider: &extract_provider_label(&e),
                    model: &req.model,
                    failed_providers: &failed,
                    is_stream: req.stream,
                    is_all_providers_failed,
                },
                format!("router.complete failed: {e}"),
            );
            return Err(e);
        }
    };
    // From here on every error path records a row before returning.
    let provider_label = served_by.unwrap_or_else(|| model_cfg.primary.clone());
    // The serving provider's own in-place retries must NOT show up in
    // the success row's failed_providers — that field is meant to
    // report the failed fallback chain, not how many times we
    // retried the eventual winner. Local skips (cooldown /
    // model_rewrite) DO appear: they explain where the fallback came
    // from (third-party policy -- the UsageRecord view keeps full
    // history except `served_by`).
    let failed_providers = filter_failed_providers_for(&attempts, &provider_label);

    // Parse the provider output into a MessagesResponse, recording
    // an Errored UsageRecord on either shape mismatch.
    let mut resp = match output {
        ProviderOutput::Json(value) => match serde_json::from_value::<MessagesResponse>(value) {
            Ok(mut r) => {
                r.model = req.model.clone();
                r
            }
            Err(e) => {
                record_errored(
                    &state.usage,
                    &start,
                    ErroredRequest {
                        provider: &provider_label,
                        model: &req.model,
                        failed_providers: &failed_providers,
                        is_stream: req.stream,
                        is_all_providers_failed: false,
                    },
                    format!("MessagesResponse parse failed: {e}"),
                );
                return Err(ProxyError::Internal(format!(
                    "failed to parse provider response: {e}"
                )));
            }
        },
        ProviderOutput::Stream(_) => {
            record_errored(
                &state.usage,
                &start,
                ErroredRequest {
                    provider: &provider_label,
                    model: &req.model,
                    failed_providers: &failed_providers,
                    is_stream: req.stream,
                    is_all_providers_failed: false,
                },
                "non-streaming provider returned a stream".into(),
            );
            return Err(ProxyError::Internal(
                "non-streaming provider returned a stream".into(),
            ));
        }
    };

    // Auto mode review (non-streaming twin). Claude Code's main-turn
    // requests are always streaming, so this path exists for protocol
    // completeness: an upstream-provided `safeguard_results` wins, and
    // otherwise every `tool_use` block in the response is classified
    // before the verdicts land in the top-level field. The usage row
    // below is written after the review, so its elapsed_ms covers the
    // whole time the client actually waited.
    if let Some(plan) = &review {
        inject_nonstreaming_verdicts(plan, &mut resp).await;
    }

    let usage = StreamUsage::from_complete(&resp.usage);
    let headers = finalize_nonstream_success(
        state,
        &start,
        req.model.as_str(),
        &provider_label,
        Some(usage),
        &attempts,
    );
    Ok((StatusCode::OK, headers, Json(resp)).into_response())
}

/// The client-facing OpenAI Responses route (`POST /v1/responses`).
///
/// Same split as [`messages_handler`]: the inner handler works with
/// [`ProxyError`], and this wrapper is the one place that decides what a
/// client sees when the deployment hides upstream details. The error is
/// rendered through [`OpenAiError`] — this route's clients parse the
/// OpenAI envelope, not the Anthropic one.
async fn responses_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    OpenAiJson(raw): OpenAiJson<serde_json::Value>,
) -> std::result::Result<Response, OpenAiError> {
    let client_session = crate::extractor::client_session_of(&headers);
    responses_inner(&state, raw, client_session)
        .await
        .map_err(|e| {
            // `OpenAiError` does the sanitization itself when
            // `expose=false` (generic wording for the variants that
            // carry upstream text, no topology header), so the
            // Anthropic-shaped `without_upstream_details` — which also
            // rewrites an `Internal` 500 into an `UpstreamText` 502 —
            // must not run here.
            OpenAiError::new(e, state.expose_upstream_details)
        })
}

/// Serve one `/v1/responses` request.
///
/// The body travels as **two views of the same JSON**: the raw
/// [`serde_json::Value`] (what a passthrough provider forwards, patched
/// only where the protocol requires it) and the typed [`ResponsesRequest`] (what
/// the router's model lookup and the conversion path work from). Neither
/// is derived from the other on the way out: the non-streaming body
/// returned to the client is the upstream's own JSON with `model`
/// patched, never a re-serialization of our types.
async fn responses_inner(
    state: &AppState,
    raw: serde_json::Value,
    client_session: Option<String>,
) -> Result<Response> {
    let start = StartedAt::now();

    // Typed parse of the same body. The wire types were hardened for
    // exactly this (string-shorthand `input`, `Unknown` item/part
    // fallbacks), so a legal Responses body practically never fails
    // here; anything that does is a client-side problem.
    let mut req: ResponsesRequest = serde_json::from_value(raw.clone())
        .map_err(|e| ProxyError::BadRequest(format!("invalid request body: {e}")))?;
    // Client-controlled model names are bounded before they can reach
    // the usage ring or a log line.
    if !crate::util::model_name_in_bounds(&req.model) {
        return Err(ProxyError::BadRequest(format!(
            "model name must not exceed {} bytes",
            crate::util::MAX_MODEL_NAME_LEN
        )));
    }
    req.client_session = client_session;

    let model_cfg = match state.router.find_model(&req.model) {
        Some(c) => c.clone(),
        None => {
            tracing::info!(
                model = %req.model,
                provider = "unknown",
                stream = req.stream,
                "request started"
            );
            record_errored(
                &state.usage,
                &start,
                ErroredRequest {
                    provider: "<router>",
                    model: &req.model,
                    failed_providers: &[],
                    is_stream: req.stream,
                    is_all_providers_failed: false,
                },
                format!("unknown model: {}", req.model),
            );
            return Err(ProxyError::BadRequest(format!(
                "unknown model: {}",
                req.model
            )));
        }
    };

    tracing::info!(
        model = %req.model,
        provider = %model_cfg.primary,
        stream = req.stream,
        "request started"
    );

    if req.stream {
        let (provider, output, attempts, ticket) = match state
            .router
            .responses_stream(&model_cfg, &req, &raw)
            .await
        {
            Ok(t) => t,
            Err(e) => {
                let failed = extract_failed_providers(&e);
                let is_all_providers_failed = matches!(
                    e,
                    ProxyError::AllProvidersFailed { .. }
                        | ProxyError::AllProvidersCoolingDown { .. }
                        | ProxyError::RouterBadRequest { .. }
                );
                emit_all_providers_failed_warn(&e, &req.model, true);
                record_errored(
                    &state.usage,
                    &start,
                    ErroredRequest {
                        provider: &extract_provider_label(&e),
                        model: &req.model,
                        failed_providers: &failed,
                        is_stream: true,
                        is_all_providers_failed,
                    },
                    format!("router.responses_stream failed: {e}"),
                );
                return Err(e);
            }
        };
        return responses_stream_response(
            StreamResponseContext {
                provider_name: provider.name(),
                model: req.model.as_str(),
                attempts,
                start,
                stats: state.usage.clone(),
                expose_upstream_details: state.expose_upstream_details,
                ticket,
            },
            output,
        );
    }

    // The router has already settled the rate-limit ticket for a JSON
    // answer (it saw the upstream's usage block); dropping it here
    // releases the concurrency slot.
    let (output, attempts, served_by, _ticket) =
        match state.router.responses_complete(&model_cfg, &req, &raw).await {
            Ok(t) => t,
            Err(e) => {
                let failed = extract_failed_providers(&e);
                let is_all_providers_failed = matches!(
                    e,
                    ProxyError::AllProvidersFailed { .. }
                        | ProxyError::AllProvidersCoolingDown { .. }
                        | ProxyError::RouterBadRequest { .. }
                );
                emit_all_providers_failed_warn(&e, &req.model, false);
                record_errored(
                    &state.usage,
                    &start,
                    ErroredRequest {
                        provider: &extract_provider_label(&e),
                        model: &req.model,
                        failed_providers: &failed,
                        is_stream: false,
                        is_all_providers_failed,
                    },
                    format!("router.responses_complete failed: {e}"),
                );
                return Err(e);
            }
        };
    let provider_label = served_by.unwrap_or_else(|| model_cfg.primary.clone());
    let failed_providers = filter_failed_providers_for(&attempts, &provider_label);

    let mut value = match output {
        ResponsesOutput::Json(v) => v,
        ResponsesOutput::Stream(_) => {
            record_errored(
                &state.usage,
                &start,
                ErroredRequest {
                    provider: &provider_label,
                    model: &req.model,
                    failed_providers: &failed_providers,
                    is_stream: false,
                    is_all_providers_failed: false,
                },
                "non-streaming provider returned a stream".into(),
            );
            return Err(ProxyError::Internal(
                "non-streaming provider returned a stream".into(),
            ));
        }
    };
    // Model echo, mirroring the Messages path (`r.model = req.model`):
    // the client asked for a client-facing name, the upstream answered
    // with whatever its `model_rewrite` produced.
    if let Some(obj) = value.as_object_mut() {
        obj.insert(
            "model".to_string(),
            serde_json::Value::String(req.model.clone()),
        );
    }
    // Typed parse doubles as the contract check — a body that is not a
    // Responses response must not reach an OpenAI SDK as a 200. The
    // patched `value` (not this struct) is what goes on the wire.
    let resp: ResponsesResponse = match serde_json::from_value(value.clone()) {
        Ok(r) => r,
        Err(e) => {
            record_errored(
                &state.usage,
                &start,
                ErroredRequest {
                    provider: &provider_label,
                    model: &req.model,
                    failed_providers: &failed_providers,
                    is_stream: false,
                    is_all_providers_failed: false,
                },
                format!("ResponsesResponse parse failed: {e}"),
            );
            return Err(ProxyError::Internal(format!(
                "failed to parse provider response: {e}"
            )));
        }
    };

    let usage = resp
        .usage
        .as_ref()
        .map(StreamUsage::from_responses_usage)
        .unwrap_or_default();
    let headers = finalize_nonstream_success(
        state,
        &start,
        req.model.as_str(),
        &provider_label,
        Some(usage),
        &attempts,
    );
    Ok((StatusCode::OK, headers, Json(value)).into_response())
}

/// The client-facing OpenAI Chat Completions route
/// (`POST /v1/chat/completions`).
///
/// Same split as [`responses_handler`]: the inner handler works with
/// [`ProxyError`], and this wrapper renders every failure in the OpenAI
/// envelope (`OpenAiError`), which also owns the
/// `expose_upstream_details` sanitization for this route.
async fn chat_completions_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    OpenAiJson(raw): OpenAiJson<serde_json::Value>,
) -> std::result::Result<Response, OpenAiError> {
    let client_session = crate::extractor::client_session_of(&headers);
    chat_completions_inner(&state, raw, client_session)
        .await
        .map_err(|e| OpenAiError::new(e, state.expose_upstream_details))
}

/// Serve one `/v1/chat/completions` request.
///
/// The route is a **passthrough**: the client's raw JSON travels to a
/// provider that speaks the protocol, and the response body returned to
/// the client is the upstream's own JSON with only `model` patched back to
/// the client-facing name. The typed [`ChatInbound`] view exists for
/// routing, not for reshaping.
async fn chat_completions_inner(
    state: &AppState,
    raw: serde_json::Value,
    client_session: Option<String>,
) -> Result<Response> {
    let start = StartedAt::now();
    let req = ChatInbound::from_raw(&raw, client_session)?;

    let model_cfg = match state.router.find_model(req.model) {
        Some(c) => c.clone(),
        None => {
            tracing::info!(
                model = %req.model,
                provider = "unknown",
                stream = req.stream,
                "request started"
            );
            record_errored(
                &state.usage,
                &start,
                ErroredRequest {
                    provider: "<router>",
                    model: req.model,
                    failed_providers: &[],
                    is_stream: req.stream,
                    is_all_providers_failed: false,
                },
                format!("unknown model: {}", req.model),
            );
            return Err(ProxyError::BadRequest(format!(
                "unknown model: {}",
                req.model
            )));
        }
    };

    tracing::info!(
        model = %req.model,
        provider = %model_cfg.primary,
        stream = req.stream,
        "request started"
    );

    if req.stream {
        let (provider, output, attempts, ticket) = match state
            .router
            .chat_stream(&model_cfg, &req)
            .await
        {
            Ok(t) => t,
            Err(e) => {
                let failed = extract_failed_providers(&e);
                let is_all_providers_failed = matches!(
                    e,
                    ProxyError::AllProvidersFailed { .. }
                        | ProxyError::AllProvidersCoolingDown { .. }
                        | ProxyError::RouterBadRequest { .. }
                );
                emit_all_providers_failed_warn(&e, req.model, true);
                record_errored(
                    &state.usage,
                    &start,
                    ErroredRequest {
                        provider: &extract_provider_label(&e),
                        model: req.model,
                        failed_providers: &failed,
                        is_stream: true,
                        is_all_providers_failed,
                    },
                    format!("router.chat_stream failed: {e}"),
                );
                return Err(e);
            }
        };
        return chat_stream_response(
            StreamResponseContext {
                provider_name: provider.name(),
                model: req.model,
                attempts,
                start,
                stats: state.usage.clone(),
                expose_upstream_details: state.expose_upstream_details,
                ticket,
            },
            output,
        );
    }

    // The router already settled the rate-limit ticket for a JSON answer;
    // dropping it here releases the concurrency slot.
    let (output, attempts, served_by, _ticket) =
        match state.router.chat_complete(&model_cfg, &req).await {
            Ok(t) => t,
            Err(e) => {
                let failed = extract_failed_providers(&e);
                let is_all_providers_failed = matches!(
                    e,
                    ProxyError::AllProvidersFailed { .. }
                        | ProxyError::AllProvidersCoolingDown { .. }
                        | ProxyError::RouterBadRequest { .. }
                );
                emit_all_providers_failed_warn(&e, req.model, false);
                record_errored(
                    &state.usage,
                    &start,
                    ErroredRequest {
                        provider: &extract_provider_label(&e),
                        model: req.model,
                        failed_providers: &failed,
                        is_stream: false,
                        is_all_providers_failed,
                    },
                    format!("router.chat_complete failed: {e}"),
                );
                return Err(e);
            }
        };
    let provider_label = served_by.unwrap_or_else(|| model_cfg.primary.clone());
    let failed_providers = filter_failed_providers_for(&attempts, &provider_label);

    let mut value = match output {
        ChatOutput::Json(v) => v,
        ChatOutput::Stream(_) => {
            record_errored(
                &state.usage,
                &start,
                ErroredRequest {
                    provider: &provider_label,
                    model: req.model,
                    failed_providers: &failed_providers,
                    is_stream: false,
                    is_all_providers_failed: false,
                },
                "non-streaming provider returned a stream".into(),
            );
            return Err(ProxyError::Internal(
                "non-streaming provider returned a stream".into(),
            ));
        }
    };
    // Model echo, mirroring the Messages and Responses paths: the client
    // asked for a client-facing name, the upstream answered with whatever
    // its `model_rewrite` produced.
    if let Some(obj) = value.as_object_mut() {
        obj.insert(
            "model".to_string(),
            serde_json::Value::String(req.model.to_string()),
        );
    }

    let usage = StreamUsage::from_chat_usage_value(&value["usage"]);
    let has_usage = usage != StreamUsage::default();
    let headers = finalize_nonstream_success(
        state,
        &start,
        req.model,
        &provider_label,
        has_usage.then_some(usage),
        &attempts,
    );
    Ok((StatusCode::OK, headers, Json(value)).into_response())
}
/// The client-facing Jev / TypeSafe System One route
/// (`POST /v1/systemone`).
///
/// Same split as [`chat_completions_handler`]: the inner handler works
/// with [`ProxyError`], and this wrapper renders every failure in the
/// System One envelope (`SystemOneError`), which also owns the
/// `expose_upstream_details` sanitization for this route.
async fn systemone_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    SystemOneJson(raw): SystemOneJson<serde_json::Value>,
) -> std::result::Result<Response, SystemOneError> {
    let client_session = crate::extractor::client_session_of(&headers);
    systemone_inner(&state, raw, client_session, &headers)
        .await
        .map_err(|e| SystemOneError::new(e, state.expose_upstream_details))
}

/// Serve one `/v1/systemone` request.
///
/// The route is a **passthrough**: the client's raw JSON travels to a
/// provider that speaks the protocol, and the response body returned to the
/// client is the upstream's own JSON, unmodified. In particular the
/// response `model` is **not** echoed back as the client-facing name: the
/// System One field is the model that answered (documented as the resolved
/// versioned id), which clients log and pin thresholds against.
async fn systemone_inner(
    state: &AppState,
    raw: serde_json::Value,
    client_session: Option<String>,
    headers: &HeaderMap,
) -> Result<Response> {
    let start = StartedAt::now();
    let req = SystemOneInbound::from_raw(&raw, client_session, headers)?;

    let model_cfg = match state.router.find_model(req.model) {
        Some(c) => c.clone(),
        None => {
            tracing::info!(
                model = %req.model,
                provider = "unknown",
                "request started"
            );
            record_errored(
                &state.usage,
                &start,
                ErroredRequest {
                    provider: "<router>",
                    model: req.model,
                    failed_providers: &[],
                    is_stream: false,
                    is_all_providers_failed: false,
                },
                format!("unknown model: {}", req.model),
            );
            return Err(ProxyError::BadRequest(format!(
                "unknown model: {}",
                req.model
            )));
        }
    };

    tracing::info!(
        model = %req.model,
        provider = %model_cfg.primary,
        "request started"
    );

    let (output, attempts, served_by, _ticket) =
        match state.router.systemone_complete(&model_cfg, &req).await {
            Ok(t) => t,
            Err(e) => {
                let failed = extract_failed_providers(&e);
                let is_all_providers_failed = matches!(
                    e,
                    ProxyError::AllProvidersFailed { .. }
                        | ProxyError::AllProvidersCoolingDown { .. }
                        | ProxyError::RouterBadRequest { .. }
                );
                emit_all_providers_failed_warn(&e, req.model, false);
                record_errored(
                    &state.usage,
                    &start,
                    ErroredRequest {
                        provider: &extract_provider_label(&e),
                        model: req.model,
                        failed_providers: &failed,
                        is_stream: false,
                        is_all_providers_failed,
                    },
                    format!("router.systemone_complete failed: {e}"),
                );
                return Err(e);
            }
        };
    let provider_label = served_by.unwrap_or_else(|| model_cfg.primary.clone());

    let num = |v: &serde_json::Value| v.as_u64().and_then(|n| u32::try_from(n).ok());
    let usage = StreamUsage {
        input_tokens: num(&output["usage"]["input_tokens"]),
        output_tokens: num(&output["usage"]["output_tokens"]),
        ..StreamUsage::default()
    };
    let has_usage = usage != StreamUsage::default();
    let headers = finalize_nonstream_success(
        state,
        &start,
        req.model,
        &provider_label,
        has_usage.then_some(usage),
        &attempts,
    );
    Ok((StatusCode::OK, headers, Json(output)).into_response())
}

/// Pair a monotonic `Instant` (for elapsed math) with the
/// wall-clock `Timestamp` captured at the same moment. Never derive
/// wall-clock from `Instant` (NTP corrections and host suspend/resume
/// would corrupt it). Capturing the pair once prevents reading
/// `elapsed()` twice — once for `started_at`, once for `elapsed_ms`
/// — which would allow `started_at + elapsed_ms > ended_at`. The
/// pair is consumed by reference, so the monotonic read happens
/// exactly once per record.
#[derive(Copy, Clone, Debug)]
pub(crate) struct StartedAt {
    pub instant: Instant,
    pub wall: Timestamp,
}

impl StartedAt {
    pub fn now() -> Self {
        // Capture wall-clock before the Instant so `wall` is the
        // first observable timestamp — never behind `ended_at`.
        let wall = Timestamp::now();
        let instant = Instant::now();
        Self { instant, wall }
    }

    /// Wall-clock start of the request. Never derived from `Instant`;
    /// this is the snapshot taken at entry.
    pub fn started_at(&self) -> Timestamp {
        self.wall
    }

    /// Milliseconds since `started_at`. Read `elapsed` exactly once
    /// so `started_at + elapsed_ms == ended_at` (modulo
    /// the `as u64` truncation, which is the only acceptable
    /// rounding). Callers MUST NOT call this more than once per record.
    pub fn elapsed_ms(&self) -> u64 {
        self.instant.elapsed().as_millis() as u64
    }
}

fn parse_failed_providers(attempts: &[crate::router::RouteStep]) -> Vec<String> {
    attempts
        .iter()
        .map(crate::router::RouteStep::render)
        .collect()
}

/// Like [`parse_failed_providers`] but drops any attempt against the
/// provider that ultimately served the request. This is the
/// `UsageRecord.failed_providers` view of the chain — it keeps **all**
/// history including local skips (cooldown / model_unmapped), so an
/// `/admin/usage` row explains where the fallback came from even when
/// every skipped provider was a no-request skip. Third-party policy:
/// "`UsageRecord.failed_providers` -- all history except `served_by`
/// (no `is_upstream_failure()` filter -- `LocalSkip` counts too)".
///
/// This is deliberately a SEPARATE filter from
/// [`crate::router::format_attempts_header`] (which is
/// upstream-only, for the `x-llmproxy-failed-providers` response
/// header). The two filters — the header's inside
/// `router::format_attempts_header` and the `UsageRecord`
/// `provider() != served_by` filter inlined at the `record_errored`
/// call site — intentionally do not share one `filter_*` function:
/// different semantics, different abstractions.

const FAILED_PROVIDERS_HEADER: &str = "x-llmproxy-failed-providers";

/// Two deliberate views of the fallback history: the third-party response
/// header carries real upstream failures only (and excludes the serving
/// provider), while Messages/Responses streaming and `UsageRecord` keep
/// full history minus the serving provider.
enum FailedProvidersView<'a> {
    UpstreamOnly {
        attempts: &'a [crate::router::RouteStep],
        served_by: &'a str,
    },
    HistoryExcludingServing(&'a [String]),
}

fn failed_providers_header_value(
    expose_upstream_details: bool,
    view: FailedProvidersView<'_>,
) -> Option<axum::http::HeaderValue> {
    if !expose_upstream_details {
        return None;
    }
    let rendered = match view {
        FailedProvidersView::UpstreamOnly { attempts, served_by } => {
            crate::router::format_attempts_header(attempts, Some(served_by))?
        }
        FailedProvidersView::HistoryExcludingServing(labels) => {
            if labels.is_empty() {
                return None;
            }
            labels.join(",")
        }
    };
    rendered.parse::<axum::http::HeaderValue>().ok()
}

fn insert_failed_providers_header(
    headers: &mut HeaderMap,
    expose_upstream_details: bool,
    view: FailedProvidersView<'_>,
) {
    if let Some(value) = failed_providers_header_value(expose_upstream_details, view) {
        headers.insert(FAILED_PROVIDERS_HEADER, value);
    }
}

fn finalize_nonstream_success(
    state: &AppState,
    start: &StartedAt,
    model: &str,
    provider_label: &str,
    usage: Option<StreamUsage>,
    attempts: &[crate::router::RouteStep],
) -> HeaderMap {
    let failed_providers = filter_failed_providers_for(attempts, provider_label);
    let total_tokens = UsageRecord::compute_total_tokens(usage.as_ref());
    let elapsed_ms = start.elapsed_ms();
    state.usage.record(UsageRecord {
        started_at: start.started_at(),
        ended_at: Timestamp::now(),
        elapsed_ms,
        provider: provider_label.to_string(),
        model: model.to_string(),
        stream: false,
        outcome: Outcome::Success,
        usage,
        failed_providers,
        total_tokens,
    });
    log_request_completed(model, provider_label, false, elapsed_ms, attempts);
    let mut headers = HeaderMap::new();
    insert_failed_providers_header(
        &mut headers,
        state.expose_upstream_details,
        FailedProvidersView::UpstreamOnly {
            attempts,
            served_by: provider_label,
        },
    );
    headers
}

fn filter_failed_providers_for(
    attempts: &[crate::router::RouteStep],
    served_by: &str,
) -> Vec<String> {
    attempts
        .iter()
        .filter(|s| s.provider() != served_by)
        .map(crate::router::RouteStep::render)
        .collect()
}

/// Per-provider failure labels from a router-level error, for the
/// `/admin/usage` row written by `record_errored` for the `<router>`
/// provider. Mirrors the response-header path
/// (`ProxyError::failed_providers_header` → `x-llmproxy-failed-providers`)
/// but keeps the structured Vec the record needs. All three
/// router-terminal variants carry `attempts` and must surface them
/// here so the `UsageRecord.failed_providers` rollup sees the full
/// chain.
fn extract_failed_providers(e: &ProxyError) -> Vec<String> {
    match e {
        ProxyError::AllProvidersFailed { attempts, .. } => parse_failed_providers(attempts),
        ProxyError::AllProvidersCoolingDown { attempts, .. } => parse_failed_providers(attempts),
        ProxyError::RouterBadRequest { attempts, .. } => parse_failed_providers(attempts),
        _ => Vec::new(),
    }
}

/// Pick the `UsageRecord.provider` label for the row that
/// `record_errored` writes on the `<router>` terminal path:
///
/// - `AllProvidersFailed` → the **last** `RouteStep::Failed.provider`
///   in the chain. This is the provider whose upstream error the
///   caller will see in the response body; surfacing it as the row's
///   `provider` lets `/admin/usage?group_by=provider` attribute the
///   error correctly instead of dumping every all-failed row into the
///   synthetic `<router>` bucket.
/// - `AllProvidersCoolingDown` and `RouterBadRequest` → `"<router>"`.
///   Both variants have zero real upstream calls (cooldown skips and
///   model-rewrite misses respectively); using `last_failed_provider`
///   would fall back to `None` and we'd be tempted to substitute
///   `model_cfg.primary` — that would lie, because primary was never
///   *tried* in either case. `<router>` correctly says "the router
///   decided this request was unsendable".
///
/// Returns `Cow<'static, str>` so the `Failed` case can borrow from
/// the `attempts` slice (no allocation) while the literal `"<router>"`
/// stays `Cow::Borrowed` (also no allocation).
fn extract_provider_label(e: &ProxyError) -> String {
    match e {
        ProxyError::AllProvidersFailed { attempts, .. } => {
            crate::router::last_failed_provider(attempts)
                .expect("AllProvidersFailed.attempts must contain at least one Failed step")
                .to_string()
        }
        ProxyError::AllProvidersCoolingDown { .. } | ProxyError::RouterBadRequest { .. } => {
            "<router>".to_string()
        }
        _ => "<router>".to_string(),
    }
}

/// Emit the single terminal-state `WARN all providers failed` log line
/// for the three router-terminal error variants. Centralized so the
/// stream and complete paths emit the same shape, and so callers can
/// pass `is_all_providers_failed = true` to suppress the redundant
/// `request recorded as Errored` WARN in `record_errored`.
///
/// `fail_reason` is derived from the `attempts` chain (see
/// `router::derive_fail_reason`): `upstream` if any real upstream
/// failure fired, else `cooldown` if every entry was a cooldown skip,
/// `model_skip` if every entry was `ModelUnmapped` (the
/// `RouterBadRequest` case always lands here), or `mixed` for a chain
/// holding both skip classes with no upstream attempt (possible for
/// `AllProvidersCoolingDown`). An empty `AllProvidersCoolingDown`
/// chain (no steps to classify) defaults to `cooldown`.
///
/// `last_error` is only attached when `fail_reason = upstream`; for
/// `cooldown` / `model_skip` there's no real upstream body to log, so
/// the field is absent (the schema contract).
fn emit_all_providers_failed_warn(e: &ProxyError, model: &str, is_stream: bool) {
    let (attempts, fail_reason) = match e {
        ProxyError::AllProvidersFailed { attempts, .. } => {
            let reason = crate::router::derive_fail_reason(attempts)
                .map(|r| r.to_string())
                .unwrap_or_else(|| "upstream".to_string());
            (attempts.as_slice(), reason)
        }
        ProxyError::AllProvidersCoolingDown { attempts, .. } => {
            // Derive from the carried skip chain: any upstream `Failed`
            // wins (unlikely here since the all-cooldown terminal is
            // reached after skips), both skip classes → `mixed`,
            // all cooldown → `cooldown`. An empty chain (empty model
            // chain or the admin `select_provider` path) has no steps
            // to classify, so it defaults to `cooldown`: "AllProvidersCoolingDown
            // + empty attempts defaults to cooldown, no upstream attempt
            // information".
            let reason = crate::router::derive_fail_reason(attempts)
                .unwrap_or(crate::router::FailReason::Cooldown);
            (attempts.as_slice(), reason.to_string())
        }
        ProxyError::RouterBadRequest { attempts, .. } => {
            // model_rewrite excluded every chain entry — by construction
            // this branch contains only `ModelUnmapped` steps, so the
            // fail_reason derivation is constant. We still call
            // `derive_fail_reason` so future schema additions don't
            // silently drift; the result is asserted to be
            // `model_skip` to catch that drift in tests.
            let reason = crate::router::derive_fail_reason(attempts)
                .map(|r| r.to_string())
                .unwrap_or_else(|| "model_skip".to_string());
            (attempts.as_slice(), reason)
        }
        // Non-terminal errors should never reach here; ignore.
        _ => return,
    };
    // `format_attempts` returns `None` for an empty chain, so the
    // `failed_providers=` field stays absent on the not-a-real-chain
    // edge (empty model chain, admin select_provider) — the
    // Option-absent convention.
    let summary = format_attempts(attempts);
    if fail_reason == "upstream" {
        // Sanitize the body for the log field. After the
        // `last_failed_body` signature change (returns `Option<&str>`),
        // the caller pays the `summarize_for_log` alloc + scan only
        // when the field will actually be emitted (i.e. here, in the
        // `fail_reason = upstream` arm).
        let last_error = crate::router::last_failed_body(attempts)
            .map(|b| crate::util::summarize_for_log(b, "<empty error message>"))
            .unwrap_or_else(|| "<empty error message>".to_string());
        match summary {
            Some(s) => {
                tracing::warn!(
                    model = %model,
                    stream = is_stream,
                    failed_providers = %s,
                    fail_reason = %fail_reason,
                    last_error = %last_error,
                    "all providers failed"
                );
            }
            None => {
                tracing::warn!(
                    model = %model,
                    stream = is_stream,
                    fail_reason = %fail_reason,
                    last_error = %last_error,
                    "all providers failed"
                );
            }
        }
    } else if let Some(s) = summary {
        tracing::warn!(
            model = %model,
            stream = is_stream,
            failed_providers = %s,
            fail_reason = %fail_reason,
            "all providers failed"
        );
    } else {
        tracing::warn!(
            model = %model,
            stream = is_stream,
            fail_reason = %fail_reason,
            "all providers failed"
        );
    }
}

/// Every non-streaming `?` path records before propagating. An
/// upstream that returns a stream (or malformed JSON) when the
/// client asked for JSON must still leave a row in `/admin/usage`,
/// so the row count matches the request count. This helper writes
/// an `Outcome::Errored` row at every such site. `is_stream` mirrors
/// the client's `stream` flag so a failed *streaming* request isn't
/// mislabeled as non-streaming.
///
/// `is_all_providers_failed` is the suppression flag for the
/// terminal-state WARN — `messages_handler`'s three all-failed paths
/// already emit their own `all providers failed ... fail_reason=...`
/// WARN before calling this helper. When that flag is `true`, this
/// helper only writes the `UsageRecord` (still required for the
/// `/admin/usage` rollups) and skips the redundant WARN emission.
struct ErroredRequest<'a> {
    provider: &'a str,
    model: &'a str,
    failed_providers: &'a [String],
    is_stream: bool,
    is_all_providers_failed: bool,
}

fn record_errored(
    stats: &UsageStats,
    start: &StartedAt,
    request: ErroredRequest<'_>,
    reason: String,
) {
    let ErroredRequest {
        provider,
        model,
        failed_providers,
        is_stream,
        is_all_providers_failed,
    } = request;
    stats.record(UsageRecord {
        started_at: start.started_at(),
        ended_at: Timestamp::now(),
        elapsed_ms: start.elapsed_ms(),
        provider: provider.to_string(),
        model: model.to_string(),
        stream: is_stream,
        outcome: Outcome::Errored,
        usage: None,
        failed_providers: failed_providers.to_vec(),
        total_tokens: 0,
    });
    // Suppression: when the caller (messages_handler Err arm) has
    // already emitted an `all providers failed` WARN, this WARN is
    // redundant and would double-line the same terminal event.
    if is_all_providers_failed {
        return;
    }
    // Run the upstream body through `summarize_for_log` to keep multi-KB
    // Cloudflare pages out of the log (raw `reason = %reason` would emit
    // `status=503, body=<full Cloudflare page>` for a hundred-KiB HTML
    // page).
    let reason_summary = crate::util::summarize_for_log(&reason, "<empty error message>");
    // Field name `stream=` (not `is_stream=`) — keeps the operator's
    // `grep stream=` query consistent with every other log line
    // emitted by `messages_handler`.
    tracing::warn!(
        provider,
        model,
        stream = is_stream,
        reason = %reason_summary,
        "request recorded as Errored"
    );
}

/// Render the attempt chain as `provider1:kind1,provider2:kind2` for
/// use as a tracing field. Returns `None` when the chain is empty —
/// the caller should skip the `failed_providers=` field entirely
/// (the `Option`-absent convention) rather than emit a field with an
/// empty value. Callers that need both the log field and the header
/// derive both from a single render via
/// [`router::format_attempts_header`] or by calling this once and
/// reusing the result.
pub fn format_attempts(attempts: &[crate::router::RouteStep]) -> Option<String> {
    if attempts.is_empty() {
        return None;
    }
    Some(
        attempts
            .iter()
            .map(crate::router::RouteStep::render)
            .collect::<Vec<_>>()
            .join(","),
    )
}

// ---------------------------------------------------------------------------
// Non-streaming terminal log line — shared by the Messages and Responses
// routes so the operator vocabulary stays identical regardless of which
// client protocol the request came in on.
//
// Option-absent convention: `failed_providers=` appears only when
// the chain recorded something (a fallback that didn't happen must leave no
// line-wide noise), and `last_error=` only when a real upstream fired — it
// carries the sanitized body of the last upstream failure so the completion
// line reads as a closed loop ("fell back to backup because primary returned
// THIS"). A chain made only of local skips has no body to quote.
//
// Hot-path short-circuit: on the dominant
// traffic shape `attempts` is empty, and both `format_attempts` (a
// Vec<String> + join) and `last_failed_body` (a sanitize scan) would produce
// values the empty-chain arm discards. Skip them.
fn log_request_completed(
    model: &str,
    provider: &str,
    stream: bool,
    elapsed_ms: u64,
    attempts: &[crate::router::RouteStep],
) {
    if attempts.is_empty() {
        tracing::info!(
            model,
            provider = %provider,
            stream,
            elapsed_ms,
            "request completed"
        );
        return;
    }
    let summary = format_attempts(attempts);
    let last_error = crate::router::last_failed_body(attempts)
        .map(|body| crate::util::summarize_for_log(body, "<empty error message>"));
    match (summary, last_error) {
        (Some(s), Some(err)) => {
            tracing::info!(
                model,
                provider = %provider,
                stream,
                elapsed_ms,
                failed_providers = %s,
                last_error = %err,
                "request completed"
            );
        }
        (Some(s), None) => {
            tracing::info!(
                model,
                provider = %provider,
                stream,
                elapsed_ms,
                failed_providers = %s,
                "request completed"
            );
        }
        (None, _) => {
            tracing::info!(
                model,
                provider = %provider,
                stream,
                elapsed_ms,
                "request completed"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming log helpers.
//
// All three consume the same `(model, provider, elapsed_ms)` core and only
// vary in which optional fields they emit, so the vocabulary stays stable
// across the three terminal events:
//   * `log_streaming_fallback` — emitted at `stream_response` start when
//     the router had to skip / fail providers before settling on the
//     serving one. Only fires when `failed` is non-empty: fallback that
//     didn't happen has no log to leave behind.
//   * `log_streaming_completed` — emitted at `MappedStream::finalize`
//     when the stream terminated cleanly (`Ready(None)`).
//   * `log_streaming_aborted` — emitted at `MappedStream::finalize`
//     when the stream terminated with an upstream error
//     (`Ready(Some(Err))`) OR with a contract violation.
//
// Token fields never appear on any streaming terminal log; only
// `request completed` (non-streaming) carries them.
fn log_streaming_fallback(
    model: &str,
    provider: &str,
    elapsed_ms: u64,
    failed: &[crate::router::RouteStep],
) {
    // A fallback that didn't happen has no log line. Otherwise we'd emit
    // `failed_providers=` with an empty value, which is log noise.
    let summary = match format_attempts(failed) {
        Some(s) => s,
        None => return,
    };
    // `last_error` only meaningful when at least one upstream actually
    // fired — mirrors the `fail_reason=upstream` rule from the
    // non-streaming terminal line. Caller summarizes only when the
    // field will actually be emitted (zero-cost when absent).
    let last_error = crate::router::last_failed_body(failed)
        .map(|b| crate::util::summarize_for_log(b, "<empty error message>"));
    if let Some(err) = last_error {
        tracing::info!(
            model = %model,
            provider = %provider,
            stream = true,
            elapsed_ms,
            failed_providers = %summary,
            last_error = %err,
            "streaming fallback"
        );
    } else {
        tracing::info!(
            model = %model,
            provider = %provider,
            stream = true,
            elapsed_ms,
            failed_providers = %summary,
            "streaming fallback"
        );
    }
}

fn log_streaming_completed(model: &str, provider: &str, elapsed_ms: u64) {
    // §A.3 lock: completed never carries `failed_providers` or
    // tokens. The replay of `failed_providers` on the response header
    // is the source of truth for which providers were skipped before
    // the stream started.
    tracing::info!(
        model = %model,
        provider = %provider,
        stream = true,
        elapsed_ms,
        "streaming completed"
    );
}

fn log_streaming_aborted(
    model: &str,
    provider: &str,
    elapsed_ms: u64,
    reason: crate::router::AbortReason,
) {
    match reason {
        crate::router::AbortReason::UpstreamError => {
            tracing::info!(
                model = %model,
                provider = %provider,
                stream = true,
                elapsed_ms,
                "streaming aborted (upstream error)"
            );
        }
        crate::router::AbortReason::ContractViolation => {
            tracing::info!(
                model = %model,
                provider = %provider,
                stream = true,
                elapsed_ms,
                "streaming aborted (contract violation)"
            );
        }
    }
}

struct StreamResponseContext<'a> {
    provider_name: &'a str,
    model: &'a str,
    attempts: Vec<crate::router::RouteStep>,
    start: StartedAt,
    stats: UsageStats,
    expose_upstream_details: bool,
    ticket: Option<RateTicket>,
}

fn stream_response(
    context: StreamResponseContext<'_>,
    output: ProviderOutput,
    review: Option<crate::auto_mode::ReviewPlan>,
) -> Response {
    let StreamResponseContext {
        provider_name,
        model,
        attempts,
        start,
        stats,
        expose_upstream_details,
        ticket,
    } = context;
    // Even when the router returns Ok with a non-Stream output
    // (a provider that ignores `stream` mode and hands back JSON),
    // the 500 guard MUST record a row — otherwise the request vanishes
    // from /admin/usage (every error path leaves a row). Compute
    // failed_providers up-front so both the error row
    // and the success stream path can share it.
    //
    // `provider_name` is the serving provider (router.stream
    // succeeded on it). Drop any attempt against the same provider
    // before writing the row / building the response header. Local
    // skips remain -- the row keeps full-history (third-party policy).
    let failed_providers = filter_failed_providers_for(&attempts, provider_name);
    let ProviderOutput::Stream(stream) = output else {
        // Settle the ticket with the usage the Json output carries —
        // the same figure the complete path settles from. The request
        // did reach the upstream, so the pre-flight estimate should
        // reflect what it actually cost; absent usage fields settle to
        // 0, which keeps the estimate charged (the conservative
        // direction). Dropping the ticket releases the concurrency
        // slot either way.
        if let Some(t) = ticket {
            t.settle(crate::router::Router::extract_output_usage_total(&output));
        }
        // Contract-violation branch (router returned
        // `ProviderOutput::Json` for a `stream:true` request). The
        // request started line was already emitted in
        // `messages_handler`; this site must NOT emit
        // `streaming fallback` / `streaming completed` (we never
        // reached the streaming path) — instead emit `streaming aborted
        // (contract violation)` paired with an `ERROR` so operators can
        // see the upstream misbehaviour, and `record_errored` writes the
        // row with `is_all_providers_failed = false` so
        // `tests/server.rs::admin_usage_records_errored_when_stream_response_guard_fires`
        // keeps passing.
        log_streaming_aborted(
            model,
            provider_name,
            start.elapsed_ms(),
            crate::router::AbortReason::ContractViolation,
        );
        tracing::error!(
            provider = %provider_name,
            model = %model,
            elapsed_ms = start.elapsed_ms(),
            "streaming request returned non-stream output"
        );
        record_errored(
            &stats,
            &start,
            ErroredRequest {
                provider: provider_name,
                model,
                failed_providers: &failed_providers,
                is_stream: true,
                is_all_providers_failed: false,
            },
            "stream_response: provider returned non-Stream output".to_string(),
        );
        return ProxyError::Internal("expected stream output".into()).into_response();
    };

    let inner: Pin<Box<dyn Stream<Item = std::result::Result<Bytes, ProxyError>> + Send>> =
        Box::into_pin(stream);

    // Emit the streaming fallback snapshot BEFORE writing the response
    // headers / wrapping the inner stream. Doing it here keeps log order
    // = wire order (header → first byte → … → done) so operators see
    // the fallback context before the first SSE event. Helper is no-op
    // when `attempts` is empty (the `Option`-absent convention) — no
    // `failed_providers=` empty-string noise on the happy path.
    log_streaming_fallback(model, provider_name, start.elapsed_ms(), &attempts);

    let mut resp_headers = HeaderMap::new();
    insert_failed_providers_header(
        &mut resp_headers,
        expose_upstream_details,
        FailedProvidersView::HistoryExcludingServing(&failed_providers),
    );

    // The review wrapper sits between the provider stream and
    // MappedStream: it parks the stream on the `message_delta` frame,
    // runs the classifier across the reassembled tool calls, and
    // patches `delta.safeguard_results` into the held frame before
    // releasing it. It takes over the rate-limit ticket — the settle
    // happens at interception time (the delta carries the stream's
    // usage) because MappedStream downstream would only see the delta
    // bytes after the whole classifier delay. MappedStream therefore
    // gets no ticket and only writes the usage row.
    let (inner, mapped_ticket) = match review {
        Some(plan) => {
            let wrapped = AutoModeReviewStream::new(inner, plan, ticket);
            (
                Box::into_pin(Box::new(wrapped))
                    as Pin<Box<dyn Stream<Item = std::result::Result<Bytes, ProxyError>> + Send>>,
                None,
            )
        }
        None => (inner, ticket),
    };

    let body = Body::from_stream(MappedStream::new(MappedStreamInit {
        provider_name,
        model,
        inner,
        start,
        stats,
        failed_providers, // moved into the stream wrapper
        expose_upstream_details,
        ticket: mapped_ticket, // settles the TPM estimate at the terminal frame
    }));

    let mut resp = Response::new(body);
    let h = resp.headers_mut();
    h.insert(
        "content-type",
        "text/event-stream; charset=utf-8".parse().unwrap(),
    );
    h.insert("cache-control", "no-cache".parse().unwrap());
    h.insert("x-accel-buffering", "no".parse().unwrap());
    h.extend(resp_headers);
    resp
}

trait StreamUsageScan {
    fn observe(&mut self, bytes: &Bytes);
    fn saw_error(&self) -> bool;
    fn finalize(self) -> StreamUsage;
}

impl StreamUsageScan for UsageScanner {
    fn observe(&mut self, bytes: &Bytes) {
        UsageScanner::observe(self, bytes);
    }

    fn saw_error(&self) -> bool {
        UsageScanner::saw_error(self)
    }

    fn finalize(self) -> StreamUsage {
        UsageScanner::finalize(self)
    }
}

impl StreamUsageScan for ResponsesUsageScanner {
    fn observe(&mut self, bytes: &Bytes) {
        ResponsesUsageScanner::observe(self, bytes);
    }

    fn saw_error(&self) -> bool {
        ResponsesUsageScanner::saw_error(self)
    }

    fn finalize(self) -> StreamUsage {
        ResponsesUsageScanner::finalize(self)
    }
}

impl StreamUsageScan for ChatUsageScanner {
    fn observe(&mut self, bytes: &Bytes) {
        ChatUsageScanner::observe(self, bytes);
    }

    fn saw_error(&self) -> bool {
        ChatUsageScanner::saw_error(self)
    }

    fn finalize(self) -> StreamUsage {
        ChatUsageScanner::finalize(self)
    }
}

#[derive(Clone, Copy)]
enum StreamEnd {
    Completed,
    UpstreamError,
}

/// Shared accounting and terminal work for the three streaming wrappers.
///
/// Dropping a recorder without finalizing is the client-disconnect path:
/// no row and no terminal log are written, while the ticket (if any)
/// drops to release its concurrency permit.
struct StreamRecorder<S> {
    provider: String,
    model: String,
    start: StartedAt,
    stats: UsageStats,
    failed_providers: Vec<String>,
    scanner: Option<S>,
    ticket: Option<RateTicket>,
}

impl<S: StreamUsageScan> StreamRecorder<S> {
    fn new(
        provider: &str,
        model: &str,
        start: StartedAt,
        stats: UsageStats,
        failed_providers: Vec<String>,
        scanner: S,
        ticket: Option<RateTicket>,
    ) -> Self {
        Self {
            provider: provider.to_string(),
            model: model.to_string(),
            start,
            stats,
            failed_providers,
            scanner: Some(scanner),
            ticket,
        }
    }

    fn provider(&self) -> &str {
        &self.provider
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn observe(&mut self, bytes: &Bytes) {
        if let Some(scanner) = self.scanner.as_mut() {
            scanner.observe(bytes);
        }
    }

    fn scanner(&self) -> Option<&S> {
        self.scanner.as_ref()
    }

    fn finalize(&mut self, end: StreamEnd) {
        let Some(scanner) = self.scanner.take() else {
            return;
        };
        let ended_at = Timestamp::now();
        let saw_error = scanner.saw_error();
        let usage = scanner.finalize();
        let total_tokens = UsageRecord::compute_total_tokens(Some(&usage));
        let elapsed_ms = self.start.elapsed_ms();
        let provider = std::mem::take(&mut self.provider);
        let model = std::mem::take(&mut self.model);
        let errored = matches!(end, StreamEnd::UpstreamError) || saw_error;
        // Settle with the same total the usage row carries. A silent
        // stream reports 0, which keeps the pre-charged estimate.
        if let Some(ticket) = self.ticket.take() {
            ticket.settle(total_tokens);
        }
        if errored {
            log_streaming_aborted(
                &model,
                &provider,
                elapsed_ms,
                crate::router::AbortReason::UpstreamError,
            );
        } else {
            log_streaming_completed(&model, &provider, elapsed_ms);
        }
        self.stats.record(UsageRecord {
            started_at: self.start.started_at(),
            ended_at,
            elapsed_ms,
            provider,
            model,
            stream: true,
            outcome: if errored {
                Outcome::Errored
            } else {
                Outcome::Success
            },
            usage: (usage != StreamUsage::default()).then_some(usage),
            failed_providers: std::mem::take(&mut self.failed_providers),
            total_tokens,
        });
    }
}

/// Adapter: wraps a `Result<Bytes, ProxyError>` stream as a
/// `Result<Bytes, std::io::Error>` stream for axum's body. Emits an
/// Anthropic `event: error` SSE chunk before terminating so clients
/// don't see an incomplete body with no signal that something went
/// wrong.
///
/// Also drives a [`UsageScanner`] across the bytes so the
/// `/admin/usage` endpoint can report per-request token counts even
/// when the upstream is an Anthropic-shaped SSE source. Scanner state
/// lives here (not in the upstream provider) so adding a new provider
/// never has to thread a usage channel through the converter layer.
pub(crate) struct MappedStreamInit<'a> {
    provider_name: &'a str,
    model: &'a str,
    inner: Pin<Box<dyn Stream<Item = std::result::Result<Bytes, ProxyError>> + Send>>,
    start: StartedAt,
    stats: UsageStats,
    failed_providers: Vec<String>,
    expose_upstream_details: bool,
    ticket: Option<RateTicket>,
}

pub struct MappedStream {
    inner: Pin<Box<dyn Stream<Item = std::result::Result<Bytes, ProxyError>> + Send>>,
    done: bool,
    /// Whether the in-stream `event: error` may embed the upstream's
    /// own words. `false` replaces them with generic
    /// wording; the log line still carries the full text.
    expose_upstream_details: bool,
    recorder: StreamRecorder<UsageScanner>,
}

impl MappedStream {
    pub(crate) fn new(init: MappedStreamInit<'_>) -> Self {
        let MappedStreamInit {
            provider_name,
            model,
            inner,
            start,
            stats,
            failed_providers,
            expose_upstream_details,
            ticket,
        } = init;
        Self {
            inner,
            done: false,
            expose_upstream_details,
            recorder: StreamRecorder::new(
                provider_name,
                model,
                start,
                stats,
                failed_providers,
                UsageScanner::new(),
                ticket,
            ),
        }
    }
}

impl Stream for MappedStream {
    type Item = std::result::Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.done {
            return Poll::Ready(None);
        }
        match self.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(b))) => {
                self.recorder.observe(&b);
                Poll::Ready(Some(Ok(b)))
            }
            Poll::Ready(Some(Err(e))) => {
                let status = e.status_code().as_u16();
                let detail =
                    crate::util::summarize_for_log(&e.to_string(), "<empty error message>");
                tracing::error!(
                    provider = %self.recorder.provider(),
                    model = %self.recorder.model(),
                    status = %status,
                    error = %detail,
                    "upstream stream error"
                );
                self.recorder.finalize(StreamEnd::UpstreamError);
                self.done = true;
                Poll::Ready(Some(Ok(format_stream_error(
                    &e,
                    self.expose_upstream_details,
                ))))
            }
            Poll::Ready(None) => {
                self.done = true;
                self.recorder.finalize(StreamEnd::Completed);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Encode a [`ProxyError`] as an Anthropic SSE `event: error` chunk.
fn format_stream_error(err: &ProxyError, expose_upstream_details: bool) -> Bytes {
    // Build the SSE error chunk in ONE pass: a single `write!` into a
    // `BytesMut`, then freeze it once. Building a `serde_json::json!`
    // value, formatting it into a String and converting to `Bytes`
    // would allocate and walk the payload several times.
    use std::fmt::Write;
    let mut buf = bytes::BytesMut::with_capacity(96 + err.to_string().len());
    buf.extend_from_slice(b"event: error\ndata: ");
    // The shape mirrors the upstream Anthropic `error` event: a JSON
    // object with `type` and an `error.{type,message}` payload. The
    // message is the Display form of the ProxyError -- unless the
    // deployment hides upstream details, in which case it is the
    // generic wording. Must be JSON-escaped (quotes, backslashes,
    // control chars) so we route through `serde_json::to_string`
    // rather than hand-rolling escaping (which would re-introduce the
    // same alloc cost).
    let inner = serde_json::json!({
        "type": "error",
        "error": {
            "type": "upstream_error",
            "message": err.client_message(expose_upstream_details),
        }
    });
    let _ = write!(&mut buf, "{inner}");
    buf.extend_from_slice(b"\n\n");
    buf.freeze()
}

/// Non-streaming auto mode review: collect every `tool_use` block of
/// the completion, classify them, and write the verdicts into the
/// top-level `safeguard_results` field. An upstream-provided field is
/// left untouched (the upstream's own verdicts win). A response with
/// no tool calls still receives the well-formed entry with an empty
/// verdict map — the client only ever adds entries to it, and an
/// absent field is what its session-pin logic treats as "the platform
/// gave no classification".
async fn inject_nonstreaming_verdicts(
    plan: &crate::auto_mode::ReviewPlan,
    resp: &mut MessagesResponse,
) {
    use crate::anthropic::ResponseBlock;
    use crate::auto_mode::{build_safeguard_results, PendingAction};
    // Only a well-formed upstream verdict (a non-empty array) wins;
    // a null / non-array / empty placeholder is the compat-backend
    // equivalent of an absent field and still gets synthesized.
    let upstream_verdicts = resp
        .extra
        .get("safeguard_results")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|a| !a.is_empty());
    if upstream_verdicts {
        tracing::debug!(
            model = %plan.model_cfg.name,
            mode = %plan.mode.as_str(),
            "auto mode review: upstream safeguard_results present; skipping local review"
        );
        return;
    }
    let actions: Vec<PendingAction> = resp
        .content
        .iter()
        .filter_map(|block| match block {
            ResponseBlock::ToolUse { id, name, input, .. } => Some(PendingAction {
                id: id.clone(),
                name: name.clone(),
                input: input.clone(),
                input_incomplete: false,
            }),
            _ => None,
        })
        .collect();
    let verdicts = plan.start(actions).run().await;
    resp.extra
        .insert("safeguard_results".to_string(), build_safeguard_results(&verdicts));
}

/// The auto mode review wrapper for streaming responses.
///
/// Sits between the provider's SSE stream and [`MappedStream`]. The
/// Anthropic stream ends `… content_block_stop → message_delta →
/// message_stop`, and the client matches `delta.safeguard_results`
/// inside the `message_delta` frame. This wrapper:
///
/// - scans the stream for `content_block_start` / `content_block_delta`
///   / `content_block_stop` events and reassembles every `tool_use`
///   block's JSON arguments;
/// - intercepts the `message_delta` frame — the only frame the verdict
///   field can live in — and releases the rate-limit ticket early: the
///   delta carries the stream's usage, and MappedStream would otherwise
///   settle only after the whole classifier delay;
/// - runs the review across the reassembled calls while the stream is
///   parked, patches the verdicts into the held frame, and releases it
///   together with everything buffered behind it (`message_stop`);
/// - passes an upstream-provided `safeguard_results` through verbatim —
///   the upstream's own verdicts win, no review runs;
/// - never injects into a failed stream: a transport error releases the
///   held frame unpatched before the error propagates (MappedStream
///   appends the terminal `event: error`), and the client fails closed
///   on the unreviewed calls with its local classifier.
///
/// Everything else — `message_start`, prose deltas, `ping` — flows
/// through byte-for-byte; only the held `message_delta` is
/// re-serialized, and only when verdicts are injected.
struct AutoModeReviewStream {
    inner: Pin<Box<dyn Stream<Item = std::result::Result<Bytes, ProxyError>> + Send>>,
    /// Review parameters, captured before the stream started.
    plan: crate::auto_mode::ReviewPlan,
    /// Rate-limit ticket taken over from the router. Settled when the
    /// `message_delta` frame is intercepted; dropped (permit released)
    /// with the wrapper on disconnect.
    ticket: Option<RateTicket>,
    /// Bytes of the SSE event currently being accumulated (terminated
    /// by the blank line between events).
    buffer: bytes::BytesMut,
    /// Bytes ready to hand downstream.
    out: bytes::BytesMut,
    /// Token scanner for the early settle; its figure is the same one
    /// MappedStream's usage row will carry.
    scanner: Option<UsageScanner>,
    /// The `tool_use` block currently being streamed, if any.
    open: Option<OpenToolBlock>,
    /// Reassembled tool calls awaiting a verdict.
    actions: Vec<crate::auto_mode::PendingAction>,
    /// The intercepted `message_delta` frame, held while the review
    /// runs: the raw event text plus its parsed `data` payload.
    held: Option<(String, serde_json::Value)>,
    /// Bytes that arrived while the review ran (`message_stop` and
    /// friends); released right after the held frame.
    post_delta: bytes::BytesMut,
    /// The running review, once the delta is intercepted.
    review: Option<
        Pin<
            Box<
                dyn std::future::Future<
                        Output = Vec<(String, crate::auto_mode::Verdict)>,
                    > + Send,
            >,
        >,
    >,
    /// Verdicts from a completed review, held until the stream proves
    /// it is still alive: a `message_stop` event releases the patched
    /// delta, a transport error releases it unpatched instead. Set
    /// when the review future resolves; cleared by `release_held`.
    pending_verdicts: Option<Vec<(String, crate::auto_mode::Verdict)>>,
    /// A `message_delta` was already intercepted and synthesized for
    /// this response. Multi-delta streams pass every later delta
    /// through verbatim instead of synthesizing a second (empty)
    /// verdict map over the drained action list.
    delta_intercepted: bool,
    /// The inner stream ended; whatever remains is local work only.
    inner_done: bool,
    /// A transport error queued behind the buffered bytes.
    pending_error: Option<ProxyError>,
    finished: bool,
}

/// A `tool_use` content block being reassembled from
/// `input_json_delta` fragments.
struct OpenToolBlock {
    index: u64,
    id: String,
    name: String,
    partial_json: String,
    /// The start block carried `"input": {}`: an empty accumulator at
    /// stop then means a genuine zero-argument call, not truncation.
    started_with_empty_input: bool,
}

/// Whether a raw SSE event is the `message_stop` event (an `event:`
/// line whose trimmed value is `message_stop`, tolerating CRLF).
fn is_message_stop_event(raw: &[u8]) -> bool {
    String::from_utf8_lossy(raw).lines().any(|line| {
        line.trim_end_matches('\r')
            .strip_prefix("event:")
            .is_some_and(|name| name.trim() == "message_stop")
    })
}

impl AutoModeReviewStream {
    fn new(
        inner: Pin<Box<dyn Stream<Item = std::result::Result<Bytes, ProxyError>> + Send>>,
        plan: crate::auto_mode::ReviewPlan,
        ticket: Option<RateTicket>,
    ) -> Self {
        Self {
            inner,
            plan,
            ticket,
            buffer: bytes::BytesMut::new(),
            out: bytes::BytesMut::new(),
            scanner: Some(UsageScanner::new()),
            open: None,
            actions: Vec::new(),
            held: None,
            post_delta: bytes::BytesMut::new(),
            review: None,
            pending_verdicts: None,
            delta_intercepted: false,
            inner_done: false,
            pending_error: None,
            finished: false,
        }
    }

    /// Emit buffered bytes first, then the queued error, then Pending.
    fn flush(&mut self) -> Poll<Option<std::result::Result<Bytes, ProxyError>>> {
        if !self.out.is_empty() {
            return Poll::Ready(Some(Ok(self.out.split().freeze())));
        }
        if let Some(e) = self.pending_error.take() {
            return Poll::Ready(Some(Err(e)));
        }
        Poll::Pending
    }

    /// Split complete SSE events off the buffer and process each.
    ///
    /// Both framings are recognised: a blank line is either `\n\n` (the
    /// shape every Anthropic-compatible backend emits today) or
    /// `\r\n\r\n` (the SSE spec's CRLF form, which some compat
    /// backends actually send). A pure-CRLF stream would otherwise
    /// never drain — every byte would sit in the buffer until the
    /// upstream closed, and the client would get an empty body. The two
    /// terminators are disjoint (`\r\n\r\n` contains no `\n\n`), so the
    /// earliest hit decides which event ends first.
    fn drain_events(&mut self) {
        loop {
            let lf = self.buffer.windows(2).position(|w| w == b"\n\n");
            let crlf = self.buffer.windows(4).position(|w| w == b"\r\n\r\n");
            let (pos, len) = match (lf, crlf) {
                (Some(a), Some(b)) if a <= b => (a, 2),
                (Some(a), None) => (a, 2),
                (_, Some(b)) => (b, 4),
                (None, None) => break,
            };
            let event = self.buffer.split_to(pos + len);
            self.process_event(&event);
        }
    }

    /// Flush a `tool_use` block that never saw its `content_block_stop`
    /// as an unavailable action. Without an explicit entry its id would
    /// be missing from the verdict map, which is the client's session-pin
    /// trigger.
    fn flush_open_action(&mut self) {
        let Some(open) = self.open.take() else {
            return;
        };
        tracing::warn!(
            model = %self.plan.model_cfg.name,
            tool_id = %open.id,
            tool_name = %open.name,
            args_bytes = open.partial_json.len(),
            "auto mode review: tool_use block never received content_block_stop; action will be unavailable"
        );
        self.actions
            .push(crate::auto_mode::PendingAction::unavailable(open.id));
    }

    /// Handle one complete SSE event. Pass-through events are appended
    /// verbatim to `out`; the intercepted delta is not appended at all
    /// (it is released later, patched); events behind a held delta go
    /// to `post_delta` so the frame order survives.
    fn process_event(&mut self, raw: &[u8]) {
        if self.held.is_some() {
            // Once the review has resolved, a `message_stop` proves
            // the stream completed cleanly: release the patched delta
            // now and fall through so the raw `message_stop` event is
            // appended after it (and after anything buffered behind
            // the held frame).
            if self.pending_verdicts.is_some() && is_message_stop_event(raw) {
                let verdicts = self.pending_verdicts.take().expect("checked is_some");
                self.release_held(Some(verdicts));
            } else {
                self.post_delta.extend_from_slice(raw);
                return;
            }
        }
        let text = String::from_utf8_lossy(raw);
        let mut event_name = "";
        let mut data = String::new();
        let mut saw_data = false;
        for line in text.split('\n') {
            let line = line.trim_end_matches('\r');
            // The SSE spec makes the space after the colon optional and
            // joins multiple `data:` lines with newlines.
            if let Some(name) = line.strip_prefix("event:") {
                event_name = name.trim();
            } else if let Some(payload) = line.strip_prefix("data:") {
                let payload = payload.strip_prefix(' ').unwrap_or(payload);
                if saw_data {
                    data.push('\n');
                }
                data.push_str(payload);
                saw_data = true;
            }
        }
        let parsed: Option<serde_json::Value> =
            if data.is_empty() { None } else { serde_json::from_str(&data).ok() };
        match event_name {
            "content_block_start" => {
                if let (Some(v), Some(block)) =
                    (parsed.as_ref(), parsed.as_ref().and_then(|v| v.get("content_block")))
                {
                    if block.get("type").and_then(serde_json::Value::as_str) == Some("tool_use") {
                        // Compat backends may inline the arguments in
                        // the start block instead of `input_json_delta`
                        // fragments (or send `"input": {}` and then
                        // nothing for a zero-argument call): seed the
                        // accumulator from the start block so those
                        // shapes are not misread as truncated input.
                        let (seed, started_empty) = match block.get("input") {
                            Some(v) if v.as_object().is_some_and(|o| o.is_empty()) => {
                                (String::new(), true)
                            }
                            Some(v) if !v.is_null() => {
                                (serde_json::to_string(v).unwrap_or_default(), false)
                            }
                            _ => (String::new(), false),
                        };
                        self.open = Some(OpenToolBlock {
                            index: v.get("index").and_then(serde_json::Value::as_u64).unwrap_or(0),
                            id: block
                                .get("id")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                            name: block
                                .get("name")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                            partial_json: seed,
                            started_with_empty_input: started_empty,
                        });
                    }
                }
            }
            "content_block_delta" => {
                if let (Some(open), Some(v)) = (self.open.as_mut(), parsed.as_ref()) {
                    if v.get("index").and_then(serde_json::Value::as_u64) == Some(open.index) {
                        let delta = v.get("delta");
                        if delta
                            .and_then(|d| d.get("type"))
                            .and_then(serde_json::Value::as_str)
                            == Some("input_json_delta")
                        {
                            if let Some(fragment) = delta
                                .and_then(|d| d.get("partial_json"))
                                .and_then(serde_json::Value::as_str)
                            {
                                open.partial_json.push_str(fragment);
                            }
                        }
                    }
                }
            }
            "content_block_stop" => {
                if let (Some(open), Some(v)) = (self.open.take(), parsed.as_ref()) {
                    if v.get("index").and_then(serde_json::Value::as_u64) == Some(open.index) {
                        let (input, incomplete) = if open.partial_json.is_empty()
                            && open.started_with_empty_input
                        {
                            // Zero-argument call: the start block
                            // carried `input: {}` and no delta
                            // fragments ever arrived.
                            (serde_json::json!({}), false)
                        } else {
                            match serde_json::from_str::<serde_json::Value>(&open.partial_json) {
                                Ok(v) => (v, false),
                                // The arguments never completed (truncated
                                // `partial_json`). Judging a partial
                                // argument list could over- and
                                // under-block; the review answers
                                // `unavailable` for it.
                                Err(error) => {
                                    tracing::warn!(
                                        model = %self.plan.model_cfg.name,
                                        tool_id = %open.id,
                                        tool_name = %open.name,
                                        args_bytes = open.partial_json.len(),
                                        error = %error,
                                        "auto mode review: tool_use arguments did not parse; action will be unavailable"
                                    );
                                    (serde_json::Value::Null, true)
                                }
                            }
                        };
                        self.actions.push(crate::auto_mode::PendingAction {
                            id: open.id,
                            name: open.name,
                            input,
                            input_incomplete: incomplete,
                        });
                    } else {
                        // Index mismatch: put the block back (defensive;
                        // Anthropic streams blocks sequentially).
                        self.open = Some(open);
                    }
                }
            }
            "message_delta" => {
                // Only the first interceptable delta synthesizes: a
                // later delta would re-run the review over the drained
                // action list and emit an empty verdict map (the
                // missing-id shape the client session-pins on). Only
                // object deltas without a well-formed verdict array
                // intercept — a null / non-array / empty
                // `safeguard_results` placeholder counts as absent.
                let intercept = parsed.as_ref().is_some_and(|v| {
                    v.get("delta")
                        .and_then(serde_json::Value::as_object)
                        .is_some_and(|d| {
                            !d.get("safeguard_results")
                                .and_then(serde_json::Value::as_array)
                                .is_some_and(|a| !a.is_empty())
                        })
                }) && !self.delta_intercepted;
                if intercept {
                    let Some(v) = parsed else {
                        unreachable!("intercept requires a parsed value");
                    };
                    // Verdicts are ours to synthesize: park the stream.
                    // Settle the ticket first — the delta's usage block
                    // is the stream's terminal figure, and the wrapper
                    // is the ticket's owner now.
                    self.settle_ticket();
                    self.flush_open_action();
                    tracing::debug!(
                        model = %self.plan.model_cfg.name,
                        mode = %self.plan.mode.as_str(),
                        actions = self.actions.len(),
                        incomplete_actions = self
                            .actions
                            .iter()
                            .filter(|action| action.input_incomplete)
                            .count(),
                        "auto mode review: stream parked on message_delta; classifying"
                    );
                    let actions = std::mem::take(&mut self.actions);
                    let review = self.plan.start(actions).into_future();
                    self.review = Some(review);
                    self.delta_intercepted = true;
                    self.held = Some((text.into_owned(), v));
                    return;
                }
                // Upstream provided its own verdicts, the frame is not
                // an object delta, or an earlier delta was already
                // intercepted: settle the ticket from the scanner and
                // pass the frame through verbatim, no review.
                self.settle_ticket();
                let pass_reason = if self.delta_intercepted {
                    "second_delta"
                } else if parsed
                    .as_ref()
                    .and_then(|v| v.get("delta"))
                    .and_then(serde_json::Value::as_object)
                    .is_none()
                {
                    "non_object_delta"
                } else {
                    "upstream_verdicts"
                };
                tracing::debug!(
                    model = %self.plan.model_cfg.name,
                    mode = %self.plan.mode.as_str(),
                    actions = self.actions.len(),
                    reason = %pass_reason,
                    "auto mode review: message_delta passed through unpatched"
                );
            }
            _ => {}
        }
        self.out.extend_from_slice(raw);
    }

    /// Settle the wrapped rate-limit ticket from the stream scanner.
    /// Idempotent: both the scanner and the ticket are taken on the
    /// first call. Called when the wrapper parks the delta, when an
    /// upstream-provided (or non-object) delta passes through, and at
    /// stream end when no intercepted delta ever arrived — the ticket
    /// must never be dropped unsettled while the scanner holds the
    /// stream's usage.
    fn settle_ticket(&mut self) {
        let Some(t) = self.ticket.take() else {
            return;
        };
        let total = match self.scanner.take() {
            Some(scanner) => UsageRecord::compute_total_tokens(Some(&scanner.finalize())),
            None => 0,
        };
        t.settle(total);
    }

    /// Release the held `message_delta`: with verdicts, patched; without
    /// (upstream frame failure, transport error), verbatim. The bytes
    /// buffered behind it follow.
    fn release_held(&mut self, verdicts: Option<Vec<(String, crate::auto_mode::Verdict)>>) {
        // Any release consumes the verdict question: a stale pending
        // set must never patch a later frame (there is none) or leak
        // into a subsequent release.
        self.pending_verdicts = None;
        let Some((raw, mut data)) = self.held.take() else {
            return;
        };
        let patched = verdicts.and_then(|v| {
            // `intercept` only parks an object delta, but stay
            // defensive: a non-object delta is released verbatim rather
            // than panicking on `Value::index_mut`.
            let delta = data.get_mut("delta")?.as_object_mut()?;
            // A well-formed verdict array wins (keep raw); a null /
            // non-array placeholder is overwritten by the synthesis.
            if delta
                .get("safeguard_results")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|a| !a.is_empty())
            {
                return None;
            }
            delta.insert(
                "safeguard_results".to_string(),
                crate::auto_mode::build_safeguard_results(&v),
            );
            Some(format!("event: message_delta\ndata: {data}\n\n"))
        });
        let bytes = patched.as_deref().unwrap_or(raw.as_str());
        self.out.extend_from_slice(bytes.as_bytes());
        let post = std::mem::take(&mut self.post_delta);
        self.out.extend_from_slice(&post);
    }
}

impl Stream for AutoModeReviewStream {
    type Item = std::result::Result<Bytes, ProxyError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.finished {
            return Poll::Ready(None);
        }
        loop {
            // A running review always gets polled first: completing it
            // unblocks the held frame, which may already be all the
            // output there is.
            if let Some(review) = self.review.as_mut() {
                match review.as_mut().poll(cx) {
                    Poll::Ready(verdicts) => {
                        self.review = None;
                        // Park the verdicts instead of releasing the
                        // patched frame right away: while the inner
                        // stream is merely Pending a transport error
                        // may still arrive, and a failed stream must
                        // never carry synthesized verdicts. The patch
                        // is released by the `message_stop` handling in
                        // `process_event`, at stream end without a
                        // `message_stop`, or dropped (unpatched
                        // release) on an inner error. Drain one ready
                        // inner item first so an error that arrived
                        // while parked wins the race.
                        self.pending_verdicts = Some(verdicts);
                        match self.inner.as_mut().poll_next(cx) {
                            Poll::Ready(Some(Err(e))) => {
                                self.release_held(None);
                                self.pending_error = Some(e);
                                self.inner_done = true;
                                return self.flush();
                            }
                            Poll::Ready(Some(Ok(bytes))) => {
                                if let Some(s) = self.scanner.as_mut() {
                                    s.observe(&bytes);
                                }
                                self.buffer.extend_from_slice(&bytes);
                                self.drain_events();
                                if !self.out.is_empty() {
                                    return Poll::Ready(Some(Ok(self.out.split().freeze())));
                                }
                                continue;
                            }
                            Poll::Ready(None) => {
                                self.inner_done = true;
                                continue;
                            }
                            Poll::Pending => {
                                return self.flush();
                            }
                        }
                    }
                    Poll::Pending => return self.flush(),
                }
            }
            if self.inner_done {
                if !self.buffer.is_empty() {
                    // The upstream ended without a recognised terminator
                    // (an unterminated final event, or a framing this
                    // splitter cannot see): forward the remainder
                    // verbatim rather than dropping it. Behind a held
                    // frame the bytes queue up so the frame order
                    // survives.
                    let rest = self.buffer.split().freeze();
                    if self.held.is_some() {
                        self.post_delta.extend_from_slice(&rest);
                    } else {
                        self.out.extend_from_slice(&rest);
                    }
                }
                if self.pending_verdicts.is_some() {
                    // The review resolved but the stream ended without
                    // a `message_stop`: release the patched delta now
                    // (held is cleared, so the review-restart block
                    // below is skipped).
                    let verdicts = self.pending_verdicts.take().expect("checked is_some");
                    self.release_held(Some(verdicts));
                }
                if self.held.is_some() && self.review.is_none() {
                    // The upstream ended right after the delta without a
                    // `message_stop` (a truncated-but-usable stream): the
                    // actions are complete, run the review now.
                    self.flush_open_action();
                    let actions = std::mem::take(&mut self.actions);
                    let review = self.plan.start(actions).into_future();
                    self.review = Some(review);
                    continue;
                }
                self.settle_ticket();
                // A transport error queued behind the released held
                // frame must surface after the buffered bytes, not be
                // swallowed by the end-of-stream shortcut: bytes first,
                // then the queued error, then end.
                if !self.out.is_empty() {
                    return Poll::Ready(Some(Ok(self.out.split().freeze())));
                }
                if let Some(e) = self.pending_error.take() {
                    self.finished = true;
                    return Poll::Ready(Some(Err(e)));
                }
                self.finished = true;
                return Poll::Ready(None);
            }
            match self.inner.as_mut().poll_next(cx) {
                Poll::Ready(Some(Ok(bytes))) => {
                    if let Some(s) = self.scanner.as_mut() {
                        s.observe(&bytes);
                    }
                    self.buffer.extend_from_slice(&bytes);
                    self.drain_events();
                    if !self.out.is_empty() {
                        return Poll::Ready(Some(Ok(self.out.split().freeze())));
                    }
                    continue;
                }
                Poll::Ready(Some(Err(e))) => {
                    // Release the held frame unpatched first — the client
                    // still gets the real stop_reason and usage — then the
                    // error. MappedStream's error branch appends the
                    // terminal `event: error` frame behind it and flips
                    // the usage row to errored; no injection happens into
                    // a failed stream.
                    self.release_held(None);
                    self.pending_error = Some(e);
                    // Never poll the inner stream again after its
                    // error: `inner_done` routes later polls through
                    // the local flush path (bytes, then the error,
                    // then end).
                    self.inner_done = true;
                    return self.flush();
                }
                Poll::Ready(None) => {
                    self.inner_done = true;
                    continue;
                }
                Poll::Pending => return self.flush(),
            }
        }
    }
}

/// Build the SSE response for a `/v1/responses` stream.
///
/// The Responses twin of [`stream_response`]: same header construction,
/// same `x-llmproxy-failed-providers` view (full history minus the
/// serving provider), same contract-violation guard when a provider
/// returns JSON for a `stream: true` request.
fn responses_stream_response(
    context: StreamResponseContext<'_>,
    output: ResponsesOutput,
) -> Result<Response> {
    let StreamResponseContext {
        provider_name,
        model,
        attempts,
        start,
        stats,
        expose_upstream_details,
        ticket,
    } = context;
    let failed_providers = filter_failed_providers_for(&attempts, provider_name);
    let ResponsesOutput::Stream(stream) = output else {
        if let Some(t) = ticket {
            t.settle(crate::router::Router::extract_responses_usage_total(&output));
        }
        log_streaming_aborted(
            model,
            provider_name,
            start.elapsed_ms(),
            crate::router::AbortReason::ContractViolation,
        );
        tracing::error!(
            provider = %provider_name,
            model = %model,
            elapsed_ms = start.elapsed_ms(),
            "streaming request returned non-stream output"
        );
        record_errored(
            &stats,
            &start,
            ErroredRequest {
                provider: provider_name,
                model,
                failed_providers: &failed_providers,
                is_stream: true,
                is_all_providers_failed: false,
            },
            "responses_stream_response: provider returned non-Stream output".to_string(),
        );
        return Err(ProxyError::Internal("expected stream output".into()));
    };

    let inner: Pin<Box<dyn Stream<Item = std::result::Result<Bytes, ProxyError>> + Send>> =
        Box::into_pin(stream);

    log_streaming_fallback(model, provider_name, start.elapsed_ms(), &attempts);

    let mut resp_headers = HeaderMap::new();
    insert_failed_providers_header(
        &mut resp_headers,
        expose_upstream_details,
        FailedProvidersView::HistoryExcludingServing(&failed_providers),
    );

    let body = Body::from_stream(ResponsesMappedStream::new(MappedStreamInit {
        provider_name,
        model,
        inner,
        start,
        stats,
        failed_providers,
        expose_upstream_details,
        ticket,
    }));

    let mut resp = Response::new(body);
    let h = resp.headers_mut();
    h.insert(
        "content-type",
        "text/event-stream; charset=utf-8".parse().unwrap(),
    );
    h.insert("cache-control", "no-cache".parse().unwrap());
    h.insert("x-accel-buffering", "no".parse().unwrap());
    h.extend(resp_headers);
    Ok(resp)
}

/// The `/v1/responses` twin of [`MappedStream`]: same lifecycle (usage
/// row on clean EOF, errored row plus a synthetic terminal frame on an
/// upstream failure, nothing on client disconnect), a
/// [`ResponsesUsageScanner`] instead of the Anthropic one, and a
/// Responses-shaped synthetic error frame.
struct ResponsesMappedStream {
    inner: Pin<Box<dyn Stream<Item = std::result::Result<Bytes, ProxyError>> + Send>>,
    done: bool,
    expose_upstream_details: bool,
    recorder: StreamRecorder<ResponsesUsageScanner>,
}

impl ResponsesMappedStream {
    fn new(init: MappedStreamInit<'_>) -> Self {
        let MappedStreamInit {
            provider_name,
            model,
            inner,
            start,
            stats,
            failed_providers,
            expose_upstream_details,
            ticket,
        } = init;
        Self {
            inner,
            done: false,
            expose_upstream_details,
            recorder: StreamRecorder::new(
                provider_name,
                model,
                start,
                stats,
                failed_providers,
                ResponsesUsageScanner::new(),
                ticket,
            ),
        }
    }
}

impl Stream for ResponsesMappedStream {
    type Item = std::result::Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.done {
            return Poll::Ready(None);
        }
        match self.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(b))) => {
                self.recorder.observe(&b);
                Poll::Ready(Some(Ok(b)))
            }
            Poll::Ready(Some(Err(e))) => {
                if self
                    .recorder
                    .scanner()
                    .is_some_and(ResponsesUsageScanner::saw_terminal)
                {
                    tracing::debug!(
                        provider = %self.recorder.provider(),
                        model = %self.recorder.model(),
                        error = %crate::util::summarize_for_log(&e.to_string(), "<empty error message>"),
                        "transport error after the terminal event; ending the stream"
                    );
                    self.done = true;
                    self.recorder.finalize(StreamEnd::Completed);
                    return Poll::Ready(None);
                }
                let status = e.status_code().as_u16();
                let detail =
                    crate::util::summarize_for_log(&e.to_string(), "<empty error message>");
                tracing::error!(
                    provider = %self.recorder.provider(),
                    model = %self.recorder.model(),
                    status = %status,
                    error = %detail,
                    "upstream stream error"
                );
                // Read before finalizing takes the scanner.
                let sequence_number = self
                    .recorder
                    .scanner()
                    .map(ResponsesUsageScanner::next_sequence_number)
                    .unwrap_or(0);
                self.recorder.finalize(StreamEnd::UpstreamError);
                self.done = true;
                Poll::Ready(Some(Ok(format_responses_stream_error(
                    &e,
                    self.expose_upstream_details,
                    sequence_number,
                ))))
            }
            Poll::Ready(None) => {
                self.done = true;
                self.recorder.finalize(StreamEnd::Completed);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Encode a [`ProxyError`] as a Responses SSE `error` frame.
///
/// The Responses API has no `message_stop` analogue: a healthy stream
/// ends after its `response.completed` / `response.incomplete` /
/// `response.failed` terminal event. An upstream failure mid-stream
/// therefore has to surface as an `error` event, otherwise the client
/// sees a truncated 200 with no terminal event at all.
fn format_responses_stream_error(
    err: &ProxyError,
    expose_upstream_details: bool,
    sequence_number: u64,
) -> Bytes {
    let payload = json!({
        "type": "error",
        "code": serde_json::Value::Null,
        "message": err.client_message(expose_upstream_details),
        "param": serde_json::Value::Null,
        "sequence_number": sequence_number,
    });
    let mut buf = bytes::BytesMut::with_capacity(96 + err.to_string().len());
    buf.extend_from_slice(b"event: error\ndata: ");
    buf.extend_from_slice(payload.to_string().as_bytes());
    buf.extend_from_slice(b"\n\n");
    buf.freeze()
}

/// Build the SSE response for a `/v1/chat/completions` stream.
///
/// The Chat twin of [`responses_stream_response`]: same header
/// construction, same contract-violation guard when a provider returns
/// JSON for a `stream: true` request. Its `x-llmproxy-failed-providers`
/// header lists upstream failures only, minus the serving provider.
fn chat_stream_response(
    context: StreamResponseContext<'_>,
    output: ChatOutput,
) -> Result<Response> {
    let StreamResponseContext {
        provider_name,
        model,
        attempts,
        start,
        stats,
        expose_upstream_details,
        ticket,
    } = context;
    let failed_providers = filter_failed_providers_for(&attempts, provider_name);
    let ChatOutput::Stream(stream) = output else {
        if let Some(t) = ticket {
            t.settle(crate::router::Router::extract_chat_usage_total(&output));
        }
        log_streaming_aborted(
            model,
            provider_name,
            start.elapsed_ms(),
            crate::router::AbortReason::ContractViolation,
        );
        tracing::error!(
            provider = %provider_name,
            model = %model,
            elapsed_ms = start.elapsed_ms(),
            "streaming request returned non-stream output"
        );
        record_errored(
            &stats,
            &start,
            ErroredRequest {
                provider: provider_name,
                model,
                failed_providers: &failed_providers,
                is_stream: true,
                is_all_providers_failed: false,
            },
            "chat_stream_response: provider returned non-Stream output".to_string(),
        );
        return Err(ProxyError::Internal("expected stream output".into()));
    };

    let inner: Pin<Box<dyn Stream<Item = std::result::Result<Bytes, ProxyError>> + Send>> =
        Box::into_pin(stream);

    log_streaming_fallback(model, provider_name, start.elapsed_ms(), &attempts);

    let mut resp_headers = HeaderMap::new();
    insert_failed_providers_header(
        &mut resp_headers,
        expose_upstream_details,
        FailedProvidersView::UpstreamOnly {
            attempts: &attempts,
            served_by: provider_name,
        },
    );

    let body = Body::from_stream(ChatMappedStream::new(MappedStreamInit {
        provider_name,
        model,
        inner,
        start,
        stats,
        failed_providers,
        expose_upstream_details,
        ticket,
    }));

    let mut resp = Response::new(body);
    let h = resp.headers_mut();
    h.insert(
        "content-type",
        "text/event-stream; charset=utf-8".parse().unwrap(),
    );
    h.insert("cache-control", "no-cache".parse().unwrap());
    h.insert("x-accel-buffering", "no".parse().unwrap());
    h.extend(resp_headers);
    Ok(resp)
}

/// The `/v1/chat/completions` twin of [`MappedStream`]: same lifecycle
/// (usage row on clean EOF, errored row plus a synthetic `error` chunk on
/// an upstream failure, nothing on client disconnect) with a
/// [`ChatUsageScanner`] instead of the Anthropic one.
///
/// Chat has no terminal event besides `data: [DONE]`; a transport error
/// before it is surfaced as one `data: {"error":{…}}` chunk (the shape the
/// OpenAI SDKs raise on) and no `[DONE]` follows.
struct ChatMappedStream {
    inner: Pin<Box<dyn Stream<Item = std::result::Result<Bytes, ProxyError>> + Send>>,
    done: bool,
    /// A terminal signal (`[DONE]` or an in-band error payload) has been
    /// forwarded. Kept on the wrapper because the scanner may already
    /// have been taken by the early finalize when a later transport
    /// error arrives.
    terminal: bool,
    expose_upstream_details: bool,
    recorder: StreamRecorder<ChatUsageScanner>,
}

impl ChatMappedStream {
    fn new(init: MappedStreamInit<'_>) -> Self {
        let MappedStreamInit {
            provider_name,
            model,
            inner,
            start,
            stats,
            failed_providers,
            expose_upstream_details,
            ticket,
        } = init;
        Self {
            inner,
            done: false,
            terminal: false,
            expose_upstream_details,
            recorder: StreamRecorder::new(
                provider_name,
                model,
                start,
                stats,
                failed_providers,
                ChatUsageScanner::new(),
                ticket,
            ),
        }
    }
}

impl Stream for ChatMappedStream {
    type Item = std::result::Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.done {
            return Poll::Ready(None);
        }
        match self.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(b))) => {
                self.recorder.observe(&b);
                // Record as soon as the terminal marker is forwarded so
                // an upstream that leaves the body open cannot cost the
                // request its row when the client disconnects.
                if self
                    .recorder
                    .scanner()
                    .is_some_and(ChatUsageScanner::saw_terminal)
                {
                    self.terminal = true;
                    self.recorder.finalize(StreamEnd::Completed);
                }
                Poll::Ready(Some(Ok(b)))
            }
            Poll::Ready(Some(Err(e))) => {
                if self.terminal
                    || self
                        .recorder
                        .scanner()
                        .is_some_and(ChatUsageScanner::saw_terminal)
                {
                    tracing::debug!(
                        provider = %self.recorder.provider(),
                        model = %self.recorder.model(),
                        error = %crate::util::summarize_for_log(&e.to_string(), "<empty error message>"),
                        "transport error after the terminal signal; ending the stream"
                    );
                    self.done = true;
                    self.recorder.finalize(StreamEnd::Completed);
                    return Poll::Ready(None);
                }
                let status = e.status_code().as_u16();
                let detail =
                    crate::util::summarize_for_log(&e.to_string(), "<empty error message>");
                tracing::error!(
                    provider = %self.recorder.provider(),
                    model = %self.recorder.model(),
                    status = %status,
                    error = %detail,
                    "upstream stream error"
                );
                self.recorder.finalize(StreamEnd::UpstreamError);
                self.done = true;
                Poll::Ready(Some(Ok(format_chat_stream_error(
                    &e,
                    self.expose_upstream_details,
                ))))
            }
            Poll::Ready(None) => {
                self.done = true;
                self.recorder.finalize(StreamEnd::Completed);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Encode a [`ProxyError`] as an OpenAI Chat Completions stream error
/// chunk.
///
/// Chat streams have no terminal event; they end with `data: [DONE]`. An
/// upstream failure mid-stream therefore has to surface as one
/// `data: {"error":{…}}` frame (the shape the OpenAI SDKs raise on), and
/// no `[DONE]` follows it.
fn format_chat_stream_error(err: &ProxyError, expose_upstream_details: bool) -> Bytes {
    let payload = crate::error::openai_stream_error_envelope(err, expose_upstream_details);
    let mut buf = bytes::BytesMut::with_capacity(16 + err.to_string().len());
    buf.extend_from_slice(b"data: ");
    buf.extend_from_slice(payload.to_string().as_bytes());
    buf.extend_from_slice(b"\n\n");
    buf.freeze()
}

async fn count_tokens_handler(
    State(_state): State<AppState>,
    AppJson(req): AppJson<serde_json::Value>,
) -> impl IntoResponse {
    let tokens = estimate_request_tokens(&req);
    Json(serde_json::json!({ "input_tokens": tokens }))
}

/// Per-call timeout for upstream model-catalog fetches in the model-list
/// endpoints. The shared reqwest client's default timeout is 600 s
/// (`proxy_client.rs`), which would let a single hanging upstream stall
/// these endpoints for minutes; metadata must stay snappy.
const MODELS_METADATA_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Fetch a provider's model catalog, bounded by [`MODELS_METADATA_TIMEOUT`].
/// `timeout` is factored out so tests can exercise the timeout branch
/// without waiting 10 seconds.
async fn fetch_models_with_timeout(
    provider: &crate::providers::SharedProvider,
    timeout: std::time::Duration,
) -> Option<Vec<serde_json::Value>> {
    match tokio::time::timeout(timeout, provider.list_models()).await {
        Ok(models) => models,
        Err(_) => {
            tracing::warn!(
                provider = %provider.name(),
                timeout_secs = timeout.as_secs(),
                "list_models timed out"
            );
            None
        }
    }
}

/// Routing priority for every `(upstream model id, provider name)` pair
/// reachable through `config.models`.
///
/// Keyed by **upstream id** (the `id` a provider's `list_models()` reports),
/// not the client-facing `ModelConfig::name`: for each chain position we
/// translate the client name through the provider's configured
/// `model_rewrite` table. The value is `(chain position, declaration seq)`
/// where chain position is 0 for the primary and 1, 2, ... for fallbacks,
/// and `seq` is the visiting order over `config.models` (declaration order,
/// deterministic — never the `HashMap` iteration order of
/// `router.providers()`). The minimum wins on duplicate keys.
///
/// Providers whose `can_serve_model` rejects the **client** name (the same
/// check the router performs at dispatch time) are skipped entirely.
pub(crate) fn build_routing_priority(
    config: &crate::config::Config,
    providers: &std::collections::HashMap<String, crate::providers::SharedProvider>,
) -> std::collections::HashMap<(String, String), (u64, u64)> {
    let empty = std::collections::HashMap::new();
    let mut priority = std::collections::HashMap::new();
    let mut seq: u64 = 0;
    for m in &config.models {
        for (pos, provider_name) in m.chain().enumerate() {
            let Some(provider) = providers.get(provider_name) else {
                continue;
            };
            // Client-facing name — matches the router's own dispatch check.
            if !provider.can_serve_model(&m.name) {
                continue;
            }
            let rewrite = provider.merged_rewrite(&empty);
            let upstream_id = rewrite
                .get(&m.name)
                .cloned()
                .unwrap_or_else(|| m.name.clone());
            let key = (upstream_id, provider_name.to_string());
            let rank = (pos as u64, seq);
            seq += 1;
            priority
                .entry(key)
                .and_modify(|e: &mut (u64, u64)| {
                    if rank < *e {
                        *e = rank;
                    }
                })
                .or_insert(rank);
        }
    }
    priority
}

/// Selection rank for a dedup candidate. Lower wins. Class order:
/// registered (in a routing chain) < discovered-but-unregistered <
/// static config entry — so the entry the router would actually use beats
/// everything else, and a real upstream catalog entry beats the generic
/// static placeholder.
///
/// The trailing `(provider, json)` strings only matter for the
/// unregistered class: entries there come from unordered sources, so the
/// lexicographically smallest `(provider, serialized entry)` wins to keep
/// the result deterministic across restarts.
type EntryRank = (u8, u64, u64, String, String);

fn entry_rank(
    entry: &serde_json::Value,
    priority: &std::collections::HashMap<(String, String), (u64, u64)>,
) -> EntryRank {
    let provider = entry.get("owned_by").and_then(|v| v.as_str());
    let fallback_json = serde_json::to_string(entry).unwrap_or_default();
    match provider {
        Some("llmproxy") => (2, 0, 0, String::new(), String::new()),
        Some(p) => match priority.get(&(
            entry["id"].as_str().unwrap_or_default().to_string(),
            p.to_string(),
        )) {
            Some(&(pos, seq)) => (0, pos, seq, String::new(), String::new()),
            None => (1, 0, 0, p.to_string(), fallback_json),
        },
        // No attribution (should not happen post-aggregation): treat as
        // unregistered so a properly attributed entry wins.
        None => (1, 0, 0, String::new(), fallback_json),
    }
}

/// Dedup model entries by `id`, preferring the entry the router would
/// actually use. Replaces the previous last-occurrence-wins pass whose
/// winner depended on `HashMap` iteration order (nondeterministic across
/// restarts).
///
/// Rules (see docs/models-api-split-plan.md §1.2):
/// - entries attributed to a routing-chain position (per
///   [`build_routing_priority`]) beat unregistered and static entries;
/// - among registered entries the smallest `(chain position, declaration
///   seq)` wins — i.e. the primary beats fallbacks;
/// - unregistered discovered entries beat the static placeholder;
/// - static entries (`owned_by: "llmproxy"`) survive only when nothing
///   else claims the id.
///
/// Entries with a missing or empty `id` are filtered out with a warning.
fn dedup_models_by_routing_priority(
    entries: &mut Vec<serde_json::Value>,
    priority: &std::collections::HashMap<(String, String), (u64, u64)>,
) {
    // First-seen order of each id determines output order.
    let mut order: Vec<String> = Vec::new();
    let mut best: std::collections::HashMap<String, (EntryRank, serde_json::Value)> =
        std::collections::HashMap::new();
    for entry in entries.drain(..) {
        let id = match entry.get("id").and_then(|v| v.as_str()) {
            Some(id) if !id.is_empty() => id.to_string(),
            _ => {
                tracing::warn!("model entry has empty or missing id, skipping");
                continue;
            }
        };
        let rank = entry_rank(&entry, priority);
        match best.get_mut(&id) {
            Some((best_rank, _)) if *best_rank <= rank => {}
            _ => {
                if !order.contains(&id) {
                    order.push(id.clone());
                }
                best.insert(id, (rank, entry));
            }
        }
    }
    entries.extend(
        order
            .into_iter()
            .filter_map(move |id| best.remove_entry(&id).map(|(_, (_, entry))| entry)),
    );
}

async fn list_models_handler(State(state): State<AppState>) -> impl IntoResponse {
    // Routing priority decides which provider's entry wins an id collision
    // (see docs/models-api-split-plan.md §1.2). Built from `config.models`
    // declaration order — deterministic across restarts.
    let priority = build_routing_priority(&state.config, state.router.providers());

    // Static config entries: lowest priority (see dedup rules), they only
    // survive when no provider claims the same id.
    let mut entries: Vec<_> = state
        .config
        .models
        .iter()
        .map(|m| {
            serde_json::json!({
                "id": m.name,
                "object": "model",
                "created": 0,
                "owned_by": "llmproxy",
                "display_name": m.name,
            })
        })
        .collect();

    // Provider-declared order (config declaration order, not HashMap order)
    // for deterministic aggregation; fetches run concurrently, each bounded
    // by MODELS_METADATA_TIMEOUT so one hanging upstream can't stall the
    // endpoint for the shared client's 600 s default.
    let names: Vec<&str> = state.config.providers.iter().map(|p| p.name()).collect();
    let providers = state.router.providers().clone();
    let fetches = names.iter().map(|name| {
        let providers = providers.clone();
        async move {
            let models = match providers.get(*name) {
                Some(p) => fetch_models_with_timeout(p, MODELS_METADATA_TIMEOUT).await,
                None => None,
            };
            (*name, models)
        }
    });
    let results = futures_util::future::join_all(fetches).await;

    for (provider_name, models) in results {
        let Some(models) = models else {
            continue;
        };
        let mut models = models;
        for entry in models.iter_mut() {
            let Some(obj) = entry.as_object_mut() else {
                continue;
            };
            // Invariant: every aggregated entry carries the
            // configured provider name in `owned_by`. Anything a provider
            // put in `owned_by` is upstream ownership — relocate it.
            if let Some(upstream) = obj.remove("owned_by") {
                obj.entry("upstream_owned_by").or_insert(upstream);
            }
            obj.insert("owned_by".to_string(), json!(provider_name));
        }
        entries.extend(models);
    }

    dedup_models_by_routing_priority(&mut entries, &priority);

    // `/v1/models` is the router's view, so it must not advertise a name the
    // router would reject. A provider catalog reports **upstream** ids — the
    // *values* of `model_rewrite` — while `Router::find_model` dispatches on
    // the client-facing `config.models[*].name` (the rewrite keys). The two
    // differ whenever a rewrite is configured, so an unregistered discovered
    // id would hand a discovery client a name that `messages_inner` /
    // `responses_inner` answer with 400 "unknown model". The full
    // per-provider catalog stays available at `/admin/models`.
    entries.retain(|entry| {
        entry
            .get("id")
            .and_then(|v| v.as_str())
            .is_some_and(|id| state.router.find_model(id).is_some())
    });

    Json(serde_json::json!({
        "object": "list",
        "data": entries,
    }))
}

/// List ALL models from ALL configured providers, grouped per provider and
/// deliberately NOT deduplicated — `/v1/models` shows what the router would
/// use; this endpoint shows everything each upstream advertises (see
/// docs/models-api-split-plan.md §2.1).
///
/// Always returns 200: a provider whose catalog fetch fails or times out
/// still appears with an empty `models` array plus a `cache_state` reason,
/// mirroring the degradation semantics of `/admin/status`.
async fn all_models_handler(State(state): State<AppState>) -> impl IntoResponse {
    use crate::providers::Provider;

    let providers = state.router.providers().clone();
    let fetches = state.config.providers.iter().map(|cfg| {
        let providers = providers.clone();
        let cfg = cfg.clone();
        async move {
            let provider = providers.get(cfg.name());
            let discovered = match &provider {
                Some(p) => fetch_models_with_timeout(p, MODELS_METADATA_TIMEOUT).await,
                None => None,
            };
            (cfg, provider.is_some(), discovered)
        }
    });

    let mut groups = Vec::new();
    for (cfg, configured, discovered) in futures_util::future::join_all(fetches).await {
        let rewrite = cfg.model_rewrite();
        let has_static = !rewrite.is_empty();

        // Merge static (rewrite-table values) + discovered into one map
        // keyed by id; discovered metadata wins on collision. Static
        // duplicates collapse deterministically by smallest client key.
        let mut merged: std::collections::BTreeMap<String, serde_json::Value> =
            std::collections::BTreeMap::new();
        if has_static {
            // Sort by client key: `model_rewrite` is a HashMap with random
            // iteration order, so this keeps duplicate upstream values
            // deterministic (smallest client key wins via or_insert).
            let mut static_pairs: Vec<(&String, &String)> = rewrite.iter().collect();
            static_pairs.sort();
            for (_, upstream) in static_pairs {
                merged.entry(upstream.clone()).or_insert_with(|| {
                    serde_json::json!({
                        "id": upstream,
                        "object": "model",
                        "created": 0,
                        "display_name": upstream,
                    })
                });
            }
        }

        let cache_state = match (&discovered, state.copilot.as_ref()) {
            (Some(_), _) => "populated",
            (None, Some(c)) if c.name() == cfg.name() => c.cache_state().await,
            (None, _) => "fetch_failed",
        };

        let discovered_ok = discovered.is_some();
        if let Some(models) = discovered {
            for entry in models {
                let Some(id) = entry.get("id").and_then(|v| v.as_str()).map(str::to_string) else {
                    continue;
                };
                merged.insert(id, entry);
            }
        }

        let source = match (has_static, discovered_ok) {
            (true, true) => "static+discovered",
            (true, false) => "static",
            (false, _) => "discovered",
        };

        groups.push(serde_json::json!({
            "provider": cfg.name(),
            "type": cfg.type_label(),
            "configured": configured,
            "source": source,
            "cache_state": cache_state,
            "models": merged.into_values().collect::<Vec<_>>(),
        }));
    }

    Json(serde_json::json!({
        "object": "list",
        "providers": groups,
    }))
}

/// Report current health of every configured provider.
///
/// The response shape is the contract for the Claude Code statusline
/// hook — see `docs/architecture/08-config-semantics.md`. Each row carries
/// a stable machine-readable `status` keyword (`available`/`cooling_down`)
/// that mirrors the router's own cooldown state, the provider kind label,
/// served models, and — when cooling — the triggering upstream status and
/// remaining cooldown seconds. Always 200 when the proxy is reachable; the
/// endpoint answers out of in-memory state and never contacts upstreams.
async fn admin_status_handler(State(state): State<AppState>) -> impl IntoResponse {
    let statuses = state.router.provider_status().await;
    let total = statuses.len();
    let cooling_down = statuses
        .iter()
        .filter(|s| s.status == crate::router::ProviderHealth::CoolingDown)
        .count();
    let available = total - cooling_down;
    Json(json!({
        "status": "ok",
        "providers": statuses,
        "summary": {
            "total": total,
            "available": available,
            "cooling_down": cooling_down,
        }
    }))
}

/// Query params for `/admin/usage`. All fields are optional and
/// default to "no bound". Time bounds are RFC 3339 strings — the
/// same shape `started_at` / `ended_at` use on the wire, so a row's
/// `started_at` can be fed straight back in.
#[derive(Debug, Default, Deserialize)]
pub struct AdminUsageQuery {
    pub since: Option<String>,
    pub until: Option<String>,
    pub limit: Option<usize>,
    pub model: Option<String>,
    pub provider: Option<String>,
    /// `model` / `provider` / `model_provider` (default). Any other
    /// value returns 400 (Anthropic-shaped) rather than silently
    /// defaulting.
    pub group_by: Option<String>,
}

/// Serve the buffered usage ring buffer as JSON. Reads only — the
/// admin endpoint never blocks other request handlers on the buffer
/// lock for more than a microsecond, and `cache-control: no-store`
/// signals the response is point-in-time. Operators pair this with
/// `x-llmproxy-failed-providers` header correlation when chasing
/// fallback incidents.
async fn admin_usage_handler(
    State(state): State<AppState>,
    AppQuery(q): AppQuery<AdminUsageQuery>,
) -> Response {
    let since = match q.since.as_deref().map(parse_rfc3339).transpose() {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let until = match q.until.as_deref().map(parse_rfc3339).transpose() {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let group_by = match parse_group_by(q.group_by.as_deref().unwrap_or("model_provider")) {
        Ok(g) => g,
        Err(e) => return e.into_response(),
    };

    // 1. Single-pass query: builds both the records page AND the
    //    rollup under one read lock with bounded allocation (a
    //    single pass avoids cloning all matching records just to
    //    keep `limit` of them). The rollup aggregates over the FULL
    //    filtered set so `limit` never skews totals.
    let limit = q.limit.unwrap_or(DEFAULT_LIMIT).min(MAX_LIMIT).max(1);
    let (records, rollup) = state.usage.query(
        since,
        until,
        q.model.as_deref(),
        q.provider.as_deref(),
        group_by,
        Some(limit),
    );

    let body = json!({
        "started_at": state.usage.started_at(),
        "capacity": state.usage.capacity(),
        "retained": state.usage.retained(),
        "evicted_total": state.usage.evicted_total(),
        "filter": {
            "since": q.since,
            "until": q.until,
            "model": q.model,
            "provider": q.provider,
            "group_by": group_by_label(group_by),
            "limit": limit,
        },
        "records": records,
        "rollup": rollup,
    });
    let mut resp = Json(body).into_response();
    resp.headers_mut()
        .insert("cache-control", "no-store".parse().unwrap());
    resp
}

fn parse_group_by(s: &str) -> crate::error::Result<crate::usage::GroupBy> {
    crate::usage::GroupBy::from_str(s)
        .ok_or_else(|| ProxyError::BadRequest(format!("invalid group_by: {s:?}")))
}

fn group_by_label(g: crate::usage::GroupBy) -> &'static str {
    match g {
        crate::usage::GroupBy::Model => "model",
        crate::usage::GroupBy::Provider => "provider",
        crate::usage::GroupBy::ModelProvider => "model_provider",
    }
}

fn parse_rfc3339(s: &str) -> crate::error::Result<Timestamp> {
    Timestamp::parse_rfc3339(s)
        .map_err(|e| ProxyError::BadRequest(format!("invalid RFC3339 timestamp: {e}")))
}
/// Trigger GitHub Copilot OAuth bootstrap on demand.
///
/// Returns 200 with the device code info (operator shows it to the user),
/// or 409 if a bootstrap is already in progress, or 404 if no Copilot
/// provider is configured. The actual device flow + token exchange runs
/// in a spawned task; this handler returns as soon as the device code is
/// issued so the operator can move on.
async fn admin_copilot_auth_handler(State(state): State<AppState>) -> Response {
    let Some(provider) = state.copilot.clone() else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({
                "type": "error",
                "error": {
                    "type": "not_found",
                    "message": "no github_copilot provider configured",
                }
            })),
        )
            .into_response();
    };
    match provider.start_bootstrap().await {
        Ok(dc) => (
            StatusCode::OK,
            Json(json!({
                "status": "ok",
                "message": "bootstrap started; complete the device flow within the timeout",
                "device_code": dc.device_code,
                "user_code": dc.user_code,
                "verification_uri": dc.verification_uri,
                "expires_in": dc.expires_in,
                "interval": dc.interval,
            })),
        )
            .into_response(),
        Err(e) => {
            // "already in progress" is a normal conflict; surface it as
            // 409 so the operator can retry after the existing flow
            // finishes. Anything else is an internal error.
            let msg = e.to_string();
            if msg.contains("already in progress") {
                (
                    StatusCode::CONFLICT,
                    Json(json!({
                        "type": "error",
                        "error": {
                            "type": "conflict",
                            "message": msg,
                        }
                    })),
                )
                    .into_response()
            } else {
                e.into_response()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::secrets::secret_string;
    use crate::test_support::env_lock;
    use futures_util::stream;
    use std::collections::HashMap;
    use std::pin::Pin;

    fn make_stream(
        items: Vec<std::result::Result<Bytes, ProxyError>>,
    ) -> Pin<Box<dyn Stream<Item = std::result::Result<Bytes, ProxyError>> + Send>> {
        Box::pin(stream::iter(items))
    }

    /// One scripted step of a `ScriptedInner` stream.
    enum ScriptStep {
        Bytes(Bytes),
        Err(ProxyError),
        Pending,
    }

    /// A stream replaying fixed steps, including real `Poll::Pending`
    /// between items. Panics if polled again after it has returned an
    /// error, so a wrapper that re-polls a failed inner stream fails
    /// the test loudly instead of silently.
    struct ScriptedInner {
        steps: std::collections::VecDeque<ScriptStep>,
        returned_error: bool,
    }

    impl ScriptedInner {
        fn new(steps: Vec<ScriptStep>) -> Self {
            Self {
                steps: steps.into(),
                returned_error: false,
            }
        }
    }

    impl Stream for ScriptedInner {
        type Item = std::result::Result<Bytes, ProxyError>;

        fn poll_next(
            mut self: Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> Poll<Option<Self::Item>> {
            assert!(
                !self.returned_error,
                "inner stream polled after returning an error"
            );
            match self.steps.pop_front() {
                Some(ScriptStep::Bytes(bytes)) => Poll::Ready(Some(Ok(bytes))),
                Some(ScriptStep::Err(e)) => {
                    self.returned_error = true;
                    Poll::Ready(Some(Err(e)))
                }
                Some(ScriptStep::Pending) => Poll::Pending,
                None => Poll::Ready(None),
            }
        }
    }

    fn scripted_inner(
        steps: Vec<ScriptStep>,
    ) -> Pin<Box<dyn Stream<Item = std::result::Result<Bytes, ProxyError>> + Send>> {
        Box::pin(ScriptedInner::new(steps))
    }

    fn auto_mode_test_plan() -> crate::auto_mode::ReviewPlan {
        crate::auto_mode::ReviewPlan {
            router: std::sync::Arc::new(crate::router::Router::new(
                std::sync::Arc::new(crate::config::Config::default()),
                HashMap::new(),
                crate::cooldown::CooldownCache::new(),
            )),
            model_cfg: crate::config::ModelConfig {
                name: "m".into(),
                primary: "p".into(),
                fallback_chain: vec![],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 2,
            },
            context: crate::auto_mode::ReviewContext::default(),
            history_lines: vec![],
            max_transcript_bytes: 32768,
            max_verdicts: 16,
            mode: crate::config::AutoModeReviewMode::Batched,
            timeout: std::time::Duration::from_secs(5),
            usage: UsageStats::new(0),
        }
    }

    const AUTO_MODE_START_AND_DELTA: &[u8] = b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3}}}\n\nevent: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":7}}\n\n";
    const AUTO_MODE_MESSAGE_STOP: &[u8] =
        b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";

    #[test]
    fn failed_providers_header_value_views_and_gating() {
        use crate::router::RouteStep;
        let attempts = vec![
            RouteStep::Failed {
                provider: "a".into(),
                status: 500,
                body: String::new(),
            },
            RouteStep::LocalSkip {
                provider: "b".into(),
                reason: crate::router::LocalSkipReason::Cooldown,
            },
            RouteStep::Failed {
                provider: "served".into(),
                status: 500,
                body: String::new(),
            },
        ];
        let labels = vec!["a:500".to_string(), "b:cooldown".to_string()];
        assert!(failed_providers_header_value(
            false,
            FailedProvidersView::UpstreamOnly {
                attempts: &attempts,
                served_by: "served",
            }
        )
        .is_none());
        assert!(failed_providers_header_value(
            false,
            FailedProvidersView::HistoryExcludingServing(&labels)
        )
        .is_none());
        let upstream = failed_providers_header_value(
            true,
            FailedProvidersView::UpstreamOnly {
                attempts: &attempts,
                served_by: "served",
            },
        )
        .expect("upstream failures produce a header");
        assert_eq!(upstream.to_str().unwrap(), "a:500");
        let local_only = vec![RouteStep::LocalSkip {
            provider: "b".into(),
            reason: crate::router::LocalSkipReason::Cooldown,
        }];
        assert!(failed_providers_header_value(
            true,
            FailedProvidersView::UpstreamOnly {
                attempts: &local_only,
                served_by: "served",
            }
        )
        .is_none());
        assert!(failed_providers_header_value(
            true,
            FailedProvidersView::UpstreamOnly {
                attempts: &[],
                served_by: "served",
            }
        )
        .is_none());
        let full = failed_providers_header_value(
            true,
            FailedProvidersView::HistoryExcludingServing(&labels),
        )
        .expect("history labels produce a header");
        assert_eq!(full.to_str().unwrap(), "a:500,b:cooldown");
        assert!(failed_providers_header_value(
            true,
            FailedProvidersView::HistoryExcludingServing(&[])
        )
        .is_none());
        let bad = vec!["bad\nvalue".to_string()];
        assert!(failed_providers_header_value(
            true,
            FailedProvidersView::HistoryExcludingServing(&bad)
        )
        .is_none());
    }

    #[test]
    fn insert_failed_providers_header_controls_map() {
        use crate::router::RouteStep;
        let attempts = vec![RouteStep::Failed {
            provider: "a".into(),
            status: 500,
            body: String::new(),
        }];
        let mut headers = HeaderMap::new();
        insert_failed_providers_header(
            &mut headers,
            true,
            FailedProvidersView::UpstreamOnly {
                attempts: &attempts,
                served_by: "served",
            },
        );
        assert_eq!(
            headers.get(FAILED_PROVIDERS_HEADER).unwrap().to_str().unwrap(),
            "a:500"
        );
        let mut empty = HeaderMap::new();
        insert_failed_providers_header(
            &mut empty,
            false,
            FailedProvidersView::UpstreamOnly {
                attempts: &attempts,
                served_by: "served",
            },
        );
        assert!(empty.is_empty());
    }

    fn fresh_mapped() -> MappedStream {
        MappedStream::new(MappedStreamInit {
            provider_name: "test",
            model: "test",
            inner: make_stream(vec![]),
            start: StartedAt::now(),
            stats: UsageStats::new(8),
            failed_providers: Vec::new(),
            expose_upstream_details: true,
            ticket: None,
        })
    }

    #[test]
    fn stream_recorder_finalize_is_idempotent() {
        let stats = UsageStats::new(8);
        let mut rec = StreamRecorder::new(
            "p",
            "m",
            StartedAt::now(),
            stats.clone(),
            Vec::new(),
            UsageScanner::new(),
            None,
        );
        rec.observe(&Bytes::from_static(
            b"event: message_start\ndata: {\"message\":{\"usage\":{\"input_tokens\":3}}}\n\n",
        ));
        rec.finalize(StreamEnd::Completed);
        rec.finalize(StreamEnd::Completed);
        assert_eq!(stats.snapshot(None, None, None).len(), 1);
    }

    #[test]
    fn stream_recorder_drop_without_finalize_records_nothing() {
        let stats = UsageStats::new(8);
        let rec = StreamRecorder::new(
            "p",
            "m",
            StartedAt::now(),
            stats.clone(),
            Vec::new(),
            UsageScanner::new(),
            None,
        );
        drop(rec);
        assert!(stats.snapshot(None, None, None).is_empty());
    }

    #[test]
    fn stream_recorder_records_error_outcome_from_scanner() {
        let stats = UsageStats::new(8);
        let mut rec = StreamRecorder::new(
            "p",
            "m",
            StartedAt::now(),
            stats.clone(),
            Vec::new(),
            UsageScanner::new(),
            None,
        );
        rec.observe(&Bytes::from_static(
            b"event: error\ndata: {\"type\":\"error\"}\n\n",
        ));
        rec.finalize(StreamEnd::Completed);
        let recs = stats.snapshot(None, None, None);
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].outcome, Outcome::Errored);
    }

    #[test]
    fn stream_recorder_validates_stream_end_transport_error() {
        let stats = UsageStats::new(8);
        let mut rec = StreamRecorder::new(
            "p",
            "m",
            StartedAt::now(),
            stats.clone(),
            Vec::new(),
            UsageScanner::new(),
            None,
        );
        rec.finalize(StreamEnd::UpstreamError);
        let recs = stats.snapshot(None, None, None);
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].outcome, Outcome::Errored);
        assert!(recs[0].usage.is_none());
    }

    #[test]
    fn stream_recorder_records_usage_and_total() {
        let stats = UsageStats::new(8);
        let mut rec = StreamRecorder::new(
            "p",
            "m",
            StartedAt::now(),
            stats.clone(),
            Vec::new(),
            UsageScanner::new(),
            None,
        );
        rec.observe(&Bytes::from_static(
            b"event: message_start\ndata: {\"message\":{\"usage\":{\"input_tokens\":3}}}\n\nevent: message_delta\ndata: {\"delta\":{},\"usage\":{\"output_tokens\":7}}\n\n",
        ));
        rec.finalize(StreamEnd::Completed);
        let recs = stats.snapshot(None, None, None);
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].outcome, Outcome::Success);
        assert_eq!(recs[0].usage.as_ref().and_then(|u| u.input_tokens), Some(3));
        assert_eq!(recs[0].usage.as_ref().and_then(|u| u.output_tokens), Some(7));
        assert_eq!(recs[0].total_tokens, 10);
    }

    #[tokio::test]
    async fn responses_inner_rejects_an_over_long_model_name() {
        // The model is client-controlled and would otherwise reach the
        // usage ring / logs at body-limit size.
        let cfg = std::sync::Arc::new(crate::config::Config::default());
        let cooldown = crate::cooldown::CooldownCache::new();
        let router = std::sync::Arc::new(crate::router::Router::new(
            cfg.clone(),
            HashMap::new(),
            cooldown.clone(),
        ));
        let state = AppState {
            config: cfg,
            router,
            cooldown,
            http: reqwest::Client::new(),
            copilot: None,
            usage: UsageStats::new(8),
            auth_limiter: crate::auth::AuthRateLimiter::new(),
            expose_upstream_details: true,
        };
        let raw = serde_json::json!({
            "model": "m".repeat(crate::util::MAX_MODEL_NAME_LEN + 1),
            "input": "hi",
        });
        let err = responses_inner(&state, raw, None)
            .await
            .expect_err("the model must be bounded");
        match err {
            ProxyError::BadRequest(msg) => {
                assert!(msg.contains("model name"), "got {msg}");
            }
            other => panic!("expected BadRequest, got {other:?}"),
        }
    }

    /// Single shared panic message for all `assert_matches!`-style helpers.
    /// Keeping the message in one helper means each test call site is free
    /// of its own missed panic-string line.
    fn expect_poll_none(poll: std::task::Poll<Option<std::result::Result<Bytes, std::io::Error>>>) {
        assert!(
            matches!(poll, std::task::Poll::Ready(None)),
            "expected Ready(None)"
        );
    }

    fn expect_poll_pending(
        poll: std::task::Poll<Option<std::result::Result<Bytes, std::io::Error>>>,
    ) {
        assert!(matches!(poll, std::task::Poll::Pending), "expected Pending");
    }

    fn assert_poll_ready_some_ok(
        poll: std::task::Poll<Option<std::result::Result<Bytes, std::io::Error>>>,
        label: &str,
    ) -> Bytes {
        match poll {
            std::task::Poll::Ready(Some(Ok(b))) => b,
            other => panic!("{label}: expected Ready(Some(Ok)), got {other:?}"),
        }
    }

    #[test]
    fn mapped_stream_returns_none_when_already_done() {
        // Once `done` is set, poll_next must short-circuit to Ready(None)
        // without touching the inner stream at all.
        let mut s = fresh_mapped();
        s.inner = make_stream(vec![Err(ProxyError::Internal("unused".into()))]);
        s.done = true;
        let waker = futures_util::task::noop_waker_ref();
        let mut cx = std::task::Context::from_waker(waker);
        let poll = Pin::new(&mut s).poll_next(&mut cx);
        expect_poll_none(poll);
    }

    #[test]
    fn mapped_stream_propagates_pending_from_inner() {
        // When the inner stream returns Poll::Pending, the wrapper must
        // also return Poll::Pending (and must NOT mark itself done).
        let mut s = fresh_mapped();
        s.inner = Box::pin(stream::pending::<std::result::Result<Bytes, ProxyError>>());
        let waker = futures_util::task::noop_waker_ref();
        let mut cx = std::task::Context::from_waker(waker);
        let poll = Pin::new(&mut s).poll_next(&mut cx);
        expect_poll_pending(poll);
        assert!(!s.done, "Pending must not flip done=true");
    }

    #[tokio::test]
    async fn mapped_stream_emits_error_event_then_terminates_on_inner_error() {
        // An upstream error must NOT just truncate the body — the client
        // would see 200 OK and no message_stop, with no signal that
        // anything went wrong. We inject an Anthropic `event: error`
        // chunk so the SDK can distinguish aborted streams from normal
        // end-of-stream.
        let mut s = fresh_mapped();
        s.inner = make_stream(vec![Err(ProxyError::Internal("boom".into()))]);
        let waker = futures_util::task::noop_waker_ref();
        let mut cx = std::task::Context::from_waker(waker);

        // First poll: the synthetic error chunk.
        let b1 = assert_poll_ready_some_ok(Pin::new(&mut s).poll_next(&mut cx), "error event");
        let s1 = std::str::from_utf8(&b1).unwrap();
        assert!(
            s1.contains("event: error"),
            "expected event:error, got: {s1}"
        );
        assert!(s1.contains("boom"), "error body must contain message: {s1}");
        assert!(
            s1.contains("upstream_error"),
            "error type must be upstream_error: {s1}"
        );

        // Second poll: stream ends.
        let p2 = Pin::new(&mut s).poll_next(&mut cx);
        assert!(matches!(p2, Poll::Ready(None)));
        assert!(s.done);
    }

    #[tokio::test]
    async fn mapped_stream_records_errored_when_stream_ends_cleanly_after_inband_error() {
        // A mid-stream failure arriving as an in-band
        // Anthropic `event: error` frame (responses/OAI adapters emit
        // these; see format_stream_error) terminates the byte stream
        // HEALTHILY — no transport Err, body closes normally, HTTP 200.
        // The UsageRecord must still be Errored so the operator doesn't
        // see a "success" row for a failed generation.
        let mut s = fresh_mapped();
        s.inner = make_stream(vec![Ok(Bytes::from_static(
            b"event: message_start\ndata: {\"message\":{\"usage\":{\"input_tokens\":3}}}\n\nevent: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"upstream_error\",\"message\":\"boom\"}}\n\n",
        ))]);
        let waker = futures_util::task::noop_waker_ref();
        let mut cx = std::task::Context::from_waker(waker);

        let b1 = assert_poll_ready_some_ok(Pin::new(&mut s).poll_next(&mut cx), "first poll");
        assert!(
            std::str::from_utf8(&b1).unwrap().contains("event: error"),
            "in-band error chunk must reach the client"
        );

        let p2 = Pin::new(&mut s).poll_next(&mut cx);
        assert!(matches!(p2, Poll::Ready(None)));
        assert!(s.done);

        let recs = s.recorder.stats.snapshot(None, None, None);
        assert_eq!(recs.len(), 1, "healthy end must still record one usage row");
        assert_eq!(
            recs[0].outcome,
            Outcome::Errored,
            "in-band event:error must record Errored, not Success"
        );
        assert_eq!(
            recs[0].usage.as_ref().and_then(|u| u.input_tokens),
            Some(3),
            "input usage must survive the error frame"
        );
    }

    #[tokio::test]
    async fn mapped_stream_settles_the_rate_limit_ticket_at_finalize() {
        // Streaming settle path: the ticket rides in `MappedStream` and
        // is reconciled at finalize with the same total the usage row
        // carries (input 3 + output 7 = 10), replacing the 600-token
        // pre-flight estimate charged at acquire.
        use crate::config::RateLimitConfig;
        use crate::rate_limit::ProviderLimiter;
        use std::sync::Arc;

        let lim = Arc::new(ProviderLimiter::new(&RateLimitConfig {
            rpm: None,
            tpm: Some(1000),
            max_concurrency: None,
            max_wait_ms: None,
        }));
        let ticket = lim.acquire(600).await.expect("600 admits under tpm 1000");

        let mut s = fresh_mapped();
        s.inner = make_stream(vec![Ok(Bytes::from_static(
            b"event: message_start\ndata: {\"message\":{\"usage\":{\"input_tokens\":3}}}\n\nevent: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":7}}\n\n",
        ))]);
        s.recorder.ticket = Some(ticket);

        let waker = futures_util::task::noop_waker_ref();
        let mut cx = std::task::Context::from_waker(waker);
        let _ = assert_poll_ready_some_ok(Pin::new(&mut s).poll_next(&mut cx), "usage frame");
        expect_poll_none(Pin::new(&mut s).poll_next(&mut cx));

        // The window now holds the settled total, not the estimate.
        assert_eq!(
            lim.charged_tokens(),
            10,
            "finalize must settle the estimate down to the stream-reported total"
        );
        // Cross-check: the usage row carries the same figure settle used.
        let recs = s.recorder.stats.snapshot(None, None, None);
        assert_eq!(recs.len(), 1, "one usage row for one stream");
        assert_eq!(recs[0].total_tokens, 10);
    }

    #[test]
    fn auto_mode_review_stream_releases_unpatched_when_inner_failed_during_review() {
        // The inner transport fails while the message_delta is parked
        // for review: the held frame goes out verbatim (no synthesized
        // verdicts into a failed stream) and the error still surfaces.
        use std::sync::Arc;

        let inner = make_stream(vec![
            Ok(Bytes::from_static(
                b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3}}}\n\nevent: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":7}}\n\n",
            )),
            Err(ProxyError::Internal("drop".into())),
        ]);
        let plan = crate::auto_mode::ReviewPlan {
            router: Arc::new(crate::router::Router::new(
                Arc::new(crate::config::Config::default()),
                HashMap::new(),
                crate::cooldown::CooldownCache::new(),
            )),
            model_cfg: crate::config::ModelConfig {
                name: "m".into(),
                primary: "p".into(),
                fallback_chain: vec![],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 2,
            },
            context: crate::auto_mode::ReviewContext::default(),
            history_lines: vec![],
            max_transcript_bytes: 32768,
            max_verdicts: 16,
            mode: crate::config::AutoModeReviewMode::Batched,
            timeout: std::time::Duration::from_secs(5),
            usage: UsageStats::new(0),
        };
        let mut s = AutoModeReviewStream::new(inner, plan, None);

        let waker = futures_util::task::noop_waker_ref();
        let mut cx = std::task::Context::from_waker(waker);
        let mut collected = String::new();
        let mut saw_error = false;
        for _ in 0..16 {
            match Pin::new(&mut s).poll_next(&mut cx) {
                Poll::Ready(Some(Ok(bytes))) => {
                    collected.push_str(&String::from_utf8_lossy(&bytes))
                }
                Poll::Ready(Some(Err(_))) => {
                    saw_error = true;
                    break;
                }
                Poll::Ready(None) => break,
                Poll::Pending => {}
            }
        }
        assert!(saw_error, "the inner transport error must surface");
        assert!(
            collected.contains("message_delta"),
            "held frame released verbatim: {collected}"
        );
        assert!(
            !collected.contains("safeguard_results"),
            "no verdicts injected into a failed stream: {collected}"
        );
    }

    #[test]
    fn auto_mode_review_held_while_inner_pending_then_error_releases_unpatched() {
        // The review resolves while the inner stream is Pending; the
        // patched delta must stay held. A later transport error
        // releases the held frame unpatched and then surfaces.
        let inner = scripted_inner(vec![
            ScriptStep::Bytes(Bytes::copy_from_slice(AUTO_MODE_START_AND_DELTA)),
            ScriptStep::Pending,
            ScriptStep::Err(ProxyError::Internal("drop".into())),
        ]);
        let mut s = AutoModeReviewStream::new(inner, auto_mode_test_plan(), None);
        let waker = futures_util::task::noop_waker_ref();
        let mut cx = std::task::Context::from_waker(waker);

        // First poll: message_start flows out; the delta is held.
        let mut collected = match Pin::new(&mut s).poll_next(&mut cx) {
            Poll::Ready(Some(Ok(bytes))) => String::from_utf8_lossy(&bytes).into_owned(),
            other => panic!("expected the message_start bytes, got {other:?}"),
        };
        assert!(collected.contains("message_start"), "{collected}");

        // Second poll: the (empty-actions) review resolves, the inner
        // stream is Pending, so nothing may be emitted yet.
        let poll = Pin::new(&mut s).poll_next(&mut cx);
        assert!(
            matches!(poll, Poll::Pending),
            "patched delta must stay held while the inner stream is pending, got {poll:?}"
        );

        // Third poll: the transport error arrives; the held delta is
        // released unpatched.
        match Pin::new(&mut s).poll_next(&mut cx) {
            Poll::Ready(Some(Ok(bytes))) => {
                collected.push_str(&String::from_utf8_lossy(&bytes))
            }
            other => panic!("expected the unpatched delta bytes, got {other:?}"),
        }
        assert!(
            collected.contains("message_delta"),
            "held frame released: {collected}"
        );
        assert!(
            !collected.contains("safeguard_results"),
            "no verdicts after an inner error: {collected}"
        );

        // Fourth poll: the error surfaces.
        match Pin::new(&mut s).poll_next(&mut cx) {
            Poll::Ready(Some(Err(_))) => {}
            other => panic!("expected the transport error, got {other:?}"),
        }
        // Fifth poll: clean end (and the scripted inner would panic
        // if it were polled again after its error).
        assert!(matches!(Pin::new(&mut s).poll_next(&mut cx), Poll::Ready(None)));
    }

    #[test]
    fn auto_mode_review_patched_delta_released_on_message_stop_after_pending() {
        // Review resolves during a Pending, then message_stop
        // arrives: the patched delta precedes message_stop.
        let inner = scripted_inner(vec![
            ScriptStep::Bytes(Bytes::copy_from_slice(AUTO_MODE_START_AND_DELTA)),
            ScriptStep::Pending,
            ScriptStep::Bytes(Bytes::copy_from_slice(AUTO_MODE_MESSAGE_STOP)),
        ]);
        let mut s = AutoModeReviewStream::new(inner, auto_mode_test_plan(), None);
        let waker = futures_util::task::noop_waker_ref();
        let mut cx = std::task::Context::from_waker(waker);

        let mut collected = match Pin::new(&mut s).poll_next(&mut cx) {
            Poll::Ready(Some(Ok(bytes))) => String::from_utf8_lossy(&bytes).into_owned(),
            other => panic!("expected the message_start bytes, got {other:?}"),
        };
        let poll = Pin::new(&mut s).poll_next(&mut cx);
        assert!(
            matches!(poll, Poll::Pending),
            "delta stays held while the inner stream is pending, got {poll:?}"
        );
        match Pin::new(&mut s).poll_next(&mut cx) {
            Poll::Ready(Some(Ok(bytes))) => {
                collected.push_str(&String::from_utf8_lossy(&bytes))
            }
            other => panic!("expected patched delta + message_stop bytes, got {other:?}"),
        }
        assert!(matches!(Pin::new(&mut s).poll_next(&mut cx), Poll::Ready(None)));

        let patched_at = collected
            .find("safeguard_results")
            .expect("patched delta carries safeguard_results");
        let stop_at = collected
            .find("event: message_stop")
            .expect("message_stop present");
        assert!(
            patched_at < stop_at,
            "patched delta precedes message_stop: {collected}"
        );
    }

    #[test]
    fn auto_mode_review_never_polls_inner_after_its_error() {
        // ScriptedInner panics if polled after returning its error;
        // driving to completion (and past it) must not panic, and
        // polls after the end keep answering Ready(None).
        let inner = scripted_inner(vec![
            ScriptStep::Bytes(Bytes::copy_from_slice(AUTO_MODE_START_AND_DELTA)),
            ScriptStep::Err(ProxyError::Internal("drop".into())),
        ]);
        let mut s = AutoModeReviewStream::new(inner, auto_mode_test_plan(), None);
        let waker = futures_util::task::noop_waker_ref();
        let mut cx = std::task::Context::from_waker(waker);

        let mut collected = String::new();
        let mut saw_error = false;
        for _ in 0..16 {
            match Pin::new(&mut s).poll_next(&mut cx) {
                Poll::Ready(Some(Ok(bytes))) => {
                    collected.push_str(&String::from_utf8_lossy(&bytes))
                }
                Poll::Ready(Some(Err(_))) => {
                    saw_error = true;
                    break;
                }
                Poll::Ready(None) => break,
                Poll::Pending => {}
            }
        }
        assert!(saw_error, "the inner transport error must surface");
        assert!(
            !collected.contains("safeguard_results"),
            "unpatched release on error: {collected}"
        );
        for _ in 0..3 {
            assert!(
                matches!(Pin::new(&mut s).poll_next(&mut cx), Poll::Ready(None)),
                "polls after the error end cleanly without touching the inner stream"
            );
        }
    }

    #[test]
    fn auto_mode_review_stream_warns_on_broken_and_unclosed_tool_use_blocks() {
        let capture = crate::tracing_capture::TracingCapture::install();
        let mut s = AutoModeReviewStream::new(
            scripted_inner(vec![]),
            auto_mode_test_plan(),
            None,
        );
        s.process_event(
            b"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_bad\",\"name\":\"Bash\",\"input\":{}}}\n\n",
        );
        s.process_event(
            b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{bad\"}}\n\n",
        );
        s.process_event(
            b"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        );
        s.process_event(
            b"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_open\",\"name\":\"Bash\",\"input\":{}}}\n\n",
        );
        s.process_event(
            b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{}\"}}\n\n",
        );
        s.process_event(
            b"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":4}}\n\n",
        );
        let log = capture.take();
        assert!(
            log.contains(
                "auto mode review: tool_use arguments did not parse; action will be unavailable"
            ),
            "expected the argument parse WARN, got:\n{log}"
        );
        assert!(log.contains("tool_id=toolu_bad"), "{log}");
        assert!(log.contains("tool_name=Bash"), "{log}");
        assert!(log.contains("args_bytes=4"), "{log}");
        assert!(
            log.contains(
                "auto mode review: tool_use block never received content_block_stop; action will be unavailable"
            ),
            "expected the unclosed-block WARN, got:\n{log}"
        );
        assert!(log.contains("tool_id=toolu_open"), "{log}");
        assert!(log.contains("args_bytes=2"), "{log}");
        assert!(
            log.contains("auto mode review: stream parked on message_delta; classifying"),
            "{log}"
        );
        assert!(log.contains("model=m"), "{log}");
        assert!(log.contains("mode=batched"), "{log}");
        assert!(log.contains("actions=2"), "{log}");
        assert!(log.contains("incomplete_actions=2"), "{log}");
    }

    #[test]
    fn auto_mode_review_stream_logs_why_message_delta_passed_through() {
        let capture = crate::tracing_capture::TracingCapture::install();
        let mut s = AutoModeReviewStream::new(
            scripted_inner(vec![]),
            auto_mode_test_plan(),
            None,
        );
        s.process_event(
            b"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"safeguard_results\":[{\"type\":\"dangerous_tool_use\",\"tool_use_id\":\"t1\",\"verdict\":\"allowed\"}]}}\n\n",
        );
        s.process_event(
            b"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":\"oops\"}\n\n",
        );
        s.process_event(
            b"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}\n\n",
        );
        s.release_held(None);
        s.process_event(
            b"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
        );
        let log = capture.take();
        assert!(
            log.contains("auto mode review: message_delta passed through unpatched"),
            "{log}"
        );
        assert!(log.contains("model=m"), "{log}");
        assert!(log.contains("mode=batched"), "{log}");
        assert!(log.contains("reason=upstream_verdicts"), "{log}");
        assert!(log.contains("reason=non_object_delta"), "{log}");
        assert!(log.contains("reason=second_delta"), "{log}");
        assert_eq!(
            log.matches("auto mode review: message_delta passed through unpatched")
                .count(),
            3,
            "{log}"
        );
    }

    #[tokio::test]
    async fn inject_nonstreaming_verdicts_logs_when_upstream_already_has_verdicts() {
        let capture = crate::tracing_capture::TracingCapture::install();
        let mut resp: MessagesResponse = serde_json::from_value(json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [{
                "type": "tool_use",
                "id": "toolu_1",
                "name": "Bash",
                "input": {"command": "ls"}
            }],
            "model": "m",
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 2, "output_tokens": 3},
            "safeguard_results": [{
                "type": "dangerous_tool_use",
                "tool_use_id": "toolu_1",
                "verdict": "allowed"
            }]
        }))
        .expect("response parses");
        let plan = auto_mode_test_plan();
        inject_nonstreaming_verdicts(&plan, &mut resp).await;
        let log = capture.take();
        assert_eq!(
            resp.extra.get("safeguard_results"),
            Some(&json!([{
                "type": "dangerous_tool_use",
                "tool_use_id": "toolu_1",
                "verdict": "allowed"
            }])),
            "upstream verdicts stay untouched"
        );
        assert!(
            log.contains(
                "auto mode review: upstream safeguard_results present; skipping local review"
            ),
            "expected the upstream-verdicts debug line, got:\n{log}"
        );
        assert!(log.contains("model=m"), "{log}");
        assert!(log.contains("mode=batched"), "{log}");
    }

    #[tokio::test]
    async fn stream_response_contract_violation_settles_the_ticket() {
        // A provider answering a stream request with Json still reached
        // the upstream and carries usage: the ticket must settle from
        // it — dropping it silently would keep the whole pre-flight
        // estimate charged for up to a window and throttle requests
        // that never needed throttling.
        use crate::config::RateLimitConfig;
        use crate::rate_limit::ProviderLimiter;
        use std::sync::Arc;

        let lim = Arc::new(ProviderLimiter::new(&RateLimitConfig {
            rpm: None,
            tpm: Some(1000),
            max_concurrency: None,
            max_wait_ms: None,
        }));
        let ticket = lim.acquire(600).await.expect("600 admits under tpm 1000");

        let resp = stream_response(
            StreamResponseContext {
                provider_name: "test",
                model: "test",
                attempts: Vec::new(),
                start: StartedAt::now(),
                stats: UsageStats::new(8),
                expose_upstream_details: true,
                ticket: Some(ticket),
            },
            ProviderOutput::Json(json!({
                "content": [{"type": "text", "text": "x"}],
                "usage": {"input_tokens": 30, "output_tokens": 40},
            })),
            None,
        );
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            lim.charged_tokens(),
            70,
            "ticket must settle to the Json usage, not keep the estimate"
        );
    }

    #[tokio::test]
    async fn mapped_stream_emits_bytes_then_terminates() {
        let mut s = fresh_mapped();
        s.inner = make_stream(vec![
            Ok(Bytes::from_static(b"event: foo\n\n")),
            Ok(Bytes::from_static(b"event: bar\n\n")),
        ]);
        let waker = futures_util::task::noop_waker_ref();
        let mut cx = std::task::Context::from_waker(waker);

        let b1 = assert_poll_ready_some_ok(Pin::new(&mut s).poll_next(&mut cx), "first poll");
        assert_eq!(&b1[..], b"event: foo\n\n");

        let b2 = assert_poll_ready_some_ok(Pin::new(&mut s).poll_next(&mut cx), "second poll");
        assert_eq!(&b2[..], b"event: bar\n\n");

        let p3 = Pin::new(&mut s).poll_next(&mut cx);
        assert!(matches!(p3, Poll::Ready(None)));
        assert!(s.done);
    }

    #[test]
    fn format_stream_error_contains_event_and_message() {
        // Standalone unit test for the helper so future SSE-format
        // changes are caught here.
        let bytes = format_stream_error(&ProxyError::Internal("disk full".into()), true);
        let s = std::str::from_utf8(&bytes).unwrap();
        assert!(s.starts_with("event: error\n"));
        assert!(s.contains("disk full"));
        assert!(s.contains("upstream_error"));
        assert!(s.ends_with("\n\n"));
    }

    #[test]
    fn fresh_mapped_helper_is_not_done() {
        let s = fresh_mapped();
        assert!(!s.done);
    }

    // ──────────────────────────────────────────────────────────────────
    // admin_copilot_auth: 200 OK / 409 Conflict paths.
    //
    // The 404 arm is covered in tests/server.rs. These unit tests
    // exercise the success arm (device code returned) and the conflict
    // arm (concurrent bootstrap fails fast with the structured 409
    // envelope). They construct a real `CopilotProvider` against a
    // wiremock github device-flow endpoint and exercise the handler
    // through `axum::Router::oneshot`.
    //
    // Note: CopilotState is private to providers/copilot.rs, so we use
    // `CopilotProvider::new` which builds the state from the standard
    // TokenStore path (XDG_DATA_HOME). To redirect the device-flow URL
    // at the wiremock we use the crate-private
    // `LLMPROXY_TEST_GITHUB_BASE_URL` env var; the shared
    // `test_support::env_lock()` serializes this against parallel tests and
    // restores both variables when the test ends.
    // ──────────────────────────────────────────────────────────────────
    mod admin_copilot {
        use crate::config::{Config, ModelConfig, ProviderConfig, ServerConfig};
        use crate::cooldown::CooldownCache;
        use crate::providers::copilot::CopilotProvider;
        use crate::providers::Provider;
        use crate::router::Router;
        use crate::state::AppState;
        use crate::test_support::{env_lock, EnvGuard};
        use crate::usage::UsageStats;
        use axum::body::Body;
        use axum::http::{Method, Request, StatusCode};
        use http_body_util::BodyExt;
        use serde_json::{json, Value};
        use std::collections::HashMap;
        use std::sync::Arc;
        use tower::util::ServiceExt;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        fn build_app_with_copilot(provider: Arc<CopilotProvider>) -> axum::Router {
            let cfg = Config {
                server: ServerConfig {
                    listen: "127.0.0.1:0".to_string(),
                    api_key: None,
                    expose_upstream_details: true,
                    max_request_bytes: crate::config::default_max_request_bytes(),
                },
                proxy: Default::default(),
                user_agent: crate::config::default_user_agent(),
                providers: vec![ProviderConfig::GithubCopilot {
                    auto_mode_model: None,
                    name: "copilot".to_string(),
                    vscode_version: "1.95.0".to_string(),
                    account_type: "individual".to_string(),
                    token_store_key: None,
                    model_rewrite: HashMap::new(),
                    use_proxy: false,
                rate_limit: None,
                }],
                models: vec![ModelConfig {
                    name: "m".to_string(),
                    primary: "copilot".to_string(),
                    fallback_chain: vec![],
                    cooldown_seconds: 60,
                    max_retries_per_provider: 1,
                    max_retries_total: 1,
                }],
                ..Config::default()
            };
            let cfg = Arc::new(cfg);
            let cooldown = CooldownCache::new();
            let mut providers = HashMap::new();
            providers.insert("copilot".to_string(), provider.clone() as Arc<dyn Provider>);
            let router = Arc::new(Router::new(cfg.clone(), providers, cooldown.clone()));
            let state = AppState {
                config: cfg,
                router,
                cooldown,
                http: reqwest::Client::new(),
                copilot: Some(provider),
                usage: UsageStats::new(8),
                auth_limiter: crate::auth::AuthRateLimiter::new(),
                expose_upstream_details: true,
            };
            crate::server::build_router(state)
        }

        /// Build a real `CopilotProvider` whose token store lives in a
        /// private tempdir.
        ///
        /// `XDG_DATA_HOME` is set through the caller's `EnvGuard`, so it is
        /// restored when the guard drops. The tempdir is returned rather than
        /// dropped here: leaving `XDG_DATA_HOME` pointing at a path that no
        /// longer exists would break every later `TokenStore::new` in this
        /// process.
        fn new_copilot(env: &mut EnvGuard) -> (tempfile::TempDir, Arc<CopilotProvider>) {
            let dir = tempfile::tempdir().expect("tempdir");
            // XDG_DATA_HOME must be set BEFORE `CopilotProvider::new`
            // is called — `TokenStore::new` reads it.
            env.set_var("XDG_DATA_HOME", dir.path());
            let provider = Arc::new(
                CopilotProvider::new(
                    "copilot".to_string(),
                    "1.95.0".to_string(),
                    "individual".to_string(),
                    None,
                    HashMap::new(),
                    reqwest::Client::new(),
                )
                .expect("copilot provider builds"),
            );
            (dir, provider)
        }

        #[tokio::test]
        async fn admin_copilot_auth_returns_200_with_device_code_when_bootstrap_starts() {
            // Hold the github-base-URL env lock and point it at the
            // wiremock for this test only.
            let mut env = env_lock();

            let server = MockServer::start().await;
            env.set_var("LLMPROXY_TEST_GITHUB_BASE_URL", &server.uri());

            Mock::given(method("POST"))
                .and(path("/login/device/code"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "device_code": "code-200",
                    "user_code": "USER-200",
                    "verification_uri": "https://example.test/device",
                    "expires_in": 600,
                    "interval": 5,
                })))
                .mount(&server)
                .await;

            let (_dir, provider) = new_copilot(&mut env);
            let app = build_app_with_copilot(provider);

            let resp = app
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/admin/copilot/auth")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();

            assert_eq!(resp.status(), StatusCode::OK);
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["status"], "ok");
            assert!(
                body["message"]
                    .as_str()
                    .unwrap()
                    .contains("complete the device flow"),
                "message should describe the bootstrap step, got: {body}"
            );
            assert_eq!(body["device_code"], "code-200");
            assert_eq!(body["user_code"], "USER-200");
            assert_eq!(body["verification_uri"], "https://example.test/device");
            assert_eq!(body["expires_in"], 600);
            assert_eq!(body["interval"], 5);
        }

        #[tokio::test]
        async fn admin_copilot_auth_returns_409_when_bootstrap_already_in_progress() {
            // The two requests must be SEQUENCED, not raced. Rationale:
            // `start_bootstrap`'s `try_lock` fast-path guard is dropped
            // immediately after the check — the refresh_lock is only
            // truly *held* by the spawned background task, which acquires
            // it AFTER `request_device_code` returns and then blocks in
            // the poll loop (which sleeps `interval.max(5)+1` ≈ 6s before
            // its first HTTP poll). So the reliable ordering is:
            //   1. request 1 returns 200 (device code issued),
            //   2. its spawned task acquires refresh_lock and parks in
            //      the ~6s poll sleep,
            //   3. request 2 hits try_lock while the lock is held →
            //      "already in progress" → structured 409 Conflict.
            // The device-code mock is instant; the second request must
            // arrive during the spawned task's poll sleep, which is why
            // we await request 1 fully and then poll for the 409 with a
            // short retry budget (well under the ~6s hold window).
            let mut env = env_lock();

            let server = MockServer::start().await;
            env.set_var("LLMPROXY_TEST_GITHUB_BASE_URL", &server.uri());

            Mock::given(method("POST"))
                .and(path("/login/device/code"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "device_code": "code-slow",
                    "user_code": "SLOW",
                    "verification_uri": "https://example.test/device",
                    "expires_in": 600,
                    "interval": 5,
                })))
                .mount(&server)
                .await;
            // The poll loop will fire one access_token request after its
            // first sleep; answer with authorization_pending so it keeps
            // holding the lock (never completes) for the test's lifetime.
            Mock::given(method("POST"))
                .and(path("/login/oauth/access_token"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "error": "authorization_pending"
                })))
                .mount(&server)
                .await;

            let (_dir, provider) = new_copilot(&mut env);
            let app = build_app_with_copilot(provider);

            let mk_req = || {
                Request::builder()
                    .method(Method::POST)
                    .uri("/admin/copilot/auth")
                    .body(Body::empty())
                    .unwrap()
            };

            // Request 1: expect 200 and a device code.
            let first_resp = app.clone().oneshot(mk_req()).await.unwrap();
            assert_eq!(
                first_resp.status(),
                StatusCode::OK,
                "first bootstrap must succeed"
            );

            // The spawned task acquires refresh_lock asynchronously after
            // request 1 returns. Poll request 2 until it observes the
            // held lock (409). Budget stays well under the ~6s hold.
            let mut conflict_resp = None;
            for _ in 0..50 {
                let resp = app.clone().oneshot(mk_req()).await.unwrap();
                if resp.status() == StatusCode::CONFLICT {
                    conflict_resp = Some(resp);
                    break;
                }
                // 200 means the spawned task hasn't grabbed the lock yet
                // (or already released it — impossible here since the
                // poll loop never completes). Give it a moment.
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }

            let conflict_resp =
                conflict_resp.expect("a concurrent bootstrap must eventually return 409 Conflict");

            // Inspect the 409 body: structured conflict envelope with
            // an "already in progress" message.
            let bytes = conflict_resp
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["type"], "error");
            assert_eq!(body["error"]["type"], "conflict");
            let msg = body["error"]["message"].as_str().unwrap();
            assert!(
                msg.contains("already in progress"),
                "409 message must mention 'already in progress', got: {msg}"
            );
        }

        /// Triggers the `Err(e) => { ... else { e.into_response() } }`
        /// branch of `admin_copilot_auth_handler` — i.e. start_bootstrap
        /// fails for a reason that is *not* "already in progress"
        /// (e.g. GitHub returned 500). The handler must surface it as a
        /// normal internal error response, not a 409.
        #[tokio::test]
        async fn admin_copilot_auth_returns_internal_error_when_bootstrap_fails_for_other_reason() {
            let mut env = env_lock();

            let server = MockServer::start().await;
            env.set_var("LLMPROXY_TEST_GITHUB_BASE_URL", &server.uri());

            // GitHub returns 500 on the device-code endpoint. The error
            // message will not contain "already in progress", so the
            // handler takes the `else { e.into_response() }` path.
            Mock::given(method("POST"))
                .and(path("/login/device/code"))
                .respond_with(ResponseTemplate::new(500).set_body_string("upstream error"))
                .mount(&server)
                .await;

            let (_dir, provider) = new_copilot(&mut env);
            let app = build_app_with_copilot(provider);

            let resp = app
                .oneshot(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/admin/copilot/auth")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();

            // The upstream device-code error is a `reqwest::Error` from
            // `error_for_status()` and renders as 502 (gateway failure),
            // not 409 (which is the "already in progress" branch) and not
            // a proxy-side 500.
            assert_eq!(
                resp.status(),
                StatusCode::BAD_GATEWAY,
                "non-conflict bootstrap failure must surface as 5xx, not 409"
            );
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["type"], "error");
        }

        #[tokio::test]
        async fn admin_models_copilot_group_reports_cache_state() {
            // Cold Copilot provider (private tempdir token store): the
            // catalog fetch returns None, so the group must degrade to
            // cache_state "cold" — routed through CopilotProvider's own
            // introspection rather than the generic "fetch_failed".
            let mut env = env_lock();
            let (_dir, provider) = new_copilot(&mut env);

            let cfg = Config {
                server: ServerConfig {
                    listen: "127.0.0.1:0".to_string(),
                    api_key: None,
                    expose_upstream_details: true,
                    max_request_bytes: crate::config::default_max_request_bytes(),
                },
                proxy: Default::default(),
                user_agent: crate::config::default_user_agent(),
                providers: vec![ProviderConfig::GithubCopilot {
                    auto_mode_model: None,
                    name: "copilot".to_string(),
                    vscode_version: "1.95.0".to_string(),
                    account_type: "individual".to_string(),
                    token_store_key: None,
                    model_rewrite: HashMap::new(),
                    use_proxy: false,
                rate_limit: None,
                }],
                models: vec![ModelConfig {
                    name: "m".to_string(),
                    primary: "copilot".to_string(),
                    fallback_chain: vec![],
                    cooldown_seconds: 60,
                    max_retries_per_provider: 1,
                    max_retries_total: 1,
                }],
                ..Config::default()
            };
            let cfg = Arc::new(cfg);
            let cooldown = CooldownCache::new();
            let mut providers = HashMap::new();
            providers.insert("copilot".to_string(), provider.clone() as Arc<dyn Provider>);
            let router = Arc::new(Router::new(cfg.clone(), providers, cooldown.clone()));
            let app = crate::server::build_router(AppState {
                config: cfg,
                router,
                cooldown,
                http: reqwest::Client::new(),
                copilot: Some(provider),
                usage: UsageStats::new(8),
                auth_limiter: crate::auth::AuthRateLimiter::new(),
                expose_upstream_details: true,
            });

            let resp = app
                .oneshot(
                    Request::builder()
                        .method(Method::GET)
                        .uri("/admin/models")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);

            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            let group = &body["providers"][0];
            assert_eq!(group["provider"], "copilot");
            assert_eq!(group["cache_state"], "cold");
            assert_eq!(group["source"], "discovered");
        }
    }

    #[test]
    fn build_routing_priority_prefers_primary_and_translates_rewrite() {
        use crate::config::{Config, ModelConfig, ProviderConfig, ServerConfig};
        use crate::providers::Provider;
        use std::sync::Arc;

        // CopilotProvider::new reads XDG_DATA_HOME via TokenStore::new.
        // Serialize against the token-store tests (which unset it) and keep
        // the store inside a tempdir instead of the real home directory.
        let mut env = env_lock();
        let dir = tempfile::tempdir().unwrap();
        env.set_var("XDG_DATA_HOME", dir.path());

        // copilot has a non-empty rewrite table: client "claude" →
        // upstream "gpt-x". compat is a fallback with an empty table.
        let config = Config {
            server: ServerConfig {
                listen: "127.0.0.1:0".to_string(),
                api_key: None,
                expose_upstream_details: true,
                max_request_bytes: crate::config::default_max_request_bytes(),
            },
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "compat".to_string(),
                    api_key: secret_string("k"),
                    api_base: "https://x.test".to_string(),
                    model_rewrite: HashMap::new(),
                    use_proxy: false,
                    provider_routing: None,
                    reasoning_echo: false,

                    user_agent: None,
                    referer: None,
                    headers: std::collections::BTreeMap::new(),
                    rate_limit: None,
                },
                ProviderConfig::GithubCopilot {
                    auto_mode_model: None,
                    name: "copilot".to_string(),
                    vscode_version: "1.95.0".to_string(),
                    account_type: "individual".to_string(),
                    token_store_key: None,
                    model_rewrite: HashMap::from([
                        ("claude".to_string(), "gpt-x".to_string()),
                        ("other".to_string(), "gpt-y".to_string()),
                    ]),
                    use_proxy: false,
                rate_limit: None,
                },
            ],
            models: vec![ModelConfig {
                name: "claude".to_string(),
                primary: "copilot".to_string(),
                fallback_chain: vec!["compat".to_string()],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 1,
            }],
            ..Config::default()
        };
        let providers: HashMap<String, crate::providers::SharedProvider> = HashMap::from([
            (
                "copilot".to_string(),
                Arc::new(
                    crate::providers::copilot::CopilotProvider::new(
                        "copilot".to_string(),
                        "1.95.0".to_string(),
                        "individual".to_string(),
                        None,
                        config.providers[1].model_rewrite().clone(),
                        reqwest::Client::new(),
                    )
                    .unwrap(),
                ) as Arc<dyn Provider>,
            ),
            (
                "compat".to_string(),
                crate::providers::build(&config.providers[0], reqwest::Client::new(), true)
                    .unwrap(),
            ),
        ]);

        let priority = build_routing_priority(&config, &providers);
        // Client name translated to the upstream id for the rewritten
        // provider; primary gets position 0.
        assert_eq!(
            priority.get(&("gpt-x".to_string(), "copilot".to_string())),
            Some(&(0u64, 0u64))
        );
        // Untranslated fallback keeps the client name as id, position 1.
        assert_eq!(
            priority.get(&("claude".to_string(), "compat".to_string())),
            Some(&(1u64, 1u64))
        );
        // Rewrite keys not referenced by any model chain are absent.
        assert!(!priority.contains_key(&("gpt-y".to_string(), "copilot".to_string())));
    }

    #[test]
    fn build_routing_priority_skips_providers_that_cannot_serve() {
        use crate::config::{Config, ModelConfig, ProviderConfig, ServerConfig};

        // CopilotProvider::new reads XDG_DATA_HOME via TokenStore::new.
        let mut env = env_lock();
        let dir = tempfile::tempdir().unwrap();
        env.set_var("XDG_DATA_HOME", dir.path());

        // copilot can only serve "other" (rewrite key); the chain asks for
        // "claude", which it cannot serve — so no entry for copilot at all,
        // while compat (empty rewrite = serve anything) is registered.
        let config = Config {
            server: ServerConfig {
                listen: "127.0.0.1:0".to_string(),
                api_key: None,
                expose_upstream_details: true,
                max_request_bytes: crate::config::default_max_request_bytes(),
            },
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![
                ProviderConfig::OpenaiCompat {
                    auto_mode_model: None,
                    name: "compat".to_string(),
                    api_key: secret_string("k"),
                    api_base: "https://x.test".to_string(),
                    model_rewrite: HashMap::new(),
                    use_proxy: false,
                    provider_routing: None,
                    reasoning_echo: false,

                    user_agent: None,
                    referer: None,
                    headers: std::collections::BTreeMap::new(),
                    rate_limit: None,
                },
                ProviderConfig::GithubCopilot {
                    auto_mode_model: None,
                    name: "copilot".to_string(),
                    vscode_version: "1.95.0".to_string(),
                    account_type: "individual".to_string(),
                    token_store_key: None,
                    model_rewrite: HashMap::from([("other".to_string(), "gpt-x".to_string())]),
                    use_proxy: false,
                rate_limit: None,
                },
            ],
            models: vec![ModelConfig {
                name: "claude".to_string(),
                primary: "copilot".to_string(),
                fallback_chain: vec![],
                cooldown_seconds: 60,
                max_retries_per_provider: 1,
                max_retries_total: 1,
            }],
            ..Config::default()
        };
        let providers: HashMap<String, crate::providers::SharedProvider> = HashMap::from([
            (
                "copilot".to_string(),
                crate::providers::build(&config.providers[1], reqwest::Client::new(), true)
                    .unwrap(),
            ),
            (
                "compat".to_string(),
                crate::providers::build(&config.providers[0], reqwest::Client::new(), true)
                    .unwrap(),
            ),
        ]);

        let priority = build_routing_priority(&config, &providers);
        assert!(priority.is_empty(), "copilot cannot serve claude");
    }

    #[test]
    fn build_routing_priority_takes_min_rank_on_duplicate_keys_and_skips_ghosts() {
        use crate::config::{Config, ModelConfig, ProviderConfig, ServerConfig};

        // CopilotProvider::new reads XDG_DATA_HOME via TokenStore::new.
        let mut env = env_lock();
        let dir = tempfile::tempdir().unwrap();
        env.set_var("XDG_DATA_HOME", dir.path());

        // copilot's rewrite maps both "m1" and "m2" to the same upstream
        // id "u". Row1 uses copilot as fallback (pos 1), row2 as primary
        // (pos 0) — the minimum position must win for ("u", "copilot").
        // Row1 also references a "ghost" provider absent from the map,
        // which must be skipped without panicking.
        let config = Config {
            server: ServerConfig {
                listen: "127.0.0.1:0".to_string(),
                api_key: None,
                expose_upstream_details: true,
                max_request_bytes: crate::config::default_max_request_bytes(),
            },
            proxy: Default::default(),
            user_agent: crate::config::default_user_agent(),
            providers: vec![ProviderConfig::GithubCopilot {
                auto_mode_model: None,
                name: "copilot".to_string(),
                vscode_version: "1.95.0".to_string(),
                account_type: "individual".to_string(),
                token_store_key: None,
                model_rewrite: HashMap::from([
                    ("m1".to_string(), "u".to_string()),
                    ("m2".to_string(), "u".to_string()),
                ]),
                use_proxy: false,
            rate_limit: None,
            }],
            models: vec![
                ModelConfig {
                    name: "m1".to_string(),
                    primary: "ghost".to_string(),
                    fallback_chain: vec!["copilot".to_string()],
                    cooldown_seconds: 60,
                    max_retries_per_provider: 1,
                    max_retries_total: 1,
                },
                ModelConfig {
                    name: "m2".to_string(),
                    primary: "copilot".to_string(),
                    fallback_chain: vec![],
                    cooldown_seconds: 60,
                    max_retries_per_provider: 1,
                    max_retries_total: 1,
                },
            ],
            ..Config::default()
        };
        let providers: HashMap<String, crate::providers::SharedProvider> = HashMap::from([(
            "copilot".to_string(),
            crate::providers::build(&config.providers[0], reqwest::Client::new(), true).unwrap(),
        )]);

        let priority = build_routing_priority(&config, &providers);
        // pos 0 from the m2 row wins over pos 1 from the m1 row; the seq
        // component reflects insertion order across config.models.
        assert_eq!(
            priority.get(&("u".to_string(), "copilot".to_string())),
            Some(&(0u64, 1u64)),
            "duplicate key must keep the minimum chain position"
        );
        // The ghost provider never lands in the table.
        assert_eq!(priority.len(), 1);
    }

    fn rank_of(
        priority: &HashMap<(String, String), (u64, u64)>,
        id: &str,
        provider: &str,
    ) -> EntryRank {
        entry_rank(&json!({"id": id, "owned_by": provider}), priority)
    }

    #[test]
    fn dedup_by_priority_registered_beats_unregistered_and_static() {
        let mut priority = HashMap::new();
        priority.insert(("shared".to_string(), "primary".to_string()), (0u64, 0u64));

        let mut entries = vec![
            json!({"id": "shared", "owned_by": "llmproxy"}),
            json!({"id": "shared", "owned_by": "fallback"}),
            json!({"id": "shared", "owned_by": "primary"}),
        ];
        dedup_models_by_routing_priority(&mut entries, &priority);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["owned_by"], "primary");

        // Without any registered entry, an unregistered discovered entry
        // beats the static placeholder.
        let mut entries = vec![
            json!({"id": "shared", "owned_by": "llmproxy"}),
            json!({"id": "shared", "owned_by": "somewhere"}),
        ];
        dedup_models_by_routing_priority(&mut entries, &priority);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["owned_by"], "somewhere");

        // And with nothing else claiming the id, static survives.
        let mut entries = vec![json!({"id": "shared", "owned_by": "llmproxy"})];
        dedup_models_by_routing_priority(&mut entries, &priority);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["owned_by"], "llmproxy");
    }

    #[test]
    fn dedup_by_priority_smallest_chain_position_and_declaration_seq_win() {
        let mut priority = HashMap::new();
        // Same id served by two providers; "a" is primary (pos 0).
        priority.insert(("m".to_string(), "b".to_string()), (1u64, 3u64));
        priority.insert(("m".to_string(), "a".to_string()), (0u64, 2u64));
        // Cross-ModelConfig tie on position: smaller declaration seq wins.
        priority.insert(("n".to_string(), "y".to_string()), (0u64, 5u64));
        priority.insert(("n".to_string(), "x".to_string()), (0u64, 7u64));

        let mut entries = vec![
            json!({"id": "m", "owned_by": "b"}),
            json!({"id": "m", "owned_by": "a"}),
            json!({"id": "n", "owned_by": "x"}),
            json!({"id": "n", "owned_by": "y"}),
        ];
        dedup_models_by_routing_priority(&mut entries, &priority);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0]["owned_by"], "a");
        assert_eq!(entries[1]["owned_by"], "y");
    }

    #[test]
    fn dedup_by_priority_unregistered_pick_is_deterministic() {
        // No priority entries: two unregistered providers claim the same
        // id — the lexicographically smallest provider name must win so
        // the result does not depend on HashMap iteration order.
        let priority = HashMap::new();
        let mut entries = vec![
            json!({"id": "m", "owned_by": "zeta"}),
            json!({"id": "m", "owned_by": "alpha"}),
        ];
        dedup_models_by_routing_priority(&mut entries, &priority);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["owned_by"], "alpha");
    }

    #[test]
    fn dedup_by_priority_filters_empty_ids_and_keeps_first_seen_order() {
        let priority = HashMap::new();
        let mut entries = vec![
            json!({"id": ""}),
            json!({"not_id": "c"}),
            json!({"id": "b"}),
            json!({"id": "a"}),
            json!({"id": "b", "dup": true}),
        ];
        dedup_models_by_routing_priority(&mut entries, &priority);
        let ids: Vec<&str> = entries.iter().map(|e| e["id"].as_str().unwrap()).collect();
        assert_eq!(ids, vec!["b", "a"]);
    }

    #[test]
    fn entry_rank_orders_classes() {
        let mut priority = HashMap::new();
        priority.insert(("m".to_string(), "p".to_string()), (0u64, 0u64));
        let registered = rank_of(&priority, "m", "p");
        let unregistered = rank_of(&priority, "m", "q");
        let static_entry = rank_of(&priority, "m", "llmproxy");
        assert!(registered < unregistered);
        assert!(unregistered < static_entry);
    }

    // A slow upstream (wiremock delay) must not stall the endpoint: the
    // per-call timeout converts the hang into a degraded None well under
    // the shared client's 600 s default.
    #[tokio::test]
    async fn fetch_models_with_timeout_returns_none_on_hang() {
        use std::time::Duration;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_secs(30))
                    .set_body_json(json!({"object": "list", "data": []})),
            )
            .mount(&server)
            .await;

        let provider = crate::providers::build(
            &crate::config::ProviderConfig::OpenaiCompat {
                auto_mode_model: None,
                name: "slow".to_string(),
                api_key: secret_string("k"),
                api_base: server.uri(),
                model_rewrite: HashMap::new(),
                use_proxy: false,
                provider_routing: None,
                reasoning_echo: false,

                user_agent: None,
                referer: None,
                headers: std::collections::BTreeMap::new(),
                rate_limit: None,
            },
            reqwest::Client::new(),
            true,
        )
        .unwrap();

        let started = std::time::Instant::now();
        let out = fetch_models_with_timeout(&provider, Duration::from_millis(100)).await;
        assert!(out.is_none(), "timed-out fetch must degrade to None");
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "must return at the timeout, not after the upstream delay"
        );
    }
}
