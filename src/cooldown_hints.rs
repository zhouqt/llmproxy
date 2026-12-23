//! Recovery-time extraction from upstream error responses.
//!
//! Upstreams signal a rate limit or quota window reset in a handful of
//! header and body shapes. This module turns those shapes into one
//! provider-agnostic [`RecoveryHint`] (a relative delay plus where it came
//! from). It is deliberately free of provider profiles and third-party
//! parsing crates: callers pass the response headers and body, and an
//! unparseable or out-of-range hint simply yields `None` so the router
//! falls back to exponential backoff.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use reqwest::header::{HeaderMap, HeaderValue};
use serde_json::Value;

/// Longest explicit recovery time we accept. A hint farther in the future
/// than this (or more than 31 days from now) is treated as malformed.
pub const MAX_RECOVERY_HINT: Duration = Duration::from_secs(31 * 24 * 60 * 60);

/// Only inspect this much of an error body as text. JSON parsing still
/// sees the full body (the caller already holds it in memory); the text
/// scanner stops here to bound work on huge HTML pages.
const MAX_BODY_TEXT_BYTES: usize = 64 * 1024;

/// Longest relative delay accepted from free-form error text. The text
/// scanner can see echoed prompt content, so a scraped "resets in ..."
/// must not bench a provider for weeks or the full 31-day cap.
const MAX_TEXT_RELATIVE_HINT: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// Where an explicit recovery time came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoverySource {
    Header,
    Body,
}

impl RecoverySource {
    pub fn as_str(self) -> &'static str {
        match self {
            RecoverySource::Header => "header",
            RecoverySource::Body => "body",
        }
    }
}

/// A validated explicit recovery time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecoveryHint {
    pub delay: Duration,
    pub source: RecoverySource,
}

/// Extract the longest valid explicit recovery time from response headers
/// and body. Relative hints must be positive and at most 31 days; absolute
/// timestamps must be in the future and at most 31 days away. Invalid
/// candidates are ignored. Header and body candidates compete by delay,
/// with a header winning a tie.
pub fn extract_recovery_hint(
    headers: &HeaderMap,
    body: &str,
    now: SystemTime,
) -> Option<RecoveryHint> {
    extract_recovery_hint_with(headers, body, now, true)
}

/// Status-aware extraction used by the upstream-error path: generic
/// `Retry-After` headers are honoured on every status, while rate-limit
/// reset headers and body hints are only read for quota-class statuses
/// (402/403/429/451). A 5xx carrying routine rate-limit telemetry
/// therefore keeps the normal transient backoff instead of being benched
/// for the telemetry window.
pub fn extract_recovery_hint_for_status(
    status: u16,
    headers: &HeaderMap,
    body: &str,
    now: SystemTime,
) -> Option<RecoveryHint> {
    let allow_quota_hints = matches!(status, 402 | 403 | 429 | 451);
    extract_recovery_hint_with(headers, body, now, allow_quota_hints)
}

fn extract_recovery_hint_with(
    headers: &HeaderMap,
    body: &str,
    now: SystemTime,
    allow_quota_hints: bool,
) -> Option<RecoveryHint> {
    let mut best: Option<RecoveryHint> = None;

    for (name, value) in headers.iter() {
        let Ok(text) = value.to_str() else {
            continue;
        };
        if let Some(delay) = parse_header(name.as_str(), text, headers, now, allow_quota_hints) {
            consider(&mut best, RecoverySource::Header, delay);
        }
    }
    if !allow_quota_hints {
        return best;
    }

    let mut body_best: Option<Duration> = None;
    if let Ok(value) = serde_json::from_str::<Value>(body) {
        collect_json_hints(&value, now, 0, &mut body_best);
        collect_json_text_hints(&value, now, 0, &mut body_best);
    } else {
        collect_text_hints(body_text_prefix(body), now, &mut body_best);
    }
    if let Some(delay) = body_best {
        consider(&mut best, RecoverySource::Body, delay);
    }

    best
}

fn consider(best: &mut Option<RecoveryHint>, source: RecoverySource, delay: Duration) {
    if !is_valid_relative(delay) {
        return;
    }
    match best {
        None => *best = Some(RecoveryHint { delay, source }),
        Some(current) => {
            if delay > current.delay
                || (delay == current.delay
                    && current.source == RecoverySource::Body
                    && source == RecoverySource::Header)
            {
                *best = Some(RecoveryHint { delay, source });
            }
        }
    }
}

fn is_valid_relative(delay: Duration) -> bool {
    !delay.is_zero() && delay <= MAX_RECOVERY_HINT
}

fn body_text_prefix(body: &str) -> &str {
    let mut end = body.len().min(MAX_BODY_TEXT_BYTES);
    while end > 0 && !body.is_char_boundary(end) {
        end -= 1;
    }
    &body[..end]
}

// ─── Headers ──────────────────────────────────────────────────────────────

fn parse_header(
    raw_name: &str,
    value: &str,
    headers: &HeaderMap,
    now: SystemTime,
    allow_quota_hints: bool,
) -> Option<Duration> {
    let name = raw_name.to_ascii_lowercase();
    let value = value.trim();
    if name == "retry-after-ms" {
        let ms = parse_u64(value)?;
        return validate_relative_duration(Duration::from_millis(ms));
    }
    if name == "retry-after" {
        if let Some(secs) = parse_u64(value) {
            return validate_relative_duration(Duration::from_secs(secs));
        }
        let timestamp = parse_imf_fixdate(value)?;
        return delay_from_absolute(timestamp, now);
    }
    if !allow_quota_hints {
        return None;
    }
    let compact = name.replace('-', "");
    if compact.contains("ratelimit") && name.contains("reset") {
        if let Some(status) = corresponding_status_header(&name, headers) {
            if !status_is_restricted(status) {
                return None;
            }
        }
        return parse_reset_header_value(value, now);
    }
    None
}

fn corresponding_status_header<'a>(name: &str, headers: &'a HeaderMap) -> Option<&'a HeaderValue> {
    let idx = name.find("reset")?;
    let mut candidate = String::with_capacity(name.len() + 1);
    candidate.push_str(&name[..idx]);
    candidate.push_str("status");
    candidate.push_str(&name[idx + "reset".len()..]);
    headers.get(candidate.as_str())
}

fn status_is_restricted(value: &HeaderValue) -> bool {
    let Ok(text) = value.to_str() else {
        return false;
    };
    let status = text.trim().to_ascii_lowercase();
    if status.is_empty()
        || status == "allowed"
        || status == "ok"
        || status.starts_with("allowed_")
        || status == "unlimited"
        || status == "unthrottled"
        || status == "no_limit"
        || (status.starts_with("not_") && status != "not_allowed")
    {
        return false;
    }
    status == "rejected"
        || status == "limited"
        || status == "rate_limited"
        || status == "throttled"
        || status == "blocked"
        || status == "denied"
        || status == "exceeded"
        || status == "exhausted"
        || status == "restricted"
        || status == "unavailable"
        || status == "not_allowed"
        || status.contains("limit")
        || status.contains("reject")
}

fn parse_reset_header_value(value: &str, now: SystemTime) -> Option<Duration> {
    let value = value.trim();
    if let Some(raw) = parse_u64(value) {
        // Retry/reset headers use one of three numeric shapes: a relative
        // number of seconds, a Unix epoch in seconds, or a Unix epoch in
        // milliseconds. Magnitude distinguishes them.
        if raw >= 1_000_000_000_000 {
            let timestamp = UNIX_EPOCH.checked_add(Duration::from_millis(raw))?;
            return delay_from_absolute(timestamp, now);
        }
        if raw >= 1_000_000_000 {
            let timestamp = UNIX_EPOCH.checked_add(Duration::from_secs(raw))?;
            return delay_from_absolute(timestamp, now);
        }
        return validate_relative_duration(Duration::from_secs(raw));
    }
    // Anthropic-style reset headers carry an RFC3339 timestamp; HTTP-date
    // is accepted too. Compound durations such as `6m0s` come last.
    if let Some(timestamp) = parse_rfc3339(value).or_else(|| parse_imf_fixdate(value)) {
        return delay_from_absolute(timestamp, now);
    }
    let delay = parse_compound_duration(value, true)?;
    validate_relative_duration(delay)
}

fn parse_u64(value: &str) -> Option<u64> {
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    value.parse::<u64>().ok()
}

fn validate_relative_duration(delay: Duration) -> Option<Duration> {
    is_valid_relative(delay).then_some(delay)
}

fn validate_text_relative(delay: Duration) -> Option<Duration> {
    (!delay.is_zero() && delay <= MAX_TEXT_RELATIVE_HINT).then_some(delay)
}

fn delay_from_absolute(timestamp: SystemTime, now: SystemTime) -> Option<Duration> {
    let delay = timestamp.duration_since(now).ok()?;
    (delay > Duration::ZERO && delay <= MAX_RECOVERY_HINT).then_some(delay)
}

// ─── Body JSON ────────────────────────────────────────────────────────────

fn collect_json_hints(value: &Value, now: SystemTime, depth: usize, best: &mut Option<Duration>) {
    if depth > 32 {
        return;
    }
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                let lower = key.to_ascii_lowercase();
                let candidate = match lower.as_str() {
                    "resets_at" | "reset_at" => parse_json_absolute(child, now),
                    "resets_in_seconds" | "retry_after_seconds" => {
                        parse_json_relative(child, false)
                    }
                    "retry_after_ms" => parse_json_relative(child, true),
                    "retry_after" => parse_json_retry_after(child, now),
                    _ => None,
                };
                if let Some(delay) = candidate.filter(|d| is_valid_relative(*d)) {
                    *best = Some(best.map_or(delay, |current| current.max(delay)));
                }
                if matches!(child, Value::Object(_) | Value::Array(_)) {
                    collect_json_hints(child, now, depth + 1, best);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                if matches!(item, Value::Object(_) | Value::Array(_)) {
                    collect_json_hints(item, now, depth + 1, best);
                }
            }
        }
        _ => {}
    }
}

fn collect_json_text_hints(
    value: &Value,
    now: SystemTime,
    depth: usize,
    best: &mut Option<Duration>,
) {
    if depth > 32 {
        return;
    }
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                match child {
                    Value::String(text) if is_message_key(key) => {
                        collect_text_hints(text, now, best);
                    }
                    Value::Object(_) | Value::Array(_) => {
                        collect_json_text_hints(child, now, depth + 1, best);
                    }
                    _ => {}
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                if matches!(item, Value::Object(_) | Value::Array(_)) {
                    collect_json_text_hints(item, now, depth + 1, best);
                }
            }
        }
        _ => {}
    }
}

/// JSON keys whose string values are upstream error wording. Text hints in
/// any other field are not trusted: an echoed prompt or model output can
/// contain a sentence that looks like a reset time.
fn is_message_key(key: &str) -> bool {
    matches!(
        key.to_ascii_lowercase().as_str(),
        "message" | "msg" | "error" | "detail" | "reason" | "description" | "error_description"
    )
}

fn parse_json_absolute(value: &Value, now: SystemTime) -> Option<Duration> {
    match value {
        Value::String(text) => {
            let timestamp = parse_rfc3339(text.trim())?;
            delay_from_absolute(timestamp, now)
        }
        Value::Number(num) => {
            let raw = num.as_u64()?;
            let timestamp = if raw >= 1_000_000_000_000 {
                UNIX_EPOCH.checked_add(Duration::from_millis(raw))?
            } else {
                UNIX_EPOCH.checked_add(Duration::from_secs(raw))?
            };
            delay_from_absolute(timestamp, now)
        }
        _ => None,
    }
}

fn parse_json_relative(value: &Value, millis: bool) -> Option<Duration> {
    let delay = match value {
        Value::Number(num) => {
            if let Some(n) = num.as_u64() {
                if millis {
                    Duration::from_millis(n)
                } else {
                    Duration::from_secs(n)
                }
            } else {
                let f = num.as_f64()?;
                if !f.is_finite() || f <= 0.0 {
                    return None;
                }
                let secs = if millis { f / 1000.0 } else { f };
                Duration::try_from_secs_f64(secs).ok()?
            }
        }
        Value::String(text) => {
            let n = parse_u64(text.trim())?;
            if millis {
                Duration::from_millis(n)
            } else {
                Duration::from_secs(n)
            }
        }
        _ => return None,
    };
    validate_relative_duration(delay)
}

fn parse_json_retry_after(value: &Value, now: SystemTime) -> Option<Duration> {
    match value {
        Value::Number(_) => {
            // Numeric `retry_after` is a relative number of seconds unless
            // it is clearly an epoch timestamp.
            let raw = value.as_u64()?;
            if raw >= 1_000_000_000 {
                let timestamp = if raw >= 1_000_000_000_000 {
                    UNIX_EPOCH.checked_add(Duration::from_millis(raw))?
                } else {
                    UNIX_EPOCH.checked_add(Duration::from_secs(raw))?
                };
                delay_from_absolute(timestamp, now)
            } else {
                validate_relative_duration(Duration::from_secs(raw))
            }
        }
        Value::String(text) => {
            let trimmed = text.trim();
            if let Some(epoch) = parse_rfc3339(trimmed) {
                return delay_from_absolute(epoch, now);
            }
            if let Some(secs) = parse_u64(trimmed) {
                return validate_relative_duration(Duration::from_secs(secs));
            }
            validate_relative_duration(parse_compound_duration(trimmed, false)?)
        }
        _ => None,
    }
}

// ─── Body text ────────────────────────────────────────────────────────────

fn collect_text_hints(text: &str, now: SystemTime, best: &mut Option<Duration>) {
    for pattern in ["resets in", "reset in", "retry after", "try again in"] {
        for idx in find_ascii_case_insensitive_all(text, pattern) {
            let rest = &text[idx + pattern.len()..];
            if let Some(delay) = parse_text_duration_at(rest).and_then(validate_text_relative) {
                *best = Some(best.map_or(delay, |current| current.max(delay)));
            }
        }
    }
    for pattern in ["resets at", "reset at"] {
        for idx in find_ascii_case_insensitive_all(text, pattern) {
            let rest = text[idx + pattern.len()..].trim_start();
            let token = rest
                .trim_start_matches(['"', '\'', '`'])
                .split(|c: char| {
                    c.is_whitespace()
                        || matches!(c, ',' | ';' | ')' | ']' | '}' | '"' | '\'' | '`')
                })
                .next()
                .unwrap_or("")
                .trim_end_matches(['.', ':', '!', '?']);
            if let Some(timestamp) = parse_rfc3339(token) {
                if let Some(delay) = delay_from_absolute(timestamp, now) {
                    *best = Some(best.map_or(delay, |current| current.max(delay)));
                }
            }
        }
    }
}

fn find_ascii_case_insensitive_all(haystack: &str, needle: &str) -> Vec<usize> {
    let hay = haystack.as_bytes();
    let needle = needle.as_bytes();
    let mut out = Vec::new();
    if needle.is_empty() || hay.len() < needle.len() {
        return out;
    }
    let mut i = 0;
    while i + needle.len() <= hay.len() {
        if hay[i..i + needle.len()].eq_ignore_ascii_case(needle) {
            out.push(i);
            i += needle.len();
        } else {
            i += 1;
        }
    }
    out
}

/// Parse one or more duration components starting at `text`, returning the
/// total duration. Units may be short (`4h 57m`) or spelled out
/// (`30 seconds`), an optional `and` may join two components, and a
/// component may carry a fractional value (`1.5 seconds`).
fn parse_text_duration_at(text: &str) -> Option<Duration> {
    let bytes = text.as_bytes();
    let mut cursor = 0usize;
    let mut total_ms: u64 = 0;
    let mut components = 0usize;
    loop {
        skip_ascii_whitespace(bytes, &mut cursor);
        if components > 0 && starts_with_word(bytes, cursor, b"and") {
            cursor += 3;
            skip_ascii_whitespace(bytes, &mut cursor);
        }
        if cursor >= bytes.len() || !bytes[cursor].is_ascii_digit() {
            break;
        }
        let (whole, frac, scale) = parse_decimal(bytes, &mut cursor)?;
        skip_ascii_whitespace(bytes, &mut cursor);
        let unit_start = cursor;
        while cursor < bytes.len() && bytes[cursor].is_ascii_alphabetic() {
            cursor += 1;
        }
        if cursor == unit_start {
            break;
        }
        let unit = std::str::from_utf8(&bytes[unit_start..cursor])
            .ok()?
            .to_ascii_lowercase();
        let unit_ms: u64 = match unit.as_str() {
            "d" | "day" | "days" => 86_400_000,
            "h" | "hr" | "hrs" | "hour" | "hours" => 3_600_000,
            "m" | "min" | "mins" | "minute" | "minutes" => 60_000,
            "s" | "sec" | "secs" | "second" | "seconds" => 1_000,
            _ => {
                if components == 0 {
                    return None;
                }
                break;
            }
        };
        let add = decimal_to_millis(whole, frac, scale, unit_ms)?;
        total_ms = total_ms.checked_add(add)?;
        components += 1;
        if components >= 4 || total_ms > MAX_RECOVERY_HINT.as_millis() as u64 + 86_400_000 {
            break;
        }
    }
    if components == 0 {
        return None;
    }
    validate_relative_duration(Duration::from_millis(total_ms))
}

fn skip_ascii_whitespace(bytes: &[u8], cursor: &mut usize) {
    while *cursor < bytes.len() && bytes[*cursor].is_ascii_whitespace() {
        *cursor += 1;
    }
}

fn starts_with_word(bytes: &[u8], cursor: usize, word: &[u8]) -> bool {
    let end = cursor + word.len();
    if end > bytes.len() || !bytes[cursor..end].eq_ignore_ascii_case(word) {
        return false;
    }
    end == bytes.len() || !bytes[end].is_ascii_alphabetic()
}

// ─── Duration and timestamp parsers ───────────────────────────────────────

/// Parse an unsigned decimal number at `bytes[*cursor..]` as
/// `(whole, fraction_numerator, fraction_scale)`. A trailing dot with no
/// digits after it is left unconsumed.
fn parse_decimal(bytes: &[u8], cursor: &mut usize) -> Option<(u64, u64, u64)> {
    let whole_start = *cursor;
    while *cursor < bytes.len() && bytes[*cursor].is_ascii_digit() {
        *cursor += 1;
    }
    if *cursor == whole_start {
        return None;
    }
    let whole = std::str::from_utf8(&bytes[whole_start..*cursor])
        .ok()?
        .parse::<u64>()
        .ok()?;
    let mut frac = 0u64;
    let mut scale = 1u64;
    if *cursor < bytes.len() && bytes[*cursor] == b'.' {
        let dot = *cursor;
        *cursor += 1;
        let frac_start = *cursor;
        while *cursor < bytes.len() && bytes[*cursor].is_ascii_digit() {
            if scale < 1_000_000_000 {
                frac = frac * 10 + (bytes[*cursor] - b'0') as u64;
                scale *= 10;
            }
            *cursor += 1;
        }
        if *cursor == frac_start {
            *cursor = dot;
        }
    }
    Some((whole, frac, scale))
}

/// Convert a parsed decimal scaled by `unit_ms` into milliseconds.
fn decimal_to_millis(whole: u64, frac: u64, scale: u64, unit_ms: u64) -> Option<u64> {
    let whole_ms = whole.checked_mul(unit_ms)?;
    let frac_ms = frac.checked_mul(unit_ms)? / scale;
    whole_ms.checked_add(frac_ms)
}

/// Parse a compound duration such as `6m0s`, `1h30m15s` or `2m59.56s`.
/// When `allow_ms` is false, `m` always means minutes.
fn parse_compound_duration(text: &str, allow_ms: bool) -> Option<Duration> {
    let bytes = text.trim().as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut cursor = 0usize;
    let mut total_ms: u64 = 0;
    let mut components = 0usize;
    while cursor < bytes.len() {
        let (whole, frac, scale) = parse_decimal(bytes, &mut cursor)?;
        let unit_start = cursor;
        while cursor < bytes.len() && bytes[cursor].is_ascii_alphabetic() {
            cursor += 1;
        }
        if cursor == unit_start {
            return None;
        }
        let unit = std::str::from_utf8(&bytes[unit_start..cursor])
            .ok()?
            .to_ascii_lowercase();
        let unit_ms: u64 = match unit.as_str() {
            "ms" if allow_ms => 1,
            "s" | "sec" => 1_000,
            "m" | "min" => 60_000,
            "h" | "hr" => 3_600_000,
            "d" | "day" => 86_400_000,
            _ => return None,
        };
        let add = decimal_to_millis(whole, frac, scale, unit_ms)?;
        total_ms = total_ms.checked_add(add)?;
        if total_ms > MAX_RECOVERY_HINT.as_millis() as u64 {
            // Keep parsing the shape, then reject on validation? The
            // validation below sees a saturated impossible value and
            // returns None either way; stop early with an overflow.
            return None;
        }
        components += 1;
    }
    if components == 0 {
        return None;
    }
    Some(Duration::from_millis(total_ms))
}

fn parse_imf_fixdate(text: &str) -> Option<SystemTime> {
    // IMF-fixdate: "Sun, 06 Nov 1994 08:49:37 GMT"
    let mut parts = text.split_ascii_whitespace();
    let weekday = parts.next()?;
    if !weekday.ends_with(',') || weekday.len() < 4 {
        return None;
    }
    let day = parts.next()?.parse::<u32>().ok()?;
    let month_token = parts.next()?;
    let month = match month_token.to_ascii_lowercase().as_str() {
        "jan" => 1,
        "feb" => 2,
        "mar" => 3,
        "apr" => 4,
        "may" => 5,
        "jun" => 6,
        "jul" => 7,
        "aug" => 8,
        "sep" => 9,
        "oct" => 10,
        "nov" => 11,
        "dec" => 12,
        _ => return None,
    };
    let year = parts.next()?.parse::<i32>().ok()?;
    let time = parts.next()?;
    let zone = parts.next()?;
    if parts.next().is_some() || !zone.eq_ignore_ascii_case("gmt") {
        return None;
    }
    let mut hms = time.split(':');
    let hour = hms.next()?.parse::<u32>().ok()?;
    let minute = hms.next()?.parse::<u32>().ok()?;
    let second = hms.next()?.parse::<u32>().ok()?;
    if hms.next().is_some() {
        return None;
    }
    system_time_from_civil(year, month, day, hour, minute, second, 0)
}

fn parse_rfc3339(text: &str) -> Option<SystemTime> {
    let bytes = text.as_bytes();
    if bytes.len() < 20 {
        return None;
    }
    let parse_fixed = |start: usize, len: usize| -> Option<u32> {
        let slice = text.get(start..start + len)?;
        if !slice.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        slice.parse::<u32>().ok()
    };
    let year = parse_fixed(0, 4)? as i32;
    if bytes.get(4) != Some(&b'-') || bytes.get(7) != Some(&b'-') {
        return None;
    }
    let month = parse_fixed(5, 2)?;
    let day = parse_fixed(8, 2)?;
    if !matches!(bytes.get(10).copied(), Some(b'T' | b't' | b' ')) {
        return None;
    }
    let hour = parse_fixed(11, 2)?;
    if bytes.get(13) != Some(&b':') || bytes.get(16) != Some(&b':') {
        return None;
    }
    let minute = parse_fixed(14, 2)?;
    let second = parse_fixed(17, 2)?;
    let mut cursor = 19usize;
    let mut nanos: u32 = 0;
    if bytes.get(cursor) == Some(&b'.') {
        cursor += 1;
        let frac_start = cursor;
        while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
            cursor += 1;
        }
        if cursor == frac_start {
            return None;
        }
        let frac = &text[frac_start..cursor];
        let mut scale: u32 = 100_000_000;
        for b in frac.bytes().take(9) {
            nanos += (b - b'0') as u32 * scale;
            scale /= 10;
        }
    }
    let offset_secs: i64 = match bytes.get(cursor).copied() {
        Some(b'Z' | b'z') => {
            cursor += 1;
            0
        }
        Some(sign @ (b'+' | b'-')) => {
            cursor += 1;
            if cursor + 5 > bytes.len() || bytes.get(cursor + 2) != Some(&b':') {
                return None;
            }
            let off_h = parse_fixed(cursor, 2)? as i64;
            let off_m = parse_fixed(cursor + 3, 2)? as i64;
            if off_h > 23 || off_m > 59 {
                return None;
            }
            cursor += 5;
            let total = off_h * 3600 + off_m * 60;
            if sign == b'+' {
                total
            } else {
                -total
            }
        }
        _ => return None,
    };
    if cursor != bytes.len() {
        return None;
    }
    let utc = system_time_from_civil(
        year,
        month,
        day,
        hour,
        minute,
        second,
        nanos,
    )?;
    // Apply the zone offset: local time minus east-positive offset is UTC.
    if offset_secs >= 0 {
        utc.checked_sub(Duration::from_secs(offset_secs as u64))
    } else {
        utc.checked_add(Duration::from_secs((-offset_secs) as u64))
    }
}

fn system_time_from_civil(
    year: i32,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
    second: u32,
    nanos: u32,
) -> Option<SystemTime> {
    if !(1..=12).contains(&month)
        || day == 0
        || day > days_in_month(year, month)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return None;
    }
    let days = days_from_civil(year, month, day);
    let secs = days.checked_mul(86_400)?
        .checked_add((hour * 3_600 + minute * 60 + second) as i64)?;
    if secs < 0 {
        return None;
    }
    UNIX_EPOCH
        .checked_add(Duration::from_secs(secs as u64))?
        .checked_add(Duration::from_nanos(nanos as u64))
}

fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Days since 1970-01-01 (Howard Hinnant's civil-from-days inverse).
fn days_from_civil(year: i32, month: u32, day: u32) -> i64 {
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = month as i32 + if month > 2 { -3 } else { 9 };
    let doy = (153 * mp + 2) / 5 + day as i32 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era as i64 * 146_097 + doe as i64 - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqwest::header::HeaderName;

    fn now() -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(1_800_000_000)
    }

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.insert(
                HeaderName::from_bytes(name.as_bytes()).unwrap(),
                HeaderValue::from_str(value).unwrap(),
            );
        }
        map
    }

    #[test]
    fn retry_after_seconds_and_milliseconds() {
        let h = headers(&[("retry-after", "90")]);
        assert_eq!(
            extract_recovery_hint(&h, "", now()),
            Some(RecoveryHint {
                delay: Duration::from_secs(90),
                source: RecoverySource::Header
            })
        );
        let h = headers(&[("Retry-After-Ms", "1500")]);
        assert_eq!(
            extract_recovery_hint(&h, "", now()).unwrap().delay,
            Duration::from_millis(1500)
        );
    }

    #[test]
    fn retry_after_http_date() {
        let now = UNIX_EPOCH + Duration::from_secs(784_111_717);
        let h = headers(&[("retry-after", "Sun, 06 Nov 1994 08:49:37 GMT")]);
        assert_eq!(
            extract_recovery_hint(&h, "", now).unwrap().delay,
            Duration::from_secs(60)
        );
    }

    #[test]
    fn reset_headers_handle_relative_epoch_and_compound_values() {
        let h = headers(&[("x-ratelimit-reset", "120")]);
        assert_eq!(extract_recovery_hint(&h, "", now()).unwrap().delay, Duration::from_secs(120));

        let h = headers(&[("x-ratelimit-reset", "1800000300")]);
        assert_eq!(extract_recovery_hint(&h, "", now()).unwrap().delay, Duration::from_secs(300));

        let h = headers(&[("x-ratelimit-reset", "1800000300000")]);
        assert_eq!(extract_recovery_hint(&h, "", now()).unwrap().delay, Duration::from_secs(300));

        let h = headers(&[("anthropic-ratelimit-unified-5h-reset", "6m0s")]);
        assert_eq!(extract_recovery_hint(&h, "", now()).unwrap().delay, Duration::from_secs(360));

        let h = headers(&[("anthropic-ratelimit-requests-reset", "2027-01-15T08:10:00Z")]);
        assert_eq!(extract_recovery_hint(&h, "", now()).unwrap().delay, Duration::from_secs(600));

        let h = headers(&[("x-ratelimit-reset", "Sun, 15 Jan 2027 08:10:00 GMT")]);
        assert_eq!(extract_recovery_hint(&h, "", now()).unwrap().delay, Duration::from_secs(600));

        let h = headers(&[("anthropic-ratelimit-unified-5h-reset", "8m39.6s")]);
        assert_eq!(
            extract_recovery_hint(&h, "", now()).unwrap().delay,
            Duration::from_millis(519_600)
        );
    }

    #[test]
    fn reset_header_respects_status_window() {
        let allowed = headers(&[
            ("anthropic-ratelimit-unified-5h-reset", "3600"),
            ("anthropic-ratelimit-unified-5h-status", "allowed"),
        ]);
        assert_eq!(extract_recovery_hint(&allowed, "", now()), None);

        let rejected = headers(&[
            ("anthropic-ratelimit-unified-5h-reset", "3600"),
            ("anthropic-ratelimit-unified-5h-status", "rejected"),
        ]);
        assert_eq!(extract_recovery_hint(&rejected, "", now()).unwrap().delay, Duration::from_secs(3600));

        let warning = headers(&[
            ("anthropic-ratelimit-unified-5h-reset", "3600"),
            ("anthropic-ratelimit-unified-5h-status", "allowed_warning"),
        ]);
        assert_eq!(extract_recovery_hint(&warning, "", now()), None);
    }

    #[test]
    fn json_fields_cover_absolute_relative_and_milliseconds() {
        let body = r#"{"error":{"resets_at":"2027-01-15T08:10:00Z","resets_in_seconds":120,"retry_after_ms":5000}}"#;
        assert_eq!(
            extract_recovery_hint(&HeaderMap::new(), body, now()).unwrap().delay,
            Duration::from_secs(600)
        );

        let body = r#"{"error":{"resets_at":1800000300,"retry_after":90}}"#;
        assert_eq!(
            extract_recovery_hint(&HeaderMap::new(), body, now()).unwrap().delay,
            Duration::from_secs(300)
        );

        let body = r#"{"retry_after_ms":2500}"#;
        assert_eq!(
            extract_recovery_hint(&HeaderMap::new(), body, now()).unwrap().delay,
            Duration::from_millis(2500)
        );
    }

    #[test]
    fn text_patterns_parse_hours_minutes_and_full_words() {
        let body = "OpenCode Go usage limit reached (monthly, resets in 4h 57m)";
        assert_eq!(
            extract_recovery_hint(&HeaderMap::new(), body, now()).unwrap().delay,
            Duration::from_secs(4 * 3600 + 57 * 60)
        );
        let body = "Rate limited; retry after 30 seconds";
        assert_eq!(
            extract_recovery_hint(&HeaderMap::new(), body, now()).unwrap().delay,
            Duration::from_secs(30)
        );
        let body = "Please try again in 5 minutes";
        assert_eq!(
            extract_recovery_hint(&HeaderMap::new(), body, now()).unwrap().delay,
            Duration::from_secs(300)
        );
        let body = "Limit resets at 2027-01-15T12:30:00Z";
        assert_eq!(
            extract_recovery_hint(&HeaderMap::new(), body, now()).unwrap().delay,
            Duration::from_secs(4 * 3600 + 30 * 60)
        );
    }

    #[test]
    fn invalid_and_expired_candidates_are_ignored() {
        let mut best = Some(RecoveryHint {
            delay: Duration::from_secs(10),
            source: RecoverySource::Body,
        });
        consider(&mut best, RecoverySource::Header, Duration::ZERO);
        assert_eq!(
            best,
            Some(RecoveryHint {
                delay: Duration::from_secs(10),
                source: RecoverySource::Body,
            })
        );
        let body = r#"{"resets_at":"2027-01-15T07:00:00Z","resets_in_seconds":-1,"retry_after":0}"#;
        assert_eq!(extract_recovery_hint(&HeaderMap::new(), body, now()), None);
        let body = r#"{"resets_at":"2027-03-01T00:00:00Z"}"#;
        assert_eq!(extract_recovery_hint(&HeaderMap::new(), body, now()), None);
        let h = headers(&[("retry-after", "999999999999999999")]);
        assert_eq!(extract_recovery_hint(&h, "", now()), None);
        let body = "retry after certainly";
        assert_eq!(extract_recovery_hint(&HeaderMap::new(), body, now()), None);
    }

    #[test]
    fn longest_candidate_wins_and_header_wins_ties() {
        let h = headers(&[("retry-after", "60")]);
        let body = r#"{"retry_after":120}"#;
        let picked = extract_recovery_hint(&h, body, now()).unwrap();
        assert_eq!(picked.delay, Duration::from_secs(120));
        assert_eq!(picked.source, RecoverySource::Body);

        let body = r#"{"retry_after":60}"#;
        let picked = extract_recovery_hint(&h, body, now()).unwrap();
        assert_eq!(picked.delay, Duration::from_secs(60));
        assert_eq!(picked.source, RecoverySource::Header);
    }

    #[test]
    fn absolute_offset_and_rfc3339_fraction_are_parsed() {
        let body = "resets at 2027-01-15T16:10:00+08:00";
        assert_eq!(
            extract_recovery_hint(&HeaderMap::new(), body, now()).unwrap().delay,
            Duration::from_secs(600)
        );
        let body = r#"{"resets_at":"2027-01-15T08:10:00.500Z"}"#;
        assert_eq!(
            extract_recovery_hint(&HeaderMap::new(), body, now()).unwrap().delay,
            Duration::from_millis(600_500)
        );
        let body = "Rate limit exceeded; resets at 2027-01-15T08:10:00Z.";
        assert_eq!(
            extract_recovery_hint(&HeaderMap::new(), body, now()).unwrap().delay,
            Duration::from_secs(600)
        );
    }

    #[test]
    fn non_utf8_values_and_tie_handling() {
        let mut h = HeaderMap::new();
        h.insert(
            HeaderName::from_static("retry-after"),
            HeaderValue::from_bytes(b"\xff").unwrap(),
        );
        assert_eq!(extract_recovery_hint(&h, "", now()), None);

        let mut h = HeaderMap::new();
        h.insert(
            HeaderName::from_static("x-ratelimit-reset"),
            HeaderValue::from_static("60"),
        );
        h.insert(
            HeaderName::from_static("x-ratelimit-status"),
            HeaderValue::from_bytes(b"\xff").unwrap(),
        );
        assert_eq!(extract_recovery_hint(&h, "", now()), None);

        let mut best = Some(RecoveryHint {
            delay: Duration::from_secs(60),
            source: RecoverySource::Body,
        });
        consider(&mut best, RecoverySource::Header, Duration::from_secs(60));
        assert_eq!(best.unwrap().source, RecoverySource::Header);
        consider(&mut best, RecoverySource::Body, Duration::from_secs(30));
        assert_eq!(best.unwrap().delay, Duration::from_secs(60));
    }

    #[test]
    fn body_text_prefix_respects_utf8_boundary() {
        let body = format!("{}é", "a".repeat(MAX_BODY_TEXT_BYTES - 1));
        let prefix = body_text_prefix(&body);
        assert_eq!(prefix.len(), MAX_BODY_TEXT_BYTES - 1);
        assert!(body.is_char_boundary(prefix.len()));
        assert_eq!(extract_recovery_hint(&HeaderMap::new(), &body, now()), None);
    }

    #[test]
    fn reset_status_values_are_classified() {
        for status in [
            "rejected",
            "limited",
            "rate_limited",
            "throttled",
            "blocked",
            "denied",
            "exceeded",
            "exhausted",
            "restricted",
            "unavailable",
            "not_allowed",
            "tenant_limit",
            "request_rejected",
        ] {
            let h = headers(&[
                ("x-ratelimit-reset", "60"),
                ("x-ratelimit-status", status),
            ]);
            assert_eq!(
                extract_recovery_hint(&h, "", now()).unwrap().delay,
                Duration::from_secs(60),
                "status {status} must count as restricted"
            );
        }
        for status in [
            "",
            "allowed",
            "ok",
            "allowed_warning",
            "unlimited",
            "unthrottled",
            "not_limited",
            "not_rejected",
            "not_restricted",
            "no_limit",
        ] {
            let h = headers(&[
                ("x-ratelimit-reset", "60"),
                ("x-ratelimit-status", status),
            ]);
            assert_eq!(extract_recovery_hint(&h, "", now()), None, "status {status}");
        }
    }

    #[test]
    fn json_parsers_cover_numbers_strings_and_recursion() {
        let cases = [
            (r#"{"resets_at":1800000300000}"#, Duration::from_secs(300)),
            (r#"{"resets_in_seconds":"120"}"#, Duration::from_secs(120)),
            (r#"{"retry_after_ms":"1500"}"#, Duration::from_millis(1500)),
            (r#"{"resets_in_seconds":1.5}"#, Duration::from_millis(1500)),
            (r#"{"retry_after_ms":1500.0}"#, Duration::from_millis(1500)),
            (r#"{"retry_after":1800000300}"#, Duration::from_secs(300)),
            (r#"{"retry_after":1800000300000}"#, Duration::from_secs(300)),
            (r#"{"retry_after":"2027-01-15T08:05:00Z"}"#, Duration::from_secs(300)),
            (r#"{"retry_after":"90"}"#, Duration::from_secs(90)),
            (r#"{"retry_after":"2m"}"#, Duration::from_secs(120)),
            (r#"{"errors":[{"resets_in_seconds":30}]}"#, Duration::from_secs(30)),
            (r#"{"arr":[[{"retry_after":45}]]}"#, Duration::from_secs(45)),
        ];
        for (body, expected) in cases {
            assert_eq!(
                extract_recovery_hint(&HeaderMap::new(), body, now()).map(|h| h.delay),
                Some(expected),
                "body: {body}"
            );
        }

        for body in [
            r#"{"resets_at":null}"#,
            r#"{"resets_at":true}"#,
            r#"{"resets_at":1800000000}"#,
            r#"{"resets_in_seconds":-1.5}"#,
            r#"{"resets_in_seconds":1e300}"#,
            r#"{"resets_in_seconds":[]}"#,
            r#"{"resets_in_seconds":"soon"}"#,
            r#"{"retry_after":-1}"#,
            r#"{"retry_after":1.5}"#,
            r#"{"retry_after":true}"#,
            r#"{"retry_after":"not a time"}"#,
            r#"{"retry_after":"5ms"}"#,
            r#"{"retry_after_ms":"bad"}"#,
            "5",
            r#"[1,true,null]"#,
        ] {
            assert_eq!(
                extract_recovery_hint(&HeaderMap::new(), body, now()),
                None,
                "body: {body}"
            );
        }

        let mut deep = String::from("1");
        for _ in 0..35 {
            deep = format!(r#"{{"nested":{deep}}}"#);
        }
        assert_eq!(extract_recovery_hint(&HeaderMap::new(), &deep, now()), None);
    }

    #[test]
    fn text_duration_parser_handles_edges_and_failures() {
        let cases = [
            ("resets in 1h and 30m", Some(Duration::from_secs(5400))),
            (
                "try again in 2 days and 3 hours",
                Some(Duration::from_secs(2 * 86_400 + 3 * 3_600)),
            ),
            (
                "resets in 1 day 2 hours 3 minutes 4 seconds",
                Some(Duration::from_secs(86_400 + 7_200 + 180 + 4)),
            ),
            ("resets in 1d 2h 3m 4s 5s", Some(Duration::from_secs(93_784))),
            ("resets in 1h 30", Some(Duration::from_secs(3_600))),
            ("resets in 2h 3w", Some(Duration::from_secs(7_200))),
            ("resets in 1w", None),
            ("resets in 30", None),
            (
                "try again in 2m59.56s",
                Some(Duration::from_millis(179_560)),
            ),
            (
                "resets in 1.5 seconds",
                Some(Duration::from_millis(1_500)),
            ),
            ("resets in 7 days", Some(Duration::from_secs(7 * 86_400))),
            ("resets in 8 days", None),
            ("retry after 18446744073709551616 seconds", None),
            ("resets in 18446744073709551615 days", None),
            ("resets in 40d", None),
            ("resets at not-a-date", None),
        ];
        for (body, expected) in cases {
            assert_eq!(
                extract_recovery_hint(&HeaderMap::new(), body, now()).map(|h| h.delay),
                expected,
                "body: {body}"
            );
        }
    }

    #[test]
    fn reset_header_compound_units_and_invalid_values() {
        let cases = [
            ("1ms", Some(Duration::from_millis(1))),
            ("2s", Some(Duration::from_secs(2))),
            ("3m", Some(Duration::from_secs(180))),
            ("4h", Some(Duration::from_secs(14_400))),
            ("5d", Some(Duration::from_secs(432_000))),
            ("1m30s", Some(Duration::from_secs(90))),
            ("1.5s", Some(Duration::from_millis(1_500))),
            ("2m59.56s", Some(Duration::from_millis(179_560))),
            ("12.5", None),
            ("1.s", None),
            ("abc", None),
            ("10w", None),
            ("32d", None),
            ("   ", None),
            ("18446744073709551615d", None),
            ("150000000000d 150000000000d", None),
        ];
        for (value, expected) in cases {
            let h = headers(&[("x-ratelimit-reset", value)]);
            assert_eq!(
                extract_recovery_hint(&h, "", now()).map(|h| h.delay),
                expected,
                "value: {value:?}"
            );
        }
    }

    #[test]
    fn imf_fixdate_and_rfc3339_validation_branches() {
        assert_eq!(parse_imf_fixdate("Sun 06 Nov 1994 08:49:37 GMT"), None);
        assert_eq!(parse_imf_fixdate("S, 06 Nov 1994 08:49:37 GMT"), None);
        assert_eq!(parse_imf_fixdate("Sun, 06 Foo 1994 08:49:37 GMT"), None);
        assert_eq!(parse_imf_fixdate("Sun, 06 Nov 1994 08:49:37 UTC"), None);
        assert_eq!(
            parse_imf_fixdate("Sun, 06 Nov 1994 08:49:37 GMT extra"),
            None
        );
        assert_eq!(
            parse_imf_fixdate("Sun, 06 Nov 1994 08:49:37:00 GMT"),
            None
        );
        for month in [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ] {
            let date = format!("Sun, 01 {month} 2027 00:00:00 GMT");
            assert!(parse_imf_fixdate(&date).is_some(), "month {month}");
        }

        assert_eq!(parse_rfc3339("short"), None);
        assert_eq!(parse_rfc3339("20a7-01-15T08:00:00Z"), None);
        assert_eq!(parse_rfc3339("2027/01/15T08:00:00Z"), None);
        assert_eq!(parse_rfc3339("2027-01/15T08:00:00Z"), None);
        assert_eq!(parse_rfc3339("2027-01-15X08:00:00Z"), None);
        assert_eq!(parse_rfc3339("2027-01-15T08-00:00Z"), None);
        assert_eq!(parse_rfc3339("2027-01-15T08:00-00Z"), None);
        assert_eq!(parse_rfc3339("2027-01-15T08:00:00.Z"), None);
        assert_eq!(parse_rfc3339("2027-01-15T08:00:00+0800"), None);
        assert_eq!(parse_rfc3339("2027-01-15T08:00:00+24:00"), None);
        assert_eq!(parse_rfc3339("2027-01-15T08:00:00+00:60"), None);
        assert_eq!(parse_rfc3339("2027-01-15T08:00:00X"), None);
        assert_eq!(parse_rfc3339("2027-01-15T08:00:00Zx"), None);
        assert_eq!(
            parse_rfc3339("2027-01-15T08:00:00-05:00"),
            parse_rfc3339("2027-01-15T13:00:00Z")
        );
        assert_eq!(
            parse_rfc3339("2027-01-15T08:00:00+08:00"),
            parse_rfc3339("2027-01-15T00:00:00Z")
        );
        assert_eq!(parse_rfc3339("2027-02-29T08:00:00Z"), None);
        assert!(parse_rfc3339("2024-02-29T08:00:00Z").is_some());
        assert!(parse_rfc3339("2000-02-29T08:00:00Z").is_some());
        assert_eq!(parse_rfc3339("1900-02-29T08:00:00Z"), None);

        assert_eq!(system_time_from_civil(2027, 1, 1, 24, 0, 0, 0), None);
        assert_eq!(system_time_from_civil(2027, 1, 1, 0, 60, 0, 0), None);
        assert_eq!(system_time_from_civil(2027, 1, 1, 0, 0, 61, 0), None);
        assert_eq!(system_time_from_civil(1969, 12, 31, 23, 59, 59, 0), None);
        assert_eq!(days_in_month(2024, 13), 0);
    }

    /// Bodies captured from a live provider outage: the weekly-limit
    /// message carries an absolute reset timestamp, the token-plan
    /// message carries no timestamp at all (so it must fall back to the
    /// exponential backoff instead of a fixed short bench).
    #[test]
    fn upstream_rate_limit_bodies_yield_expected_hints() {
        let observed = UNIX_EPOCH + Duration::from_secs(1_797_840_000);
        let weekly = r#"{"type":"error","error":{"type":"rate_limit_error","message":"You've reached your weekly usage limit for your plan. Your limit resets at 2026-12-22T10:33:33.592Z. Please wait for the window to reset or upgrade your plan."}}"#;
        let hint = extract_recovery_hint(&HeaderMap::new(), weekly, observed)
            .expect("weekly limit reset time must be extracted");
        assert_eq!(hint.source, RecoverySource::Body);
        assert_eq!(hint.delay, Duration::from_millis(95_613_592));

        let token_plan = r#"{"type":"error","error":{"type":"rate_limit_error","message":"当前已达到 Token Plan 用量上限。为避免调用断，请升级 Token Plan 套餐，或购买积分补充用量并开启积分自动续费。"}}"#;
        assert_eq!(
            extract_recovery_hint(&HeaderMap::new(), token_plan, observed),
            None
        );
    }

    #[test]
    fn text_hints_require_message_fields_and_cap_relative_delays() {
        let body = r#"{"error":{"message":"Rate limited; resets in 4h 57m"}}"#;
        assert_eq!(
            extract_recovery_hint(&HeaderMap::new(), body, now()).unwrap().delay,
            Duration::from_secs(4 * 3600 + 57 * 60)
        );
        let body = r#"{"detail":"Please try again in 5 minutes"}"#;
        assert_eq!(
            extract_recovery_hint(&HeaderMap::new(), body, now()).unwrap().delay,
            Duration::from_secs(300)
        );

        // Echoed prompt content outside the error-wording keys is ignored.
        let body = r#"{"prompt":"resets in 30 days","input":{"text":"try again in 9 hours"}}"#;
        assert_eq!(extract_recovery_hint(&HeaderMap::new(), body, now()), None);
        // A message-field relative delay beyond the text cap is rejected.
        let body = r#"{"error":{"message":"resets in 30 days"}}"#;
        assert_eq!(extract_recovery_hint(&HeaderMap::new(), body, now()), None);
    }

    #[test]
    fn status_gate_limits_rate_limit_hints_to_quota_statuses() {
        let h = headers(&[("x-ratelimit-reset", "3600"), ("retry-after", "30")]);
        for status in [402, 403, 429, 451] {
            let hint = extract_recovery_hint_for_status(status, &h, "", now()).unwrap();
            assert_eq!(hint.delay, Duration::from_secs(3600), "status {status}");
        }
        for status in [400, 500, 503] {
            let hint = extract_recovery_hint_for_status(status, &h, "", now()).unwrap();
            assert_eq!(hint.delay, Duration::from_secs(30), "status {status}");
        }

        let h = headers(&[("x-ratelimit-reset", "3600")]);
        assert_eq!(
            extract_recovery_hint_for_status(503, &h, "", now()),
            None
        );
        let body = r#"{"error":{"message":"resets in 5 minutes"}}"#;
        assert_eq!(
            extract_recovery_hint_for_status(503, &HeaderMap::new(), body, now()),
            None
        );
        assert_eq!(
            extract_recovery_hint_for_status(429, &HeaderMap::new(), body, now())
                .unwrap()
                .delay,
            Duration::from_secs(300)
        );
    }
}
