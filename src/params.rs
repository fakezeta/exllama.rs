//! HTTP request/response parsing, OpenAI-shape JSON builders, and the
//! shared `Params` type. The inference engine lives in `engine.rs`; the
//! SSE/output plumbing in `sse.rs`; the entry-point handlers in `api.rs`.

use crate::chat::{Message, ToolCall};
use crate::engine::Engine;
use crate::json::Json;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ResponseFormat {
    #[default]
    Text,
    JsonObject,
    /// OpenAI-style `json_schema` mode. The schema itself is carried by the
    /// request-level `Constraint` (see [`crate::constrained`]); this variant
    /// only marks that a real constraint is active, so the `json_object`
    /// prompt hint does not apply.
    JsonSchema,
}

#[derive(Clone)]
pub struct Params {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub max_tokens: usize,
    pub stop: Vec<String>,
    pub seed: Option<u64>,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub logit_bias: Vec<(u32, f32)>,
    pub stop_tokens: Vec<u32>,
    pub detect_loops: bool,
    /// Emit a final SSE chunk with usage (`stream_options.include_usage`).
    pub include_usage: bool,
    pub enable_thinking: bool,
    /// OpenAI `tools` array, rendered into the system prompt by `run_chat`.
    pub tools: Option<Json>,
    /// Number of completions per prompt (`n`). Generated sequentially.
    pub n: usize,
    /// OpenAI abuse-monitoring field. Accepted and validated, otherwise unused.
    pub user: Option<String>,
    pub response_format: ResponseFormat,
    /// Grammar constraint for this request (G2). `None` leaves decoding
    /// untouched. Only present with the `grammar` feature.
    #[cfg(feature = "grammar")]
    pub constraint: Option<crate::constrained::Constraint>,
    /// Include per-token log probabilities in the response.
    pub logprobs: bool,
    /// Number of alternative tokens reported per position (top_logprobs for
    /// chat, `logprobs: N` for completions). Capped at MAX_TOP_LOGPROBS.
    pub top_logprobs: usize,
    /// Internal wall-clock deadline override. Never set from the API; tests
    /// use it to exercise the deadline path without waiting minutes.
    pub deadline: Option<Instant>,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            temperature: 0.7,
            top_p: 1.0,
            top_k: 0, // 0 = disabled
            max_tokens: 512,
            stop: Vec::new(),
            seed: None,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Vec::new(),
            stop_tokens: Vec::new(),
            detect_loops: false,
            include_usage: false,
            enable_thinking: true, // Qwen3.5-9B / 4B default
            tools: None,
            n: 1,
            user: None,
            response_format: ResponseFormat::Text,
            #[cfg(feature = "grammar")]
            constraint: None,
            logprobs: false,
            top_logprobs: 0,
            deadline: None,
        }
    }
}

/// Hard cap aligned with OpenAI (`top_logprobs` <= 20, `n` <= 128).
const MAX_TOP_LOGPROBS: usize = 20;

const MAX_N: usize = 128;

/// Cap on `top_k`: stochastic sampling selects candidates on the host from
/// one vocab-sized copy of the adjusted logits (an O(n) partition plus an
/// O(k log k) sort of the retained candidates per token), so the cap bounds
/// that host work rather than device memory. G1.2 raised it from 1024, when
/// the device sampler ran repeated argmax per candidate; 8192 keeps the sort
/// sub-millisecond at the real vocab size.
const MAX_TOP_K: usize = 8192;

const JSON_HINT: &str =
    "\n\nRespond with a single valid JSON object and nothing else. Do not use markdown code fences.";

/// JSON mode is best-effort: we strengthen the prompt but cannot constrain the
/// decoder without a grammar engine. No output validation/retry is attempted.
/// With the `grammar` feature a real constraint replaces the hint; callers
/// pass `ResponseFormat::JsonSchema` (or a tools constraint) in that case and
/// this function stays out of the way.
pub(crate) fn apply_response_format_text<'a>(
    prompt: &'a str,
    fmt: ResponseFormat,
) -> std::borrow::Cow<'a, str> {
    if fmt != ResponseFormat::JsonObject {
        return std::borrow::Cow::Borrowed(prompt);
    }
    let mut out = String::with_capacity(prompt.len() + JSON_HINT.len());
    out.push_str(prompt);
    out.push_str(JSON_HINT);
    std::borrow::Cow::Owned(out)
}

pub(crate) fn apply_response_format_chat(
    messages: &[Message],
    fmt: ResponseFormat,
) -> Vec<Message> {
    let mut out = messages.to_vec();
    if fmt != ResponseFormat::JsonObject {
        return out;
    }
    if let Some(last) = out.last_mut() {
        if last.role == "user" {
            last.content.push_str(JSON_HINT);
            return out;
        }
    }
    out.push(Message {
        role: "user".into(),
        content: JSON_HINT.trim_start().to_string(),
        ..Default::default()
    });
    out
}

/// Parse a `stop` field that may be a string, array of strings, or null.
pub(crate) fn parse_stop(v: Option<&Json>) -> Vec<String> {
    let mut out = Vec::new();
    match v {
        Some(Json::String(s)) => out.push(s.clone()),
        Some(Json::Array(a)) => {
            for x in a {
                if let Some(s) = x.as_str() {
                    out.push(s.to_string());
                }
            }
        }
        _ => {}
    }
    out
}

pub fn json_error(status: u16, message: &str, etype: &str) -> (u16, String) {
    let body = crate::json::object([(
        "error".to_string(),
        crate::json::object([
            ("message".to_string(), Json::String(message.to_string())),
            ("type".to_string(), Json::String(etype.to_string())),
            ("code".to_string(), Json::from(status)),
        ]),
    )]);
    (status, body.to_string())
}

/// Hard cap on `max_tokens` so a malformed (but positive) value cannot keep a
/// request generating forever.
const MAX_TOKENS_LIMIT: i64 = 1_000_000;

fn json_int(body: &Json, key: &str) -> Result<Option<i64>, (u16, String)> {
    match body.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(value) => value.as_i64().map(Some).ok_or_else(|| {
            json_error(
                400,
                &format!("{key} must be an integer"),
                "invalid_request_error",
            )
        }),
    }
}

fn json_f32(body: &Json, key: &str) -> Result<Option<f32>, (u16, String)> {
    match body.get(key) {
        None | Some(Json::Null) => Ok(None),
        // A finite f64 can still narrow to infinity (e.g. 1e300). Reject that
        // here: otherwise `temperature: 1e300` silently becomes uniform
        // sampling, and penalties bypass their own is_finite() re-checks.
        Some(value) => value
            .as_f64()
            .map(|n| n as f32)
            .filter(|n| n.is_finite())
            .map(Some)
            .ok_or_else(|| {
                json_error(
                    400,
                    &format!("{key} must be a finite number"),
                    "invalid_request_error",
                )
            }),
    }
}

fn parse_stop_tokens(v: Option<&Json>) -> Vec<u32> {
    v.and_then(Json::as_array)
        .into_iter()
        .flatten()
        .filter_map(|value| u32::try_from(value.as_u64()?).ok())
        .collect()
}

fn parse_logit_bias(body: &Json) -> Result<Vec<(u32, f32)>, (u16, String)> {
    let mut out = Vec::new();
    let Some(obj) = body.get("logit_bias").and_then(|v| v.as_object()) else {
        return Ok(out);
    };
    let bad = |msg: String| json_error(400, &msg, "invalid_request_error");
    for (k, v) in obj {
        let id: u32 = k
            .parse()
            .map_err(|_| bad(format!("logit_bias key '{}' must be a token id", k)))?;
        let bias = v
            .as_f64()
            .ok_or_else(|| bad(format!("logit_bias[{}] must be a number", k)))?;
        if !bias.is_finite() || bias.abs() > 100.0 {
            return Err(bad("logit_bias values must be in [-100, 100]".into()));
        }
        out.push((id, bias as f32));
    }
    Ok(out)
}

pub(crate) fn want_usage(body: &Json) -> bool {
    body.get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

pub(crate) fn check_model(body: &Json, engine: &Engine) -> Result<(), (u16, String)> {
    if let Some(name) = body.get("model").and_then(|v| v.as_str()) {
        if !name.is_empty() && name != engine.model_name {
            return Err(json_error(
                400,
                &format!(
                    "unknown model '{}'; this server serves '{}'",
                    name, engine.model_name
                ),
                "invalid_request_error",
            ));
        }
    }
    Ok(())
}

pub(crate) fn parse_params(body: &Json, engine: &Engine) -> Result<Params, (u16, String)> {
    parse_params_inner(body, engine, true)
}

pub(crate) fn parse_completion_params(
    body: &Json,
    engine: &Engine,
) -> Result<Params, (u16, String)> {
    parse_params_inner(body, engine, false)
}

fn parse_params_inner(body: &Json, engine: &Engine, chat: bool) -> Result<Params, (u16, String)> {
    let bad = |msg: &str| json_error(400, msg, "invalid_request_error");
    let mut p = Params {
        enable_thinking: engine.default_enable_thinking,
        ..Default::default()
    };

    if let Some(v) = json_f32(body, "temperature")? {
        if v < 0.0 {
            return Err(bad("temperature must be >= 0"));
        }
        p.temperature = v;
    }
    if let Some(v) = json_f32(body, "top_p")? {
        if !(v > 0.0 && v <= 1.0) {
            return Err(bad("top_p must be in (0, 1]"));
        }
        p.top_p = v;
    }
    if let Some(v) = json_int(body, "top_k")? {
        if v < 0 || (v as u64) > usize::MAX as u64 {
            return Err(bad("top_k must be a non-negative integer"));
        }
        // The device sampler implements top-k with one device tensor per
        // retained candidate; an uncapped value would try to allocate one
        // vocab-sized tensor per candidate and OOM on the first token.
        if v as u64 > MAX_TOP_K as u64 {
            return Err(bad(&format!("top_k must be <= {}", MAX_TOP_K)));
        }
        p.top_k = v as usize;
    }
    // `max_completion_tokens` wins when both are present (OpenAI behavior).
    // It is the authoritative limit, so a placeholder `max_tokens` (including
    // 0) is ignored rather than validated. A bare `max_tokens: 0` is rejected:
    // it used to silently generate the CLI default (512).
    let raw_max = json_int(body, "max_tokens")?;
    let raw_completion = json_int(body, "max_completion_tokens")?;
    let limit = if let Some(v) = raw_completion {
        if !(1..=MAX_TOKENS_LIMIT).contains(&v) {
            return Err(bad(&format!(
                "max_completion_tokens must be in [1, {}]",
                MAX_TOKENS_LIMIT
            )));
        }
        Some(v)
    } else if let Some(v) = raw_max {
        if !(1..=MAX_TOKENS_LIMIT).contains(&v) {
            return Err(bad(&format!(
                "max_tokens must be in [1, {}]",
                MAX_TOKENS_LIMIT
            )));
        }
        Some(v)
    } else {
        None
    };
    if let Some(v) = limit {
        p.max_tokens = v as usize;
    }
    if let Some(value) = body.get("seed").filter(|value| !value.is_null()) {
        p.seed = Some(
            value
                .as_u64()
                .ok_or_else(|| bad("seed must be a non-negative integer"))?,
        );
    }
    if let Some(v) = json_f32(body, "repetition_penalty")? {
        // Zero used to silently disable the penalty; reject it so a typo
        // cannot quietly change decoding behavior.
        if !v.is_finite() || v <= 0.0 {
            return Err(bad("repetition_penalty must be a finite number > 0"));
        }
        p.repetition_penalty = v;
    }
    for (key, field) in [("presence_penalty", 0usize), ("frequency_penalty", 1usize)] {
        if let Some(v) = json_f32(body, key)? {
            if !(-2.0..=2.0).contains(&v) {
                return Err(bad(&format!("{} must be in [-2, 2]", key)));
            }
            if field == 0 {
                p.presence_penalty = v;
            } else {
                p.frequency_penalty = v;
            }
        }
    }
    p.logit_bias = parse_logit_bias(body)?;
    p.stop = parse_stop(body.get("stop"));
    p.stop_tokens = parse_stop_tokens(body.get("stop"));
    p.stop_tokens
        .extend(parse_stop_tokens(body.get("stop_token_ids")));
    p.include_usage = want_usage(body);
    if let Some(value) = body.get("detect_loops") {
        p.detect_loops = value
            .as_bool()
            .ok_or((400, "detect_loops must be a boolean".into()))?;
    }
    if let Some(Json::Bool(v)) = body.get("enable_thinking") {
        p.enable_thinking = *v;
    }
    p.tools = body
        .get("tools")
        .and_then(|v| v.as_array())
        .map(|a| Json::Array(a.to_vec()));

    if let Some(v) = json_int(body, "n")? {
        if !(1..=MAX_N as i64).contains(&v) {
            return Err(bad(&format!("n must be in [1, {}]", MAX_N)));
        }
        p.n = v as usize;
    }
    match body.get("user") {
        None | Some(Json::Null) => {}
        Some(Json::String(s)) => p.user = Some(s.clone()),
        Some(_) => return Err(bad("user must be a string")),
    }
    if let Some(v) = body.get("response_format") {
        if !v.is_null() {
            let ty = v
                .get("type")
                .and_then(|t| t.as_str())
                .ok_or_else(|| bad("response_format.type must be a string"))?;
            // `json_schema` is validated and compiled by
            // `crate::constrained::parse`; here it only records the marker.
            p.response_format = match ty {
                "text" => ResponseFormat::Text,
                "json_object" => ResponseFormat::JsonObject,
                "json_schema" => ResponseFormat::JsonSchema,
                other => {
                    return Err(bad(&format!(
                        "unsupported response_format type '{}' (supported: text, json_object, json_schema)",
                        other
                    )))
                }
            };
        }
    }
    if chat {
        // Chat uses `logprobs: bool` + `top_logprobs: 0..=20`.
        match body.get("logprobs") {
            None | Some(Json::Null) => {}
            Some(Json::Bool(v)) => p.logprobs = *v,
            Some(_) => return Err(bad("logprobs must be a boolean for chat completions")),
        }
        if let Some(v) = json_int(body, "top_logprobs")? {
            if !(0..=MAX_TOP_LOGPROBS as i64).contains(&v) {
                return Err(bad(&format!(
                    "top_logprobs must be in [0, {}]",
                    MAX_TOP_LOGPROBS
                )));
            }
            p.top_logprobs = v as usize;
        }
        if p.top_logprobs > 0 && !p.logprobs {
            return Err(bad("top_logprobs requires logprobs: true"));
        }
    } else {
        // Completions use `logprobs: N` (N alternatives per token).
        if let Some(v) = json_int(body, "logprobs")? {
            if !(0..=MAX_TOP_LOGPROBS as i64).contains(&v) {
                return Err(bad(&format!(
                    "logprobs must be in [0, {}]",
                    MAX_TOP_LOGPROBS
                )));
            }
            p.logprobs = true;
            p.top_logprobs = v as usize;
        }
    }
    // Constrained-decoding request validation (G2). Runs after the plain
    // parameter parse so its 400s take precedence over generation defaults.
    #[cfg(feature = "grammar")]
    {
        let (constraint, fmt) = match crate::constrained::parse(body, chat)? {
            Some(pair) => pair,
            None => return Ok(p),
        };
        if p.n > 1 {
            return Err(bad("constrained decoding requires n = 1"));
        }
        p.constraint = Some(constraint);
        p.response_format = fmt;
        Ok(p)
    }
    #[cfg(not(feature = "grammar"))]
    {
        // Without the feature, a schema/tools request is a 400 reported by
        // the parser; json_object stays the best-effort prompt hint.
        if crate::constrained::parse(body, chat)?.is_some() {
            return Err(bad(crate::constrained::UNAVAILABLE));
        }
        Ok(p)
    }
}

pub(crate) fn want_stream(body: &Json) -> bool {
    body.get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

#[cfg(test)]
pub(crate) fn parse_messages(body: &Json) -> Result<Vec<Message>, (u16, String)> {
    parse_messages_and_images(body).map(|(messages, _)| messages)
}

/// Parse the `messages` array and collect `image_url` data URLs in order.
/// Each image part is replaced in the text content by the vision marker.
pub(crate) fn parse_messages_and_images(
    body: &Json,
) -> Result<(Vec<Message>, Vec<String>), (u16, String)> {
    let arr = body
        .get("messages")
        .and_then(|v| v.as_array())
        .ok_or_else(|| json_error(400, "messages is required", "invalid_request_error"))?;
    if arr.is_empty() {
        return Err(json_error(
            400,
            "messages must not be empty",
            "invalid_request_error",
        ));
    }
    let mut out = Vec::new();
    let mut images = Vec::new();
    for m in arr {
        let role = m
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or_else(|| json_error(400, "message.role is required", "invalid_request_error"))?
            .to_string();
        let content = match m.get("content") {
            Some(Json::String(s)) => s.clone(),
            Some(Json::Array(parts)) => {
                let mut content = String::new();
                for part in parts {
                    if part.get("type").and_then(|v| v.as_str()) == Some("image_url") {
                        if role != "user" {
                            return Err(json_error(
                                400,
                                "image_url is supported in user messages",
                                "invalid_request_error",
                            ));
                        }
                        let url = part
                            .get("image_url")
                            .and_then(|v| v.get("url"))
                            .and_then(|v| v.as_str())
                            .filter(|url| !url.is_empty())
                            .ok_or_else(|| {
                                json_error(
                                    400,
                                    "image_url.url is required",
                                    "invalid_request_error",
                                )
                            })?;
                        images.push(url.to_string());
                        content.push_str(crate::vision::IMAGE_MARKER);
                    } else if let Some(text) = part.get("text").and_then(|v| v.as_str()) {
                        content.push_str(text);
                    }
                }
                content
            }
            _ => String::new(),
        };
        let reasoning_content = m
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let name = m.get("name").and_then(|v| v.as_str()).map(str::to_string);
        let tool_calls = m.get("tool_calls").and_then(|v| v.as_array()).map(|arr| {
            arr.iter()
                .filter_map(|tc| {
                    let func = tc.get("function").unwrap_or(tc);
                    let name = func.get("name")?.as_str()?.to_string();
                    let arguments = match func.get("arguments") {
                        Some(Json::String(s)) => s.clone(),
                        Some(v @ Json::Object(_)) => v.to_string(),
                        _ => "{}".into(),
                    };
                    let id = tc
                        .get("id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    Some(ToolCall {
                        id,
                        name,
                        arguments,
                    })
                })
                .collect::<Vec<_>>()
        });
        out.push(Message {
            role,
            content,
            reasoning_content,
            tool_calls,
            name,
            #[cfg(feature = "hf-chat-template")]
            tool_call_id: m
                .get("tool_call_id")
                .and_then(Json::as_str)
                .map(str::to_owned),
        });
    }
    Ok((out, images))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::tiny_engine;
    use crate::tokenizer::Tokenizer;

    #[test]

    fn parse_params_rejects_invalid_values() {
        for body in [
            r#"{"max_tokens": -1}"#,
            r#"{"max_tokens": 2000000}"#,
            r#"{"max_tokens": 1.5}"#,
            r#"{"top_k": -1}"#,
            r#"{"top_k": 1.5}"#,
            r#"{"top_k": 8193}"#,
            r#"{"temperature": -0.5}"#,
            r#"{"temperature": 1e300}"#, // finite f64, infinite f32
            r#"{"temperature": "hot"}"#,
            r#"{"max_tokens": 0}"#,
            r#"{"max_completion_tokens": 0}"#,
            r#"{"top_p": 1.5}"#,
            r#"{"top_p": 0}"#,
            r#"{"seed": -1}"#,
            r#"{"repetition_penalty": -1}"#,
            r#"{"repetition_penalty": 0}"#,
        ] {
            let j = crate::json::parse(body).unwrap();

            assert!(parse_params(&j, &tiny_engine()).is_err(), "body={}", body);
        }

        let j = crate::json::parse(r#"{"temperature":0.7,"top_p":0.9,"max_tokens":128}"#).unwrap();

        let p = parse_params(&j, &tiny_engine()).unwrap();

        assert_eq!(p.temperature, 0.7);

        assert_eq!(p.top_p, 0.9);

        assert_eq!(p.max_tokens, 128);

        // max_completion_tokens overrides max_tokens, even a placeholder 0.

        let j = crate::json::parse(r#"{"max_tokens":0,"max_completion_tokens":64}"#).unwrap();

        assert_eq!(parse_params(&j, &tiny_engine()).unwrap().max_tokens, 64);

        // G1.2: the raised cap accepts values above the old 1024 limit.

        let j = crate::json::parse(r#"{"top_k":8192,"max_tokens":8}"#).unwrap();

        assert_eq!(parse_params(&j, &tiny_engine()).unwrap().top_k, 8192);
    }

    #[test]

    fn api_integer_fields_do_not_pass_through_floats() {
        let engine = tiny_engine();
        let input = crate::json::parse(
            r#"{"seed":18446744073709551615,"stop_token_ids":[1,2.1,4294967295,4294967296,true]}"#,
        )
        .unwrap();
        let params = parse_params(&input, &engine).unwrap();
        assert_eq!(params.seed, Some(u64::MAX));
        assert_eq!(params.stop_tokens, [1, u32::MAX]);
        for input in [
            r#"{"seed":18446744073709551616}"#,
            r#"{"max_tokens":1.0}"#,
            r#"{"max_tokens":true}"#,
        ] {
            assert_eq!(
                parse_params(&crate::json::parse(input).unwrap(), &engine)
                    .err()
                    .unwrap()
                    .0,
                400
            );
        }
    }

    #[test]
    fn parse_new_api_fields() {
        let engine = tiny_engine();

        let j = crate::json::parse(

                r#"{"n":3,"user":"u1","response_format":{"type":"json_object"},"logprobs":true,"top_logprobs":4}"#,

            )

            .unwrap();

        let p = parse_params(&j, &engine).unwrap();

        assert_eq!(p.n, 3);

        assert_eq!(p.user.as_deref(), Some("u1"));

        assert_eq!(p.response_format, ResponseFormat::JsonObject);

        assert!(p.logprobs);

        assert_eq!(p.top_logprobs, 4);

        // Completions use `logprobs: N` rather than a boolean.

        let j = crate::json::parse(r#"{"logprobs":2,"n":2}"#).unwrap();

        let p = parse_completion_params(&j, &engine).unwrap();

        assert!(p.logprobs);

        assert_eq!(p.top_logprobs, 2);

        assert_eq!(p.n, 2);

        for body in [
            r#"{"n":0}"#,
            r#"{"n":129}"#,
            r#"{"user":5}"#,
            r#"{"response_format":{"type":"json_schema"}}"#,
            r#"{"response_format":{}}"#,
            r#"{"logprobs":"yes"}"#,
            r#"{"top_logprobs":21,"logprobs":true}"#,
            r#"{"top_logprobs":1}"#, // requires logprobs: true
        ] {
            let j = crate::json::parse(body).unwrap();

            assert!(parse_params(&j, &engine).is_err(), "body={}", body);
        }

        // A complete `json_schema` request is accepted only with the
        // `grammar` feature; without it the parser rejects it as
        // unavailable (and never reaches the n = 1 check).
        let j = crate::json::parse(
            r#"{"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}}"#,
        )
        .unwrap();
        let parsed = parse_params(&j, &engine);
        #[cfg(feature = "grammar")]
        assert_eq!(parsed.unwrap().response_format, ResponseFormat::JsonSchema);
        #[cfg(not(feature = "grammar"))]
        assert!(parsed.is_err());

        // Constrained decoding with n > 1 is rejected before generation.
        #[cfg(feature = "grammar")]
        {
            let j = crate::json::parse(
                r#"{"n":2,"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}}"#,
            )
            .unwrap();
            assert!(parse_params(&j, &engine).is_err());
        }

        let j = crate::json::parse(r#"{"logprobs":21}"#).unwrap();

        assert!(parse_completion_params(&j, &engine).is_err());

        // `null` is treated as "not provided" everywhere.

        let j =
            crate::json::parse(r#"{"n":null,"user":null,"logprobs":null,"response_format":null}"#)
                .unwrap();

        let p = parse_params(&j, &engine).unwrap();

        assert_eq!(p.n, 1);

        assert!(p.user.is_none());

        assert!(!p.logprobs);
    }

    #[test]

    fn parse_messages_keeps_reasoning_names_and_tool_calls() {
        let body = crate::json::parse(

                r#"{"messages":[{"role":"assistant","content":"answer","reasoning_content":"why","name":"a","tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":{"x":1}}}]}]}"#,

            )

            .unwrap();

        let msgs = parse_messages(&body).unwrap();

        assert_eq!(msgs[0].reasoning_content.as_deref(), Some("why"));

        assert_eq!(msgs[0].name.as_deref(), Some("a"));

        let calls = msgs[0].tool_calls.as_ref().unwrap();

        assert_eq!(calls[0].name, "f");

        assert_eq!(calls[0].arguments, r#"{"x":1}"#);

        let parts = crate::json::parse(
            r#"{"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}"#,
        )
        .unwrap();

        assert_eq!(parse_messages(&parts).unwrap()[0].content, "hi");

        let with_tools = crate::json::parse(r#"{"tools":[{"type":"function"}]}"#).unwrap();

        // A tool entry without `function` is skipped by the constraint
        // parser (it only inspects well-formed strict tools) and stays a
        // prompt-only passthrough, as before.
        #[cfg(feature = "grammar")]
        assert!(parse_params(&with_tools, &tiny_engine())
            .unwrap()
            .tools
            .is_some());
        #[cfg(not(feature = "grammar"))]
        assert!(parse_params(&with_tools, &tiny_engine())
            .unwrap()
            .tools
            .is_some());
    }

    #[test]

    fn parse_params_respects_model_thinking_default() {
        let small = Engine::new(
            crate::model::tiny(),
            Tokenizer::tiny(),
            "small".into(),
            64,
            false,
        );

        let empty = crate::json::parse("{}").unwrap();

        assert!(!parse_params(&empty, &small).unwrap().enable_thinking);

        let explicit = crate::json::parse(r#"{"enable_thinking":true}"#).unwrap();

        assert!(parse_params(&explicit, &small).unwrap().enable_thinking);
    }
}
