//! OpenAI-compatible HTTP handlers: request parsing, SSE streaming, and
//! JSON responses. Handlers are `pub fn`s called from `route()` in `main.rs`.

use crate::chat::parse_tool_calls;
use crate::engine::Engine;
use crate::engine::{
    choice_seeds, gen_id, now, GenResult, Logprob, TokenLogprob, MAX_GENERATION_SECONDS,
};
use crate::http::{respond, Request, Streamer};
use crate::json::Json;
use crate::params::{
    check_model, json_error, parse_completion_params, parse_messages_and_images, parse_params,
    want_stream,
};
use crate::sse::SseOutput;
use std::cell::RefCell;
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// For `n > 1` the prompt is billed once; only completion tokens are summed
/// across choices (the choices share a single prefill).
fn usage_from(results: &[GenResult]) -> Json {
    let prompt: usize = results.first().map(|r| r.prompt_tokens).unwrap_or(0);
    let completion: usize = results.iter().map(|r| r.completion_tokens).sum();
    crate::json::object([
        ("prompt_tokens".into(), Json::from(prompt)),
        ("completion_tokens".into(), Json::from(completion)),
        ("total_tokens".into(), Json::from(prompt + completion)),
    ])
}

fn logprob_json(l: &Logprob) -> Json {
    crate::json::object([
        ("token".into(), Json::String(l.token.clone())),
        ("token_id".into(), Json::from(l.token_id)),
        (
            "logprob".into(),
            if l.logprob.is_finite() {
                Json::from(l.logprob as f64)
            } else {
                Json::Null
            },
        ),
    ])
}

fn token_logprob_json(t: &TokenLogprob) -> Json {
    crate::json::object([
        ("token".into(), Json::String(t.token.clone())),
        ("token_id".into(), Json::from(t.token_id)),
        (
            "logprob".into(),
            if t.logprob.is_finite() {
                Json::from(t.logprob as f64)
            } else {
                Json::Null
            },
        ),
        (
            "top_logprobs".into(),
            Json::Array(t.top.iter().map(logprob_json).collect()),
        ),
    ])
}

/// Chat choices carry `logprobs.content`, an array aligned with the output tokens.
fn chat_logprobs_json(tokens: &[TokenLogprob]) -> Json {
    crate::json::object([(
        "content".into(),
        Json::Array(tokens.iter().map(token_logprob_json).collect()),
    )])
}

/// Completions use the parallel-array shape with byte `text_offset`s.
fn completion_logprobs_json(tokens: &[TokenLogprob]) -> Json {
    let mut texts = Vec::new();
    let mut logps = Vec::new();
    let mut tops = Vec::new();
    let mut offsets = Vec::new();
    let mut offset = 0usize;
    for t in tokens {
        texts.push(Json::String(t.token.clone()));
        logps.push(if t.logprob.is_finite() {
            Json::from(t.logprob as f64)
        } else {
            Json::Null
        });
        // OpenAI's completions shape is an array of {token: logprob} maps,
        // not an array of bare numbers.
        tops.push(Json::Array(
            t.top
                .iter()
                .map(|x| {
                    crate::json::object([(
                        x.token.clone(),
                        if x.logprob.is_finite() {
                            Json::from(x.logprob as f64)
                        } else {
                            Json::Null
                        },
                    )])
                })
                .collect(),
        ));
        offsets.push(Json::from(offset));
        offset += t.token.len();
    }
    crate::json::object([
        ("tokens".into(), Json::Array(texts)),
        ("token_logprobs".into(), Json::Array(logps)),
        ("top_logprobs".into(), Json::Array(tops)),
        ("text_offset".into(), Json::Array(offsets)),
    ])
}

/// Incrementally extracts Qwen3.5 `<tool_call>` blocks from streamed answer
/// text. Content before a block streams normally; text inside a block is
/// withheld until it closes, then reported as a parsed call so SSE can emit
/// OpenAI `tool_calls` deltas rather than raw XML.
struct ToolCallStreamer {
    pending: String,
    next_index: usize,
}

impl ToolCallStreamer {
    const OPEN: &'static str = "<tool_call>";
    const CLOSE: &'static str = "</tool_call>";

    fn new() -> Self {
        Self {
            pending: String::new(),
            next_index: 0,
        }
    }

    /// Returns (plain content to stream, completed calls as (index, name,
    /// arguments JSON text)).
    fn push(&mut self, chunk: &str) -> (String, Vec<(usize, String, String)>) {
        self.pending.push_str(chunk);
        let mut content = String::new();
        let mut calls = Vec::new();
        loop {
            let Some(open) = self.pending.find(Self::OPEN) else {
                // Hold back the longest suffix that is also a prefix of the
                // opening tag; it may complete in a later chunk. A fixed
                // hold-back would leak earlier text into the content stream.
                let hold = crate::chat::trailing_prefix_len(&self.pending, Self::OPEN);
                let safe = self.pending.len() - hold;
                if safe > 0 {
                    content.push_str(&self.pending[..safe]);
                    self.pending.drain(..safe);
                }
                return (content, calls);
            };
            content.push_str(&self.pending[..open]);
            let after_open = open + Self::OPEN.len();
            let Some(close_rel) = self.pending[after_open..].find(Self::CLOSE) else {
                // Keep the opening marker and everything after it buffered.
                self.pending.drain(..open);
                return (content, calls);
            };
            let close = after_open + close_rel + Self::CLOSE.len();
            let block = self.pending[open..close].to_string();
            self.pending.drain(..close);
            if let Some(call) = crate::chat::parse_one_tool_call(&block, self.next_index) {
                calls.push((self.next_index, call.name, call.arguments));
                self.next_index += 1;
            }
        }
    }

    /// Flush trailing text that did not form a tool call. An unfinished block
    /// (e.g. `finish_reason=length` mid-call) is dropped rather than leaking
    /// raw `<tool_call>` XML into the content stream.
    fn finish(&mut self) -> String {
        let pending = std::mem::take(&mut self.pending);
        let end = match pending.find(Self::OPEN) {
            Some(open) => open,
            None => pending.len() - crate::chat::trailing_prefix_len(&pending, Self::OPEN),
        };
        pending[..end].to_string()
    }

    fn any_calls(&self) -> bool {
        self.next_index > 0
    }
}

/// One OpenAI `tool_calls` delta entry. `id`/`name` appear only in the first
/// fragment for a call; later fragments carry just `arguments`.
fn tool_call_delta(
    index: usize,
    id: Option<&str>,
    name: Option<&str>,
    arguments: Option<&str>,
) -> Json {
    let mut function: Vec<(String, Json)> = Vec::new();
    if let Some(n) = name {
        function.push(("name".into(), Json::String(n.into())));
    }
    if let Some(a) = arguments {
        function.push(("arguments".into(), Json::String(a.into())));
    }
    let mut call: Vec<(String, Json)> = vec![("index".into(), Json::from(index))];
    if let Some(id) = id {
        call.push(("id".into(), Json::String(id.into())));
    }
    call.push(("type".into(), Json::String("function".into())));
    call.push(("function".into(), crate::json::object(function)));
    Json::Array(vec![crate::json::object(call)])
}

#[allow(clippy::too_many_arguments)]
fn chat_chunk_json(
    id: &str,
    model: &str,
    index: usize,
    delta_role: Option<&str>,
    content: Option<&str>,
    reasoning: Option<&str>,
    finish: Option<&str>,
    logprobs: Option<Json>,
    usage: Option<Json>,
    tool_calls: Option<Json>,
) -> Json {
    let mut delta: Vec<(String, Json)> = Vec::new();
    if let Some(r) = delta_role {
        delta.push(("role".into(), Json::String(r.into())));
    }
    if let Some(c) = content {
        delta.push(("content".into(), Json::String(c.into())));
    }
    if let Some(r) = reasoning {
        delta.push(("reasoning_content".into(), Json::String(r.into())));
    }
    if let Some(tc) = tool_calls {
        delta.push(("tool_calls".into(), tc));
    }
    let mut choice: Vec<(String, Json)> = vec![
        ("index".into(), Json::from(index)),
        ("delta".into(), crate::json::object(delta)),
        (
            "finish_reason".into(),
            match finish {
                Some(f) => Json::String(f.into()),
                None => Json::Null,
            },
        ),
    ];
    if let Some(lp) = logprobs {
        choice.push(("logprobs".into(), lp));
    }
    let mut obj = vec![
        ("id".into(), Json::String(id.into())),
        (
            "object".into(),
            Json::String("chat.completion.chunk".into()),
        ),
        ("created".into(), Json::from(now())),
        ("model".into(), Json::String(model.into())),
        (
            "choices".into(),
            Json::Array(vec![crate::json::object(choice)]),
        ),
    ];
    if let Some(u) = usage {
        obj.push(("usage".into(), u));
    }
    crate::json::object(obj)
}

#[cfg(test)]
fn chat_chunk(
    id: &str,
    model: &str,
    delta_role: Option<&str>,
    content: Option<&str>,
    reasoning: Option<&str>,
    finish: Option<&str>,
) -> String {
    chat_chunk_json(
        id, model, 0, delta_role, content, reasoning, finish, None, None, None,
    )
    .to_string()
}

/// Add the extension only to a completed choice, never to intermediate deltas.
fn with_loop_detection(mut json: Json, detected: bool, chunk: bool) -> Json {
    if detected {
        let choice = if chunk {
            &mut json["choices"][0]
        } else {
            &mut json
        };
        choice["loop_detected"] = Json::Bool(true);
    }
    json
}

/// Non-streaming chat choice, including optional tool calls and logprobs.
fn chat_choice(r: &GenResult, index: usize, logprobs: bool, tools_supported: bool) -> Json {
    let (clean_text, calls) = if tools_supported {
        parse_tool_calls(&r.text)
    } else {
        (r.text.clone(), Vec::new())
    };
    let finish = if calls.is_empty() {
        r.finish_reason.clone()
    } else {
        "tool_calls".to_string()
    };
    let mut message: Vec<(String, Json)> = vec![
        ("role".into(), Json::String("assistant".into())),
        ("content".into(), Json::String(clean_text)),
    ];
    if !r.reasoning_content.is_empty() {
        message.push((
            "reasoning_content".into(),
            Json::String(r.reasoning_content.clone()),
        ));
    }
    if !calls.is_empty() {
        let arr: Vec<Json> = calls
            .iter()
            .map(|c| {
                crate::json::object([
                    ("id".into(), Json::String(c.id.clone())),
                    ("type".into(), Json::String("function".into())),
                    (
                        "function".into(),
                        crate::json::object([
                            ("name".into(), Json::String(c.name.clone())),
                            ("arguments".into(), Json::String(c.arguments.clone())),
                        ]),
                    ),
                ])
            })
            .collect();
        message.push(("tool_calls".into(), Json::Array(arr)));
    }
    with_loop_detection(
        crate::json::object([
            ("index".into(), Json::from(index)),
            ("message".into(), crate::json::object(message)),
            ("finish_reason".into(), Json::String(finish)),
            (
                "logprobs".into(),
                if logprobs {
                    chat_logprobs_json(&r.logprobs)
                } else {
                    Json::Null
                },
            ),
        ]),
        r.loop_detected,
        false,
    )
}

fn completion_choice(r: &GenResult, index: usize, logprobs: bool) -> Json {
    with_loop_detection(
        crate::json::object([
            ("text".into(), Json::String(r.text.clone())),
            ("index".into(), Json::from(index)),
            (
                "logprobs".into(),
                if logprobs {
                    completion_logprobs_json(&r.logprobs)
                } else {
                    Json::Null
                },
            ),
            (
                "finish_reason".into(),
                Json::String(r.finish_reason.clone()),
            ),
        ]),
        r.loop_detected,
        false,
    )
}

fn completion_chunk_json(
    id: &str,
    model: &str,
    index: usize,
    text: &str,
    logprobs: Option<Json>,
    finish: Option<&str>,
    usage: Option<Json>,
) -> Json {
    let mut choice: Vec<(String, Json)> = vec![
        ("text".into(), Json::String(text.into())),
        ("index".into(), Json::from(index)),
        ("logprobs".into(), logprobs.unwrap_or(Json::Null)),
    ];
    if let Some(f) = finish {
        choice.push(("finish_reason".into(), Json::String(f.into())));
    }
    let mut obj = vec![
        ("id".into(), Json::String(id.into())),
        ("object".into(), Json::String("text_completion".into())),
        ("created".into(), Json::from(now())),
        ("model".into(), Json::String(model.into())),
        (
            "choices".into(),
            Json::Array(vec![crate::json::object(choice)]),
        ),
    ];
    if let Some(u) = usage {
        obj.push(("usage".into(), u));
    }
    crate::json::object(obj)
}

/// Final SSE chunk with `choices: []` and aggregate usage, matching the
/// OpenAI convention also used by the chat endpoint.
fn completion_usage_chunk(id: &str, model: &str, usage: Json) -> Json {
    crate::json::object([
        ("id".into(), Json::String(id.into())),
        ("object".into(), Json::String("text_completion".into())),
        ("created".into(), Json::from(now())),
        ("model".into(), Json::String(model.into())),
        ("choices".into(), Json::Array(Vec::new())),
        ("usage".into(), usage),
    ])
}

pub fn handle_chat(mut stream: TcpStream, req: Request, engine: &Arc<Engine>) {
    if !engine.supports_chat() {
        let (s, b) = json_error(
            400,
            "model does not support chat completions",
            "invalid_request_error",
        );
        respond(&mut stream, s, "application/json", &b);
        return;
    }
    let _admit = match engine.try_admit() {
        Some(g) => g,
        None => {
            let (s, b) = json_error(429, "too many queued requests", "server_error");
            respond(&mut stream, s, "application/json", &b);
            return;
        }
    };
    let body: Json = match parse_body(&req) {
        Ok(b) => b,
        Err(e) => {
            let (s, b) = e;
            respond(&mut stream, s, "application/json", &b);
            return;
        }
    };
    if let Err(e) = check_model(&body, engine) {
        let (s, b) = e;
        respond(&mut stream, s, "application/json", &b);
        return;
    }
    let (messages, images) = match parse_messages_and_images(&body) {
        Ok(m) => m,
        Err(e) => {
            let (s, b) = e;
            respond(&mut stream, s, "application/json", &b);
            return;
        }
    };
    let mut params = match parse_params(&body, engine) {
        Ok(p) => p,
        Err(e) => {
            let (s, b) = e;
            respond(&mut stream, s, "application/json", &b);
            return;
        }
    };
    // One wall-clock deadline for the whole request: prefill plus every
    // choice. `generate_inner` reuses this value instead of starting a fresh
    // 300 s budget for each of `n` choices.
    params.deadline = Some(Instant::now() + Duration::from_secs(MAX_GENERATION_SECONDS));
    let stream_mode = want_stream(&body);
    let id = gen_id("chatcmpl");
    let model_name = engine.model_name.clone();
    let seeds = choice_seeds(&params, params.n);
    let tools_supported = engine.supports_tools();
    let prompt = match engine.prepare_chat_prompt(&messages, &params) {
        Ok(prompt) => prompt,
        Err(e) => {
            let (s, b) = json_error(400, &e, "invalid_request_error");
            respond(&mut stream, s, "application/json", &b);
            return;
        }
    };
    // Multimodal requests run the vision tower during prefill; `n > 1`
    // choices share that prefill like the text path.
    let prefill = if !images.is_empty() {
        match engine.prepare_image_chat_prefill(&messages, &images, &params) {
            Ok(p) => Some(p),
            Err(error) => {
                let (s, b) = json_error(400, &error, "invalid_request_error");
                respond(&mut stream, s, "application/json", &b);
                return;
            }
        }
    } else if params.n > 1 {
        match engine.prepare_prefill(&prompt.ids, params.deadline) {
            Ok(p) => Some(p),
            Err(e) => {
                let (s, b) = json_error(500, &e, "server_error");
                respond(&mut stream, s, "application/json", &b);
                return;
            }
        }
    } else {
        None
    };

    if stream_mode {
        let mut sse = Streamer::new(stream, 200, "text/event-stream");
        let mut results: Vec<GenResult> = Vec::with_capacity(params.n);
        // Interior mutability lets the token and logprob callbacks share the
        // writer; a failed write is latched so `on_token` can abort generation
        // instead of holding the model instance for a disconnected client.
        let out = SseOutput::new(&mut sse);
        let emit = |json: Json| out.emit(json);
        let mut failed = false;
        for (i, seed) in seeds.iter().enumerate() {
            // A disconnect during an earlier choice must not make the
            // remaining choices restore state and burn a forward step.
            if !out.alive() {
                break;
            }
            let mut p = params.clone();
            p.seed = *seed;
            let mut tool_stream = ToolCallStreamer::new();
            // OpenAI sends a separate role chunk for every choice.
            let _ = out.emit(chat_chunk_json(
                &id,
                &model_name,
                i,
                Some("assistant"),
                None,
                None,
                None,
                None,
                None,
                None,
            ));
            let res = engine.run_prepared_chat(
                &prompt,
                &p,
                prefill.as_ref(),
                |chunk, is_reasoning| {
                    if !out.alive() {
                        return false;
                    }
                    if chunk.is_empty() {
                        return true;
                    }
                    if is_reasoning {
                        return emit(chat_chunk_json(
                            &id,
                            &model_name,
                            i,
                            None,
                            None,
                            Some(chunk),
                            None,
                            None,
                            None,
                            None,
                        ));
                    }
                    // Strip `<tool_call>` XML from the content stream and
                    // report the parsed calls as OpenAI tool-call deltas.
                    let (content, calls) = if tools_supported {
                        tool_stream.push(chunk)
                    } else {
                        (chunk.to_owned(), Vec::new())
                    };
                    let mut ok = true;
                    if !content.is_empty() {
                        ok &= emit(chat_chunk_json(
                            &id,
                            &model_name,
                            i,
                            None,
                            Some(&content),
                            None,
                            None,
                            None,
                            None,
                            None,
                        ));
                    }
                    for (tc_index, name, arguments) in calls {
                        let call_id = format!("call_{}", tc_index);
                        ok &= emit(chat_chunk_json(
                            &id,
                            &model_name,
                            i,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            Some(tool_call_delta(tc_index, Some(&call_id), Some(&name), None)),
                        ));
                        // OpenAI streams arguments in fragments.
                        let mut rest = arguments.as_str();
                        while !rest.is_empty() {
                            let mut end = rest.len().min(64);
                            while end > 0 && !rest.is_char_boundary(end) {
                                end -= 1;
                            }
                            ok &= emit(chat_chunk_json(
                                &id,
                                &model_name,
                                i,
                                None,
                                None,
                                None,
                                None,
                                None,
                                None,
                                Some(tool_call_delta(tc_index, None, None, Some(&rest[..end]))),
                            ));
                            rest = &rest[end..];
                        }
                    }
                    ok && out.alive()
                },
                |lp| {
                    if p.logprobs {
                        emit(chat_chunk_json(
                            &id,
                            &model_name,
                            i,
                            None,
                            None,
                            None,
                            None,
                            Some(chat_logprobs_json(std::slice::from_ref(lp))),
                            None,
                            None,
                        ));
                    }
                },
            );
            match res {
                Ok(r) => {
                    // Flush any trailing plain text the streamer held back
                    // while waiting for a possible tool-call marker.
                    let tail = tool_stream.finish();
                    if !tail.is_empty() {
                        emit(chat_chunk_json(
                            &id,
                            &model_name,
                            i,
                            None,
                            Some(&tail),
                            None,
                            None,
                            None,
                            None,
                            None,
                        ));
                    }
                    let finish = if tools_supported
                        && (tool_stream.any_calls() || !parse_tool_calls(&r.text).1.is_empty())
                    {
                        "tool_calls"
                    } else {
                        r.finish_reason.as_str()
                    };
                    emit(with_loop_detection(
                        chat_chunk_json(
                            &id,
                            &model_name,
                            i,
                            None,
                            None,
                            None,
                            Some(finish),
                            None,
                            None,
                            None,
                        ),
                        r.loop_detected,
                        true,
                    ));
                    results.push(r);
                }
                Err(e) => {
                    out.raw(&format!(
                        "data: {}\n\n",
                        json_error(500, &e, "server_error").1
                    ));
                    failed = true;
                    break;
                }
            }
        }
        let write_failed = !out.alive();
        let sse = out.into_inner();
        if failed || write_failed {
            sse.write_chunk("data: [DONE]\n\n");
            sse.end();
            return;
        }
        // Final chunk carries aggregate usage (OpenAI uses choices: []).
        let mut final_chunk: Vec<(String, Json)> = vec![
            ("id".into(), Json::String(id.clone())),
            (
                "object".into(),
                Json::String("chat.completion.chunk".into()),
            ),
            ("created".into(), Json::from(now())),
            ("model".into(), Json::String(model_name.clone())),
            ("choices".into(), Json::Array(Vec::new())),
        ];
        if params.include_usage {
            final_chunk.push(("usage".into(), usage_from(&results)));
        }
        sse.write_chunk(&format!("data: {}\n\n", crate::json::object(final_chunk)));
        sse.write_chunk("data: [DONE]\n\n");
        sse.end();
    } else {
        let mut results: Vec<GenResult> = Vec::with_capacity(params.n);
        for seed in &seeds {
            let mut p = params.clone();
            p.seed = *seed;
            match engine.run_prepared_chat(&prompt, &p, prefill.as_ref(), |_, _| true, |_| {}) {
                Ok(r) => results.push(r),
                Err(e) => {
                    let (s, b) = json_error(500, &e, "server_error");
                    respond(&mut stream, s, "application/json", &b);
                    return;
                }
            }
        }
        let choices: Vec<Json> = results
            .iter()
            .enumerate()
            .map(|(i, r)| chat_choice(r, i, params.logprobs, tools_supported))
            .collect();
        let resp = crate::json::object([
            ("id".into(), Json::String(id)),
            ("object".into(), Json::String("chat.completion".into())),
            ("created".into(), Json::from(now())),
            ("model".into(), Json::String(model_name)),
            ("choices".into(), Json::Array(choices)),
            ("usage".into(), usage_from(&results)),
        ]);
        respond(&mut stream, 200, "application/json", &resp.to_string());
    }
}

pub fn handle_completions(mut stream: TcpStream, req: Request, engine: &Arc<Engine>) {
    let _admit = match engine.try_admit() {
        Some(g) => g,
        None => {
            let (s, b) = json_error(429, "too many queued requests", "server_error");
            respond(&mut stream, s, "application/json", &b);
            return;
        }
    };
    let body: Json = match parse_body(&req) {
        Ok(b) => b,
        Err(e) => {
            let (s, b) = e;
            respond(&mut stream, s, "application/json", &b);
            return;
        }
    };
    if let Err(e) = check_model(&body, engine) {
        let (s, b) = e;
        respond(&mut stream, s, "application/json", &b);
        return;
    }
    // prompt may be a string or an array of strings.
    let prompt = match body.get("prompt") {
        Some(Json::String(s)) => s.clone(),
        Some(Json::Array(a)) => a
            .iter()
            .filter_map(|x| x.as_str())
            .collect::<Vec<_>>()
            .join(""),
        _ => {
            let (s, b) = json_error(400, "prompt is required", "invalid_request_error");
            respond(&mut stream, s, "application/json", &b);
            return;
        }
    };
    if prompt.is_empty() {
        let (s, b) = json_error(400, "prompt must not be empty", "invalid_request_error");
        respond(&mut stream, s, "application/json", &b);
        return;
    }
    let mut params = match parse_completion_params(&body, engine) {
        Ok(p) => p,
        Err(e) => {
            let (s, b) = e;
            respond(&mut stream, s, "application/json", &b);
            return;
        }
    };
    params.deadline = Some(Instant::now() + Duration::from_secs(MAX_GENERATION_SECONDS));
    let stream_mode = want_stream(&body);
    let id = gen_id("cmpl");
    let model_name = engine.model_name.clone();
    let seeds = choice_seeds(&params, params.n);
    let prefill = if params.n > 1 {
        match engine.prepare_completion_prefill(&prompt, &params) {
            Ok(p) => Some(p),
            Err(e) => {
                let (s, b) = json_error(500, &e, "server_error");
                respond(&mut stream, s, "application/json", &b);
                return;
            }
        }
    } else {
        None
    };

    if stream_mode {
        let mut sse = Streamer::new(stream, 200, "text/event-stream");
        let mut results: Vec<GenResult> = Vec::with_capacity(params.n);
        let sse_cell = RefCell::new(&mut sse);
        let mut failed = false;
        for (i, seed) in seeds.iter().enumerate() {
            if sse_cell.borrow().failed() {
                break;
            }
            let mut p = params.clone();
            p.seed = *seed;
            let res = engine.run_completion_inner_with_prefill(
                &prompt,
                &p,
                prefill.as_ref(),
                |chunk, _| {
                    if chunk.is_empty() {
                        return true;
                    }
                    sse_cell.borrow_mut().write_chunk(&format!(
                        "data: {}\n\n",
                        completion_chunk_json(&id, &model_name, i, chunk, None, None, None)
                    ))
                },
                |lp| {
                    if p.logprobs {
                        sse_cell.borrow_mut().write_chunk(&format!(
                            "data: {}\n\n",
                            completion_chunk_json(
                                &id,
                                &model_name,
                                i,
                                "",
                                Some(completion_logprobs_json(std::slice::from_ref(lp))),
                                None,
                                None
                            )
                        ));
                    }
                },
            );
            match res {
                Ok(r) => {
                    let finish = r.finish_reason.clone();
                    let loop_detected = r.loop_detected;
                    results.push(r);
                    sse_cell.borrow_mut().write_chunk(&format!(
                        "data: {}\n\n",
                        with_loop_detection(
                            completion_chunk_json(
                                &id,
                                &model_name,
                                i,
                                "",
                                None,
                                Some(&finish),
                                None
                            ),
                            loop_detected,
                            true
                        )
                    ));
                }
                Err(e) => {
                    sse_cell.borrow_mut().write_chunk(&format!(
                        "data: {}\n\n",
                        json_error(500, &e, "server_error").1
                    ));
                    failed = true;
                    break;
                }
            }
        }
        let sse = sse_cell.into_inner();
        if failed {
            sse.write_chunk("data: [DONE]\n\n");
            sse.end();
            return;
        }
        // Like chat, usage goes in its own final chunk with no choices.
        if params.include_usage {
            sse.write_chunk(&format!(
                "data: {}\n\n",
                completion_usage_chunk(&id, &model_name, usage_from(&results))
            ));
        }
        sse.write_chunk("data: [DONE]\n\n");
        sse.end();
    } else {
        let mut results: Vec<GenResult> = Vec::with_capacity(params.n);
        for seed in &seeds {
            let mut p = params.clone();
            p.seed = *seed;
            match engine.run_completion_inner_with_prefill(
                &prompt,
                &p,
                prefill.as_ref(),
                |_, _| true,
                |_| {},
            ) {
                Ok(r) => results.push(r),
                Err(e) => {
                    let (s, b) = json_error(500, &e, "server_error");
                    respond(&mut stream, s, "application/json", &b);
                    return;
                }
            }
        }
        let choices: Vec<Json> = results
            .iter()
            .enumerate()
            .map(|(i, r)| completion_choice(r, i, params.logprobs))
            .collect();
        let resp = crate::json::object([
            ("id".into(), Json::String(id)),
            ("object".into(), Json::String("text_completion".into())),
            ("created".into(), Json::from(now())),
            ("model".into(), Json::String(model_name)),
            ("choices".into(), Json::Array(choices)),
            ("usage".into(), usage_from(&results)),
        ]);
        respond(&mut stream, 200, "application/json", &resp.to_string());
    }
}

fn parse_body(req: &Request) -> Result<Json, (u16, String)> {
    if req.body.is_empty() {
        return Err(json_error(
            400,
            "empty request body",
            "invalid_request_error",
        ));
    }
    let s = std::str::from_utf8(&req.body)
        .map_err(|_| json_error(400, "body must be utf-8", "invalid_request_error"))?;
    crate::json::parse(s).map_err(|e| {
        json_error(
            400,
            &format!("invalid JSON: {}", e),
            "invalid_request_error",
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{body, get, post, raw, sse_chunks, start_server, status};

    #[test]

    fn loop_detection_is_terminal_metadata_for_both_endpoints() {
        struct Repeat(u32);
        impl crate::model::Decoder for Repeat {
            fn spawn(&self) -> crate::model::Model {
                Box::new(Self(self.0))
            }
            fn context_size(&self) -> usize {
                512
            }
            fn reset(&mut self) {}
            fn snapshot(&self) -> crate::model::Snapshot {
                Box::new(())
            }
            fn restore(&mut self, _: &crate::model::Snapshot) -> Result<(), String> {
                Ok(())
            }
            fn chat_format(&self) -> Option<crate::chat::ChatFormat> {
                Some(crate::chat::ChatFormat::Qwen35)
            }
            fn advance(&mut self, _: &[u32], need_logits: bool) -> Result<Vec<f32>, String> {
                if !need_logits {
                    return Ok(Vec::new());
                }
                let mut logits = vec![0.0; 261];
                logits[self.0 as usize] = 1.0;
                Ok(logits)
            }
        }
        let start = |forced| {
            let tokenizer = crate::tokenizer::Tokenizer::tiny();
            let token = tokenizer.encode("x").unwrap()[0];
            let mut engine = Engine::new(
                Box::new(Repeat(token)),
                tokenizer,
                "loop-test".into(),
                280,
                false,
            );
            if forced {
                engine.enable_loop_detection();
            }
            crate::testutil::start_server_with_engine(engine)
        };
        let addr = start(false);
        let forced_addr = start(true);
        for (path, input) in [
            ("/v1/completions", r#""prompt":"hi""#),
            (
                "/v1/chat/completions",
                r#""messages":[{"role":"user","content":"hi"}]"#,
            ),
        ] {
            let request = |detect: bool, stream: bool| {
                let payload = format!(
                    r#"{{{input},"detect_loops":{detect},"stream":{stream},"temperature":0,"max_tokens":280}}"#
                );
                post(addr, path, &payload)
            };
            let disabled = crate::json::parse(body(&request(false, false))).unwrap();
            let enabled = crate::json::parse(body(&request(true, false))).unwrap();
            let mut choice = enabled["choices"][0].clone();
            assert_eq!(
                choice.as_object_mut().unwrap().remove("loop_detected"),
                Some(Json::Bool(true))
            );
            assert_eq!(choice, disabled["choices"][0]);
            assert_eq!(choice["finish_reason"], "length");
            assert_eq!(enabled["usage"]["completion_tokens"], 280);
            for setting in ["", r#", "detect_loops":false"#] {
                let payload = format!(r#"{{{input},"temperature":0,"max_tokens":280{setting}}}"#);
                let forced = crate::json::parse(body(&post(forced_addr, path, &payload))).unwrap();
                assert_eq!(forced["choices"], enabled["choices"]);
            }
            let reply = request(true, true);
            let chunks: Vec<_> = body(&reply)
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter_map(|line| crate::json::parse(line).ok())
                .collect();
            let flagged: Vec<_> = chunks
                .iter()
                .filter(|chunk| chunk["choices"][0]["loop_detected"] == true)
                .collect();
            assert_eq!(flagged.len(), 1);
            assert_eq!(flagged[0]["choices"][0]["finish_reason"], "length");
        }
        assert_eq!(
            status(&post(
                addr,
                "/v1/completions",
                r#"{"prompt":"hi","detect_loops":1}"#
            )),
            400
        );
    }

    #[test]
    fn chat_chunk_reasoning_delta() {
        let s = chat_chunk("id", "model", None, None, Some("thinking..."), None);

        assert!(s.contains("reasoning_content"));

        assert!(s.contains("thinking..."));

        let s2 = chat_chunk("id", "model", None, Some("answer"), None, None);

        assert!(s2.contains("\"content\":\"answer\""));

        assert!(!s2.contains("reasoning_content"));
    }

    #[test]

    fn usage_counts_prompt_once_for_multiple_choices() {
        let gen = |prompt: usize, completion: usize| GenResult {
            text: String::new(),

            reasoning_content: String::new(),

            prompt_tokens: prompt,

            completion_tokens: completion,

            finish_reason: "stop".into(),
            loop_detected: false,

            logprobs: Vec::new(),

            prefill_seconds: 0.0,

            decode_seconds: 0.0,
        };

        let usage = usage_from(&[gen(10, 4), gen(10, 5)]);

        assert_eq!(usage.get("prompt_tokens").unwrap().as_f64(), Some(10.0));

        assert_eq!(usage.get("completion_tokens").unwrap().as_f64(), Some(9.0));

        assert_eq!(usage.get("total_tokens").unwrap().as_f64(), Some(19.0));
    }

    #[test]

    fn http_chat_n_choices_and_logprobs() {
        let addr = start_server();

        let payload = r#"{"model":"tiny-model","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0,"enable_thinking":false,"n":2,"logprobs":true,"top_logprobs":1,"seed":7}"#;

        let r = post(addr, "/v1/chat/completions", payload);

        assert_eq!(status(&r), 200, "{}", r);

        let j = crate::json::parse(body(&r)).unwrap();

        let choices = j.get("choices").unwrap().as_array().unwrap();

        assert_eq!(choices.len(), 2);

        assert_eq!(choices[0].get("index").unwrap().as_f64(), Some(0.0));

        assert_eq!(choices[1].get("index").unwrap().as_f64(), Some(1.0));

        let usage = j.get("usage").unwrap();

        let total = usage.get("total_tokens").unwrap().as_f64().unwrap() as usize;

        let mut reported = 0;

        for c in choices {
            let lp = c
                .get("logprobs")
                .unwrap()
                .get("content")
                .unwrap()
                .as_array()
                .unwrap();

            assert!(!lp.is_empty());

            assert_eq!(
                lp[0].get("top_logprobs").unwrap().as_array().unwrap().len(),
                1
            );

            reported += lp.len();
        }

        // Every emitted completion token has one logprob entry per choice.

        assert_eq!(
            total,
            usage.get("prompt_tokens").unwrap().as_f64().unwrap() as usize + reported
        );
    }

    #[test]

    fn http_completions_logprobs_array_shape() {
        let addr = start_server();

        let payload = r#"{"model":"tiny-model","prompt":"hi","max_tokens":4,"temperature":0,"logprobs":2,"n":2}"#;

        let r = post(addr, "/v1/completions", payload);

        assert_eq!(status(&r), 200, "{}", r);

        let j = crate::json::parse(body(&r)).unwrap();

        let choices = j.get("choices").unwrap().as_array().unwrap();

        assert_eq!(choices.len(), 2);

        let lp = choices[0].get("logprobs").unwrap();

        let texts = lp.get("tokens").unwrap().as_array().unwrap();

        let values = lp.get("token_logprobs").unwrap().as_array().unwrap();

        let offsets = lp.get("text_offset").unwrap().as_array().unwrap();

        assert_eq!(texts.len(), values.len());

        assert_eq!(texts.len(), offsets.len());

        let tops = lp.get("top_logprobs").unwrap().as_array().unwrap();

        let first = tops[0].as_array().unwrap();

        assert_eq!(first.len(), 2);

        // OpenAI shape: an array of {token: logprob} maps, not bare numbers.

        assert!(first[0].as_object().is_some(), "entry={:?}", first[0]);
    }

    #[test]

    fn http_stream_emits_logprob_deltas() {
        let addr = start_server();

        let payload = r#"{"model":"tiny-model","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0,"enable_thinking":false,"stream":true,"logprobs":true,"top_logprobs":1}"#;

        let r = post(addr, "/v1/chat/completions", payload);

        assert_eq!(status(&r), 200, "{}", r);

        let b = body(&r);

        assert!(b.contains("\"top_logprobs\""));

        assert!(b.contains("\"logprob\""));

        assert!(b.contains("data: [DONE]"));
    }

    #[test]

    fn http_stream_logprob_delta_follows_content_delta() {
        let addr = start_server();

        let payload = r#"{"model":"tiny-model","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":0,"enable_thinking":false,"stream":true,"logprobs":true,"top_logprobs":0}"#;

        let r = post(addr, "/v1/chat/completions", payload);

        assert_eq!(status(&r), 200, "{}", r);

        let mut content_at = None;

        let mut logprob_at = None;

        for (i, chunk) in sse_chunks(body(&r)).iter().enumerate() {
            let Some(choice) = chunk
                .get("choices")
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
            else {
                continue;
            };

            if content_at.is_none() && choice.get("delta").and_then(|d| d.get("content")).is_some()
            {
                content_at = Some(i);
            }

            if logprob_at.is_none() && choice.get("logprobs").is_some() {
                logprob_at = Some(i);
            }
        }

        let content_at = content_at.expect("no content delta in stream");

        let logprob_at = logprob_at.expect("no logprob delta in stream");

        assert!(
            content_at < logprob_at,
            "content delta {} should precede logprob delta {}",
            content_at,
            logprob_at
        );
    }

    #[test]

    fn http_completions_stream_usage_is_final_empty_choices_chunk() {
        let addr = start_server();

        let payload = r#"{"model":"tiny-model","prompt":"hi","max_tokens":4,"temperature":0,"stream":true,"stream_options":{"include_usage":true},"logprobs":1}"#;

        let r = post(addr, "/v1/completions", payload);

        assert_eq!(status(&r), 200, "{}", r);

        let chunks = sse_chunks(body(&r));

        assert!(chunks.len() > 1);

        // No earlier chunk carries usage.

        for c in &chunks[..chunks.len() - 1] {
            assert!(c.get("usage").is_none(), "early usage chunk: {}", c);
        }

        let last = chunks.last().unwrap();

        assert!(last
            .get("choices")
            .and_then(|v| v.as_array())
            .is_some_and(|a| a.is_empty()));

        assert!(last
            .get("usage")
            .and_then(|u| u.get("total_tokens"))
            .is_some());
    }

    #[test]

    fn tool_call_streamer_extracts_blocks_across_chunks() {
        let mut s = ToolCallStreamer::new();

        let (c1, calls1) = s.push("Before <tool_");

        assert_eq!(c1, "Before "); // partial marker held back

        assert!(calls1.is_empty());

        let (c2, calls2) = s.push(

                "call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\nAfter",

            );

        assert_eq!(c2, "\nAfter");

        assert_eq!(calls2.len(), 1);

        assert_eq!(calls2[0].0, 0);

        assert_eq!(calls2[0].1, "get_weather");

        assert_eq!(calls2[0].2, r#"{"city":"Paris"}"#);

        assert!(s.any_calls());

        assert_eq!(s.finish(), "");
    }

    #[test]

    fn tool_call_streamer_drops_incomplete_block_on_finish() {
        let mut s = ToolCallStreamer::new();

        let (content, calls) = s.push(
            "Ah, here:\n\n<tool_call>\n<function=view_chat>\n<parameter=chat_id>\nchat_001\n",
        );

        assert_eq!(content, "Ah, here:\n\n");

        assert!(calls.is_empty());

        assert_eq!(s.finish(), "", "partial XML must not reach content");
    }

    #[test]

    fn tool_call_streamer_holds_partial_opener_at_finish() {
        let mut s = ToolCallStreamer::new();

        let (content, calls) = s.push("text <tool_");

        assert_eq!(content, "text ");

        assert!(calls.is_empty());

        assert_eq!(s.finish(), "");
    }

    #[test]

    fn tool_call_streamer_holds_partial_json_argument_mid_token() {
        let mut s = ToolCallStreamer::new();

        // A tool call whose parameter value is a JSON fragment, split right
        // after the opening brace. The partial JSON must stay buffered: it
        // may not reach the content stream before the block completes.
        let (c1, calls1) =
            s.push("Sure.\n<tool_call>\n<function=get_weather>\n<parameter=coords>\n{\"lat\":");

        assert_eq!(c1, "Sure.\n", "only safe pre-block text may stream");
        assert!(!c1.contains('{'), "partial JSON leaked into content");
        assert!(calls1.is_empty());

        let (c2, calls2) = s.push(" 48.8, \"lon\": 2.3}\n</parameter>\n</function>\n</tool_call>");

        assert!(c2.is_empty(), "no content after a closed block: {c2:?}");
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].1, "get_weather");
        // The assembled arguments carry the complete JSON value.
        let args = crate::json::parse(&calls2[0].2).unwrap();
        assert_eq!(
            args.get("coords").unwrap().get("lat").unwrap().as_f64(),
            Some(48.8)
        );
        assert_eq!(
            args.get("coords").unwrap().get("lon").unwrap().as_f64(),
            Some(2.3)
        );
        assert!(s.any_calls());
        assert_eq!(s.finish(), "");
    }

    #[test]

    fn tool_call_streamer_parses_malformed_labels_parameter() {
        let mut s = ToolCallStreamer::new();

        let chunk = "<tool_call>\n<function=view_chat>\n<parameter=__labels__\n{\"running\": \"Searching for flights.\"}\n</parameter>\n<parameter=chat_id>\nchat_001\n</parameter>\n</function>\n</tool_call>\n";

        let (_, calls) = s.push(chunk);

        assert_eq!(calls.len(), 1);

        assert_eq!(calls[0].1, "view_chat");

        let args = crate::json::parse(&calls[0].2).unwrap();

        assert_eq!(args.get("chat_id").unwrap().as_str(), Some("chat_001"));

        assert!(args.get("__labels__").is_some());

        assert_eq!(s.finish(), "");
    }

    #[test]

    fn tool_call_delta_has_openai_shape() {
        let first = tool_call_delta(2, Some("call_2"), Some("f"), None);

        let arr = first.as_array().unwrap();

        assert_eq!(arr.len(), 1);

        let call = &arr[0];

        assert_eq!(call.get("index").unwrap().as_f64(), Some(2.0));

        assert_eq!(call.get("id").unwrap().as_str(), Some("call_2"));

        assert_eq!(call.get("type").unwrap().as_str(), Some("function"));

        let f = call.get("function").unwrap();

        assert_eq!(f.get("name").unwrap().as_str(), Some("f"));

        assert!(f.get("arguments").is_none());

        let second = tool_call_delta(2, None, None, Some("{\"x\":1}"));

        let call = &second.as_array().unwrap()[0];

        assert!(call.get("id").is_none());

        assert_eq!(
            call.get("function")
                .unwrap()
                .get("arguments")
                .unwrap()
                .as_str(),
            Some("{\"x\":1}")
        );

        // The delta is placed inside the choice's `delta` object.

        let chunk = chat_chunk_json(
            "id",
            "model",
            0,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(first),
        );

        assert!(chunk
            .get("choices")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|c| c.get("delta"))
            .and_then(|d| d.get("tool_calls"))
            .is_some());
    }

    #[test]

    fn http_health_models_cors_and_404() {
        let addr = start_server();

        let r = get(addr, "/health");

        assert_eq!(status(&r), 200);

        assert!(body(&r).contains("\"status\":\"ok\""));

        assert!(r.contains("Access-Control-Allow-Origin: *"));

        let r = get(addr, "/v1/models");

        assert_eq!(status(&r), 200);

        assert!(body(&r).contains("\"object\":\"list\""));

        let r = raw(
            addr,
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );

        assert_eq!(status(&r), 204);

        assert!(r.contains("Access-Control-Allow-Origin: *"));

        assert_eq!(status(&get(addr, "/nope")), 404);
    }

    #[test]

    fn http_rejects_bad_requests() {
        let addr = start_server();

        let cases = [
            ("/v1/chat/completions", "{}"),
            ("/v1/chat/completions", "not json"),
            (
                "/v1/chat/completions",
                r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":-1}"#,
            ),
            (
                "/v1/chat/completions",
                r#"{"model":"wrong","messages":[{"role":"user","content":"hi"}]}"#,
            ),
            ("/v1/completions", "{}"),
            ("/v1/chat/completions", r#"{"messages":[]}"#),
            ("/v1/completions", r#"{"prompt":""}"#),
        ];

        for (path, payload) in cases {
            let r = post(addr, path, payload);

            assert_eq!(status(&r), 400, "payload={} response={}", payload, r);

            assert!(body(&r).contains("\"error\""));
        }
    }

    #[cfg(feature = "grammar")]
    #[test]

    fn http_chat_json_schema_constraint() {
        let addr = start_server();

        // A simple enum schema. The tiny fixture's context is 64 tokens and
        // the chat prompt is ~27, so a 30-token budget is enough for the
        // grammar to complete the ~15-token object (plus flexible whitespace).
        let payload = r#"{"model":"tiny-model","messages":[{"role":"user","content":"hi"}],"max_tokens":30,"temperature":0,"enable_thinking":false,"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"answer":{"type":"string","enum":["yes","no"]}},"required":["answer"]}}}}"#;

        let r = post(addr, "/v1/chat/completions", payload);

        assert_eq!(status(&r), 200, "{}", r);

        let j = crate::json::parse(body(&r)).unwrap();
        let choice = &j.get("choices").unwrap().as_array().unwrap()[0];
        let content = choice
            .get("message")
            .unwrap()
            .get("content")
            .unwrap()
            .as_str()
            .unwrap()
            .to_string();

        // The tiny model is untrained, so it may pad flexible whitespace and
        // finish with `length` rather than completing the object. What the
        // HTTP path must guarantee is that every emitted token stayed inside
        // the grammar; if the grammar did complete, the text is valid JSON.
        let schema = crate::json::parse(
            r#"{"type":"object","properties":{"answer":{"type":"string","enum":["yes","no"]}},"required":["answer"]}"#,
        )
        .unwrap();
        assert!(
            crate::constrained::grammar_accepts(&schema, &content),
            "engine emitted tokens outside the grammar: {content:?}"
        );
        if choice.get("finish_reason").unwrap().as_str() == Some("stop") {
            let parsed = crate::json::parse(&content);
            assert!(parsed.is_ok(), "grammar produced invalid JSON: {content:?}");
        }
    }

    #[cfg(feature = "grammar")]
    #[test]

    fn http_stream_json_schema_constraint() {
        let addr = start_server();

        // The constrained path must stream cleanly over SSE: content deltas
        // accumulate into a grammar-valid sequence and a finish_reason is
        // delivered. The tiny model may pad flexible whitespace, so
        // completion is not asserted; grammar validity of the emitted tokens
        // is.
        let payload = r#"{"model":"tiny-model","messages":[{"role":"user","content":"hi"}],"max_tokens":30,"temperature":0,"enable_thinking":false,"stream":true,"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"answer":{"type":"string","enum":["yes","no"]}},"required":["answer"]}}}}"#;

        let r = post(addr, "/v1/chat/completions", payload);

        assert_eq!(status(&r), 200, "{}", r);

        let mut content = String::new();
        let mut saw_finish = false;
        for chunk in sse_chunks(body(&r)) {
            let Some(choice) = chunk
                .get("choices")
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
            else {
                continue;
            };
            if let Some(c) = choice
                .get("delta")
                .and_then(|d| d.get("content"))
                .and_then(|v| v.as_str())
            {
                content.push_str(c);
            }
            if choice
                .get("finish_reason")
                .and_then(|v| v.as_str())
                .is_some()
            {
                saw_finish = true;
            }
        }

        assert!(saw_finish, "stream delivered no finish_reason");
        let schema = crate::json::parse(
            r#"{"type":"object","properties":{"answer":{"type":"string","enum":["yes","no"]}},"required":["answer"]}"#,
        )
        .unwrap();
        assert!(
            crate::constrained::grammar_accepts(&schema, &content),
            "stream emitted tokens outside the grammar: {content:?}"
        );
    }

    #[cfg(feature = "grammar")]
    #[test]

    fn http_chat_strict_tools_constraint_reaches_engine() {
        let addr = start_server();

        // Strict tool-argument constraints are now enforced (the host-side
        // tool-call state machine in constrained.rs), so the request is
        // accepted at parse time instead of rejected. The tiny fixture's
        // context (64) cannot fit the tools preamble (~1000 tokens), so the
        // request fails inside the engine with a context overflow — the proof
        // that parse accepted it and the constraint wiring reached the
        // engine. A 400 here would be the old parse-time rejection.
        let payload = r#"{"model":"tiny-model","messages":[{"role":"user","content":"hi"}],"max_tokens":24,"temperature":0,"enable_thinking":false,"tools":[{"type":"function","function":{"name":"get_weather","strict":true,"parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}"#;

        let r = post(addr, "/v1/chat/completions", payload);

        assert!(
            status(&r) >= 500,
            "expected the engine to be reached (server error), got: {}",
            r
        );
    }

    #[test]

    fn http_chat_json_response_and_usage() {
        let addr = start_server();

        let payload = r#"{"model":"tiny-model","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":0,"enable_thinking":false}"#;

        let r = post(addr, "/v1/chat/completions", payload);

        assert_eq!(status(&r), 200, "{}", r);

        let b = body(&r);

        for needle in [
            "\"chat.completion\"",
            "\"usage\"",
            "\"prompt_tokens\"",
            "\"completion_tokens\"",
            "\"finish_reason\"",
            "\"content\"",
        ] {
            assert!(b.contains(needle), "missing {} in {}", needle, b);
        }
    }

    #[test]

    fn http_chat_stream_framing_done_and_usage() {
        let addr = start_server();

        let payload = r#"{"model":"tiny-model","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"temperature":0,"enable_thinking":false,"stream":true,"stream_options":{"include_usage":true}}"#;

        let r = post(addr, "/v1/chat/completions", payload);

        assert_eq!(status(&r), 200, "{}", r);

        assert!(r.contains("Transfer-Encoding: chunked"));

        assert!(r.contains("Cache-Control: no-cache"));

        assert!(r.contains("text/event-stream"));

        let b = body(&r);

        assert!(b.contains("data: [DONE]"), "{}", b);

        assert!(b.contains("\"usage\""), "{}", b);

        assert!(
            b.contains("\"finish_reason\":\"stop\"") || b.contains("\"finish_reason\":\"length\"")
        );

        let first = b.lines().next().unwrap_or("");

        assert!(
            first.chars().all(|c| c.is_ascii_hexdigit()) && !first.is_empty(),
            "bad chunk header: {:?}",
            first
        );
    }

    #[test]

    fn http_completions_stream() {
        let addr = start_server();

        let payload =
            r#"{"model":"tiny-model","prompt":"hi","max_tokens":8,"temperature":0,"stream":true}"#;

        let r = post(addr, "/v1/completions", payload);

        assert_eq!(status(&r), 200, "{}", r);

        assert!(body(&r).contains("data: [DONE]"));

        assert!(body(&r).contains("text_completion"));
    }

    #[test]

    fn http_rejects_oversized_body() {
        let addr = start_server();

        let req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 100000000\r\n\r\n{}";

        let r = raw(addr, req);

        assert!(!r.contains("200 OK"), "{}", r);
    }
}
