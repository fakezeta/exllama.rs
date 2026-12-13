//! Token-grammar-constrained decoding (Priority 4, G2).
//!
//! The `grammar` feature embeds the `llguidance` engine — the same library
//! upstream ExLlamaV3's `LLGuidanceFilter` imports. Grammar compilation and
//! per-token mask computation live behind the [`ConstrainedSampler`] trait
//! and the [`Constraint`] request type so the engine and API layers never
//! reference llguidance types; without the feature this module validates
//! request shape and reports that the feature is unavailable.
//!
//! Request surface:
//! - `response_format: {"type": "json_schema", ...}` — the schema compiles
//!   through llguidance's built-in resolver; `$ref` is limited to local
//!   `#/...` pointers (no network fetches). `oneOf` is approximated as
//!   `anyOf` (llguidance documents the same fallback).
//! - `tools` with `strict: true` functions — argument values are constrained
//!   by a host-side state machine (`llg::ToolCallSampler`) that tracks the
//!   committed bytes: free prose around the Qwen `<tool_call>` protocol stays
//!   unconstrained, and each `<parameter=key>` block for a known tool/key is
//!   masked against that property's schema (wrapped so the closing
//!   `parameter` terminator stays reachable). A static CFG cannot express "free text
//!   except inside a call" without a permissive escape that keeps the mask
//!   fully open (verified: the trigger does not narrow the mask), so the
//!   state machine lives in host code rather than in one grammar.
//!
//! Semantics chosen per the plan's acceptance criteria:
//! - Mask placement: after penalties/logit bias, before temperature/top-k/
//!   top-p. Logprob measurement uses the same masked distribution the token
//!   was drawn from (vLLM convention), so `top_logprobs` never lists a
//!   disallowed token.
//! - Grammar stops finish the choice with `stop`; the ordinary EOS/stop-
//!   string checks are untouched.
//! - Constrained requests require `n = 1` (shared-prefill choices each need
//!   their own matcher state, and each choice draws its own RNG stream).

use crate::json::Json;

// ---------------------------------------------------------------------------
// Trait + constraint request (feature-independent surface)
// ---------------------------------------------------------------------------

/// A per-request constrained sampler. One instance is created per generated
/// choice and advanced once per sampled token.
#[allow(dead_code)] // wired through the `grammar` feature; unused otherwise
pub(crate) trait ConstrainedSampler: Send + Sync {
    /// IDs allowed at the next step, covering the whole model vocabulary.
    /// Disallowed entries are masked to negative infinity after penalties
    /// and logit bias, before temperature/top-k/top-p.
    fn allowed_tokens(&mut self) -> Result<Vec<bool>, String>;

    /// Commit the token that was actually sampled. `text` is the token's
    /// decoded bytes; the host-side tool-call state machine watches them for
    /// protocol markers (the grammar sampler ignores them). Returns `true`
    /// when the grammar considers the sequence complete (no further
    /// extension is possible); the server then finishes the choice with
    /// `stop`.
    fn commit(&mut self, token: u32, text: &[u8]) -> Result<bool, String>;
}

/// A validated constraint request: the spec the parser produced, compiled
/// into a live sampler once per choice with the engine's tokenizer.
///
/// `Params` clones per choice, but a compiled matcher owns request state and
/// cannot be shared: cloning resets the sampler so each choice compiles its
/// own grammar (the spec is what the clone carries). The sampler box is
/// `Send` (matcher state is request-local); the trait object is not `Sync`,
/// which is fine because a constraint never crosses a request boundary.
#[allow(dead_code)] // wired through the `grammar` feature; unused otherwise
pub(crate) struct Constraint {
    spec: Spec,
    sampler: Option<Box<dyn ConstrainedSampler>>,
}

/// The constraint the request asked for, owned so it outlives the body.
#[derive(Clone)]
#[allow(dead_code)] // wired through the `grammar` feature; unused otherwise
pub(crate) enum Spec {
    /// One JSON schema for the whole response (`json_schema` mode).
    JsonSchema(Json),
    /// Strict tool functions: `(name, parameters)` pairs whose argument
    /// values are constrained by the host-side tool-call state machine.
    Tools(Vec<(String, Json)>),
}

impl Clone for Constraint {
    fn clone(&self) -> Self {
        Self {
            spec: self.spec.clone(),
            sampler: None,
        }
    }
}

impl Constraint {
    /// Compile the grammar for one choice. `tokenizer` feeds llguidance's
    /// token parser; `eos_ids` marks the primary EOS token in the trie.
    #[allow(dead_code)] // wired through the `grammar` feature; unused otherwise
    pub(crate) fn start(
        &mut self,
        tokenizer: &crate::tokenizer::Tokenizer,
        eos_ids: &[u32],
    ) -> Result<(), String> {
        let sampler = match &self.spec {
            Spec::JsonSchema(schema) => json_schema_sampler(tokenizer, eos_ids, schema)?,
            Spec::Tools(tools) => tools_sampler(tokenizer, eos_ids, tools)?,
        };
        self.sampler = Some(sampler);
        Ok(())
    }

    #[allow(dead_code)] // wired through the `grammar` feature; unused otherwise
    pub(crate) fn sampler(&mut self) -> Option<&mut (dyn ConstrainedSampler + '_)> {
        let boxed: &mut Option<Box<dyn ConstrainedSampler>> = &mut self.sampler;
        match boxed {
            Some(b) => Some(&mut **b),
            None => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Request parsing and validation (feature-independent)
// ---------------------------------------------------------------------------

/// Parse and validate the constraint-related request fields. Returns `None`
/// when the request does not ask for constrained decoding, so the ordinary
/// path stays untouched (including its RNG consumption and prompt hints).
///
/// The effective response format is returned alongside the constraint: with
/// a real constraint active the `json_object` prompt hint must not apply.
///
/// Available in both builds: without the `grammar` feature, schema/tools
/// requests are rejected with the `UNAVAILABLE` message; `json_object` and
/// plain text pass through as before.
pub(crate) fn parse(
    body: &Json,
    chat: bool,
) -> Result<Option<(Constraint, crate::params::ResponseFormat)>, (u16, String)> {
    let bad = |msg: &str| crate::params::json_error(400, msg, "invalid_request_error");

    // Strict tool functions are collected first: they conflict with a
    // `json_schema` response_format and decide the constraint spec.
    let strict_tools = if chat {
        collect_strict_tools(body)?
    } else {
        Vec::new()
    };

    let schema = match body.get("response_format") {
        None | Some(Json::Null) => None,
        Some(v) => {
            let ty = v
                .get("type")
                .and_then(|t| t.as_str())
                .ok_or_else(|| bad("response_format.type must be a string"))?;
            match ty {
                "json_schema" => Some(v),
                "json_object" | "text" => None,
                other => {
                    return Err(bad(&format!(
                        "unsupported response_format type '{other}' \
                         (supported: text, json_object, json_schema)"
                    )))
                }
            }
        }
    };

    if let Some(v) = schema {
        let wrapper = v
            .get("json_schema")
            .ok_or_else(|| bad("response_format.json_schema is required for json_schema mode"))?;
        let schema = wrapper
            .get("schema")
            .ok_or_else(|| bad("response_format.json_schema.schema is required"))?;
        check_local_refs(schema)?;
        if !strict_tools.is_empty() {
            return Err(bad(
                "response_format json_schema cannot be combined with strict tools",
            ));
        }
        if !feature_enabled() {
            return Err(bad(UNAVAILABLE));
        }
        return Ok(Some((
            Constraint {
                spec: Spec::JsonSchema(schema.clone()),
                sampler: None,
            },
            crate::params::ResponseFormat::JsonSchema,
        )));
    }

    if !strict_tools.is_empty() {
        if !feature_enabled() {
            return Err(bad(UNAVAILABLE));
        }
        return Ok(Some((
            Constraint {
                spec: Spec::Tools(strict_tools),
                sampler: None,
            },
            crate::params::ResponseFormat::Text,
        )));
    }

    Ok(None)
}

/// Collect and validate the `strict: true` tool functions from a chat
/// request. Non-strict tools stay prompt-only and are skipped. Each strict
/// function's `parameters` schema is validated (local `$ref`s only) and its
/// local `$ref`s are inlined, because the argument grammar is compiled per
/// property and would not resolve a pointer into the parent schema.
fn collect_strict_tools(body: &Json) -> Result<Vec<(String, Json)>, (u16, String)> {
    let err = |msg: String| crate::params::json_error(400, &msg, "invalid_request_error");
    let mut tools = Vec::new();
    let arr = match body.get("tools").and_then(Json::as_array) {
        Some(a) => a,
        None => return Ok(tools),
    };
    for tool in arr {
        let function = match tool.get("function") {
            Some(f) => f,
            None => continue,
        };
        let name = match function.get("name").and_then(Json::as_str) {
            Some(n) => n,
            None => continue,
        };
        let strict = function
            .get("strict")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        if !strict {
            continue;
        }
        if name.is_empty()
            || name
                .chars()
                .any(|c| c.is_whitespace() || c == '<' || c == '>')
        {
            return Err(err(format!(
                "strict tool names must not be empty or contain whitespace or angle brackets: '{name}'"
            )));
        }
        if tools.iter().any(|(existing, _)| existing == name) {
            return Err(err(format!("duplicate strict tool name '{name}'")));
        }
        let parameters = function.get("parameters").cloned().unwrap_or_else(|| {
            crate::json::object([("type".to_string(), Json::String("object".to_string()))])
        });
        check_local_refs(&parameters)?;
        let parameters = inline_local_refs(&parameters)?;
        tools.push((name.to_string(), parameters));
    }
    Ok(tools)
}

/// Replace local `$ref` pointers in `schema` with their resolved target from
/// `root`. Tool-argument grammars compile one property at a time, so a `$ref`
/// into the parent schema's `definitions` would not resolve against the
/// sub-schema alone. Recursive references are rejected (they would not
/// terminate a finite value grammar).
fn inline_local_refs(schema: &Json) -> Result<Json, (u16, String)> {
    fn go(value: &Json, root: &Json, stack: &mut Vec<String>) -> Result<Json, (u16, String)> {
        let unresolved = |reference: String| {
            crate::params::json_error(
                400,
                &format!("tool parameter $ref '{reference}' does not resolve"),
                "invalid_request_error",
            )
        };
        match value {
            Json::Object(map) => {
                if let Some(Json::String(reference)) = map.get("$ref") {
                    if reference.starts_with("#/") || reference == "#" {
                        if stack.iter().any(|s| s == reference) {
                            return Err(crate::params::json_error(
                                400,
                                "recursive $ref in tool parameters is not supported",
                                "invalid_request_error",
                            ));
                        }
                        let resolved = if reference == "#" {
                            root.clone()
                        } else {
                            resolve_ref_pointer(reference, root)
                                .ok_or_else(|| unresolved(reference.clone()))?
                        };
                        stack.push(reference.clone());
                        let out = go(&resolved, root, stack)?;
                        stack.pop();
                        return Ok(out);
                    }
                }
                let mut out = Vec::with_capacity(map.len());
                for (key, val) in map {
                    out.push((key.clone(), go(val, root, stack)?));
                }
                Ok(crate::json::object(out))
            }
            Json::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(go(item, root, stack)?);
                }
                Ok(Json::Array(out))
            }
            other => Ok(other.clone()),
        }
    }
    go(schema, schema, &mut Vec::new())
}

/// Resolve a `#/...` JSON pointer against `root` (RFC 6901 `~0`/`~1` escapes
/// are unescaped; the fixtures and typical schemas use plain keys).
fn resolve_ref_pointer(reference: &str, root: &Json) -> Option<Json> {
    let path = reference.strip_prefix("#/")?;
    let mut current = root;
    for segment in path.split('/') {
        let segment = segment.replace("~1", "/").replace("~0", "~");
        current = current.get(segment)?;
    }
    Some(current.clone())
}

pub(crate) const UNAVAILABLE: &str =
    "constrained decoding requires the 'grammar' feature (build with --features grammar)";

pub(crate) fn feature_enabled() -> bool {
    cfg!(feature = "grammar")
}

/// Reject `$ref`s the built-in resolver cannot follow (no network fetches;
/// only local JSON pointers like `#/definitions/Foo`).
fn check_local_refs(schema: &Json) -> Result<(), (u16, String)> {
    match schema {
        Json::Object(map) => {
            for (key, value) in map {
                if key == "$ref" {
                    if let Some(s) = value.as_str() {
                        if !s.starts_with("#/") && s != "#" {
                            return Err(crate::params::json_error(
                                400,
                                "json_schema $ref must be a local pointer starting with '#/'",
                                "invalid_request_error",
                            ));
                        }
                    }
                }
                check_local_refs(value)?;
            }
            Ok(())
        }
        Json::Array(items) => items.iter().try_for_each(check_local_refs),
        _ => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// llguidance integration (grammar feature)
// ---------------------------------------------------------------------------

#[cfg(feature = "grammar")]
mod llg {
    use super::{ConstrainedSampler, Json};
    use llguidance::toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie};
    use std::sync::Arc;

    pub(crate) struct LlgSampler {
        matcher: llguidance::Matcher,
    }

    impl ConstrainedSampler for LlgSampler {
        fn allowed_tokens(&mut self) -> Result<Vec<bool>, String> {
            let mask = self
                .matcher
                .compute_mask()
                .map_err(|e| format!("grammar mask: {e}"))?;
            let mut vocab = vec![false; mask.len()];
            mask.iter_set_entries(|id| {
                if id < vocab.len() {
                    vocab[id] = true;
                }
            });
            if !vocab.iter().any(|&a| a) {
                return Err("grammar allowed no tokens (vocabulary mismatch)".into());
            }
            Ok(vocab)
        }

        fn commit(&mut self, token: u32, _text: &[u8]) -> Result<bool, String> {
            self.matcher
                .consume_token(token)
                .map_err(|e| format!("grammar commit: {e}"))?;
            // NoExtension/EndOfSentence mean the grammar is complete; the
            // engine finishes the choice with `stop`. Error states surface
            // through consume_token above.
            Ok(self.matcher.is_stopped())
        }
    }

    /// Build a `TokEnv` from this server's tokenizer: every vocabulary entry
    /// maps to its decoded bytes. Special tokens get llguidance's marker so
    /// the trie can never match them as grammar text (the server never
    /// generates specials in constrained mode anyway).
    fn tokenizer_env(
        tokenizer: &crate::tokenizer::Tokenizer,
        eos_ids: &[u32],
    ) -> Result<TokEnv, String> {
        let n = tokenizer.vocab_size();
        if n == 0 {
            return Err("tokenizer has an empty vocabulary".into());
        }
        let mut tokens: Vec<Vec<u8>> = Vec::with_capacity(n);
        for id in 0..n as u32 {
            let bytes = tokenizer.token_bytes(id);
            if tokenizer.is_special(id) {
                let mut marked = vec![TokTrie::SPECIAL_TOKEN_MARKER];
                marked.extend_from_slice(&bytes);
                tokens.push(marked);
            } else {
                tokens.push(bytes);
            }
        }
        // llguidance designates one EOS token; the server may carry several.
        let eos = eos_ids
            .first()
            .copied()
            .filter(|&id| (id as usize) < n)
            .unwrap_or(n.saturating_sub(1) as u32);
        let info = TokRxInfo::new(n as u32, eos);
        Ok(Arc::new(ApproximateTokEnv::new(TokTrie::from(
            &info, &tokens,
        ))))
    }

    fn compile(
        tokenizer: &crate::tokenizer::Tokenizer,
        eos_ids: &[u32],
        grammar: llguidance::api::TopLevelGrammar,
    ) -> Result<LlgSampler, String> {
        let env = tokenizer_env(tokenizer, eos_ids)?;
        let mut factory = llguidance::ParserFactory::new_simple(&env)
            .map_err(|e| format!("llguidance factory: {e}"))?;
        factory.quiet();
        let parser = factory
            .create_parser(grammar)
            .map_err(|e| format!("grammar compile: {e}"))?;
        Ok(LlgSampler {
            matcher: llguidance::Matcher::new(Ok(parser)),
        })
    }

    pub(crate) fn json_schema_sampler(
        tokenizer: &crate::tokenizer::Tokenizer,
        eos_ids: &[u32],
        schema: &Json,
    ) -> Result<Box<dyn ConstrainedSampler>, String> {
        let grammar = llguidance::api::TopLevelGrammar::from_json_schema(json_to_ll(schema));
        Ok(Box::new(compile(tokenizer, eos_ids, grammar)?))
    }

    /// Keep at most this many recent committed bytes for marker watching; a
    /// completed protocol marker is always fully inside the retained tail.
    const WINDOW_KEEP: usize = 512;
    /// A `<function=name>` / `<parameter=key>` name or key longer than this is
    /// not treated as a protocol marker (the model has left the template).
    const MARKER_NAME_MAX: usize = 128;

    /// One strict tool: the parameter keys we constrain, mapped to the index
    /// of that property's compiled matcher.
    struct ToolSpec {
        keys: std::collections::HashMap<String, usize>,
    }

    /// Where the state machine sits in the Qwen tool-call protocol.
    #[derive(Clone, Copy)]
    enum ToolState {
        /// Free-form prose; unconstrained, watching for `<function=<name>>`.
        Free,
        /// Inside a `<function=name>` call for `tool`; watching for a known
        /// `<parameter=<key>>` (enter [`ToolState::Value`]) or `</function>`
        /// (back to [`ToolState::Free`]).
        InCall { tool: usize },
        /// Inside a `<parameter=key>` value; `prop` indexes the property's
        /// matcher, which masks the value against the property's schema.
        Value { tool: usize, prop: usize },
    }

    /// The earliest actionable marker found while inside a call.
    #[derive(Clone, Copy)]
    enum InCallHit {
        Param { prop: usize },
        EndFunction,
    }

    /// The earliest terminator found while inside a parameter value.
    #[derive(Clone, Copy)]
    enum ValueExit {
        CloseParam,
        EndFunction,
    }

    /// Host-side state machine that constrains strict-tool argument values
    /// without a context-free grammar spanning the whole tool-call protocol.
    ///
    /// Qwen's wire format interleaves free-form prose, call structure, and
    /// parameter values:
    /// ```text
    /// <tool_call>\n<function=name>\n<parameter=key>\nvalue\n</parameter&gt;...\n</function&gt;\n</tool_call&gt;
    /// ```
    /// A single grammar would need a permissive free-text escape that keeps
    /// the token mask fully open (verified: the trigger does not narrow the
    /// mask), so the trigger lives here in host code. The machine tracks the
    /// committed bytes in a small sliding [`Self::window`]:
    /// - [`ToolState::Free`]: no mask; watches for `<function=<known>>`.
    /// - [`ToolState::InCall`]: no mask; watches for a known `<parameter=<key>>`
    ///   (entering `Value`) or `</function>` (back to `Free`).
    /// - [`ToolState::Value`]: masked by the property's llguidance matcher,
    ///   wrapped as `WS* %json <schema> WS* "</parameter"` so the terminator
    ///   stays reachable; exits when the grammar completes or a terminator
    ///   appears early.
    ///
    /// Guaranteed: every `<parameter=key>` value for a known strict tool and
    /// known key is a schema-valid JSON prefix at every token. Not
    /// guaranteed (template/parser territory, documented in the plan):
    /// required-key completeness, unknown or `__labels__`-style keys, and the
    /// structure between markers.
    struct ToolCallSampler {
        vocab: usize,
        tools: Vec<ToolSpec>,
        names: Vec<String>,
        /// One matcher per property, eagerly compiled so a bad schema fails
        /// at request acceptance; `reset()` re-arms a matcher for reuse.
        matchers: Vec<llguidance::Matcher>,
        state: ToolState,
        window: Vec<u8>,
    }

    impl ToolCallSampler {
        fn trim_window(&mut self) {
            if self.window.len() > 2 * WINDOW_KEEP {
                let drop = self.window.len() - WINDOW_KEEP;
                self.window.drain(..drop);
            }
        }
    }

    impl ConstrainedSampler for ToolCallSampler {
        fn allowed_tokens(&mut self) -> Result<Vec<bool>, String> {
            match self.state {
                ToolState::Free | ToolState::InCall { .. } => Ok(vec![true; self.vocab]),
                ToolState::Value { prop, .. } => {
                    let mask = self.matchers[prop]
                        .compute_mask()
                        .map_err(|e| format!("tool grammar mask: {e}"))?;
                    let mut vocab = vec![false; mask.len()];
                    mask.iter_set_entries(|id| {
                        if id < vocab.len() {
                            vocab[id] = true;
                        }
                    });
                    if !vocab.iter().any(|&a| a) {
                        return Err("tool grammar allowed no tokens (vocabulary mismatch)".into());
                    }
                    Ok(vocab)
                }
            }
        }

        fn commit(&mut self, token: u32, text: &[u8]) -> Result<bool, String> {
            match self.state {
                ToolState::Free => {
                    self.window.extend_from_slice(text);
                    self.trim_window();
                    self.state = match scan_function_open(&self.window, &self.names) {
                        Some(tool) => {
                            self.window.clear();
                            ToolState::InCall { tool }
                        }
                        None => ToolState::Free,
                    };
                    Ok(false)
                }
                ToolState::InCall { tool } => {
                    self.window.extend_from_slice(text);
                    self.trim_window();
                    self.state = match scan_in_call(&self.window, &self.tools[tool].keys) {
                        Some(InCallHit::Param { prop }) => {
                            self.matchers[prop]
                                .reset()
                                .map_err(|e| format!("tool grammar reset: {e}"))?;
                            self.window.clear();
                            ToolState::Value { tool, prop }
                        }
                        Some(InCallHit::EndFunction) => {
                            self.window.clear();
                            ToolState::Free
                        }
                        None => ToolState::InCall { tool },
                    };
                    Ok(false)
                }
                ToolState::Value { tool, prop } => {
                    self.matchers[prop]
                        .consume_token(token)
                        .map_err(|e| format!("tool grammar commit: {e}"))?;
                    self.window.extend_from_slice(text);
                    self.trim_window();
                    // The grammar's terminator literal stops the matcher after
                    // `</parameter>`; the window scan is a safety net for an
                    // early `</function>` (protocol deviation).
                    let next = match scan_value_exit(&self.window) {
                        Some(ValueExit::CloseParam) => Some(ToolState::InCall { tool }),
                        Some(ValueExit::EndFunction) => Some(ToolState::Free),
                        None if self.matchers[prop].is_stopped() => {
                            Some(ToolState::InCall { tool })
                        }
                        None => None,
                    };
                    self.state = match next {
                        Some(next) => {
                            self.window.clear();
                            next
                        }
                        None => ToolState::Value { tool, prop },
                    };
                    Ok(false)
                }
            }
        }
    }

    /// First index in `hay` whose slice equals `needle`.
    fn find_slice(hay: &[u8], needle: &[u8]) -> Option<usize> {
        if needle.len() > hay.len() {
            return None;
        }
        (0..=hay.len() - needle.len()).find(|&i| hay[i..i + needle.len()] == *needle)
    }

    /// Earliest `<function=<name>>` in `window` whose trimmed name is in
    /// `names`; returns the matching tool index. Occurrences with an unknown
    /// or over-long name are skipped so a later known call still triggers.
    fn scan_function_open(window: &[u8], names: &[String]) -> Option<usize> {
        let mut from = 0;
        while let Some(rel) = find_slice(&window[from..], b"<function=") {
            let start = from + rel + b"<function=".len();
            let rest = &window[start..];
            if let Some(end) = rest.iter().position(|&b| b == b'>') {
                if end <= MARKER_NAME_MAX {
                    let name = String::from_utf8_lossy(&rest[..end]);
                    if let Some(idx) = names.iter().position(|n| n == name.trim()) {
                        return Some(idx);
                    }
                }
            }
            from = start;
        }
        None
    }

    /// Earliest actionable marker inside a call: a `<parameter=<key>>` with a
    /// known key (enter Value) or `</function>` (end the call). Unknown keys
    /// and newline-terminated pseudo-parameters (the `__labels__` quirk) are
    /// skipped; they are not schema-constrained.
    fn scan_in_call(
        window: &[u8],
        keys: &std::collections::HashMap<String, usize>,
    ) -> Option<InCallHit> {
        let mut best: Option<(usize, InCallHit)> = None;
        let mut from = 0;
        while let Some(rel) = find_slice(&window[from..], b"<parameter=") {
            let start = from + rel + b"<parameter=".len();
            let rest = &window[start..];
            // The key ends at the first `>`, newline, or carriage return,
            // mirroring the server's tool-call parser.
            let end = rest.iter().position(|&b| matches!(b, b'>' | b'\n' | b'\r'));
            if let Some(end) = end {
                if rest[end] == b'>' && end <= MARKER_NAME_MAX {
                    let key = String::from_utf8_lossy(&rest[..end]);
                    if let Some(&prop) = keys.get(key.trim()) {
                        if best.as_ref().is_none_or(|(pos, _)| rel < *pos) {
                            best = Some((rel, InCallHit::Param { prop }));
                        }
                    }
                }
            }
            from = start;
        }
        if let Some(rel) = find_slice(window, b"</function>") {
            if best.as_ref().is_none_or(|(pos, _)| rel < *pos) {
                best = Some((rel, InCallHit::EndFunction));
            }
        }
        best.map(|(_, hit)| hit)
    }

    /// Earliest closing `parameter` or `function` tag inside a value's
    /// window. The tags are matched in full so the transition aligns with the
    /// matcher consuming the grammar's terminator literal.
    fn scan_value_exit(window: &[u8]) -> Option<ValueExit> {
        let param = find_slice(window, b"</parameter>");
        let func = find_slice(window, b"</function>");
        match (param, func) {
            (Some(a), Some(b)) => Some(if a <= b {
                ValueExit::CloseParam
            } else {
                ValueExit::EndFunction
            }),
            (Some(_), None) => Some(ValueExit::CloseParam),
            (None, Some(_)) => Some(ValueExit::EndFunction),
            (None, None) => None,
        }
    }

    /// Build the tool-call state machine for a request's strict tools. Each
    /// property of each tool gets one eagerly-compiled matcher; a schema that
    /// fails to compile rejects the request up front.
    pub(crate) fn tools_sampler(
        tokenizer: &crate::tokenizer::Tokenizer,
        eos_ids: &[u32],
        tools: &[(String, Json)],
    ) -> Result<Box<dyn ConstrainedSampler>, String> {
        let env = tokenizer_env(tokenizer, eos_ids)?;
        let mut factory = llguidance::ParserFactory::new_simple(&env)
            .map_err(|e| format!("llguidance factory: {e}"))?;
        factory.quiet();
        let mut specs = Vec::with_capacity(tools.len());
        let mut names = Vec::with_capacity(tools.len());
        let mut matchers = Vec::new();
        for (name, parameters) in tools {
            let mut keys = std::collections::HashMap::new();
            if let Some(properties) = parameters.get("properties").and_then(Json::as_object) {
                for (key, schema) in properties {
                    let grammar = value_grammar(schema)?;
                    let parser = factory
                        .create_parser(llguidance::api::TopLevelGrammar::from_lark(grammar))
                        .map_err(|e| format!("tool grammar compile ({name}.{key}): {e}"))?;
                    keys.insert(key.clone(), matchers.len());
                    matchers.push(llguidance::Matcher::new(Ok(parser)));
                }
            }
            specs.push(ToolSpec { keys });
            names.push(name.clone());
        }
        Ok(Box::new(ToolCallSampler {
            vocab: tokenizer.vocab_size(),
            tools: specs,
            names,
            matchers,
            state: ToolState::Free,
            window: Vec::new(),
        }))
    }

    /// Lark grammar for one parameter value: optional whitespace, the JSON
    /// representation of the property's schema, optional whitespace, and the
    /// `</parameter` terminator literal (so the model can always close the
    /// block). The key never enters the grammar; it is matched in host code.
    fn value_grammar(schema: &Json) -> Result<String, String> {
        let json =
            serde_json::to_string(schema).map_err(|e| format!("tool schema serialization: {e}"))?;
        Ok(format!(
            "start: WS* %json {json} WS* \"</parameter>\"\nWS: /[ \\t\\r\\n]*/\n"
        ))
    }

    /// Test-only: compile a raw Lark grammar (G2b fixture) through the same
    /// tokenizer trie and mask path as JSON schemas.
    #[cfg(test)]
    pub(crate) fn lark_sampler_for_test(
        tokenizer: &crate::tokenizer::Tokenizer,
        eos_ids: &[u32],
        grammar: &str,
    ) -> Result<Box<dyn ConstrainedSampler>, String> {
        let grammar = llguidance::api::TopLevelGrammar::from_lark(grammar.to_string());
        Ok(Box::new(compile(tokenizer, eos_ids, grammar)?))
    }

    fn json_to_ll(schema: &Json) -> serde_json::Value {
        use serde_json::Value as V;
        match schema {
            Json::Null => V::Null,
            Json::Bool(b) => V::Bool(*b),
            Json::Number(n) => n
                .as_i64()
                .map_or_else(|| V::from(n.as_f64().unwrap_or(0.0)), V::from),
            Json::String(s) => V::String(s.clone()),
            Json::Array(items) => V::Array(items.iter().map(json_to_ll).collect()),
            Json::Object(entries) => V::Object(
                entries
                    .iter()
                    .map(|(k, v)| (k.clone(), json_to_ll(v)))
                    .collect(),
            ),
        }
    }
}

#[cfg(feature = "grammar")]
fn json_schema_sampler(
    tokenizer: &crate::tokenizer::Tokenizer,
    eos_ids: &[u32],
    schema: &Json,
) -> Result<Box<dyn ConstrainedSampler>, String> {
    llg::json_schema_sampler(tokenizer, eos_ids, schema)
}

#[cfg(feature = "grammar")]
fn tools_sampler(
    tokenizer: &crate::tokenizer::Tokenizer,
    eos_ids: &[u32],
    tools: &[(String, Json)],
) -> Result<Box<dyn ConstrainedSampler>, String> {
    llg::tools_sampler(tokenizer, eos_ids, tools)
}

/// Test-only raw-Lark entry point (G2b fixture); not part of the request API.
#[cfg(all(test, feature = "grammar"))]
fn lark_sampler_for_test(
    grammar: &str,
    tokenizer: &crate::tokenizer::Tokenizer,
    eos_ids: &[u32],
) -> Result<Box<dyn ConstrainedSampler>, String> {
    llg::lark_sampler_for_test(tokenizer, eos_ids, grammar)
}

#[cfg(not(feature = "grammar"))]
#[allow(dead_code)]
fn json_schema_sampler(
    _tokenizer: &crate::tokenizer::Tokenizer,
    _eos_ids: &[u32],
    _schema: &Json,
) -> Result<Box<dyn ConstrainedSampler>, String> {
    Err(UNAVAILABLE.into())
}

#[cfg(not(feature = "grammar"))]
#[allow(dead_code)]
fn tools_sampler(
    _tokenizer: &crate::tokenizer::Tokenizer,
    _eos_ids: &[u32],
    _tools: &[(String, Json)],
) -> Result<Box<dyn ConstrainedSampler>, String> {
    Err(UNAVAILABLE.into())
}

// ---------------------------------------------------------------------------
// Sampler integration helpers (feature-independent)
// ---------------------------------------------------------------------------

/// Apply the grammar mask to penalty-adjusted logits in place. Masked
/// entries become negative infinity, which every sampler core and the
/// softmax path already handle (exp(-inf) = 0), and the logprob measurement
/// then reports the same masked distribution the token was drawn from.
/// A fully-masked-out distribution is rejected by
/// [`ConstrainedSampler::allowed_tokens`] before we get here.
#[allow(dead_code)] // wired through the `grammar` feature; unused otherwise
pub(crate) fn apply_mask(logits: &mut [f32], allowed: &[bool]) -> Result<(), String> {
    // Model heads can have padding IDs beyond the tokenizer vocabulary.
    if allowed.len() > logits.len() {
        return Err(format!(
            "grammar mask has {} entries, logits have {}",
            allowed.len(),
            logits.len()
        ));
    }
    for (id, slot) in logits.iter_mut().enumerate() {
        if !allowed.get(id).copied().unwrap_or(false) || !slot.is_finite() {
            *slot = f32::NEG_INFINITY;
        }
    }
    if !logits.iter().any(|v| v.is_finite()) {
        return Err("grammar allows no token with a finite logit".into());
    }
    Ok(())
}

/// Test-only: verify every byte of `text` is accepted by the JSON-schema
/// grammar for `schema` — i.e. `text` is a grammar-valid prefix/output. Used
/// by API-level tests to confirm the engine's constrained path never emits a
/// token outside the grammar, independent of which token an untrained model
/// happens to pick.
#[cfg(all(test, feature = "grammar"))]
pub(crate) fn grammar_accepts(schema: &Json, text: &str) -> bool {
    use crate::tokenizer::Tokenizer;
    let tokenizer = Tokenizer::tiny();
    let mut constraint = Constraint {
        spec: Spec::JsonSchema(schema.clone()),
        sampler: None,
    };
    constraint.start(&tokenizer, &[257]).unwrap();
    let Some(sampler) = constraint.sampler() else {
        return false;
    };
    for &b in text.as_bytes() {
        let allowed = match sampler.allowed_tokens() {
            Ok(a) => a,
            Err(_) => return false,
        };
        if b as usize >= allowed.len() || !allowed[b as usize] {
            return false;
        }
        if sampler.commit(b as u32, &[b]).is_err() {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Byte-level vocab IDs for the tiny fixture tokenizer: each ASCII byte
    /// maps to a char in the byte-level map; the map is the identity for
    /// printable ASCII, so the ID equals the byte for those.
    #[allow(dead_code)] // grammar-feature tests only
    fn byte_id(b: u8) -> u32 {
        b as u32
    }

    #[test]
    fn mask_rejects_length_mismatch() {
        let mut logits = vec![1.0, 2.0, 3.0];
        assert!(apply_mask(&mut logits, &[true; 4]).is_err());
        apply_mask(&mut logits, &[true]).unwrap();
        assert_eq!(logits, [1.0, f32::NEG_INFINITY, f32::NEG_INFINITY]);
    }

    #[test]
    fn mask_sets_disallowed_to_negative_infinity() {
        let mut logits = vec![1.0, 2.0, 3.0, 4.0];
        apply_mask(&mut logits, &[true, false, false, true]).unwrap();
        assert_eq!(logits[0], 1.0);
        assert_eq!(logits[1], f32::NEG_INFINITY);
        assert_eq!(logits[2], f32::NEG_INFINITY);
        assert_eq!(logits[3], 4.0);
    }

    #[test]
    fn parse_validates_schema_request() {
        let body = crate::json::parse(
            r#"{"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}}"#,
        )
        .unwrap();
        let parsed = parse(&body, true);
        if feature_enabled() {
            assert!(parsed.unwrap().is_some());
        } else {
            // Without the feature a schema request is rejected, not accepted.
            assert!(parsed.is_err());
        }
        // Remote refs are rejected before compilation.
        let body = crate::json::parse(
            r#"{"response_format":{"type":"json_schema","json_schema":{"schema":{"$ref":"https://example.com/s.json"}}}}"#,
        )
        .unwrap();
        assert!(parse(&body, true).is_err());
    }

    /// The tiny tokenizer's byte-level vocab: every ASCII byte is one token,
    /// so a grammar over `{`, `"`, `a`, `}` must allow exactly those IDs.
    #[cfg(feature = "grammar")]
    #[test]
    fn json_schema_sampler_masks_vocabulary() {
        use crate::tokenizer::Tokenizer;
        let tokenizer = Tokenizer::tiny();
        let schema = crate::json::parse(r#"{"type":"object","properties":{"a":{"type":"string","enum":["ab"]}},"required":["a"]}"#).unwrap();
        let mut constraint = Constraint {
            spec: Spec::JsonSchema(schema),
            sampler: None,
        };
        constraint.start(&tokenizer, &[257]).unwrap();
        let allowed = constraint.sampler().unwrap().allowed_tokens().unwrap();
        // The grammar starts with `{` (plus whitespace flexibility).
        assert!(allowed[byte_id(b'{') as usize]);
        assert!(!allowed[byte_id(b'x') as usize]);
        assert!(!allowed[256]); // special tokens are never grammar text
                                // Commit the opening brace: the next step must allow the key.
        assert!(!constraint
            .sampler()
            .unwrap()
            .commit(byte_id(b'{'), b"{")
            .unwrap());
        let allowed = constraint.sampler().unwrap().allowed_tokens().unwrap();
        assert!(allowed[byte_id(b'"') as usize]);
        assert!(!allowed[byte_id(b'x') as usize]);
    }

    #[test]
    fn parse_accepts_strict_tools() {
        // Non-strict tools stay prompt-only, unchanged.
        let body = crate::json::parse(
            r#"{"tools":[{"type":"function","function":{"name":"f","strict":false}}]}"#,
        )
        .unwrap();
        assert!(parse(&body, true).unwrap().is_none());
        // Tools are a chat-only surface; completions ignore them.
        let body = crate::json::parse(
            r#"{"tools":[{"type":"function","function":{"name":"f","strict":true}}]}"#,
        )
        .unwrap();
        assert!(parse(&body, false).unwrap().is_none());
        // A strict tool produces a Tools constraint (with the feature) and a
        // plain-text response format; without the feature it is rejected with
        // the UNAVAILABLE message rather than silently downgraded.
        let body = crate::json::parse(
            r#"{"tools":[{"type":"function","function":{"name":"get_weather","strict":true,"parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}"#,
        )
        .unwrap();
        let parsed = parse(&body, true);
        if feature_enabled() {
            let (constraint, format) = parsed.unwrap().expect("constraint produced");
            assert!(matches!(constraint.spec, Spec::Tools(_)));
            assert!(matches!(format, crate::params::ResponseFormat::Text));
        } else {
            let err = match parsed {
                Ok(_) => {
                    panic!("strict tool request should be rejected without the grammar feature")
                }
                Err(e) => e,
            };
            assert_eq!(err.0, 400);
            assert!(err.1.contains("grammar"));
        }
        // Remote `$ref` in parameters is rejected before compilation.
        let body = crate::json::parse(
            r#"{"tools":[{"type":"function","function":{"name":"f","strict":true,"parameters":{"$ref":"http://x/y"}}}]}"#,
        )
        .unwrap();
        assert!(parse(&body, true).is_err());
        // Tool names with whitespace or angle brackets are rejected.
        let body = crate::json::parse(
            r#"{"tools":[{"type":"function","function":{"name":"bad name","strict":true}}]}"#,
        )
        .unwrap();
        let err = match parse(&body, true) {
            Ok(_) => panic!("invalid tool name should be rejected"),
            Err(e) => e,
        };
        assert_eq!(err.0, 400);
        // A json_schema response_format cannot be combined with strict tools.
        let body = crate::json::parse(
            r#"{"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object"}}},"tools":[{"type":"function","function":{"name":"f","strict":true}}]}"#,
        )
        .unwrap();
        let err = match parse(&body, true) {
            Ok(_) => panic!("json_schema combined with strict tools should be rejected"),
            Err(e) => e,
        };
        assert_eq!(err.0, 400);
        assert!(err.1.contains("cannot be combined"));
    }

    /// G2: the host-side tool-call state machine keeps prose around a Qwen
    /// `<tool_call>` unconstrained and masks each `<parameter=key>` value
    /// against the property's schema. Driven byte-by-byte with the tiny
    /// fixture tokenizer (each ASCII byte is one token).
    #[cfg(feature = "grammar")]
    #[test]
    fn tool_call_sampler_constrains_parameter_values() {
        use crate::tokenizer::Tokenizer;
        let tokenizer = Tokenizer::tiny();
        let params = crate::json::parse(
            r#"{"type":"object","properties":{"city":{"type":"string","enum":["Paris","London"]},"days":{"type":"integer"}},"required":["city","days"]}"#,
        )
        .unwrap();
        let mut sampler = tools_sampler(&tokenizer, &[257], &[("get_weather".to_string(), params)])
            .expect("tool grammar compiles");

        // Free prose is unconstrained.
        let allowed = sampler.allowed_tokens().unwrap();
        assert!(allowed[byte_id(b'I') as usize]);
        assert!(allowed[byte_id(b' ') as usize]);

        // The call opener transitions Free -> InCall on `<function=get_weather>`.
        for &b in b"Let me check. <tool_call>\n<function=get_weather>\n" {
            assert!(sampler.allowed_tokens().unwrap()[b as usize]);
            assert!(!sampler.commit(b as u32, &[b]).unwrap());
        }

        // InCall: opening the city parameter enters the value matcher.
        for &b in b"<parameter=city>\n" {
            assert!(!sampler.commit(b as u32, &[b]).unwrap());
        }

        // Value: the enum string schema allows `"` (and whitespace) next; an
        // arbitrary character is masked out.
        let allowed = sampler.allowed_tokens().unwrap();
        assert!(allowed[byte_id(b'"') as usize]);
        assert!(!allowed[byte_id(b'x') as usize]);

        // A valid value plus the full terminator returns to InCall.
        for &b in b"\"Paris\"\n</parameter>" {
            assert!(sampler.allowed_tokens().unwrap()[b as usize]);
            assert!(!sampler.commit(b as u32, &[b]).unwrap());
        }

        // The second parameter is constrained by its own (integer) schema.
        for &b in b"\n<parameter=days>\n" {
            assert!(!sampler.commit(b as u32, &[b]).unwrap());
        }
        let allowed = sampler.allowed_tokens().unwrap();
        assert!(allowed[byte_id(b'5') as usize]);
        assert!(!allowed[byte_id(b'x') as usize]);
        for &b in b"5\n</parameter>" {
            assert!(!sampler.commit(b as u32, &[b]).unwrap());
        }

        // Closing the call returns to unconstrained prose.
        for &b in b"\n</function>\n</tool_call>" {
            assert!(!sampler.commit(b as u32, &[b]).unwrap());
        }
        let allowed = sampler.allowed_tokens().unwrap();
        assert!(allowed[byte_id(b'P') as usize]);
        assert!(allowed[byte_id(b' ') as usize]);
    }

    #[allow(dead_code)] // grammar-feature tests only
    /// Consume `target` one byte at a time, asserting each byte is in the
    /// allowed set at its step. Returns the grammar's stopped flag after the
    /// final byte. This is the deterministic "guided walk" used by the
    /// fixture corpus: it proves the grammar accepts a known-valid instance
    /// without depending on which token an untrained model would pick.
    fn guided_walk(sampler: &mut dyn ConstrainedSampler, target: &[u8]) -> Result<bool, String> {
        for (step, &b) in target.iter().enumerate() {
            let allowed = sampler.allowed_tokens()?;
            if b as usize >= allowed.len() || !allowed[b as usize] {
                return Err(format!(
                    "step {step}: byte {:?} (id {b}) is not allowed",
                    b as char
                ));
            }
            let done = sampler.commit(b as u32, &[b])?;
            if step + 1 == target.len() {
                return Ok(done);
            }
        }
        Ok(false)
    }

    #[allow(dead_code)] // grammar-feature tests only
    /// Resolve a local `#/...` JSON pointer against the root document.
    fn resolve_ref(pointer: &str, root: &Json) -> Option<Json> {
        let mut current = root;
        for segment in pointer.strip_prefix("#/")?.split('/') {
            // Fixtures use plain keys; RFC 6901 ~0/~1 unescaping is not needed.
            current = current.get(segment)?;
        }
        Some(current.clone())
    }

    #[allow(dead_code)] // grammar-feature tests only
    /// Structural check of a value against a schema, covering the subset the
    /// fixture corpus uses: type, enum, required, properties, items, anyOf,
    /// and local `$ref`. Unknown/extra properties are allowed (JSON Schema's
    /// default `additionalProperties: true`).
    fn schema_valid(value: &Json, schema: &Json, root: &Json) -> bool {
        if let Some(reference) = schema.get("$ref").and_then(Json::as_str) {
            return match resolve_ref(reference, root) {
                Some(resolved) => schema_valid(value, &resolved, root),
                None => false,
            };
        }
        if let Some(ty) = schema.get("type").and_then(Json::as_str) {
            let type_ok = match ty {
                "object" => value.is_object(),
                "array" => value.is_array(),
                "string" => value.is_string(),
                "number" => value.is_number(),
                "integer" => value.is_number() && value.as_f64().is_some_and(|f| f == f.trunc()),
                "boolean" => value.is_boolean(),
                "null" => value.is_null(),
                _ => true,
            };
            if !type_ok {
                return false;
            }
        }
        if let Some(allowed) = schema.get("enum").and_then(Json::as_array) {
            if !allowed.contains(value) {
                return false;
            }
        }
        if value.is_object() {
            if let Some(required) = schema.get("required").and_then(Json::as_array) {
                for key in required {
                    if key.as_str().is_some_and(|k| value.get(k).is_none()) {
                        return false;
                    }
                }
            }
            if let Some(properties) = schema.get("properties").and_then(Json::as_object) {
                for (key, val) in value.as_object().unwrap() {
                    if let Some(sub) = properties.get(key) {
                        if !schema_valid(val, sub, root) {
                            return false;
                        }
                    }
                }
            }
        }
        if value.is_array() {
            if let Some(items) = schema.get("items") {
                for val in value.as_array().unwrap() {
                    if !schema_valid(val, items, root) {
                        return false;
                    }
                }
            }
        }
        if let Some(branches) = schema.get("anyOf").and_then(Json::as_array) {
            if !branches.iter().any(|b| schema_valid(value, b, root)) {
                return false;
            }
        }
        true
    }

    /// G2 acceptance: 100% schema-valid output on a synthetic fixture corpus.
    /// Each fixture is a schema plus one known-valid instance; the guided
    /// walk proves the grammar admits every byte of the instance and reports
    /// completion at the end, and the structural checker confirms the
    /// instance actually satisfies the schema.
    #[cfg(feature = "grammar")]
    #[test]
    fn fixture_corpus_produces_schema_valid_output() {
        use crate::tokenizer::Tokenizer;
        let tokenizer = Tokenizer::tiny();
        // (schema, valid instance) pairs covering the G2a subset.
        let fixtures: &[(&str, &str)] = &[
            (
                r#"{"type":"object","properties":{"answer":{"type":"string","enum":["yes","no"]}},"required":["answer"]}"#,
                r#"{"answer":"yes"}"#,
            ),
            (
                r#"{"type":"object","properties":{"user":{"type":"object","properties":{"name":{"type":"string","enum":["bob"]}},"required":["name"]}},"required":["user"]}"#,
                r#"{"user":{"name":"bob"}}"#,
            ),
            (
                r#"{"type":"object","properties":{"tags":{"type":"array","items":{"type":"string","enum":["a","b"]}}},"required":["tags"]}"#,
                r#"{"tags":["a","b"]}"#,
            ),
            (
                r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}"#,
                r#"{"ok":true}"#,
            ),
            (
                r#"{"type":"object","properties":{"v":{"type":"null"}},"required":["v"]}"#,
                r#"{"v":null}"#,
            ),
            (
                r#"{"type":"object","properties":{"n":{"type":"integer","minimum":1,"maximum":9}},"required":["n"]}"#,
                r#"{"n":5}"#,
            ),
            (
                r#"{"type":"object","properties":{"x":{"anyOf":[{"type":"string","enum":["s"]},{"type":"string","enum":["t"]}] }},"required":["x"]}"#,
                r#"{"x":"s"}"#,
            ),
            (
                r##"{"type":"object","definitions":{"color":{"type":"string","enum":["red","blue"]}},"properties":{"c":{"$ref":"#/definitions/color"}},"required":["c"]}"##,
                r#"{"c":"red"}"#,
            ),
        ];
        for (schema_str, target) in fixtures {
            let schema = crate::json::parse(schema_str).expect("fixture schema parses");
            // The instance must genuinely satisfy the schema.
            let instance = crate::json::parse(target).expect("fixture instance parses");
            assert!(
                schema_valid(&instance, &schema, &schema),
                "fixture instance is not schema-valid: {target}"
            );
            let mut constraint = Constraint {
                spec: Spec::JsonSchema(schema.clone()),
                sampler: None,
            };
            constraint
                .start(&tokenizer, &[257])
                .expect("grammar compiles");
            let done = guided_walk(constraint.sampler().unwrap(), target.as_bytes())
                .unwrap_or_else(|e| panic!("schema {schema_str}: {e}"));
            assert!(done, "grammar did not report completion after {target}");
        }
    }

    /// G2 acceptance: a fixture Lark CFG validates through the same mask
    /// path as JSON schemas (G2b), using the test-only raw-Lark entry point.
    #[cfg(feature = "grammar")]
    #[test]
    fn lark_grammar_fixture_validates_through_mask_path() {
        use crate::tokenizer::Tokenizer;
        let tokenizer = Tokenizer::tiny();
        let grammar = r#"start: greeting "_" name
greeting: "hello" | "hi"
name: "bob" | "ann"
"#;
        // A byte outside every alternative must be masked out at the start.
        let mut sampler = lark_sampler_for_test(grammar, &tokenizer, &[257]).unwrap();
        let allowed = sampler.allowed_tokens().unwrap();
        assert!(allowed[byte_id(b'h') as usize]);
        assert!(!allowed[byte_id(b'z') as usize]);

        for target in ["hello_bob", "hi_ann"] {
            let mut sampler = lark_sampler_for_test(grammar, &tokenizer, &[257]).unwrap();
            let done = guided_walk(sampler.as_mut(), target.as_bytes()).unwrap();
            assert!(done, "CFG did not complete after {target}");
        }
    }
}
