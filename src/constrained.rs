//! Token-grammar-constrained decoding (Priority 4, G2).
//!
//! The `grammar` feature embeds the `llguidance` engine — the same library
//! upstream ExLlamaV3's `LLGuidanceFilter` imports. Grammar compilation and
//! per-token mask computation live behind the [`ConstrainedSampler`] trait
//! and the [`Constraint`] request type so the engine and API layers never
//! reference llguidance types; without the feature this module validates
//! request shape and reports that the feature is unavailable.
//!
//! Request surface (first increment):
//! - `response_format: {"type": "json_schema", ...}` — the schema compiles
//!   through llguidance's built-in resolver; `$ref` is limited to local
//!   `#/...` pointers (no network fetches). `oneOf` is approximated as
//!   `anyOf` (llguidance documents the same fallback).
//! - OpenAI `tools` with `strict: true` functions — each tool's argument
//!   schema compiles as an Lark grammar in Qwen's `<tool_call>` protocol.
//!   Free text before the first `<function=` stays unconstrained (reasoning,
//!   prose, markers); from `<function=` the tool name and parameter values
//!   are schema-constrained (D1 trigger semantics).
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

    /// Commit the token that was actually sampled. Returns `true` when the
    /// grammar considers the sequence complete (no further extension is
    /// possible); the server then finishes the choice with `stop`.
    fn commit(&mut self, token: u32) -> Result<bool, String>;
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
    /// `(tool name, argument schema)` pairs for `strict: true` tools.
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
            Spec::Tools(tools) => {
                let borrowed: Vec<(&str, &Json)> = tools
                    .iter()
                    .map(|(name, schema)| (name.as_str(), schema))
                    .collect();
                tools_sampler(tokenizer, eos_ids, &borrowed)?
            }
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

    let tools_empty = body
        .get("tools")
        .and_then(Json::as_array)
        .unwrap_or(&Vec::new())
        .is_empty();
    if chat && !tools_empty {
        let mut tools: Vec<(String, Json)> = Vec::new();
        for tool in body["tools"].as_array().unwrap_or(&Vec::new()) {
            let function = match tool.get("function") {
                Some(f) => f,
                // Malformed tool entries are the prompt renderer's concern;
                // the constraint parser only inspects well-formed strict
                // tools. Leave them to the existing validation instead of
                // changing non-constrained behavior.
                None => continue,
            };
            let name = match function.get("name").and_then(|n| n.as_str()) {
                Some(n) => n,
                None => continue,
            };
            let strict = function
                .get("strict")
                .and_then(|s| s.as_bool())
                .unwrap_or(false);
            if !strict {
                // Non-strict tools stay prompt-only, as before.
                continue;
            }
            // Tool names become lark terminals; keep them identifier-shaped.
            if name.is_empty()
                || !name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
            {
                return Err(bad(&format!(
                    "strict tool names must be non-empty identifiers: {name:?}"
                )));
            }
            let parameters = function.get("parameters").cloned().unwrap_or_else(|| {
                crate::json::object([("type".to_string(), Json::String("object".into()))])
            });
            check_local_refs(&parameters)?;
            tools.push((name.to_string(), parameters));
        }
        if !tools.is_empty() {
            if !feature_enabled() {
                return Err(bad(UNAVAILABLE));
            }
            return Ok(Some((
                Constraint {
                    spec: Spec::Tools(tools),
                    sampler: None,
                },
                crate::params::ResponseFormat::Text,
            )));
        }
    }

    Ok(None)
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

        fn commit(&mut self, token: u32) -> Result<bool, String> {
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

    pub(crate) fn tools_sampler(
        tokenizer: &crate::tokenizer::Tokenizer,
        eos_ids: &[u32],
        tools: &[(&str, &Json)],
    ) -> Result<Box<dyn ConstrainedSampler>, String> {
        // Qwen tool-call activation grammar. Free `text` runs until a
        // `<function=` opens a call; inside a call the tool-name terminal
        // pins the function and its `%json` schema constrains the parameter
        // values, ending at `</parameter`. After the call closes, control
        // returns to free text so multi-step tool use still works.
        //
        // llguidance's `%json` embeds its own JSON-schema compiler inside a
        // Lark grammar (see its tests/test_ll.rs tool-string examples), so
        // argument syntax stays upstream's responsibility.
        // The `call` alternative must reference the generated rules; build
        // the alternation from the collected tool names.
        let mut alternatives = String::new();
        for (i, (name, _)) in tools.iter().enumerate() {
            if i > 0 {
                alternatives.push_str(" | ");
            }
            alternatives.push_str(&format!("call_{}", name.to_lowercase()));
        }
        // Lark rule names must be lowercase; tool names are validated as
        // identifiers, so map them through a lowercase-safe rule name.
        let mut grammar =
            format!("start: ( {alternatives} | text )* text\nTEXT: /(\\n|.)*/\ntext: TEXT\n");
        for (name, parameters) in tools {
            let json = serde_json::to_string(&json_to_ll(parameters))
                .map_err(|e| format!("tool schema serialization: {e}"))?;
            let rule = format!("call_{}", name.to_lowercase());
            grammar.push_str(&format!(
                "{rule}: \"<function\" \"={name}>\" WS* %json {json} WS* \"</\"\n\
                 WS: /[ \\t\\r\\n]*/\n"
            ));
        }
        let grammar = llguidance::api::TopLevelGrammar::from_lark(grammar);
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
    tools: &[(&str, &Json)],
) -> Result<Box<dyn ConstrainedSampler>, String> {
    llg::tools_sampler(tokenizer, eos_ids, tools)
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
    _tools: &[(&str, &Json)],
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
    if allowed.len() != logits.len() {
        return Err(format!(
            "grammar mask has {} entries, logits have {}",
            allowed.len(),
            logits.len()
        ));
    }
    for (slot, &ok) in logits.iter_mut().zip(allowed) {
        if !ok {
            *slot = f32::NEG_INFINITY;
        }
    }
    Ok(())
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
        assert!(apply_mask(&mut logits, &[true]).is_err());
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

    #[test]
    fn parse_rejects_remote_refs_in_tools() {
        let body = crate::json::parse(
            r#"{"tools":[{"type":"function","function":{"name":"f","strict":true,"parameters":{"$ref":"http://x/y"}}}]}"#,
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
        assert!(!constraint.sampler().unwrap().commit(byte_id(b'{')).unwrap());
        let allowed = constraint.sampler().unwrap().allowed_tokens().unwrap();
        assert!(allowed[byte_id(b'"') as usize]);
        assert!(!allowed[byte_id(b'x') as usize]);
    }

    #[cfg(feature = "grammar")]
    #[test]
    fn tools_sampler_constrains_arguments_after_marker() {
        use crate::tokenizer::Tokenizer;
        let tokenizer = Tokenizer::tiny();
        let parameters = crate::json::parse(
            r#"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}"#,
        )
        .unwrap();
        let mut constraint = Constraint {
            spec: Spec::Tools(vec![("get_weather".to_string(), parameters)]),
            sampler: None,
        };
        constraint.start(&tokenizer, &[257]).unwrap();
        // Free text is allowed before the tool opens.
        let allowed = constraint.sampler().unwrap().allowed_tokens().unwrap();
        assert!(allowed[byte_id(b'a') as usize]);
        assert!(allowed[byte_id(b'<') as usize]);
        // Feed the exact Qwen opener: `<function=get_weather>`.
        for &b in b"<function=get_weather>" {
            let id = byte_id(b);
            assert!(
                constraint.sampler().unwrap().allowed_tokens().unwrap()[id as usize],
                "opener byte {:?} blocked",
                b as char
            );
            assert!(!constraint.sampler().unwrap().commit(id).unwrap());
        }
        // After the opener the grammar expects the JSON object. Whitespace
        // is flexible (WS* before %json), so `{` is allowed; the argument
        // grammar itself is exercised by the JSON-schema tests above.
        let allowed = constraint.sampler().unwrap().allowed_tokens().unwrap();
        assert!(allowed[byte_id(b'{') as usize]);
    }

    #[test]
    fn parse_accepts_strict_tools_only() {
        let body = crate::json::parse(
            r#"{"tools":[{"type":"function","function":{"name":"f","strict":false}}]}"#,
        )
        .unwrap();
        assert!(parse(&body, true).unwrap().is_none());
        let body = crate::json::parse(
            r#"{"tools":[{"type":"function","function":{"name":"f","strict":true}}]}"#,
        )
        .unwrap();
        if feature_enabled() {
            assert!(parse(&body, true).unwrap().is_some());
        }
    }
}
