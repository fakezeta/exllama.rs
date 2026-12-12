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
//!
//! Strict tool-argument constraints are detected but **not** enforced yet:
//! a static CFG cannot keep free-form reasoning around a Qwen `<tool_call>`
//! unconstrained while pinning the `<parameter=key>` argument blocks without
//! a permissive escape that keeps the token mask fully open. Such requests
//! are rejected with a clear error rather than silently downgraded; see the
//! G2 follow-up in IMPROVEMENT_PLAN.md.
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
        // Strict tool-argument constraints are not enforced yet. A correct
        // grammar must keep the free-form reasoning around a call
        // unconstrained while pinning the `<parameter=key>` argument blocks,
        // but a static context-free grammar cannot express "free text except
        // inside a call" without a permissive escape that keeps the token
        // mask fully open (verified: the mask does not narrow at the call
        // trigger). Silently downgrading a `strict` request would break its
        // hard-guarantee contract, so reject honestly instead. See the G2
        // follow-up in IMPROVEMENT_PLAN.md.
        let has_strict = body["tools"]
            .as_array()
            .unwrap_or(&Vec::new())
            .iter()
            .any(|tool| {
                tool.get("function")
                    .and_then(|f| f.get("strict"))
                    .and_then(Json::as_bool)
                    .unwrap_or(false)
            });
        if has_strict {
            return Err(bad(STRICT_TOOLS_UNAVAILABLE));
        }
    }

    Ok(None)
}

pub(crate) const UNAVAILABLE: &str =
    "constrained decoding requires the 'grammar' feature (build with --features grammar)";

/// Strict tool-argument constraints are detected but not enforced yet; the
/// free-form-prose / CFG tension is documented in IMPROVEMENT_PLAN.md (G2).
pub(crate) const STRICT_TOOLS_UNAVAILABLE: &str =
    "strict tool-argument constraints are not supported yet; use response_format json_schema";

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
        if sampler.commit(b as u32).is_err() {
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
        assert!(!constraint.sampler().unwrap().commit(byte_id(b'{')).unwrap());
        let allowed = constraint.sampler().unwrap().allowed_tokens().unwrap();
        assert!(allowed[byte_id(b'"') as usize]);
        assert!(!allowed[byte_id(b'x') as usize]);
    }

    #[test]
    fn parse_rejects_strict_tools() {
        // Non-strict tools stay prompt-only, unchanged.
        let body = crate::json::parse(
            r#"{"tools":[{"type":"function","function":{"name":"f","strict":false}}]}"#,
        )
        .unwrap();
        assert!(parse(&body, true).unwrap().is_none());
        // Strict tool-argument constraints are not enforced yet, so a
        // `strict: true` request is rejected honestly instead of silently
        // downgraded (the free-form-prose / CFG tension is documented in
        // IMPROVEMENT_PLAN.md).
        let body = crate::json::parse(
            r#"{"tools":[{"type":"function","function":{"name":"f","strict":true}}]}"#,
        )
        .unwrap();
        let err = match parse(&body, true) {
            Ok(_) => panic!("strict tool request should be rejected"),
            Err(e) => e,
        };
        assert_eq!(err.0, 400);
        assert!(err.1.contains("strict tool-argument constraints"));
        // The rejection does not depend on the grammar feature.
        let body = crate::json::parse(
            r#"{"tools":[{"type":"function","function":{"name":"f","strict":true,"parameters":{"$ref":"http://x/y"}}}]}"#,
        )
        .unwrap();
        assert!(parse(&body, true).is_err());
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
            let done = sampler.commit(b as u32)?;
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
