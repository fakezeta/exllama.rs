//! In-process inference engine: the generation loop, prefill reuse, and
//! sampling. One `Engine` owns a pool of model instances and hands out
//! exclusive leases; `api.rs` dispatches requests, `gpu.rs` mirrors the
//! sampler for device-resident decoding.

use crate::chat::{ChatFormat, Message, ReasoningTokens};
#[cfg(feature = "gpu")]
use crate::model::SampleSpec;
use crate::model::{Decoder, Model, Snapshot};
use crate::params::{apply_response_format_chat, apply_response_format_text, Params};
use crate::rng::Rng;
use crate::tokenizer::Tokenizer;
use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// A single generation holds the model mutex, so bound its wall-clock time
/// regardless of the requested token count.
pub(crate) const MAX_GENERATION_SECONDS: u64 = 300;

/// A single token's log probability (used for top_logprobs entries).
#[derive(Clone, Debug)]
pub struct Logprob {
    pub token: String,
    pub token_id: u32,
    pub logprob: f32,
}

/// Log probability of a generated token plus its most likely alternatives.
#[derive(Clone, Debug)]
pub struct TokenLogprob {
    pub token: String,
    pub token_id: u32,
    pub logprob: f32,
    pub top: Vec<Logprob>,
}

pub struct GenResult {
    pub text: String,
    /// Thinking trace emitted between `<think>` and `</think>` (Qwen3.5).
    pub reasoning_content: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: String,
    pub loop_detected: bool,
    /// One entry per generated completion token (empty unless `logprobs` is on).
    /// Delimiters and stop tokens are excluded, matching `completion_tokens`.
    pub logprobs: Vec<TokenLogprob>,
    /// Seconds spent in the prompt forward pass(es). `0.0` when the prompt was
    /// restored from a shared `PrefillState` (its cost is amortized elsewhere).
    pub prefill_seconds: f64,
    /// Seconds spent in the decode loop (sampling + one forward per token).
    pub decode_seconds: f64,
}

/// Post-prefill state that can be restored for every choice when `n > 1`,
/// avoiding an O(n) repetition of the prompt forward pass.
pub(crate) struct PrefillState {
    model: Snapshot,
    logits: Vec<f32>,
    prompt_tokens: usize,
}

/// Render and tokenize chat once, before prefill or opening an SSE stream.
pub(crate) struct PreparedChat {
    pub(crate) ids: Vec<u32>,
    start_in_reasoning: bool,
}

/// Emit the longest valid UTF-8 prefix of `pending`, buffering the rest.
fn flush_utf8(pending: &mut Vec<u8>, target: &mut String) -> String {
    let valid = match std::str::from_utf8(pending) {
        Ok(_) => pending.len(),
        Err(e) => e.valid_up_to(),
    };
    if valid == 0 {
        return String::new();
    }
    let chunk = String::from_utf8_lossy(&pending[..valid]).into_owned();
    pending.drain(..valid);
    target.push_str(&chunk);
    chunk
}

/// Monotonic counter used for request ids and for seeding unseeded requests.
/// Wall-clock time alone collides for concurrent requests in the same second.
static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Routes generated text into the answer and reasoning streams.
///
/// Three jobs, all of which matter for streaming:
///   1. Assemble UTF-8 characters that are split across token boundaries.
///   2. Hold back a short tail of *answer* text so a `stop` string can be
///      removed before any chunk is sent to the client.
///   3. Track `<think>` / `</think>` and flush buffered text to the stream
///      that was active when that text was generated.
struct OutputRouter {
    delimiters: Option<ReasoningTokens>,
    in_reasoning: bool,
    stops: Vec<String>,
    max_stop_len: usize,
    /// Bytes of an incomplete UTF-8 character at the token boundary.
    bytes: Vec<u8>,
    /// Complete characters withheld for stop-string detection, and the stream
    /// they belong to (a delimiter can switch streams while text is held).
    held: String,
    held_reasoning: bool,
    content: String,
    reasoning: String,
}

impl OutputRouter {
    fn new(
        delimiters: Option<ReasoningTokens>,
        start_in_reasoning: bool,
        stops: Vec<String>,
    ) -> Self {
        // Longest first: `stop: ["OP", "STOP"]` must strip the whole "STOP",
        // not leave "ST" because the shorter suffix happened to be listed
        // first. Tie order does not matter.
        let mut stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        stops.sort_by_key(|s| std::cmp::Reverse(s.len()));
        let max_stop_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        OutputRouter {
            delimiters,
            in_reasoning: delimiters.is_some() && start_in_reasoning,
            stops,
            max_stop_len,
            bytes: Vec::new(),
            held: String::new(),
            held_reasoning: false,
            content: String::new(),
            reasoning: String::new(),
        }
    }

    fn is_delimiter(&self, tok: u32) -> bool {
        self.delimiters
            .is_some_and(|d| tok == d.start || tok == d.end)
    }

    /// Switch stream after a reasoning delimiter. Text buffered for the old
    /// stream (including the withheld stop-tail) is emitted before toggling.
    /// Returns true if a stop string matched or the client disconnected.
    fn toggle(&mut self, tok: u32, emit: &mut dyn FnMut(&str, bool) -> bool) -> bool {
        let was = self.in_reasoning;
        let mut stopped = self.flush_complete(emit);
        // Incomplete bytes belong to the stream that was active when they
        // were generated; a delimiter can never complete them, so emit them
        // lossily now instead of letting them leak into the other stream.
        if !self.bytes.is_empty() {
            let chunk = String::from_utf8_lossy(&self.bytes).into_owned();
            self.bytes.clear();
            if was {
                self.reasoning.push_str(&chunk);
            } else {
                self.content.push_str(&chunk);
            }
            stopped |= self.emit_chunk(&chunk, was, emit);
        }
        if !self.held.is_empty() {
            let rest = std::mem::take(&mut self.held);
            let held_reasoning = self.held_reasoning;
            if !emit(&rest, held_reasoning) {
                stopped = true;
            }
        }
        self.in_reasoning = self.delimiters.is_some_and(|d| tok == d.start);
        stopped
    }

    /// Feed the decoded bytes of a normal token. Returns true when a stop
    /// string matched or the client disconnected.
    fn push(&mut self, text: &[u8], emit: &mut dyn FnMut(&str, bool) -> bool) -> bool {
        self.bytes.extend_from_slice(text);
        self.flush_complete(emit)
    }

    /// Flush every complete character currently buffered.
    fn flush_complete(&mut self, emit: &mut dyn FnMut(&str, bool) -> bool) -> bool {
        let target = if self.in_reasoning {
            &mut self.reasoning
        } else {
            &mut self.content
        };
        let chunk = flush_utf8(&mut self.bytes, target);
        if chunk.is_empty() {
            return false;
        }
        self.emit_chunk(&chunk, self.in_reasoning, emit)
    }

    /// Append a complete chunk to the active stream and stream it, withholding
    /// a short tail for stop-string detection. Stops apply to reasoning text
    /// too: `<think>` output is still generated text, and a user-supplied stop
    /// must terminate it rather than being streamed verbatim.
    fn emit_chunk(
        &mut self,
        chunk: &str,
        in_reasoning: bool,
        emit: &mut dyn FnMut(&str, bool) -> bool,
    ) -> bool {
        self.held.push_str(chunk);
        self.held_reasoning = in_reasoning;

        // `flush_utf8` already appended `chunk` to the active stream, so it is
        // the suffix we need to test. Stops are sorted longest-first.
        let removed = {
            let target = if in_reasoning {
                &mut self.reasoning
            } else {
                &mut self.content
            };
            let before = target.len();
            for s in &self.stops {
                if target.ends_with(s.as_str()) {
                    let stop_len = s.len();
                    target.truncate(target.len() - stop_len);
                    break;
                }
            }
            before - target.len()
        };
        if removed > 0 {
            if self.held.len() >= removed {
                self.held.truncate(self.held.len() - removed);
            } else {
                self.held.clear();
            }
            let rest = std::mem::take(&mut self.held);
            if !rest.is_empty() {
                let _ = emit(&rest, in_reasoning);
            }
            return true;
        }

        // Emit everything except a tail that may still grow into a stop
        // string, extending the cut to a UTF-8 character boundary.
        let keep = self.max_stop_len.min(self.held.len());
        let mut cut = self.held.len() - keep;
        while cut > 0 && !self.held.is_char_boundary(cut) {
            cut -= 1;
        }
        if cut > 0 {
            let out = self.held[..cut].to_string();
            self.held = self.held[cut..].to_string();
            if !emit(&out, in_reasoning) {
                return true;
            }
        }
        false
    }

    /// Called once generation ends: emit the held tail and any leftover bytes.
    fn finish(&mut self, emit: &mut dyn FnMut(&str, bool) -> bool) {
        let _ = self.flush_complete(emit);
        if !self.bytes.is_empty() {
            let chunk = String::from_utf8_lossy(&self.bytes).into_owned();
            self.bytes.clear();
            if self.in_reasoning {
                self.reasoning.push_str(&chunk);
            } else {
                self.content.push_str(&chunk);
            }
            let _ = self.emit_chunk(&chunk, self.in_reasoning, emit);
        }
        if !self.held.is_empty() {
            let rest = std::mem::take(&mut self.held);
            let held_reasoning = self.held_reasoning;
            let _ = emit(&rest, held_reasoning);
        }
    }
}

/// Bounds requests waiting on (or using) the single model mutex. Without this,
/// every connection thread can block in `run_chat` while holding a parsed
/// request; excess callers get a prompt 429 instead of piling up.
const MAX_QUEUED_REQUESTS: usize = 16;
const MAX_REPLAY_REQUESTS: usize = 32;

struct Admission {
    active: AtomicUsize,
    limit: usize,
}

impl Admission {
    fn try_acquire(&self) -> bool {
        // `AtomicUsize::try_update` is still unstable on the minimum supported
        // Rust version, so use a plain CAS loop. The counter only ever moves
        // between zero and the configured limit, so it cannot overflow.
        let mut cur = self.active.load(Ordering::Acquire);
        loop {
            if cur >= self.limit {
                return false;
            }
            match self.active.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    fn release(&self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Releases an admission slot when a request handler returns (or panics).
pub(crate) struct AdmissionGuard<'a>(&'a Admission);

impl Drop for AdmissionGuard<'_> {
    fn drop(&mut self) {
        self.0.release();
    }
}

/// Exclusive use of one model instance. Returning the lease hands the slot
/// back to the pool so another request can decode with the same shared weights.
/// Speculative rounds only commit the matching prefix. Use that prefix as
/// feedback, not individual proposals after the first rejection (which the
/// target never sampled). State is local to one completion choice.
struct AdaptiveMtp {
    max: usize,
    width: usize,
    offered: usize,
    accepted: usize,
    poor_rounds: usize,
    cooldown: usize,
    next_cooldown: usize,
    skipped: usize,
    shorten_next: bool,
}

impl AdaptiveMtp {
    const MIN_COOLDOWN: usize = 16;
    const MAX_COOLDOWN: usize = 64;

    fn new(max: usize) -> Self {
        Self {
            max,
            width: max,
            offered: 0,
            accepted: 0,
            poor_rounds: 0,
            cooldown: 0,
            next_cooldown: Self::MIN_COOLDOWN,
            skipped: 0,
            shorten_next: false,
        }
    }

    fn budget(&mut self, remaining: usize) -> usize {
        if remaining != 0 && self.cooldown != 0 {
            self.cooldown -= 1;
            self.skipped += 1;
            return 0;
        }
        if remaining == 0 {
            return 0;
        }
        let shorten = std::mem::take(&mut self.shorten_next);
        remaining.min(self.width.saturating_sub(usize::from(shorten)).max(1))
    }

    fn start_round(&mut self, offered: usize) {
        self.offered = offered;
        self.accepted = 0;
    }

    /// G4b: gate the next round by the target's own probability of each
    /// proposal. A low-confidence round shortens drafting by one proposal;
    /// acceptance feedback can still lengthen it, preserving the old policy's
    /// recovery behavior.
    #[cfg(any(feature = "gpu", test))]
    fn observe_confidence(&mut self, confidence: &[f32]) {
        self.shorten_next = confidence.len() > 1
            && confidence.iter().sum::<f32>() / (confidence.len() as f32) < 0.5;
    }

    fn observe(&mut self, matched: bool) {
        debug_assert!(self.offered > self.accepted);
        if matched {
            self.accepted += 1;
            if self.accepted != self.offered {
                return;
            }
            self.poor_rounds = 0;
            if self.offered == self.max {
                self.next_cooldown = Self::MIN_COOLDOWN;
            }
            self.width = (self.width + 1).min(self.max);
        } else {
            self.width = self.width.saturating_sub(1).max(1);
            self.poor_rounds = if self.accepted * 2 <= self.offered {
                self.poor_rounds + 1
            } else {
                0
            };
            if self.offered == 1 || self.poor_rounds >= 2 {
                static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *TRACE.get_or_init(|| std::env::var_os("EXLLAMA_MTP_POLICY_TRACE").is_some()) {
                    eprintln!(
                        "[mtp-policy] cooldown accepted={} offered={} poor_rounds={} steps={}",
                        self.accepted, self.offered, self.poor_rounds, self.next_cooldown
                    );
                }
                self.width = 1;
                self.cooldown = self.next_cooldown;
                self.next_cooldown = (2 * self.next_cooldown).min(Self::MAX_COOLDOWN);
                self.poor_rounds = 0;
            }
        }
        self.offered = 0;
    }
}

/// G4a prompt-lookup speculation. The history is the committed prompt plus
/// generated tokens. The recent tail is matched against earlier history at
/// token granularity; the tokens that followed the earliest earlier
/// occurrence become the proposals, capped by the configured budget. The
/// target still samples every emitted token, so a bad lookup only costs the
/// verification row.
#[derive(Clone, Debug)]
struct PromptLookupSpeculator {
    max: usize,
    history: Vec<u32>,
}

impl PromptLookupSpeculator {
    fn new(max: usize) -> Self {
        Self {
            max,
            history: Vec::new(),
        }
    }

    fn seed(&mut self, prompt: &[u32]) {
        self.history.clear();
        self.history.extend_from_slice(prompt);
    }

    fn push(&mut self, token: u32) {
        self.history.push(token);
    }

    fn propose(&self) -> std::collections::VecDeque<u32> {
        let mut proposals = std::collections::VecDeque::new();
        if self.max == 0 || self.history.len() < 2 {
            return proposals;
        }
        // Match the most recent `ctx_len` tokens against an earlier window.
        // Overlapping occurrences are allowed; the earliest one wins so the
        // proposal spans as much unseen continuation as possible.
        let ctx_len = self.max.min(self.history.len() - 1);
        let tail = &self.history[self.history.len() - ctx_len..];
        let mut best = None;
        for start in 0..self.history.len() - ctx_len {
            if &self.history[start..start + ctx_len] == tail {
                best = Some(start);
                break;
            }
        }
        let Some(start) = best else {
            return proposals;
        };
        let end = (start + ctx_len + self.max).min(self.history.len());
        proposals.extend(self.history[start + ctx_len..end].iter().copied());
        proposals
    }
}

struct ModelLease<'a> {
    engine: &'a Engine,
    guard: Option<MutexGuard<'a, Model>>,
    idx: usize,
    leased: bool,
    turn: Option<crate::kv_replay::Turn<'a>>,
}

impl ModelLease<'_> {
    fn release(&mut self) {
        if !self.leased {
            return;
        }
        if let Some(model) = self.guard.as_mut() {
            model.release_paged_kv();
        }
        self.guard.take(); // release the model before advertising the slot
        {
            let mut available = self
                .engine
                .available
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            available.push(self.idx);
            self.engine.ready.notify_one();
        }
        self.leased = false;
        self.turn.take(); // let the next resident in only after page release
    }

    fn handoff(&mut self, deadline: Instant) -> bool {
        self.release();
        if let Ok(lease) = self.engine.acquire_request_model(Some(deadline)) {
            *self = lease;
            true
        } else {
            false
        }
    }

    fn decode(&mut self, token: u32, deadline: Instant) -> Result<Vec<f32>, String> {
        let engine = self.engine;
        // MTP draft state and image rows only advance on the per-token path.
        let Some(batch) = engine
            .decode_batch
            .as_ref()
            .filter(|_| crate::model::supports_decode_batch(&***self))
        else {
            return self.advance(&[token], true);
        };
        if deadline.saturating_duration_since(Instant::now()) <= batch.wait
            || engine
                .available
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len()
                == engine.models.len() - 1
        {
            return self.advance(&[token], true);
        }
        // Keep the slot leased, but let the collector lock it for the group.
        self.guard.take();
        let result = batch.submit(&engine.models, self.idx, token);
        self.guard = Some(
            engine.models[self.idx]
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        result
    }
}

type DecodeResult = Result<Vec<f32>, String>;

struct DecodeJob {
    slot: usize,
    token: u32,
    reply: mpsc::Sender<DecodeResult>,
}

struct DecodeBatcher {
    pending: Mutex<Vec<DecodeJob>>,
    ready: Condvar,
    /// Allow the next group to collect while the current group computes.
    /// Without this, two staggered single-row forwards can stay out of phase
    /// for the entire request pair.
    flight: Mutex<()>,
    width: usize,
    wait: Duration,
    #[cfg(test)]
    grouped_steps: AtomicUsize,
}

impl DecodeBatcher {
    fn new(width: usize, wait: Duration) -> Self {
        Self {
            pending: Mutex::new(Vec::new()),
            ready: Condvar::new(),
            flight: Mutex::new(()),
            width,
            wait,
            #[cfg(test)]
            grouped_steps: AtomicUsize::new(0),
        }
    }

    fn submit(&self, models: &[Mutex<Model>], slot: usize, token: u32) -> DecodeResult {
        let (reply, result) = mpsc::channel();
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if pending.len() == self.width {
            drop(pending);
            return models[slot]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .advance(&[token], true);
        }
        let leader = pending.is_empty();
        pending.push(DecodeJob { slot, token, reply });
        if pending.len() == self.width {
            self.ready.notify_one();
        }
        drop(pending);
        if leader {
            let _flight = self.flight.lock().unwrap_or_else(|e| e.into_inner());
            let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            let (mut pending, _) = self
                .ready
                .wait_timeout_while(pending, self.wait, |queue| queue.len() < self.width)
                .unwrap_or_else(|e| e.into_inner());
            let jobs = std::mem::take(&mut *pending);
            drop(pending);
            self.run(models, jobs);
        }
        result
            .recv()
            .map_err(|_| "decode batch collector dropped the result")?
    }

    fn run(&self, models: &[Mutex<Model>], jobs: Vec<DecodeJob>) {
        let logits = {
            // Every job belongs to a different leased instance. Other groups
            // cannot acquire these same slots. Release all locks before reply.
            let mut guards: Vec<_> = jobs
                .iter()
                .map(|job| models[job.slot].lock().unwrap_or_else(|e| e.into_inner()))
                .collect();
            if let [job] = jobs.as_slice() {
                guards[0].advance(&[job.token], true).map(|row| vec![row])
            } else {
                #[cfg(test)]
                self.grouped_steps.fetch_add(1, Ordering::Relaxed);
                let mut lanes: Vec<_> = guards.iter_mut().map(|guard| &mut ***guard).collect();
                let tokens: Vec<_> = jobs.iter().map(|job| job.token).collect();
                let result = crate::model::advance_decode_batch(&mut lanes, &tokens);
                static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                static REPORTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
                if result.is_ok()
                    && *TRACE
                        .get_or_init(|| std::env::var_os("EXLLAMA_TRACE_DECODE_BATCH").is_some())
                    && REPORTED.set(()).is_ok()
                {
                    eprintln!("[batch] completed grouped decode lanes={}", jobs.len());
                }
                result
            }
        };
        match logits {
            Ok(rows) => {
                for (job, row) in jobs.into_iter().zip(rows) {
                    let _ = job.reply.send(Ok(row));
                }
            }
            Err(err) => {
                for job in jobs {
                    let _ = job.reply.send(Err(err.clone()));
                }
            }
        }
    }
}

impl Drop for ModelLease<'_> {
    fn drop(&mut self) {
        self.release();
    }
}

impl Deref for ModelLease<'_> {
    type Target = Model;
    fn deref(&self) -> &Self::Target {
        self.guard.as_ref().unwrap()
    }
}

impl DerefMut for ModelLease<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.guard.as_mut().unwrap()
    }
}

pub(crate) const DEFAULT_PREFILL_BATCH_SIZE: usize = 32;
pub(crate) const DEFAULT_DECODE_BATCH_SIZE: usize = 8;

struct KvReplay {
    residency: crate::kv_replay::Residency,
    quantum: std::num::NonZeroUsize,
    ram: Option<std::sync::Arc<crate::kv_ram::Budget>>,
    disk: Option<KvDisk>,
}

struct KvDisk {
    store: Mutex<crate::kv_disk::Store>,
    fingerprint: Vec<u8>,
}

impl KvDisk {
    fn key(&self, prompt: &[u32], committed: &[u32]) -> crate::kv_disk::Key {
        let mut fingerprint = self.fingerprint.clone();
        if committed.is_empty() {
            fingerprint.push(0); // prompt chunks only
        } else {
            // Prompt chunks plus singleton forwards: don't restore this as
            // if all tokens were originally computed in prompt chunks.
            fingerprint.push(1);
            fingerprint.extend_from_slice(&(prompt.len() as u64).to_le_bytes());
        }
        let tokens = prompt.iter().chain(committed).copied().collect();
        crate::kv_disk::Key {
            fingerprint,
            tokens,
        }
    }

    fn save(&self, model: &dyn Decoder, key: &crate::kv_disk::Key, debug: bool) -> bool {
        let result = model.export_disk_kv(key.tokens.len()).and_then(|state| {
            self.store
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .put(key, &state)
                .map_err(|e| e.to_string())
        });
        match result {
            Ok(written) => written,
            Err(e) => {
                if debug {
                    eprintln!("[kv-ssd] save skipped: {e}");
                }
                false
            }
        }
    }

    fn restore(&self, model: &mut dyn Decoder, key: &crate::kv_disk::Key, debug: bool) -> bool {
        let result = self
            .store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key);
        match result {
            Ok(Some(state)) => match model.import_disk_kv(key.tokens.len(), &state) {
                Ok(()) => true,
                Err(e) => {
                    if debug {
                        eprintln!("[kv-ssd] incompatible state, replaying: {e}");
                    }
                    false
                }
            },
            Ok(None) => false,
            Err(e) => {
                if debug {
                    eprintln!("[kv-ssd] read failed, replaying: {e}");
                }
                false
            }
        }
    }
}

pub struct Engine {
    prefill_batch_size: std::num::NonZeroUsize,
    /// Independent instances sharing the loaded weights (Arc-shared core).
    models: Vec<Mutex<Model>>,
    decode_batch: Option<DecodeBatcher>,
    external_draft: Option<(Mutex<Model>, usize)>,
    kv_replay: Option<KvReplay>,
    #[cfg(test)]
    kv_evictions: AtomicUsize,
    #[cfg(test)]
    kv_ram_restores: AtomicUsize,
    available: Mutex<Vec<usize>>,
    ready: Condvar,
    tokenizer: Tokenizer,
    eos_token_ids: Vec<u32>,
    chat_format: Option<ChatFormat>,
    #[cfg(feature = "hf-chat-template")]
    checkpoint_template: Option<crate::chat_template::CheckpointTemplate>,
    reasoning_tokens: Option<ReasoningTokens>,
    pub model_name: String,
    pub default_max_tokens: usize,
    /// Model-size-aware default for chat requests that omit `enable_thinking`.
    pub default_enable_thinking: bool,
    detect_loops: bool,
    admission: Admission,
    prompt_lookup_tokens: usize,
}

impl Engine {
    #[cfg(test)]
    pub fn new(
        model: Model,
        tokenizer: Tokenizer,
        model_name: String,
        default_max_tokens: usize,
        default_enable_thinking: bool,
    ) -> Self {
        Self::new_with_instances(
            model,
            tokenizer,
            model_name,
            default_max_tokens,
            default_enable_thinking,
            1,
        )
    }

    /// Build `instances` independent decoding states over the same loaded
    /// weights. Extra instances duplicate only KV/recurrent state, not the
    /// multi-GB weight matrices.
    pub fn new_with_instances(
        model: Model,
        tokenizer: Tokenizer,
        model_name: String,
        default_max_tokens: usize,
        default_enable_thinking: bool,
        instances: usize,
    ) -> Self {
        let instances = instances.max(1);
        #[cfg(feature = "gpu-cuda")]
        let model = {
            let mut model = model;
            if instances > 1 {
                // Separate requests cannot race the available-memory check.
                model.disable_packed_mtp_for_concurrency();
            }
            model
        };
        let chat_format = model.chat_format();
        let reasoning_tokens = chat_format.and_then(|format| format.reasoning_tokens(&tokenizer));
        let mut eos_token_ids = model.eos_token_ids().to_vec();
        if eos_token_ids.is_empty() {
            eos_token_ids.extend_from_slice(tokenizer.eos_ids());
        }
        eos_token_ids.extend_from_slice(tokenizer.extra_eos_ids());
        eos_token_ids.sort_unstable();
        eos_token_ids.dedup();
        let mut models = Vec::with_capacity(instances);
        models.push(Mutex::new(model));
        for _ in 1..instances {
            let spawned = models[0].lock().unwrap_or_else(|e| e.into_inner()).spawn();
            models.push(Mutex::new(spawned));
        }
        Engine {
            prefill_batch_size: std::num::NonZeroUsize::new(DEFAULT_PREFILL_BATCH_SIZE).unwrap(),
            models,
            decode_batch: None,
            external_draft: None,
            kv_replay: None,
            #[cfg(test)]
            kv_evictions: AtomicUsize::new(0),
            #[cfg(test)]
            kv_ram_restores: AtomicUsize::new(0),
            available: Mutex::new((0..instances).collect()),
            ready: Condvar::new(),
            tokenizer,
            eos_token_ids,
            chat_format,
            #[cfg(feature = "hf-chat-template")]
            checkpoint_template: None,
            reasoning_tokens,
            model_name,
            default_max_tokens,
            default_enable_thinking,
            detect_loops: false,
            admission: Admission {
                active: AtomicUsize::new(0),
                limit: MAX_QUEUED_REQUESTS,
            },
            prompt_lookup_tokens: 0,
        }
    }

    /// Enable G4a prompt-lookup speculation. Zero leaves the existing MTP
    /// drafting path unchanged. The engine caps proposals at this budget and
    /// the decoder's existing verification limit.
    pub fn set_prompt_lookup_tokens(&mut self, tokens: usize) {
        self.prompt_lookup_tokens = tokens;
    }

    pub(crate) fn enable_loop_detection(&mut self) {
        self.detect_loops = true;
    }

    pub(crate) fn set_prefill_batch_size(&mut self, size: std::num::NonZeroUsize) {
        self.prefill_batch_size = size;
    }

    pub(crate) fn enable_kv_replay(
        &mut self,
        quantum: std::num::NonZeroUsize,
    ) -> Result<(), &'static str> {
        if self.external_draft.is_some() {
            return Err("KV replay is incompatible with external drafting");
        }
        for model in &mut self.models {
            if !model
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .enable_kv_replay()
            {
                return Err("--kv-evict-quantum requires --kv-cache-pages and a CUDA decoder");
            }
        }
        self.kv_replay = Some(KvReplay {
            residency: crate::kv_replay::Residency::default(),
            quantum,
            ram: None,
            disk: None,
        });
        self.decode_batch = None;
        self.admission.limit = MAX_REPLAY_REQUESTS;
        Ok(())
    }

    pub(crate) fn set_kv_offload_ram(&mut self, bytes: usize) {
        let replay = self
            .kv_replay
            .as_mut()
            .expect("RAM offload requires replay eviction");
        replay.ram = Some(std::sync::Arc::new(crate::kv_ram::Budget::new(bytes)));
    }

    pub(crate) fn set_kv_offload_disk(
        &mut self,
        root: &std::path::Path,
        budget: u64,
        fingerprint: Vec<u8>,
    ) -> Result<(), String> {
        let replay = self
            .kv_replay
            .as_mut()
            .ok_or("KV SSD requires replay eviction")?;
        let store = crate::kv_disk::Store::open(root, budget)
            .map_err(|e| format!("KV SSD {}: {e}", root.display()))?;
        replay.disk = Some(KvDisk {
            store: Mutex::new(store),
            fingerprint,
        });
        Ok(())
    }

    pub(crate) fn enable_external_draft(
        &mut self,
        draft: Model,
        limit: usize,
    ) -> Result<(), String> {
        if self.models.len() != 1
            || self.decode_batch.is_some()
            || self.kv_replay.is_some()
            || !(1..=3).contains(&limit)
        {
            return Err("external drafting requires one instance, no batching or replay, and 1..=3 proposals".into());
        }
        self.models[0]
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .configure_external_draft(limit);
        self.external_draft = Some((Mutex::new(draft), limit));
        Ok(())
    }

    pub(crate) fn enable_decode_batching(&mut self, max_batch_size: usize) -> bool {
        if self.kv_replay.is_some() || self.external_draft.is_some() {
            return false;
        }
        let width = self.models.len().min(max_batch_size);
        let model = &**self.models[0].get_mut().unwrap_or_else(|e| e.into_inner());
        if width < 2 || !crate::model::supports_decode_batch(model) {
            return false;
        }
        // CPU sampling and logprobs scan the vocabulary on the request
        // thread. Give it time to rejoin a waiting lane after a forward.
        let wait = Duration::from_millis(10);
        #[cfg(feature = "gpu")]
        let wait = if model.samples_on_device() {
            Duration::from_millis(2)
        } else {
            wait
        };
        self.decode_batch = Some(DecodeBatcher::new(width, wait));
        true
    }

    /// Wait for a free model instance and hold it until the lease drops.
    fn acquire_model(&self) -> ModelLease<'_> {
        let idx = {
            let mut available = self.available.lock().unwrap_or_else(|e| e.into_inner());
            while available.is_empty() {
                available = self
                    .ready
                    .wait(available)
                    .unwrap_or_else(|e| e.into_inner());
            }
            available.pop().unwrap()
        };
        let guard = self.models[idx].lock().unwrap_or_else(|e| e.into_inner());
        ModelLease {
            engine: self,
            guard: Some(guard),
            idx,
            leased: true,
            turn: None,
        }
    }

    fn acquire_request_model(&self, deadline: Option<Instant>) -> Result<ModelLease<'_>, String> {
        let turn = match &self.kv_replay {
            Some(replay) => Some(
                replay
                    .residency
                    .acquire(deadline)
                    .ok_or("deadline exceeded waiting for paged KV residency")?,
            ),
            None => None,
        };
        let mut model = self.acquire_model();
        model.turn = turn;
        Ok(model)
    }

    /// Try to reserve one of the bounded request slots. `None` means the
    /// server is saturated and the caller should answer 429.
    pub fn try_admit(&self) -> Option<AdmissionGuard<'_>> {
        self.admission
            .try_acquire()
            .then(|| AdmissionGuard(&self.admission))
    }

    /// Run the prompt forward pass once and capture the state needed to
    /// decode any number of choices from that same prefix.
    pub fn prepare_prefill(
        &self,
        prompt_ids: &[u32],
        deadline: Option<Instant>,
    ) -> Result<PrefillState, String> {
        let mut model = self.acquire_request_model(deadline)?;
        let (logits, _) = self.prefill(&mut **model, prompt_ids, deadline)?;
        Ok(PrefillState {
            model: model.snapshot(),
            logits,
            prompt_tokens: prompt_ids.len(),
        })
    }

    fn prefill(
        &self,
        model: &mut dyn Decoder,
        prompt_ids: &[u32],
        deadline: Option<Instant>,
    ) -> Result<(Vec<f32>, f64), String> {
        if prompt_ids.is_empty() {
            return Err("empty prompt: no tokens to generate from".into());
        }
        model.reset();
        if let Some(disk) = self.kv_replay.as_ref().and_then(|r| r.disk.as_ref()) {
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Err("deadline exceeded during prefill".into());
            }
            let debug = std::env::var_os("EXLLAMA_DEBUG").is_some();
            let start = Instant::now();
            let key = disk.key(prompt_ids, &[]);
            if disk.restore(model, &key, debug) {
                eprintln!(
                    "[kv-ssd] restored text prefill ({} tokens)",
                    prompt_ids.len()
                );
                // CUDA sampling reads the restored logits on device.
                return Ok((Vec::new(), start.elapsed().as_secs_f64().max(1e-6)));
            }
            // An incompatible image may have reserved or written device rows.
            model.reset();
            let (logits, _) = self.prefill_chunks(model, prompt_ids, deadline, true)?;
            if !deadline.is_some_and(|d| Instant::now() >= d) && disk.save(model, &key, debug) {
                eprintln!("[kv-ssd] saved text prefill ({} tokens)", prompt_ids.len());
            }
            return Ok((logits, start.elapsed().as_secs_f64().max(1e-6)));
        }
        self.prefill_chunks(model, prompt_ids, deadline, true)
    }

    /// Prompt forward without the leading reset. Callers must reset first;
    /// the multimodal path installs its visual prompt between the reset and
    /// this call, and `Decoder::reset` clears it.
    fn prefill_chunks(
        &self,
        model: &mut dyn Decoder,
        prompt_ids: &[u32],
        deadline: Option<Instant>,
        report_progress: bool,
    ) -> Result<(Vec<f32>, f64), String> {
        if prompt_ids.is_empty() {
            return Err("empty prompt: no tokens to generate from".into());
        }
        let batch_size = self.prefill_batch_size.get();
        let prompt_start = std::time::Instant::now();
        let mut logits = Vec::new();
        let mut processed = 0usize;
        let total_chunks = prompt_ids.len().div_ceil(batch_size);
        for (ci, chunk) in prompt_ids.chunks(batch_size).enumerate() {
            // The decode-loop deadline starts at the request, not after the
            // prompt pass: a huge prompt must not hold the model indefinitely.
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Err("deadline exceeded during prefill".into());
            }
            let is_last = ci + 1 == total_chunks;
            logits = model.advance(chunk, is_last)?;
            if is_last {
                model.synchronize()?;
            }
            processed += chunk.len();
            let secs = prompt_start.elapsed().as_secs_f64().max(1e-6);
            if report_progress {
                eprintln!(
                    "[prompt] {}/{} tokens  ({:.1} tok/s)",
                    processed,
                    prompt_ids.len(),
                    processed as f64 / secs
                );
            }
        }
        Ok((logits, prompt_start.elapsed().as_secs_f64().max(1e-6)))
    }

    fn replay_prefix(
        &self,
        model: &mut dyn Decoder,
        prompt_ids: &[u32],
        prefill: Option<&PrefillState>,
        committed: &[u32],
        deadline: Instant,
    ) -> Result<Vec<f32>, String> {
        // Use the same chunking and singleton forwards as the original turn.
        // Restore an existing prefill snapshot for n>1/vision, never take a
        // new KV snapshot when parking and never resample emitted tokens.
        if let Some(ps) = prefill {
            model.restore(&ps.model)?;
        } else {
            model.reset();
            self.prefill_chunks(model, prompt_ids, Some(deadline), false)?;
        }
        let mut logits = Vec::new();
        for (i, &id) in committed.iter().enumerate() {
            if Instant::now() >= deadline {
                return Err("deadline exceeded during paged KV replay".into());
            }
            logits = model.advance(&[id], i + 1 == committed.len())?;
        }
        Ok(logits)
    }

    /// Shared generation core. `prompt_ids` is the already-tokenized prompt.
    /// With no reasoning delimiters all decoded text is treated as content.
    /// `on_token` receives (chunk, is_reasoning) and returns false when the
    /// client has gone away, which aborts generation promptly.
    #[cfg(test)]
    fn generate<F>(
        &self,
        prompt_ids: Vec<u32>,
        params: &Params,
        split_reasoning: bool,
        start_in_reasoning: bool,
        on_token: F,
    ) -> Result<GenResult, String>
    where
        F: FnMut(&str, bool) -> bool,
    {
        self.generate_inner(
            &prompt_ids,
            params,
            if split_reasoning {
                self.reasoning_tokens
            } else {
                None
            },
            start_in_reasoning,
            None,
            on_token,
            |_| {},
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_inner<F, G>(
        &self,
        prompt_ids: &[u32],
        params: &Params,
        delimiters: Option<ReasoningTokens>,
        start_in_reasoning: bool,
        prefill: Option<&PrefillState>,
        mut on_token: F,
        mut on_logprob: G,
    ) -> Result<GenResult, String>
    where
        F: FnMut(&str, bool) -> bool,
        G: FnMut(&TokenLogprob),
    {
        let requested_tokens = if params.max_tokens == 0 {
            self.default_max_tokens
        } else {
            params.max_tokens
        };
        // One deadline for the whole request. It must be created *before*
        // prefill: for `n == 1` the prompt pass runs inline below, and a slow
        // prompt must not hold the model mutex indefinitely.
        let deadline = params
            .deadline
            .unwrap_or_else(|| Instant::now() + Duration::from_secs(MAX_GENERATION_SECONDS));

        let mut model = self.acquire_request_model(Some(deadline))?;
        #[cfg(feature = "gpu")]
        let device_sampling = model.samples_on_device();
        #[cfg(not(feature = "gpu"))]
        let device_sampling = false;
        // A supplied PrefillState lets `n > 1` choices share one prompt pass:
        // restore the post-prefill KV/DeltaNet state and the final logits.
        // Track prefill and decode time separately so callers (and benchmarks)
        // can report a meaningful decode rate instead of dividing completion
        // tokens by the total request time, which includes the prompt pass.
        let (prompt_tokens, prefill_secs, mut logits) = match prefill {
            Some(ps) => {
                model.restore(&ps.model)?;
                (ps.prompt_tokens, 0.0, ps.logits.clone())
            }
            None => {
                let (logits, seconds) = self.prefill(&mut **model, prompt_ids, Some(deadline))?;
                (prompt_ids.len(), seconds, logits)
            }
        };
        // Clamp the generation budget to the room left in the KV cache.
        // Otherwise the final `forward(&[tok])` can cross context_size and
        // fail with a 500 after the client has already received many tokens.
        let available = model.context_size().saturating_sub(prompt_tokens);
        let max_tokens = requested_tokens.min(available);
        if max_tokens == 0 {
            eprintln!(
                "[done] 0 tokens (prompt fills context: {}/{}) finish_reason=length",
                prompt_tokens,
                model.context_size()
            );
            return Ok(GenResult {
                text: String::new(),
                reasoning_content: String::new(),
                prompt_tokens,
                completion_tokens: 0,
                finish_reason: "length".into(),
                loop_detected: false,
                logprobs: Vec::new(),
                prefill_seconds: prefill_secs,
                decode_seconds: 0.0,
            });
        }

        let mut rng = Rng::new(params.seed.unwrap_or_else(default_seed));
        let mut completion: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut logprobs: Vec<TokenLogprob> = Vec::new();
        let mut router = OutputRouter::new(delimiters, start_in_reasoning, params.stop.clone());
        let mut decoder = self.tokenizer.stream();
        let mut output_stopped = false;
        let mut finish = String::from("length");
        let detect_loops = self.detect_loops || params.detect_loops;
        let mut loop_detected = false;
        // Grammar-constrained decoding (G2): one matcher per choice, compiled
        // against this server's tokenizer. MTP speculation stays off while a
        // constraint is active — draft tokens bypass the target sampler, so
        // they could never be grammar-checked before verification.
        #[cfg(feature = "grammar")]
        let mut constraint = params.constraint.clone();
        #[cfg(feature = "grammar")]
        let constrained = constraint.is_some();
        #[cfg(feature = "grammar")]
        if constrained {
            if let Some(c) = constraint.as_mut() {
                let mut eos = self.eos_token_ids.clone();
                eos.extend_from_slice(self.tokenizer.eos_ids());
                eos.extend_from_slice(self.tokenizer.extra_eos_ids());
                c.start(&self.tokenizer, &eos)?;
            }
        }
        // Without the grammar feature the constraint paths compile out and
        // `constrained` stays false. The GPU sampling block reads it; the
        // non-GPU block does not (its grammar branch is cfg-gated).
        #[cfg(not(feature = "grammar"))]
        let constrained = false;
        // MTP draft queue: only target samples are emitted. The usual sampler
        // consumes one random draw per token, even with batched target logits.
        let mut draft = std::collections::VecDeque::new();
        let mut proposed_count = 0usize;
        let mut accepted_count = 0usize;
        let mut verification_batches = 0usize;
        let mut drafter_guard = self
            .external_draft
            .as_ref()
            .filter(|_| !constrained)
            .map(|(model, _)| model.lock().unwrap_or_else(|e| e.into_inner()));
        let mut drafter = drafter_guard
            .as_mut()
            .map(|model| crate::external_draft::Draft::new(&mut ***model));
        let mut draft_prefix = if drafter.is_some() {
            prompt_ids.to_vec()
        } else {
            Vec::new()
        };
        let mut prompt_lookup = PromptLookupSpeculator::new(self.prompt_lookup_tokens);
        if self.prompt_lookup_tokens != 0 && !constrained {
            prompt_lookup.seed(prompt_ids);
        }
        #[cfg(feature = "grammar")]
        let mut adaptive_mtp = if constrained {
            None
        } else {
            model.adaptive_mtp_limit().map(AdaptiveMtp::new)
        };
        #[cfg(not(feature = "grammar"))]
        let mut adaptive_mtp = model.adaptive_mtp_limit().map(AdaptiveMtp::new);

        #[cfg(feature = "gpu")]
        let device_spec = SampleSpec {
            temperature: params.temperature,
            top_p: params.top_p,
            top_k: params.top_k,
            repetition_penalty: params.repetition_penalty,
            presence_penalty: params.presence_penalty,
            frequency_penalty: params.frequency_penalty,
            logit_bias: params.logit_bias.clone(),
            top_n: if params.logprobs {
                params.top_logprobs
            } else {
                0
            },
        };
        let confidence_mode = std::env::var("EXLLAMA_MTP_CONFIDENCE");
        #[cfg(feature = "gpu")]
        let confidence_gate = confidence_mode.as_deref() == Ok("1");
        let mut calibrator = (confidence_mode.as_deref() == Ok("2")
            && self.prompt_lookup_tokens == 0
            && !constrained)
            .then(crate::draft_confidence::Calibrator::default);
        let mut draft_scores = std::collections::VecDeque::new();
        let debug = std::env::var("EXLLAMA_DEBUG").is_ok();
        const DECODE_BATCH: usize = 16;
        model.begin_mtp_profile();
        let decode_start = std::time::Instant::now();
        for (step, _) in (0..max_tokens).enumerate() {
            if Instant::now() >= deadline {
                finish = "length".into();
                break;
            }
            if self.kv_replay.as_ref().is_some_and(|replay| {
                step != 0
                    && step.is_multiple_of(replay.quantum.get())
                    && replay.residency.has_waiters()
            }) {
                if debug {
                    eprintln!("[kv-replay] evicting after {step} generated tokens");
                }
                #[cfg(test)]
                self.kv_evictions.fetch_add(1, Ordering::Relaxed);
                let mut offload_time = Duration::ZERO;
                let parked = self
                    .kv_replay
                    .as_ref()
                    .and_then(|r| r.ram.as_ref())
                    .and_then(|budget| {
                        let started = Instant::now();
                        let image = match model.offload_to_ram(budget) {
                            Ok(image) => image,
                            Err(error) => {
                                if debug {
                                    eprintln!("[kv-ram] park failed: {error}");
                                }
                                None
                            }
                        };
                        offload_time = started.elapsed();
                        image
                    });
                let disk = self.kv_replay.as_ref().and_then(|r| r.disk.as_ref());
                // Prefill snapshots may include image embeddings that token
                // IDs cannot identify. Disk parking is text-only for now.
                let spilled = if parked.is_none() && prefill.is_none() {
                    disk.and_then(|tier| {
                        let key = tier.key(prompt_ids, &completion);
                        tier.save(&**model, &key, debug).then_some((tier, key))
                    })
                } else {
                    None
                };
                if !model.handoff(deadline) {
                    finish = "length".into();
                    break;
                }
                let started = Instant::now();
                let rebuilt = if let Some(image) = parked {
                    // The pinned tier is CUDA-only; device logits are included.
                    model.restore_from_ram(&image)?;
                    #[cfg(test)]
                    self.kv_ram_restores.fetch_add(1, Ordering::Relaxed);
                    if debug {
                        eprintln!(
                            "[kv-ram] restored prefix: copy-out {:.3}ms, restore {:.3}ms",
                            offload_time.as_secs_f64() * 1000.0,
                            started.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                    Ok(Vec::new())
                } else if spilled.is_some_and(|(tier, key)| tier.restore(&mut **model, &key, debug))
                {
                    if debug {
                        eprintln!(
                            "[kv-ssd] restored parked text prefix in {:.3}ms",
                            started.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                    Ok(Vec::new())
                } else {
                    let result = self.replay_prefix(
                        &mut **model,
                        prompt_ids,
                        prefill,
                        &completion,
                        deadline,
                    );
                    if debug && result.is_ok() {
                        eprintln!(
                            "[kv-replay] rebuilt prefix in {:.3}ms",
                            started.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                    result
                };
                match rebuilt {
                    Ok(rebuilt) => logits = rebuilt,
                    Err(_) if Instant::now() >= deadline => {
                        finish = "length".into();
                        break;
                    }
                    Err(error) => return Err(error),
                }
            }
            if debug && step < 5 && !device_sampling {
                let mut stats = logits.iter().fold(
                    (f32::INFINITY, f32::NEG_INFINITY, 0usize, 0usize),
                    |(mn, mx, nan, inf), &v| {
                        (
                            mn.min(v),
                            mx.max(v),
                            nan + v.is_nan() as usize,
                            inf + v.is_infinite() as usize,
                        )
                    },
                );
                stats.0 = logits.iter().cloned().fold(f32::INFINITY, f32::min);
                eprintln!(
                    "[dbg] step {} logits min={} max={} nan={} inf={}",
                    step, stats.0, stats.1, stats.2, stats.3
                );
                let mut top: Vec<(usize, f32)> =
                    logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
                top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                for (id, v) in top.iter().take(6) {
                    eprintln!(
                        "[dbg]   tok {} logit {} text={:?}",
                        id,
                        v,
                        self.tokenizer.decode(&[*id as u32], false)
                    );
                }
            }
            // On the device path the logits never leave the GPU: sample there
            // and receive only the token id (plus compact logprob info).
            // With a grammar constraint active the device sampler is not used
            // (masks live on the host); the logits are copied back instead.
            #[cfg(feature = "gpu")]
            let (tok, lp_info) = {
                if device_sampling && !constrained {
                    let sampled =
                        model.sample_device(&device_spec, &completion, rng.next_f64() as f32)?;
                    let info = params.logprobs.then(|| TokenLogprob {
                        token: self.tokenizer.decode(&[sampled.token], false),
                        token_id: sampled.token,
                        logprob: sampled.logprob,
                        top: sampled
                            .top
                            .into_iter()
                            .map(|(id, lp)| Logprob {
                                token: self.tokenizer.decode(&[id], false),
                                token_id: id,
                                logprob: lp,
                            })
                            .collect(),
                    });
                    (sampled.token, info)
                } else if constrained {
                    #[cfg(feature = "grammar")]
                    let (t, lp) = sample_constrained(
                        if device_sampling {
                            logits = model.read_device_logits()?;
                            &logits
                        } else {
                            &logits
                        },
                        params,
                        &mut rng,
                        &completion,
                        constraint.as_mut().unwrap().sampler().unwrap(),
                        &self.tokenizer,
                    )?;
                    #[cfg(not(feature = "grammar"))]
                    let (t, lp) = (0, None);
                    (t, lp)
                } else {
                    let tok = sample(&logits, params, &mut rng, &completion);
                    (
                        tok,
                        params.logprobs.then(|| {
                            logprob_info(
                                &logits,
                                params,
                                &completion,
                                tok,
                                params.top_logprobs,
                                &self.tokenizer,
                            )
                        }),
                    )
                }
            };
            #[cfg(not(feature = "gpu"))]
            let (tok, lp_info) = {
                #[cfg(feature = "grammar")]
                if constrained {
                    let (t, lp) = sample_constrained(
                        &logits,
                        params,
                        &mut rng,
                        &completion,
                        constraint.as_mut().unwrap().sampler().unwrap(),
                        &self.tokenizer,
                    )?;
                    (t, lp)
                } else {
                    let tok = sample(&logits, params, &mut rng, &completion);
                    (
                        tok,
                        params.logprobs.then(|| {
                            logprob_info(
                                &logits,
                                params,
                                &completion,
                                tok,
                                params.top_logprobs,
                                &self.tokenizer,
                            )
                        }),
                    )
                }
                #[cfg(not(feature = "grammar"))]
                {
                    let tok = sample(&logits, params, &mut rng, &completion);
                    (
                        tok,
                        params.logprobs.then(|| {
                            logprob_info(
                                &logits,
                                params,
                                &completion,
                                tok,
                                params.top_logprobs,
                                &self.tokenizer,
                            )
                        }),
                    )
                }
            };
            if self.eos_token_ids.contains(&tok) || params.stop_tokens.contains(&tok) {
                finish = "stop".into();
                break;
            }

            // Accept only matching proposals. On rejection the device runner
            // restores the accepted prefix before a new draft or eager forward.
            let proposal = draft.pop_front();
            let matched_draft = proposal == Some(tok);
            if proposal.is_some() {
                if let (Some(cal), Some(score)) = (&mut calibrator, draft_scores.pop_front()) {
                    cal.label(score, matched_draft);
                }
                if !matched_draft {
                    draft_scores.clear();
                }
                if let Some(policy) = &mut adaptive_mtp {
                    policy.observe(matched_draft);
                }
            }
            if matched_draft {
                accepted_count += 1;
            } else {
                draft.clear();
            }
            if self.prompt_lookup_tokens != 0 && !constrained {
                prompt_lookup.push(tok);
            }
            if drafter.is_some() {
                draft_prefix.push(tok);
            }

            // Reasoning delimiters toggle the output stream but are never
            // emitted. They must still be fed through the model: skipping
            // forward() would desync the KV cache / recurrent state / position
            // from the token sequence the model itself generated.
            if router.is_delimiter(tok) {
                logits = model.decode(tok, deadline)?;
                if router.push(&decoder.flush()?, &mut on_token)
                    || router.toggle(tok, &mut on_token)
                {
                    output_stopped = true;
                    finish = "stop".into();
                    break;
                }
                continue;
            }
            completion.push(tok);
            if detect_loops && !loop_detected {
                loop_detected = crate::loop_detect::check(&completion, false);
            }
            if let Some(info) = lp_info {
                logprobs.push(info);
            }

            // Decode bytes are assembled into complete UTF-8 characters, then
            // routed through the stop-string tail buffer before streaming.
            let stopped = router.push(&decoder.push(tok)?, &mut on_token);
            // Emit the logprob delta *after* this token's content delta. The
            // old order put logprobs before content, which is not how OpenAI
            // chunks a token's output position.
            if params.logprobs {
                if let Some(info) = logprobs.last() {
                    on_logprob(info);
                }
            }
            if stopped {
                output_stopped = true;
                finish = "stop".into();
                break;
            }
            // Grammar-constrained decoding (G2): commit the sampled token
            // and finish when the grammar reports completion. The token is
            // already emitted above; the stop here only ends the loop.
            #[cfg(feature = "grammar")]
            if constrained {
                // The tool-call state machine watches the committed bytes for
                // protocol markers; the grammar sampler ignores them.
                let text = self.tokenizer.token_bytes(tok);
                let done = constraint
                    .as_mut()
                    .unwrap()
                    .sampler()
                    .unwrap()
                    .commit(tok, &text)?;
                if done {
                    output_stopped = true;
                    finish = "stop".into();
                    break;
                }
            }
            let mut verified = false;
            if !matched_draft && !constrained {
                let remaining = max_tokens - step - 1;
                let budget = adaptive_mtp
                    .as_mut()
                    .map_or(remaining, |policy| policy.budget(remaining));
                if budget != 0 {
                    draft = if let Some(drafter) = &mut drafter {
                        let (_, limit) = self.external_draft.as_ref().unwrap();
                        drafter.propose(
                            &draft_prefix,
                            budget.min(*limit),
                            self.prefill_batch_size.get(),
                            deadline,
                        )?
                    } else if self.prompt_lookup_tokens != 0 {
                        let mut proposals = prompt_lookup.propose();
                        proposals.truncate(budget);
                        proposals
                    } else {
                        if let Some(cal) = &mut calibrator {
                            cal.decay();
                            let mut reach = 1.0;
                            let mut keep = |score| {
                                draft_scores.push_back(score);
                                reach *= cal.estimate(score);
                                reach >= crate::draft_confidence::Calibrator::REACH_TARGET
                            };
                            model.draft_mtp(tok, budget, deadline, Some(&mut keep))?
                        } else {
                            model.draft_mtp(tok, budget, deadline, None)?
                        }
                    };
                    proposed_count += draft.len();
                    if let Some(policy) = &mut adaptive_mtp {
                        policy.start_round(draft.len());
                    }
                    // A one-proposal probe measures acceptance cheaply: use
                    // the eager target instead of launching a two-row batch.
                    if !draft.is_empty() && (adaptive_mtp.is_none() || draft.len() >= 2) {
                        verified = model.begin_mtp_verification(
                            tok,
                            &draft,
                            self.prompt_lookup_tokens != 0 || drafter.is_some(),
                        )?;
                        verification_batches += usize::from(verified);
                        #[cfg(feature = "gpu")]
                        if verified && confidence_gate {
                            if let Some(policy) = &mut adaptive_mtp {
                                policy.observe_confidence(&model.proposal_confidence()?);
                            }
                        }
                    }
                }
            }
            if !verified {
                logits = model.decode(tok, deadline)?;
            }

            // Report decode progress every DECODE_BATCH generated tokens.
            let generated = step + 1;
            if generated.is_multiple_of(DECODE_BATCH) {
                let secs = decode_start.elapsed().as_secs_f64().max(1e-6);
                eprintln!(
                    "[decode] {} tokens generated  ({:.2} tok/s)",
                    generated,
                    generated as f64 / secs
                );
            }
        }
        if model.leased {
            model.finish_mtp_verification()?;
        }
        if debug && proposed_count != 0 {
            let skipped = adaptive_mtp.as_ref().map_or(0, |policy| policy.skipped);
            eprintln!("[mtp] accepted {accepted_count}/{proposed_count} draft tokens, {verification_batches} target batches, {skipped} cooldown steps");
        }
        let decode_secs = decode_start.elapsed().as_secs_f64().max(1e-6);

        // Emit the withheld tail and any trailing decoder bytes.
        if !output_stopped && router.push(&decoder.flush()?, &mut on_token) {
            finish = "stop".into();
        }
        router.finish(&mut on_token);

        let result = GenResult {
            text: router.content,
            reasoning_content: router.reasoning,
            prompt_tokens,
            completion_tokens: completion.len(),
            finish_reason: finish,
            loop_detected: loop_detected
                || (detect_loops && crate::loop_detect::check(&completion, true)),
            logprobs,
            prefill_seconds: prefill_secs,
            decode_seconds: decode_secs,
        };
        eprintln!(
            "[done] {} tokens in {:.2}s  ({:.2} tok/s)  finish_reason={}  (prefill {:.2}s, decode {:.2}s)",
            result.completion_tokens,
            result.decode_seconds,
            result.completion_tokens as f64 / result.decode_seconds,
            result.finish_reason,
            result.prefill_seconds,
            result.decode_seconds
        );

        Ok(result)
    }

    #[cfg(test)]
    pub fn run_chat<F>(
        &self,
        messages: &[Message],
        params: &Params,
        on_token: F,
    ) -> Result<GenResult, String>
    where
        F: FnMut(&str, bool) -> bool,
    {
        self.run_chat_inner(messages, params, on_token, |_| {})
    }

    #[cfg(test)]
    pub fn run_chat_inner<F, G>(
        &self,
        messages: &[Message],
        params: &Params,
        on_token: F,
        on_logprob: G,
    ) -> Result<GenResult, String>
    where
        F: FnMut(&str, bool) -> bool,
        G: FnMut(&TokenLogprob),
    {
        self.run_chat_inner_with_prefill(messages, params, None, on_token, on_logprob)
    }

    #[cfg(test)]
    fn prepare_chat_prefill(
        &self,
        messages: &[Message],
        params: &Params,
    ) -> Result<PrefillState, String> {
        let prompt = self.prepare_chat_prompt(messages, params)?;
        self.prepare_prefill(&prompt.ids, params.deadline)
    }

    #[cfg(feature = "hf-chat-template")]
    pub(crate) fn with_chat_template(
        mut self,
        template: crate::chat_template::CheckpointTemplate,
    ) -> Self {
        self.checkpoint_template = Some(template);
        self
    }

    pub(crate) fn supports_chat(&self) -> bool {
        #[cfg(feature = "hf-chat-template")]
        if self.checkpoint_template.is_some() {
            return true;
        }
        self.chat_format.is_some()
    }

    pub(crate) fn supports_tools(&self) -> bool {
        // A prompt template does not implement a generated tool-call protocol.
        matches!(self.chat_format, Some(ChatFormat::Qwen35))
    }

    pub(crate) fn prepare_chat_prompt(
        &self,
        messages: &[Message],
        params: &Params,
    ) -> Result<PreparedChat, String> {
        let prompt = self.render_chat_prompt(messages, params)?;
        #[cfg(feature = "hf-chat-template")]
        if self.checkpoint_template.is_some() {
            // The checkpoint template, not enable_thinking alone, decides
            // whether the generation prefix opened a reasoning segment.
            return Ok(PreparedChat {
                start_in_reasoning: self.reasoning_tokens.is_some()
                    && prompt.trim_end().ends_with("<think>"),
                ids: self.tokenizer.encode(&prompt)?,
            });
        }
        Ok(PreparedChat {
            ids: self.tokenizer.encode(&prompt)?,
            start_in_reasoning: params.enable_thinking,
        })
    }

    /// Render the chat prompt text without tokenizing it. Multimodal
    /// requests split it on the image marker before encoding each section.
    pub(crate) fn render_chat_prompt(
        &self,
        messages: &[Message],
        params: &Params,
    ) -> Result<String, String> {
        if !self.supports_tools()
            && (params.tools.is_some()
                || messages.iter().any(|m| {
                    m.role == "tool" || m.tool_calls.as_ref().is_some_and(|calls| !calls.is_empty())
                }))
        {
            return Err("model does not support tool calls".into());
        }
        let messages = apply_response_format_chat(messages, params.response_format);
        #[cfg(feature = "hf-chat-template")]
        if let Some(template) = &self.checkpoint_template {
            return template.render(messages, params.tools.as_ref(), params.enable_thinking);
        }
        let format = self
            .chat_format
            .ok_or("model does not support chat completions")?;
        Ok(format.render(messages, params.tools.as_ref(), params.enable_thinking))
    }

    /// Prefill a multimodal prompt: encode each text section around the image
    /// markers, run the vision tower per image, and capture the state.
    pub(crate) fn prepare_image_chat_prefill(
        &self,
        messages: &[Message],
        images: &[String],
        params: &Params,
    ) -> Result<PrefillState, String> {
        let prompt = self.render_chat_prompt(messages, params)?;
        let marker = crate::vision::IMAGE_MARKER;
        let mut sections = Vec::new();
        for section in prompt.split(marker) {
            sections.push(self.tokenizer.encode(section)?);
        }
        if sections.len() != images.len() + 1 {
            return Err("image markers in the prompt do not match the image inputs".into());
        }
        let markers = self.tokenizer.encode(marker)?;
        let mut model = self.acquire_request_model(params.deadline)?;
        model.reset();
        let ids = model.prepare_visual_prompt(sections, images, &markers, params.deadline)?;
        // Not `prefill`: its reset would clear the visual prompt.
        let (logits, _) = self.prefill_chunks(&mut **model, &ids, params.deadline, true)?;
        Ok(PrefillState {
            model: model.snapshot(),
            logits,
            prompt_tokens: ids.len(),
        })
    }

    #[cfg(test)]
    fn run_chat_inner_with_prefill<F, G>(
        &self,
        messages: &[Message],
        params: &Params,
        prefill: Option<&PrefillState>,
        on_token: F,
        on_logprob: G,
    ) -> Result<GenResult, String>
    where
        F: FnMut(&str, bool) -> bool,
        G: FnMut(&TokenLogprob),
    {
        let prompt = self.prepare_chat_prompt(messages, params)?;
        self.run_prepared_chat(&prompt, params, prefill, on_token, on_logprob)
    }

    pub(crate) fn run_prepared_chat<F, G>(
        &self,
        prompt: &PreparedChat,
        params: &Params,
        prefill: Option<&PrefillState>,
        on_token: F,
        on_logprob: G,
    ) -> Result<GenResult, String>
    where
        F: FnMut(&str, bool) -> bool,
        G: FnMut(&TokenLogprob),
    {
        self.generate_inner(
            &prompt.ids,
            params,
            self.reasoning_tokens,
            prompt.start_in_reasoning,
            prefill,
            on_token,
            on_logprob,
        )
    }

    /// Prefill once for a completions request so several choices can share it.
    pub fn prepare_completion_prefill(
        &self,
        prompt: &str,
        params: &Params,
    ) -> Result<PrefillState, String> {
        let prompt = apply_response_format_text(prompt, params.response_format);
        let ids = self.tokenizer.encode(&prompt)?;
        self.prepare_prefill(&ids, params.deadline)
    }

    pub fn run_completion_inner_with_prefill<F, G>(
        &self,
        prompt: &str,
        params: &Params,
        prefill: Option<&PrefillState>,
        on_token: F,
        on_logprob: G,
    ) -> Result<GenResult, String>
    where
        F: FnMut(&str, bool) -> bool,
        G: FnMut(&TokenLogprob),
    {
        let prompt = apply_response_format_text(prompt, params.response_format);
        let prompt_ids = self.tokenizer.encode(&prompt)?;
        self.generate_inner(
            &prompt_ids,
            params,
            None,
            false,
            prefill,
            on_token,
            on_logprob,
        )
    }
}

/// Repetition penalty + temperature + top-k + top-p sampling.
/// `history` is the tokens generated so far; each distinct token in it gets
/// its logit divided by `repetition_penalty` (positive) or multiplied (negative),
/// which breaks greedy repetition loops when the penalty is > 1.
pub(crate) fn prepare_logits<'a>(
    logits: &'a [f32],
    params: &Params,
    history: &[u32],
    buf: &'a mut Vec<f32>,
) -> &'a [f32] {
    let rep = params.repetition_penalty;
    let need_copy = (rep > 0.0 && rep != 1.0)
        || params.presence_penalty != 0.0
        || params.frequency_penalty != 0.0
        || !params.logit_bias.is_empty();
    // Only copy the logits when some logit adjustment actually applies.
    if !need_copy {
        return logits;
    }
    buf.clear();
    buf.extend_from_slice(logits);
    {
        let penalized = &mut buf[..];
        let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for &t in history {
            let i = t as usize;
            if i < penalized.len() && rep > 0.0 && rep != 1.0 && seen.insert(t) {
                if penalized[i] > 0.0 {
                    penalized[i] /= rep;
                } else {
                    penalized[i] *= rep;
                }
            }
        }
        if params.presence_penalty != 0.0 || params.frequency_penalty != 0.0 {
            let mut counts: HashMap<u32, usize> = HashMap::new();
            for &t in history {
                *counts.entry(t).or_insert(0) += 1;
            }
            for (&t, &count) in &counts {
                let i = t as usize;
                if i < penalized.len() {
                    penalized[i] -= params.presence_penalty;
                    penalized[i] -= params.frequency_penalty * count as f32;
                }
            }
        }
        for &(id, bias) in &params.logit_bias {
            let i = id as usize;
            if i < penalized.len() {
                penalized[i] += bias;
            }
        }
    }
    buf
}

/// Sample after applying logit processors (penalties and bias), sharing that
/// work with `logprob_info` so reported probabilities match the distribution
/// the token was drawn from.
pub(crate) fn sample(logits: &[f32], params: &Params, rng: &mut Rng, history: &[u32]) -> u32 {
    let mut buf = Vec::new();
    let logits = prepare_logits(logits, params, history, &mut buf);

    let temp = params.temperature;
    if temp <= 0.0 {
        return argmax(logits);
    }

    // One uniform per stochastic token: the fast path and the candidate path
    // each consumed exactly one draw before, so seed sequences are unchanged.
    let u = rng.next_f64();
    sample_adjusted(logits, temp, params.top_k, params.top_p as f64, u)
}

/// Grammar-constrained sampling step (G2). Applies penalties/logit bias, then
/// the grammar mask, then the ordinary temperature/top-k/top-p selection and
/// the same logprob measurement as the unconstrained path — so reported
/// probabilities come from the masked distribution the token was drawn from.
/// The committed token is *not* fed to the grammar here; the decode loop
/// calls [`ConstrainedSampler::commit`] after streaming, so a client
/// disconnect mid-token cannot desync the matcher from the emitted text.
#[cfg(feature = "grammar")]
pub(crate) fn sample_constrained(
    logits: &[f32],
    params: &Params,
    rng: &mut Rng,
    history: &[u32],
    sampler: &mut dyn crate::constrained::ConstrainedSampler,
    tokenizer: &Tokenizer,
) -> Result<(u32, Option<TokenLogprob>), String> {
    let mut buf = Vec::new();
    let logits = prepare_logits(logits, params, history, &mut buf);
    let allowed = sampler.allowed_tokens()?;
    // Copy into a scratch buffer: prepare_logits may return the input slice
    // unchanged, and masking must not corrupt the caller's logits (the next
    // decode step reuses them for logprobs of other choices... and for
    // determinism of the unconstrained path).
    let mut masked = vec![0.0f32; logits.len()];
    masked.copy_from_slice(logits);
    crate::constrained::apply_mask(&mut masked, &allowed)?;

    let temp = params.temperature;
    let tok = if temp <= 0.0 {
        argmax(&masked)
    } else {
        let u = rng.next_f64();
        sample_adjusted(&masked, temp, params.top_k, params.top_p as f64, u)
    };
    let info = params
        .logprobs
        .then(|| logprob_info_masked(&masked, history, tok, params.top_logprobs, tokenizer));
    Ok((tok, info))
}

/// Logprob measurement over an already-processed (penalized and masked)
/// distribution. Same convention as `logprob_info`: max-subtracted softmax
/// over the processed slice, bounded top-k alternatives, token text decoded
/// through the server tokenizer.
#[cfg(feature = "grammar")]
fn logprob_info_masked(
    p: &[f32],
    _history: &[u32],
    tok: u32,
    top_n: usize,
    tokenizer: &Tokenizer,
) -> TokenLogprob {
    let (max, sum) = if p.is_empty() {
        (0.0f64, 1.0f64)
    } else {
        let max = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let max = if max.is_finite() { max } else { 0.0 };
        let sum: f64 = p.iter().map(|&v| (v as f64 - max).exp()).sum();
        (max, sum)
    };
    let lp = |v: f32| (v as f64 - max - sum.ln()) as f32;

    let k = top_n.min(p.len());
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k);
    for (i, &v) in p.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if top.len() < k {
            top.push((i, v));
            if top.len() == k {
                top.sort_unstable_by(|a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                });
            }
        } else if k > 0 && v > top[k - 1].1 {
            top[k - 1] = (i, v);
            let mut j = k - 1;
            while j > 0 && top[j].1 > top[j - 1].1 {
                top.swap(j, j - 1);
                j -= 1;
            }
        }
    }
    let top = top
        .into_iter()
        .map(|(id, v)| Logprob {
            token: tokenizer.decode(&[id as u32], false),
            token_id: id as u32,
            logprob: lp(v),
        })
        .collect();

    let id = (tok as usize).min(p.len().saturating_sub(1));
    TokenLogprob {
        token: tokenizer.decode(&[tok], false),
        token_id: tok,
        logprob: p.get(id).map(|&v| lp(v)).unwrap_or(f32::NEG_INFINITY),
        top,
    }
}

/// Shared stochastic-sampling core over penalty-adjusted logits (temperature
/// not yet applied). The CPU sampler and the CUDA device sampler (after its
/// per-token host copy of the adjusted logits) both route here, so candidate
/// selection, tie order and nucleus semantics are identical by construction.
/// `u` is the uniform draw supplied by the caller.
pub(crate) fn sample_adjusted(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f64,
    u: f64,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if temperature <= 0.0 {
        return argmax(logits);
    }

    let n = logits.len();
    let top_k = if (1..n).contains(&top_k) { top_k } else { 0 };

    // Plain temperature sampling needs neither a sort nor an allocation.
    if top_k == 0 && top_p >= 1.0 {
        return sample_softmax(logits, temperature, u);
    }

    // One candidate list; top-k uses an O(n) partition followed by a sort of
    // only the retained candidates instead of sorting the whole vocabulary.
    // This is the "host heap over filtered logits" selection from G1.2: the
    // device sampler copies its adjusted logits once per token instead of
    // running two vocab-sized kernels per candidate.
    let mut scores: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, l / temperature))
        .collect();
    if top_k > 0 {
        scores.select_nth_unstable_by(top_k, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        scores.truncate(top_k);
    }
    scores.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    if scores.is_empty() {
        return 0;
    }
    sample_sorted(&scores, top_p, u)
}

/// Softmax + nucleus + inverse CDF over candidates already sorted by
/// descending score. `exp` is monotonic, so logit order equals probability
/// order; two passes over the candidates avoid a separate probability
/// vector.
fn sample_sorted(sorted: &[(usize, f32)], top_p: f64, u: f64) -> u32 {
    // Draw in f64: casting a near-1.0 f64 to f32 can round it up to exactly
    // 1.0, making `target == mass` and biasing the last candidate.
    let max = sorted[0].1;
    let sum: f64 = sorted.iter().map(|&(_, s)| (s - max).exp() as f64).sum();
    let mass = sum * top_p.clamp(0.0, 1.0);
    let target = u * mass;
    let mut cum = 0.0f64;
    for &(idx, s) in sorted {
        cum += (s - max).exp() as f64;
        if cum >= target {
            return idx as u32;
        }
    }
    sorted.last().map(|&(idx, _)| idx as u32).unwrap_or(0)
}

/// Deterministic finalization for a pre-filtered candidate set (the G1.3a
/// radix path): scale by temperature, sort by score descending and index
/// ascending — ties resolved lowest-index-first — truncate to top_k, then
/// softmax + nucleus + CDF. With distinct scores this selects exactly what
/// `sample_adjusted` would; the device radix path feeds it compacted
/// candidates instead of a vocab-sized copy. Callers must pass temperature
/// > 0 (the sampler gates greedy away from this path).
// Targeted allow: the device radix path (gpu-cuda builds) is the production
// caller; default/metal builds reach it only through tests.
#[allow(dead_code)]
pub(crate) fn sample_candidates(
    candidates: &[(u32, f32)],
    temperature: f32,
    top_k: usize,
    top_p: f64,
    u: f64,
) -> u32 {
    if candidates.is_empty() {
        return 0;
    }
    let mut scaled: Vec<(usize, f32)> = candidates
        .iter()
        .map(|&(i, l)| (i as usize, l / temperature))
        .collect();
    scaled.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    if top_k >= 1 && scaled.len() > top_k {
        scaled.truncate(top_k);
    }
    sample_sorted(&scaled, top_p, u)
}

// Reusable exponent scratch for the plain-temperature fast path: the
// vocabulary-sized `exp` pass runs once per token instead of twice. The
// stored f32 exps are exactly the values the two-pass version recomputed,
// so the f64 accumulation and the drawn token stay bit-identical.
// Measured 0.75–0.88× of the two-pass structure in an in-process A/B
// (sandbox CPU, vocab 248,320); the A/B asserted bit-identical draws.
thread_local! {
    static EXP_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Weighted sampling over every logit: one vocabulary-sized pass computes
/// the softmax exponentials into reusable scratch (and the f64 denominator),
/// one pass walks the CDF over the scratch.
fn sample_softmax(logits: &[f32], temp: f32, u: f64) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) / temp;
    EXP_SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        scratch.resize(logits.len(), 0.0);
        let mut sum = 0.0f64;
        for (i, &l) in logits.iter().enumerate() {
            let e = (l / temp - max).exp();
            scratch[i] = e;
            sum += e as f64;
        }
        let target = u * sum;
        let mut cum = 0.0f64;
        for (i, &e) in scratch.iter().enumerate() {
            cum += e as f64;
            if cum >= target {
                return i as u32;
            }
        }
        (scratch.len() - 1) as u32
    })
}

pub(crate) fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best as u32
}

/// Each choice gets a distinct RNG stream; with a supplied seed choice 0 keeps
/// that exact seed and later choices use increasing seeds. Greedy (temp 0)
/// requests still produce identical choices, as with OpenAI.
pub(crate) fn choice_seeds(params: &Params, n: usize) -> Vec<Option<u64>> {
    let base = params.seed.unwrap_or_else(default_seed);
    (0..n).map(|i| Some(base.wrapping_add(i as u64))).collect()
}

/// Log probability of `tok` plus the `top_n` most likely alternatives, taken
/// from the same processed logits used for sampling (before temperature/top-p).
pub(crate) fn logprob_info(
    logits: &[f32],
    params: &Params,
    history: &[u32],
    tok: u32,
    top_n: usize,
    tokz: &Tokenizer,
) -> TokenLogprob {
    let mut buf = Vec::new();
    let p = prepare_logits(logits, params, history, &mut buf);
    let (max, sum) = if p.is_empty() {
        (0.0f64, 1.0f64)
    } else {
        let max = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let max = if max.is_finite() { max } else { 0.0 };
        let sum: f64 = p.iter().map(|&v| (v as f64 - max).exp()).sum();
        (max, sum)
    };
    let lp = |v: f32| (v as f64 - max - sum.ln()) as f32;

    // Bounded top-k: collecting and sorting the whole vocabulary allocated a
    // ~4 MB Vec per token with logprobs enabled. Keep only `top_n` entries,
    // in descending score order, while scanning once.
    let k = top_n.min(p.len());
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k);
    for (i, &v) in p.iter().enumerate() {
        if top.len() < k {
            top.push((i, v));
            if top.len() == k {
                top.sort_unstable_by(|a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                });
            }
        } else if k > 0 && v > top[k - 1].1 {
            top[k - 1] = (i, v);
            let mut j = k - 1;
            while j > 0 && top[j].1 > top[j - 1].1 {
                top.swap(j, j - 1);
                j -= 1;
            }
        }
    }
    let top = top
        .into_iter()
        .map(|(id, v)| Logprob {
            token: tokz.decode(&[id as u32], false),
            token_id: id as u32,
            logprob: lp(v),
        })
        .collect();

    let id = (tok as usize).min(p.len().saturating_sub(1));
    TokenLogprob {
        token: tokz.decode(&[tok], false),
        token_id: tok,
        logprob: p.get(id).map(|&v| lp(v)).unwrap_or(f32::NEG_INFINITY),
        top,
    }
}

pub(crate) fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as f64)
        .unwrap_or(0.0)
}

/// Generate a seed for unseeded requests. Wall-clock time alone repeats for
/// concurrent requests, so mix in the pid and a monotonic counter.
pub(crate) fn default_seed() -> u64 {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let c = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    t ^ (std::process::id() as u64).wrapping_mul(0x9E3779B97F4A7C15)
        ^ c.wrapping_mul(0xBF58476D1CE4E5B9)
}

pub(crate) fn gen_id(prefix: &str) -> String {
    let c = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(
        "{}-{:016x}",
        prefix,
        now() as u64 ^ ((std::process::id() as u64) << 32) ^ c
    )
}

#[cfg(test)]
mod tests {
    const TOK_THINK_START: u32 = 248068;
    const TOK_THINK_END: u32 = 248069;
    const TEST_REASONING: ReasoningTokens = ReasoningTokens {
        start: TOK_THINK_START,
        end: TOK_THINK_END,
    };
    use super::*;

    #[test]
    fn external_draft_preserves_target_sampling_and_guards_batching() {
        let prompt = vec![10u32, 20, 30, 10];
        let params = Params {
            max_tokens: 12,
            temperature: 0.0,
            logprobs: true,
            ..Params::default()
        };
        let mut engine = tiny_engine();
        let baseline = engine
            .generate(prompt.clone(), &params, false, false, |_, _| true)
            .unwrap();
        engine
            .enable_external_draft(crate::model::tiny(), 3)
            .unwrap();
        assert!(!engine.enable_decode_batching(2));
        let result = engine
            .generate(prompt, &params, false, false, |_, _| true)
            .unwrap();
        assert_eq!(baseline.text, result.text);
        assert_eq!(baseline.finish_reason, result.finish_reason);
        assert_eq!(
            baseline
                .logprobs
                .iter()
                .map(|p| p.token_id)
                .collect::<Vec<_>>(),
            result
                .logprobs
                .iter()
                .map(|p| p.token_id)
                .collect::<Vec<_>>()
        );
        let mut multi = Engine::new_with_instances(
            crate::model::tiny(),
            Tokenizer::tiny(),
            "test".into(),
            64,
            false,
            2,
        );
        assert!(multi
            .enable_external_draft(crate::model::tiny(), 3)
            .is_err());
    }

    #[test]
    fn prompt_lookup_proposes_the_earlier_continuation() {
        let mut speculator = PromptLookupSpeculator::new(3);
        speculator.seed(&[1, 2, 3, 4, 1, 2, 3]);
        let proposals = speculator.propose();
        assert_eq!(proposals.into_iter().collect::<Vec<_>>(), vec![4, 1, 2]);
    }

    #[test]
    fn prompt_lookup_caps_proposals_and_stops_without_a_match() {
        let mut speculator = PromptLookupSpeculator::new(2);
        speculator.seed(&[1, 2, 3, 1, 2]);
        assert_eq!(
            speculator.propose().into_iter().collect::<Vec<_>>(),
            vec![3, 1]
        );
        speculator.push(4);
        assert!(speculator.propose().is_empty());
    }

    #[test]
    fn prompt_lookup_disabled_returns_nothing() {
        let mut speculator = PromptLookupSpeculator::new(0);
        speculator.seed(&[1, 2, 3, 1, 2]);
        assert!(speculator.propose().is_empty());
    }

    #[test]
    fn adaptive_mtp_stays_at_full_width_while_proposals_match() {
        let mut policy = AdaptiveMtp::new(3);
        for _ in 0..10 {
            assert_eq!(policy.budget(20), 3);
            policy.start_round(3);
            for _ in 0..3 {
                policy.observe(true);
            }
        }
        assert_eq!(policy.budget(1), 1);
        assert_eq!(policy.budget(0), 0);
        assert_eq!(policy.skipped, 0);
    }

    #[test]
    fn adaptive_mtp_shortens_pauses_and_recovers() {
        let mut policy = AdaptiveMtp::new(3);
        policy.start_round(3);
        policy.observe(true);
        policy.observe(false);
        assert_eq!(policy.budget(20), 2);
        policy.start_round(2);
        policy.observe(false);
        assert_eq!(policy.budget(0), 0); // End of budget doesn't burn a cooldown step.
        for _ in 0..AdaptiveMtp::MIN_COOLDOWN {
            assert_eq!(policy.budget(20), 0);
        }
        assert_eq!(policy.skipped, AdaptiveMtp::MIN_COOLDOWN);
        assert_eq!(policy.budget(20), 1);
        policy.start_round(1);
        policy.observe(true);
        assert_eq!(policy.budget(20), 2);
        policy.start_round(2);
        policy.observe(true);
        policy.observe(true);
        assert_eq!(policy.budget(20), 3);
        policy.start_round(3);
        for _ in 0..3 {
            policy.observe(true);
        }
        assert_eq!(policy.next_cooldown, AdaptiveMtp::MIN_COOLDOWN);
    }

    #[test]
    fn confidence_gate_shortens_low_confidence_drafting() {
        let mut policy = AdaptiveMtp::new(3);
        policy.start_round(2);
        policy.observe_confidence(&[0.2, 0.3]);
        policy.observe(true);
        policy.observe(true);
        assert_eq!(policy.budget(10), 2);
        assert_eq!(policy.budget(10), 3);
    }

    #[test]
    fn adaptive_mtp_rejected_probes_back_off_to_a_bounded_interval() {
        let mut policy = AdaptiveMtp::new(1);
        for cooldown in [16, 32, 64, 64] {
            assert_eq!(policy.budget(100), 1);
            policy.start_round(1);
            policy.observe(false);
            for _ in 0..cooldown {
                assert_eq!(policy.budget(100), 0);
            }
        }
    }
    use crate::params::ResponseFormat;
    use crate::testutil::tiny_engine;
    use std::sync::Arc;

    #[test]
    fn completion_only_decoder_restores_prefill_in_another_instance() {
        #[derive(Default)]
        struct Scripted(usize);

        impl crate::model::Decoder for Scripted {
            fn spawn(&self) -> Model {
                Box::new(Self::default())
            }
            fn context_size(&self) -> usize {
                64
            }
            fn reset(&mut self) {
                self.0 = 0;
            }
            fn snapshot(&self) -> Snapshot {
                Box::new(self.0)
            }
            fn restore(&mut self, snapshot: &Snapshot) -> Result<(), String> {
                self.0 = *snapshot.downcast_ref::<usize>().ok_or("invalid snapshot")?;
                Ok(())
            }
            fn advance(&mut self, ids: &[u32], need_logits: bool) -> Result<Vec<f32>, String> {
                if self.0 < 33 {
                    assert_eq!(
                        (ids.len(), need_logits),
                        match self.0 {
                            0 | 16 => (16, false),
                            32 => (1, true),
                            pos => panic!("unexpected prefill position {pos}"),
                        }
                    );
                }
                self.0 += ids.len();
                if !need_logits {
                    return Ok(Vec::new());
                }
                let mut logits = vec![0.0; 261];
                logits[if self.0 == 33 { b'x' } else { b'y' } as usize] = 1.0;
                Ok(logits)
            }
            fn eos_token_ids(&self) -> &[u32] {
                &[b'z' as u32, b'y' as u32]
            }
        }

        let mut engine = Engine::new_with_instances(
            Box::new(Scripted::default()),
            Tokenizer::tiny(),
            "scripted".into(),
            8,
            false,
            2,
        );
        let params = Params {
            temperature: 0.0,
            ..Default::default()
        };
        engine.set_prefill_batch_size(std::num::NonZeroUsize::new(16).unwrap());
        assert!(!engine.supports_chat());
        assert!(engine.prepare_chat_prefill(&[], &params).is_err());
        let prompt = "a".repeat(33);
        let prefill = engine.prepare_completion_prefill(&prompt, &params).unwrap();
        // Hold the most recently returned instance (the one that ran prefill).
        let _held = engine.acquire_model();
        for _ in 0..2 {
            let result = engine
                .run_completion_inner_with_prefill(
                    &prompt,
                    &params,
                    Some(&prefill),
                    |_, _| true,
                    |_| {},
                )
                .unwrap();
            assert_eq!(result.text, "x");
            assert_eq!(result.prompt_tokens, 33);
            assert_eq!(result.finish_reason, "stop");
        }
    }

    #[test]
    fn image_prefill_keeps_the_visual_prompt_through_the_prompt_pass() {
        use std::sync::Mutex;

        #[derive(Default)]
        struct VisualState {
            visual: bool,
            advanced_with_visual: bool,
        }

        #[derive(Clone, Default)]
        struct VisualScripted(Arc<Mutex<VisualState>>);

        impl crate::model::Decoder for VisualScripted {
            fn spawn(&self) -> Model {
                Box::new(Self(self.0.clone()))
            }
            fn context_size(&self) -> usize {
                64
            }
            fn reset(&mut self) {
                self.0.lock().unwrap().visual = false;
            }
            fn snapshot(&self) -> Snapshot {
                Box::new(())
            }
            fn restore(&mut self, _: &Snapshot) -> Result<(), String> {
                Ok(())
            }
            fn advance(&mut self, ids: &[u32], need_logits: bool) -> Result<Vec<f32>, String> {
                let mut state = self.0.lock().unwrap();
                if state.visual {
                    state.advanced_with_visual = true;
                }
                drop(state);
                if !need_logits {
                    return Ok(Vec::new());
                }
                let _ = ids;
                Ok(vec![0.0; 261])
            }
            fn prepare_visual_prompt(
                &mut self,
                _sections: Vec<Vec<u32>>,
                images: &[String],
                _markers: &[u32],
                _: Option<std::time::Instant>,
            ) -> Result<Vec<u32>, String> {
                self.0.lock().unwrap().visual = true;
                Ok((0..images.len() as u32 + 2).collect())
            }
            fn chat_format(&self) -> Option<crate::chat::ChatFormat> {
                Some(crate::chat::ChatFormat::Qwen35)
            }
        }

        let shared = Arc::new(Mutex::new(VisualState::default()));
        let engine = Engine::new_with_instances(
            Box::new(VisualScripted(shared.clone())),
            Tokenizer::tiny(),
            "visual".into(),
            8,
            false,
            1,
        );
        let images = vec!["data:image/png;base64,AA==".to_string()];
        let messages = vec![crate::chat::Message {
            role: "user".into(),
            content: format!("describe {}", crate::vision::IMAGE_MARKER),
            reasoning_content: None,
            tool_calls: None,
            name: None,
            #[cfg(feature = "hf-chat-template")]
            tool_call_id: None,
        }];
        let params = Params {
            temperature: 0.0,
            ..Default::default()
        };
        engine
            .prepare_image_chat_prefill(&messages, &images, &params)
            .unwrap();
        // The prompt pass must run with the visual prompt still installed:
        // `Decoder::reset` clears it, so the prefill may not reset again.
        assert!(shared.lock().unwrap().advanced_with_visual);
    }

    #[test]

    fn repetition_penalty_breaks_greedy_loop() {
        let mut params = Params {
            temperature: 0.0, // greedy

            ..Default::default()
        };

        let mut rng = Rng::new(1);

        // Token 5 has the highest logit; with a history containing it, a

        // repetition penalty > 1 should make a different token win.

        let logits = [1.0f32, 2.0, 3.0, 4.0, 5.0, 10.0];

        assert_eq!(sample(&logits, &params, &mut rng, &[]), 5);

        params.repetition_penalty = 2.0;

        assert_eq!(sample(&logits, &params, &mut rng, &[5]), 4);

        // Repeated history entries must not stack (HashSet dedup).

        assert_eq!(sample(&logits, &params, &mut rng, &[5, 5, 5]), 4);
    }

    #[test]
    fn prompt_lookup_does_not_change_greedy_output() {
        // G4a acceptance: the target still samples every emitted token, so
        // enabling lookup must leave the completion byte-identical.
        let prompt = vec![10u32, 20, 30, 10, 20, 30, 10, 20, 30, 10];
        let params = Params {
            max_tokens: 12,
            temperature: 0.0,
            seed: Some(42),
            ..Params::default()
        };
        let off = tiny_engine();
        let baseline = off
            .generate(prompt.clone(), &params, false, false, |_, _| true)
            .unwrap();
        let mut on = tiny_engine();
        on.set_prompt_lookup_tokens(3);
        let lookup = on
            .generate(prompt, &params, false, false, |_, _| true)
            .unwrap();
        assert_eq!(lookup.text, baseline.text);
        assert_eq!(lookup.completion_tokens, baseline.completion_tokens);
    }

    #[test]

    fn generation_is_clamped_to_remaining_context() {
        let engine = Engine::new(
            crate::model::tiny(),
            Tokenizer::tiny(),
            "tiny-model".into(),
            64,
            true,
        );

        let params = Params {
            temperature: 0.0,

            max_tokens: 1000,

            enable_thinking: false,

            ..Default::default()
        };

        let messages = vec![Message {
            role: "user".into(),

            content: "hi".into(),

            ..Default::default()
        }];

        let res = engine.run_chat(&messages, &params, |_, _| true).unwrap();

        assert!(res.completion_tokens > 0);

        assert!(res.completion_tokens <= 64 - res.prompt_tokens);

        assert_eq!(res.finish_reason, "length");

        // A prompt that already fills the context returns cleanly instead of

        // failing in `forward` on the first decode step.

        let full = engine
            .generate(vec![0u32; 64], &params, false, false, |_, _| true)
            .unwrap();

        assert_eq!(full.completion_tokens, 0);

        assert_eq!(full.finish_reason, "length");

        assert!(full.text.is_empty());

        // An empty prompt has no distribution to sample from.

        assert!(engine
            .generate(vec![], &params, false, false, |_, _| true)
            .is_err());
    }

    #[test]

    fn generation_deadline_stops_before_first_token() {
        let engine = tiny_engine();

        let params = Params {
            temperature: 0.0,

            max_tokens: 64,

            enable_thinking: false,

            deadline: Some(Instant::now()), // already expired

            ..Default::default()
        };

        let messages = vec![Message {
            role: "user".into(),

            content: "hi".into(),

            ..Default::default()
        }];

        // An expired deadline is now rejected during prefill, before the

        // first token is sampled (both for n == 1 and the shared-prefill path).

        let err = engine
            .run_chat(&messages, &params, |_, _| true)
            .err()
            .unwrap();

        assert!(err.contains("deadline"), "unexpected error: {}", err);
    }

    #[test]

    fn generation_deadline_stops_during_decode() {
        let engine = tiny_engine();

        let params = Params {
            temperature: 0.0,

            max_tokens: 64,

            enable_thinking: false,

            // Enough time for the tiny prefill, not for a slow decode loop.
            deadline: Some(Instant::now() + Duration::from_millis(100)),

            ..Default::default()
        };

        let messages = vec![Message {
            role: "user".into(),

            content: "hi".into(),

            ..Default::default()
        }];

        let res = engine
            .run_chat(&messages, &params, |_, _| {
                std::thread::sleep(Duration::from_millis(120));

                true
            })
            .unwrap();

        assert!(
            res.completion_tokens < 64,
            "generation ran past the deadline"
        );

        assert_eq!(res.finish_reason, "length");
    }

    #[test]

    fn generation_reports_prefill_and_decode_time_separately() {
        let engine = tiny_engine();

        let params = Params {
            temperature: 0.0,

            max_tokens: 4,

            enable_thinking: false,

            ..Default::default()
        };

        let messages = vec![Message {
            role: "user".into(),

            content: "hi".into(),

            ..Default::default()
        }];

        // A fresh request times both phases.

        let fresh = engine.run_chat(&messages, &params, |_, _| true).unwrap();

        assert!(fresh.prefill_seconds > 0.0, "fresh prefill must be timed");

        assert!(fresh.decode_seconds > 0.0, "decode loop must be timed");

        assert!(fresh.completion_tokens > 0);

        // A shared (restored) prefill reports 0 for that phase — its cost is

        // accounted for by the request that prepared it — but decode is timed.

        let prefill = engine.prepare_chat_prefill(&messages, &params).unwrap();

        let restored = engine
            .run_chat_inner_with_prefill(&messages, &params, Some(&prefill), |_, _| true, |_| {})
            .unwrap();

        assert_eq!(restored.prompt_tokens, fresh.prompt_tokens);

        assert_eq!(restored.prefill_seconds, 0.0);

        assert!(restored.decode_seconds > 0.0);
    }

    #[test]

    fn multiple_instances_serve_concurrent_requests() {
        let engine = Arc::new(Engine::new_with_instances(
            crate::model::tiny(),
            Tokenizer::tiny(),
            "tiny-model".into(),
            8,
            false,
            2,
        ));

        let params = Params {
            temperature: 0.0,

            max_tokens: 4,

            enable_thinking: false,

            ..Default::default()
        };

        let mut handles = Vec::new();

        for _ in 0..2 {
            let engine = engine.clone();

            let p = params.clone();

            handles.push(std::thread::spawn(move || {
                let messages = vec![Message {
                    role: "user".into(),

                    content: "hi".into(),

                    ..Default::default()
                }];

                engine
                    .run_chat(&messages, &p, |_, _| true)
                    .expect("concurrent generation should succeed")
            }));
        }

        for h in handles {
            let res = h.join().expect("worker thread panicked");

            assert!(res.completion_tokens > 0);
        }
    }

    #[test]
    fn decode_batcher_groups_two_leases_and_returns_their_own_logits() {
        let mut engine = Engine::new_with_instances(
            crate::model::tiny(),
            Tokenizer::tiny(),
            "tiny".into(),
            8,
            false,
            3,
        );
        assert!(!engine.enable_decode_batching(1));
        assert!(engine.decode_batch.is_none());
        assert!(engine.enable_decode_batching(DEFAULT_DECODE_BATCH_SIZE));
        assert_eq!(engine.decode_batch.as_ref().unwrap().width, 3);
        assert!(engine.enable_decode_batching(2));
        let batch = engine.decode_batch.as_mut().unwrap();
        assert_eq!(batch.width, 2);
        // Tests should not depend on OS scheduling within the live window.
        batch.wait = Duration::from_secs(2);
        let ready = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let calls = [(&[0, 1][..], 4), (&[2, 1, 0, 3][..], 8)].map(|(prompt, token)| {
                let mut reference = crate::model::tiny();
                reference.advance(prompt, false).unwrap();
                let expected = reference.advance(&[token], true).unwrap();
                let engine = &engine;
                let ready = &ready;
                scope.spawn(move || {
                    let mut lane = engine.acquire_model();
                    let prefill = lane.advance(prompt, false);
                    ready.wait();
                    prefill.unwrap();
                    let got = lane
                        .decode(token, Instant::now() + Duration::from_secs(10))
                        .unwrap();
                    assert_eq!(got.len(), expected.len());
                    assert!(got.iter().zip(expected).all(|(g, e)| (g - e).abs() < 1e-5));
                })
            });
            for call in calls {
                call.join().unwrap();
            }
        });
        let batch = engine.decode_batch.as_ref().unwrap();
        assert_eq!(batch.grouped_steps.load(Ordering::Relaxed), 1);
        assert_eq!(engine.available.lock().unwrap().len(), 3);
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_paged_kv_replay_evicts_twenty_long_context_requests_with_parity() {
        check_paged_kv_parking(0);
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_paged_kv_ram_restores_twenty_long_context_requests_with_parity() {
        check_paged_kv_parking(32 * 1024 * 1024);
        // Cannot fit even one arena image: the same path must replay instead.
        check_paged_kv_parking(1);
    }

    #[cfg(feature = "gpu-cuda")]
    fn check_paged_kv_parking(ram_bytes: usize) {
        const REQUESTS: usize = 20;
        let context = 2048;
        let mut engine = Engine::new(
            crate::gpu::paged_replay_fixture(context),
            Tokenizer::tiny(),
            "paged-replay".into(),
            3,
            false,
        );
        engine.set_prefill_batch_size(std::num::NonZeroUsize::new(128).unwrap());
        engine
            .enable_kv_replay(std::num::NonZeroUsize::new(1).unwrap())
            .unwrap();
        assert!(!engine.enable_decode_batching(2));
        if ram_bytes != 0 {
            engine.set_kv_offload_ram(ram_bytes);
        }
        let prompts: [Vec<u32>; 2] =
            std::array::from_fn(|i| (0..context - 15).map(|p| ((p + i) % 4) as u32).collect());
        let params = Params {
            max_tokens: 3,
            temperature: 0.0,
            seed: Some(23),
            logprobs: true,
            top_logprobs: 2,
            ..Params::default()
        };
        let expected = prompts
            .iter()
            .map(|p| {
                engine
                    .generate(p.clone(), &params, false, false, |_, _| true)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let replay = engine.kv_replay.as_ref().unwrap();
        std::thread::scope(|scope| {
            // Every request should be admitted and waiting before the first
            // prefill. The physical arena only holds one full context.
            let gate = replay.residency.acquire(None).unwrap();
            let queued = Instant::now() + Duration::from_secs(10);
            let mut workers = Vec::new();
            for i in 0..REQUESTS {
                let prompt = &prompts[i % 2];
                let expected = &expected[i % 2];
                let engine = &engine;
                let params = &params;
                workers.push(scope.spawn(move || {
                    let _admit = engine.try_admit().unwrap();
                    let result = engine
                        .generate(prompt.clone(), params, false, false, |_, _| true)
                        .unwrap();
                    assert_eq!(
                        (result.prompt_tokens, result.completion_tokens),
                        (context - 15, 3)
                    );
                    assert_eq!(result.finish_reason, expected.finish_reason);
                    assert_eq!(result.text, expected.text);
                    let tokens = |r: &GenResult| {
                        r.logprobs
                            .iter()
                            .map(|t| {
                                (
                                    t.token_id,
                                    t.logprob.to_bits(),
                                    t.top
                                        .iter()
                                        .map(|p| (p.token_id, p.logprob.to_bits()))
                                        .collect::<Vec<_>>(),
                                )
                            })
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(tokens(&result), tokens(expected));
                }));
            }
            while replay.residency.waiter_count() < REQUESTS && Instant::now() < queued {
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(replay.residency.waiter_count(), REQUESTS);
            drop(gate);
            for worker in workers {
                worker.join().unwrap();
            }
        });
        let evictions = engine.kv_evictions.load(Ordering::Relaxed);
        assert_eq!(evictions, 2 * REQUESTS);
        let restores = engine.kv_ram_restores.load(Ordering::Relaxed);
        assert_eq!(restores, if ram_bytes > 1 { evictions } else { 0 });
        eprintln!("[kv-replay test] {REQUESTS} requests, {evictions} slot evictions, {restores} pinned restores, bit-exact token logprobs");
    }

    #[test]
    fn admission_bounds_queued_requests() {
        let engine = tiny_engine();

        let guards: Vec<_> = (0..MAX_QUEUED_REQUESTS)
            .map(|_| engine.try_admit().expect("slot should be available"))
            .collect();

        assert!(
            engine.try_admit().is_none(),
            "over-admission must be rejected"
        );

        drop(guards);

        assert!(
            engine.try_admit().is_some(),
            "slots must be released on drop"
        );
    }

    #[test]

    fn prefill_honours_request_deadline() {
        let engine = tiny_engine();

        let ids = engine.tokenizer.encode("hello").unwrap();

        let err = engine
            .prepare_prefill(&ids, Some(Instant::now()))
            .err()
            .unwrap();

        assert!(err.contains("deadline"), "unexpected error: {}", err);

        assert!(engine.prepare_prefill(&ids, None).is_ok());

        // The n == 1 path prefills inline in generate_inner, not through

        // prepare_prefill: it must honour the same deadline.

        let messages = vec![Message {
            role: "user".into(),

            content: "hello".into(),

            ..Default::default()
        }];

        let params = Params {
            max_tokens: 4,

            deadline: Some(Instant::now()),

            ..Default::default()
        };

        let err = engine
            .run_chat(&messages, &params, |_, _| true)
            .err()
            .unwrap();

        assert!(err.contains("deadline"), "unexpected error: {}", err);
    }

    #[test]

    fn prefill_reuse_matches_fresh_prefill() {
        let engine = tiny_engine();

        let messages = vec![Message {
            role: "user".into(),

            content: "hi".into(),

            ..Default::default()
        }];

        let params = Params {
            temperature: 0.0,

            max_tokens: 16,

            enable_thinking: false,

            seed: Some(123),

            ..Default::default()
        };

        // Old behavior: every choice re-runs the prompt forward pass.

        let fresh = engine.run_chat(&messages, &params, |_, _| true).unwrap();

        // New behavior: one prefill, restored for the choice.

        let prefill = engine.prepare_chat_prefill(&messages, &params).unwrap();

        let reused = engine
            .run_chat_inner_with_prefill(&messages, &params, Some(&prefill), |_, _| true, |_| {})
            .unwrap();

        assert_eq!(fresh.text, reused.text);

        assert_eq!(fresh.reasoning_content, reused.reasoning_content);

        assert_eq!(fresh.completion_tokens, reused.completion_tokens);

        assert_eq!(fresh.finish_reason, reused.finish_reason);

        assert_eq!(fresh.logprobs.len(), reused.logprobs.len());

        for (a, b) in fresh.logprobs.iter().zip(&reused.logprobs) {
            assert_eq!(a.token_id, b.token_id);

            assert!((a.logprob - b.logprob).abs() < 1e-5);
        }
    }

    #[test]

    fn flush_utf8_buffers_incomplete_chars() {
        let mut buf = Vec::new();

        let mut target = String::new();

        // Emoji 😊 = 4 bytes F0 9F 98 8A. Feed first 3 bytes: nothing emitted.

        buf.extend_from_slice(&[0xF0, 0x9F, 0x98]);

        assert_eq!(flush_utf8(&mut buf, &mut target), "");

        assert_eq!(buf.len(), 3);

        assert!(target.is_empty());

        // Complete the char: emit it.

        buf.push(0x8A);

        assert_eq!(flush_utf8(&mut buf, &mut target), "😊");

        assert_eq!(target, "😊");

        assert!(buf.is_empty());

        // ASCII after multibyte works too.

        buf.extend_from_slice(b"ok!");

        assert_eq!(flush_utf8(&mut buf, &mut target), "ok!");

        assert_eq!(target, "😊ok!");
    }

    #[test]

    fn router_delimiters_toggle_streams_and_flush_before_switch() {
        let mut r = OutputRouter::new(Some(TEST_REASONING), true, vec![]);

        let mut emitted: Vec<(String, bool)> = Vec::new();

        assert!(r.in_reasoning);

        assert!(r.is_delimiter(TOK_THINK_START));

        assert!(r.is_delimiter(TOK_THINK_END));

        assert!(!r.is_delimiter(248_000));

        // Text generated as reasoning is flushed to that stream before </think>.

        {
            let mut emit = |s: &str, reasoning: bool| {
                emitted.push((s.into(), reasoning));

                true
            };

            assert!(!r.push(b"think", &mut emit));

            assert!(!r.toggle(TOK_THINK_END, &mut emit));
        }

        assert!(!r.in_reasoning);

        assert_eq!(r.reasoning, "think");

        assert!(emitted.iter().any(|(s, b)| s == "think" && *b));

        // Subsequent text goes to the answer stream.

        {
            let mut emit = |s: &str, reasoning: bool| {
                emitted.push((s.into(), reasoning));

                true
            };

            assert!(!r.push(b"answer", &mut emit));

            r.finish(&mut emit);
        }

        assert_eq!(r.content, "answer");

        assert!(emitted.iter().any(|(s, b)| s == "answer" && !*b));
    }

    #[test]

    fn router_multibyte_char_does_not_cross_stream_switch() {
        let mut r = OutputRouter::new(Some(TEST_REASONING), false, vec![]);

        let mut emitted: Vec<(String, bool)> = Vec::new();

        let mut emit = |s: &str, reasoning: bool| {
            emitted.push((s.into(), reasoning));

            true
        };

        r.toggle(TOK_THINK_START, &mut emit);

        assert!(r.in_reasoning);

        // First three bytes of an emoji, then a delimiter before the last byte.

        r.push(&[0xF0, 0x9F, 0x98], &mut emit);

        r.toggle(TOK_THINK_END, &mut emit);

        r.push(&[0x8A], &mut emit);

        r.finish(&mut emit);

        // The partial bytes were flushed to the reasoning stream before the

        // switch; the leftover continuation byte cannot form an emoji in the

        // answer stream.

        assert!(r.reasoning.contains('\u{fffd}'));

        assert!(emitted.iter().any(|(s, b)| s.contains('\u{fffd}') && *b));

        assert!(!r.content.contains('😊'));

        assert!(!emitted.iter().any(|(s, b)| !*b && s.contains('😊')));
    }

    #[test]

    fn router_strips_stop_string_before_streaming() {
        let mut r = OutputRouter::new(None, false, vec!["STOP".into()]);

        let mut emitted: Vec<String> = Vec::new();

        let mut emit = |s: &str, _: bool| {
            emitted.push(s.to_string());

            true
        };

        assert!(!r.push(b"Hello ", &mut emit));

        assert!(!r.push(b"world", &mut emit));

        assert!(!r.push(b"ST", &mut emit));

        assert!(r.push(b"OP", &mut emit));

        r.finish(&mut emit);

        assert_eq!(r.content, "Hello world");

        let streamed: String = emitted.concat();

        assert!(!streamed.contains("STOP"), "streamed={:?}", streamed);

        assert_eq!(streamed, "Hello world");
    }

    #[test]

    fn router_strips_overlapping_stop_strings() {
        let mut r = OutputRouter::new(None, false, vec!["STOP".into(), "OP".into()]);

        let mut emitted = String::new();

        let mut emit = |s: &str, _: bool| {
            emitted.push_str(s);

            true
        };

        assert!(!r.push(b"answer ", &mut emit));

        assert!(r.push(b"STOP", &mut emit));

        assert_eq!(r.content, "answer ");

        assert_eq!(emitted, "answer ");
    }

    #[test]

    fn router_strips_longest_overlapping_stop_regardless_of_order() {
        // The shorter suffix is listed first on purpose: matching in user

        // order used to leave "ST" in the answer.

        let mut r = OutputRouter::new(None, false, vec!["OP".into(), "STOP".into()]);

        let mut emitted = String::new();

        let mut emit = |s: &str, _: bool| {
            emitted.push_str(s);

            true
        };

        assert!(!r.push(b"answer ", &mut emit));

        assert!(r.push(b"STOP", &mut emit));

        assert_eq!(r.content, "answer ");

        assert_eq!(emitted, "answer ");
    }

    #[test]

    fn router_applies_stop_strings_inside_reasoning() {
        let mut r = OutputRouter::new(Some(TEST_REASONING), true, vec!["HALT".into()]);

        let mut emitted: Vec<(String, bool)> = Vec::new();

        let mut emit = |s: &str, reasoning: bool| {
            emitted.push((s.to_string(), reasoning));

            true
        };

        assert!(!r.push(b"think ", &mut emit));

        assert!(r.push(b"HALT", &mut emit));

        assert_eq!(r.reasoning, "think ");

        assert!(emitted.iter().all(|(_, is_reasoning)| *is_reasoning));

        let text: String = emitted.iter().map(|(s, _)| s.as_str()).collect();

        assert!(!text.contains("HALT"), "streamed={:?}", text);
    }

    #[test]

    fn logprob_info_matches_log_softmax_and_applies_penalties() {
        let tokz = Tokenizer::tiny();

        let p = Params::default();

        let logits = [1.0f32, 2.0, 3.0, 4.0];

        let info = logprob_info(&logits, &p, &[], 3, 2, &tokz);

        let max = 4.0f64;

        let sum: f64 = logits.iter().map(|&v| (v as f64 - max).exp()).sum();

        let expected = (4.0f64 - max) - sum.ln();

        assert!((info.logprob as f64 - expected).abs() < 1e-5);

        assert_eq!(info.token_id, 3);

        assert_eq!(info.top.len(), 2);

        assert_eq!(info.top[0].token_id, 3); // highest logit first

        assert!(info.top[0].logprob >= info.top[1].logprob);

        // top_n is capped by the vocabulary size.

        assert_eq!(logprob_info(&logits, &p, &[], 0, 99, &tokz).top.len(), 4);

        // Repetition penalties are applied before logprobs are computed.

        let mut penalized = Params {
            repetition_penalty: 2.0,

            ..Default::default()
        };

        penalized.temperature = 0.0;

        let before = logprob_info(&logits, &p, &[], 3, 0, &tokz).logprob;

        let after = logprob_info(&logits, &penalized, &[3], 3, 0, &tokz).logprob;

        assert!(after < before, "before={} after={}", before, after);
    }

    #[test]

    fn choice_seeds_and_response_format_hints() {
        let p = Params {
            seed: Some(123),

            ..Default::default()
        };

        assert_eq!(choice_seeds(&p, 3), vec![Some(123), Some(124), Some(125)]);

        assert_eq!(apply_response_format_text("hi", ResponseFormat::Text), "hi");

        let hinted = apply_response_format_text("hi", ResponseFormat::JsonObject);

        assert!(hinted.starts_with("hi"));

        assert!(hinted.contains("valid JSON object"));

        let msgs = vec![Message {
            role: "user".into(),

            content: "hi".into(),

            ..Default::default()
        }];

        let out = apply_response_format_chat(&msgs, ResponseFormat::JsonObject);

        assert_eq!(out.len(), 1);

        assert!(out[0].content.contains("valid JSON object"));

        // A trailing assistant turn gets a fresh user turn with the hint.

        let msgs = vec![Message {
            role: "assistant".into(),

            content: "hi".into(),

            ..Default::default()
        }];

        let out = apply_response_format_chat(&msgs, ResponseFormat::JsonObject);

        assert_eq!(out.len(), 2);

        assert_eq!(out[1].role, "user");
    }

    /// The pre-Phase-1 sampling algorithm, kept as a reference for equivalence.
    fn reference_sample(logits: &[f32], p: &Params, rng: &mut Rng, history: &[u32]) -> u32 {
        let mut logits = logits.to_vec();

        if p.repetition_penalty > 0.0 && p.repetition_penalty != 1.0 {
            let mut seen = std::collections::HashSet::new();

            for &t in history {
                let i = t as usize;

                if i < logits.len() && seen.insert(t) {
                    if logits[i] > 0.0 {
                        logits[i] /= p.repetition_penalty;
                    } else {
                        logits[i] *= p.repetition_penalty;
                    }
                }
            }
        }

        if p.temperature <= 0.0 {
            return argmax(&logits);
        }

        let mut scores: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i, l / p.temperature))
            .collect();

        if (1..=logits.len()).contains(&p.top_k) {
            scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            scores.truncate(p.top_k);
        }

        let max = scores
            .iter()
            .map(|(_, s)| *s)
            .fold(f32::NEG_INFINITY, f32::max);

        let mut exps: Vec<f32> = scores.iter().map(|(_, s)| (s - max).exp()).collect();

        let sum: f32 = exps.iter().sum();

        for e in exps.iter_mut() {
            *e /= sum;
        }

        let mut order: Vec<usize> = (0..scores.len()).collect();

        order.sort_by(|&a, &b| {
            exps[b]
                .partial_cmp(&exps[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut cum = 0.0f32;

        let mut keep = Vec::new();

        for &i in &order {
            keep.push(i);

            cum += exps[i];

            if cum >= p.top_p {
                break;
            }
        }

        let ksum: f32 = keep.iter().map(|&i| exps[i]).sum();

        let r = rng.next_f64() as f32 * ksum;

        let mut cdf = 0.0f32;

        for &i in &keep {
            cdf += exps[i];

            if r <= cdf {
                return i as u32;
            }
        }

        keep.last().copied().unwrap_or(0) as u32
    }

    #[test]

    fn greedy_sample_matches_reference() {
        let logits: Vec<f32> = (0..256)
            .map(|i| ((i * 7919) % 10007) as f32 * 0.01 - 3.0)
            .collect();

        let p = Params {
            temperature: 0.0,

            repetition_penalty: 1.2,

            ..Default::default()
        };

        let history = [3u32, 3, 17];

        let mut a = Rng::new(1);

        let mut b = Rng::new(1);

        assert_eq!(
            sample(&logits, &p, &mut a, &history),
            reference_sample(&logits, &p, &mut b, &history)
        );
    }

    #[test]

    fn sample_fast_path_distribution_matches_reference() {
        let logits = [3.0f32, 2.0, 1.0, 0.0];

        let p = Params {
            temperature: 1.0,

            ..Default::default()
        };

        let n = 20_000u64;

        let mut new_counts = [0usize; 4];

        let mut ref_counts = [0usize; 4];

        for seed in 1..=n {
            new_counts[sample(&logits, &p, &mut Rng::new(seed), &[]) as usize] += 1;

            ref_counts[reference_sample(&logits, &p, &mut Rng::new(seed), &[]) as usize] += 1;
        }

        for i in 0..4 {
            let a = new_counts[i] as f64 / n as f64;

            let b = ref_counts[i] as f64 / n as f64;

            assert!((a - b).abs() < 0.02, "token {}: new={} ref={}", i, a, b);
        }
    }

    #[test]

    fn sample_respects_top_p() {
        // The dominant logit carries > 1 - 1e-4 of the mass, so a 0.5 nucleus

        // must always keep only that token.

        let logits = [10.0f32, 1.0, 0.0, -1.0];

        let p = Params {
            temperature: 1.0,

            top_p: 0.5,

            ..Default::default()
        };

        for seed in 0..128u64 {
            assert_eq!(sample(&logits, &p, &mut Rng::new(seed), &[]), 0);
        }
    }

    #[test]

    fn sample_respects_top_k() {
        let mut logits = vec![-5.0f32; 64];

        logits[10] = 4.0;

        logits[42] = 3.0;

        let p = Params {
            temperature: 0.7,

            top_k: 2,

            ..Default::default()
        };

        for seed in 0..64u64 {
            let tok = sample(&logits, &p, &mut Rng::new(seed), &[]);

            assert!(tok == 10 || tok == 42, "unexpected token {}", tok);
        }
    }

    /// Distinct-value synthetic logits: (i * P) mod M is injective for i < M
    /// with M prime and P coprime, and the 1/1e6 steps stay above the f32
    /// ulp, so no two entries are bitwise equal and top-k sets are
    /// unambiguous.
    fn distinct_logits(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as u64 * 2654435761) % 1000003) as f32 / 1e6)
            .collect()
    }

    /// Independent sorted reference for `sample_adjusted` (G1.2 parity).
    fn reference_adjusted(
        logits: &[f32],
        temperature: f32,
        top_k: usize,
        top_p: f64,
        u: f64,
    ) -> u32 {
        let mut ranked: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i, l / temperature))
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        ranked.truncate(top_k.min(ranked.len()));
        let max = ranked[0].1;
        let sum: f64 = ranked.iter().map(|&(_, s)| (s - max).exp() as f64).sum();
        let target = u * sum * top_p;
        let mut cum = 0.0f64;
        for &(i, s) in &ranked {
            cum += (s - max).exp() as f64;
            if cum >= target {
                return i as u32;
            }
        }
        ranked.last().map(|&(i, _)| i as u32).unwrap_or(0)
    }

    /// G1.2: top-k 4096 over a synthetic vocab wider than the cap matches an
    /// independent sorted reference across uniform draws.
    #[test]
    fn sample_adjusted_top_k_4096_matches_reference() {
        let logits = distinct_logits(8192);
        for u in [0.01f64, 0.1, 0.25, 0.42, 0.5, 0.75, 0.9, 0.99] {
            let got = sample_adjusted(&logits, 0.8, 4096, 1.0, u);
            assert_eq!(got, reference_adjusted(&logits, 0.8, 4096, 1.0, u), "u={u}");
        }
    }

    /// G1.2: the shared core handles the real vocab size with top-k 4096 on
    /// a bounded footprint. The old device path needed repeated argmax per
    /// candidate, which forced the 1024 cap.
    #[test]
    fn sample_adjusted_full_vocab_top_k_4096() {
        let logits = distinct_logits(248_320);
        let u = 0.37f64;
        let got = sample_adjusted(&logits, 1.0, 4096, 1.0, u);
        assert_eq!(got, reference_adjusted(&logits, 1.0, 4096, 1.0, u));
        assert!((got as usize) < logits.len());
    }

    /// Exact ties inside the retained set never change the candidate set,
    /// and the same input plus uniform always selects the same token.
    #[test]
    fn sample_adjusted_ties_are_deterministic() {
        // k=2 boundary sits inside a three-way tie: the set is index 0 plus
        // one of {1, 2, 3}, whichever tie order the partition picks.
        let logits = [5.0f32, 3.0, 3.0, 3.0, -1.0, -2.0];
        for u in [0.0f64, 0.25, 0.5, 0.75, 0.999] {
            let got = sample_adjusted(&logits, 1.0, 2, 1.0, u);
            assert!(matches!(got, 0..=3), "u={u} got={got}");
            assert_eq!(got, sample_adjusted(&logits, 1.0, 2, 1.0, u), "u={u}");
        }
    }

    /// Exact-parity check for the scratch fast path: the two-pass
    /// transcription (the pre-scratch structure, recomputed from the input)
    /// must match every draw. Mixed sizes exercise the scratch resize path.
    #[test]
    fn sample_softmax_matches_transcription_across_sizes() {
        for n in [4usize, 1000, 2, 999, 4096] {
            let logits = distinct_logits(n);
            let temp = 0.9f32;
            for seed in 0..32u64 {
                let u = Rng::new(seed).next_f64();
                let got = sample_softmax(&logits, temp, u);
                let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) / temp;
                let sum: f64 = logits.iter().map(|&l| (l / temp - max).exp() as f64).sum();
                let target = u * sum;
                let mut cum = 0.0f64;
                let mut expect = (n - 1) as u32;
                for (i, &l) in logits.iter().enumerate() {
                    cum += (l / temp - max).exp() as f64;
                    if cum >= target {
                        expect = i as u32;
                        break;
                    }
                }
                assert_eq!(got, expect, "n={n} seed={seed}");
            }
        }
    }

    /// G1.3a: deterministic candidate finalization selects exactly what the
    /// shared core selects, given the same top-k set (built here with a
    /// sorted reference — distinct values make the set unambiguous).
    #[test]
    fn sample_candidates_matches_adjusted_on_distinct_values() {
        let logits = distinct_logits(8192);
        for &k in &[64usize, 1024, 4096] {
            for &top_p in &[1.0f64, 0.7] {
                let u = 0.42f64;
                let expect = sample_adjusted(&logits, 0.8, k, top_p, u);
                let mut ranked: Vec<usize> = (0..logits.len()).collect();
                ranked.sort_by(|&a, &b| {
                    logits[b]
                        .partial_cmp(&logits[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                ranked.truncate(k);
                let cands: Vec<(u32, f32)> =
                    ranked.iter().map(|&i| (i as u32, logits[i])).collect();
                let got = sample_candidates(&cands, 0.8, k, top_p, u);
                assert_eq!(got, expect, "k={k} top_p={top_p}");
            }
        }
    }

    /// Boundary ties: the finalization truncates to the lowest-index tied
    /// members and stays deterministic for the same input and uniform.
    #[test]
    fn sample_candidates_ties_are_deterministic() {
        // k=2 boundary inside a three-way tie at 3.0 (indices 1..=3): the
        // retained set is {0, 1} — index-ascending tie order.
        let cands: Vec<(u32, f32)> =
            vec![(5, -2.0), (0, 5.0), (1, 3.0), (2, 3.0), (3, 3.0), (4, -1.0)];
        for u in [0.0f64, 0.25, 0.5, 0.75, 0.999] {
            let got = sample_candidates(&cands, 1.0, 2, 1.0, u);
            assert!(matches!(got, 0 | 1), "u={u} got={got}");
            assert_eq!(got, sample_candidates(&cands, 1.0, 2, 1.0, u), "u={u}");
        }
    }

    /// Opt-in full-vocab sampling timing (G1.3/G1.4 baseline tool; run with
    /// `cargo test --release -- --ignored --nocapture sample_adjusted_timing`).
    #[test]
    #[ignore]
    fn sample_adjusted_timing_full_vocab() {
        let logits = distinct_logits(248_320);
        for &(k, u) in &[(0usize, 0.37f64), (1024, 0.37), (4096, 0.37), (8192, 0.37)] {
            let n = 200;
            let t = std::time::Instant::now();
            let mut sink = 0u32;
            for i in 0..n {
                sink ^= sample_adjusted(&logits, 1.0, k, 1.0, u + (i as f64) * 1e-6);
            }
            let el = t.elapsed().as_secs_f64();
            println!("k={k}: {:.3} ms/call (sink={sink})", el * 1000.0 / n as f64);
        }
    }

    #[test]

    fn request_ids_and_default_seeds_are_unique() {
        assert_ne!(gen_id("chatcmpl"), gen_id("chatcmpl"));

        assert_ne!(default_seed(), default_seed());
    }

    /// Thread count for the opt-in benchmarks: all available CPUs by default
    /// (like the server), overridable with `EXLLAMA_BENCH_THREADS`.
    fn bench_threads() -> usize {
        std::env::var("EXLLAMA_BENCH_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
            })
    }

    /// Weight cache mode for the opt-in benchmarks (`--weight-mode` equivalent).
    fn bench_weight_mode() -> String {
        std::env::var("EXLLAMA_BENCH_WEIGHT_MODE").unwrap_or_else(|_| "f32".into())
    }

    /// Compute backend for the opt-in benchmarks (`--compute` equivalent).
    /// Set to `scalar`, `blas` or `gpu` to A/B the decode paths on a given host.
    fn bench_compute() -> String {
        std::env::var("EXLLAMA_BENCH_COMPUTE").unwrap_or_else(|_| "auto".into())
    }

    /// Opt-in end-to-end throughput benchmark. Requires a real EXL3 model:
    ///   EXLLAMA_BENCH_MODEL=/path/to/model cargo test --release \
    ///       bench_generation_throughput -- --ignored --nocapture
    /// Optional: EXLLAMA_BENCH_THREADS=N EXLLAMA_BENCH_WEIGHT_MODE=f16|f32|packed
    ///           EXLLAMA_BENCH_COMPUTE=auto|scalar|blas|gpu
    #[test]
    #[ignore]
    fn bench_generation_throughput() {
        let dir = match std::env::var("EXLLAMA_BENCH_MODEL") {
            Ok(p) => p,

            Err(_) => return,
        };

        let threads = bench_threads();

        let weight_mode = bench_weight_mode();

        let compute = bench_compute();

        // The server calls both at startup; benchmarks must do the same.

        // Without them matmuls run sequentially (no threadpool) and fall back

        // to single-threaded sgemm, making the numbers unrepresentative.

        crate::threadpool::init(threads);

        let backend = crate::compute::init(&compute, threads);

        eprintln!(
            "BENCH config: threads={} weight_mode={} compute={} backend={}",
            threads,
            weight_mode,
            compute,
            backend.name()
        );

        let model = crate::model::load(
            &dir,
            4096,
            threads,
            &weight_mode,
            crate::model::GpuWeightMode::FoldedF16,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();

        let tok_path = std::path::Path::new(&dir).join("tokenizer.json");

        let tokenizer = Tokenizer::load(&tok_path.to_string_lossy()).unwrap();

        let engine = Engine::new(model.decoder, tokenizer, "bench".into(), 32, true);

        let params = Params {
            temperature: 0.0,

            max_tokens: 32,

            enable_thinking: false,

            ..Default::default()
        };

        let messages = vec![Message {
            role: "user".into(),

            content: "Count: 1, 2, 3, 4,".into(),

            ..Default::default()
        }];

        let t0 = std::time::Instant::now();

        let res = engine.run_chat(&messages, &params, |_, _| true).unwrap();

        let secs = t0.elapsed().as_secs_f64().max(1e-6);

        let total = res.prompt_tokens + res.completion_tokens;

        // Time the two phases separately: completion tokens / total request

        // time was mislabeled "decode tok/s" (it included the prompt pass).

        let prefill_rate = if res.prefill_seconds > 0.0 {
            res.prompt_tokens as f64 / res.prefill_seconds
        } else {
            0.0
        };

        let decode_rate = if res.decode_seconds > 0.0 {
            res.completion_tokens as f64 / res.decode_seconds
        } else {
            0.0
        };

        eprintln!(

                "BENCH generation: {} prompt + {} completion tokens in {:.2}s ({:.2} tok/s overall, {:.2} prefill tok/s, {:.2} decode tok/s, finish={})",

                res.prompt_tokens,

                res.completion_tokens,

                secs,

                total as f64 / secs,

                prefill_rate,

                decode_rate,

                res.finish_reason

            );
    }

    /// Opt-in benchmark for the `n > 1` prefill reuse. Compare the time for
    /// `n` fresh prefills against one prefill + n restored decodes.
    ///   EXLLAMA_BENCH_MODEL=/path cargo test --release \
    ///       bench_n_choices_prefill_reuse -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bench_n_choices_prefill_reuse() {
        let dir = match std::env::var("EXLLAMA_BENCH_MODEL") {
            Ok(p) => p,

            Err(_) => return,
        };

        let threads = bench_threads();

        let weight_mode = bench_weight_mode();

        let compute = bench_compute();

        crate::threadpool::init(threads);

        let backend = crate::compute::init(&compute, threads);

        eprintln!(
            "BENCH config: threads={} weight_mode={} compute={} backend={}",
            threads,
            weight_mode,
            compute,
            backend.name()
        );

        let model = crate::model::load(
            &dir,
            4096,
            threads,
            &weight_mode,
            crate::model::GpuWeightMode::FoldedF16,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();

        let tok_path = std::path::Path::new(&dir).join("tokenizer.json");

        let tokenizer = Tokenizer::load(&tok_path.to_string_lossy()).unwrap();

        let engine = Engine::new(model.decoder, tokenizer, "bench".into(), 32, false);

        let params = Params {
            temperature: 0.0,

            max_tokens: 16,

            enable_thinking: false,

            ..Default::default()
        };

        let messages = vec![Message {
            role: "user".into(),

            content: "Count: 1, 2, 3, 4,".into(),

            ..Default::default()
        }];

        const N: usize = 8;

        let t0 = std::time::Instant::now();

        for _ in 0..N {
            engine.run_chat(&messages, &params, |_, _| true).unwrap();
        }

        let fresh = t0.elapsed().as_secs_f64();

        let t0 = std::time::Instant::now();

        let prefill = engine.prepare_chat_prefill(&messages, &params).unwrap();

        for _ in 0..N {
            engine
                .run_chat_inner_with_prefill(
                    &messages,
                    &params,
                    Some(&prefill),
                    |_, _| true,
                    |_| {},
                )
                .unwrap();
        }

        let reused = t0.elapsed().as_secs_f64();

        eprintln!(
            "BENCH n={}: fresh={:.2}s reused={:.2}s speedup={:.2}x",
            N,
            fresh,
            reused,
            fresh / reused.max(1e-6)
        );
    }

    /// Opt-in two-request overlap benchmark. Requires a real EXL3 model:
    ///   EXLLAMA_BENCH_MODEL=/path/to/model cargo test --release \
    ///       bench_two_request_overlap -- --ignored --nocapture
    /// Builds a two-instance engine and compares sequential, independent
    /// concurrent, and (where supported) batched concurrent execution.
    /// Timing is reported, not asserted; greedy output parity is asserted.
    #[test]
    #[ignore]
    fn bench_two_request_overlap() {
        let dir = match std::env::var("EXLLAMA_BENCH_MODEL") {
            Ok(p) => p,
            Err(_) => return,
        };

        let threads = bench_threads();
        let weight_mode = bench_weight_mode();
        let compute = bench_compute();

        crate::threadpool::init(threads);
        let backend = crate::compute::init(&compute, threads);

        let gpu_weights = match std::env::var("EXLLAMA_BENCH_GPU_WEIGHT_MODE").as_deref() {
            Ok("packed") => crate::model::GpuWeightMode::Packed,
            Ok("f16") | Err(_) => crate::model::GpuWeightMode::FoldedF16,
            Ok(mode) => panic!("invalid EXLLAMA_BENCH_GPU_WEIGHT_MODE: {mode}"),
        };
        eprintln!(
            "BENCH config: threads={threads} weight_mode={weight_mode} gpu_weights={gpu_weights:?} compute={compute} backend={} instances=2",
            backend.name()
        );

        let recurrent_fp16 =
            std::env::var_os("EXLLAMA_BENCH_RECURRENT_FP16").is_some_and(|v| v == "1");
        eprintln!("BENCH recurrent_fp16={recurrent_fp16}");
        let model = crate::model::load_with_kv(
            &dir,
            4096,
            threads,
            &weight_mode,
            gpu_weights,
            crate::kv_cache_quant::Mode::Fp16,
            None,
            false,
            None,
            crate::vision::Mode::Off,
            None,
            recurrent_fp16,
        )
        .unwrap();
        let tok_path = std::path::Path::new(&dir).join("tokenizer.json");
        let tokenizer = Tokenizer::load(&tok_path.to_string_lossy()).unwrap();

        let mut engine =
            Engine::new_with_instances(model.decoder, tokenizer, "bench".into(), 32, false, 2);

        let max_tokens = std::env::var("EXLLAMA_BENCH_TOKENS")
            .ok()
            .map_or(32, |n| n.parse().expect("invalid EXLLAMA_BENCH_TOKENS"));
        let params = Params {
            temperature: 0.0,
            max_tokens,
            enable_thinking: false,
            seed: Some(42),
            logprobs: true,
            ..Default::default()
        };

        let messages_for = |content: &str| {
            vec![Message {
                role: "user".into(),
                content: content.into(),
                ..Default::default()
            }]
        };

        let messages = [
            messages_for("Count: 1, 2, 3, 4,"),
            messages_for("List five colors."),
        ];
        let run = |engine: &Engine, messages: &[Message]| {
            engine.run_chat(messages, &params, |_, _| true).unwrap()
        };
        let pair = |engine: &Engine| {
            let ready = &std::sync::Barrier::new(2);
            std::thread::scope(|scope| {
                let calls = messages.each_ref().map(|msg| {
                    scope.spawn(move || {
                        ready.wait();
                        run(engine, msg)
                    })
                });
                calls.map(|call| call.join().expect("request panicked"))
            })
        };
        let check = |expected: &[GenResult; 2], got: &[GenResult; 2]| {
            for (e, g) in expected.iter().zip(got) {
                assert_eq!(e.text, g.text);
                assert_eq!(e.reasoning_content, g.reasoning_content);
                assert_eq!(e.completion_tokens, g.completion_tokens);
                assert_eq!(e.finish_reason, g.finish_reason);
                assert!(e
                    .logprobs
                    .iter()
                    .map(|lp| lp.token_id)
                    .eq(g.logprobs.iter().map(|lp| lp.token_id)));
            }
        };
        // Warm both instances before timing, with the same pair.
        let _ = pair(&engine);
        let start = Instant::now();
        let expected = messages.each_ref().map(|msg| run(&engine, msg));
        let sequential = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let concurrent = pair(&engine);
        let independent = start.elapsed().as_secs_f64();
        check(&expected, &concurrent);
        assert!(expected.iter().all(|r| r.completion_tokens > 0));
        assert_ne!(expected[0].text, expected[1].text);
        let tokens: usize = expected.iter().map(|r| r.completion_tokens).sum();
        eprintln!("BENCH overlap: sequential={sequential:.2}s independent={independent:.2}s ({:.2}x) generated={tokens}", sequential / independent);
        if engine.enable_decode_batching(DEFAULT_DECODE_BATCH_SIZE) {
            let start = Instant::now();
            let grouped = pair(&engine);
            let elapsed = start.elapsed().as_secs_f64();
            check(&expected, &grouped);
            let steps = engine
                .decode_batch
                .as_ref()
                .unwrap()
                .grouped_steps
                .load(Ordering::Relaxed);
            eprintln!("BENCH batched: {elapsed:.2}s ({:.2}x vs independent) {:.2} tok/s groups={steps}; greedy token parity passed", independent / elapsed, tokens as f64 / elapsed);
        } else {
            eprintln!("BENCH batched: unsupported backend or weights");
        }
    }
}
