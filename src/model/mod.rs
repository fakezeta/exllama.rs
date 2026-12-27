//! Architecture dispatch and the serving contract for text decoders.

pub(crate) mod qwen35;
pub(crate) mod qwen4;
#[cfg(test)]
mod qwen4_fixture;
pub(crate) mod qwen4_gdn;
mod qwen4_hyper;
pub(crate) mod qwen4_moe;
pub(crate) mod qwen4_ngram;
pub(crate) mod qwen4_qsa;

use std::any::Any;
use std::path::Path;

use crate::chat::ChatFormat;
use crate::json::Json;

/// A decoder's opaque state (including retained logits for on-device sampling).
/// It must be restorable into any instance spawned from the same model.
pub(crate) type Snapshot = Box<dyn Any + Send>;
pub(crate) type Model = Box<dyn Decoder>;

/// Model-owned grouped decode entry point. Implementations must reject all
/// incompatible lanes before advancing any of them.
pub(crate) type DecodeBatchFn =
    fn(&mut [&mut dyn Decoder], &[u32]) -> Result<Vec<Vec<f32>>, String>;

/// One inference instance. Spawned instances share weights, never sequence state.
pub(crate) trait Decoder: Any + Send {
    fn spawn(&self) -> Model;
    fn context_size(&self) -> usize;
    fn reset(&mut self);
    fn snapshot(&self) -> Snapshot;
    fn restore(&mut self, snapshot: &Snapshot) -> Result<(), String>;

    /// Configure exact token-history replay. Backends that support it must
    /// use singleton target decode without deferred verification rows.
    fn enable_kv_replay(&mut self) -> bool {
        false
    }

    /// Return diskless paged storage to the pool at the end of a lease.
    fn release_paged_kv(&mut self) {}

    fn offload_to_ram(
        &self,
        _budget: &std::sync::Arc<crate::kv_ram::Budget>,
    ) -> Result<Option<Snapshot>, String> {
        Ok(None)
    }

    fn restore_from_ram(&mut self, _snapshot: &Snapshot) -> Result<(), String> {
        Err("decoder does not support pinned KV restore".into())
    }

    fn export_disk_kv(&self, _position: usize) -> Result<crate::kv_disk::State, String> {
        Err("decoder does not support KV SSD offload".into())
    }

    fn import_disk_kv(
        &mut self,
        _position: usize,
        _state: &crate::kv_disk::State,
    ) -> Result<(), String> {
        Err("decoder does not support KV SSD restore".into())
    }

    /// Advance over a nonempty chunk. Return last-token host logits only when
    /// requested and sampling on the host. Otherwise return an empty vector.
    fn advance(&mut self, ids: &[u32], need_logits: bool) -> Result<Vec<f32>, String>;

    /// Optional grouped decode capability for the current sequence state.
    fn decode_batch_fn(&self) -> Option<DecodeBatchFn> {
        None
    }

    fn synchronize(&self) -> Result<(), String> {
        Ok(())
    }

    #[cfg(feature = "gpu")]
    fn samples_on_device(&self) -> bool {
        false
    }

    #[cfg(all(feature = "gpu", feature = "grammar"))]
    fn read_device_logits(&self) -> Result<Vec<f32>, String> {
        Err("decoder does not retain device logits".into())
    }

    #[cfg(feature = "gpu")]
    fn sample_device(&self, _: &SampleSpec, _: &[u32], _: f32) -> Result<DeviceSample, String> {
        Err("decoder does not support device sampling".into())
    }

    fn chat_format(&self) -> Option<ChatFormat> {
        None
    }

    /// An empty list delegates EOS detection to the tokenizer.
    fn eos_token_ids(&self) -> &[u32] {
        &[]
    }

    /// Build the merged token list for a multimodal prompt (text sections
    /// interleaved with vision-tower embeddings).
    fn prepare_visual_prompt(
        &mut self,
        _sections: Vec<Vec<u32>>,
        _images: &[String],
        _markers: &[u32],
        _deadline: Option<std::time::Instant>,
    ) -> Result<Vec<u32>, String> {
        Err("image input requires a vision-capable decoder".into())
    }

    fn configure_external_draft(&mut self, _limit: usize) {}

    fn draft_argmax(&self, logits: &[f32]) -> Result<u32, String> {
        if logits.is_empty() {
            return Err("draft decoder did not return logits".into());
        }
        Ok(crate::engine::argmax(logits))
    }

    /// Optionally advance the committed token and score its proposals in one
    /// target pass. A false return leaves the ordinary forward to the caller.
    fn begin_mtp_verification(
        &mut self,
        _token: u32,
        _proposals: &std::collections::VecDeque<u32>,
        _external_proposals: bool,
    ) -> Result<bool, String> {
        Ok(false)
    }

    #[cfg(feature = "gpu-cuda")]
    fn disable_packed_mtp_for_concurrency(&mut self) {}

    /// Maximum proposal budget if this request can use adaptive batching.
    fn adaptive_mtp_limit(&self) -> Option<usize> {
        None
    }

    fn begin_mtp_profile(&mut self) {}

    fn finish_mtp_verification(&mut self) -> Result<(), String> {
        Ok(())
    }

    /// Target probabilities for the current verification block's proposals.
    #[cfg(feature = "gpu")]
    fn proposal_confidence(&mut self) -> Result<Vec<f32>, String> {
        Ok(Vec::new())
    }

    /// Propose MTP draft tokens after the last accepted token. The default
    /// decoder has no draft head and proposes nothing.
    fn draft_mtp(
        &mut self,
        _token: u32,
        _remaining: usize,
        _deadline: std::time::Instant,
        _keep_drafting: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<std::collections::VecDeque<u32>, String> {
        Ok(std::collections::VecDeque::new())
    }
}

/// The engine queues only tokens for instances of a compatible decoder.
pub(crate) fn supports_decode_batch(model: &dyn Decoder) -> bool {
    model.decode_batch_fn().is_some()
}

pub(crate) fn advance_decode_batch(
    models: &mut [&mut dyn Decoder],
    ids: &[u32],
) -> Result<Vec<Vec<f32>>, String> {
    if models.len() < 2 || models.len() != ids.len() {
        return Err("invalid decode batch size".into());
    }
    let run = models[0]
        .decode_batch_fn()
        .ok_or("decode batching unavailable")?;
    if models.iter().any(|model| {
        model
            .decode_batch_fn()
            .is_none_or(|other| !std::ptr::fn_addr_eq(run, other))
    }) {
        return Err("incompatible decode batch capabilities".into());
    }
    run(models, ids)
}

/// Sampling parameters shared by the engine and device decoders.
#[cfg(feature = "gpu")]
#[derive(Clone, Debug)]
pub(crate) struct SampleSpec {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub logit_bias: Vec<(u32, f32)>,
    pub top_n: usize,
}

#[cfg(feature = "gpu")]
#[derive(Clone, Debug)]
pub(crate) struct DeviceSample {
    pub token: u32,
    pub logprob: f32,
    /// Descending (token ID, logprob) pairs.
    pub top: Vec<(u32, f32)>,
}

/// The implicit device weight mode follows the actual device, not the build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuWeightMode {
    Default,
    FoldedF16,
    Packed,
}

impl GpuWeightMode {
    #[cfg(any(feature = "gpu", test))]
    pub(crate) fn packed(self, cuda: bool) -> bool {
        match self {
            Self::Default => cuda,
            Self::FoldedF16 => false,
            Self::Packed => true,
        }
    }
}

pub(crate) struct LoadedModel {
    pub decoder: Model,
    pub architecture: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub default_enable_thinking: bool,
    pub disk_model_digest: Option<[u8; 32]>,
}

pub(crate) fn checkpoint_dir(path: &Path) -> &Path {
    if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    }
}

fn architecture(config: &Json) -> Result<&str, String> {
    if let Some([arch]) = config
        .get("architectures")
        .and_then(Json::as_array)
        .map(Vec::as_slice)
    {
        if let Some(name) = arch.as_str().filter(|s| !s.is_empty()) {
            return Ok(name);
        }
    }
    Err("config.json must declare exactly one architecture in `architectures`".into())
}

/// Reject unsupported backends before loading checkpoint tensors.
pub(crate) fn validate_kv_cache_quant(mode: crate::kv_cache_quant::Mode) -> Result<(), String> {
    if mode == crate::kv_cache_quant::Mode::Fp16 {
        return Ok(());
    }
    #[cfg(feature = "gpu-cuda")]
    if crate::compute::backend() == crate::compute::Backend::Gpu
        && crate::compute::device().is_some_and(|device| device.is_cuda())
    {
        return Ok(());
    }
    Err("quantized --kv-cache-quant requires the gpu-cuda feature and a CUDA decoder".into())
}

#[cfg(test)]
pub(crate) fn load(
    path: &str,
    context_size: usize,
    threads: usize,
    weight_mode: &str,
    gpu_weight_mode: GpuWeightMode,
    draft_tokens: Option<usize>,
    vision: crate::vision::Mode,
) -> Result<LoadedModel, String> {
    load_with_kv(
        path,
        context_size,
        threads,
        weight_mode,
        gpu_weight_mode,
        crate::kv_cache_quant::Mode::Fp16,
        None,
        false,
        draft_tokens,
        vision,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)] // Flat startup knobs, validated before model load.
pub(crate) fn load_with_kv(
    path: &str,
    context_size: usize,
    threads: usize,
    weight_mode: &str,
    gpu_weight_mode: GpuWeightMode,
    kv_cache_quant: crate::kv_cache_quant::Mode,
    kv_pages: Option<usize>,
    fingerprint_for_ssd: bool,
    draft_tokens: Option<usize>,
    vision: crate::vision::Mode,
    rope_scale: Option<f32>,
    recurrent_fp16: bool,
) -> Result<LoadedModel, String> {
    if context_size == 0 {
        return Err("context_size must be > 0".into());
    }
    validate_kv_cache_quant(kv_cache_quant)?;
    if kv_pages.is_some() {
        #[cfg(feature = "gpu-cuda")]
        let supported = crate::compute::backend() == crate::compute::Backend::Gpu
            && crate::compute::device().is_some_and(|d| d.is_cuda());
        #[cfg(not(feature = "gpu-cuda"))]
        let supported = false;
        if !supported {
            return Err("--kv-cache-pages requires the gpu-cuda feature and a CUDA decoder".into());
        }
    }
    let dir = checkpoint_dir(Path::new(path));
    let config_path = dir.join("config.json");
    let raw = std::fs::read_to_string(&config_path)
        .map_err(|e| format!("read {}: {e}", config_path.display()))?;
    let cfg =
        crate::json::parse(&raw).map_err(|e| format!("parse {}: {e}", config_path.display()))?;
    let arch = architecture(&cfg)?;
    match arch {
        "Qwen3_5ForCausalLM" | "Qwen3_5ForConditionalGeneration" => qwen35::Qwen35::load(
            dir,
            &cfg,
            arch,
            context_size,
            threads,
            weight_mode,
            draft_tokens,
            vision,
            gpu_weight_mode,
            kv_cache_quant,
            kv_pages,
            fingerprint_for_ssd.then_some(raw.as_bytes()),
            rope_scale,
            recurrent_fp16,
        ),
        "Qwen4MoeForConditionalGeneration" => {
            if kv_pages.is_some() || kv_cache_quant != crate::kv_cache_quant::Mode::Fp16 {
                return Err("Qwen4 MoE CPU decoder does not support paged or quantized KV".into());
            }
            if fingerprint_for_ssd {
                return Err("Qwen4 MoE CPU decoder does not support KV SSD offload".into());
            }
            if rope_scale.is_some() {
                return Err("Qwen4 MoE CPU decoder does not support --rope-scale".into());
            }
            qwen4::Qwen4::load(
                dir,
                &cfg,
                arch,
                context_size,
                threads,
                weight_mode,
                draft_tokens,
                vision,
            )
        }
        _ => Err(format!("unsupported model architecture `{arch}`")),
    }
}

#[cfg(test)]
pub(crate) fn tiny() -> Model {
    Box::new(qwen35::Qwen35::tiny())
}
