//! exllama-server: minimal Rust OpenAI-compatible inference server
//! for ExLlamaV3 (EXL3) quantized models.
//!
//! Currently supports the Qwen3.5 dense text decoder.

mod api;
mod chat;
#[cfg(feature = "hf-chat-template")]
mod chat_template;
mod compute;
mod constrained;
#[cfg(feature = "gpu-cuda")]
mod cuda_memory;
mod draft_confidence;
mod engine;
mod exl3;
mod external_draft;
#[cfg(feature = "gpu")]
mod fused;
#[cfg(test)]
mod fuzz;
#[cfg(feature = "gpu")]
mod gpu;
mod http;
mod json;
mod kv_cache_quant;
mod kv_disk;
#[cfg(any(test, feature = "gpu-cuda"))]
mod kv_fingerprint;
#[cfg(any(test, feature = "gpu-cuda"))]
mod kv_pages;
mod kv_ram;
mod kv_replay;
mod loop_detect;
mod model;
mod params;
#[cfg(any(not(feature = "hf-tokenizer"), test))]
mod regex;
mod rng;
mod rope;
mod sse;
mod tensor;
#[cfg(test)]
mod testutil;
mod threadpool;
mod tokenizer;
mod vision;

use std::env;
use std::net::{TcpListener, ToSocketAddrs};
use std::num::NonZeroUsize;
use std::process::ExitCode;

use api::{handle_chat, handle_completions};
use engine::Engine;
use http::{respond, Request};
use model::GpuWeightMode;
use params::json_error;

struct Cli {
    model: String,
    context_size: usize,
    prefill_batch_size: std::num::NonZeroUsize,
    host: String,
    port: u16,
    tokenizer: Option<String>,
    max_tokens: usize,
    threads: usize,
    name: Option<String>,
    /// Weight storage mode: "f32" (fast, ~4x disk), "f16" (fast-ish, ~2x),
    /// or "packed" (lowest RAM, on-the-fly decode, slow).
    weight_mode: String,
    /// GPU device weight representation: "f16" (folded cache) or "packed"
    /// (use the on-disk EXL3 trellis verbatim).
    gpu_weight_mode: GpuWeightMode,
    kv_cache_quant: kv_cache_quant::Mode,
    kv_cache_pages: Option<NonZeroUsize>,
    kv_evict_quantum: Option<NonZeroUsize>,
    kv_offload_ram_bytes: Option<usize>,
    kv_offload_disk: Option<(std::path::PathBuf, u64)>,
    /// Compute backend: "auto" (best available), "blas", "gpu", "scalar".
    compute: String,
    /// Number of decoding instances sharing the loaded weights.
    instances: usize,
    decode_batch_size: usize,
    /// True when --decode-batch-size was passed explicitly; the CPU default
    /// gate (G1.4) distinguishes an explicit request from the default 8.
    decode_batch_explicit: bool,
    independent_concurrency: bool,
    detect_loops: bool,
    /// Enable the Qwen3.5 MTP draft head on the selected decoder backend.
    mtp: bool,
    draft_model: Option<String>,
    /// Maximum MTP draft tokens per round.
    draft_tokens: usize,
    /// Maximum prompt-lookup proposals per round (G4a); zero disables it.
    prompt_lookup_tokens: usize,
    /// Vision tower placement for multimodal checkpoints.
    vision: vision::Mode,
    /// Explicit YaRN extension factor; overrides checkpoint rope_scaling.
    rope_scale: Option<f32>,
    /// Store conv rings and GDN recurrent state in FP16 (scan stays FP32).
    recurrent_fp16: bool,
}

fn print_usage() {
    eprintln!(
        "exllama-server \u{2014} minimal OpenAI-compatible server for EXL3 models (Qwen3.5)\n\
         \n\
         USAGE:\n\
           exllama-server --model <model-dir> [options]\n\
         \n\
         OPTIONS:\n\
           -m, --model <PATH>        Path to the EXL3 model directory (required)\n\
           -c, --context-size <N>    Maximum context size in tokens (default 4096)\n\
               --prefill-batch-size <N>  Prompt tokens per chunk (1..=2048, default 32)\n\
           -p, --port <PORT>         Listen port (default 8080)\n\
               --host <HOST>         Bind address (default 0.0.0.0)\n\
               --tokenizer <PATH>    Path to tokenizer.json (default: next to model)\n\
               --max-tokens <N>      Default max generation tokens (default 512)\n\
               --threads <N>         Worker threads for matmul (default: all CPUs)\n\
               --name <NAME>         Model name exposed by the API\n\
               --weight-mode <MODE>  f32 (fast, default) | f16 | packed (lowest RAM, slow)\n\
               --gpu-weight-mode <M> packed (CUDA default) | f16 (other GPU default)\n\
               --kv-cache-quant <M>  fp16 (default) | K[:V] (2..=8, CUDA only)\n\
               --kv-cache-pages <N>  Shared CUDA KV pool of N 256-token pages (opt-in)\n\
               --kv-evict-quantum <N>  Yield every N decode tokens under contention (requires paging)\n\
               --kv-offload-ram <MiB>  Bound pinned RAM for paused requests (requires eviction)\n\
               --kv-offload-disk <dir>:<GiB>  Persist text KV in a private SSD directory (requires eviction)\n\
               --compute <BACKEND>   auto (best, default) | blas | gpu | scalar\n\
               --instances <N>       Concurrent decoding instances (default 1)\n\
               --decode-batch-size <N>  Maximum requests per decode batch (1..=64, default 8)\n\
               --independent-concurrency  Run each instance independently instead of batching decode\n\
               -mtp, --mtp              Enable Qwen3.5 MTP drafting (GPU preferred)\n\
               --draft-model <PATH>  External Qwen3.5 text drafter (opt-in)\n\
               --draft-tokens <N>   Maximum draft tokens per round (default 3)
               --prompt-lookup <N>  Maximum prompt-lookup proposals per round (default 0)
\
               --detect-loops       Report sustained repetition for all requests\n\
               --vision <MODE>     Enable the vision tower on cpu or gpu\n\
               --rope-scale <F>    YaRN extension factor (default: checkpoint)\n\
               --recurrent-state-dtype <M>  fp16 (default) | fp32 recurrent state\n\
           -h, --help                Show this help"
    );
}

fn parse_cli(args: &[String]) -> Result<Cli, String> {
    let mut cli = Cli {
        model: String::new(),
        context_size: 4096,
        prefill_batch_size: std::num::NonZeroUsize::new(engine::DEFAULT_PREFILL_BATCH_SIZE)
            .unwrap(),
        host: "0.0.0.0".into(),
        port: 8080,
        tokenizer: None,
        max_tokens: 512,
        threads: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4),
        name: None,
        weight_mode: "f32".into(),
        gpu_weight_mode: GpuWeightMode::Default,
        kv_cache_quant: kv_cache_quant::Mode::default(),
        kv_cache_pages: None,
        kv_evict_quantum: None,
        kv_offload_ram_bytes: None,
        kv_offload_disk: None,
        compute: "auto".into(),
        instances: 1,
        decode_batch_size: engine::DEFAULT_DECODE_BATCH_SIZE,
        decode_batch_explicit: false,
        independent_concurrency: false,
        detect_loops: false,
        mtp: false,
        draft_model: None,
        draft_tokens: 3,
        prompt_lookup_tokens: 0,
        vision: vision::Mode::Off,
        rope_scale: None,
        recurrent_fp16: true,
    };
    // A single iterator owns argument advancement. The old code incremented
    // `i` both inside a value closure and after each match arm — easy to
    // break when adding a flag.
    const MAX_CONTEXT_SIZE: usize = 1_000_000;
    const MAX_PREFILL_BATCH_SIZE: usize = 2048;
    const MAX_THREADS: usize = 1024;
    const MAX_INSTANCES: usize = 64;
    let mut iter = args.iter().skip(1);
    while let Some(a) = iter.next() {
        let mut value = || {
            iter.next()
                .cloned()
                .ok_or_else(|| format!("missing value for {}", a))
        };
        match a.as_str() {
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            "-m" | "--model" => cli.model = value()?,
            "-c" | "--context-size" => {
                cli.context_size = value()?.parse().map_err(|_| "invalid --context-size")?
            }
            "--prefill-batch-size" => {
                cli.prefill_batch_size = value()?
                    .parse::<std::num::NonZeroUsize>()
                    .ok()
                    .filter(|n| n.get() <= MAX_PREFILL_BATCH_SIZE)
                    .ok_or_else(|| {
                        format!("--prefill-batch-size must be in 1..={MAX_PREFILL_BATCH_SIZE}")
                    })?;
            }
            "-p" | "--port" => cli.port = value()?.parse().map_err(|_| "invalid --port")?,
            "--host" => cli.host = value()?,
            "--tokenizer" => cli.tokenizer = Some(value()?),
            "--max-tokens" => {
                cli.max_tokens = value()?.parse().map_err(|_| "invalid --max-tokens")?
            }
            "--threads" => cli.threads = value()?.parse().map_err(|_| "invalid --threads")?,
            "--name" => cli.name = Some(value()?),
            "--weight-mode" => {
                cli.weight_mode = value()?;
                if !matches!(cli.weight_mode.as_str(), "f32" | "f16" | "packed") {
                    return Err("--weight-mode must be f32, f16, or packed".into());
                }
            }
            "--gpu-weight-mode" => {
                cli.gpu_weight_mode = match value()?.as_str() {
                    "f16" => GpuWeightMode::FoldedF16,
                    "packed" => GpuWeightMode::Packed,
                    _ => return Err("--gpu-weight-mode must be f16 or packed".into()),
                };
            }
            "--kv-cache-quant" => cli.kv_cache_quant = value()?.parse()?,
            "--kv-cache-pages" => {
                cli.kv_cache_pages = Some(
                    value()?
                        .parse()
                        .map_err(|_| "--kv-cache-pages must be a positive page count")?,
                )
            }
            "--kv-evict-quantum" => {
                cli.kv_evict_quantum = Some(
                    value()?
                        .parse()
                        .map_err(|_| "--kv-evict-quantum must be a positive token count")?,
                )
            }
            "--kv-offload-ram" => {
                cli.kv_offload_ram_bytes = Some(
                    value()?
                        .parse::<NonZeroUsize>()
                        .ok()
                        .and_then(|mib| mib.get().checked_mul(1024 * 1024))
                        .ok_or("--kv-offload-ram must be a positive, representable MiB budget")?,
                );
            }
            "--kv-offload-disk" => {
                let spec = value()?;
                let (dir, gib) = spec
                    .rsplit_once(':')
                    .filter(|(dir, _)| !dir.is_empty())
                    .ok_or("--kv-offload-disk must be <dir>:<budgetGiB>")?;
                let bytes = gib
                    .parse::<std::num::NonZeroU64>()
                    .ok()
                    .and_then(|n| n.get().checked_mul(1 << 30))
                    .ok_or("--kv-offload-disk requires a positive, representable GiB budget")?;
                cli.kv_offload_disk = Some((dir.into(), bytes));
            }
            "--compute" => {
                cli.compute = value()?;
                if !matches!(cli.compute.as_str(), "auto" | "blas" | "gpu" | "scalar") {
                    return Err("--compute must be auto, blas, gpu, or scalar".into());
                }
            }
            "--instances" => {
                cli.instances = value()?.parse().map_err(|_| "invalid --instances")?;
            }
            "--decode-batch-size" => {
                cli.decode_batch_size = value()?
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=MAX_INSTANCES).contains(n))
                    .ok_or_else(|| format!("--decode-batch-size must be in 1..={MAX_INSTANCES}"))?;
                cli.decode_batch_explicit = true;
            }
            "--independent-concurrency" => cli.independent_concurrency = true,
            "--detect-loops" => cli.detect_loops = true,
            "--vision" => {
                cli.vision = match value()?.as_str() {
                    "cpu" => vision::Mode::Cpu,
                    "gpu" => vision::Mode::Gpu,
                    _ => return Err("--vision must be cpu or gpu".into()),
                };
            }
            "--rope-scale" => {
                cli.rope_scale = Some(value()?.parse().map_err(|_| "invalid --rope-scale")?)
            }
            "--recurrent-state-dtype" => {
                cli.recurrent_fp16 = match value()?.as_str() {
                    "fp32" => false,
                    "fp16" => true,
                    _ => return Err("--recurrent-state-dtype must be fp32 or fp16".into()),
                }
            }
            "-mtp" | "--mtp" => cli.mtp = true,
            "--draft-model" => cli.draft_model = Some(value()?),
            "--draft-tokens" => {
                cli.draft_tokens = value()?.parse().map_err(|_| "invalid --draft-tokens")?;
                if cli.draft_tokens == 0 {
                    return Err("--draft-tokens must be > 0".into());
                }
            }
            "--prompt-lookup" => {
                cli.prompt_lookup_tokens =
                    value()?.parse().map_err(|_| "invalid --prompt-lookup")?;
            }
            _ => return Err(format!("unknown argument: {}", a)),
        }
    }
    if cli.model.is_empty() {
        print_usage();
        return Err("--model is required".into());
    }
    if cli.context_size == 0 || cli.context_size > MAX_CONTEXT_SIZE {
        return Err(format!(
            "--context-size must be in 1..={}",
            MAX_CONTEXT_SIZE
        ));
    }
    if cli.threads == 0 || cli.threads > MAX_THREADS {
        return Err(format!("--threads must be in 1..={}", MAX_THREADS));
    }
    if cli.max_tokens == 0 {
        return Err("--max-tokens must be > 0".into());
    }
    if cli.instances == 0 || cli.instances > MAX_INSTANCES {
        return Err(format!("--instances must be in 1..={}", MAX_INSTANCES));
    }
    if cli.draft_model.is_some()
        && (cli.mtp
            || cli.prompt_lookup_tokens != 0
            || cli.instances != 1
            || cli.decode_batch_explicit && cli.decode_batch_size > 1
            || cli.kv_cache_pages.is_some()
            || cli.vision != vision::Mode::Off
            || cli.draft_tokens > 3)
    {
        return Err("--draft-model requires one text-only instance, at most three draft tokens, and no MTP, prompt lookup, paged KV or cross-request batching".into());
    }
    if cli.rope_scale.is_some_and(|f| !f.is_finite() || f <= 0.0) {
        return Err("--rope-scale must be finite and > 0".into());
    }
    if cli.prompt_lookup_tokens > 3 {
        return Err("--prompt-lookup must be in 0..=3".into());
    }
    if cli.prompt_lookup_tokens > 0 && (!cli.mtp || cli.kv_cache_pages.is_some()) {
        return Err("--prompt-lookup requires --mtp and does not support paged KV".into());
    }
    if cli.kv_evict_quantum.is_some() && cli.kv_cache_pages.is_none() {
        return Err("--kv-evict-quantum requires --kv-cache-pages".into());
    }
    if cli.kv_offload_ram_bytes.is_some() && cli.kv_evict_quantum.is_none() {
        return Err("--kv-offload-ram requires --kv-evict-quantum and --kv-cache-pages".into());
    }
    if cli.kv_offload_disk.is_some() && cli.kv_evict_quantum.is_none() {
        return Err("--kv-offload-disk requires --kv-evict-quantum and --kv-cache-pages".into());
    }
    Ok(cli)
}

#[cfg(feature = "gpu-cuda")]
fn disk_fingerprint(cli: &Cli, model_digest: Option<[u8; 32]>) -> Result<Vec<u8>, String> {
    use candle_core::cuda_backend::cudarc::driver::sys;
    use std::{fs, io};
    let mut hash = crate::kv_fingerprint::Sha256::new();
    hash.field(b"exllama.rs persistent CUDA text KV layout and numerics v1");
    hash.field(&model_digest.ok_or("missing KV SSD checkpoint fingerprint")?);
    // Also fingerprint the executable to invalidate records on a rebuild
    // that changes numerics, even if the package version is unchanged.
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    let mut build = crate::kv_fingerprint::Sha256::new();
    io::copy(
        &mut fs::File::open(exe).map_err(|e| e.to_string())?,
        &mut build,
    )
    .map_err(|e| e.to_string())?;
    hash.field(&build.finish());
    let device = compute::device().ok_or("KV SSD fingerprint needs a CUDA device")?;
    let context = device
        .as_cuda_device()
        .map_err(|e| e.to_string())?
        .cuda_stream()
        .context()
        .clone();
    let (major, minor) = context.compute_capability().map_err(|e| e.to_string())?;
    let mut version = 0;
    // CUDA writes exactly one integer to a valid output pointer.
    unsafe { sys::cuDriverGetVersion(&mut version) }
        .result()
        .map_err(|e| e.to_string())?;
    hash.field(context.name().map_err(|e| e.to_string())?.as_bytes());
    hash.field(
        format!(
            "{major}.{minor}:{version}:{:?}:{:?}:{}:{}:{}:{}:{}",
            cli.gpu_weight_mode,
            cli.kv_cache_quant,
            cli.context_size,
            cli.prefill_batch_size,
            cli.threads,
            cli.mtp,
            cli.draft_tokens
        )
        .as_bytes(),
    );
    hash.field(&[u8::from(cli.recurrent_fp16)]);
    hash.field(&cli.rope_scale.map_or(0, f32::to_bits).to_le_bytes());
    let mut variables: Vec<_> = env::vars_os()
        .filter(|(k, _)| {
            ["EXLLAMA_", "EXL3_", "CUBLAS_", "CUDA_"]
                .into_iter()
                .any(|prefix| k.as_encoded_bytes().starts_with(prefix.as_bytes()))
        })
        .collect();
    variables.sort();
    for (key, value) in variables {
        hash.field(key.as_encoded_bytes());
        hash.field(value.as_encoded_bytes());
    }
    Ok(hash.finish().to_vec())
}

#[cfg(not(feature = "gpu-cuda"))]
fn disk_fingerprint(_: &Cli, _model_digest: Option<[u8; 32]>) -> Result<Vec<u8>, String> {
    Err("--kv-offload-disk requires the gpu-cuda feature".into())
}

fn load_external_draft(
    cli: &Cli,
    path: &str,
    tokenizer: &str,
    vocab: usize,
) -> Result<model::Model, String> {
    let draft_tokenizer = model::checkpoint_dir(std::path::Path::new(path)).join("tokenizer.json");
    let target_bytes = std::fs::read(tokenizer).map_err(|e| format!("read {tokenizer}: {e}"))?;
    let draft_bytes = std::fs::read(&draft_tokenizer)
        .map_err(|e| format!("read {}: {e}", draft_tokenizer.display()))?;
    if target_bytes != draft_bytes {
        return Err("draft tokenizer.json must be byte-identical to the target tokenizer".into());
    }
    let draft = model::load_with_kv(
        path,
        cli.context_size,
        cli.threads,
        &cli.weight_mode,
        cli.gpu_weight_mode,
        kv_cache_quant::Mode::Fp16,
        None,
        false,
        None,
        vision::Mode::Off,
        cli.rope_scale,
        false,
    )?;
    if draft.vocab_size != vocab {
        return Err("draft and target checkpoint vocab sizes differ".into());
    }
    Ok(draft.decoder)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let cli = match parse_cli(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::FAILURE;
        }
    };

    // Start the matmul worker pool and select the compute backend. Both use
    // the configured thread count so the auto probe measures the real setup.
    threadpool::init(cli.threads);
    compute::init(&cli.compute, cli.threads);
    if let Err(e) = model::validate_kv_cache_quant(cli.kv_cache_quant) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }

    // Device detection is initialized by compute::init, not argument parsing.
    if cli.vision == vision::Mode::Gpu {
        #[cfg(feature = "gpu")]
        let available = compute::device().is_some();
        #[cfg(not(feature = "gpu"))]
        let available = false;
        if !available {
            eprintln!(
                "error: --vision gpu requires a CUDA or Metal device and matching build feature"
            );
            return ExitCode::FAILURE;
        }
    }

    #[cfg(feature = "hf-chat-template")]
    let checkpoint_template = match chat_template::CheckpointTemplate::load(model::checkpoint_dir(
        std::path::Path::new(&cli.model),
    )) {
        Ok(template) => template,
        Err(e) => {
            eprintln!("error: failed to load checkpoint chat template: {e}");
            return ExitCode::FAILURE;
        }
    };

    // Load model.
    eprintln!("[init] loading model: {}", cli.model);
    let model = match model::load_with_kv(
        &cli.model,
        cli.context_size,
        cli.threads,
        &cli.weight_mode,
        cli.gpu_weight_mode,
        cli.kv_cache_quant,
        cli.kv_cache_pages.map(NonZeroUsize::get),
        cli.kv_offload_disk.is_some(),
        cli.mtp.then_some(cli.draft_tokens),
        cli.vision,
        cli.rope_scale,
        cli.recurrent_fp16,
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: failed to load model: {}", e);
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "[init] architecture={} layers={} hidden={} vocab={} ctx={}",
        model.architecture, model.num_layers, model.hidden_size, model.vocab_size, cli.context_size
    );

    // Load tokenizer.
    let tok_path = cli.tokenizer.clone().unwrap_or_else(|| {
        // Default: tokenizer.json next to the model/shard.
        model::checkpoint_dir(std::path::Path::new(&cli.model))
            .join("tokenizer.json")
            .to_string_lossy()
            .into_owned()
    });
    let tokenizer = match tokenizer::Tokenizer::load(&tok_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: failed to load tokenizer from {}: {}", tok_path, e);
            return ExitCode::FAILURE;
        }
    };
    let draft = if let Some(path) = &cli.draft_model {
        match load_external_draft(&cli, path, &tok_path, model.vocab_size) {
            Ok(draft) => Some(draft),
            Err(e) => {
                eprintln!("error: failed to load external draft model: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    let eos = model.decoder.eos_token_ids();
    if !eos.is_empty() {
        eprintln!("[init] eos_token_id from config: {eos:?}");
    }
    eprintln!("[init] tokenizer loaded (vocab={})", tokenizer.vocab_size());

    let name = cli.name.clone().unwrap_or_else(|| {
        std::path::Path::new(&cli.model)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "model".into())
    });

    eprintln!("[init] decoding instances: {}", cli.instances);
    let disk_model_digest = model.disk_model_digest;
    let mut engine = Engine::new_with_instances(
        model.decoder,
        tokenizer,
        name.clone(),
        cli.max_tokens,
        model.default_enable_thinking,
        cli.instances,
    );
    engine.set_prefill_batch_size(cli.prefill_batch_size);
    if let Some(draft) = draft {
        if let Err(e) = engine.enable_external_draft(draft, cli.draft_tokens) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        eprintln!("[init] external AR drafting enabled");
    }
    if cli.detect_loops {
        engine.enable_loop_detection();
    }
    engine.set_prompt_lookup_tokens(cli.prompt_lookup_tokens);
    if cli.prompt_lookup_tokens != 0 {
        eprintln!(
            "[init] prompt-lookup speculation enabled (up to {} proposals per round)",
            cli.prompt_lookup_tokens
        );
    }
    if let Some(quantum) = cli.kv_evict_quantum {
        if let Err(e) = engine.enable_kv_replay(quantum) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        eprintln!("[init] paged KV replay eviction enabled (up to {quantum} tokens per turn when contended)");
    }
    if let Some(bytes) = cli.kv_offload_ram_bytes {
        engine.set_kv_offload_ram(bytes);
        eprintln!(
            "[init] pinned KV offload limit: {} MiB",
            bytes / (1024 * 1024)
        );
    }
    if let Some((dir, bytes)) = &cli.kv_offload_disk {
        if let Err(e) = disk_fingerprint(&cli, disk_model_digest)
            .and_then(|fingerprint| engine.set_kv_offload_disk(dir, *bytes, fingerprint))
        {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        eprintln!(
            "[init] KV SSD enabled: {} ({} GiB)",
            dir.display(),
            bytes >> 30
        );
    }
    eprintln!("[init] prefill batch size: {}", cli.prefill_batch_size);
    if cli.instances > 1 {
        // G1.4 gate: batched decode is a measured win only on GPU backends
        // (packed 1.79x/1.73x vs independent concurrency); the CPU reference
        // profile lost in two campaigns (0.80x/0.94x on 2026-12-04,
        // 0.84x/0.94x on 2026-12-12). Native-CPU servers therefore default
        // to independent concurrency unless --decode-batch-size is explicit.
        #[cfg(feature = "gpu")]
        let on_gpu = matches!(compute::backend(), compute::Backend::Gpu);
        #[cfg(not(feature = "gpu"))]
        let on_gpu = false;
        let batch_eligible = !cli.independent_concurrency
            && cli.decode_batch_size > 1
            && (cli.decode_batch_explicit || on_gpu);
        if !batch_eligible {
            eprintln!("[init] independent concurrency enabled");
        } else if engine.enable_decode_batching(cli.decode_batch_size) {
            let width = cli.decode_batch_size.min(cli.instances);
            eprintln!("[init] cross-request decode batching enabled (max {width} requests)");
        } else {
            eprintln!("[init] decode batching unavailable; using independent concurrency");
        }
    }
    #[cfg(feature = "hf-chat-template")]
    let engine = if let Some(template) = checkpoint_template {
        eprintln!("[init] using checkpoint chat template");
        engine.with_chat_template(template)
    } else {
        engine
    };

    let addr = format!("{}:{}", cli.host, cli.port);
    let listener = match addr
        .to_socket_addrs()
        .ok()
        .and_then(|mut it| it.next())
        .and_then(|a| TcpListener::bind(a).ok())
    {
        Some(l) => l,
        None => {
            eprintln!("error: failed to bind {}", addr);
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "[init] serving OpenAI API on http://{}  (model: {})",
        addr, name
    );

    let engine = std::sync::Arc::new(engine);
    http::serve(listener, move |stream, req| route(stream, req, &engine));

    ExitCode::SUCCESS
}

pub(crate) fn route(
    mut stream: std::net::TcpStream,
    req: Request,
    engine: &std::sync::Arc<Engine>,
) {
    let method = req.method.clone();
    let path = req.path.clone();

    // CORS preflight.
    if method == "OPTIONS" {
        respond(&mut stream, 204, "application/json", "");
        return;
    }

    match (method.as_str(), path.as_str()) {
        ("GET", "/v1/models") | ("GET", "/models") => {
            let body = models_json(engine);
            respond(&mut stream, 200, "application/json", &body);
        }
        ("GET", "/health") | ("GET", "/") => {
            respond(&mut stream, 200, "application/json", "{\"status\":\"ok\"}");
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            handle_chat(stream, req, engine);
        }
        ("POST", "/v1/completions") | ("POST", "/completions") => {
            handle_completions(stream, req, engine);
        }
        _ => {
            let (status, body) = json_error(
                404,
                &format!("unknown route {} {}", method, path),
                "invalid_request_error",
            );
            respond(&mut stream, status, "application/json", &body);
        }
    }
}

fn models_json(engine: &Engine) -> String {
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as f64)
        .unwrap_or(0.0);
    json::object([
        ("object".into(), json::Json::String("list".into())),
        (
            "data".into(),
            json::Json::Array(vec![json::object([
                ("id".into(), json::Json::String(engine.model_name.clone())),
                ("object".into(), json::Json::String("model".into())),
                ("created".into(), json::Json::from(created)),
                ("owned_by".into(), json::Json::String("exllama.rs".into())),
            ])]),
        ),
    ])
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_batch_size_defaults_to_32_and_validates_range() {
        assert_eq!(parse_cli(&args(&[])).unwrap().prefill_batch_size.get(), 32);
        for (raw, expected) in [("1", 1), ("128", 128), ("2048", 2048)] {
            let cli = parse_cli(&args(&["--prefill-batch-size", raw])).unwrap();
            assert_eq!(cli.prefill_batch_size.get(), expected);
        }
        for invalid in ["0", "2049", "-1", "abc"] {
            assert!(parse_cli(&args(&["--prefill-batch-size", invalid])).is_err());
        }
        assert!(parse_cli(&args(&["--prefill-batch-size"])).is_err());
    }

    #[test]
    fn decode_batch_size_defaults_to_8_and_validates_range() {
        let default = parse_cli(&args(&[])).unwrap();
        assert_eq!(default.decode_batch_size, 8);
        assert!(!default.decode_batch_explicit);
        for (raw, expected) in [("1", 1), ("4", 4), ("64", 64)] {
            let cli = parse_cli(&args(&["--decode-batch-size", raw])).unwrap();
            assert_eq!(cli.decode_batch_size, expected);
            assert!(
                cli.decode_batch_explicit,
                "{raw} must mark the flag explicit"
            );
        }
        for invalid in ["0", "65", "-1", "abc"] {
            assert!(parse_cli(&args(&["--decode-batch-size", invalid])).is_err());
        }
        assert!(parse_cli(&args(&["--decode-batch-size"])).is_err());
    }

    fn args(rest: &[&str]) -> Vec<String> {
        let mut a = vec!["prog".to_string(), "-m".to_string(), "model".to_string()];
        a.extend(rest.iter().map(|s| s.to_string()));
        a
    }

    #[test]
    fn cli_rejects_zero_sizes() {
        assert!(parse_cli(&args(&["-c", "0"])).is_err());
        assert!(parse_cli(&args(&["--threads", "0"])).is_err());
        assert!(parse_cli(&args(&["--max-tokens", "0"])).is_err());
    }

    #[test]
    fn cli_paging_requires_a_pool_for_eviction() {
        let cli = parse_cli(&args(&[
            "--kv-cache-pages",
            "32",
            "--kv-evict-quantum",
            "16",
        ]))
        .unwrap();
        assert_eq!(cli.kv_cache_pages.unwrap().get(), 32);
        assert_eq!(cli.kv_evict_quantum.unwrap().get(), 16);
        let paged = parse_cli(&args(&["--kv-cache-pages", "64"])).unwrap();
        assert_eq!(paged.kv_cache_pages.unwrap().get(), 64);
        assert!(paged.kv_evict_quantum.is_none());
        assert!(parse_cli(&args(&["--kv-evict-quantum", "16"]))
            .err()
            .unwrap()
            .contains("requires --kv-cache-pages"));

        for flag in ["--kv-cache-pages", "--kv-evict-quantum"] {
            for invalid in ["0", "-1", "abc"] {
                assert!(parse_cli(&args(&["--kv-cache-pages", "32", flag, invalid])).is_err());
            }
            assert!(parse_cli(&args(&["--kv-cache-pages", "32", flag])).is_err());
        }
        let default = parse_cli(&args(&[])).unwrap();
        assert_eq!(
            (default.kv_cache_pages, default.kv_evict_quantum),
            (None, None)
        );
    }

    #[test]
    fn cli_ram_offload_needs_replay_and_checks_mib_budget() {
        let cli = parse_cli(&args(&[
            "--kv-cache-pages",
            "16",
            "--kv-evict-quantum",
            "8",
            "--kv-offload-ram",
            "64",
        ]))
        .unwrap();
        assert_eq!(cli.kv_offload_ram_bytes, Some(64 * 1024 * 1024));
        assert!(parse_cli(&args(&["--kv-cache-pages", "16", "--kv-offload-ram", "64"])).is_err());
        for invalid in ["0", "-1", &usize::MAX.to_string()] {
            assert!(parse_cli(&args(&[
                "--kv-cache-pages",
                "16",
                "--kv-evict-quantum",
                "8",
                "--kv-offload-ram",
                invalid
            ]))
            .is_err());
        }
        assert!(parse_cli(&args(&[]))
            .unwrap()
            .kv_offload_ram_bytes
            .is_none());
    }

    #[test]
    fn cli_disk_offload_accepts_drive_paths_and_rejects_bad_budgets() {
        let cli = parse_cli(&args(&[
            "--kv-cache-pages",
            "16",
            "--kv-evict-quantum",
            "8",
            "--kv-offload-disk",
            r"D:\cache:2",
        ]))
        .unwrap();
        assert_eq!(cli.kv_offload_disk, Some((r"D:\cache".into(), 2 << 30)));
        assert!(parse_cli(&args(&[
            "--kv-cache-pages",
            "16",
            "--kv-offload-disk",
            "cache:2"
        ]))
        .is_err());
        for invalid in [
            "cache",
            "cache:0",
            ":2",
            "cache:-1",
            &format!("cache:{}", u64::MAX),
        ] {
            assert!(parse_cli(&args(&[
                "--kv-cache-pages",
                "16",
                "--kv-evict-quantum",
                "8",
                "--kv-offload-disk",
                invalid
            ]))
            .is_err());
        }
    }

    #[test]
    fn cli_parses_rope_scale_and_rejects_non_positive() {
        let cli = parse_cli(&args(&["--model", "m", "--rope-scale", "2"])).unwrap();
        assert_eq!(cli.rope_scale, Some(2.0));
        assert!(parse_cli(&args(&["--model", "m", "--rope-scale", "0"])).is_err());
        assert!(parse_cli(&args(&["--model", "m", "--rope-scale", "x"])).is_err());
    }

    #[test]
    fn cli_parses_kv_cache_quant_and_rejects_incompatible_modes() {
        use kv_cache_quant::Mode;
        let parse = |value: &str| parse_cli(&args(&["--kv-cache-quant", value]));
        for cli in [parse_cli(&args(&[])).unwrap(), parse("fp16").unwrap()] {
            assert_eq!(cli.kv_cache_quant, Mode::Fp16);
            assert!(model::validate_kv_cache_quant(cli.kv_cache_quant).is_ok());
        }
        for width in 2..=8 {
            let short = parse(&width.to_string()).unwrap().kv_cache_quant;
            let pair = parse(&format!("{width}:{width}")).unwrap().kv_cache_quant;
            assert_eq!(short, pair);
            #[cfg(not(feature = "gpu-cuda"))]
            assert!(model::validate_kv_cache_quant(pair)
                .unwrap_err()
                .contains("CUDA"));
        }
        let Mode::Quantized { k, v } = parse("2:8").unwrap().kv_cache_quant else {
            panic!("expected a quantized mode");
        };
        assert_ne!(k, v);
        assert_eq!(
            parse("8:2").unwrap().kv_cache_quant,
            Mode::Quantized { k: v, v: k }
        );
        for invalid in [
            "1", "9", "2:9", "1:8", "2:", ":4", "4:4:4", "f16", "+4", " 4",
        ] {
            assert!(parse(invalid).is_err(), "accepted {invalid:?}");
        }
        assert!(parse_cli(&args(&["--kv-cache-quant"])).is_err());
        let cli = parse_cli(&args(&["--kv-cache-quant", "4:6", "--mtp"])).unwrap();
        assert_eq!(cli.kv_cache_quant, "4:6".parse().unwrap());
        assert!(cli.mtp);
    }

    #[test]
    fn cli_parses_gpu_weight_mode() {
        let default = parse_cli(&args(&[])).unwrap().gpu_weight_mode;
        assert!(default.packed(true));
        assert!(!default.packed(false));
        let packed = parse_cli(&args(&["--gpu-weight-mode", "packed"]))
            .unwrap()
            .gpu_weight_mode;
        assert_eq!(packed, GpuWeightMode::Packed);
        assert!(packed.packed(true));
        let folded = parse_cli(&args(&["--gpu-weight-mode", "f16"]))
            .unwrap()
            .gpu_weight_mode;
        assert_eq!(folded, GpuWeightMode::FoldedF16);
        assert!(!folded.packed(true));
        assert!(parse_cli(&args(&["--gpu-weight-mode", "q8"])).is_err());
    }

    #[test]
    fn cli_parses_instance_count() {
        let cli = parse_cli(&args(&["--instances", "4"])).unwrap();
        assert_eq!(cli.instances, 4);
        assert!(!cli.independent_concurrency);
        let cli = parse_cli(&args(&["--independent-concurrency", "--instances", "4"])).unwrap();
        assert_eq!(cli.instances, 4);
        assert!(cli.independent_concurrency);
        assert!(parse_cli(&args(&["--instances", "0"])).is_err());
        assert!(parse_cli(&args(&["--instances", "999"])).is_err());
    }

    #[test]
    fn cli_rejects_oversized_sizes() {
        // Without an upper bound these values overflow KV-cache/thread
        // allocations with a confusing panic instead of a clear CLI error.
        assert!(parse_cli(&args(&["-c", "999999999999"])).is_err());
        assert!(parse_cli(&args(&["--threads", "999999"])).is_err());
    }

    #[test]
    fn cli_accepts_valid_options() {
        let cli = parse_cli(&args(&["-c", "1024", "--weight-mode", "f16"])).unwrap();
        assert_eq!(cli.context_size, 1024);
        assert_eq!(cli.weight_mode, "f16");
        assert_eq!(cli.compute, "auto");
    }

    #[test]
    fn cli_parses_vision_modes() {
        assert_eq!(parse_cli(&args(&[])).unwrap().vision, vision::Mode::Off);
        assert_eq!(
            parse_cli(&args(&["--vision", "cpu"])).unwrap().vision,
            vision::Mode::Cpu
        );
        // Parsing does not probe hardware. Startup checks availability after
        // initializing compute, including in a CPU-only build.
        assert_eq!(
            parse_cli(&args(&["--vision", "gpu"])).unwrap().vision,
            vision::Mode::Gpu
        );
        assert!(parse_cli(&args(&["--vision", "auto"])).is_err());
    }

    #[test]
    fn cli_configures_mtp_draft_tokens() {
        assert!(!parse_cli(&args(&[])).unwrap().mtp);
        let cli = parse_cli(&args(&["-mtp"])).unwrap();
        assert!(cli.mtp);
        assert_eq!(cli.draft_tokens, 3);
        let cli = parse_cli(&args(&["--mtp", "--draft-tokens", "5"])).unwrap();
        assert!(cli.mtp);
        assert_eq!(cli.draft_tokens, 5);
        assert!(parse_cli(&args(&["-mtp", "--draft-tokens", "0"])).is_err());
    }

    #[test]
    fn cli_guards_external_draft_configuration() {
        assert_eq!(
            parse_cli(&args(&["--draft-model", "small"]))
                .unwrap()
                .draft_model
                .as_deref(),
            Some("small")
        );
        for extra in [
            vec!["--mtp"],
            vec!["--instances", "2"],
            vec!["--decode-batch-size", "2"],
            vec!["--vision", "cpu"],
            vec!["--kv-cache-pages", "8"],
            vec!["--draft-tokens", "4"],
        ] {
            let mut options = vec!["--draft-model", "small"];
            options.extend(extra);
            assert!(parse_cli(&args(&options)).is_err());
        }
    }

    #[test]
    fn cli_enables_loop_detection() {
        assert!(!parse_cli(&args(&[])).unwrap().detect_loops);
        assert!(parse_cli(&args(&["--detect-loops"])).unwrap().detect_loops);
    }

    #[test]
    fn cli_configures_prompt_lookup_and_requires_mtp() {
        assert_eq!(parse_cli(&args(&[])).unwrap().prompt_lookup_tokens, 0);
        let cli = parse_cli(&args(&["--mtp", "--prompt-lookup", "3"])).unwrap();
        assert_eq!(cli.prompt_lookup_tokens, 3);
        assert!(parse_cli(&args(&["--mtp", "--prompt-lookup", "4"])).is_err());
        assert!(parse_cli(&args(&["--prompt-lookup", "4"])).is_err());
        assert!(parse_cli(&args(&["--mtp", "--prompt-lookup", "x"])).is_err());
    }
}
