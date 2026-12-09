//! Dense Qwen-family image encoder (Qwen3-VL / Qwen3.5 / Qwen4 towers share
//! this config-driven design, as upstream's Qwen3VLVisionModel does). Patches
//! are in spatial merger order.
use crate::exl3::VisionWeights;
use crate::json::Json;
use crate::tensor::Matrix;
use std::io::Cursor;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    Cpu,
    Gpu,
}

pub(crate) const IMAGE_MARKER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// Deepstack tap vectors: `[layer][token][hidden]`.
type DeepstackTaps = Vec<Vec<Vec<f32>>>;

pub(crate) struct ImageEmbedding {
    pub rows: Vec<Vec<f32>>,
    pub width: usize,
    pub height: usize,
    /// Deepstack taps in `deepstack_visual_indexes` order: `[layer][token]`
    /// rows of `out_hidden_size` floats. Empty when the tower has none.
    pub deepstack: DeepstackTaps,
}

struct Config {
    hidden: usize,
    heads: usize,
    depth: usize,
    intermediate: usize,
    out: usize,
    patch: usize,
    temporal: usize,
    merge: usize,
    pos_side: usize,
    mean: [f32; 3],
    std: [f32; 3],
    min_pixels: usize,
    max_pixels: usize,
    approximate_gelu: bool,
    split_qkv: Vec<bool>,
    marker_ids: [u32; 3],
    deepstack: Vec<usize>,
}

impl Config {
    fn load(config: &Json, dir: &Path, text_hidden: usize) -> Result<Self, String> {
        let v = config.get("vision_config").ok_or("missing vision_config")?;
        if let Some(model_type) = v.get("model_type").and_then(Json::as_str) {
            const FAMILY: [&str; 12] = [
                "qwen3_vl",
                "qwen3_vl_moe",
                "qwen3_5",
                "qwen3_5_moe",
                "qwen3_5_vision",
                "qwen3_5_moe_vision",
                "qwen4_exp",
                "qwen4_exp_vision",
                "qwen4",
                "qwen4_vision",
                "qwen4_moe",
                "qwen4_moe_vision",
            ];
            if !FAMILY.contains(&model_type) {
                return Err(format!("unsupported vision model_type {model_type}"));
            }
        }
        let deepstack = match v.get("deepstack_visual_indexes") {
            None => Vec::new(),
            Some(values) => values
                .as_array()
                .ok_or("invalid vision_config.deepstack_visual_indexes")?
                .iter()
                .map(|x| crate::json::as_usize(x).ok_or("invalid deepstack visual index"))
                .collect::<Result<Vec<usize>, &str>>()?,
        };
        let mut sorted = deepstack.clone();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.len() != deepstack.len() {
            return Err("duplicate deepstack visual index".into());
        }
        let size = |name| {
            v.get(name)
                .and_then(crate::json::as_usize)
                .filter(|x| (1..=65536).contains(x))
                .ok_or_else(|| format!("invalid vision_config.{name}"))
        };
        if v.get("in_channels")
            .and_then(crate::json::as_usize)
            .is_some_and(|n| n != 3)
        {
            return Err("vision tower requires three input channels".into());
        }
        let positions = size("num_position_embeddings")?;
        let pos_side = positions.isqrt();
        let hidden = size("hidden_size")?;
        let heads = size("num_heads")?;
        let out = size("out_hidden_size")?;
        let patch = size("patch_size")?;
        let merge = size("spatial_merge_size")?;
        let temporal = size("temporal_patch_size")?;
        let depth = size("depth")?;
        if pos_side * pos_side != positions
            || !hidden.is_multiple_of(heads * 4)
            || out != text_hidden
            || patch > 64
            || merge > 8
            || temporal > 8
        {
            return Err("incompatible Qwen vision dimensions".into());
        }
        if deepstack.iter().any(|&d| d >= depth) {
            return Err("deepstack visual index outside the tower depth".into());
        }
        let file = dir.join("preprocessor_config.json");
        let prep = match std::fs::read_to_string(&file) {
            Ok(raw) => {
                Some(crate::json::parse(&raw).map_err(|e| format!("{}: {e}", file.display()))?)
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => return Err(format!("{}: {error}", file.display())),
        };
        let channels = |name, default| -> Result<[f32; 3], String> {
            let Some(values) = prep.as_ref().and_then(|p| p.get(name)) else {
                return Ok(default);
            };
            let values = values
                .as_array()
                .filter(|v| v.len() == 3)
                .ok_or_else(|| format!("invalid vision preprocessor {name}"))?;
            let mut out = [0.0; 3];
            for (dst, src) in out.iter_mut().zip(values) {
                *dst = src
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| format!("invalid vision preprocessor {name}"))?
                    as f32;
            }
            Ok(out)
        };
        let mean = channels("image_mean", [0.5; 3])?;
        let std = channels("image_std", [0.5; 3])?;
        if std.iter().any(|&v| v <= 0.0 || !v.is_finite()) || mean.iter().any(|v| !v.is_finite()) {
            return Err("invalid vision image normalization".into());
        }
        let pixels = prep.as_ref().and_then(|p| p.get("size"));
        Ok(Self {
            hidden,
            heads,
            depth,
            intermediate: size("intermediate_size")?,
            out,
            patch,
            temporal,
            merge,
            pos_side,
            mean,
            std,
            min_pixels: pixels
                .and_then(|s| s.get("shortest_edge"))
                .and_then(crate::json::as_usize)
                .unwrap_or(56 * 56),
            max_pixels: pixels
                .and_then(|s| s.get("longest_edge"))
                .and_then(crate::json::as_usize)
                .unwrap_or(1280 * 28 * 28),
            split_qkv: Vec::new(),
            marker_ids: [
                ("vision_start_token_id", 151652),
                ("image_token_id", 151655),
                ("vision_end_token_id", 151653),
            ]
            .map(|(key, default)| {
                config
                    .get(key)
                    .and_then(crate::json::as_usize)
                    .and_then(|i| u32::try_from(i).ok())
                    .unwrap_or(default)
            }),
            approximate_gelu: match v
                .get("hidden_act")
                .and_then(Json::as_str)
                .unwrap_or("gelu_pytorch_tanh")
            {
                "gelu_pytorch_tanh" | "gelu_new" => true,
                "gelu" => false,
                act => return Err(format!("unsupported vision activation {act}")),
            },
            deepstack,
        })
    }

    fn patch_width(&self) -> usize {
        3 * self.temporal * self.patch * self.patch
    }

    fn merged_width(&self) -> usize {
        self.hidden * self.merge * self.merge
    }

    fn validate_weights(&mut self, weights: &VisionWeights) -> Result<(), String> {
        let shape = |key: &str| {
            weights
                .linears
                .get(key)
                .map(|w| (w.out_features(), w.in_features()))
                .or_else(|| {
                    weights
                        .matrices
                        .get(key)
                        .or_else(|| weights.matrices.get(&format!("{key}.weight")))
                        .map(|w| (w.rows, w.cols))
                })
        };
        let matrix = |key: &str, rows: usize, cols: usize| {
            let actual = shape(key);
            let fits = |have, want: usize| have == want || have == want.next_multiple_of(128);
            if actual.is_some_and(|(r, c)| fits(r, rows) && fits(c, cols)) {
                Ok(())
            } else {
                Err(format!("missing or incompatible vision tensor {key}, expected {rows}x{cols}, got {actual:?}"))
            }
        };
        let bias = |key: &str, width: usize, required: bool| match weights.vectors.get(key) {
            Some(x)
                if x.len() == width || (!required && x.len() == width.next_multiple_of(128)) =>
            {
                Ok(())
            }
            None if !required => Ok(()),
            _ => Err(format!("missing or incompatible vision tensor {key}")),
        };
        let linear = |key: &str, rows, cols| {
            matrix(key, rows, cols)?;
            bias(&format!("{key}.bias"), rows, false)
        };
        let norm = |key: &str| {
            bias(&format!("{key}.weight"), self.hidden, true)?;
            bias(&format!("{key}.bias"), self.hidden, true)
        };
        linear("patch_embed.proj", self.hidden, self.patch_width())?;
        if weights
            .matrices
            .get("pos_embed.weight")
            .map(|w| (w.rows, w.cols))
            != Some((self.pos_side * self.pos_side, self.hidden))
        {
            return Err("missing or incompatible vision positional embedding".into());
        }
        for i in 0..self.depth {
            let p = format!("blocks.{i}");
            norm(&format!("{p}.norm1"))?;
            let projections = ["q_proj", "k_proj", "v_proj"].map(|part| format!("{p}.attn.{part}"));
            let split = projections.iter().all(|key| shape(key).is_some());
            self.split_qkv.push(split);
            if split {
                for key in projections {
                    linear(&key, self.hidden, self.hidden)?;
                }
            } else {
                linear(&format!("{p}.attn.qkv"), 3 * self.hidden, self.hidden)?;
            }
            linear(&format!("{p}.attn.proj"), self.hidden, self.hidden)?;
            norm(&format!("{p}.norm2"))?;
            linear(
                &format!("{p}.mlp.linear_fc1"),
                self.intermediate,
                self.hidden,
            )?;
            linear(
                &format!("{p}.mlp.linear_fc2"),
                self.hidden,
                self.intermediate,
            )?;
        }
        norm("merger.norm")?;
        let merged = self.merged_width();
        linear("merger.linear_fc1", merged, merged)?;
        for k in 0..self.deepstack.len() {
            let prefix = format!("deepstack_merger_list.{k}");
            // Deepstack mergers LayerNorm after the spatial shuffle.
            bias(&format!("{prefix}.norm.weight"), merged, true)?;
            bias(&format!("{prefix}.norm.bias"), merged, true)?;
            linear(&format!("{prefix}.linear_fc1"), merged, merged)?;
            linear(&format!("{prefix}.linear_fc2"), self.out, merged)?;
        }
        linear("merger.linear_fc2", self.out, merged)
    }

    fn patches(&self, url: &str, max_tokens: usize) -> Result<Patches, String> {
        let (header, bytes) = url
            .split_once(',')
            .ok_or("expected a base64 PNG or JPEG data URL")?;
        let format = match header {
            "data:image/png;base64" => image::ImageFormat::Png,
            "data:image/jpeg;base64" => image::ImageFormat::Jpeg,
            _ => return Err("expected a base64 PNG or JPEG data URL".into()),
        };
        let bytes = base64::decode(bytes).map_err(|_| "invalid base64 image data")?;
        let mut reader = image::ImageReader::with_format(Cursor::new(bytes), format);
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(8192);
        limits.max_image_height = Some(8192);
        limits.max_alloc = Some(96 << 20);
        reader.limits(limits);
        let rgb = matte_rgb(&reader.decode().map_err(|e| format!("invalid image: {e}"))?);
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        let factor = self.patch * self.merge;
        let token_area = factor * factor;
        // Bound full-attention work and activation storage for API requests.
        let token_limit = max_tokens.min(4096 / (self.merge * self.merge));
        let max_pixels = self.max_pixels.min(token_limit * token_area);
        if w == 0 || h == 0 || w.max(h) > 200 * w.min(h) || max_pixels < token_area {
            return Err("image aspect ratio or token budget is out of range".into());
        }
        let min_pixels = self.min_pixels.min(max_pixels);
        let (h, w) = resize_grid(h, w, factor, min_pixels, max_pixels);
        let rgb = image::imageops::resize(
            &rgb,
            w as u32,
            h as u32,
            image::imageops::FilterType::CatmullRom,
        );
        let grid_h = h / self.patch;
        let grid_w = w / self.patch;
        let coords: Vec<_> = (0..grid_h / self.merge)
            .flat_map(|y| {
                (0..grid_w / self.merge).flat_map(move |x| {
                    (0..self.merge).flat_map(move |dy| {
                        (0..self.merge).map(move |dx| (y * self.merge + dy, x * self.merge + dx))
                    })
                })
            })
            .collect();

        let mut values = Vec::with_capacity(coords.len() * self.patch_width());
        for &(y, x) in &coords {
            for c in 0..3 {
                // A still image is repeated along the temporal patch axis.
                for _ in 0..self.temporal {
                    for dy in 0..self.patch {
                        for dx in 0..self.patch {
                            let pixel = rgb.get_pixel(
                                (x * self.patch + dx) as u32,
                                (y * self.patch + dy) as u32,
                            )[c];
                            values.push((pixel as f32 / 255.0 - self.mean[c]) / self.std[c]);
                        }
                    }
                }
            }
        }
        let p = (self.pos_side - 1) as f32;
        let mut positions = Vec::with_capacity(coords.len());
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        let quarter = self.hidden / self.heads / 4;
        for (y, x) in coords {
            let fy = p * y as f32 / grid_h.saturating_sub(1).max(1) as f32;
            let fx = p * x as f32 / grid_w.saturating_sub(1).max(1) as f32;
            let (y0, x0) = (fy.floor() as usize, fx.floor() as usize);
            let (y1, x1) = (
                (y0 + 1).min(self.pos_side - 1),
                (x0 + 1).min(self.pos_side - 1),
            );
            let (dy, dx) = (fy.fract(), fx.fract());
            positions.push([
                (y0 * self.pos_side + x0, (1.0 - dy) * (1.0 - dx)),
                (y0 * self.pos_side + x1, (1.0 - dy) * dx),
                (y1 * self.pos_side + x0, dy * (1.0 - dx)),
                (y1 * self.pos_side + x1, dy * dx),
            ]);
            for pos in [y, x] {
                for d in 0..quarter {
                    let (s, c) =
                        (pos as f32 / 10000.0f32.powf(d as f32 / quarter as f32)).sin_cos();
                    cos.push(c);
                    sin.push(s);
                }
            }
        }
        Ok(Patches {
            values,
            positions,
            cos,
            sin,
            width: grid_w / self.merge,
            height: grid_h / self.merge,
        })
    }
}

/// Composite any transparency onto white and drop the alpha channel, matching
/// upstream's `convert_to_rgb`. Opaque pixels pass through unchanged. The
/// resize filter stays `CatmullRom`: the `image` crate has no bicubic, and
/// Catmull-Rom is its cubic kernel (upstream uses PIL bicubic, resample=3).
fn matte_rgb(img: &image::DynamicImage) -> image::RgbImage {
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut out = image::RgbImage::new(w, h);
    for (src, dst) in rgba.pixels().zip(out.pixels_mut()) {
        let [r, g, b, a] = src.0;
        dst.0 = if a == 255 {
            [r, g, b]
        } else {
            let af = a as f32 / 255.0;
            let blend = |c: u8| (c as f32 * af + 255.0 * (1.0 - af)).round() as u8;
            [blend(r), blend(g), blend(b)]
        };
    }
    out
}

fn resize_grid(h: usize, w: usize, factor: usize, min: usize, max: usize) -> (usize, usize) {
    let round = |v| (v as f64 / factor as f64).round().max(1.0) as usize;
    let (mut y, mut x) = (round(h), round(w));
    let area = factor * factor;
    if y * x * area > max {
        let scale = (max as f64 / (h * w) as f64).sqrt() / factor as f64;
        y = (h as f64 * scale).floor().max(1.0) as usize;
        x = (w as f64 * scale).floor().max(1.0) as usize;
    } else if y * x * area < min {
        let scale = (min as f64 / (h * w) as f64).sqrt() / factor as f64;
        y = (h as f64 * scale).ceil().max(1.0) as usize;
        x = (w as f64 * scale).ceil().max(1.0) as usize;
    }
    let budget = max / area;
    y = y.min(budget);
    x = x.min(budget / y);
    (y * factor, x * factor)
}

struct Patches {
    values: Vec<f32>,
    positions: Vec<[(usize, f32); 4]>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    width: usize,
    height: usize,
}

pub(crate) struct Vision {
    cfg: Config,
    backend: Backend,
}

enum Backend {
    Cpu(VisionWeights),
    #[cfg(feature = "gpu")]
    Gpu(DeviceWeights),
}

impl Vision {
    pub(crate) fn load(
        mode: Mode,
        weights: VisionWeights,
        config: &Json,
        dir: &Path,
        hidden: usize,
        #[cfg_attr(not(feature = "gpu"), allow(unused_variables))] packed: bool,
    ) -> Result<Option<Self>, String> {
        if mode == Mode::Off {
            return Ok(None);
        }
        let mut cfg = Config::load(config, dir, hidden)?;
        cfg.validate_weights(&weights)?;
        let backend = if mode == Mode::Cpu {
            Backend::Cpu(weights)
        } else {
            #[cfg(feature = "gpu")]
            {
                let dev = crate::compute::device()
                    .ok_or("--vision gpu requires an available CUDA or Metal device")?;
                if packed && !dev.is_cuda() && !weights.linears.is_empty() {
                    return Err(
                        "packed vision weights require CUDA; use --gpu-weight-mode f16 on Metal"
                            .into(),
                    );
                }
                Backend::Gpu(DeviceWeights::load(weights, &dev, packed)?)
            }
            #[cfg(not(feature = "gpu"))]
            return Err("--vision gpu requires a build with gpu-cuda or gpu-metal".into());
        };
        if mode == Mode::Cpu {
            eprintln!("[init] vision tower on CPU (folded f32)");
        } else {
            eprintln!(
                "[init] vision tower on GPU ({} weights)",
                if packed { "packed" } else { "folded f16" }
            );
        }
        Ok(Some(Self { cfg, backend }))
    }

    pub(crate) fn marker_ids(&self) -> [u32; 3] {
        self.cfg.marker_ids
    }

    pub(crate) fn encode(
        &self,
        url: &str,
        max_tokens: usize,
        deadline: Option<Instant>,
    ) -> Result<ImageEmbedding, String> {
        let patches = self.cfg.patches(url, max_tokens)?;
        let (rows, deepstack) = match &self.backend {
            Backend::Cpu(cpu) => forward(cpu, &self.cfg, &patches, deadline)?,
            #[cfg(feature = "gpu")]
            Backend::Gpu(gpu) => forward(gpu, &self.cfg, &patches, deadline)?,
        };
        Ok(ImageEmbedding {
            rows,
            width: patches.width,
            height: patches.height,
            deepstack,
        })
    }
}

trait Ops {
    type Batch;
    fn patch_embed(&self, patches: &Patches, cfg: &Config) -> Result<Self::Batch, String>;
    fn linear(&self, key: &str, x: &Self::Batch, width: usize) -> Result<Self::Batch, String>;
    fn concat_qkv(
        &self,
        q: Self::Batch,
        k: Self::Batch,
        v: Self::Batch,
    ) -> Result<Self::Batch, String>;
    fn norm(&self, key: &str, x: &Self::Batch) -> Result<Self::Batch, String>;
    fn attention(&self, qkv: Self::Batch, p: &Patches, cfg: &Config)
        -> Result<Self::Batch, String>;
    fn add(&self, x: Self::Batch, y: Self::Batch) -> Result<Self::Batch, String>;
    fn gelu(&self, x: Self::Batch, approximate: bool) -> Result<Self::Batch, String>;
    fn merge(&self, x: Self::Batch, width: usize) -> Result<Self::Batch, String>;
    /// One deepstack merger tap: shuffle, post-shuffle norm, fc1, gelu, fc2.
    fn deepstack(&self, x: &Self::Batch, key: &str, cfg: &Config) -> Result<Self::Batch, String>;
    fn download(&self, x: Self::Batch) -> Result<Vec<Vec<f32>>, String>;
}

fn forward<B: Ops>(
    b: &B,
    cfg: &Config,
    p: &Patches,
    deadline: Option<Instant>,
) -> Result<(Vec<Vec<f32>>, DeepstackTaps), String> {
    let mut x = b.patch_embed(p, cfg)?;
    let mut deepstack: DeepstackTaps = (0..cfg.deepstack.len()).map(|_| Vec::new()).collect();
    for layer in 0..cfg.depth {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return Err("deadline exceeded in vision tower".into());
        }
        let key = format!("blocks.{layer}");
        let xn = b.norm(&format!("{key}.norm1"), &x)?;
        let qkv = if cfg.split_qkv[layer] {
            let q = b.linear(&format!("{key}.attn.q_proj"), &xn, cfg.hidden)?;
            let k = b.linear(&format!("{key}.attn.k_proj"), &xn, cfg.hidden)?;
            let v = b.linear(&format!("{key}.attn.v_proj"), &xn, cfg.hidden)?;
            b.concat_qkv(q, k, v)?
        } else {
            b.linear(&format!("{key}.attn.qkv"), &xn, 3 * cfg.hidden)?
        };
        let attended = b.attention(qkv, p, cfg)?;
        let attended = b.linear(&format!("{key}.attn.proj"), &attended, cfg.hidden)?;
        x = b.add(x, attended)?;
        let xn = b.norm(&format!("{key}.norm2"), &x)?;
        let activation = b.linear(&format!("{key}.mlp.linear_fc1"), &xn, cfg.intermediate)?;
        let activation = b.gelu(activation, cfg.approximate_gelu)?;
        let y = b.linear(&format!("{key}.mlp.linear_fc2"), &activation, cfg.hidden)?;
        x = b.add(x, y)?;
        if let Some(k) = cfg.deepstack.iter().position(|&d| d == layer) {
            let emb = b.deepstack(&x, &format!("deepstack_merger_list.{k}"), cfg)?;
            deepstack[k] = b.download(emb)?;
        }
    }
    let x = b.norm("merger.norm", &x)?;
    let x = b.merge(x, cfg.merged_width())?;
    let x = b.linear("merger.linear_fc1", &x, cfg.merged_width())?;
    let x = b.gelu(x, true)?;
    let rows = b.download(b.linear("merger.linear_fc2", &x, cfg.out)?)?;
    Ok((rows, deepstack))
}

impl Ops for VisionWeights {
    type Batch = Matrix;

    fn patch_embed(&self, p: &Patches, cfg: &Config) -> Result<Matrix, String> {
        let input = Matrix::from_vec(p.positions.len(), cfg.patch_width(), p.values.clone());
        let mut x = self.linear("patch_embed.proj", &input, cfg.hidden)?;
        let positions = &self.matrices["pos_embed.weight"];
        for (row, neighbors) in x.data.chunks_exact_mut(x.cols).zip(&p.positions) {
            for &(idx, strength) in neighbors {
                for (value, &weight) in row.iter_mut().zip(positions.row(idx)) {
                    *value += strength * weight;
                }
            }
        }
        Ok(x)
    }

    fn linear(&self, key: &str, x: &Matrix, width: usize) -> Result<Matrix, String> {
        let w = self
            .matrices
            .get(key)
            .or_else(|| self.matrices.get(&format!("{key}.weight")))
            .ok_or_else(|| format!("missing CPU vision projection {key}"))?;
        let mut padded = Vec::new();
        let data = if x.cols == w.cols {
            &x.data
        } else {
            for row in x.data.chunks_exact(x.cols) {
                padded.extend(row);
                padded.resize(padded.len() + w.cols - x.cols, 0.0);
            }
            &padded
        };
        let mut out = vec![0.0; x.rows * width];
        crate::compute::blas_matmul(data, x.rows, w.cols, &w.data, width, &mut out);
        if let Some(bias) = self.vectors.get(&format!("{key}.bias")) {
            for row in out.chunks_exact_mut(width) {
                for (v, &b) in row.iter_mut().zip(bias) {
                    *v += b;
                }
            }
        }
        Ok(Matrix::from_vec(x.rows, width, out))
    }

    fn concat_qkv(&self, q: Matrix, k: Matrix, v: Matrix) -> Result<Matrix, String> {
        let mut data = Vec::with_capacity(q.data.len() + k.data.len() + v.data.len());
        for i in 0..q.rows {
            data.extend(q.row(i));
            data.extend(k.row(i));
            data.extend(v.row(i));
        }
        Ok(Matrix::from_vec(q.rows, q.cols + k.cols + v.cols, data))
    }

    fn norm(&self, key: &str, x: &Matrix) -> Result<Matrix, String> {
        let w = &self.vectors[&format!("{key}.weight")];
        let b = &self.vectors[&format!("{key}.bias")];
        let mut data = Vec::with_capacity(x.data.len());
        for row in x.data.chunks_exact(x.cols) {
            let mean = row.iter().sum::<f32>() / x.cols as f32;
            let var = row.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / x.cols as f32;
            let scale = (var + 1e-6).sqrt().recip();
            data.extend(
                row.iter()
                    .zip(w.iter().zip(b))
                    .map(|(&v, (&w, &b))| (v - mean) * scale * w + b),
            );
        }
        Ok(Matrix::from_vec(x.rows, x.cols, data))
    }

    fn attention(&self, qkv: Matrix, p: &Patches, cfg: &Config) -> Result<Matrix, String> {
        let n = qkv.rows;
        let hd = cfg.hidden / cfg.heads;
        let half = hd / 2;
        let scale = (hd as f32).sqrt().recip();
        let mut result = vec![0.0; n * cfg.hidden];
        let mut q = vec![0.0; n * hd];
        let mut k = vec![0.0; n * hd];
        let mut vt = vec![0.0; n * hd];
        for head in 0..cfg.heads {
            for i in 0..n {
                let row = qkv.row(i);
                let col = head * hd;
                for d in 0..half {
                    let phase = i * half + d;
                    let (c, s) = (p.cos[phase], p.sin[phase]);
                    for (dst, offset) in [(&mut q, col), (&mut k, cfg.hidden + col)] {
                        let a = row[offset + d];
                        let b = row[offset + d + half];
                        dst[i * hd + d] = a * c - b * s;
                        dst[i * hd + d + half] = b * c + a * s;
                    }
                }
                for d in 0..hd {
                    vt[d * n + i] = row[2 * cfg.hidden + col + d];
                }
            }

            for start in (0..n).step_by(128) {
                let rows = 128.min(n - start);
                let mut scores = vec![0.0; rows * n];
                crate::compute::blas_matmul(
                    &q[start * hd..(start + rows) * hd],
                    rows,
                    hd,
                    &k,
                    n,
                    &mut scores,
                );
                for row in scores.chunks_exact_mut(n) {
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0;
                    for v in row.iter_mut() {
                        *v = ((*v - max) * scale).exp();
                        sum += *v;
                    }
                    for v in row {
                        *v /= sum;
                    }
                }
                let mut out = vec![0.0; rows * hd];
                crate::compute::blas_matmul(&scores, rows, n, &vt, hd, &mut out);
                for (i, row) in out.chunks_exact(hd).enumerate() {
                    let offset = (start + i) * cfg.hidden + head * hd;
                    result[offset..offset + hd].copy_from_slice(row);
                }
            }
        }
        Ok(Matrix::from_vec(n, cfg.hidden, result))
    }

    fn add(&self, mut x: Matrix, y: Matrix) -> Result<Matrix, String> {
        for (v, r) in x.data.iter_mut().zip(y.data) {
            *v += r;
        }
        Ok(x)
    }

    fn gelu(&self, mut x: Matrix, approximate: bool) -> Result<Matrix, String> {
        for value in &mut x.data {
            let v = *value;
            let factor = if approximate {
                (0.797_884_6 * (v + 0.044715 * v.powi(3))).tanh()
            } else {
                // Abramowitz and Stegun 7.1.26 (absolute error below 1.5e-7).
                let x = v.abs() * std::f32::consts::FRAC_1_SQRT_2;
                let t = (1.0 + 0.3275911 * x).recip();
                let poly = ((((1.0614054 * t - 1.4531521) * t + 1.4214138) * t - 0.28449672) * t
                    + 0.2548296)
                    * t;
                (1.0 - poly * (-x * x).exp()).copysign(v)
            };
            *value = 0.5 * v * (1.0 + factor);
        }
        Ok(x)
    }

    fn merge(&self, x: Matrix, width: usize) -> Result<Matrix, String> {
        Ok(Matrix::from_vec(x.data.len() / width, width, x.data))
    }

    fn deepstack(&self, x: &Matrix, key: &str, cfg: &Config) -> Result<Matrix, String> {
        let tapped = Matrix::from_vec(x.rows, x.cols, x.data.clone());
        let mut y = self.merge(tapped, cfg.merged_width())?;
        y = self.norm(&format!("{key}.norm"), &y)?;
        y = self.linear(&format!("{key}.linear_fc1"), &y, cfg.merged_width())?;
        y = self.gelu(y, true)?;
        y = self.linear(&format!("{key}.linear_fc2"), &y, cfg.out)?;
        Ok(y)
    }

    fn download(&self, x: Matrix) -> Result<Vec<Vec<f32>>, String> {
        Ok(x.data.chunks_exact(x.cols).map(<[f32]>::to_vec).collect())
    }
}

#[cfg(feature = "gpu")]
use candle_core::{DType, Device, Tensor};
#[cfg(feature = "gpu")]
use std::collections::HashMap;

#[cfg(feature = "gpu")]
struct DeviceWeights {
    device: Device,
    matrices: HashMap<String, Tensor>,
    linears: HashMap<String, crate::gpu::QuantWeight>,
    vectors: HashMap<String, Tensor>,
}

#[cfg(feature = "gpu")]
impl DeviceWeights {
    fn load(weights: VisionWeights, dev: &Device, packed: bool) -> Result<Self, String> {
        let linears = crate::gpu::QuantWeight::upload(&weights.linears, dev, packed)?;
        let mut matrices = HashMap::new();
        for (name, w) in weights.matrices {
            let data: Vec<_> = w.data.into_iter().map(half::f16::from_f32).collect();
            let t = Tensor::from_vec(data, (w.rows, w.cols), dev).map_err(|e| e.to_string())?;
            matrices.insert(name, t);
        }
        let mut vectors = HashMap::new();
        for (name, v) in weights.vectors {
            let length = v.len();
            let t = Tensor::from_vec(v, length, dev).map_err(|e| e.to_string())?;
            vectors.insert(name, t);
        }
        Ok(Self {
            device: dev.clone(),
            matrices,
            linears,
            vectors,
        })
    }

    fn patch_embed_device(&self, p: &Patches, cfg: &Config) -> candle_core::Result<Tensor> {
        let n = p.positions.len();
        let input = Tensor::from_slice(&p.values, (n, cfg.patch_width()), &self.device)?;
        let mut x = self
            .linear("patch_embed.proj", &input, cfg.hidden)
            .map_err(candle_core::Error::Msg)?;
        let table = self.matrices["pos_embed.weight"].to_dtype(DType::F32)?;
        for neighbor in 0..4 {
            let ids: Vec<_> = p.positions.iter().map(|p| p[neighbor].0 as u32).collect();
            let weights: Vec<_> = p.positions.iter().map(|p| p[neighbor].1).collect();
            let ids = Tensor::from_vec(ids, n, &self.device)?;
            let weights = Tensor::from_vec(weights, (n, 1), &self.device)?;
            x = x.add(&table.index_select(&ids, 0)?.broadcast_mul(&weights)?)?;
        }
        Ok(x)
    }

    fn attention_device(
        &self,
        qkv: Tensor,
        p: &Patches,
        cfg: &Config,
    ) -> candle_core::Result<Tensor> {
        let n = p.positions.len();
        let hd = cfg.hidden / cfg.heads;
        let half = hd / 2;
        let c = Tensor::from_slice(&p.cos, (1, n, half), &self.device)?;
        let s = Tensor::from_slice(&p.sin, (1, n, half), &self.device)?;
        let split = |i| -> candle_core::Result<Tensor> {
            qkv.narrow(1, i * cfg.hidden, cfg.hidden)?
                .reshape((n, cfg.heads, hd))?
                .transpose(0, 1)
        };
        let rotate = |x: Tensor| -> candle_core::Result<Tensor> {
            let a = x.narrow(2, 0, half)?;
            let b = x.narrow(2, half, half)?;
            Tensor::cat(
                &[
                    a.broadcast_mul(&c)?.sub(&b.broadcast_mul(&s)?)?,
                    b.broadcast_mul(&c)?.add(&a.broadcast_mul(&s)?)?,
                ],
                2,
            )
        };
        let q = rotate(split(0)?)?;
        let kt = rotate(split(1)?)?.transpose(1, 2)?.contiguous()?;
        let v = split(2)?.contiguous()?;
        let scale = (hd as f64).sqrt().recip();
        let mut chunks = Vec::new();
        for start in (0..n).step_by(128) {
            let q = q.narrow(1, start, 128.min(n - start))?.contiguous()?;
            let logits = q.matmul(&kt)?.affine(scale, 0.0)?;
            let probs =
                crate::gpu::softmax_last_dim(&logits, 2).map_err(candle_core::Error::Msg)?;
            chunks.push(probs.matmul(&v)?);
        }
        Tensor::cat(&chunks, 1)?
            .transpose(0, 1)?
            .reshape((n, cfg.hidden))
    }
}

#[cfg(feature = "gpu")]
impl Ops for DeviceWeights {
    type Batch = Tensor;

    fn patch_embed(&self, p: &Patches, cfg: &Config) -> Result<Tensor, String> {
        self.patch_embed_device(p, cfg).map_err(|e| e.to_string())
    }

    fn linear(&self, key: &str, x: &Tensor, width: usize) -> Result<Tensor, String> {
        let linear = || -> Result<Tensor, String> {
            let cols = x.dim(1).map_err(|e| e.to_string())?;
            let pad = |dims: usize| {
                x.pad_with_zeros(1, 0, dims - cols)
                    .map_err(|e| e.to_string())
            };
            if let Some(q) = self.linears.get(key) {
                let input = match q {
                    crate::gpu::QuantWeight::Dense(w) => w.dims()[1],
                    crate::gpu::QuantWeight::Packed { layout, .. } => layout.k,
                };
                return q.batch(&pad(input)?);
            }
            let m = self
                .matrices
                .get(key)
                .or_else(|| self.matrices.get(&format!("{key}.weight")))
                .ok_or_else(|| format!("missing GPU vision projection {key}"))?;
            crate::gpu::GpuWeights::matmul_b(m, &pad(m.dim(1).map_err(|e| e.to_string())?)?)
        };
        let y = linear()?.narrow(1, 0, width).map_err(|e| e.to_string())?;
        if let Some(bias) = self.vectors.get(&format!("{key}.bias")) {
            let bias = bias.narrow(0, 0, width).map_err(|e| e.to_string())?;
            y.broadcast_add(&bias).map_err(|e| e.to_string())
        } else {
            y.contiguous().map_err(|e| e.to_string())
        }
    }

    fn concat_qkv(&self, q: Tensor, k: Tensor, v: Tensor) -> Result<Tensor, String> {
        Tensor::cat(&[q, k, v], 1).map_err(|e| e.to_string())
    }

    fn norm(&self, key: &str, x: &Tensor) -> Result<Tensor, String> {
        let w = &self.vectors[&format!("{key}.weight")];
        let b = &self.vectors[&format!("{key}.bias")];
        let norm = || -> candle_core::Result<Tensor> {
            let centered = x.broadcast_sub(&x.mean_keepdim(1)?)?;
            let var = centered.sqr()?.mean_keepdim(1)?;
            let inv = var.affine(1.0, 1e-6)?.sqrt()?.recip()?;
            centered
                .broadcast_mul(&inv)?
                .broadcast_mul(w)?
                .broadcast_add(b)
        };
        norm().map_err(|e| e.to_string())
    }

    fn attention(&self, qkv: Tensor, p: &Patches, cfg: &Config) -> Result<Tensor, String> {
        self.attention_device(qkv, p, cfg)
            .map_err(|e| e.to_string())
    }

    fn add(&self, x: Tensor, y: Tensor) -> Result<Tensor, String> {
        x.add(&y).map_err(|e| e.to_string())
    }

    fn gelu(&self, x: Tensor, approximate: bool) -> Result<Tensor, String> {
        if approximate { x.gelu() } else { x.gelu_erf() }.map_err(|e| e.to_string())
    }

    fn merge(&self, x: Tensor, width: usize) -> Result<Tensor, String> {
        x.reshape((x.elem_count() / width, width))
            .map_err(|e| e.to_string())
    }

    fn deepstack(&self, x: &Tensor, key: &str, cfg: &Config) -> Result<Tensor, String> {
        let mut y = self.merge(x.clone(), cfg.merged_width())?;
        y = self.norm(&format!("{key}.norm"), &y)?;
        y = self.linear(&format!("{key}.linear_fc1"), &y, cfg.merged_width())?;
        y = self.gelu(y, true)?;
        y = self.linear(&format!("{key}.linear_fc2"), &y, cfg.out)?;
        Ok(y)
    }

    fn download(&self, x: Tensor) -> Result<Vec<Vec<f32>>, String> {
        x.to_vec2::<f32>().map_err(|e| e.to_string())
    }
}

/// Rotary positions are independent of KV slots for images. Image rows carry
/// precomputed phases, while text uses the regular RoPE table at its position.
pub(crate) enum PromptToken {
    Text(usize),
    Image {
        embedding: Vec<f32>,
        cos: Vec<f32>,
        sin: Vec<f32>,
        /// Per-deepstack-layer tap vectors added to the decoder residual
        /// after layer `k`; empty when the tower has no deepstack mergers.
        deepstack: Vec<Vec<f32>>,
    },
}

pub(crate) struct Prompt {
    pub tokens: Vec<PromptToken>,
    pub next_position: usize,
}

impl Prompt {
    pub(crate) fn text_position(&self, slot: usize) -> usize {
        match self.tokens.get(slot) {
            Some(PromptToken::Text(pos)) => *pos,
            Some(PromptToken::Image { .. }) => unreachable!("image rows have their own phases"),
            None => self.next_position + slot - self.tokens.len(),
        }
    }

    pub(crate) fn image(&self, slot: usize) -> Option<(&[f32], &[f32], &[f32])> {
        match self.tokens.get(slot) {
            Some(PromptToken::Image {
                embedding,
                cos,
                sin,
                ..
            }) => Some((embedding, cos, sin)),
            _ => None,
        }
    }

    pub(crate) fn image_deepstack(&self, slot: usize) -> Option<&[Vec<f32>]> {
        match self.tokens.get(slot) {
            Some(PromptToken::Image { deepstack, .. }) => Some(deepstack),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(split: bool, deepstack: bool) -> (Config, VisionWeights) {
        let config = crate::json::parse(if deepstack {
            r#"{
            "vision_config": {
                "depth":1, "hidden_size":8, "num_heads":2, "intermediate_size":16,
                "out_hidden_size":4, "patch_size":1, "temporal_patch_size":2,
                "spatial_merge_size":2, "num_position_embeddings":4,
                "deepstack_visual_indexes":[0]
            }
        }"#
        } else {
            r#"{
            "vision_config": {
                "depth":1, "hidden_size":8, "num_heads":2, "intermediate_size":16,
                "out_hidden_size":4, "patch_size":1, "temporal_patch_size":2,
                "spatial_merge_size":2, "num_position_embeddings":4
            }
        }"#
        })
        .unwrap();
        let mut cfg = Config::load(&config, Path::new("tests"), 4).unwrap();
        cfg.min_pixels = 16;
        cfg.max_pixels = 16;
        let init = |name: &str, rows: usize, cols: usize| {
            let offset = name.bytes().map(u32::from).sum::<u32>() as f32;
            let data = (0..rows * cols)
                .map(|i| ((i as f32 + offset) * 0.1).sin() * 0.15)
                .collect();
            Matrix::from_vec(rows, cols, data)
        };
        let mut weights = VisionWeights::default();
        let mut shapes: Vec<(&str, usize, usize)> = vec![
            ("patch_embed.proj.weight", 8, 6),
            ("pos_embed.weight", 4, 8),
            ("blocks.0.attn.proj.weight", 8, 8),
            ("blocks.0.mlp.linear_fc1.weight", 16, 8),
            ("blocks.0.mlp.linear_fc2.weight", 8, 16),
            ("merger.linear_fc1.weight", 32, 32),
            ("merger.linear_fc2.weight", 4, 32),
        ];
        if deepstack {
            shapes.push(("deepstack_merger_list.0.linear_fc1.weight", 32, 32));
            shapes.push(("deepstack_merger_list.0.linear_fc2.weight", 4, 32));
        }
        for (name, rows, cols) in shapes {
            weights.matrices.insert(name.into(), init(name, rows, cols));
        }
        let qkv = init("qkv", 24, 8);
        if split {
            for (idx, part) in ["q_proj", "k_proj", "v_proj"].into_iter().enumerate() {
                let key = format!("blocks.0.attn.{part}.weight");
                let sub = &qkv.data[idx * 64..(idx + 1) * 64];
                weights
                    .matrices
                    .insert(key, Matrix::from_vec(8, 8, sub.to_vec()));
            }
        } else {
            weights
                .matrices
                .insert("blocks.0.attn.qkv.weight".into(), qkv);
        }
        for name in ["blocks.0.norm1", "blocks.0.norm2", "merger.norm"] {
            weights
                .vectors
                .insert(format!("{name}.weight"), vec![1.0; 8]);
            weights.vectors.insert(format!("{name}.bias"), vec![0.0; 8]);
        }
        if deepstack {
            // The deepstack merger LayerNorms the shuffled (merged) width.
            weights
                .vectors
                .insert("deepstack_merger_list.0.norm.weight".into(), vec![1.0; 32]);
            weights
                .vectors
                .insert("deepstack_merger_list.0.norm.bias".into(), vec![0.0; 32]);
        }
        cfg.validate_weights(&weights).unwrap();
        (cfg, weights)
    }

    fn image(variation: u8) -> String {
        let pixels = image::RgbImage::from_fn(4, 4, |x, y| {
            image::Rgb([variation, (11 * x + 23 * y) as u8, (51 * x + 17 * y) as u8])
        });
        let mut png = Cursor::new(Vec::new());
        pixels.write_to(&mut png, image::ImageFormat::Png).unwrap();
        format!("data:image/png;base64,{}", base64::encode(png.into_inner()))
    }

    #[test]
    fn vision_cpu_encodes_images_and_matches_split_qkv() {
        let (cfg, weights) = fixture(false, false);
        let tower = Vision {
            cfg,
            backend: Backend::Cpu(weights),
        };
        let (cfg, weights) = fixture(true, false);
        let split = Vision {
            cfg,
            backend: Backend::Cpu(weights),
        };
        let a = tower.encode(&image(16), 4, None).unwrap();
        assert_eq!((a.height, a.width), (2, 2));
        assert_eq!(a.rows.len(), 4);
        assert!(a
            .rows
            .iter()
            .all(|r| r.len() == 4 && r.iter().all(|v| v.is_finite())));
        assert_eq!(a.rows, split.encode(&image(16), 4, None).unwrap().rows);
        assert_ne!(a.rows, tower.encode(&image(200), 4, None).unwrap().rows);
        assert!(tower
            .encode("https://example.com/image.jpg", 4, None)
            .is_err());
    }

    #[test]
    fn vision_cpu_encodes_deepstack_taps() {
        let (cfg, weights) = fixture(true, true);
        let tower = Vision {
            cfg,
            backend: Backend::Cpu(weights),
        };
        let encoded = tower.encode(&image(16), 4, None).unwrap();
        assert_eq!((encoded.height, encoded.width), (2, 2));
        assert_eq!(encoded.rows.len(), 4);
        assert_eq!(encoded.deepstack.len(), 1);
        assert_eq!(encoded.deepstack[0].len(), 4);
        assert!(encoded.deepstack[0]
            .iter()
            .all(|r| r.len() == 4 && r.iter().all(|v| v.is_finite())));
        // The taps must not disturb the main embedding path.
        let (cfg, weights) = fixture(true, false);
        let plain = Vision {
            cfg,
            backend: Backend::Cpu(weights),
        };
        let without = plain.encode(&image(16), 4, None).unwrap();
        assert_eq!(encoded.rows, without.rows);
        assert!(without.deepstack.is_empty());
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn vision_device_encoder_matches_cpu() {
        let (cfg, weights) = fixture(true, true);
        let patches = cfg.patches(&image(53), 4).unwrap();
        let (expected, expected_deep) = forward(&weights, &cfg, &patches, None).unwrap();
        let device = DeviceWeights::load(weights, &Device::Cpu, false).unwrap();
        let (output, output_deep) = forward(&device, &cfg, &patches, None).unwrap();
        for (x, y) in output.iter().flatten().zip(expected.iter().flatten()) {
            assert!((x - y).abs() < 0.003, "{x} != {y}");
        }
        assert_eq!(output_deep.len(), expected_deep.len());
        let got: Vec<f32> = output_deep.iter().flatten().flatten().copied().collect();
        let want: Vec<f32> = expected_deep.iter().flatten().flatten().copied().collect();
        assert_eq!(got.len(), want.len());
        for (x, y) in got.iter().zip(&want) {
            assert!((x - y).abs() < 0.003, "{x} != {y}");
        }
    }
}
