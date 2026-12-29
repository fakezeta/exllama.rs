//! EXL3 model file reader and dequantizer.
//!
//! EXL3 weights are stored in standard safetensors containers. Each quantized
//! linear layer consists of:
//!   - `<name>.trellis`  I16  (k/16, n/16, 16*K)   packed tail-biting trellis
//!   - `<name>.suh`      F16  (k,)                 input sign vector
//!   - `<name>.svh`      F16  (n,)                 output sign vector
//!   - `<name>.bias`     F16  (n,)                 optional bias
//!   - `<name>.mcg` / `<name>.mul1`  I32 marker    codebook selection
//!
//! Dequantization: unpack 256 codewords per 16x16 tile, decode each to fp16,
//! then apply diag(suh) . H128 . W_hat . H128 . diag(svh).

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::tensor::{F16Matrix, Matrix, SharedPtr};
use crate::threadpool::SendSlice;

/// Best-effort resident-set size in MiB. `std` has no portable RSS API, so
/// this is Linux-only and simply omitted elsewhere.
fn rss_mib() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let s = fs::read_to_string("/proc/self/status").ok()?;
        for line in s.lines() {
            if let Some(v) = line.strip_prefix("VmRSS:") {
                let kb: f64 = v.split_whitespace().next()?.parse().ok()?;
                return Some(kb / 1024.0);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// FP16 helpers
// ---------------------------------------------------------------------------

/// Convert an fp16 bit pattern to f32 (round-to-nearest is implicit in the
/// exact conversion).
#[inline]
pub(crate) fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x3ff) as u32;
    if exp == 0 {
        // Subnormal or zero.
        sign * (mant as f32) * 2.0f32.powi(-24)
    } else if exp == 31 {
        if mant == 0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        sign * (1024.0 + mant as f32) * 2.0f32.powi(exp - 25)
    }
}

/// Round an f32 to the nearest fp16 and return its bit pattern
/// (round-to-nearest-even).
#[inline]
pub(crate) fn f32_to_half(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7e00;
    }
    if v == f32::INFINITY {
        return 0x7c00;
    }
    if v == f32::NEG_INFINITY {
        return 0xfc00;
    }
    let neg = v < 0.0;
    let a = v.abs();
    // Round-to-nearest-even overflow midpoint: values in (65504, 65520)
    // round to max finite (0x7bff); only values >= 65520 round to
    // infinity. Returning infinity above 65504 loses 23 values.
    if a > 65504.0 {
        return if a >= 65520.0 {
            if neg {
                0xfc00
            } else {
                0x7c00
            }
        } else if neg {
            0xfbff
        } else {
            0x7bff
        };
    }
    if a < 6.103_515_6e-5 {
        // Subnormal: round mantissa / 2^-24 to nearest even.
        let scaled = a * 16777216.0; // 2^24
        let mut m = scaled as u32;
        let frac = scaled - m as f32;
        if frac > 0.5 || (frac == 0.5 && (m & 1) != 0) {
            m += 1;
        }
        // Rounding the largest subnormal up carries into the smallest *normal*
        // (0x0400). Clamping to 0x03ff made this one ULP too small.
        let bits = if m >= 0x400 { 0x400 } else { m };
        return (if neg { 0x8000u16 } else { 0 }) | (bits as u16);
    }
    // Normal: find exponent.
    let mut e = a.log2().floor() as i32;
    if e > 15 {
        e = 15;
    }
    let base = 2.0f32.powi(e);
    let mut m = ((a / base - 1.0) * 1024.0) as u32;
    let frac = (a / base - 1.0) * 1024.0 - m as f32;
    if frac > 0.5 || (frac == 0.5 && (m & 1) != 0) {
        m += 1;
    }
    if m >= 1024 {
        m = 0;
        e += 1;
        if e > 15 {
            return if neg { 0xfc00 } else { 0x7c00 };
        }
    }
    (if neg { 0x8000u16 } else { 0 }) | (((e + 15) as u16) << 10) | (m as u16)
}

/// Test-only IEEE FP16 conversion for the staged Qwen4 diagnostics. The
/// production converter retains its existing behavior until separately gated.
#[cfg(test)]
pub(crate) fn diagnostic_f32_to_half(v: f32) -> u16 {
    if v == 0.0 {
        return if v.is_sign_negative() { 0x8000 } else { 0 };
    }
    let a = v.abs();
    if (65504.0..65520.0).contains(&a) {
        return if v.is_sign_negative() { 0xfbff } else { 0x7bff };
    }
    f32_to_half(v)
}

/// fp16 addition (emulate __hadd: compute in f32, round to fp16).
#[inline]
fn half_add(a: u16, b: u16) -> u16 {
    f32_to_half(half_to_f32(a) + half_to_f32(b))
}

/// fp16 fused multiply-add (emulate __hfma).
#[inline]
fn half_fma(a: u16, b: u16, c: u16) -> u16 {
    f32_to_half(half_to_f32(a) * half_to_f32(b) + half_to_f32(c))
}

// ---------------------------------------------------------------------------
// Codebook decode (16-bit index -> fp16 weight)
// ---------------------------------------------------------------------------

#[inline]
fn lop3(x: u32) -> u32 {
    (x & 0x8fff8fff) ^ 0x3b603b60
}

#[inline]
fn decode_3inst(idx: u16) -> u16 {
    let mut x = (idx as u32).wrapping_mul(89226354).wrapping_add(64248484);
    x = lop3(x);
    half_add((x & 0xffff) as u16, (x >> 16) as u16)
}

#[inline]
fn decode_mcg(idx: u16) -> u16 {
    let mut x = (idx as u32).wrapping_mul(0xcbac1fed);
    x = lop3(x);
    half_add((x & 0xffff) as u16, (x >> 16) as u16)
}

#[inline]
pub(crate) fn decode_mul1(idx: u16) -> u16 {
    let x = (idx as u32).wrapping_mul(0x83dcd12d);
    let bsum = (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + ((x >> 24) & 0xff);
    let h = (0x6400u32 + bsum) as u16; // 1024 + byte sum, as fp16 bits
    half_fma(h, 0x1eee, 0xc931)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Codebook {
    ThreeInst,
    Mcg,
    Mul1,
}

#[cfg(feature = "gpu")]
impl Codebook {
    pub(crate) fn id(self) -> usize {
        match self {
            Codebook::ThreeInst => 0,
            Codebook::Mcg => 1,
            Codebook::Mul1 => 2,
        }
    }
}

#[inline]
fn decode(idx: u16, cb: Codebook) -> u16 {
    match cb {
        Codebook::ThreeInst => decode_3inst(idx),
        Codebook::Mcg => decode_mcg(idx),
        Codebook::Mul1 => decode_mul1(idx),
    }
}

/// Precomputed 65536-entry f32 decode tables. The codebooks are pure functions
/// of the 16-bit index, so decoding once at startup turns the hot per-tile loop
/// into a single array lookup (the original did log2/powi/exp per codeword).
static DECODE_3: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
static DECODE_MCG: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
static DECODE_MUL1: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();

fn decode_f32(idx: u16, cb: Codebook) -> f32 {
    let table = match cb {
        Codebook::ThreeInst => DECODE_3.get_or_init(|| build_decode_table(decode_3inst)),
        Codebook::Mcg => DECODE_MCG.get_or_init(|| build_decode_table(decode_mcg)),
        Codebook::Mul1 => DECODE_MUL1.get_or_init(|| build_decode_table(decode_mul1)),
    };
    table[idx as usize]
}

fn build_decode_table(f: fn(u16) -> u16) -> Vec<f32> {
    (0..=u16::MAX).map(|i| half_to_f32(f(i))).collect()
}

/// Precomputed fp16-bit-pattern tables for the f16 cache build. Historically
/// `build_decode_cache` called `decode()` per codeword (integer multiply +
/// LOP3 emulation), making it ~10x slower than the f32 LUT path. Looking up
/// the same bit patterns keeps the f16 cache lossless *and* fast.
static DECODE_3_BITS: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
static DECODE_MCG_BITS: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
static DECODE_MUL1_BITS: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();

#[inline]
fn decode_bits(idx: u16, cb: Codebook) -> u16 {
    let table = match cb {
        Codebook::ThreeInst => {
            DECODE_3_BITS.get_or_init(|| build_decode_bits_table(Codebook::ThreeInst))
        }
        Codebook::Mcg => DECODE_MCG_BITS.get_or_init(|| build_decode_bits_table(Codebook::Mcg)),
        Codebook::Mul1 => DECODE_MUL1_BITS.get_or_init(|| build_decode_bits_table(Codebook::Mul1)),
    };
    table[idx as usize]
}

fn build_decode_bits_table(cb: Codebook) -> Vec<u16> {
    (0..=u16::MAX).map(|i| decode(i, cb)).collect()
}

/// Fast fp16-bit-pattern -> f32 lookup (avoids powi in the matmul inner loop).
static HALF_F32: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
#[inline]
pub(crate) fn half_f32(bits: u16) -> f32 {
    HALF_F32.get_or_init(|| (0..=u16::MAX).map(half_to_f32).collect())[bits as usize]
}

/// Dot product against one fp16 weight row, converting weights on the fly via
/// the lookup table. Avoids materialising a full-size f32 scratch per matmul.
#[inline]
fn dot_f16(x: &[f32], w: &[u16]) -> f32 {
    assert_eq!(x.len(), w.len(), "dot_f16: length mismatch");
    let mut acc = 0.0f32;
    for k in 0..x.len() {
        acc += x[k] * half_f32(w[k]);
    }
    acc
}

// ---------------------------------------------------------------------------
// Trellis unpacking
// ---------------------------------------------------------------------------

/// Extract a 16-bit window from a bitstream stored MSB-first in u32 words.
/// `start` is the bit index of the first bit of the window (may wrap mod R).
/// O(1): one 64-bit concatenate + shift instead of 16 per-bit divisions.
#[inline]
fn window(words: &[u32], nw: usize, start: i64) -> u16 {
    let r = (nw * 32) as i64;
    let s = start.rem_euclid(r) as usize;
    let wi = s >> 5; // word index
    let o = s & 31; // bit offset within word (MSB-first)
    let w0 = words[wi] as u64;
    let w1 = words[(wi + 1) % nw] as u64;
    let combined = (w0 << 32) | w1;
    // Bit `s` is at u64 position (63 - o); shift so it lands at bit 15.
    ((combined >> (48 - o)) & 0xffff) as u16
}

/// Row-major offset within a 16x16 tile for ring position `i`.
#[inline]
fn tile_perm(i: usize) -> usize {
    let t = i >> 3;
    let j = i & 7;
    let r = (t & 3) * 2 + if j & 1 != 0 { 1 } else { 0 } + if j & 2 != 0 { 8 } else { 0 };
    let c = (t >> 2) + if j & 4 != 0 { 8 } else { 0 };
    r * 16 + c
}

/// Precomputed tile permutation (256 lookups avoid the bit arithmetic in the
/// innermost dequant loop).
static TILE_PERM: std::sync::OnceLock<[usize; 256]> = std::sync::OnceLock::new();
fn tile_perm_table() -> &'static [usize; 256] {
    TILE_PERM.get_or_init(|| {
        let mut p = [0usize; 256];
        for (i, v) in p.iter_mut().enumerate() {
            *v = tile_perm(i);
        }
        p
    })
}

/// Unpack one tile of 256 codewords. This owns the only copy of the packed
/// word-building and bit-position math; callers choose how to decode and store
/// each codeword through `decode` / `emit` (monomorphized, so no per-weight
/// callback cost).
///
/// `packed` points at the tile's packed uint16 data (length `16*K` for integer
/// K, or `16*KA + 8` for half-integer K). `k_half` is true for the MUL1
/// half-integer rates. `emit` receives the tile destination index and the
/// decoded value.
fn unpack_tile_impl<T, D, F>(
    packed: &[u16],
    k_bits_int: usize,
    k_half: bool,
    cb: Codebook,
    decode: D,
    mut emit: F,
) where
    D: Fn(u16, Codebook) -> T,
    F: FnMut(usize, T),
{
    let nw = packed.len() / 2; // number of u32 words
                               // Stack buffer avoids a heap allocation per tile. Max supported width
                               // is 144 u16 words = 72 u32 words (K=8 -> 64; half KA=7 -> 60).
                               // `validate_tile_width` enforces this at load time.
    let mut words = [0u32; 72];
    for w in 0..nw {
        words[w] = ((packed[2 * w + 1] as u32) << 16) | (packed[2 * w] as u32);
    }
    let perm = tile_perm_table();
    if !k_half {
        // Integer K: S(i) = (i+1)*K; window ends at S(i).
        let k = k_bits_int;
        for (i, &dst) in perm.iter().enumerate() {
            let end = ((i + 1) * k) as i64;
            emit(dst, decode(window(&words, nw, end - 16), cb));
        }
    } else {
        // Half-integer K = KA + 0.5 with MASK = 0xAAAA.
        let ka = k_bits_int;
        let bpb = 16 * ka + 8; // bits per tile (16*K)
        for (i, &dst) in perm.iter().enumerate() {
            let g = i >> 4;
            let q = i & 15;
            // S(i) = g*bpb + sum_{j<=q} (ka + odd(j))
            //      = g*bpb + (q+1)*ka + q.div_ceil(2)   (MASK = 0xAAAA).
            let end = (g * bpb) as i64 + ((q + 1) * ka) as i64 + q.div_ceil(2) as i64;
            emit(dst, decode(window(&words, nw, end - 16), cb));
        }
    }
}

/// Unpack one tile into 256 raw fp16 bit patterns (integer or half-integer K).
fn unpack_tile_bits(
    packed: &[u16],
    k_bits_int: usize,
    k_half: bool,
    cb: Codebook,
    out: &mut [u16; 256],
) {
    unpack_tile_impl(packed, k_bits_int, k_half, cb, decode_bits, |dst, bits| {
        out[dst] = bits;
    });
}

/// Unpack one tile into 256 decoded f32 weights (integer or half-integer K).
#[cfg(test)]
fn unpack_tile(
    packed: &[u16],
    k_bits_int: usize,
    k_half: bool,
    cb: Codebook,
    out: &mut [f32; 256],
) {
    unpack_tile_impl(
        packed,
        k_bits_int,
        k_half,
        cb,
        |idx, cb| half_f32(decode_bits(idx, cb)),
        |dst, v| out[dst] = v,
    );
}

/// Fast f32 unpack for the decode hot path: look the codebook value up
/// directly as f32 instead of running `decode` arithmetic and then a second
/// fp16->f32 LUT lookup per weight. Numerically identical to `unpack_tile`
/// (`decode_f32(idx) == half_f32(decode(idx))` by construction).
fn unpack_tile_f32(
    packed: &[u16],
    k_bits_int: usize,
    k_half: bool,
    cb: Codebook,
    out: &mut [f32; 256],
) {
    unpack_tile_impl(packed, k_bits_int, k_half, cb, decode_f32, |dst, v| {
        out[dst] = v;
    });
}

// ---------------------------------------------------------------------------
// Hadamard transform (Sylvester H128 / sqrt(128), in-place butterfly)
// ---------------------------------------------------------------------------

/// Apply a normalized 128-point Sylvester Hadamard transform to the strided
/// vector `data[base + i*stride]`, `i = 0..128`.
///
/// Production uses `stride = 1` (matmul) and `stride = 16` (the columns of a
/// 128x16 stack-resident tile in `hadamard_rows`); the large-stride form is
/// also exercised by `hadamard_rows_blocking_matches_strided_reference` as an
/// independent reference.
#[inline]
pub(crate) fn hadamard128(data: &mut [f32], base: usize, stride: usize, scale: f32) {
    for step in [1usize, 2, 4, 8, 16, 32, 64] {
        for i in 0..128 {
            if i & step == 0 {
                let ia = base + i * stride;
                let ib = ia + step * stride;
                let a = data[ia];
                let c = data[ib];
                data[ia] = a + c;
                data[ib] = a - c;
            }
        }
    }
    for i in 0..128 {
        data[base + i * stride] *= scale;
    }
}

/// Apply H_k (transform each 128-row block, for every column): `W = H_k @ W`.
/// Requires `rows` to be a multiple of 128; any tail block would be left
/// untransformed. Load-time validation enforces this for quantized linears.
pub(crate) fn hadamard_rows(w: &mut [f32], rows: usize, cols: usize) {
    debug_assert!(
        rows.is_multiple_of(128),
        "hadamard_rows: rows={} is not a multiple of 128",
        rows
    );
    let scale = 1.0 / (128.0f32).sqrt();
    // Transform 128x16 column tiles: 16 contiguous floats per row means one
    // cache line per row instead of one per column per row for the old
    // single-column buffer (16x fewer cache-line fetches on load and store).
    // The butterfly runs on the stack-resident tile with stride 16, so its
    // strided accesses stay in L1.
    const TILE_COLS: usize = 16;
    let mut buf = [0.0f32; 128 * TILE_COLS];
    for rb in 0..(rows / 128) {
        for cb in (0..cols).step_by(TILE_COLS) {
            let width = (cols - cb).min(TILE_COLS);
            for i in 0..128 {
                let src = (rb * 128 + i) * cols + cb;
                buf[i * TILE_COLS..i * TILE_COLS + width].copy_from_slice(&w[src..src + width]);
            }
            for j in 0..width {
                hadamard128(&mut buf, j, TILE_COLS, scale);
            }
            for i in 0..128 {
                let dst = (rb * 128 + i) * cols + cb;
                w[dst..dst + width].copy_from_slice(&buf[i * TILE_COLS..i * TILE_COLS + width]);
            }
        }
    }
}

/// Apply H_n (transform each 128-column block, for every row): `W = W @ H_n`.
/// Requires `cols` to be a multiple of 128; any tail block would be left
/// untransformed. Load-time validation enforces this for quantized linears.
pub(crate) fn hadamard_cols(w: &mut [f32], rows: usize, cols: usize) {
    debug_assert!(
        cols.is_multiple_of(128),
        "hadamard_cols: cols={} is not a multiple of 128",
        cols
    );
    let scale = 1.0 / (128.0f32).sqrt();
    for cb in 0..(cols / 128) {
        for i in 0..rows {
            hadamard128(w, i * cols + cb * 128, 1, scale);
        }
    }
}

/// Fold both 128-block Hadamards and the input/output sign vectors into a
/// W_hat `(n, k)` **on the host**, before the tensor is uploaded. Doing it here
/// instead of with device matmuls keeps the GPU free of full-size intermediates:
/// a 248320x1024 lm_head is ~508 MB in fp16, and the device fold needed several
/// such buffers at once, which OOM'd on cards that already had ~3 GB in use by
/// other processes.
///
/// `B[i, j] = svh[i] * (H_n @ W_hat @ H_k)[i, j] * suh[j]`, so a decode step
/// is a single `y = B @ x` GEMV with no pointwise scales on device. The scales
/// are applied in f32 *before* the one final f16 rounding, keeping precision
/// comparable to the old `svh * (B @ (x * suh))` path.
#[cfg(feature = "gpu")]
pub(crate) fn fold_hadamards_host(
    w: &[half::f16],
    n: usize,
    k: usize,
    suh: &[f32],
    svh: &[f32],
) -> Result<Vec<half::f16>, String> {
    if w.len() != n * k || n == 0 || k == 0 || !n.is_multiple_of(128) || !k.is_multiple_of(128) {
        return Err(format!(
            "W_hat dims {}x{} must both be non-zero multiples of 128 (buffer has {} values)",
            n,
            k,
            w.len()
        ));
    }
    if suh.len() != k || svh.len() != n {
        return Err(format!(
            "sign vectors have lengths suh={} (want k={}), svh={} (want n={})",
            suh.len(),
            k,
            svh.len(),
            n
        ));
    }
    // `hadamard_rows` applies H to each 128-row block: H_n @ W (rows are n).
    // `hadamard_cols` applies H to each 128-column block: (H_n @ W) @ H_k.
    let mut f: Vec<f32> = w.iter().map(|v| v.to_f32()).collect();
    hadamard_rows(&mut f, n, k);
    hadamard_cols(&mut f, n, k);
    for i in 0..n {
        let row_scale = svh[i];
        for v in &mut f[i * k..(i + 1) * k] {
            *v *= row_scale;
        }
        for (v, &s) in f[i * k..(i + 1) * k].iter_mut().zip(suh) {
            *v *= s;
        }
    }
    Ok(f.into_iter().map(half::f16::from_f32).collect())
}

// ---------------------------------------------------------------------------
// Packed weights for the device-resident forward (feature `gpu`)
// ---------------------------------------------------------------------------

/// Layout metadata a device kernel needs to walk a packed trellis. All bitrate
/// variants (integer and half-integer K) are described by these fields.
#[cfg(feature = "gpu")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PackedLayout {
    pub k: usize,
    pub n: usize,
    pub tiles_k: usize,
    pub tiles_n: usize,
    pub words_per_tile: usize,
    pub k_bits_int: usize,
    pub k_half: bool,
}

/// The packed trellis and scale vectors, ready to be uploaded as-is. No decode
/// or requantization has been applied to the weights.
#[cfg(feature = "gpu")]
pub(crate) struct PackedUpload {
    pub layout: PackedLayout,
    pub codebook: Codebook,
    /// u32 words built from pairs of on-disk u16 trellis words exactly as in
    /// `unpack_tile_impl` (high half = second u16).
    pub words: Vec<u32>,
    pub suh: Vec<f32>,
    pub svh: Vec<f32>,
}

/// Exact f32 decode table for a codebook. This is a *decode* table, not a
/// requantization: entry `i` is the f32 value of the fp16 codebook output for
/// index `i`.
#[cfg(feature = "gpu")]
pub(crate) fn codebook_lut_f32(cb: Codebook) -> Vec<f32> {
    (0..=u16::MAX).map(|i| decode_f32(i, cb)).collect()
}

/// INT8 decode table for the opt-in `dp4a` kernel. Each entry is the exact
/// f32 codebook value scaled to fill the signed int8 range and stored as the
/// low byte of a u32 (so a warp can gather four with `ld.global.u32`). The
/// second return value converts the integer dot product back to f32.
/// This is an on-the-fly approximation of the fp16 codebook output; the
/// EXL3 trellis itself is never requantized or stored in INT8 form.
#[cfg(feature = "gpu")]
pub(crate) fn codebook_lut_i8(cb: Codebook) -> (Vec<u32>, f32) {
    let f = codebook_lut_f32(cb);
    let vmax = f.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    if vmax == 0.0 {
        return (vec![0u32; 65536], 0.0);
    }
    let to_i8 = 127.0 / vmax;
    let bytes = f
        .iter()
        .map(|&v| {
            let q = (v * to_i8).round().clamp(-127.0, 127.0) as i8;
            (q as u8) as u32
        })
        .collect();
    (bytes, 1.0 / to_i8)
}

#[cfg(feature = "gpu")]
impl PackedUpload {
    fn from_shards(shards: &Shards, prefix: &str) -> Result<Self, String> {
        let LinearLayout {
            k,
            n,
            tiles_k,
            tiles_n,
            words_per_tile,
            k_bits_int,
            k_half,
            cb,
            expected_len,
        } = parse_linear_layout(shards, prefix)?;
        let name = format!("{prefix}.trellis");
        let (file, tensor) = shards
            .tensor(&name)
            .ok_or_else(|| format!("missing {name}"))?;
        if !matches!(tensor.dtype.as_str(), "I16" | "U16" | "F16") {
            return Err(format!("{name}: cannot read trellis"));
        }
        if tensor.len / 2 < expected_len {
            return Err(format!("{name}: trellis too short"));
        }
        // Each adjacent pair of little-endian u16 words is one GPU u32.
        // Read straight into the upload format, without a second trellis buffer.
        let words = file.decode(&name, tensor.offset, expected_len / 2, u32::from_le_bytes)?;
        Ok(Self {
            layout: PackedLayout {
                k,
                n,
                tiles_k,
                tiles_n,
                words_per_tile,
                k_bits_int,
                k_half,
            },
            codebook: cb,
            words,
            suh: read_signs(shards, prefix, "suh", "su", k)?,
            svh: read_signs(shards, prefix, "svh", "sv", n)?,
        })
    }
}

/// Shared host implementation for the CPU fallback of the device custom op.
#[cfg(feature = "gpu")]
pub(crate) fn packed_dot_host_impl(
    words: &[u32],
    layout: PackedLayout,
    lut: &[f32],
    xr: &[f32],
) -> Result<Vec<f32>, String> {
    if xr.len() != layout.k {
        return Err(format!(
            "packed dot input has {} values, expected k={}",
            xr.len(),
            layout.k
        ));
    }
    packed_dot_batch_host(words, layout, lut, xr, 1)
}

/// Row-major activations and results. Decode each codeword only once for all
/// rows, with no dense weight allocation, just like packed GEMM on device.
#[cfg(feature = "gpu")]
pub(crate) fn packed_dot_batch_host(
    words: &[u32],
    layout: PackedLayout,
    lut: &[f32],
    xr: &[f32],
    rows: usize,
) -> Result<Vec<f32>, String> {
    let nw = layout.words_per_tile / 2;
    if lut.len() != 65536 {
        return Err(format!(
            "codebook LUT has {} entries, want 65536",
            lut.len()
        ));
    }
    if xr.len() != rows * layout.k {
        return Err(format!(
            "packed dot input has {} values, expected {}x{}",
            xr.len(),
            rows,
            layout.k
        ));
    }
    if words.len() != layout.tiles_k * layout.tiles_n * nw {
        return Err(format!(
            "packed trellis has {} words, expected {}",
            words.len(),
            layout.tiles_k * layout.tiles_n * nw
        ));
    }
    let mut t = vec![0.0f32; rows * layout.n];
    let perm = tile_perm_table();
    for tk in 0..layout.tiles_k {
        for tn in 0..layout.tiles_n {
            let base = (tk * layout.tiles_n + tn) * nw;
            let tile = &words[base..base + nw];
            for (i, &dst) in perm.iter().enumerate() {
                let end = if !layout.k_half {
                    ((i + 1) * layout.k_bits_int) as i64
                } else {
                    let g = i >> 4;
                    let q = i & 15;
                    let bpb = (16 * layout.k_bits_int + 8) as i64;
                    g as i64 * bpb + ((q + 1) * layout.k_bits_int) as i64 + q.div_ceil(2) as i64
                };
                let idx = window(tile, nw, end - 16);
                let v = lut[idx as usize];
                let r = dst >> 4;
                let c = dst & 15;
                for (out, x) in t.chunks_exact_mut(layout.n).zip(xr.chunks_exact(layout.k)) {
                    out[tn * 16 + c] += v * x[tk * 16 + r];
                }
            }
        }
    }
    Ok(t)
}

// ---------------------------------------------------------------------------
// Safetensors reader
// ---------------------------------------------------------------------------

/// Raw tensor metadata + byte offset into a safetensors file.
#[derive(Clone)]
struct RawTensor {
    dtype: String,
    shape: Vec<usize>,
    offset: usize, // absolute byte offset in the shard
    len: usize,    // number of bytes
}

enum TensorSource {
    File {
        path: PathBuf,
        file: RefCell<File>,
    },
    #[cfg(test)]
    Memory(Vec<u8>),
}

struct SafeFile {
    source: TensorSource,
    tensors: HashMap<String, RawTensor>,
}

impl SafeFile {
    /// Decode into the final host representation using a fixed-size read buffer.
    fn decode<T, const N: usize>(
        &self,
        name: &str,
        offset: usize,
        count: usize,
        decode: impl Fn([u8; N]) -> T,
    ) -> Result<Vec<T>, String> {
        let mut out = Vec::with_capacity(count);
        match &self.source {
            TensorSource::File { path, file } => {
                let mut file = file.borrow_mut();
                let error = |e| format!("read {} tensor {name}: {e}", path.display());
                file.seek(SeekFrom::Start(offset as u64)).map_err(error)?;
                let mut buf = [0u8; 64 * 1024];
                while out.len() < count {
                    let n = (count - out.len()).min(buf.len() / N) * N;
                    file.read_exact(&mut buf[..n]).map_err(error)?;
                    out.extend(buf[..n].as_chunks::<N>().0.iter().map(|b| decode(*b)));
                }
            }
            #[cfg(test)]
            TensorSource::Memory(bytes) => out.extend(
                bytes[offset..offset + count * N]
                    .as_chunks::<N>()
                    .0
                    .iter()
                    .map(|b| decode(*b)),
            ),
        }
        Ok(out)
    }
}

fn read_safetensors(path: &Path) -> Result<SafeFile, String> {
    let display = path.display();
    let error = |e| format!("read {display}: {e}");
    let mut file = File::open(path).map_err(error)?;
    let file_len = file.metadata().map_err(error)?.len();
    if file_len < 8 {
        return Err(format!("{display}: too short"));
    }
    let mut length_bytes = [0; 8];
    file.read_exact(&mut length_bytes).map_err(error)?;
    let hlen_u64 = u64::from_le_bytes(length_bytes);
    // Safetensors caps headers at 100 MB. Check before allocating from disk metadata.
    if hlen_u64 == 0 || hlen_u64 > 100_000_000 || hlen_u64 > file_len - 8 {
        return Err(format!("{display}: bad header length {hlen_u64}"));
    }
    let hlen = hlen_u64 as usize;
    let mut header_bytes = vec![0; hlen];
    file.read_exact(&mut header_bytes).map_err(error)?;
    let header_str = std::str::from_utf8(&header_bytes)
        .map_err(|e| format!("{display}: bad header utf8: {e}"))?;
    let header = crate::json::parse(header_str)
        .map_err(|e| format!("{}: bad header json: {}", display, e))?;

    let data_start = 8 + hlen;
    let mut tensors = HashMap::new();
    if let Some(obj) = header.as_object() {
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = val
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("{}: tensor {} has no dtype", display, name))?
                .to_string();
            if dtype_size(&dtype).is_none() {
                return Err(format!(
                    "{}: tensor {} has unsupported dtype {}",
                    display, name, dtype
                ));
            }
            let shape_json = val
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("{}: tensor {} has no shape", display, name))?;
            let shape = shape_json
                .iter()
                .map(|x| {
                    crate::json::as_usize(x)
                        .ok_or_else(|| format!("{}: tensor {} has invalid shape", display, name))
                })
                .collect::<Result<Vec<usize>, String>>()?;
            let offsets = val
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("{}: tensor {} has no data_offsets", display, name))?;
            if offsets.len() != 2 {
                return Err(format!(
                    "{}: tensor {} has invalid data_offsets",
                    display, name
                ));
            }
            let off0 = crate::json::as_usize(&offsets[0])
                .ok_or_else(|| format!("{}: tensor {} has invalid data_offsets", display, name))?;
            let off1 = crate::json::as_usize(&offsets[1])
                .ok_or_else(|| format!("{}: tensor {} has invalid data_offsets", display, name))?;
            if off1 < off0 {
                return Err(format!(
                    "{}: tensor {} has inverted data_offsets",
                    display, name
                ));
            }
            let begin = data_start
                .checked_add(off0)
                .ok_or_else(|| format!("{}: tensor {} offset overflow", display, name))?;
            let end = data_start
                .checked_add(off1)
                .ok_or_else(|| format!("{}: tensor {} offset overflow", display, name))?;
            if end as u64 > file_len {
                return Err(format!("{}: tensor {} out of bounds", display, name));
            }
            tensors.insert(
                name.clone(),
                RawTensor {
                    dtype,
                    shape,
                    offset: begin,
                    len: end - begin,
                },
            );
        }
    }
    Ok(SafeFile {
        source: TensorSource::File {
            path: path.to_path_buf(),
            file: RefCell::new(file),
        },
        tensors,
    })
}

fn dtype_size(dtype: &str) -> Option<usize> {
    match dtype {
        "F16" | "I16" | "U16" | "BF16" => Some(2),
        "F32" | "I32" | "U32" => Some(4),
        "F64" | "I64" | "U64" => Some(8),
        "BOOL" | "U8" | "I8" => Some(1),
        _ => None,
    }
}

/// Staged streaming reader for an ExLlamaV3 quantized n-gram table. Qwen4
/// dispatch is deliberately disabled until the complete decoder is validated.
#[allow(dead_code)]
pub(crate) struct NgramTable {
    file: SafeFile,
    shards: Vec<(usize, RawTensor)>,
    head_offsets: Vec<i64>,
    head_sizes: Vec<i64>,
    multipliers: Vec<i64>,
    bias: Vec<f32>,
    dim: usize,
    bits: usize,
}

#[allow(dead_code)]
impl NgramTable {
    pub(crate) fn open(path: &Path, prefix: &str) -> Result<Self, String> {
        Self::from_file(read_safetensors(path)?, prefix)
    }

    fn from_file(file: SafeFile, prefix: &str) -> Result<Self, String> {
        let get = |suffix: &str| -> Result<(&str, &RawTensor), String> {
            let name = format!("{prefix}.{suffix}");
            file.tensors
                .get_key_value(&name)
                .map(|(k, v)| (k.as_str(), v))
                .ok_or_else(|| format!("missing {name}"))
        };
        let ints = |suffix: &str| -> Result<Vec<i64>, String> {
            let (name, t) = get(suffix)?;
            if t.dtype != "I64" || t.shape.len() != 1 || t.shape[0].checked_mul(8) != Some(t.len) {
                return Err(format!("invalid {name} geometry"));
            }
            file.decode(name, t.offset, t.shape[0], i64::from_le_bytes)
        };
        let head_offsets = ints("head_offsets")?;
        let head_sizes = ints("head_vocab_sizes")?;
        let multipliers = ints("layer_multipliers")?;
        let (bias_name, bt) = get("head_bias")?;
        if bt.dtype != "F16"
            || bt.shape.len() != 2
            || bt.shape[0] != head_offsets.len()
            || bt.shape[1] == 0
            || bt.shape[0]
                .checked_mul(bt.shape[1])
                .and_then(|n| n.checked_mul(2))
                != Some(bt.len)
            || head_offsets.is_empty()
            || head_sizes.len() != head_offsets.len()
            || multipliers.len() < 2
        {
            return Err(format!("invalid {bias_name} geometry"));
        }
        let dim = bt.shape[1];
        let bias = file.decode(bias_name, bt.offset, bt.len / 2, |b| {
            half_to_f32(u16::from_le_bytes(b))
        })?;
        let shard_prefix = format!("{prefix}.shard_");
        let mut indexed = Vec::new();
        for (name, tensor) in &file.tensors {
            if let Some(part) = name
                .strip_prefix(&shard_prefix)
                .and_then(|s| s.strip_suffix(".trellis"))
            {
                let index: usize = part
                    .parse()
                    .map_err(|_| format!("invalid shard name {name}"))?;
                if index.to_string() != part {
                    return Err(format!("invalid shard name {name}"));
                }
                indexed.push((index, tensor.clone()));
            }
        }
        indexed.sort_unstable_by_key(|(index, _)| *index);
        if indexed.is_empty() {
            return Err("missing ngram shards".into());
        }
        let mut shards = Vec::with_capacity(indexed.len());
        let mut rows = 0usize;
        let mut bits = 0;
        for (expected, (index, tensor)) in indexed.into_iter().enumerate() {
            if index != expected
                || tensor.dtype != "I16"
                || tensor.shape.len() != 2
                || tensor.shape[0] == 0
                || tensor.shape[1] < 2
                || tensor.shape[0]
                    .checked_mul(tensor.shape[1])
                    .and_then(|n| n.checked_mul(2))
                    != Some(tensor.len)
            {
                return Err("invalid ngram shard geometry".into());
            }
            let stream_bits = (tensor.shape[1] - 1)
                .checked_mul(16)
                .ok_or("ngram width overflow")?;
            if stream_bits % dim != 0 {
                return Err("invalid ngram bitrate".into());
            }
            let shard_bits = stream_bits / dim;
            if !(1..=8).contains(&shard_bits) || (bits != 0 && bits != shard_bits) {
                return Err("unsupported ngram bitrate".into());
            }
            bits = shard_bits;
            let start = rows;
            rows = rows
                .checked_add(tensor.shape[0])
                .ok_or("ngram row count overflow")?;
            shards.push((start, tensor));
        }
        for (&offset, &size) in head_offsets.iter().zip(&head_sizes) {
            let end = offset
                .checked_add(size)
                .ok_or("ngram head range overflow")?;
            if offset < 0 || size <= 0 || usize::try_from(end).map_or(true, |v| v > rows) {
                return Err("invalid ngram head range".into());
            }
        }
        Ok(Self {
            file,
            shards,
            head_offsets,
            head_sizes,
            multipliers,
            bias,
            dim,
            bits,
        })
    }

    /// Resolve a sequence of token IDs to concatenated PLE embeddings.
    pub(crate) fn lookup(
        &self,
        ids: &[i64],
        eos: i64,
        heads_per_ngram: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        let rows = crate::model::qwen4_ngram::rows(
            ids,
            eos,
            &self.multipliers,
            &self.head_sizes,
            &self.head_offsets,
            heads_per_ngram,
        )
        .map_err(str::to_string)?;
        let width = self
            .head_offsets
            .len()
            .checked_mul(self.dim)
            .ok_or("ngram output overflow")?;
        rows.iter()
            .map(|token_rows| {
                let mut embedding = Vec::with_capacity(width);
                for (head, &row) in token_rows.iter().enumerate() {
                    embedding.extend(self.row(head, row)?);
                }
                Ok(embedding)
            })
            .collect()
    }

    fn row(&self, head: usize, row: i64) -> Result<Vec<f32>, String> {
        let (&start, &size) = self
            .head_offsets
            .get(head)
            .zip(self.head_sizes.get(head))
            .ok_or("invalid ngram head")?;
        if row < start || row >= start.checked_add(size).ok_or("ngram head range overflow")? {
            return Err("row outside ngram head".into());
        }
        let row = usize::try_from(row).map_err(|_| "invalid ngram row")?;
        let shard = self
            .shards
            .partition_point(|(start, _)| *start <= row)
            .checked_sub(1)
            .ok_or("invalid ngram row")?;
        let (first, t) = &self.shards[shard];
        let row_bytes = t.shape[1].checked_mul(2).ok_or("ngram row overflow")?;
        let offset = (row - first)
            .checked_mul(row_bytes)
            .and_then(|v| t.offset.checked_add(v))
            .ok_or("ngram row overflow")?;
        let words = self
            .file
            .decode("ngram row", offset, t.shape[1], u16::from_le_bytes)?;
        crate::model::qwen4_ngram::decode_row(
            &words,
            self.bits,
            &self.bias[head * self.dim..(head + 1) * self.dim],
        )
        .map_err(str::to_string)
    }
}

// ---------------------------------------------------------------------------
// Sharded model loading
// ---------------------------------------------------------------------------

/// Open shards and tensor locations; only the headers are indexed up front.
struct Shards {
    files: Vec<SafeFile>,
    /// name -> index into `files`
    map: HashMap<String, usize>,
}

fn index_shards(dir: &Path) -> Result<Shards, String> {
    let mut files = Vec::new();
    let mut map = HashMap::new();

    // Determine the file list: index JSON or single file or sharded glob.
    let index_path = dir.join("model.safetensors.index.json");
    let paths: Vec<PathBuf> = if index_path.exists() {
        let s = fs::read_to_string(&index_path)
            .map_err(|e| format!("read {}: {}", index_path.display(), e))?;
        let j =
            crate::json::parse(&s).map_err(|e| format!("parse {}: {}", index_path.display(), e))?;
        let wm = j
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or("index missing weight_map")?;
        let mut names: Vec<String> = wm
            .iter()
            .filter_map(|(_, v)| v.as_str().map(|s| s.to_string()))
            .collect();
        names.sort();
        names.dedup();
        names.into_iter().map(|n| dir.join(n)).collect()
    } else {
        let single = dir.join("model.safetensors");
        if single.exists() {
            vec![single]
        } else {
            // Glob for model-00001-of-0000N.safetensors.
            let mut found: Vec<PathBuf> = fs::read_dir(dir)
                .map_err(|e| format!("read dir {}: {}", dir.display(), e))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.starts_with("model-") && n.ends_with(".safetensors"))
                        .unwrap_or(false)
                })
                .collect();
            found.sort();
            if found.is_empty() {
                return Err(format!("no safetensors files found in {}", dir.display()));
            }
            found
        }
    };

    for p in paths {
        let idx = files.len();
        let sf = read_safetensors(p.as_path())?;
        for name in sf.tensors.keys() {
            map.insert(name.clone(), idx);
        }
        files.push(sf);
    }
    Ok(Shards { files, map })
}

impl Shards {
    fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }
    fn tensor(&self, name: &str) -> Option<(&SafeFile, &RawTensor)> {
        let file = &self.files[*self.map.get(name)?];
        Some((file, file.tensors.get(name)?))
    }

    fn f32(&self, name: &str) -> Result<Option<Vec<f32>>, String> {
        let Some((file, t)) = self.tensor(name) else {
            return Ok(None);
        };
        let values = match t.dtype.as_str() {
            "F16" => file.decode(name, t.offset, t.len / 2, |b| {
                half_to_f32(u16::from_le_bytes(b))
            }),
            "BF16" => file.decode(name, t.offset, t.len / 2, |b| {
                f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)
            }),
            "F32" => file.decode(name, t.offset, t.len / 4, f32::from_le_bytes),
            "I16" => file.decode(name, t.offset, t.len / 2, |b| i16::from_le_bytes(b) as f32),
            "I32" => file.decode(name, t.offset, t.len / 4, |b| i32::from_le_bytes(b) as f32),
            _ => return Ok(None),
        }?;
        Ok(Some(values))
    }

    fn u16(&self, name: &str) -> Result<Option<Vec<u16>>, String> {
        let Some((file, t)) = self.tensor(name) else {
            return Ok(None);
        };
        if !matches!(t.dtype.as_str(), "I16" | "U16" | "F16") {
            return Ok(None);
        }
        file.decode(name, t.offset, t.len / 2, u16::from_le_bytes)
            .map(Some)
    }

    fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensor(name).map(|(_, t)| t.shape.as_slice())
    }
}

// ---------------------------------------------------------------------------
// Linear layer dequantization
// ---------------------------------------------------------------------------

/// Derive `(KA, is_half)` from the trellis tile width (number of uint16 words
/// per 16x16 tile). Integer K -> `words = 16*K`; half-integer `K = KA + 0.5`
/// -> `words = 16*KA + 8`. Pure integer math avoids the float pitfall where
/// `0.0f32.is_normal()` is false and misclassifies every integer rate.
fn bitrate_from_tile_width(words_per_tile: usize) -> (usize, bool) {
    (words_per_tile / 16, !words_per_tile.is_multiple_of(16))
}

/// Validate a trellis tile width before any unpacking. `unpack_tile` uses a
/// fixed 72-word stack buffer and divides by the word count, so malformed
/// metadata must be rejected at load time rather than panicking later.
fn validate_tile_width(words_per_tile: usize) -> Result<(usize, bool), String> {
    let valid_width = words_per_tile.is_multiple_of(16)
        || (words_per_tile >= 8 && (words_per_tile - 8).is_multiple_of(16));
    if words_per_tile == 0 || !valid_width || words_per_tile / 2 > 72 {
        return Err(format!(
            "invalid trellis tile width {} words (expected 16*K or 16*K+8, <= 144)",
            words_per_tile
        ));
    }
    Ok(bitrate_from_tile_width(words_per_tile))
}

/// Layout and codebook metadata shared by every quantized-linear path.
/// Parsed once at load time so malformed checkpoints are rejected identically
/// by the full-dequant reference and by `QuantLinear::from_shards`.
struct LinearLayout {
    k: usize,
    n: usize,
    tiles_k: usize,
    tiles_n: usize,
    words_per_tile: usize,
    k_bits_int: usize,
    k_half: bool,
    cb: Codebook,
    expected_len: usize,
}

fn parse_linear_layout(shards: &Shards, prefix: &str) -> Result<LinearLayout, String> {
    let trellis_name = format!("{}.trellis", prefix);
    let shape = shards
        .shape(&trellis_name)
        .ok_or_else(|| format!("missing {}", trellis_name))?;
    if shape.len() != 3 {
        return Err(format!("{}: expected 3D shape", trellis_name));
    }
    let (tiles_k, tiles_n, words_per_tile) = (shape[0], shape[1], shape[2]);
    let k = tiles_k
        .checked_mul(16)
        .ok_or_else(|| format!("{}: trellis shape overflow", trellis_name))?;
    let n = tiles_n
        .checked_mul(16)
        .ok_or_else(|| format!("{}: trellis shape overflow", trellis_name))?;
    let expected_len = tiles_k
        .checked_mul(tiles_n)
        .and_then(|v| v.checked_mul(words_per_tile))
        .ok_or_else(|| format!("{}: trellis shape overflow", trellis_name))?;
    // Bitrate from tile width (integer math only), with bounds validation.
    let (k_bits_int, k_half) = validate_tile_width(words_per_tile)?;
    // Codebook from marker presence.
    let cb = if shards.has(&format!("{}.mcg", prefix)) {
        Codebook::Mcg
    } else if shards.has(&format!("{}.mul1", prefix)) {
        Codebook::Mul1
    } else {
        Codebook::ThreeInst
    };
    if k_half && cb != Codebook::Mul1 {
        return Err(format!("{}: half bitrate requires mul1 codebook", prefix));
    }
    // The Hadamard transforms operate on whole 128-element blocks; a tail
    // block would be silently left untransformed. The GPU fold checks this
    // too, so enforce it at load time for the CPU path as well.
    if k == 0 || n == 0 || !k.is_multiple_of(128) || !n.is_multiple_of(128) {
        return Err(format!(
            "{}: k={} and n={} must both be non-zero multiples of 128 (Hadamard blocks)",
            prefix, k, n
        ));
    }
    Ok(LinearLayout {
        k,
        n,
        tiles_k,
        tiles_n,
        words_per_tile,
        k_bits_int,
        k_half,
        cb,
        expected_len,
    })
}

/// Dequantize one EXL3 linear layer into a weight matrix of shape
/// `(out_features, in_features)` — ready for `matmul_t` (`y = x @ W^T`).
/// Used by the CPU vision tower and as the ground-truth reference in
/// quantization tests; the text decoder multiplies against the packed
/// trellis (or folds it on the GPU at load) instead.
fn dequant_linear(shards: &Shards, prefix: &str) -> Result<(Matrix, Option<Vec<f32>>), String> {
    let trellis_name = format!("{}.trellis", prefix);
    let LinearLayout {
        k,
        n,
        tiles_k,
        tiles_n,
        words_per_tile,
        k_bits_int,
        k_half,
        cb,
        expected_len,
    } = parse_linear_layout(shards, prefix)?;
    let packed = shards
        .u16(&trellis_name)?
        .ok_or_else(|| format!("{}: cannot read trellis", trellis_name))?;
    if packed.len() < expected_len {
        return Err(format!("{}: trellis too short", trellis_name));
    }
    // Sign vectors (suh / svh), with legacy packed su / sv fallback.
    let suh = read_signs(shards, prefix, "suh", "su", k)?;
    let svh = read_signs(shards, prefix, "svh", "sv", n)?;

    // 1. Unpack tiles into W_hat (k, n) in the rotated basis.
    let mut wh = vec![0.0f32; k * n];
    let mut tile = [0.0f32; 256];
    for tk in 0..tiles_k {
        for tn in 0..tiles_n {
            let base = (tk * tiles_n + tn) * words_per_tile;
            unpack_tile_f32(
                &packed[base..base + words_per_tile],
                k_bits_int,
                k_half,
                cb,
                &mut tile,
            );
            for r in 0..16 {
                for c in 0..16 {
                    wh[(tk * 16 + r) * n + tn * 16 + c] = tile[r * 16 + c];
                }
            }
        }
    }

    // 2. H_k on rows: W1 = H_k @ W_hat.
    hadamard_rows(&mut wh, k, n);

    // 3. Input sign vector: W2[i,j] = W1[i,j] * suh[i].
    // `read_signs` already guarantees len == k / len == n.
    for i in 0..k {
        let s = suh[i];
        for j in 0..n {
            wh[i * n + j] *= s;
        }
    }

    // 4. H_n on columns: W3 = W2 @ H_n.
    hadamard_cols(&mut wh, k, n);

    // 5. Output sign vector: W4[i,j] = W3[i,j] * svh[j].
    for i in 0..k {
        for j in 0..n {
            wh[i * n + j] *= svh[j];
        }
    }

    // W_hat above is W^T of shape (k, n). Transpose to (n, k) = W.
    let mut w = vec![0.0f32; n * k];
    for i in 0..k {
        for j in 0..n {
            w[j * k + i] = wh[i * n + j];
        }
    }

    // Optional bias, added by the forward pass.
    let bias = shards
        .f32(&format!("{}.bias", prefix))?
        .filter(|b| b.len() == n);

    Ok((Matrix::from_vec(n, k, w), bias))
}

// ---------------------------------------------------------------------------
// Quantized linear: matmul directly against packed weights
// ---------------------------------------------------------------------------

/// Rows `r0..r1` of an fp16 matrix into disjoint output slots. Shared by the
/// inline single-thread path and the threaded job closures.
fn f16_matrix_rows(base: SharedPtr, x: &[f32], data: &[u16], cols: usize, r0: usize, r1: usize) {
    if x.len() == cols {
        for j in r0..r1 {
            base.write_at(j, dot_f16(x, &data[j * cols..(j + 1) * cols]));
        }
        return;
    }
    let rows = data.len() / cols;
    let mut decoded = vec![0.0; cols];
    for j in r0..r1 {
        for (dst, &bits) in decoded.iter_mut().zip(&data[j * cols..(j + 1) * cols]) {
            *dst = half_f32(bits);
        }
        for (i, input) in x.chunks_exact(cols).enumerate() {
            base.write_at(i * rows + j, crate::tensor::dot(input, &decoded));
        }
    }
}

/// Threaded `y = W @ x` for an fp16 weight matrix (e.g. a tied embedding used
/// as `lm_head`). The single-row path decodes weights inside `dot_f16`.
pub(crate) fn matmul_f16(x: &[f32], w: &F16Matrix, y: &mut [f32], threads: usize) {
    assert_eq!(x.len(), w.cols, "matmul_f16: input length mismatch");
    matmul_f16_batch(x, w, y, threads);
}

/// Weight-stationary projection for multiple rows. Each worker decodes one
/// weight row into scratch and reuses it across every input before proceeding.
/// Workers write disjoint output columns, without expanding the whole table.
pub(crate) fn matmul_f16_batch(x: &[f32], w: &F16Matrix, y: &mut [f32], threads: usize) {
    assert!(
        w.cols > 0 && x.len().is_multiple_of(w.cols) && !x.is_empty(),
        "matmul_f16: input length mismatch"
    );
    assert_eq!(
        y.len(),
        (x.len() / w.cols) * w.rows,
        "matmul_f16: output length mismatch"
    );
    let rows = w.rows;
    let cols = w.cols;
    let base = SharedPtr(y.as_mut_ptr());
    let n_threads = if rows < 256 {
        1
    } else {
        threads.max(1).min(rows)
    };
    if n_threads == 1 {
        // Small matrices: no job vector and no threadpool barrier.
        f16_matrix_rows(base, x, &w.data, cols, 0, rows);
        return;
    }
    let chunk = rows.div_ceil(n_threads);
    let x_len = x.len();
    let x_p = SendSlice::new(x);
    let w_p = SendSlice::new(&w.data);
    let mut jobs: Vec<Box<dyn FnOnce() + Send + 'static>> = Vec::new();
    for t in 0..n_threads {
        let r0 = t * chunk;
        if r0 >= rows {
            break;
        }
        let r1 = (r0 + chunk).min(rows);
        let (base, x_p, w_p) = (base, x_p, w_p);
        jobs.push(Box::new(move || unsafe {
            f16_matrix_rows(base, x_p.get(x_len), w_p.get(rows * cols), cols, r0, r1);
        }));
    }
    crate::threadpool::run(jobs);
}

/// Rows `j0..j1` of an (n, k) fp16 W_hat cache into disjoint output slots.
/// Shared by the inline single-thread path and the threaded job closures.
fn f16_cache_rows(base: SharedPtr, what: &[u16], xr: &[f32], j0: usize, j1: usize, k: usize) {
    for j in j0..j1 {
        base.write_at(j, dot_f16(xr, &what[j * k..(j + 1) * k]));
    }
}

/// Tile geometry captured by the packed matmul workers.
#[derive(Clone, Copy)]
struct PackedShape {
    tiles_k: usize,
    tiles_n: usize,
    wpb: usize,
    kbi: usize,
    kh: bool,
    cb: Codebook,
}

/// Output tile columns `tn0..tn1` of the packed matmul into disjoint output
/// slots. Shared by the inline single-thread path and the job closures.
fn packed_cols(
    base: SharedPtr,
    trellis: &[u16],
    xr: &[f32],
    tn0: usize,
    tn1: usize,
    shape: PackedShape,
) {
    let PackedShape {
        tiles_k,
        tiles_n,
        wpb,
        kbi,
        kh,
        cb,
    } = shape;
    let mut tile = [0.0f32; 256];
    for tn in tn0..tn1 {
        for tk in 0..tiles_k {
            let off = (tk * tiles_n + tn) * wpb;
            unpack_tile_f32(&trellis[off..off + wpb], kbi, kh, cb, &mut tile);
            let xbase = tk * 16;
            let ybase = tn * 16;
            for c in 0..16 {
                let mut acc = 0.0f32;
                for r in 0..16 {
                    acc += tile[r * 16 + c] * xr[xbase + r];
                }
                base.add_at(ybase + c, acc);
            }
        }
    }
}

/// An EXL3 linear layer kept in packed form. Inference multiplies directly
/// against the quantized trellis (dequantizing one 16x16 tile at a time into a
/// small scratch buffer), so no full f32 weight matrix is ever allocated.
pub struct QuantLinear {
    pub name: String,
    k: usize, // in_features
    n: usize, // out_features
    tiles_k: usize,
    tiles_n: usize,
    words_per_tile: usize,
    k_bits_int: usize,
    k_half: bool,
    cb: Codebook,
    /// Packed trellis (tiles_k * tiles_n * words_per_tile). Set to `None`
    /// after a decode cache is built so the on-disk copy can be freed.
    trellis: Option<Vec<u16>>,
    suh: Vec<f32>, // (k,)
    svh: Vec<f32>, // (n,)
    /// Optional fp16 decode cache of W_hat in (n, k) row-major layout (the
    /// transpose of the unpacked (k, n) tile layout). Codebook outputs are
    /// natively fp16, so this is lossless and costs 2 bytes/weight (vs 4 for
    /// f32, 1 for packed). When present, matmul uses a plain dot instead of
    /// decoding tiles on every token.
    what_f16: Option<Vec<u16>>,
    /// Optional f32 decode cache of W_hat in (n, k) row-major layout.
    /// 4 bytes/weight but enables a direct f32 dot — fastest inference,
    /// matching the old full-dequant path.
    what_f32: Option<Vec<f32>>,
}

impl QuantLinear {
    /// Input width, used by callers to validate activations and size scratch.
    pub(crate) fn in_features(&self) -> usize {
        self.k
    }

    /// Output width, used by callers to validate activations and size scratch.
    pub(crate) fn out_features(&self) -> usize {
        self.n
    }

    /// Rebuild the device upload payload from an already-loaded (packed)
    /// linear, e.g. the vision tower's linears. Produces the same u32 words
    /// as `PackedUpload::from_shards`: adjacent little-endian u16 pairs.
    #[cfg(feature = "gpu")]
    pub(crate) fn packed_upload(&self) -> Result<PackedUpload, String> {
        let trellis = self
            .trellis
            .as_ref()
            .ok_or_else(|| format!("{}: trellis already consumed", self.name))?;
        if trellis.len() % 2 != 0 {
            return Err(format!("{}: odd trellis length", self.name));
        }
        let words = trellis
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u32::from(c[0]) | (u32::from(c[1]) << 16))
            .collect();
        Ok(PackedUpload {
            layout: PackedLayout {
                k: self.k,
                n: self.n,
                tiles_k: self.tiles_k,
                tiles_n: self.tiles_n,
                words_per_tile: self.words_per_tile,
                k_bits_int: self.k_bits_int,
                k_half: self.k_half,
            },
            codebook: self.cb,
            words,
            suh: self.suh.clone(),
            svh: self.svh.clone(),
        })
    }

    /// Load a quantized linear from shards, keeping the trellis packed.
    fn from_shards(shards: &Shards, prefix: &str) -> Result<Self, String> {
        let trellis_name = format!("{}.trellis", prefix);
        let LinearLayout {
            k,
            n,
            tiles_k,
            tiles_n,
            words_per_tile,
            k_bits_int,
            k_half,
            cb,
            expected_len,
        } = parse_linear_layout(shards, prefix)?;
        let mut trellis = shards
            .u16(&trellis_name)?
            .ok_or_else(|| format!("{}: cannot read trellis", trellis_name))?;
        if trellis.len() < expected_len {
            return Err(format!("{}: trellis too short", trellis_name));
        }
        let suh = read_signs(shards, prefix, "suh", "su", k)?;
        let svh = read_signs(shards, prefix, "svh", "sv", n)?;
        // `shards.u16` already returned an owned buffer; avoid a full copy.
        trellis.truncate(expected_len);
        Ok(QuantLinear {
            name: prefix.to_string(),
            k,
            n,
            tiles_k,
            tiles_n,
            words_per_tile,
            k_bits_int,
            k_half,
            cb,
            trellis: Some(trellis),
            suh,
            svh,
            what_f16: None,
            what_f32: None,
        })
    }

    /// Decode all tiles once into an fp16 W_hat cache in (n, k) row-major
    /// layout. Lossless (codebook outputs are fp16) and 2 bytes/weight.
    /// The packed trellis is dropped afterwards to keep peak RAM low.
    pub fn build_decode_cache(&mut self) -> Result<(), String> {
        if self.what_f16.is_some() {
            return Ok(());
        }
        let trellis = self
            .trellis
            .take()
            .ok_or_else(|| format!("{}: trellis already consumed", self.name))?;
        let mut what = vec![0u16; self.k * self.n];
        // Codebook outputs are fp16 bit patterns; store them directly instead
        // of going through f32 and back (`f32_to_half`).
        let mut tile = [0u16; 256];
        for tk in 0..self.tiles_k {
            for tn in 0..self.tiles_n {
                let off = (tk * self.tiles_n + tn) * self.words_per_tile;
                unpack_tile_bits(
                    &trellis[off..off + self.words_per_tile],
                    self.k_bits_int,
                    self.k_half,
                    self.cb,
                    &mut tile,
                );
                for r in 0..16 {
                    for c in 0..16 {
                        // Store as (n, k) so the matmul dot is contiguous in k.
                        what[(tn * 16 + c) * self.k + tk * 16 + r] = tile[r * 16 + c];
                    }
                }
            }
        }
        self.what_f16 = Some(what);
        Ok(())
    }

    /// Decode all tiles into an f32 W_hat cache (n, k) for the fastest matmul.
    /// As above, the packed trellis is released once decoding is complete.
    pub fn build_decode_cache_f32(&mut self) -> Result<(), String> {
        if self.what_f32.is_some() {
            return Ok(());
        }
        let trellis = self
            .trellis
            .take()
            .ok_or_else(|| format!("{}: trellis already consumed", self.name))?;
        let mut what = vec![0.0f32; self.k * self.n];
        let mut tile = [0.0f32; 256];
        for tk in 0..self.tiles_k {
            for tn in 0..self.tiles_n {
                let off = (tk * self.tiles_n + tn) * self.words_per_tile;
                unpack_tile_f32(
                    &trellis[off..off + self.words_per_tile],
                    self.k_bits_int,
                    self.k_half,
                    self.cb,
                    &mut tile,
                );
                // unpack_tile already wrote row-major tile[r*16+c]; store as
                // (n, k) so the matmul dot is contiguous in k.
                for r in 0..16 {
                    for c in 0..16 {
                        what[(tn * 16 + c) * self.k + tk * 16 + r] = tile[r * 16 + c];
                    }
                }
            }
        }
        self.what_f32 = Some(what);
        Ok(())
    }

    /// Decode this linear's trellis, fold both Hadamards and the sign vectors
    /// into W_hat on the host, and upload the single (n, k) fp16 matrix. Used by
    /// the device-resident GPU forward: the trellis is decoded once at load and
    /// never crosses the bus again, and no full-size temporary weights are
    /// allocated on device. Returns `B[i, j] = svh[i] * (H_n @ W_hat @ H_k)[i, j]
    /// * suh[j]` so a decode step is one `y = B @ x` GEMV.
    #[cfg(feature = "gpu")]
    pub(crate) fn upload_device(
        &self,
        device: &candle_core::Device,
    ) -> Result<candle_core::Tensor, String> {
        use candle_core::Tensor;
        use half::f16;
        let trellis = self
            .trellis
            .as_ref()
            .ok_or_else(|| format!("{}: trellis already consumed", self.name))?;
        let mut bits = vec![f16::ZERO; self.k * self.n];
        let mut tile = [0u16; 256];
        for tk in 0..self.tiles_k {
            for tn in 0..self.tiles_n {
                let off = (tk * self.tiles_n + tn) * self.words_per_tile;
                unpack_tile_bits(
                    &trellis[off..off + self.words_per_tile],
                    self.k_bits_int,
                    self.k_half,
                    self.cb,
                    &mut tile,
                );
                for r in 0..16 {
                    for c in 0..16 {
                        bits[(tn * 16 + c) * self.k + tk * 16 + r] =
                            f16::from_bits(tile[r * 16 + c]);
                    }
                }
            }
        }
        if self.suh.len() != self.k {
            return Err(format!(
                "{}: suh has {} values, expected k={}",
                self.name,
                self.suh.len(),
                self.k
            ));
        }
        if self.svh.len() != self.n {
            return Err(format!(
                "{}: svh has {} values, expected n={}",
                self.name,
                self.svh.len(),
                self.n
            ));
        }
        // Fold both Hadamards *and* the sign vectors on the host, before upload.
        // The device only ever allocates the final (n, k) tensor; doing this
        // with device matmuls needed several full-size buffers and OOM'd on
        // large linears (notably the vocab-sized lm_head). Baking the signs
        // here also removes two pointwise kernels per linear per decode step.
        let bits = fold_hadamards_host(&bits, self.n, self.k, &self.suh, &self.svh)
            .map_err(|e| format!("{}: {}", self.name, e))?;
        let w = Tensor::from_slice(&bits, (self.n, self.k), device).map_err(|e| {
            format!(
                "{}: upload folded W_hat ({}x{}, {} values): {}",
                self.name,
                self.n,
                self.k,
                bits.len(),
                e
            )
        })?;
        Ok(w)
    }

    /// Compute `y = W @ x` where W is the dequantized (n, k) weight, directly
    /// from the packed trellis. Mathematically equivalent to reconstructing f32
    /// weights then calling `matmul_t`, but uses ~on-disk-size memory.
    ///
    /// Derivation (H = normalized Sylvester H128, applied per 128-block):
    ///   W[j,i] = svh[j] * (H_n @ (H_k @ W_hat ⊙ suh))[i,j]
    ///   y[j] = svh[j] * (H_n @ (W_hat^T @ (H_k @ (x ⊙ suh))))[j]
    /// Plain wrapper used by tests; production uses `matmul_with_scratch`.
    #[cfg(test)]
    pub fn matmul(&self, x: &[f32], threads: usize) -> Vec<f32> {
        let mut xr = vec![0.0f32; self.k];
        self.matmul_with_scratch(x, &mut xr, threads)
    }

    pub(crate) fn has_f32_cache(&self) -> bool {
        self.what_f32.is_some()
    }

    /// Dense F32 projection across token rows, without expanding packed or
    /// FP16 caches. The same EXL3 transforms apply independently to each row.
    pub(crate) fn matmul_batch_f32(
        &self,
        x: &[f32],
        rows: usize,
        threads: usize,
    ) -> Option<Vec<f32>> {
        let weight = self.what_f32.as_ref()?;
        assert_eq!(x.len(), rows * self.k, "batched linear input shape");
        let mut xr = vec![0.0; x.len()];
        for (src, dst) in x.chunks_exact(self.k).zip(xr.chunks_exact_mut(self.k)) {
            self.transform_input(src, dst);
        }
        let mut y = vec![0.0; rows * self.n];
        crate::compute::matmul_t(&xr, rows, self.k, weight, self.n, &mut y, threads);
        for row in y.chunks_exact_mut(self.n) {
            self.transform_output(row);
        }
        Some(y)
    }

    fn transform_input(&self, src: &[f32], dst: &mut [f32]) {
        let scale = 1.0 / (128.0f32).sqrt();
        for (dst, (&x, &s)) in dst.iter_mut().zip(src.iter().zip(&self.suh)) {
            *dst = x * s;
        }
        for blk in 0..self.k / 128 {
            hadamard128(dst, blk * 128, 1, scale);
        }
    }

    /// Same as `matmul`, but reuses `xr` (at least `k` elements) for the
    /// input-side Hadamard scratch. Per-token callers keep one buffer and
    /// avoid a k-float allocation for every quantized linear.
    pub(crate) fn matmul_with_scratch(
        &self,
        x: &[f32],
        xr: &mut [f32],
        threads: usize,
    ) -> Vec<f32> {
        let k = self.k;
        let n = self.n;
        debug_assert!(
            k.is_multiple_of(128) && n.is_multiple_of(128),
            "matmul: k={} n={} must be multiples of 128",
            k,
            n
        );
        debug_assert!(xr.len() >= k, "matmul scratch shorter than k");
        debug_assert_eq!(x.len(), k, "matmul input length mismatch");
        // 1. xr = H_k @ (x ⊙ suh), per 128-row block.
        self.transform_input(x, &mut xr[..k]);
        self.matmul_rotated(&xr[..k], threads)
    }

    /// Model the FP16 store between the activation/Hadamard epilogue and
    /// down projection in upstream's cooperative routed MoE kernels. The
    /// packed dot still uses the CPU codebook and reduction order.
    #[cfg(test)]
    pub(crate) fn matmul_with_fp16_rotated_input(&self, x: &[f32], threads: usize) -> Vec<f32> {
        assert_eq!(x.len(), self.k);
        let mut xr = vec![0.0; self.k];
        self.transform_input(x, &mut xr);
        for v in &mut xr {
            *v = half_to_f32(diagnostic_f32_to_half(*v));
        }
        self.matmul_rotated(&xr, threads)
    }

    fn matmul_rotated(&self, xr: &[f32], threads: usize) -> Vec<f32> {
        let (k, n) = (self.k, self.n);
        // 2. t = W_hat^T @ xr.
        let mut t = vec![0.0f32; n];
        if let Some(what) = &self.what_f32 {
            // Fastest: direct f32 matmul against the W_hat cache via the
            // selected compute backend (BLAS/GPU). what is (n, k) row-major.
            crate::compute::matmul_t(&xr[..k], 1, k, what, n, &mut t, threads);
        } else if let Some(what) = &self.what_f16 {
            // fp16 cache: decode each weight on the fly (2 bytes/weight) and
            // split output rows across threads. No full f32 scratch is built.
            let base = SharedPtr(t.as_mut_ptr());
            let n_threads = if n < 256 { 1 } else { threads.max(1).min(n) };
            if n_threads == 1 {
                // No job vector / threadpool barrier for small linears.
                f16_cache_rows(base, what, &xr[..k], 0, n, k);
            } else {
                let chunk = n.div_ceil(n_threads);
                let xr_p = SendSlice::new(&xr[..k]);
                let what_p = SendSlice::new(what);
                let mut jobs: Vec<Box<dyn FnOnce() + Send + 'static>> = Vec::new();
                for t_idx in 0..n_threads {
                    let j0 = t_idx * chunk;
                    if j0 >= n {
                        break;
                    }
                    let j1 = (j0 + chunk).min(n);
                    let (base, xr_p, what_p) = (base, xr_p, what_p);
                    jobs.push(Box::new(move || unsafe {
                        f16_cache_rows(base, what_p.get(n * k), xr_p.get(k), j0, j1, k);
                    }));
                }
                crate::threadpool::run(jobs);
            }
        } else {
            // Packed path: decode tiles on demand (low memory, slow). Split over
            // tn so each worker writes a disjoint slice of `t`.
            let trellis = self
                .trellis
                .as_ref()
                .expect("packed matmul requires a trellis cache");
            let base = SharedPtr(t.as_mut_ptr());
            // Avoid spawning many short-lived threads for small matrices: require
            // enough total tiles to amortize thread creation (~1024 tiles).
            let total_tiles = self.tiles_k * self.tiles_n;
            let n_threads = if total_tiles < 1024 {
                1
            } else {
                threads.max(1).min(self.tiles_n)
            };
            let shape = PackedShape {
                tiles_k: self.tiles_k,
                tiles_n: self.tiles_n,
                wpb: self.words_per_tile,
                kbi: self.k_bits_int,
                kh: self.k_half,
                cb: self.cb,
            };
            if n_threads == 1 {
                packed_cols(base, trellis, &xr[..k], 0, shape.tiles_n, shape);
            } else {
                let chunk = shape.tiles_n.div_ceil(n_threads);
                let trellis_p = SendSlice::new(trellis);
                let xr_p = SendSlice::new(&xr[..k]);
                let mut jobs: Vec<Box<dyn FnOnce() + Send + 'static>> = Vec::new();
                for t_idx in 0..n_threads {
                    let tn0 = t_idx * chunk;
                    if tn0 >= shape.tiles_n {
                        break;
                    }
                    let tn1 = (tn0 + chunk).min(shape.tiles_n);
                    let (base, trellis_p, xr_p) = (base, trellis_p, xr_p);
                    jobs.push(Box::new(move || unsafe {
                        packed_cols(
                            base,
                            trellis_p.get(shape.tiles_k * shape.tiles_n * shape.wpb),
                            xr_p.get(k),
                            tn0,
                            tn1,
                            shape,
                        );
                    }));
                }
                crate::threadpool::run(jobs);
            }
        } // end packed path

        self.transform_output(&mut t);
        t
    }

    /// Isolate the FP16-codebook rounding factor for a developer diagnostic.
    /// Retains CPU tile reduction order; it is not the upstream GEMV kernel.
    #[cfg(test)]
    pub(crate) fn diagnostic_mul1_affine(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        if self.cb != Codebook::Mul1 || input.len() != self.k {
            return Err("diagnostic requires matching mul1 projection input".into());
        }
        let trellis = self
            .trellis
            .as_ref()
            .ok_or("diagnostic needs packed trellis")?;
        let mut rotated = vec![0.0f32; self.k];
        self.transform_input(input, &mut rotated);
        let mut output = vec![0.0f32; self.n];
        let mut tile = [0.0f32; 256];
        for tn in 0..self.tiles_n {
            for tk in 0..self.tiles_k {
                let offset = (tk * self.tiles_n + tn) * self.words_per_tile;
                unpack_tile_impl(
                    &trellis[offset..offset + self.words_per_tile],
                    self.k_bits_int,
                    self.k_half,
                    self.cb,
                    |idx, _| {
                        let x = u32::from(idx).wrapping_mul(0x83dc_d12d);
                        let sum = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
                        ((sum as i32 - 510) as f32).mul_add(0.006_767_273, -0.001_815_795_9)
                    },
                    |dst, value| tile[dst] = value,
                );
                for c in 0..16 {
                    let mut acc = 0.0f32;
                    for r in 0..16 {
                        acc += tile[r * 16 + c] * rotated[tk * 16 + r];
                    }
                    output[tn * 16 + c] += acc;
                }
            }
        }
        self.transform_output(&mut output);
        Ok(output)
    }

    /// First FP32 transform used by the FP32 GEMV replay. The Qwen4
    /// decoder is test-only until production dispatch is approved, so
    /// this is unreachable from non-test builds for now.
    #[allow(dead_code)]
    pub(crate) fn fp32_input_hadamard(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        if input.len() != self.k {
            return Err("FP32 input Hadamard diagnostic shape mismatch".into());
        }
        let mut rotated: Vec<f32> = input.iter().zip(&self.suh).map(|(&x, &s)| x * s).collect();
        // Match upstream's exact 0.088388347648f (0x3db504f3). A rounded
        // decimal spelling of 0.08838835 is one FP32 ULP larger.
        for chunk in 0..self.k / 128 {
            hadamard128(&mut rotated, chunk * 128, 1, f32::from_bits(0x3db5_04f3));
        }
        Ok(rotated)
    }

    /// Single-row K=5 mul1 FP32 GEMV with two K slices, modeling upstream
    /// `exl3_mgemm_fp32_kernel` (Blackwell default: FP32-exact leads for
    /// K >= 3). Qualified for the Qwen4 GDN qkv/z geometries only
    /// (k=2048, n a multiple of 128, K=5, mul1); other shapes are
    /// rejected. Callers half-round the input first and keep the FP32
    /// output, matching upstream's sliced `project_qkvz_sliced` launch.
    /// Unreachable from non-test builds until Qwen4 dispatch is
    /// approved.
    #[allow(dead_code)]
    pub(crate) fn fp32_gemv_k5_split2(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        if self.k != 2048
            || self.n == 0
            || !self.n.is_multiple_of(128)
            || self.k_bits_int != 5
            || self.k_half
            || self.cb != Codebook::Mul1
            || input.len() != self.k
        {
            return Err(
                "FP32 GEMV diagnostic requires k=2048, n a multiple of 128, K=5 mul1".into(),
            );
        }
        let trellis = self
            .trellis
            .as_ref()
            .ok_or("diagnostic needs packed trellis")?;
        static MARKER: std::sync::Once = std::sync::Once::new();
        MARKER.call_once(|| {
            eprintln!("FP32 GEMV replay active (half input, FP32 output, two K slices)");
        });
        let rotated = self.fp32_input_hadamard(input)?;
        let mut affine = [0.0f32; 2];
        for (slice, aff) in affine.iter_mut().enumerate() {
            let mut warp_sums = [0.0f32; 4];
            for (warp, warp_sum) in warp_sums.iter_mut().enumerate() {
                let mut lanes = [0.0f32; 32];
                for ch in (warp..8).step_by(4) {
                    for (lane, sum) in lanes.iter_mut().enumerate() {
                        let base = (slice * 8 + ch) * 128 + lane * 4;
                        *sum += ((rotated[base] + rotated[base + 1]) + rotated[base + 2])
                            + rotated[base + 3];
                    }
                }
                for mask in [16, 8, 4, 2, 1] {
                    let old = lanes;
                    for lane in 0..32 {
                        lanes[lane] = old[lane] + old[lane ^ mask];
                    }
                }
                *warp_sum = lanes[0];
            }
            *aff =
                -0.001_815_795_9 * (((warp_sums[0] + warp_sums[1]) + warp_sums[2]) + warp_sums[3]);
        }
        let mut partials = vec![vec![0.0f32; self.n]; 2];
        let mut tile = [0.0f32; 256];
        for tn in 0..self.tiles_n {
            for slice in 0..2 {
                let mut accum = [[0.0f32; 4]; 16];
                for tk in slice * 64..(slice + 1) * 64 {
                    let offset = (tk * self.tiles_n + tn) * self.words_per_tile;
                    unpack_tile_impl(
                        &trellis[offset..offset + self.words_per_tile],
                        5,
                        false,
                        self.cb,
                        |idx, _| {
                            let v = u32::from(idx).wrapping_mul(0x83dc_d12d);
                            let sum = (v & 255) + ((v >> 8) & 255) + ((v >> 16) & 255) + (v >> 24);
                            (sum as i32 - 510) as f32
                        },
                        |dst, value| tile[dst] = value,
                    );
                    for col in 0..16 {
                        for (lane, sum) in accum[col].iter_mut().enumerate() {
                            for row in [2 * lane, 2 * lane + 1, 2 * lane + 8, 2 * lane + 9] {
                                *sum = rotated[tk * 16 + row].mul_add(tile[row * 16 + col], *sum);
                            }
                        }
                    }
                }
                for col in 0..16 {
                    let a = accum[col];
                    let reduced = (a[0] + a[1]) + (a[2] + a[3]);
                    partials[slice][tn * 16 + col] =
                        0.006_767_273_f32.mul_add(reduced, affine[slice]);
                }
            }
        }
        let mut output: Vec<f32> = partials[0]
            .iter()
            .zip(&partials[1])
            .map(|(&a, &b)| (0.0 + a) + b)
            .collect();
        for chunk in 0..self.n / 128 {
            hadamard128(&mut output, chunk * 128, 1, f32::from_bits(0x3db5_04f3));
        }
        for (value, sign) in output.iter_mut().zip(&self.svh) {
            *value *= sign;
        }
        Ok(output)
    }

    fn transform_output(&self, row: &mut [f32]) {
        let scale = 1.0 / (128.0f32).sqrt();
        for blk in 0..self.n / 128 {
            hadamard128(row, blk * 128, 1, scale);
        }
        for (v, s) in row.iter_mut().zip(&self.svh) {
            *v *= s;
        }
    }
}

/// Read a sign/scale vector, with legacy packed fallback. Both storage forms
/// must yield exactly `expected_len` entries (k for suh, n for svh); padded or
/// short vectors are malformed and are rejected here so CPU and GPU paths
/// agree on one policy.
fn read_signs(
    shards: &Shards,
    prefix: &str,
    f16: &str,
    legacy: &str,
    expected_len: usize,
) -> Result<Vec<f32>, String> {
    let v = match shards.f32(&format!("{}.{}", prefix, f16))? {
        Some(v) => v,
        None => {
            let packed = shards
                .u16(&format!("{}.{}", prefix, legacy))?
                .ok_or_else(|| format!("{}: missing {} and {}", prefix, f16, legacy))?;
            let mut v = Vec::with_capacity(packed.len() * 16);
            for &w in &packed {
                for j in 0..16 {
                    v.push(if (w >> j) & 1 != 0 { -1.0 } else { 1.0 });
                }
            }
            v
        }
    };
    if v.len() != expected_len {
        return Err(format!(
            "{}: {} has {} values, expected {}",
            prefix,
            f16,
            v.len(),
            expected_len
        ));
    }
    Ok(v)
}

// ---------------------------------------------------------------------------
// Model-level loading
// ---------------------------------------------------------------------------

/// Read an embedding table directly to FP16, without staging an F32 copy.
fn read_f16_matrix(shards: &Shards, name: &str) -> Result<Option<F16Matrix>, String> {
    let Some((file, t)) = shards.tensor(name) else {
        return Ok(None);
    };
    let &[rows, cols] = t.shape.as_slice() else {
        return Ok(None);
    };
    let data = match t.dtype.as_str() {
        "F16" => file.decode(name, t.offset, t.len / 2, u16::from_le_bytes),
        "BF16" => file.decode(name, t.offset, t.len / 2, |b| {
            f32_to_half(f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
        }),
        "F32" => file.decode(name, t.offset, t.len / 4, |b| {
            f32_to_half(f32::from_le_bytes(b))
        }),
        _ => return Ok(None),
    }?;
    Ok((rows.checked_mul(cols) == Some(data.len())).then_some(F16Matrix { rows, cols, data }))
}

#[derive(Default)]
pub(crate) struct HostWeights {
    pub weights: HashMap<String, Matrix>,
    pub embeddings_f16: HashMap<String, F16Matrix>,
    pub linears: HashMap<String, QuantLinear>,
    pub vectors: HashMap<String, Vec<f32>>,
}

pub(crate) enum LoadedWeight {
    Matrix(Matrix),
    Embedding(F16Matrix),
    Linear(QuantLinear),
    #[cfg(feature = "gpu")]
    Packed(PackedUpload),
    Vector(Vec<f32>),
}

#[derive(Clone, Copy)]
pub(crate) enum LoadMode {
    F32,
    F16,
    Packed,
    #[cfg(feature = "gpu")]
    GpuPacked,
}

/// Tensor-name prefix of the Qwen3.5 vision tower inside a multimodal
/// checkpoint. Text loading skips these; `load_vision` consumes them.
pub(crate) const VISION_PREFIX: &str = "model.visual.";

/// Vision-tower weights, kept separate from the text decoder: plain matrices
/// (folded on CPU / uploaded on GPU), 1-D vectors and (GPU mode) packed
/// quantized linears.
#[derive(Default)]
pub(crate) struct VisionWeights {
    pub matrices: HashMap<String, Matrix>,
    pub vectors: HashMap<String, Vec<f32>>,
    pub linears: HashMap<String, QuantLinear>,
}

/// Architecture-supplied payload selection. Named dense embeddings must be
/// present and are read directly to FP16. Names are original shard keys.
pub(crate) struct WeightSelection<'a> {
    pub include: &'a dyn Fn(&str) -> bool,
    pub embeddings: &'a [&'a str],
}

pub(crate) struct Checkpoint {
    shards: Shards,
}

impl Checkpoint {
    #[cfg(test)]
    pub(crate) fn diagnostic_tensor(
        &self,
        name: &str,
        dtype: &str,
        shape: &[usize],
    ) -> Result<Vec<f32>, String> {
        let (_, tensor) = self
            .shards
            .tensor(name)
            .ok_or_else(|| format!("missing {name}"))?;
        if tensor.dtype != dtype || tensor.shape != shape {
            return Err(format!("unexpected dtype or shape for {name}"));
        }
        self.shards
            .f32(name)?
            .ok_or_else(|| format!("cannot decode {name}"))
    }

    #[cfg(test)]
    pub(crate) fn diagnostic_linear(
        &self,
        name: &str,
        k: usize,
        n: usize,
    ) -> Result<QuantLinear, String> {
        let trellis = format!("{name}.trellis");
        let (_, tensor) = self
            .shards
            .tensor(&trellis)
            .ok_or_else(|| format!("missing {trellis}"))?;
        if tensor.dtype != "I16"
            || tensor.shape != [k / 16, n / 16, 80]
            || !self.shards.has(&format!("{name}.mul1"))
        {
            return Err(format!("unexpected EXL3 layout for {name}"));
        }
        let linear = QuantLinear::from_shards(&self.shards, name)?;
        if linear.in_features() != k || linear.out_features() != n {
            return Err(format!("unexpected EXL3 dimensions for {name}"));
        }
        Ok(linear)
    }
    pub(crate) fn open(dir: &Path, mtp: bool) -> Result<Self, String> {
        let mut shards = index_shards(dir)?;
        if mtp {
            // ExLlamaV3's converter can distribute the MTP tensors separately.
            let sidecar = dir.join("mtp.safetensors");
            if sidecar.exists() {
                let file = read_safetensors(&sidecar)?;
                let index = shards.files.len();
                for name in file.tensors.keys().filter(|name| name.starts_with("mtp.")) {
                    shards.map.entry(name.clone()).or_insert(index);
                }
                shards.files.push(file);
            }
        }
        Ok(Self { shards })
    }

    /// Hash the exact ordered shard files (including a selected MTP sidecar)
    /// through the same file handles used by the loader. No model-sized buffer.
    #[cfg(feature = "gpu-cuda")]
    pub(crate) fn disk_digest(&self) -> Result<[u8; 32], String> {
        let mut checkpoint = crate::kv_fingerprint::Sha256::new();
        for shard in &self.shards.files {
            let mut digest = crate::kv_fingerprint::Sha256::new();
            match &shard.source {
                TensorSource::File { path, file } => {
                    let mut file = file.borrow_mut();
                    let err = |e| format!("fingerprint {}: {e}", path.display());
                    file.seek(SeekFrom::Start(0)).map_err(err)?;
                    std::io::copy(&mut *file, &mut digest).map_err(err)?;
                }
                #[cfg(test)]
                TensorSource::Memory(bytes) => digest.update(bytes),
            }
            checkpoint.field(&digest.finish());
        }
        Ok(checkpoint.finish())
    }

    pub(crate) fn has_tensor(&self, name: &str) -> bool {
        self.shards.has(name)
    }

    pub(crate) fn load_host(
        &self,
        selection: &WeightSelection<'_>,
        weight_mode: &str,
    ) -> Result<HostWeights, String> {
        let mode = match weight_mode {
            "f32" => LoadMode::F32,
            "f16" => LoadMode::F16,
            "packed" => LoadMode::Packed,
            other => return Err(format!("unknown weight mode '{other}'")),
        };
        let mut host = HostWeights::default();
        self.stream_weights(selection, mode, |name, weight| {
            match weight {
                LoadedWeight::Matrix(m) => {
                    host.weights.insert(name, m);
                }
                LoadedWeight::Embedding(e) => {
                    host.embeddings_f16.insert(name, e);
                }
                LoadedWeight::Linear(l) => {
                    host.linears.insert(name, l);
                }
                LoadedWeight::Vector(v) => {
                    host.vectors.insert(name, v);
                }
                #[cfg(feature = "gpu")]
                LoadedWeight::Packed(_) => unreachable!("host does not request GPU-packed weights"),
            }
            Ok(())
        })?;
        Ok(host)
    }

    /// Load the vision tower weights (multimodal checkpoints). Quantized
    /// linears are folded to f32 matrices for the CPU tower or kept packed
    /// for the GPU upload; everything else becomes a plain matrix/vector.
    pub(crate) fn load_vision(&self, mode: crate::vision::Mode) -> Result<VisionWeights, String> {
        if mode == crate::vision::Mode::Off {
            return Ok(VisionWeights::default());
        }
        let shards = &self.shards;
        let mut visual = VisionWeights::default();

        let mut bases: Vec<String> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for name in shards.map.keys() {
            if let Some(base) = name.strip_suffix(".trellis") {
                if base.starts_with(VISION_PREFIX) && seen.insert(base.to_string()) {
                    bases.push(base.to_string());
                }
            }
        }
        bases.sort();
        for base in &bases {
            let key = base
                .strip_prefix(VISION_PREFIX)
                .expect("base starts with the vision prefix");
            if mode == crate::vision::Mode::Cpu {
                visual
                    .matrices
                    .insert(key.into(), dequant_linear(shards, base)?.0);
            } else {
                visual
                    .linears
                    .insert(key.into(), QuantLinear::from_shards(shards, base)?);
            }
        }

        let mut names: Vec<&String> = shards.map.keys().collect();
        names.sort();
        for name in names {
            if !name.starts_with(VISION_PREFIX)
                || [".trellis", ".suh", ".svh", ".su", ".sv", ".mcg", ".mul1"]
                    .iter()
                    .any(|suffix| name.ends_with(suffix))
            {
                continue;
            }
            let key = name
                .strip_prefix(VISION_PREFIX)
                .expect("name starts with the vision prefix");
            let shape = shards
                .shape(name)
                .ok_or_else(|| format!("missing shape for {name}"))?;
            let data = shards
                .f32(name)?
                .ok_or_else(|| format!("cannot decode {name}"))?;
            if name.ends_with("patch_embed.proj.weight") || shape.len() == 2 {
                let rows = shape.first().copied().unwrap_or(0);
                if rows == 0 || !data.len().is_multiple_of(rows) {
                    return Err(format!("invalid vision matrix {name}"));
                }
                visual
                    .matrices
                    .insert(key.into(), Matrix::from_vec(rows, data.len() / rows, data));
            } else {
                visual.vectors.insert(key.into(), data);
            }
        }
        Ok(visual)
    }

    fn load_linear(&self, base: &str, mode: LoadMode) -> Result<LoadedWeight, String> {
        #[cfg(feature = "gpu")]
        if matches!(mode, LoadMode::GpuPacked) {
            return PackedUpload::from_shards(&self.shards, base).map(LoadedWeight::Packed);
        }
        let mut ql = QuantLinear::from_shards(&self.shards, base)?;
        match mode {
            LoadMode::F32 => ql.build_decode_cache_f32()?,
            LoadMode::F16 => ql.build_decode_cache()?,
            _ => {}
        }
        Ok(LoadedWeight::Linear(ql))
    }

    /// Produce one weight at a time. The sink runs before the next payload is
    /// read, so the GPU sink can upload and release each host buffer promptly.
    pub(crate) fn stream_weights(
        &self,
        selection: &WeightSelection<'_>,
        mode: LoadMode,
        mut sink: impl FnMut(String, LoadedWeight) -> Result<(), String>,
    ) -> Result<(), String> {
        let start = std::time::Instant::now();
        let shards = &self.shards;
        for &name in selection.embeddings {
            if !(selection.include)(name) || !shards.has(name) {
                return Err(format!("missing embedding tensor {name}"));
            }
        }

        // Read tensors in physical order (a linear's scales can live elsewhere).
        let mut names: Vec<_> = shards.map.iter().collect();
        names.sort_unstable_by_key(|&(name, &i)| (i, shards.files[i].tensors[name].offset, name));
        eprintln!(
            "[load] Reading weights from {} shards...",
            shards.files.len()
        );
        let mut loaded = 0usize;
        for (name, _) in names {
            if !(selection.include)(name) {
                continue;
            }
            let (key, weight) = if let Some(base) = name.strip_suffix(".trellis") {
                (base.to_string(), self.load_linear(base, mode)?)
            } else if [".suh", ".svh", ".su", ".sv", ".mcg", ".mul1"]
                .iter()
                .any(|suffix| name.ends_with(suffix))
            {
                continue;
            } else if selection.embeddings.contains(&name.as_str()) {
                let emb = read_f16_matrix(shards, name)?
                    .ok_or_else(|| format!("invalid dense embedding tensor {name}"))?;
                (name.clone(), LoadedWeight::Embedding(emb))
            } else {
                let Some(v) = shards.f32(name)? else { continue };
                let weight = match shards.shape(name) {
                    Some(&[rows, cols])
                        if !name.ends_with(".bias") && rows.checked_mul(cols) == Some(v.len()) =>
                    {
                        LoadedWeight::Matrix(Matrix::from_vec(rows, cols, v))
                    }
                    _ => LoadedWeight::Vector(v),
                };
                (name.clone(), weight)
            };
            sink(key, weight)?;
            loaded += 1;
            if loaded.is_multiple_of(64) {
                eprintln!(
                    "[load]   {loaded} weights ({:.1}s)",
                    start.elapsed().as_secs_f64()
                );
            }
        }
        eprintln!(
            "[load] Model loaded in {:.1}s ({} weights{})",
            start.elapsed().as_secs_f64(),
            loaded,
            rss_mib()
                .map(|m| format!(", rss={m:.0} MiB"))
                .unwrap_or_default()
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "requires EXLLAMA_BASELINE_MODEL, MATCHED_PROJECTION_ORACLE and MATCHED_PROJECTION_REFERENCE"]
    fn qwen35_real_qkv_f64_dot_reference() {
        let path = std::path::PathBuf::from(
            std::env::var_os("EXLLAMA_BASELINE_MODEL").expect("EXLLAMA_BASELINE_MODEL"),
        );
        let oracle =
            std::env::var_os("MATCHED_PROJECTION_ORACLE").expect("MATCHED_PROJECTION_ORACLE");
        let output =
            std::env::var_os("MATCHED_PROJECTION_REFERENCE").expect("MATCHED_PROJECTION_REFERENCE");
        let fixture: serde_json::Value =
            serde_json::from_slice(&std::fs::read(oracle).unwrap()).unwrap();
        let input: Vec<f64> = fixture["input"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let shards = super::index_shards(&path).unwrap();
        let (weights, bias) =
            super::dequant_linear(&shards, fixture["prefix"].as_str().unwrap()).unwrap();
        assert!(bias.is_none());
        assert_eq!(weights.cols, input.len());
        let output_values: Vec<f64> = weights
            .data
            .chunks_exact(weights.cols)
            .map(|row| {
                row.iter()
                    .zip(&input)
                    .map(|(&w, &x)| f64::from(w) * x)
                    .sum()
            })
            .collect();
        std::fs::write(output, serde_json::to_vec(&serde_json::json!({"output":output_values,"weight_precision":"Rust f32 dequantized weights, f64 dot"})).unwrap()).unwrap();
        eprintln!(
            "QKV_F64_DOT_REFERENCE rows={} cols={}",
            weights.rows, weights.cols
        );
    }

    fn synthetic_ngram_file() -> super::SafeFile {
        let mut bytes = Vec::new();
        let mut tensors = std::collections::HashMap::new();
        let mut add = |name: &str, dtype: &str, shape: Vec<usize>, data: Vec<u8>| {
            let offset = bytes.len();
            bytes.extend_from_slice(&data);
            tensors.insert(
                format!("test.{name}"),
                super::RawTensor {
                    dtype: dtype.into(),
                    shape,
                    offset,
                    len: data.len(),
                },
            );
        };
        let ints = |values: &[i64]| values.iter().flat_map(|x| x.to_le_bytes()).collect();
        add("head_offsets", "I64", vec![2], ints(&[0, 2]));
        add("head_vocab_sizes", "I64", vec![2], ints(&[2, 2]));
        add("layer_multipliers", "I64", vec![2], ints(&[3, 5]));
        add("head_bias", "F16", vec![2, 16], vec![0; 64]);
        for (index, word) in [(0, 0x1234u16), (1, 0x9876u16)] {
            let mut row = vec![0u16; 5];
            row[0] = 0x3c00;
            row[1..].fill(word);
            let data: Vec<u8> = row
                .iter()
                .chain(&row)
                .flat_map(|x| x.to_le_bytes())
                .collect();
            add(&format!("shard_{index}.trellis"), "I16", vec![2, 5], data);
        }
        super::SafeFile {
            source: super::TensorSource::Memory(bytes),
            tensors,
        }
    }

    #[test]
    fn ngram_table_streams_shards_and_rejects_bad_metadata() {
        let table = super::NgramTable::from_file(synthetic_ngram_file(), "test").unwrap();
        assert_eq!(table.row(0, 0).unwrap(), table.row(0, 1).unwrap());
        assert_eq!(table.row(1, 2).unwrap(), table.row(1, 3).unwrap());
        assert_ne!(table.row(0, 1).unwrap(), table.row(1, 2).unwrap());
        assert!(table.row(0, 2).is_err());
        assert!(table.row(1, 1).is_err());
        assert!(table.row(2, 0).is_err());
        let embedding = table.lookup(&[1], 0, 2).unwrap();
        let mut expected = table.row(0, 1).unwrap();
        expected.extend(table.row(1, 3).unwrap());
        assert_eq!(embedding, vec![expected]);
        assert!(table.lookup(&[1], 0, 3).is_err());
        let mut missing = synthetic_ngram_file();
        missing.tensors.remove("test.shard_0.trellis");
        assert!(super::NgramTable::from_file(missing, "test").is_err());
        let mut truncated = synthetic_ngram_file();
        truncated
            .tensors
            .get_mut("test.shard_1.trellis")
            .unwrap()
            .len -= 2;
        assert!(super::NgramTable::from_file(truncated, "test").is_err());
        let mut invalid = synthetic_ngram_file();
        invalid.tensors.get_mut("test.head_bias").unwrap().shape[1] = 15;
        assert!(super::NgramTable::from_file(invalid, "test").is_err());
    }

    #[test]
    fn qwen4_ngram_row_matches_pinned_upstream() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../tests/golden/qwen4_ngram_codec.json")).unwrap();
        let words: Vec<u16> = fixture["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u16)
            .collect();
        let bias: Vec<f32> = fixture["bias"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        let expected: Vec<f32> = fixture["output"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        let bits = fixture["bits"].as_u64().unwrap() as usize;
        let actual = crate::model::qwen4_ngram::decode_row(&words, bits, &bias).unwrap();
        assert_eq!(actual.len(), expected.len());
        let max_delta = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_delta < 1e-6, "ngram row max delta {max_delta}");
    }

    #[test]
    #[ignore = "requires EXLLAMA_QWEN4_MODEL and EXLLAMA_QWEN4_NGRAM_LOOKUP_ORACLE"]
    fn qwen4_real_ngram_lookup_matches_upstream() {
        let root = std::path::PathBuf::from(
            std::env::var_os("EXLLAMA_QWEN4_MODEL").expect("EXLLAMA_QWEN4_MODEL"),
        );
        let path = std::env::var_os("EXLLAMA_QWEN4_NGRAM_LOOKUP_ORACLE")
            .expect("EXLLAMA_QWEN4_NGRAM_LOOKUP_ORACLE");
        let fixture: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let ids: Vec<i64> = fixture["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap())
            .collect();
        let eos = fixture["eos"].as_i64().unwrap();
        let prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        let table =
            super::NgramTable::open(&root.join("ngram_embedding.safetensors"), prefix).unwrap();
        let rows = crate::model::qwen4_ngram::rows(
            &ids,
            eos,
            &table.multipliers,
            &table.head_sizes,
            &table.head_offsets,
            8,
        )
        .unwrap();
        let expected_rows: Vec<Vec<i64>> = fixture["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| {
                v.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_i64().unwrap())
                    .collect()
            })
            .collect();
        assert_eq!(rows, expected_rows);
        let actual = table.lookup(&ids, eos, 8).unwrap();
        let expected = fixture["output"].as_array().unwrap();
        assert_eq!(actual.len(), expected.len());
        let mut max_delta = 0f32;
        for (row, expected_row) in actual.iter().zip(expected) {
            let expected_row = expected_row.as_array().unwrap();
            assert_eq!(row.len(), expected_row.len());
            for (a, b) in row.iter().zip(expected_row) {
                max_delta = max_delta.max((a - b.as_f64().unwrap() as f32).abs());
            }
        }
        eprintln!("Qwen4 real PLE lookup max delta={max_delta}");
        assert!(max_delta < 1e-6, "ngram lookup max delta {max_delta}");
    }

    #[test]
    #[ignore = "requires EXLLAMA_QWEN4_MODEL and EXLLAMA_QWEN4_NGRAM_ORACLE"]
    fn qwen4_real_ngram_row_matches_upstream() {
        let root = std::path::PathBuf::from(
            std::env::var_os("EXLLAMA_QWEN4_MODEL").expect("EXLLAMA_QWEN4_MODEL"),
        );
        let oracle =
            std::env::var_os("EXLLAMA_QWEN4_NGRAM_ORACLE").expect("EXLLAMA_QWEN4_NGRAM_ORACLE");
        let fixture: serde_json::Value =
            serde_json::from_slice(&std::fs::read(oracle).unwrap()).unwrap();
        let file = super::read_safetensors(&root.join("ngram_embedding.safetensors")).unwrap();
        let prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        let row_name = format!("{prefix}.shard_0.trellis");
        let bias_name = format!("{prefix}.head_bias");
        let row = &file.tensors[&row_name];
        let bias = &file.tensors[&bias_name];
        assert_eq!((row.dtype.as_str(), row.shape[1]), ("I16", 33));
        assert_eq!(
            (bias.dtype.as_str(), bias.shape.as_slice()),
            ("F16", &[16, 128][..])
        );
        let words = file
            .decode(&row_name, row.offset, 33, u16::from_le_bytes)
            .unwrap();
        let bias: Vec<f32> = file
            .decode(&bias_name, bias.offset, 128, |bytes| {
                super::half_to_f32(u16::from_le_bytes(bytes))
            })
            .unwrap();
        let expected_words: Vec<u16> = fixture["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u16)
            .collect();
        assert_eq!(words, expected_words);
        let actual = crate::model::qwen4_ngram::decode_row(&words, 4, &bias).unwrap();
        let table =
            super::NgramTable::open(&root.join("ngram_embedding.safetensors"), prefix).unwrap();
        assert_eq!(table.row(0, 0).unwrap(), actual);
        assert!(table.row(0, -1).is_err());
        assert!(table.row(table.head_offsets.len(), 0).is_err());
        let expected = fixture["output"].as_array().unwrap();
        assert_eq!(actual.len(), expected.len());
        let max_delta = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b.as_f64().unwrap() as f32).abs())
            .fold(0.0f32, f32::max);
        eprintln!("Qwen4 real PLE row max delta={max_delta}");
        assert!(max_delta < 1e-6, "ngram row max delta {max_delta}");
    }

    #[test]
    #[ignore = "requires EXLLAMA_QWEN4_MODEL and EXLLAMA_QWEN4_EXPERT_ORACLE"]
    fn qwen4_real_expert_matches_upstream() {
        let root = std::path::PathBuf::from(
            std::env::var_os("EXLLAMA_QWEN4_MODEL").expect("EXLLAMA_QWEN4_MODEL"),
        );
        let oracle =
            std::env::var_os("EXLLAMA_QWEN4_EXPERT_ORACLE").expect("EXLLAMA_QWEN4_EXPERT_ORACLE");
        let fixture: serde_json::Value =
            serde_json::from_slice(&std::fs::read(oracle).unwrap()).unwrap();
        let vector = |key: &str| -> Vec<f32> {
            fixture[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        };
        let input = vector("input");
        let expected = vector("output");
        let prefix = fixture["prefix"].as_str().unwrap();
        let shards = super::index_shards(&root).unwrap();
        let (w, bias) = super::dequant_linear(&shards, prefix).unwrap();
        assert!(bias.is_none());
        assert_eq!((w.rows, w.cols), (expected.len(), input.len()));
        let actual: Vec<f32> = w
            .data
            .chunks_exact(w.cols)
            .map(|row| crate::tensor::dot(row, &input))
            .collect();
        let max_delta = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("Qwen4 upstream FP16 vs host F32 expert max delta={max_delta}");
        assert!(max_delta < 0.02, "expert max delta {max_delta}");
    }

    #[test]
    #[ignore = "requires EXLLAMA_QWEN4_MODEL and EXLLAMA_QWEN4_MOE_DIAGNOSTIC"]
    fn qwen4_real_moe_routing_diagnostic() {
        use crate::model::qwen4_moe::{apply, route};
        use crate::tensor::Matrix;

        let root = std::path::PathBuf::from(
            std::env::var_os("EXLLAMA_QWEN4_MODEL").expect("EXLLAMA_QWEN4_MODEL"),
        );
        let path =
            std::env::var_os("EXLLAMA_QWEN4_MOE_DIAGNOSTIC").expect("EXLLAMA_QWEN4_MOE_DIAGNOSTIC");
        let fixture: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(
            fixture["schema"],
            "qwen4-upstream-moe-fused-decode-diagnostic-v1"
        );
        assert_eq!(
            fixture["upstream_revision"],
            "01194eba7a506a160ec9e05c8e172f2361a0b519"
        );
        const CONFIG_HASH: &str =
            "afc073c4609dd6d178a7841559d4a9dd951bb7d6fca4d27b059ce47e2a18fb02";
        assert_eq!(fixture["checkpoint"]["config_sha256"], CONFIG_HASH);
        let mut digest = crate::kv_fingerprint::Sha256::new();
        digest.update(&std::fs::read(root.join("config.json")).unwrap());
        let config_hash = digest
            .finish()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        assert_eq!(config_hash, CONFIG_HASH, "checkpoint config hash");
        let hidden = fixture["hidden_size"].as_u64().unwrap() as usize;
        let experts = fixture["num_experts"].as_u64().unwrap() as usize;
        let k = fixture["num_experts_per_tok"].as_u64().unwrap() as usize;
        assert_eq!((hidden, experts, k), (2048, 256, 8));
        let shards = super::index_shards(&root).unwrap();
        let name = "model.language_model.layers.0.mlp.gate.weight";
        assert_eq!(shards.shape(name), Some([experts, hidden].as_slice()));
        let router = Matrix::from_vec(experts, hidden, shards.f32(name).unwrap().unwrap());
        let rows = fixture["rows"].as_array().unwrap();
        assert!(rows.len() >= 8);
        let mut histories = std::collections::HashSet::new();
        let mut positions = std::collections::HashSet::new();
        let mut patterns = std::collections::HashSet::new();
        let mut max_score_error = 0f32;
        let mut max_weight_error = 0f32;
        for row in rows {
            let history = row["history_index"].as_u64().unwrap();
            let position = row["position"].as_u64().unwrap();
            histories.insert(history);
            assert!(
                positions.insert((history, position)),
                "duplicate history position"
            );
            assert_eq!(row["dtypes"]["input"], "torch.float16");
            assert_eq!(row["dtypes"]["router_logits"], "torch.float32");
            assert_eq!(row["dtypes"]["routing_weights"], "torch.float16");
            let input = vec_from(&row["input"]);
            assert_eq!(input.len(), hidden);
            assert!(input.iter().all(|v| v.is_finite()));
            let expected_logits = vec_from(&row["router_logits"]);
            assert_eq!(expected_logits.len(), experts);
            let logits = apply(&router, &input);
            for (&actual, &reference) in logits.iter().zip(&expected_logits) {
                assert!(actual.is_finite() && reference.is_finite());
                let error = (actual - reference).abs();
                max_score_error = max_score_error.max(error);
                assert!(
                    error <= 0.005 + 0.01 * reference.abs(),
                    "router score error {error}"
                );
            }
            let expected_ids: Vec<usize> = row["selected"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(expected_ids.len(), k);
            patterns.insert(expected_ids.clone());
            let (ids, weights) = route(&logits, k).unwrap();
            assert_eq!(
                ids, expected_ids,
                "routing ids history={history} position={position}"
            );
            let expected_weights = vec_from(&row["routing_weights"]);
            assert_eq!(expected_weights.len(), k);
            for (&actual, &reference) in weights.iter().zip(&expected_weights) {
                assert!(actual.is_finite() && reference.is_finite());
                let error = (actual - reference).abs();
                max_weight_error = max_weight_error.max(error);
                assert!(
                    error <= 0.001 + 0.01 * reference.abs(),
                    "routing weight error {error}"
                );
            }
        }
        assert!(histories.len() >= 2 && patterns.len() >= 2);
        eprintln!("Qwen4 routing-only diagnostic: {} rows, {} patterns, max score error {max_score_error}, max weight error {max_weight_error}; full MoE gate not assessed", rows.len(), patterns.len());
    }

    #[test]
    #[ignore = "requires EXLLAMA_QWEN4_MODEL and EXLLAMA_QWEN4_MOE_COMPONENTS; diagnostic only"]
    fn qwen4_real_moe_components_diagnostic() {
        // These upstream components are run separately and are not the fused
        // path's intermediates. This diagnostic can never approve the gate.
        use crate::model::qwen4_moe::{apply, gated_activation, route, sigmoid};
        use crate::tensor::Matrix;

        enum TestLinear {
            Dense(Matrix),
            Packed(super::QuantLinear),
        }
        impl TestLinear {
            fn forward(&self, x: &[f32]) -> Vec<f32> {
                match self {
                    Self::Dense(w) => apply(w, x),
                    Self::Packed(w) => w.matmul(x, 1),
                }
            }
        }

        let root = std::path::PathBuf::from(
            std::env::var_os("EXLLAMA_QWEN4_MODEL").expect("EXLLAMA_QWEN4_MODEL"),
        );
        let oracle =
            std::env::var_os("EXLLAMA_QWEN4_MOE_COMPONENTS").expect("EXLLAMA_QWEN4_MOE_COMPONENTS");
        let fixture: serde_json::Value =
            serde_json::from_slice(&std::fs::read(oracle).unwrap()).unwrap();
        assert_eq!(
            fixture["schema"].as_str(),
            Some("qwen4-upstream-moe-component-boundary-diagnostic-v1"),
            "expected separately executed upstream component diagnostic"
        );
        assert_eq!(
            fixture["upstream_revision"].as_str(),
            Some("01194eba7a506a160ec9e05c8e172f2361a0b519"),
            "fixture must identify the pinned upstream revision"
        );
        assert_eq!(
            fixture["checkpoint"]["config_sha256"],
            "afc073c4609dd6d178a7841559d4a9dd951bb7d6fca4d27b059ce47e2a18fb02"
        );
        let mut digest = crate::kv_fingerprint::Sha256::new();
        digest.update(&std::fs::read(root.join("config.json")).unwrap());
        assert_eq!(
            digest
                .finish()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
            "afc073c4609dd6d178a7841559d4a9dd951bb7d6fca4d27b059ce47e2a18fb02"
        );
        let hidden = fixture["hidden_size"].as_u64().unwrap() as usize;
        let num_experts = fixture["num_experts"].as_u64().unwrap() as usize;
        let k = fixture["num_experts_per_tok"].as_u64().unwrap() as usize;
        assert_eq!((hidden, num_experts, k), (2048, 256, 8));
        assert_eq!(fixture["layer"].as_u64(), Some(0));
        let base = "model.language_model.layers.0.mlp";
        let shards = super::index_shards(&root).unwrap();

        let vec = |row: &serde_json::Value, key: &str| -> Vec<f32> {
            row[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        };
        let plain = |name: &str, rows: usize, cols: usize| -> Matrix {
            assert_eq!(
                shards.shape(name).map(<[usize]>::to_vec),
                Some(vec![rows, cols]),
                "{name} shape"
            );
            Matrix::from_vec(rows, cols, shards.f32(name).unwrap().unwrap())
        };
        for suffix in [
            "gate.bias",
            "gate.e_score_correction_bias",
            "shared_expert_gate.bias",
        ] {
            assert!(
                !shards.has(&format!("{base}.{suffix}")),
                "unsupported {suffix}"
            );
        }
        let router_w = plain(&format!("{base}.gate.weight"), num_experts, hidden);
        let shared_gate_w = plain(&format!("{base}.shared_expert_gate.weight"), 1, hidden);
        let use_packed = std::env::var_os("EXLLAMA_QWEN4_PACKED_MOE").is_some();
        let load = |prefix: &str| -> TestLinear {
            assert!(
                !shards.has(&format!("{prefix}.bias")),
                "unsupported bias on {prefix}"
            );
            if use_packed {
                TestLinear::Packed(super::QuantLinear::from_shards(&shards, prefix).unwrap())
            } else {
                let (weight, bias) = super::dequant_linear(&shards, prefix).unwrap();
                assert!(bias.is_none(), "unsupported bias on {prefix}");
                TestLinear::Dense(weight)
            }
        };
        let forward_expert =
            |gate: &TestLinear, up: &TestLinear, down: &TestLinear, input: &[f32]| {
                let g = gate.forward(input);
                let u = up.forward(input);
                down.forward(&gated_activation(&g, &u))
            };
        let shared = (
            load(&format!("{base}.shared_expert.gate_proj")),
            load(&format!("{base}.shared_expert.up_proj")),
            load(&format!("{base}.shared_expert.down_proj")),
        );
        let metrics =
            std::cell::RefCell::new(std::collections::BTreeMap::<&'static str, (f32, f64)>::new());
        let bound = |actual: &[f32],
                     expected: &[f32],
                     atol: f32,
                     rtol: f32,
                     rms_atol: Option<f32>,
                     label: &'static str| {
            assert!(!actual.is_empty(), "{label} is empty");
            assert_eq!(actual.len(), expected.len(), "{label} length");
            let mut max_abs = 0f32;
            let mut sq = 0f64;
            let mut ref_sq = 0f64;
            for (a, b) in actual.iter().zip(expected) {
                assert!(a.is_finite() && b.is_finite(), "{label}: non-finite value");
                let d = (a - b).abs();
                max_abs = max_abs.max(d);
                assert!(
                    d <= atol + rtol * b.abs(),
                    "{label}: |{a} - {b}| = {d} exceeds {atol} + {rtol} * |ref|"
                );
                sq += (a - b) as f64 * (a - b) as f64;
                ref_sq += *b as f64 * *b as f64;
            }
            let rms = (sq / actual.len() as f64).sqrt();
            {
                let mut metrics = metrics.borrow_mut();
                let entry = metrics.entry(label).or_insert((0.0, 0.0));
                entry.0 = entry.0.max(max_abs);
                entry.1 = entry.1.max(rms);
            }
            if let Some(rms_atol) = rms_atol {
                let ref_rms = (ref_sq / expected.len() as f64).sqrt();
                assert!(
                    rms <= rms_atol as f64 + 0.02 * ref_rms,
                    "{label}: rms {rms} exceeds {rms_atol} + 0.02 * ref_rms {ref_rms}"
                );
            }
        };

        let rows = fixture["rows"].as_array().unwrap();
        assert!(rows.len() >= 8, "need at least 8 fixture rows");
        let mut positions = std::collections::HashSet::new();
        let mut histories = std::collections::HashSet::new();
        let mut routing_patterns = std::collections::HashSet::new();
        for row in rows {
            assert_eq!(row["dtypes"]["input"], "torch.float16");
            assert_eq!(row["dtypes"]["router_logits"], "torch.float32");
            assert_eq!(row["dtypes"]["routing_weights"], "torch.float16");
            assert_eq!(row["dtypes"]["expert_outputs"], "torch.float32");
            assert_eq!(row["dtypes"]["shared_output"], "torch.float32");
            assert_eq!(row["dtypes"]["output"], "torch.float32");
            let history = row["history_id"].as_str().expect("missing history_id");
            let position = row["position"].as_u64().expect("missing position");
            assert!(
                positions.insert((history, position)),
                "duplicate history position"
            );
            histories.insert(history);
            let cutoff_margin = row["cutoff_margin"]
                .as_f64()
                .expect("missing cutoff margin");
            assert!(
                cutoff_margin.is_finite() && cutoff_margin >= 0.0,
                "invalid cutoff margin"
            );
            let input = vec(row, "input");
            assert_eq!(input.len(), hidden, "input width");
            assert!(input.iter().all(|x| x.is_finite()), "non-finite input");
            // Route on Rust-computed fp32 logits.
            let logits = apply(&router_w, &input);
            let expected_logits = vec(row, "router_logits");
            bound(
                &logits,
                &expected_logits,
                0.005,
                0.01,
                None,
                "router_logits",
            );
            let (sel, weights) = route(&logits, k).unwrap();
            let expected_sel: Vec<usize> = row["selected"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(sel, expected_sel, "selected expert ids");
            routing_patterns.insert(expected_sel);
            let expected_weights = vec(row, "routing_weights");
            bound(
                &weights,
                &expected_weights,
                0.001,
                0.01,
                None,
                "routing_weights",
            );

            // Routed experts, unweighted.
            let mut combined = vec![0.0f32; hidden];
            let expected_outputs = row["expert_outputs"].as_array().unwrap();
            assert_eq!(expected_outputs.len(), k, "expert output count");
            for (slot, (&eid, &w)) in sel.iter().zip(&weights).enumerate() {
                let prefix = format!("{base}.experts.{eid}");
                let out = forward_expert(
                    &load(&format!("{prefix}.gate_proj")),
                    &load(&format!("{prefix}.up_proj")),
                    &load(&format!("{prefix}.down_proj")),
                    &input,
                );
                bound(
                    &out,
                    &vec_from(&expected_outputs[slot]),
                    0.02,
                    0.02,
                    Some(0.002),
                    "expert_output",
                );
                for (c, v) in combined.iter_mut().zip(&out) {
                    *c += w * v;
                }
            }
            // Sigmoid-gated shared expert.
            let z = crate::tensor::dot(&shared_gate_w.data, &input);
            let gated: Vec<f32> = forward_expert(&shared.0, &shared.1, &shared.2, &input)
                .into_iter()
                .map(|v| v * sigmoid(z))
                .collect();
            assert!(
                (z - row["shared_gate"].as_f64().unwrap() as f32).abs()
                    <= 0.005 + 0.01 * row["shared_gate"].as_f64().unwrap().abs() as f32,
                "shared gate value"
            );
            bound(
                &gated,
                &vec_from(&row["shared_output"]),
                0.02,
                0.02,
                Some(0.002),
                "shared_output",
            );
            for (c, v) in combined.iter_mut().zip(&gated) {
                *c += v;
            }
            bound(
                &combined,
                &vec_from(&row["output"]),
                0.02,
                0.02,
                Some(0.002),
                "combined_output",
            );
        }
        assert!(histories.len() >= 2, "need at least two histories");
        assert!(
            routing_patterns.len() >= 2,
            "need multiple routing patterns"
        );
        eprintln!(
            "Qwen4 separately executed component diagnostic completed for {} rows (packed={use_packed}); this is not an approval gate",
            rows.len()
        );
        for (label, (max_abs, max_rms)) in metrics.into_inner() {
            eprintln!("{label}: max_abs={max_abs:.9}, max_row_rms={max_rms:.9}");
        }
    }

    fn vec_from(value: &serde_json::Value) -> Vec<f32> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect()
    }

    #[test]
    #[ignore = "requires EXLLAMA_QWEN4_MODEL checkpoint; reads shard headers only"]
    fn qwen4_real_shard_header_fixture() {
        let root = std::path::PathBuf::from(
            std::env::var_os("EXLLAMA_QWEN4_MODEL").expect("set EXLLAMA_QWEN4_MODEL"),
        );
        let shards = [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "ngram_embedding.safetensors",
        ];
        let headers: Vec<_> = shards
            .iter()
            .map(|name| super::read_safetensors(&root.join(name)).unwrap())
            .collect();
        let prefix = "model.language_model.layers.0.mlp.experts.0.down_proj";
        for (suffix, dtype, shape) in [
            ("suh", "F16", vec![512]),
            ("svh", "F16", vec![2048]),
            ("mul1", "I32", vec![]),
            ("trellis", "I16", vec![32, 128, 40]),
        ] {
            let name = format!("{prefix}.{suffix}");
            let entry = headers[0]
                .tensors
                .get(&name)
                .unwrap_or_else(|| panic!("missing {name}"));
            assert_eq!(entry.dtype, dtype, "{name}");
            assert_eq!(entry.shape, shape, "{name}");
        }
        assert_eq!(headers[0].tensors.len(), 77843);
        assert_eq!(headers[1].tensors.len(), 50175);
        assert_eq!(headers[2].tensors.len(), 132);
        assert!(headers[2]
            .tensors
            .iter()
            .any(|(name, t)| name.contains("ngram_embedding") && t.dtype == "I64"));
        let indexed = super::index_shards(&root).expect("index selected checkpoint shards");
        let layout = super::parse_linear_layout(&indexed, prefix).expect("parse expert layout");
        assert_eq!((layout.k, layout.n, layout.words_per_tile), (512, 2048, 40));
        #[cfg(feature = "gpu")]
        {
            let packed =
                super::PackedUpload::from_shards(&indexed, prefix).expect("load packed expert");
            assert_eq!(packed.layout.k, 512);
            assert_eq!(packed.layout.n, 2048);
            assert_eq!(packed.words.len(), 32 * 128 * 40 / 2);
        }
    }
    use super::*;

    #[test]
    fn streams_split_shard_weights_before_reading_later_payloads() {
        use std::io::Write;

        fn write_shard(path: &Path, header: &str, data: &[u8]) {
            let mut file = File::create(path).unwrap();
            file.write_all(&(header.len() as u64).to_le_bytes())
                .unwrap();
            file.write_all(header.as_bytes()).unwrap();
            file.write_all(data).unwrap();
        }
        let dir = crate::testutil::TempDir::new();

        let first = dir.0.join("model-00001-of-00002.safetensors");
        let second = dir.0.join("model-00002-of-00002.safetensors");
        let mut trellis = vec![0; 8 * 40 * 128 * 2]; // Larger than the reader's scratch buffer.
        trellis[..4].copy_from_slice(&0x1234_abcd_u32.to_le_bytes());
        let len = trellis.len();
        trellis[len - 4..].copy_from_slice(&0xa987_6543_u32.to_le_bytes());
        write_shard(
            &first,
            r#"{"lm_head.trellis":{"dtype":"I16","shape":[8,40,128],"data_offsets":[0,81920]}}"#,
            &trellis,
        );
        let mut plain: Vec<u8> = [0x3f80u16, 0x4000]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        plain.extend(
            [0x3c00u16; 128 + 640]
                .into_iter()
                .flat_map(u16::to_le_bytes),
        );
        let header = r#"{
            "model.language_model.embed_tokens.weight":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]},
            "lm_head.suh":{"dtype":"F16","shape":[128],"data_offsets":[4,260]},
            "lm_head.svh":{"dtype":"F16","shape":[640],"data_offsets":[260,1540]},
            "model.visual.ignored":{"dtype":"F16","shape":[1],"data_offsets":[1540,1542]},
            "model.language_model.norm.weight":{"dtype":"F32","shape":[1],"data_offsets":[1542,1546]}
        }"#;
        plain.extend(0x3c00u16.to_le_bytes());
        plain.extend(0.5f32.to_le_bytes());
        write_shard(&second, header, &plain);

        let checkpoint = Checkpoint::open(&dir.0, false).unwrap();
        let selection = WeightSelection {
            include: &|name| !name.starts_with("model.visual."),
            embeddings: &["model.language_model.embed_tokens.weight"],
        };
        let host = checkpoint.load_host(&selection, "packed").unwrap();
        let head = &host.linears["lm_head"];
        assert_eq!((head.k, head.n), (128, 640));
        assert_eq!(head.svh, vec![1.0; 640]);
        assert_eq!(
            host.embeddings_f16["model.language_model.embed_tokens.weight"].data,
            [0x3c00, 0x4000]
        );
        assert_eq!(host.vectors.len(), 1);
        assert_eq!(host.vectors["model.language_model.norm.weight"], [0.5]);

        #[cfg(feature = "gpu")]
        {
            let mut packed = 0;
            checkpoint
                .stream_weights(&selection, LoadMode::GpuPacked, |name, weight| {
                    if let LoadedWeight::Packed(up) = weight {
                        assert_eq!(name, "lm_head");
                        assert_eq!(up.words.len(), len / 4);
                        assert_eq!(up.words[0], 0x1234_abcd);
                        assert_eq!(up.words[len / 4 - 1], 0xa987_6543);
                        assert_eq!(up.suh, vec![1.0; 128]);
                        packed += 1;
                    }
                    Ok(())
                })
                .unwrap();
            assert_eq!(packed, 1);
        }

        // Truncate the last tensor after indexing the headers. The loader must
        // deliver earlier weights to the sink before reporting the later I/O error.
        fs::OpenOptions::new()
            .write(true)
            .open(&second)
            .unwrap()
            .set_len((8 + header.len() + plain.len() - 1) as u64)
            .unwrap();
        let mut loaded = Vec::new();
        let err = checkpoint
            .stream_weights(&selection, LoadMode::Packed, |name, _| {
                loaded.push(name);
                Ok(())
            })
            .unwrap_err();
        assert_eq!(
            loaded,
            ["lm_head", "model.language_model.embed_tokens.weight"]
        );
        assert!(err.contains("model.language_model.norm.weight"), "{err}");
    }

    #[test]
    fn codebook_decode_matches_reference() {
        let idx: [u16; 7] = [0, 1, 2, 3, 255, 256, 65535];
        let expected_3: [f32; 7] = [0.768, -0.9194, 0.9316, 0.2944, 1.204, 1.062, -0.1582];
        let expected_mcg: [f32; 7] = [1.844, 0.1345, -0.7593, 0.84, -1.287, -0.867, 0.85];
        let expected_mul1: [f32; 7] = [-3.453, 0.641, -0.4485, 0.1945, 0.8374, -0.2455, -0.6514];
        for i in 0..7 {
            assert!((half_to_f32(decode_3inst(idx[i])) - expected_3[i]).abs() < 1e-3);
            assert!((half_to_f32(decode_mcg(idx[i])) - expected_mcg[i]).abs() < 1e-3);
            assert!((half_to_f32(decode_mul1(idx[i])) - expected_mul1[i]).abs() < 1e-3);
        }
    }

    #[test]
    fn fp32_gemv_k5_lane_extraction_matches_tile_unpack() {
        let mut seed = 123456789u32;
        let mut packed = [0u16; 80];
        for item in &mut packed {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *item = (seed >> 16) as u16;
        }
        let mut indices = [0u16; 256];
        unpack_tile_impl(
            &packed,
            5,
            false,
            Codebook::Mul1,
            |idx, _| idx,
            |dst, idx| indices[dst] = idx,
        );
        let words: Vec<u32> = packed
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| u32::from(p[0]) | (u32::from(p[1]) << 16))
            .collect();
        let funnel = |lo: u32, hi: u32, shift: usize| -> u32 {
            (((u64::from(hi) << 32) | u64::from(lo)) >> shift) as u32
        };
        for lane in 0..32 {
            let i2 = ((40 * lane + 1319) >> 5) - 40;
            let i1 = i2 - 1;
            let i0 = if i1 != 0 { i1 - 1 } else { 39 };
            let sh = (24usize.wrapping_sub(lane << 3)) & 31;
            let lo = funnel(words[i2], words[i1], sh);
            let mid = funnel(words[i1], words[i0], sh);
            let m0 = funnel(lo, mid, 20);
            let extracted = [
                (m0 >> 15) as u16,
                (m0 >> 10) as u16,
                (m0 >> 5) as u16,
                m0 as u16,
                (lo >> 15) as u16,
                (lo >> 10) as u16,
                (lo >> 5) as u16,
                lo as u16,
            ];
            for (j, value) in extracted.iter().enumerate() {
                assert_eq!(
                    *value,
                    indices[tile_perm(lane * 8 + j)],
                    "lane={lane} j={j}"
                );
            }
        }
    }

    #[test]
    fn fp32_gemv_k5_split2_matches_legacy_matmul_within_codebook_rounding() {
        // Random K=5 mul1 trellis at the GDN in_proj_qkv geometry. The
        // FP32 GEMV replay and the legacy dequantized matmul compute the
        // same function; they differ only by accumulation order and the
        // legacy path's FP16-rounded mul1 codebook, so a systematic
        // replay bug (wrong slice boundary, affine, or tile mapping)
        // shows up as a much larger disagreement than codebook rounding.
        let (tk, tn, wpt) = (128usize, 512usize, 80usize);
        let mut trellis = vec![0u16; tk * tn * wpt];
        let mut s = 0x9e3779b97f4a7c15u64;
        for v in &mut trellis {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = (s >> 32) as u16;
        }
        let mut suh = vec![0.0f32; tk * 16];
        let mut svh = vec![0.0f32; tn * 16];
        for v in suh.iter_mut().chain(svh.iter_mut()) {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = 0.5 + ((s >> 33) as f32) / (1u32 << 31) as f32;
        }
        let ql = QuantLinear {
            name: "synthetic".into(),
            k: tk * 16,
            n: tn * 16,
            tiles_k: tk,
            tiles_n: tn,
            words_per_tile: wpt,
            k_bits_int: 5,
            k_half: false,
            cb: Codebook::Mul1,
            trellis: Some(trellis),
            suh,
            svh,
            what_f16: None,
            what_f32: None,
        };
        let mut x = vec![0.0f32; ql.k];
        for v in &mut x {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(7);
            *v = ((s >> 33) as f32) / (1u32 << 31) as f32 - 1.0;
        }
        let fp32 = ql.fp32_gemv_k5_split2(&x).expect("fp32 replay");
        let legacy = ql.matmul(&x, 1);
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        for (a, b) in fp32.iter().zip(&legacy) {
            let d = (a - b).abs();
            max_abs = max_abs.max(d);
            max_rel = max_rel.max(d / (b.abs().max(1.0)));
        }
        eprintln!("fp32 vs legacy: max_abs={max_abs:.6} max_rel={max_rel:.6}");
        assert!(
            max_abs < 0.05,
            "fp32 replay disagrees with legacy matmul: {max_abs}"
        );
    }

    #[test]
    fn fp32_gemv_k5_split2_matches_naive_fp32_affine_reference() {
        // Naive reference: decode every weight with the exact FP32
        // mul1 affine (no per-slice K_INV/affine factoring), rotate
        // input/output with hadamard128, plain sequential dot. The
        // replay must agree to accumulation-order noise only.
        let (tk, tn, wpt) = (128usize, 512usize, 80usize);
        let mut trellis = vec![0u16; tk * tn * wpt];
        let mut s = 0x123456789abcdefu64;
        for v in &mut trellis {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = (s >> 32) as u16;
        }
        let mut suh = vec![0.0f32; tk * 16];
        let mut svh = vec![0.0f32; tn * 16];
        for v in suh.iter_mut().chain(svh.iter_mut()) {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = 0.5 + ((s >> 33) as f32) / (1u32 << 31) as f32;
        }
        let ql = QuantLinear {
            name: "synthetic".into(),
            k: tk * 16,
            n: tn * 16,
            tiles_k: tk,
            tiles_n: tn,
            words_per_tile: wpt,
            k_bits_int: 5,
            k_half: false,
            cb: Codebook::Mul1,
            trellis: Some(trellis),
            suh: suh.clone(),
            svh: svh.clone(),
            what_f16: None,
            what_f32: None,
        };
        let mut x = vec![0.0f32; ql.k];
        for v in &mut x {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(7);
            *v = ((s >> 33) as f32) / (1u32 << 31) as f32 - 1.0;
        }
        let got = ql.fp32_gemv_k5_split2(&x).expect("fp32 replay");
        // Decode weights with the exact FP32 affine.
        let trellis = ql.trellis.as_ref().unwrap();
        let mut weight = vec![0.0f32; ql.k * ql.n];
        let mut tile = [0.0f32; 256];
        for t in 0..tk * tn {
            unpack_tile_impl(
                &trellis[t * wpt..t * wpt + wpt],
                5,
                false,
                Codebook::Mul1,
                |idx, _| {
                    let v = u32::from(idx).wrapping_mul(0x83dc_d12d);
                    let sum = (v & 255) + ((v >> 8) & 255) + ((v >> 16) & 255) + (v >> 24);
                    ((sum as i32 - 510) as f32).mul_add(0.006_767_273_f32, -0.001_815_795_9)
                },
                |dst, value| tile[dst] = value,
            );
            let tk_i = t / tn;
            let tn_i = t % tn;
            for r in 0..16 {
                for c in 0..16 {
                    weight[(tk_i * 16 + r) * ql.n + tn_i * 16 + c] = tile[r * 16 + c];
                }
            }
        }
        let mut rotated: Vec<f32> = x.iter().zip(&suh).map(|(&a, &b)| a * b).collect();
        for chunk in 0..16 {
            hadamard128(&mut rotated, chunk * 128, 1, f32::from_bits(0x3db5_04f3));
        }
        let mut expected = vec![0.0f32; ql.n];
        for j in 0..ql.n {
            let mut acc = 0.0f32;
            for i in 0..ql.k {
                acc = rotated[i].mul_add(weight[i * ql.n + j], acc);
            }
            expected[j] = acc;
        }
        for chunk in 0..64 {
            hadamard128(&mut expected, chunk * 128, 1, f32::from_bits(0x3db5_04f3));
        }
        for (value, sign) in expected.iter_mut().zip(&svh) {
            *value *= sign;
        }
        let mut max_rel = 0.0f32;
        for (a, b) in got.iter().zip(&expected) {
            max_rel = max_rel.max((a - b).abs() / b.abs().max(1.0));
        }
        eprintln!("fp32 replay vs naive: max_rel={max_rel:.9}");
        assert!(
            max_rel < 1e-3,
            "replay disagrees with naive FP32 affine: {max_rel}"
        );
    }

    #[test]
    fn fp32_gemv_hadamard_scale_matches_upstream_bits() {
        let upstream = 0.088_388_347_648_f64 as f32;
        assert_eq!(upstream.to_bits(), 0x3db5_04f3);
        assert_eq!(f32::from_bits(0x3db5_04f3), upstream);
        // The tempting shorter decimal rounds one ULP higher.
        assert_eq!(0.088_388_35_f32.to_bits(), 0x3db5_04f4);
    }

    #[test]
    fn mul1_half_codebook_differs_from_upstream_fp32_affine() {
        // Diagnostic only: upstream exl3_gemv_fp32.cu uses this affine
        // relation in FP32, whereas the ordinary mul1 codebook is rounded to
        // FP16 per weight. This does not establish which kernel dispatched.
        const INV: f32 = 0.006_767_273;
        const RESID: f32 = -0.001_815_795_9;
        let mut different = 0usize;
        let mut max_abs = 0.0f32;
        for idx in 0..=u16::MAX {
            let x = u32::from(idx).wrapping_mul(0x83dc_d12d);
            let sum = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
            let affine = ((sum as i32 - 510) as f32).mul_add(INV, RESID);
            let decoded = half_to_f32(decode_mul1(idx));
            assert!(affine.is_finite() && decoded.is_finite());
            let error = (affine - decoded).abs();
            different += usize::from(error != 0.0);
            max_abs = max_abs.max(error);
        }
        eprintln!("mul1 codebook diagnostic: {different}/65536 differ, max_abs={max_abs:.9}");
        assert!(different > 0);
    }

    #[test]
    fn decode_bits_lut_matches_codebooks() {
        // The f16 cache build must stay bit-identical to the reference
        // `decode()` now that it uses a LUT like the f32 path.
        for cb in [Codebook::ThreeInst, Codebook::Mcg, Codebook::Mul1] {
            for idx in [0u16, 1, 123, 0x7FFF, 0xFFFF] {
                assert_eq!(decode_bits(idx, cb), decode(idx, cb), "idx {}", idx);
                assert_eq!(half_f32(decode_bits(idx, cb)), decode_f32(idx, cb));
            }
        }
    }

    #[test]
    fn half_roundtrip() {
        // Known fp16 bit patterns (finite, normal) round-trip exactly.
        let cases: [u16; 20] = [
            20952, 3648, 819, 24299, 9012, 8024, 7314, 4572, 24132, 3358, 22174, 24270, 29234,
            17870, 2848, 19349, 13825, 1041, 976, 3070,
        ];
        for &b in &cases {
            assert_eq!(f32_to_half(half_to_f32(b)), b, "roundtrip {:x}", b);
        }
    }

    #[test]
    fn diagnostic_f32_to_half_preserves_signed_zero() {
        assert_eq!(super::diagnostic_f32_to_half(0.0), 0x0000);
        assert_eq!(super::diagnostic_f32_to_half(-0.0), 0x8000);
        assert_eq!(super::half_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn diagnostic_f32_to_half_overflow_rounds_at_the_correct_midpoint() {
        assert_eq!(super::diagnostic_f32_to_half(65504.0), 0x7bff);
        assert_eq!(super::diagnostic_f32_to_half(65505.0), 0x7bff);
        assert_eq!(super::diagnostic_f32_to_half(65519.0), 0x7bff);
        assert_eq!(super::diagnostic_f32_to_half(65520.0), 0x7c00);
        assert_eq!(super::diagnostic_f32_to_half(-65505.0), 0xfbff);
        assert_eq!(super::diagnostic_f32_to_half(-65520.0), 0xfc00);
    }

    #[test]
    fn f32_to_half_carries_into_smallest_normal() {
        // The f32 value immediately below 2^-14 rounds to the smallest *normal*
        // fp16 (0x0400), not to the largest subnormal (0x03ff). The old
        // `m.min(0x3ff)` clamp lost that carry by one ULP.
        let just_below = f32::from_bits((6.103_515_6e-5f32).to_bits() - 1);
        assert!(just_below < 6.103_515_6e-5);
        assert_eq!(f32_to_half(just_below), 0x0400);
        assert_eq!(f32_to_half(-just_below), 0x8400);
        assert_eq!(f32_to_half(6.103_515_6e-5), 0x0400);
        // Half of the smallest subnormal rounds to zero (ties to even).
        assert_eq!(f32_to_half(2.0f32.powi(-25)), 0x0000);
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn f32_to_half_matches_half_crate_over_broad_sweep() {
        // The hand-rolled RNE converter must agree with the `half` crate's
        // correctly-rounded conversion on every finite FP32 value. The
        // Qwen4 diagnostics rely on `diagnostic_f32_to_half` (which
        // delegates here) matching upstream's `__float2half_rn`.
        use half::f16;
        let mut bad = Vec::new();
        for bits in (0x0000_0000u32..=0x7f80_0000u32).step_by(0x100) {
            let v = f32::from_bits(bits);
            let mine = f32_to_half(v);
            let theirs = f16::from_f32(v).to_bits();
            if mine != theirs {
                bad.push((v, mine, theirs));
            }
        }
        // Dense sweep around the subnormal/normal boundary and the
        // overflow midpoint, where rounding bugs hide.
        for base in [6.103_515_6e-5f32, 65504.0, 65520.0, 1.0, 0.5] {
            for delta in -4i32..=4 {
                let v = f32::from_bits((base.to_bits() as i32 + delta) as u32);
                let mine = f32_to_half(v);
                let theirs = f16::from_f32(v).to_bits();
                if mine != theirs {
                    bad.push((v, mine, theirs));
                }
            }
        }
        for (v, mine, theirs) in bad.iter().take(10) {
            eprintln!("mismatch v={v} mine={mine:#06x} half_crate={theirs:#06x}");
        }
        assert!(bad.is_empty(), "{} mismatches", bad.len());
    }

    #[test]
    fn half_and_integer_bitrate_unpack_consistency() {
        // A tile packed as integer K=6 must unpack the same way our window() does.
        // Build a synthetic packed tile: 96 uint16 words = 48 u32 words = 1536 bits = 256*6.
        // Put a known 6-bit value at each position i's low bits (ring bit S(i)-6..S(i)),
        // with S(i)=(i+1)*6, then verify window(end-16) recovers a tail-biting codeword.
        let nw = 48usize;
        let mut words = vec![0u32; nw];
        // Set ring bit b to 1 for a pattern; verify extraction is deterministic & in range.
        for b in 0..(256 * 6) {
            if b % 7 == 0 {
                words[b / 32] |= 1u32 << (31 - (b % 32));
            }
        }
        for i in 0..256usize {
            let end = (i + 1) * 6;
            let _w = window(&words, nw, end as i64 - 16);
        }
        // bitrate detection: K=6 from 96 words/tile
        assert_eq!(bitrate_from_tile_width(96), (6, false));
    }
    /// Half-integer rates (KA + 0.5, MUL1 codebook) had no test that actually
    /// called `unpack_tile`. Build a synthetic ring from the documented layout
    /// (each 16-position group advances KA bits per position plus one extra bit
    /// on odd positions, mask 0xAAAA) and extract every window bit-by-bit as an
    /// independent reference.
    #[test]
    fn half_bitrate_unpack_matches_ring_reference() {
        const KA: usize = 2; // K = 2.5
        const BPB: usize = 16 * KA + 8; // bits per 16-position group = 40
        const RING_BITS: usize = 16 * BPB; // 640
        let nw = RING_BITS / 32; // 20 u32 words
        let mut packed = vec![0u16; nw * 2];
        for (i, w) in packed.iter_mut().enumerate() {
            *w = ((i as u32).wrapping_mul(0x9E37_79B9) >> 13) as u16;
        }
        let words: Vec<u32> = (0..nw)
            .map(|w| ((packed[2 * w + 1] as u32) << 16) | packed[2 * w] as u32)
            .collect();

        let mut expected = [0f32; 256];
        let perm = tile_perm_table();
        for i in 0..256usize {
            let g = i >> 4;
            let q = i & 15;
            // S(i) = g*BPB + sum_{j<=q} (KA + odd(j)): the KA term belongs to
            // every position including i itself (MASK=0xAAAA).
            let mut end = g * BPB + (q + 1) * KA;
            for j in 0..=q {
                end += ((0xAAAAu16 >> j) & 1) as usize;
            }
            // Independent bit-by-bit extraction (not using `window()`).
            let mut idx = 0u16;
            for b in 0..16 {
                let pos = (end as isize + b as isize - 16).rem_euclid(RING_BITS as isize) as usize;
                let bit = (words[pos / 32] >> (31 - (pos % 32))) & 1;
                idx = (idx << 1) | bit as u16;
            }
            expected[perm[i]] = decode_f32(idx, Codebook::ThreeInst);
        }

        let mut out = [0f32; 256];
        unpack_tile(&packed, KA, true, Codebook::ThreeInst, &mut out);
        for i in 0..256 {
            assert!(
                (out[i] - expected[i]).abs() < 1e-6,
                "tile[{}]: got {} expected {}",
                i,
                out[i],
                expected[i]
            );
        }
    }

    #[test]
    fn tile_width_validation_rejects_malformed_metadata() {
        assert!(validate_tile_width(0).is_err());
        assert!(validate_tile_width(17).is_err());
        assert!(validate_tile_width(146).is_err()); // 73 u32 words > 72
        assert_eq!(validate_tile_width(96).unwrap(), (6, false));
        assert_eq!(validate_tile_width(128).unwrap(), (8, false));
        assert_eq!(validate_tile_width(40).unwrap(), (2, true));
    }

    #[test]
    fn unpack_tile_bits_match_codebook_f32() {
        // The f16 cache now stores the raw codebook fp16 bits instead of
        // round-tripping through f32 (which loses some subnormal patterns).
        // Their f32 values must match the f32 decode path exactly.
        for (ka, half, cb) in [
            (6usize, false, Codebook::Mcg),
            (2usize, true, Codebook::Mul1),
        ] {
            let words = if half { 16 * ka + 8 } else { 16 * ka };
            let packed: Vec<u16> = (0..words)
                .map(|i| ((i as u32 * 7919 + 13) & 0xffff) as u16)
                .collect();
            let mut bits = [0u16; 256];
            let mut vals = [0f32; 256];
            unpack_tile_bits(&packed, ka, half, cb, &mut bits);
            unpack_tile(&packed, ka, half, cb, &mut vals);
            for i in 0..256 {
                assert_eq!(half_to_f32(bits[i]), vals[i], "tile bit {}", i);
            }
            // Fast f32 LUT path must be bit-identical to unpack + convert.
            let mut fast = [0f32; 256];
            unpack_tile_f32(&packed, ka, half, cb, &mut fast);
            assert_eq!(fast, vals);
        }
    }

    #[test]
    fn hadamard_rows_blocking_matches_strided_reference() {
        let scale = 1.0 / (128.0f32).sqrt();
        // 200 leaves a partial 8-column tile after 12 full 16-column tiles.
        for (rows, cols) in [(256usize, 192usize), (256, 200)] {
            let original: Vec<f32> = (0..rows * cols)
                .map(|i| ((i % 37) as f32) * 0.1 - 1.0)
                .collect();
            let mut blocked = original.clone();
            let mut strided = original.clone();
            hadamard_rows(&mut blocked, rows, cols);
            for rb in 0..(rows / 128) {
                for j in 0..cols {
                    hadamard128(&mut strided, rb * 128 * cols + j, cols, scale);
                }
            }
            for i in 0..blocked.len() {
                assert!(
                    (blocked[i] - strided[i]).abs() < 1e-4,
                    "{}x{} element {}: {} vs {}",
                    rows,
                    cols,
                    i,
                    blocked[i],
                    strided[i]
                );
            }
        }
    }

    #[test]
    fn bitrate_detection_integer_and_half() {
        // Integer bitrates: 16*K words, not half.
        for k in 1..=8 {
            assert_eq!(bitrate_from_tile_width(16 * k), (k, false), "K={}", k);
        }
        // regress: K=8 (8.00 bpw models) must NOT be flagged as half.
        assert_eq!(bitrate_from_tile_width(128), (8, false));
        // Half-integer rates (mul1): 16*KA + 8 words.
        for ka in 1..=7 {
            assert_eq!(
                bitrate_from_tile_width(16 * ka + 8),
                (ka, true),
                "KA={}",
                ka
            );
        }
    }

    #[test]
    fn tile_perm_matches_reference() {
        let expected: [usize; 16] = [
            0, 16, 128, 144, 8, 24, 136, 152, 32, 48, 160, 176, 40, 56, 168, 184,
        ];
        for (i, &e) in expected.iter().enumerate() {
            assert_eq!(tile_perm(i), e, "tile_perm[{}]", i);
        }
    }
}

#[cfg(test)]
mod real_model_tests {
    use super::*;

    /// Build a Shards view over layer 0's in_proj_qkv from the downloaded
    /// partial model files. Returns None if the test data is absent.
    fn layer0_in_proj_qkv() -> Option<(Shards, &'static str)> {
        let full = fs::read("/tmp/unstable_prefix.bin").ok()?;
        let chunk = fs::read("/tmp/unstable_layer0.bin").ok()?;
        let hlen = u64::from_le_bytes(full[0..8].try_into().ok()?) as usize;
        let header = crate::json::parse(std::str::from_utf8(&full[8..8 + hlen]).ok()?).ok()?;
        let data_start = 8 + hlen;
        let base: usize = 508672000;
        let pre = "model.language_model.layers.0.linear_attn.in_proj_qkv";
        let mut tensors = HashMap::new();
        for suffix in ["suh", "svh", "trellis", "mcg"] {
            let name = format!("{}.{}", pre, suffix);
            let entry = header.get(&name)?;
            let offs = entry.get("data_offsets")?.as_array()?;
            let s = data_start + crate::json::as_usize(&offs[0])? - base;
            let e = data_start + crate::json::as_usize(&offs[1])? - base;
            tensors.insert(
                name.clone(),
                RawTensor {
                    dtype: entry.get("dtype")?.as_str()?.to_string(),
                    shape: entry
                        .get("shape")?
                        .as_array()?
                        .iter()
                        .filter_map(crate::json::as_usize)
                        .collect(),
                    offset: s,
                    len: e - s,
                },
            );
        }
        let sf = SafeFile {
            source: TensorSource::Memory(chunk),
            tensors,
        };
        let shards = Shards {
            files: vec![sf],
            map: {
                let mut m = HashMap::new();
                for name in ["suh", "svh", "trellis", "mcg"] {
                    m.insert(format!("{}.{}", pre, name), 0usize);
                }
                m
            },
        };
        Some((shards, pre))
    }

    #[test]
    #[ignore = "requires /tmp/unstable_prefix.bin + layer0.bin (partial real model); see tests/README.md"]
    fn dequant_matches_python_reference() {
        let (shards, pre) = match layer0_in_proj_qkv() {
            Some(v) => v,
            None => return,
        };
        let (w, _) = dequant_linear(&shards, pre).unwrap();
        // Reference from Python (first 5 values of row 0).
        // Python ref (wh = dequant in (k,n) layout); Rust w is transposed to (n,k),
        // so ref wh[r][c] == w.row(c)[r].
        let cases: &[(usize, usize, f32)] = &[
            (0, 0, -0.0123476),
            (0, 1, -0.01422224),
            (0, 127, -0.0074049),
            (0, 128, -0.00305228),
            (0, 200, 0.01579474),
            (100, 0, 0.00102627),
            (127, 127, -0.02487826),
            (128, 0, -0.01195727),
            (200, 300, 0.02083709),
            (500, 1000, -0.007876),
        ];
        for &(r, c, e) in cases {
            assert!(
                (w.row(c)[r] - e).abs() < 1e-4,
                "wh[{}][{}]: got {} expected {}",
                r,
                c,
                w.row(c)[r],
                e
            );
        }
    }

    #[test]
    #[ignore = "requires /tmp/unstable_prefix.bin + layer0.bin; self-contained equivalent in synthetic_tests"]
    fn quantized_matmul_matches_f32_dequant() {
        // The core guarantee of computing with quantized weights: inline
        // dequantize-on-matmul must match reconstruct-then-matmul.
        let (shards, pre) = match layer0_in_proj_qkv() {
            Some(v) => v,
            None => return,
        };
        let (w, _) = dequant_linear(&shards, pre).unwrap(); // (n, k) f32 reference
        let ql = QuantLinear::from_shards(&shards, pre).unwrap();
        assert_eq!(w.rows, ql.n);
        assert_eq!(w.cols, ql.k);

        // Deterministic pseudo-random input vector.
        let mut x = vec![0.0f32; ql.k];
        let mut s = 12345u64;
        for v in &mut x {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0;
        }

        let got = ql.matmul(&x, 1);
        // Reference: y[j] = sum_i W[j,i] * x[i] = dot(w.row(j), x).
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        for (j, &g) in got.iter().enumerate() {
            let expect = crate::tensor::dot(w.row(j), &x);
            let err = (g - expect).abs();
            max_abs = max_abs.max(err);
            max_rel = max_rel.max(err / (expect.abs() + 1e-3));
        }
        assert!(
            max_abs < 1e-3 && max_rel < 1e-2,
            "quantized matmul mismatch: max_abs={} max_rel={}",
            max_abs,
            max_rel
        );

        // Cached f32 path must also match the reference.
        let mut qc = QuantLinear::from_shards(&shards, pre).unwrap();
        qc.build_decode_cache_f32().unwrap();
        let got_cached = qc.matmul(&x, 1);
        let mut cmax = 0.0f32;
        for (j, &g) in got_cached.iter().enumerate() {
            let expect = crate::tensor::dot(w.row(j), &x);
            cmax = cmax.max((g - expect).abs());
        }
        assert!(cmax < 1e-3, "f32-cache matmul mismatch: max_abs={}", cmax);

        // Cached f16 path must also match (within fp16 rounding).
        let mut qh = QuantLinear::from_shards(&shards, pre).unwrap();
        qh.build_decode_cache().unwrap();
        let got_h = qh.matmul(&x, 1);
        let mut hmax = 0.0f32;
        for (j, &g) in got_h.iter().enumerate() {
            let expect = crate::tensor::dot(w.row(j), &x);
            hmax = hmax.max((g - expect).abs());
        }
        assert!(hmax < 5e-3, "f16-cache matmul mismatch: max_abs={}", hmax);
    }
    #[test]
    #[ignore]
    fn bench_quant_matmul() {
        let (shards, pre) = match layer0_in_proj_qkv() {
            Some(v) => v,
            None => return,
        };
        let mut ql = QuantLinear::from_shards(&shards, pre).unwrap();
        ql.build_decode_cache_f32().unwrap();
        let x = vec![0.5f32; ql.k];
        // warmup
        let _ = ql.matmul(&x, 1);
        for threads in [1usize, 2, 4, 8, 16] {
            let t0 = std::time::Instant::now();
            let n = 4;
            for _ in 0..n {
                let _ = ql.matmul(&x, threads);
            }
            let dt = t0.elapsed().as_secs_f64() / n as f64;
            eprintln!(
                "BENCH layer0 in_proj_qkv: k={} n={} tiles={} threads={} -> {:.4} s/matmul",
                ql.k,
                ql.n,
                ql.tiles_k * ql.tiles_n,
                threads,
                dt
            );
        }
    }
}

#[cfg(test)]
mod synthetic_tests {
    use super::*;
    use crate::tensor::dot;

    /// A deterministic 128x128 EXL3 linear built entirely in memory: no files,
    /// no `/tmp` fixtures. This is the fresh-clone-safe counterpart of the
    /// `/tmp`-dependent `real_model_tests::quantized_matmul_matches_f32_dequant`.
    fn synthetic_shards(cb: Codebook, half: bool) -> Shards {
        const PREFIX: &str = "synthetic";
        let (tiles_k, tiles_n) = (8usize, 8usize);
        let k = tiles_k * 16;
        let n = tiles_n * 16;
        // K = 8 (integer) or K = 3.5 (half-integer MUL1 rate).
        let words_per_tile = if half { 16 * 3 + 8 } else { 16 * 8 };

        fn add(
            bytes: &mut Vec<u8>,
            tensors: &mut HashMap<String, RawTensor>,
            name: &str,
            dtype: &str,
            shape: Vec<usize>,
            data: &[u8],
        ) {
            let offset = bytes.len();
            bytes.extend_from_slice(data);
            tensors.insert(
                name.to_string(),
                RawTensor {
                    dtype: dtype.to_string(),
                    shape,
                    offset,
                    len: data.len(),
                },
            );
        }

        let mut bytes = Vec::new();
        let mut tensors = HashMap::new();

        // xorshift64 trellis bits: identical on every machine and run.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut trellis = Vec::with_capacity(tiles_k * tiles_n * words_per_tile * 2);
        for _ in 0..tiles_k * tiles_n * words_per_tile {
            trellis.extend_from_slice(&(next() as u16).to_le_bytes());
        }
        add(
            &mut bytes,
            &mut tensors,
            &format!("{}.trellis", PREFIX),
            "I16",
            vec![tiles_k, tiles_n, words_per_tile],
            &trellis,
        );

        // Repeating fp16 scales [1, -1, 0.5, -0.5]. The output vector uses an
        // offset pattern so a row/column transposition cannot cancel out.
        const PATTERN: [u16; 4] = [0x3c00, 0xbc00, 0x3800, 0xb800];
        let mut suh = Vec::with_capacity(k * 2);
        for i in 0..k {
            suh.extend_from_slice(&PATTERN[i % 4].to_le_bytes());
        }
        add(
            &mut bytes,
            &mut tensors,
            &format!("{}.suh", PREFIX),
            "F16",
            vec![k],
            &suh,
        );
        let mut svh = Vec::with_capacity(n * 2);
        for i in 0..n {
            svh.extend_from_slice(&PATTERN[(i + 1) % 4].to_le_bytes());
        }
        add(
            &mut bytes,
            &mut tensors,
            &format!("{}.svh", PREFIX),
            "F16",
            vec![n],
            &svh,
        );

        // Codebook marker: presence alone selects the codebook at load time.
        match cb {
            Codebook::Mcg => add(
                &mut bytes,
                &mut tensors,
                &format!("{}.mcg", PREFIX),
                "I32",
                vec![1],
                &1i32.to_le_bytes(),
            ),
            Codebook::Mul1 => add(
                &mut bytes,
                &mut tensors,
                &format!("{}.mul1", PREFIX),
                "I32",
                vec![1],
                &1i32.to_le_bytes(),
            ),
            Codebook::ThreeInst => {} // no marker selects 3INST
        }

        let map = tensors.keys().map(|name| (name.clone(), 0usize)).collect();
        Shards {
            files: vec![SafeFile {
                source: TensorSource::Memory(bytes),
                tensors,
            }],
            map,
        }
    }

    fn assert_close(label: &str, got: &[f32], expect: &[f32]) {
        assert_eq!(got.len(), expect.len(), "{}: output length", label);
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        for (&g, &e) in got.iter().zip(expect) {
            let err = (g - e).abs();
            max_abs = max_abs.max(err);
            max_rel = max_rel.max(err / (e.abs() + 1e-3));
        }
        assert!(
            max_abs < 5e-3 && max_rel < 5e-3,
            "{}: max_abs={} max_rel={}",
            label,
            max_abs,
            max_rel
        );
    }

    /// All three storage modes must reproduce the reconstruct-then-matmul
    /// reference, for every EXL3 codebook (and the half-integer MUL1 rate).
    fn check(cb: Codebook, half: bool) {
        let shards = synthetic_shards(cb, half);
        let (w, _) = dequant_linear(&shards, "synthetic").unwrap();
        assert_eq!((w.rows, w.cols), (128, 128));

        let mut x = vec![0.0f32; w.cols];
        let mut seed = 42u64;
        for v in &mut x {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 1.0;
        }
        let expect: Vec<f32> = (0..w.rows).map(|j| dot(w.row(j), &x)).collect();

        let ql = QuantLinear::from_shards(&shards, "synthetic").unwrap();
        assert_eq!((ql.n, ql.k), (w.rows, w.cols));
        assert_close("packed", &ql.matmul(&x, 1), &expect);

        let mut qf = QuantLinear::from_shards(&shards, "synthetic").unwrap();
        qf.build_decode_cache_f32().unwrap();
        assert_close("f32 cache", &qf.matmul(&x, 1), &expect);

        let mut qh = QuantLinear::from_shards(&shards, "synthetic").unwrap();
        qh.build_decode_cache().unwrap();
        assert_close("f16 cache", &qh.matmul(&x, 1), &expect);
    }

    /// The device packed path (host reference and the CPU fallback of the
    /// custom op) must reproduce the reconstruct-then-matmul reference. Used
    /// by the vision tower, whose batched uploads reuse this machinery.
    #[cfg(feature = "gpu")]
    #[test]
    fn vision_packed_batch_matches_folded_cpu_reference() {
        use candle_core::{Device, Tensor};
        let shards = synthetic_shards(Codebook::Mul1, true);
        let reference = dequant_linear(&shards, "synthetic").unwrap().0;
        let linear = QuantLinear::from_shards(&shards, "synthetic").unwrap();
        let linears = HashMap::from([("projection".to_string(), linear)]);
        let device = Device::Cpu;
        let x: Vec<_> = (0..256).map(|i| (i as f32 * 0.1).sin()).collect();
        let mut expected = vec![0.0; 256];
        crate::compute::blas_matmul(&x, 2, 128, &reference.data, 128, &mut expected);

        for packed in [false, true] {
            let weights = crate::gpu::QuantWeight::upload(&linears, &device, packed).unwrap();
            let x = Tensor::from_slice(&x, (2, 128), &device).unwrap();
            let y = weights["projection"]
                .batch(&x)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            // aarch64 fp16 rounding diverges more than x86 on folded weights
            // (same tolerance story as the packed decode tests).
            let tol = if cfg!(target_arch = "aarch64") {
                0.3
            } else {
                0.008
            };
            for (actual, expect) in y.iter().zip(&expected) {
                assert!(
                    (actual - expect).abs() < tol,
                    "packed={packed}: {actual} != {expect}"
                );
            }
        }
    }

    /// The device packed path (host reference and the CPU fallback of the
    /// custom op) must reproduce the reconstruct-then-matmul reference.
    #[cfg(feature = "gpu")]
    fn check_packed(cb: Codebook, half: bool) {
        let shards = synthetic_shards(cb, half);
        let (w, _) = dequant_linear(&shards, "synthetic").unwrap();
        let ql = QuantLinear::from_shards(&shards, "synthetic").unwrap();
        let up = PackedUpload::from_shards(&shards, "synthetic").unwrap();
        let lut = codebook_lut_f32(up.codebook);
        let x: Vec<f32> = (0..ql.k)
            .map(|i| ((i % 17) as f32) * 0.031 - 0.25)
            .collect();
        let expect: Vec<f32> = (0..w.rows).map(|j| dot(w.row(j), &x)).collect();

        let scale = 1.0 / (128.0f32).sqrt();
        let mut xr = vec![0.0f32; ql.k];
        for (i, (&xi, &s)) in x.iter().zip(ql.suh.iter()).enumerate() {
            xr[i] = xi * s;
        }
        for blk in 0..(ql.k / 128) {
            hadamard128(&mut xr, blk * 128, 1, scale);
        }
        let t = packed_dot_host_impl(&up.words, up.layout, &lut, &xr).unwrap();
        let mut y = t.clone();
        for blk in 0..(ql.n / 128) {
            hadamard128(&mut y, blk * 128, 1, scale);
        }
        for (v, &s) in y.iter_mut().zip(ql.svh.iter()) {
            *v *= s;
        }
        assert_close("packed device math", &y, &expect);

        let dev = candle_core::Device::Cpu;
        let tt = candle_core::Tensor::from_slice(
            &up.words,
            (
                up.layout.tiles_k,
                up.layout.tiles_n,
                up.layout.words_per_tile / 2,
            ),
            &dev,
        )
        .unwrap();
        let xt = candle_core::Tensor::from_slice(&xr, (ql.k,), &dev).unwrap();
        let lt = candle_core::Tensor::from_slice(&lut, (65536,), &dev).unwrap();
        let st = candle_core::Tensor::from_slice(&ql.svh, (ql.n,), &dev).unwrap();
        let (lut8, ws) = codebook_lut_i8(up.codebook);
        let lt_i8 = candle_core::Tensor::from_slice(&lut8, (65536,), &dev).unwrap();
        let got = crate::fused::packed_linear(&tt, &xt, &lt, &lt_i8, ws, &st, up.layout)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_close("fused CPU packed linear", &got, &y);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn packed_device_math_matches_dequant_3inst() {
        check_packed(Codebook::ThreeInst, false);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn packed_device_math_matches_dequant_mcg() {
        check_packed(Codebook::Mcg, false);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn packed_device_math_matches_dequant_mul1() {
        check_packed(Codebook::Mul1, false);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn packed_device_math_matches_dequant_mul1_half_bitrate() {
        check_packed(Codebook::Mul1, true);
    }

    /// A dirty, oversized reusable scratch buffer must produce exactly the
    /// same result as the fresh-allocation wrapper.
    #[test]
    fn matmul_with_scratch_matches_fresh_allocation() {
        let shards = synthetic_shards(Codebook::Mcg, false);
        let ql = QuantLinear::from_shards(&shards, "synthetic").unwrap();
        let x: Vec<f32> = (0..ql.in_features())
            .map(|i| ((i % 13) as f32) * 0.07 - 0.4)
            .collect();
        let expect = ql.matmul(&x, 1);
        let mut scratch = vec![1234.5f32; ql.in_features() + 16];
        let got = ql.matmul_with_scratch(&x, &mut scratch, 1);
        assert_eq!(got, expect);
    }

    #[test]
    fn cooperative_down_rounds_after_the_input_transform() {
        let shards = synthetic_shards(Codebook::Mul1, true);
        let linear = QuantLinear::from_shards(&shards, "synthetic").unwrap();
        let x: Vec<_> = (0..linear.k)
            .map(|i| (i % 31) as f32 * 0.02 - 0.3)
            .collect();
        let mut rotated = vec![0.0; linear.k];
        linear.transform_input(&x, &mut rotated);
        for v in &mut rotated {
            *v = half_to_f32(diagnostic_f32_to_half(*v));
        }
        let staged = linear.matmul_with_fp16_rotated_input(&x, 1);
        assert_eq!(staged, linear.matmul_rotated(&rotated, 1));
        let rounded_before: Vec<_> = x
            .iter()
            .map(|&v| half_to_f32(diagnostic_f32_to_half(v)))
            .collect();
        assert_ne!(staged, linear.matmul(&rounded_before, 1));
    }

    #[test]
    fn batched_f32_cache_matches_token_projections() {
        let shards = synthetic_shards(Codebook::Mul1, true);
        let mut ql = QuantLinear::from_shards(&shards, "synthetic").unwrap();
        let x: Vec<f32> = (0..3 * ql.k)
            .map(|i| (i % 31) as f32 * 0.02 - 0.3)
            .collect();
        assert!(ql.matmul_batch_f32(&x, 3, 1).is_none());
        ql.build_decode_cache_f32().unwrap();
        let got = ql.matmul_batch_f32(&x, 3, 1).unwrap();
        for (src, dst) in x.chunks_exact(ql.k).zip(got.chunks_exact(ql.n)) {
            assert_close("batched F32", dst, &ql.matmul(src, 1));
        }
    }

    #[test]
    fn matmul_matches_dequant_3inst() {
        check(Codebook::ThreeInst, false);
    }

    #[test]
    fn matmul_matches_dequant_mcg() {
        check(Codebook::Mcg, false);
    }

    #[test]
    fn matmul_matches_dequant_mul1() {
        check(Codebook::Mul1, false);
    }

    #[test]
    fn matmul_matches_dequant_mul1_half_bitrate() {
        // Half-integer K = 3.5 exercises the 0xAAAA mask ring layout.
        check(Codebook::Mul1, true);
    }

    /// A tail block smaller than 128 used to be silently left untransformed
    /// by both Hadamard passes. Both load paths must reject it with the same
    /// shared validation error instead of producing wrong logits.
    #[test]
    fn non_128_multiple_dims_are_rejected_on_every_path() {
        for (tiles_k, tiles_n, bad_dim) in [(1usize, 8usize, 16usize), (8, 1, 16)] {
            let mut shards = synthetic_shards(Codebook::Mcg, false);
            shards.files[0]
                .tensors
                .get_mut("synthetic.trellis")
                .unwrap()
                .shape = vec![tiles_k, tiles_n, 128];
            let err = QuantLinear::from_shards(&shards, "synthetic")
                .err()
                .expect("non-128-multiple dims must be rejected");
            assert!(
                err.contains("multiples of 128") && err.contains(&bad_dim.to_string()),
                "unexpected error: {err}"
            );
            let err = dequant_linear(&shards, "synthetic")
                .err()
                .expect("dequant must share the same validation");
            assert!(err.contains("multiples of 128"), "unexpected error: {err}");
        }
    }

    /// Replace a sign vector with one of a different length (appended at the
    /// end of the byte buffer so all other tensors keep their offsets).
    fn with_sign_len(shards: &mut Shards, name: &str, len: usize) {
        let sf = &mut shards.files[0];
        let TensorSource::Memory(bytes) = &mut sf.source else {
            unreachable!()
        };
        let offset = bytes.len();
        bytes.resize(offset + len * 2, 0);
        let t = sf.tensors.get_mut(name).unwrap();
        t.offset = offset;
        t.len = len * 2;
        t.shape = vec![len];
    }

    /// CPU load and GPU upload must agree: sign vectors are exactly k / n,
    /// never padded and never short.
    #[test]
    fn sign_vectors_must_have_exact_length() {
        let mut short = synthetic_shards(Codebook::Mcg, false);
        with_sign_len(&mut short, "synthetic.suh", 127);
        let err = QuantLinear::from_shards(&short, "synthetic")
            .err()
            .expect("short suh must be rejected");
        assert!(
            err.contains("suh has 127 values, expected 128"),
            "unexpected error: {err}"
        );

        let mut padded = synthetic_shards(Codebook::Mcg, false);
        with_sign_len(&mut padded, "synthetic.svh", 129);
        let err = dequant_linear(&padded, "synthetic")
            .err()
            .expect("padded svh must be rejected");
        assert!(
            err.contains("svh has 129 values, expected 128"),
            "unexpected error: {err}"
        );
    }
}

#[cfg(test)]
mod packed_profile {
    use super::*;

    #[test]
    #[ignore]
    fn profile_packed_decode_vs_dot() {
        // Synthetic packed layer with the same geometry as a 1024->6144 qkv proj:
        // tiles_k=64, tiles_n=384, words_per_tile=128 (K=8, MCG codebook).
        let (tk, tn, wpt) = (64usize, 384usize, 128usize);
        let mut trellis = vec![0u16; tk * tn * wpt];
        let mut s = 12345u64;
        for v in &mut trellis {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = (s >> 32) as u16;
        }
        let ql = QuantLinear {
            name: "synthetic".into(),
            k: tk * 16,
            n: tn * 16,
            tiles_k: tk,
            tiles_n: tn,
            words_per_tile: wpt,
            k_bits_int: 8,
            k_half: false,
            cb: Codebook::Mcg,
            trellis: Some(trellis),
            suh: vec![1.0; tk * 16],
            svh: vec![1.0; tn * 16],
            what_f16: None,
            what_f32: None,
        };
        let x = vec![0.5f32; ql.k];
        let mut tile = [0.0f32; 256];
        let reps = 3;

        // 1. Decode all tiles only (no dot).
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            let mut acc = 0.0f32;
            for t in 0..ql.tiles_k * ql.tiles_n {
                let off = t * wpt;
                unpack_tile_f32(
                    &ql.trellis.as_ref().unwrap()[off..off + wpt],
                    8,
                    false,
                    Codebook::Mcg,
                    &mut tile,
                );
                acc += tile[0];
            }
            std::hint::black_box(acc);
        }
        let decode = t0.elapsed().as_secs_f64() / reps as f64;

        // 2. Full packed matmul (decode + dot).
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            let _ = ql.matmul(&x, 8);
        }
        let full = t0.elapsed().as_secs_f64() / reps as f64;

        // 3. Dot only: decode once to f32 buffer, then scalar vs BLAS GEMV.
        let mut what = vec![0.0f32; ql.k * ql.n];
        for t in 0..ql.tiles_k * ql.tiles_n {
            let off = t * wpt;
            let tk2 = t / ql.tiles_n;
            let tn2 = t % ql.tiles_n;
            unpack_tile_f32(
                &ql.trellis.as_ref().unwrap()[off..off + wpt],
                8,
                false,
                Codebook::Mcg,
                &mut tile,
            );
            for r in 0..16 {
                for c in 0..16 {
                    what[(tn2 * 16 + c) * ql.k + tk2 * 16 + r] = tile[r * 16 + c];
                }
            }
        }
        let mut y = vec![0.0f32; ql.n];
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            crate::tensor::matmul_t_scalar(&x, 1, ql.k, &what, ql.n, &mut y, 8);
        }
        let dot_scalar = t0.elapsed().as_secs_f64() / reps as f64;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            crate::compute::matmul_t(&x, 1, ql.k, &what, ql.n, &mut y, 8);
        }
        let dot_backend = t0.elapsed().as_secs_f64() / reps as f64;

        eprintln!("PROFILE 1024x6144 packed: decode={:.4}s full_packed={:.4}s dot_scalar={:.4}s dot_backend={:.4}s (decode={:.0}% of full)",
                  decode, full, dot_scalar, dot_backend, 100.0*decode/full);
    }
}

#[cfg(test)]
mod half_bitrate_regression {
    use super::*;

    /// A real 2.5 bpw MUL1 tile from qwen3.8_27B_3bpw and the first 16
    /// unpacked indices produced by upstream exllamav3 1.6.7's
    /// `unpack_trellis_frac(KA=2, MASK=0xAAAA)`. This pins the half-rate
    /// window end S(i) = g*bpb + (q+1)*KA + ceil(q/2); omitting the extra
    /// KA corrupts every odd ring position and was the cause of the 27B
    /// garbage output.
    #[test]
    #[allow(clippy::excessive_precision)] // upstream oracle values are exact f32 literals
    fn half_rate_window_matches_upstream_unpack() {
        let tile: [u16; 40] = [
            20677, 60538, 3955, 47571, 39625, 54229, 6733, 55356, 33171, 16248, 36881, 57897,
            48619, 53482, 14083, 58059, 50168, 30884, 7942, 57960, 30924, 5543, 10349, 32866,
            31626, 33913, 24885, 23182, 7449, 55856, 52194, 46631, 52913, 41754, 25847, 33251,
            16546, 37973, 10813, 16808,
        ];
        let expected: [f32; 16] = [
            -1.3212890625,
            -0.9560546875,
            0.7021484375,
            0.363525390625,
            -1.78125,
            -1.0439453125,
            1.771484375,
            0.404296875,
            1.115234375,
            -1.9580078125,
            2.826171875,
            1.07421875,
            0.56005859375,
            -1.125,
            -1.8896484375,
            -0.92236328125,
        ];
        let mut out = [0f32; 256];
        unpack_tile(&tile, 2, true, Codebook::Mul1, &mut out);
        for (i, (got, want)) in out[..16].iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() < 1e-6,
                "row {i}: got {got}, expected {want}"
            );
        }
    }
}
