//! Safe launch wrapper of the split-KV decode attention kernel.
//!
//! Split-KV decode attention with a fixed-order combine.
//!
//! [`CudaContext::attn_decode`] queues two kernels on a [`DeviceStream`] and returns. The part
//! kernel gives every (split, kv head, token) block one partial softmax of its key range. The
//! combine kernel merges the partials in split-index order (no float atomic), divides, applies
//! `sigmoid(gate)` with `proj` present, and writes `out`. The call allocates nothing, copies
//! nothing, and never synchronizes. A fault in the queued work surfaces at the next synchronize of
//! the stream and latches the backend there.
//!
//! What the caller guarantees:
//! - `kv_len` is a device `i32` word read at kernel execution time, so one captured graph serves
//!   every position. Token 0 sees the keys `0..kv_len`, and token `t` sees `0..kv_len + t`. For
//!   `window > 0`, the visible keys are cut to the last `window` positions. For a decode step,
//!   `kv_len = pos + 1` after `attn_prep` appended row `pos`. The `attn_prep` `pos_dev` and this
//!   word must come from one `StepParams`. An out-of-range `*pos_dev` causes a silent out-of-bounds
//!   write in `attn_prep` that this kernel cannot remedy.
//! - The cache rows `0..kv_len + m - 1` (or the ring cells) hold the appended K and V
//!   before queuing the call. This ordering comes from the same stream or an event.
//! - `part` is scratch that is dead after the call. Any use of its bytes on another stream (the
//!   arena may share them) must be ordered by an event. The overlap check of this call covers this
//!   call only.
//!
//! A `kv_len` outside `1..=cache_rows - (m - 1)` (linear cache) or outside `1..2^30` (ring) makes
//! `out` NaN. The host cannot check a device word, so the non-finite logit check ends the job
//! instead. A non-finite `out` reaches the logits and is status bit 2 (Backend `sample`). An
//! invalid `pos`/`kv_len` pair is bit 4 (Backend `step_params`).
//!
//! Every other argument is checked here, before any native call, and refused as `BadRequest`. The
//! rules below mirror `valid()` of `attn_decode.cu`, so the native entry cannot return
//! `INVALID_ARGUMENT` (which would latch the backend). Local rules carry the tag
//! `attn_decode: <rule>`. Size, alignment, and overlap are refused by `require_fit`
//! and `require_apart` with their own texts.

use std::ffi::c_int;

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::attn_decode::{
    AttnDecodeRaw, AttnInts, attn_decode_launch, attn_decode_sinks_launch,
};

/// The most rows one launch scores.
pub(crate) const MAX_TOKENS: usize = 16;
/// The most kv heads (the kernel's grid and the part layout are sized for it).
const MAX_KV_HEADS: usize = 64;
/// The most splits (one thread per split in the combine statistics step).
const MAX_SPLITS: usize = 128;
const TILE_KEYS: usize = 32;
const MAX_MIN_KEYS: usize = 1 << 20;
const SCALE_LIMIT: f32 = 1e30;

/// Geometry of one call: `m` tokens, `n_head` query heads over `n_kv_head` kv heads (8 or 16 per kv
/// head). `head_dim` is 128 or 256, and the cache has `cache_rows` rows. `ld` is the row length of
/// the projection (0 or unused without `proj`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttnShape {
    pub(crate) m: usize,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) cache_rows: usize,
    pub(crate) ld: usize,
}

/// Which positions a token sees: `window` 0 is all of them. Otherwise it sees the last `window`
/// positions (the token's own position counts as one). `ring` 0 is a linear cache. Otherwise
/// position `p` lives in row `p % ring`. This requires `window > 0`
/// and `window + m - 1 <= ring <= cache_rows`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttnSpan {
    pub(crate) window: i64,
    pub(crate) ring: i64,
}

impl AttnSpan {
    /// All positions of a linear cache (Qwen3.6).
    pub(crate) const FULL: Self = Self { window: 0, ring: 0 };
}

/// The split plan: a grid of `max_splits` blocks per kv head and token, and the fewest keys
/// (a multiple of 32) worth one split. They are constants of a step: the same input gives the
/// same bytes only for one plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AttnSplit {
    pub(crate) max_splits: usize,
    pub(crate) min_keys: usize,
}

impl AttnSplit {
    /// The fp16 plan.
    pub(crate) const STAGE1: Self = Self {
        max_splits: 64,
        min_keys: 32,
    };

    /// The KV8 plan of the Int8G32 step: `attn_decode_q8` reads contiguous 64-cell tiles, so its
    /// `min_keys` is a multiple of 64 and the fp16 `STAGE1` (32) is refused. `max_splits = 82`
    /// fills 1.00 exact wave on 82-SM `sm_86` GPUs (`82 * 2 kv_heads = 164` CTAs at 2 blocks/SM)
    /// while staying within `MAX_SPLITS = 128`.
    pub(crate) const Q8: Self = Self {
        max_splits: 82,
        min_keys: 64,
    };
}

/// One decode attention call. All ranges are device ranges of this context.
///
/// - `q`: f32 `[m][n_head][head_dim]`, 16-byte aligned, after RMSNorm and rope, not scaled.
/// - `proj`: none (no output gate) or f32 `[m][ld]` with `ld >= n_head * 2 * head_dim`. Head `h`'s
///   gate is at column `h * 2 * head_dim + head_dim + d`.
/// - `k_cache`, `v_cache`: fp16 `[cache_rows][n_kv_head][head_dim]`, 16-byte aligned.
/// - `kv_len`: one device `i32`, 4-byte aligned.
/// - `part`: f32 scratch of [`attn_part_bytes`] bytes, 16-byte aligned, needs no initialization.
/// - `out`: f32 `[m][n_head * head_dim]`.
/// - `scale`: multiplies the scores, finite and in `(0, 1e30)`. For Qwen3.6, it is
///   `1/sqrt(256) = 0.0625`.
pub(crate) struct AttnDecodeCall<'b> {
    pub(crate) shape: AttnShape,
    pub(crate) span: AttnSpan,
    pub(crate) split: AttnSplit,
    pub(crate) scale: f32,
    pub(crate) q: DeviceRange<'b>,
    pub(crate) proj: Option<DeviceRange<'b>>,
    pub(crate) k_cache: DeviceRange<'b>,
    pub(crate) v_cache: DeviceRange<'b>,
    pub(crate) kv_len: DeviceRange<'b>,
    pub(crate) part: DeviceRange<'b>,
    pub(crate) out: DeviceRange<'b>,
}

fn rule(tag: &str, detail: &str) -> EngError {
    EngError::BadRequest(format!("attn_decode: {tag}: {detail}"))
}

/// Bytes of the `part` scratch: `m * n_kv_head * max_splits * group * (2 + head_dim) * 4`,
/// where `group` is the query heads per kv head (8 or 16).
pub(crate) fn attn_part_bytes(
    m: usize,
    n_kv_head: usize,
    head_dim: usize,
    max_splits: usize,
    group: usize,
) -> Result<usize, EngError> {
    head_dim
        .checked_add(2)
        .and_then(|row| row.checked_mul(group))
        .and_then(|row| row.checked_mul(4))
        .and_then(|row| row.checked_mul(max_splits))
        .and_then(|row| row.checked_mul(n_kv_head))
        .and_then(|row| row.checked_mul(m))
        .ok_or_else(|| rule("size overflow", "the part scratch size overflows"))
}

fn to_int(name: &str, value: usize) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| rule("exceeds i32", &format!("{name} is {value}")))
}

fn signed_int(name: &str, value: i64) -> Result<c_int, EngError> {
    c_int::try_from(value).map_err(|_| rule("exceeds i32", &format!("{name} is {value}")))
}

/// Rule (2): every value that goes to C as `c_int` fits `i32`, converted once so that no
/// conversion can fail inside the launch closure. `ld` is 0 without `proj`.
fn convert_ints(call: &AttnDecodeCall<'_>) -> Result<AttnInts, EngError> {
    let (shape, span, split) = (&call.shape, &call.span, &call.split);
    let ld = if call.proj.is_some() { shape.ld } else { 0 };
    Ok(AttnInts {
        m: to_int("m", shape.m)?,
        n_head: to_int("n_head", shape.n_head)?,
        n_kv_head: to_int("n_kv_head", shape.n_kv_head)?,
        head_dim: to_int("head_dim", shape.head_dim)?,
        ld: to_int("ld", ld)?,
        cache_rows: to_int("cache_rows", shape.cache_rows)?,
        max_splits: to_int("max_splits", split.max_splits)?,
        min_keys: to_int("min_keys", split.min_keys)?,
        window: signed_int("window", span.window)?,
        ring: signed_int("ring", span.ring)?,
    })
}

/// Rule (3), geometry.
fn check_geometry(call: &AttnDecodeCall<'_>) -> Result<(), EngError> {
    let shape = &call.shape;
    if !(1..=MAX_TOKENS).contains(&shape.m) {
        return Err(rule("tokens", &format!("m is {}, not 1 to 16", shape.m)));
    }
    let kv_heads = (1..=MAX_KV_HEADS).contains(&shape.n_kv_head);
    let grouped = shape.n_head == 8 * shape.n_kv_head || shape.n_head == 16 * shape.n_kv_head;
    if !kv_heads || !grouped {
        return Err(rule(
            "heads",
            &format!(
                "n_head {} and n_kv_head {} are not 8 or 16 query heads per kv head, 1 to 64 kv heads",
                shape.n_head, shape.n_kv_head
            ),
        ));
    }
    if shape.head_dim != 128 && shape.head_dim != 256 {
        return Err(rule("head_dim", "head_dim is not 128 or 256"));
    }
    if shape.cache_rows < 1 {
        return Err(rule("cache_rows", "cache_rows is 0"));
    }
    if call.proj.is_some() && shape.ld < shape.n_head * 2 * shape.head_dim {
        return Err(rule("ld", "ld is below n_head * 2 * head_dim"));
    }
    Ok(())
}

/// Rule (3), window and ring. The sum is in `i64`: `window` may be `i32::MAX`.
fn check_span(call: &AttnDecodeCall<'_>) -> Result<(), EngError> {
    let (span, shape) = (&call.span, &call.shape);
    if span.window < 0 {
        return Err(rule("window", "window is negative"));
    }
    if span.ring < 0 {
        return Err(rule("ring", "ring is negative"));
    }
    if span.ring == 0 {
        return Ok(());
    }
    let tokens_after = i64::try_from(shape.m - 1).map_err(|_| rule("tokens", "m is too large"))?;
    let rows = i64::try_from(shape.cache_rows).map_err(|_| rule("cache_rows", "too large"))?;
    if span.window == 0 {
        return Err(rule("ring", "a ring needs a window"));
    }
    if span.ring > rows {
        return Err(rule("ring", "ring is above cache_rows"));
    }
    if span.ring < span.window + tokens_after {
        return Err(rule("ring", "ring is below window + m - 1"));
    }
    Ok(())
}

/// Rule (3), split plan and scale.
fn check_plan(call: &AttnDecodeCall<'_>) -> Result<(), EngError> {
    let split = &call.split;
    if !(1..=MAX_SPLITS).contains(&split.max_splits) {
        return Err(rule("max_splits", "max_splits is not 1 to 128"));
    }
    let keys_ok = (TILE_KEYS..=MAX_MIN_KEYS).contains(&split.min_keys)
        && split.min_keys.is_multiple_of(TILE_KEYS);
    if !keys_ok {
        return Err(rule(
            "min_keys",
            "min_keys is not a multiple of 32 up to 2^20",
        ));
    }
    if !(call.scale.is_finite() && call.scale > 0.0 && call.scale < SCALE_LIMIT) {
        return Err(rule("scale", "scale is not finite and in (0, 1e30)"));
    }
    Ok(())
}

struct Needs {
    q: usize,
    proj: usize,
    cache: usize,
    part: usize,
    out: usize,
}

fn product(factors: &[usize]) -> Result<usize, EngError> {
    super::super::checked_product(factors, || rule("size overflow", "a range size overflows"))
}

/// Rules (4) and (5), the sizes.
fn needs(call: &AttnDecodeCall<'_>) -> Result<Needs, EngError> {
    let shape = &call.shape;
    let heads = product(&[shape.n_head, shape.head_dim])?;
    let proj = if call.proj.is_some() {
        let last_rows = product(&[shape.m - 1, shape.ld, 4])?;
        last_rows
            .checked_add(product(&[heads, 2, 4])?)
            .ok_or_else(|| rule("size overflow", "the proj size overflows"))?
    } else {
        0
    };
    let split = &call.split;
    Ok(Needs {
        q: product(&[shape.m, heads, 4])?,
        proj,
        cache: product(&[shape.cache_rows, shape.n_kv_head, shape.head_dim, 2])?,
        part: attn_part_bytes(
            shape.m,
            shape.n_kv_head,
            shape.head_dim,
            split.max_splits,
            shape.n_head / shape.n_kv_head,
        )?,
        out: product(&[shape.m, heads, 4])?,
    })
}

/// Rules (4) and (5), size and alignment.
fn check_fit(call: &AttnDecodeCall<'_>, need: &Needs) -> Result<(), EngError> {
    require_fit("q", &call.q, need.q, 16)?;
    if let Some(proj) = &call.proj {
        require_fit("proj", proj, need.proj, 4)?;
    }
    require_fit("k_cache", &call.k_cache, need.cache, 16)?;
    require_fit("v_cache", &call.v_cache, need.cache, 16)?;
    require_fit("kv_len", &call.kv_len, 4, 4)?;
    require_fit("part", &call.part, need.part, 16)?;
    require_fit("out", &call.out, need.out, 4)
}

/// Rule (6), disjointness: `out` and `part` are written, so each is apart from every other range.
/// The inputs may overlap each other.
fn check_apart(call: &AttnDecodeCall<'_>, need: &Needs) -> Result<(), EngError> {
    let out = Claim::of("out", &call.out, need.out);
    let part = Claim::of("part", &call.part, need.part);
    let mut reads = vec![
        Claim::of("q", &call.q, need.q),
        Claim::of("k_cache", &call.k_cache, need.cache),
        Claim::of("v_cache", &call.v_cache, need.cache),
        Claim::of("kv_len", &call.kv_len, 4),
    ];
    if let Some(proj) = &call.proj {
        reads.push(Claim::of("proj", proj, need.proj));
    }
    for read in &reads {
        require_apart(&out, read)?;
    }
    require_apart(&out, &part)?;
    for read in &reads {
        require_apart(&part, read)?;
    }
    Ok(())
}

impl CudaContext {
    /// Queues the decode attention of `call` on `stream`: the part kernel, then the combine kernel.
    /// Returns after both are queued. The output is valid after the stream drained.
    ///
    /// The module doc lists the caller guarantees: the `kv_len` word, the appended cache rows,
    /// and the ordering of any other-stream use of `part`. It also states the NaN rule for an
    /// out-of-range `kv_len`.
    ///
    /// Returns `BadRequest`, before any native call and with the backend unchanged, for invalid
    /// arguments. Invalid cases are a stream or buffer of another context, or an integer outside
    /// `i32`. Invalid cases also include a refused geometry, window, ring, split, or scale. Short
    /// or misaligned ranges, or an `out` or `part` range overlapping another call range, also
    /// return that error.
    pub(crate) fn attn_decode(
        &self,
        stream: &DeviceStream,
        call: AttnDecodeCall<'_>,
    ) -> Result<(), EngError> {
        self.attn_decode_inner(stream, call, None)
    }

    /// Adds one raw F32 zero-value softmax logit per query head, without QK scaling. Sinks must be
    /// disjoint from out/part. The device kv_len and capture contract is unchanged.
    #[allow(dead_code)] // Staged until a model caller is qualified.
    pub(crate) fn attn_decode_sinks(
        &self,
        stream: &DeviceStream,
        call: AttnDecodeCall<'_>,
        sinks: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        self.attn_decode_inner(stream, call, Some(sinks))
    }

    fn attn_decode_inner(
        &self,
        stream: &DeviceStream,
        call: AttnDecodeCall<'_>,
        sinks: Option<DeviceRange<'_>>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let ints = convert_ints(&call)?;
        check_geometry(&call)?;
        check_span(&call)?;
        check_plan(&call)?;
        let need = needs(&call)?;
        check_fit(&call, &need)?;
        check_apart(&call, &need)?;
        if let Some(sinks) = &sinks {
            let bytes = product(&[call.shape.n_head, 4])?;
            require_fit("decode sinks", sinks, bytes, 4)?;
            let read = Claim::of("decode sinks", sinks, bytes);
            require_apart(&Claim::of("out", &call.out, need.out), &read)?;
            require_apart(&Claim::of("part", &call.part, need.part), &read)?;
        }
        let q = self.raw_range(&call.q)?;
        let proj = call.proj.as_ref().map(|r| self.raw_range(r)).transpose()?;
        let k_cache = self.raw_range(&call.k_cache)?;
        let v_cache = self.raw_range(&call.v_cache)?;
        let kv_len = self.raw_range(&call.kv_len)?;
        let part = self.raw_range(&call.part)?;
        let out = self.raw_range(&call.out)?;
        let sinks = sinks.as_ref().map(|r| self.raw_range(r)).transpose()?;
        let scale = call.scale;
        self.launch_on(stream, move |raw| {
            let io = AttnDecodeRaw {
                q,
                proj,
                k_cache,
                v_cache,
                kv_len,
                part,
                out,
                ints,
                scale,
            };
            match sinks {
                Some(sinks) => attn_decode_sinks_launch(raw, io, sinks),
                None => attn_decode_launch(raw, io),
            }
        })
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests;
