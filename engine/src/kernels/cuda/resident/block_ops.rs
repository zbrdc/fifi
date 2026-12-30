//! The row operations of a hybrid decoder block. [`CudaContext::block_op`] queues one launch of
//! `native/resident/block_ops.cu` on a [`DeviceStream`] and returns after the queue call. It
//! allocates nothing, copies nothing, and never synchronizes.
//!
//! A [`BlockOp`] built by one constructor of this file describes each operation. The slot table,
//! formulas, and layouts of every operation are in `native/resident/block_ops.h`. All operations
//! take `n` token rows, so decode (`n = 1`) and prefill chunks use the same entry.
//!
//! Every refusal is a `BadRequest` and happens before any native call. The rules run in order. The
//! backend must be usable, and every integer must fit a C int. Each range must hold the bytes the
//! operation reads or writes and be 4-byte aligned. Each range the operation writes must overlap no
//! other range of the call. A refused call changes nothing.

use crate::EngError;
use crate::kernels::cuda::context::{
    Claim, CudaContext, DeviceRange, DeviceStream, require_apart, require_fit,
};
use crate::kernels::cuda::native::resident::block_ops::{
    BlockOpsRaw, FLOATS, INTS, PTRS, SlotRaw, block_ops_launch,
};
use crate::kernels::cuda::resident::qsa_index::{QsaIndexer, QsaPosition, QsaSelectCall};
use crate::kernels::cuda::resident::quantize_q8_1::q8_1_bytes;

/// Selects the pipelined 128x128 expand and 2-stage `ex2.approx` unabsorbed MLA kernels on sm_80+.
/// Default is on. Set `FIFI_CUDA_MLA_UNABSORBED_FAST=0` to roll back to the legacy kernels.
pub(crate) fn mla_unabsorbed_fast_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::env_switch::rollback_default_on("FIFI_CUDA_MLA_UNABSORBED_FAST"))
}

/// Slots of the generic argument block, named in refusal text.
const SLOT_NAMES: [&str; PTRS] = [
    "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11",
];

const HC_HEAD: usize = 4;
const HC_MIXES: usize = 17;

/// One queued row operation: the code, its integers and floats, and the used slots.
pub(crate) struct BlockOp<'b> {
    op: i32,
    ints: [i32; INTS],
    floats: [f32; FLOATS],
    slots: Vec<(usize, DeviceRange<'b>, usize, bool)>,
}

fn int(value: usize) -> Result<i32, EngError> {
    i32::try_from(value)
        .map_err(|_| EngError::BadRequest("a block operation size does not fit a C int".into()))
}

fn bytes(factors: &[usize]) -> Result<usize, EngError> {
    factors
        .iter()
        .try_fold(1usize, |acc, factor| acc.checked_mul(*factor))
        .ok_or_else(|| EngError::BadRequest("a block operation size overflows".into()))
}

fn q8_rows(width: usize, rows: usize) -> Result<usize, EngError> {
    q8_1_bytes(width, rows)
        .ok_or_else(|| EngError::BadRequest("a block operation q8 size overflows".into()))
}

/// Element type of the hyper-connection mixing matrix passed to [`BlockOp::hc_read`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HcFnDtype {
    F16 = 0,
    Bf16 = 1,
}

fn validate_hc_read_raw(
    n: i32,
    h: i32,
    fn_dtype: i32,
    eps: f32,
    magnitude: f32,
) -> Result<(), EngError> {
    if !(1..=65536).contains(&n)
        || !(64..=8192).contains(&h)
        || (h & 1) != 0
        || (fn_dtype != HcFnDtype::F16 as i32 && fn_dtype != HcFnDtype::Bf16 as i32)
        || !eps.is_finite()
        || eps <= 0.0
        || !magnitude.is_finite()
        || magnitude <= 0.0
    {
        return Err(EngError::BadRequest(format!(
            "invalid hc_read geometry: n={n}, h={h}, fn_dtype={fn_dtype}, eps={eps}, magnitude={magnitude}"
        )));
    }
    Ok(())
}

fn validate_rows_add_scaled_bias_raw(rows: i32, dim: i32, scale: f32) -> Result<(), EngError> {
    if !(1..=65535).contains(&rows) || !(1..=65536).contains(&dim) || !scale.is_finite() {
        return Err(EngError::BadRequest(format!(
            "invalid rows_add_scaled_bias geometry: rows={rows}, dim={dim}, scale={scale}"
        )));
    }
    Ok(())
}

impl<'b> BlockOp<'b> {
    fn new(op: i32, ints: &[usize], floats: &[f32]) -> Result<Self, EngError> {
        let mut packed_ints = [0i32; INTS];
        for (slot, value) in ints.iter().enumerate() {
            packed_ints[slot] = int(*value)?;
        }
        let mut packed_floats = [0f32; FLOATS];
        packed_floats[..floats.len()].copy_from_slice(floats);
        Ok(Self {
            op,
            ints: packed_ints,
            floats: packed_floats,
            slots: Vec::new(),
        })
    }

    fn read(mut self, slot: usize, range: DeviceRange<'b>, need: usize) -> Self {
        self.slots.push((slot, range, need, false));
        self
    }

    fn write(mut self, slot: usize, range: DeviceRange<'b>, need: usize) -> Self {
        self.slots.push((slot, range, need, true));
        self
    }

    /// Mixed-residual read of one site: the stream mixes, the pre-weighted branch sum, and the
    /// post weights and stream-mixing matrix the matching apply consumes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hc_read(
        n: usize,
        h: usize,
        eps: f32,
        magnitude: f32,
        fn_dtype: HcFnDtype,
        resid: DeviceRange<'b>,
        mix_w: DeviceRange<'b>,
        base: DeviceRange<'b>,
        scale: DeviceRange<'b>,
        branch: DeviceRange<'b>,
        post: DeviceRange<'b>,
        comb: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        validate_hc_read_raw(int(n)?, int(h)?, fn_dtype as i32, eps, magnitude)?;
        let width = bytes(&[HC_HEAD, h])?;
        Ok(Self::new(1, &[n, h, fn_dtype as usize], &[eps, magnitude])?
            .read(0, resid, bytes(&[n, width, 4])?)
            .read(1, mix_w, bytes(&[HC_MIXES, width, 2])?)
            .read(2, base, HC_MIXES * 4)
            .read(3, scale, 16)
            .write(4, branch, bytes(&[n, h, 4])?)
            .write(5, post, bytes(&[n, HC_HEAD, 4])?)
            .write(6, comb, bytes(&[n, 16, 4])?))
    }

    /// The mean of the four streams of token row `row`.
    pub(crate) fn hc_mean(
        row: usize,
        h: usize,
        resid: DeviceRange<'b>,
        out: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        Ok(Self::new(4, &[row, h], &[])?
            .read(0, resid, bytes(&[row + 1, HC_HEAD, h, 4])?)
            .write(1, out, bytes(&[h, 4])?))
    }

    /// Copies each of `n` rows of `h` floats into all `streams` residual streams, bit for bit.
    pub(crate) fn hc_broadcast(
        n: usize,
        streams: usize,
        h: usize,
        src: DeviceRange<'b>,
        dst: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        if !(1..=65_536).contains(&n) || !(1..=16).contains(&streams) || !(1..=16_384).contains(&h)
        {
            return Err(EngError::BadRequest(format!(
                "hc_broadcast: invalid shape n={n}, streams={streams}, h={h}"
            )));
        }
        Ok(Self::new(17, &[n, streams, h], &[])?
            .read(0, src, bytes(&[n, h, 4])?)
            .write(1, dst, bytes(&[n, streams, h, 4])?))
    }

    /// Finishes the inputs of the shared delta-rule scan in the per-channel form. It scales the `v`
    /// third of the `[q | k | v]` conv rows (`qkv`) in place. The scale is the fold of its beta
    /// and delta logits. It also emits one decay value per key channel (`decay`). It writes the
    /// projection rows `[z | beta logits]` (`proj`, rows of `heads * head_dim + heads` floats).
    pub(crate) fn rda_pack(
        n: usize,
        heads: usize,
        head_dim: usize,
        lower_bound: f32,
        inputs: RdaInputs<'b>,
        outputs: RdaPacked<'b>,
    ) -> Result<Self, EngError> {
        let width = bytes(&[heads, head_dim])?;
        let row = bytes(&[n, width, 4])?;
        Ok(Self::new(6, &[n, heads, head_dim], &[lower_bound])?
            .read(0, inputs.g1, row)
            .read(1, inputs.dt_bias, bytes(&[width, 4])?)
            .read(2, inputs.a, bytes(&[heads, 4])?)
            .read(3, inputs.beta, bytes(&[n, heads, 4])?)
            .read(4, inputs.delta, bytes(&[n, heads, 4])?)
            .read(5, inputs.g2, row)
            .write(6, outputs.qkv, bytes(&[n, 3, width, 4])?)
            .write(7, outputs.decay, row)
            .write(8, outputs.proj, bytes(&[n, width + heads, 4])?))
    }

    /// The absorbed query of every head: `[wk_b[h] . q_nope | q_rope]`.
    pub(crate) fn mla_q_absorb(
        shape: MlaShape,
        qb: DeviceRange<'b>,
        wk_b: DeviceRange<'b>,
        qeff: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        Self::mla_q_absorb_op(7, shape, qb, wk_b, qeff)
    }

    /// Batched [`Self::mla_q_absorb`] on tf32 tensor cores with f32 accumulation. Older
    /// architectures fall back to the scalar path.
    pub(crate) fn mla_q_absorb_chunk(
        shape: MlaShape,
        qb: DeviceRange<'b>,
        wk_b: DeviceRange<'b>,
        qeff: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        Self::mla_q_absorb_op(21, shape, qb, wk_b, qeff)
    }

    fn mla_q_absorb_op(
        op: i32,
        shape: MlaShape,
        qb: DeviceRange<'b>,
        wk_b: DeviceRange<'b>,
        qeff: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        let MlaShape {
            n,
            heads,
            nope,
            rope,
            rank,
        } = shape;
        Ok(Self::new(op, &[n, heads, nope, rope, rank], &[])?
            .read(0, qb, bytes(&[n, heads, nope + rope, 4])?)
            .read(1, wk_b, bytes(&[heads, rank, nope, 4])?)
            .write(2, qeff, bytes(&[n, heads, rank + rope, 4])?))
    }

    /// Normalizes the latent of `n` rows and appends latent plus rope part to the f16 cache at
    /// positions `pos0..pos0 + n`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mla_kv_prep(
        n: usize,
        rank: usize,
        rope: usize,
        pos0: usize,
        cells: usize,
        eps: f32,
        kv: DeviceRange<'b>,
        norm_w: DeviceRange<'b>,
        cache: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        Ok(Self::new(8, &[n, rank, rope, pos0, cells], &[eps])?
            .read(0, kv, bytes(&[n, rank + rope, 4])?)
            .read(1, norm_w, bytes(&[rank, 4])?)
            .write(2, cache, bytes(&[cells, rank + rope, 2])?))
    }

    /// Normalizes the latent of one row. Appends latent plus rope part to the f16 cache at the
    /// position stored in the device `pos` word. Supports graph-captured decode steps.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mla_kv_prep_step(
        rank: usize,
        rope: usize,
        cells: usize,
        eps: f32,
        kv: DeviceRange<'b>,
        norm_w: DeviceRange<'b>,
        cache: DeviceRange<'b>,
        pos: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        if cells == 0 {
            return Err(EngError::BadRequest(
                "mla_kv_prep_step: cells must be positive".into(),
            ));
        }
        Ok(Self::new(19, &[rank, rope, cells], &[eps])?
            .read(0, kv, bytes(&[rank + rope, 4])?)
            .read(1, norm_w, bytes(&[rank, 4])?)
            .write(2, cache, bytes(&[cells, rank + rope, 2])?)
            .read(3, pos, 4))
    }

    /// Single-row shared-KV partial softmax attention across up to 64 heads per block on tensor
    /// cores. Devices without enough shared-memory budget fall back to the scalar row kernel. A
    /// given `pos_word` supplies the current position (for graph-captured decode steps). Otherwise
    /// the kernel reads `pos`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mla_attn_decode(
        shape: MlaShape,
        splits: usize,
        pos: usize,
        cells: usize,
        scale: f32,
        qeff: DeviceRange<'b>,
        cache: DeviceRange<'b>,
        part: DeviceRange<'b>,
        pos_word: Option<DeviceRange<'b>>,
    ) -> Result<Self, EngError> {
        let MlaShape {
            n,
            heads,
            rank,
            rope,
            ..
        } = shape;
        if n != 1
            || !(MLA_GROUP..=256).contains(&heads)
            || !heads.is_multiple_of(MLA_GROUP)
            || !(1..=128).contains(&splits)
            || cells == 0
            || (pos_word.is_none() && pos >= cells)
        {
            return Err(EngError::BadRequest(format!(
                "mla_attn_decode: invalid shape n={n}, heads={heads}, splits={splits}, pos={pos}, cells={cells}"
            )));
        }
        if !qeff.offset().is_multiple_of(8)
            || !cache.offset().is_multiple_of(16)
            || !part.offset().is_multiple_of(8)
        {
            return Err(EngError::BadRequest(
                "mla_attn_decode: qeff/part require 8-byte alignment and cache requires 16-byte"
                    .into(),
            ));
        }
        let part_bytes = bytes(&[heads / MLA_GROUP, splits, MLA_GROUP, rank + 4, 4])?;
        let mut op = Self::new(18, &[heads, rank, rope, splits, pos, cells], &[scale])?
            .read(0, qeff, bytes(&[heads, rank + rope, 4])?)
            .read(1, cache, bytes(&[cells, rank + rope, 2])?)
            .write(2, part, part_bytes);
        if let Some(pos_word) = pos_word {
            op = op.read(3, pos_word, 4);
        }
        Ok(op)
    }

    /// Partial softmax attention of `n` query rows over the cache, one partial per
    /// `(token, head group, split)`. `splits * keys_per_split` must cover `pos0 + n` keys.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mla_attn(
        shape: MlaShape,
        pos0: usize,
        splits: usize,
        keys_per_split: usize,
        scale: f32,
        qeff: DeviceRange<'b>,
        cache: DeviceRange<'b>,
        part: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        Self::mla_score(
            9,
            shape,
            (pos0, splits, keys_per_split),
            scale,
            [qeff, cache, part],
        )
    }

    /// The same partials for a chunk of rows, scored on tensor cores in query tiles of 8 rows. The
    /// queries and the probabilities of a key tile round to f16. Thus the bits differ from
    /// [`Self::mla_attn`]. A device without the kernel runs that one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mla_attn_chunk(
        shape: MlaShape,
        pos0: usize,
        splits: usize,
        keys_per_split: usize,
        scale: f32,
        qeff: DeviceRange<'b>,
        cache: DeviceRange<'b>,
        part: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        Self::mla_score(
            16,
            shape,
            (pos0, splits, keys_per_split),
            scale,
            [qeff, cache, part],
        )
    }

    /// The slots of both score operations: the queries, the cache and the partials.
    fn mla_score(
        op: i32,
        shape: MlaShape,
        (pos0, splits, keys_per_split): (usize, usize, usize),
        scale: f32,
        [qeff, cache, part]: [DeviceRange<'b>; 3],
    ) -> Result<Self, EngError> {
        let MlaShape {
            n,
            heads,
            rank,
            rope,
            ..
        } = shape;
        let part_bytes = bytes(&[n, heads / MLA_GROUP, splits, MLA_GROUP, rank + 4, 4])?;
        Ok(Self::new(
            op,
            &[n, heads, rank, rope, pos0, splits, keys_per_split],
            &[scale],
        )?
        .read(0, qeff, bytes(&[n, heads, rank + rope, 4])?)
        .read(1, cache, bytes(&[pos0 + n, rank + rope, 2])?)
        .write(2, part, part_bytes))
    }

    /// Combines the split partials into the attention mix of every head.
    pub(crate) fn mla_reduce(
        n: usize,
        heads: usize,
        rank: usize,
        splits: usize,
        part: DeviceRange<'b>,
        mix: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        let part_bytes = bytes(&[n, heads / MLA_GROUP, splits, MLA_GROUP, rank + 4, 4])?;
        Ok(Self::new(10, &[n, heads, rank, splits], &[])?
            .read(0, part, part_bytes)
            .write(1, mix, bytes(&[n, heads, rank, 4])?))
    }

    /// `out[t][h] = wv_b[h] . mix[t][h]`.
    pub(crate) fn mla_project(
        n: usize,
        heads: usize,
        rank: usize,
        v: usize,
        mix: DeviceRange<'b>,
        wv_b: DeviceRange<'b>,
        out: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        Self::mla_project_op(11, n, heads, rank, v, mix, wv_b, out)
    }

    /// Batched [`Self::mla_project`] on tf32 tensor cores with f32 accumulation. Older
    /// architectures fall back to the scalar path.
    pub(crate) fn mla_project_chunk(
        n: usize,
        heads: usize,
        rank: usize,
        v: usize,
        mix: DeviceRange<'b>,
        wv_b: DeviceRange<'b>,
        out: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        Self::mla_project_op(22, n, heads, rank, v, mix, wv_b, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn mla_project_op(
        op: i32,
        n: usize,
        heads: usize,
        rank: usize,
        v: usize,
        mix: DeviceRange<'b>,
        wv_b: DeviceRange<'b>,
        out: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        Ok(Self::new(op, &[n, heads, rank, v], &[])?
            .read(0, mix, bytes(&[n, heads, rank, 4])?)
            .read(1, wv_b, bytes(&[heads, v, rank, 4])?)
            .write(2, out, bytes(&[n, heads, v, 4])?))
    }

    /// Expands `k_len` cached latent rows from `k_base` into per-head f16 keys or values. With
    /// `transpose_w = true`, `w` has shape `[heads][rank][d_out]` for keys. With
    /// `transpose_w = false`, `w` has shape `[heads][d_out][rank]` for values.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mla_kv_expand(
        k_len: usize,
        heads: usize,
        rank: usize,
        rope: usize,
        d_out: usize,
        k_base: usize,
        transpose_w: bool,
        cache: DeviceRange<'b>,
        w: DeviceRange<'b>,
        out: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        Self::mla_kv_expand_mode(
            k_len,
            heads,
            rank,
            rope,
            d_out,
            k_base,
            transpose_w,
            mla_unabsorbed_fast_enabled(),
            cache,
            w,
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mla_kv_expand_mode(
        k_len: usize,
        heads: usize,
        rank: usize,
        rope: usize,
        d_out: usize,
        k_base: usize,
        transpose_w: bool,
        fast_mode: bool,
        cache: DeviceRange<'b>,
        w: DeviceRange<'b>,
        out: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        Ok(Self::new(
            23,
            &[
                k_len,
                heads,
                rank,
                rope,
                d_out,
                k_base,
                usize::from(transpose_w),
                usize::from(fast_mode),
            ],
            &[],
        )?
        .read(0, cache, bytes(&[k_base + k_len, rank + rope, 2])?)
        .read(1, w, bytes(&[heads, rank, d_out, 4])?)
        .write(2, out, bytes(&[heads, k_len, d_out, 2])?))
    }

    /// One key-tile pass of tiled unabsorbed latent attention over `[k_base .. k_base + k_len)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mla_attn_unabsorbed(
        shape: MlaShape,
        v_dim: usize,
        (pos0, k_base, k_len): (usize, usize, usize),
        scale: f32,
        [qb, k_nope, cache, v]: [DeviceRange<'b>; 4],
        out: DeviceRange<'b>,
        ml: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        Self::mla_attn_unabsorbed_mode(
            shape,
            v_dim,
            (pos0, k_base, k_len),
            scale,
            mla_unabsorbed_fast_enabled(),
            [qb, k_nope, cache, v],
            out,
            ml,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mla_attn_unabsorbed_mode(
        shape: MlaShape,
        v_dim: usize,
        (pos0, k_base, k_len): (usize, usize, usize),
        scale: f32,
        fast_mode: bool,
        [qb, k_nope, cache, v]: [DeviceRange<'b>; 4],
        out: DeviceRange<'b>,
        ml: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        let MlaShape {
            n,
            heads,
            nope,
            rope,
            rank,
        } = shape;
        Ok(Self::new(
            24,
            &[
                n,
                heads,
                nope,
                rope,
                rank,
                v_dim,
                pos0,
                k_base,
                k_len,
                usize::from(fast_mode),
            ],
            &[scale],
        )?
        .read(0, qb, bytes(&[n, heads, nope + rope, 4])?)
        .read(1, k_nope, bytes(&[heads, k_len, nope, 2])?)
        .read(2, cache, bytes(&[k_base + k_len, rank + rope, 2])?)
        .read(3, v, bytes(&[heads, k_len, v_dim, 2])?)
        .write(4, out, bytes(&[n, heads, v_dim, 4])?)
        .write(5, ml, bytes(&[n, heads, 2, 4])?))
    }

    /// Batched projection `y[n][rows] = x[n][cols] * w[rows][cols]^T` of f32 rows through an
    /// f16 matrix on f16 tensor cores. It accumulates in f32 and uses a scalar fallback on
    /// older architectures.
    pub(crate) fn f16_gemm(
        n: usize,
        rows: usize,
        cols: usize,
        x: DeviceRange<'b>,
        w: DeviceRange<'b>,
        y: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        if !(1..=65536).contains(&n)
            || !(1..=1_048_576).contains(&rows)
            || !(1..=65536).contains(&cols)
        {
            return Err(EngError::BadRequest(format!(
                "f16_gemm: invalid shape n={n}, rows={rows}, cols={cols}"
            )));
        }
        Ok(Self::new(20, &[n, rows, cols], &[])?
            .read(0, x, bytes(&[n, cols, 4])?)
            .read(1, w, bytes(&[rows, cols, 2])?)
            .write(2, y, bytes(&[n, rows, 4])?))
    }

    /// The SiTU activation of gate and up rows, written as q8_1 rows, f32 rows, or both.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn situ_quant(
        rows: usize,
        w: usize,
        ld_gate: usize,
        ld_up: usize,
        (beta, linear_beta): (f32, f32),
        gate: DeviceRange<'b>,
        up: DeviceRange<'b>,
        outs: RowOutputs<'b>,
    ) -> Result<Self, EngError> {
        let span = |ld: usize| -> Result<usize, EngError> {
            Ok(bytes(&[rows.saturating_sub(1), ld, 4])?.saturating_add(w * 4))
        };
        let op = Self::new(12, &[rows, w, ld_gate, ld_up], &[beta, linear_beta])?
            .read(0, gate, span(ld_gate)?)
            .read(1, up, span(ld_up)?);
        outs.attach(op, rows, w)
    }

    /// `x * sigmoid(gate)` (or `x` alone), written as q8_1 rows, f32 rows, or both.
    pub(crate) fn gated_quant(
        rows: usize,
        w: usize,
        x: DeviceRange<'b>,
        gate: Option<DeviceRange<'b>>,
        outs: RowOutputs<'b>,
    ) -> Result<Self, EngError> {
        let mut op = Self::new(13, &[rows, w], &[])?.read(0, x, bytes(&[rows, w, 4])?);
        if let Some(gate) = gate {
            op = op.read(1, gate, bytes(&[rows, w, 4])?);
        }
        outs.attach(op, rows, w)
    }

    /// Fills `count` f32 values. No step uses it now. The device tests of the operations do.
    #[cfg(test)]
    pub(crate) fn fill(count: usize, value: f32, out: DeviceRange<'b>) -> Result<Self, EngError> {
        Ok(Self::new(15, &[count], &[value])?.write(0, out, bytes(&[count, 4])?))
    }

    /// Static wide-residual stream collapse (`out[d] = sum_s read_w[s] * streams[s * dim + d]`). A
    /// `Some` value for `norm_w` adds exact `f64` RMSNorm afterward.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "single-row wrapper kept for tests and legacy callers"
        )
    )]
    pub(crate) fn hc_static_read(
        hyper: usize,
        dim: usize,
        eps: f32,
        streams: DeviceRange<'b>,
        read_w: DeviceRange<'b>,
        norm_w: Option<DeviceRange<'b>>,
        out: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        Self::hc_static_read_rows(1, hyper, dim, eps, streams, read_w, norm_w, out)
    }

    /// Batched [`Self::hc_static_read`] across `rows` rows in one `grid = rows` launch.
    #[allow(clippy::too_many_arguments, reason = "mirrors HC_STATIC_READ slots")]
    pub(crate) fn hc_static_read_rows(
        rows: usize,
        hyper: usize,
        dim: usize,
        eps: f32,
        streams: DeviceRange<'b>,
        read_w: DeviceRange<'b>,
        norm_w: Option<DeviceRange<'b>>,
        out: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        if !(1..=65535).contains(&rows)
            || !(1..=16).contains(&hyper)
            || !(1..=65536).contains(&dim)
            || !eps.is_finite()
            || eps <= 0.0
        {
            return Err(EngError::BadRequest(
                "hc_static_read parameter out of bounds".into(),
            ));
        }
        let mut op = Self::new(25, &[hyper, dim, rows], &[eps])?
            .read(0, streams, bytes(&[rows, hyper, dim, 4])?)
            .read(1, read_w, bytes(&[hyper, 4])?)
            .write(3, out, bytes(&[rows, dim, 4])?);
        if let Some(norm_w) = norm_w {
            op = op.read(2, norm_w, bytes(&[dim, 4])?);
        }
        Ok(op)
    }

    /// Tanh-clamped squared ReLU (`clamp <= 0.0` runs unclamped `relu2`). Propagates NaN
    /// (`v > 0.0 || isnan(v)`), unlike `expert_activation::relu_squared_kernel` which suppresses NaN.
    pub(crate) fn clamped_relu2(
        count: usize,
        clamp: f32,
        x: DeviceRange<'b>,
        out: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        if !(1..=(1 << 30)).contains(&count) || !clamp.is_finite() {
            return Err(EngError::BadRequest(
                "clamped_relu2 parameter out of bounds".into(),
            ));
        }
        Ok(Self::new(26, &[count], &[clamp])?
            .read(0, x, bytes(&[count, 4])?)
            .write(1, out, bytes(&[count, 4])?))
    }

    /// Exact `f64` mean/variance LayerNorm.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "single-row wrapper kept for tests and legacy callers"
        )
    )]
    pub(crate) fn layer_norm(
        dim: usize,
        eps: f32,
        x: DeviceRange<'b>,
        w: DeviceRange<'b>,
        b: DeviceRange<'b>,
        out: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        Self::layer_norm_rows(1, dim, eps, x, w, b, out)
    }

    /// Batched [`Self::layer_norm`] across `rows` rows in one `grid = rows` launch.
    pub(crate) fn layer_norm_rows(
        rows: usize,
        dim: usize,
        eps: f32,
        x: DeviceRange<'b>,
        w: DeviceRange<'b>,
        b: DeviceRange<'b>,
        out: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        if !(1..=65535).contains(&rows)
            || !(1..=65536).contains(&dim)
            || !eps.is_finite()
            || eps <= 0.0
        {
            return Err(EngError::BadRequest(
                "layer_norm parameter out of bounds".into(),
            ));
        }
        Ok(Self::new(27, &[dim, rows], &[eps])?
            .read(0, x, bytes(&[rows, dim, 4])?)
            .read(1, w, bytes(&[dim, 4])?)
            .read(2, b, bytes(&[dim, 4])?)
            .write(3, out, bytes(&[rows, dim, 4])?))
    }

    /// Fused single-token Gated DeltaProduct step (conv1d ring + SiLU + Householder delta rule +
    /// output gate + per-head RMSNorm).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gdp_step(
        (qk_heads, d, v_heads, dv): (usize, usize, usize, usize),
        (conv_kernel, householders): (usize, usize),
        (eps, decay_min): (f32, Option<f32>),
        (raw, alpha, beta_logits, gate): (
            DeviceRange<'b>,
            DeviceRange<'b>,
            DeviceRange<'b>,
            DeviceRange<'b>,
        ),
        (conv_w, a_w, dt_bias, norm_w): (
            DeviceRange<'b>,
            DeviceRange<'b>,
            DeviceRange<'b>,
            DeviceRange<'b>,
        ),
        (conv_state, rec_state, out, mixed): (
            DeviceRange<'b>,
            DeviceRange<'b>,
            DeviceRange<'b>,
            DeviceRange<'b>,
        ),
    ) -> Result<Self, EngError> {
        let q_dim = bytes(&[qk_heads, d])?;
        let inner = bytes(&[v_heads, dv])?;
        let k_dim = bytes(&[q_dim, householders])?;
        let v_dim = bytes(&[inner, householders])?;
        let conv_dim = q_dim
            .checked_add(k_dim)
            .and_then(|v| v.checked_add(v_dim))
            .ok_or_else(|| EngError::BadRequest("GDP conv_dim overflow".into()))?;
        let (has_min, min_val) = match decay_min {
            Some(v) => (1usize, v),
            None => (0usize, 0.0),
        };
        if !(1..=128).contains(&qk_heads)
            || v_heads != qk_heads
            || !(1..=256).contains(&d)
            || !(1..=256).contains(&dv)
            || conv_kernel != 4
            || !(1..=8).contains(&householders)
            || !eps.is_finite()
            || eps <= 0.0
            || (has_min == 1 && !min_val.is_finite())
        {
            return Err(EngError::BadRequest(
                "GDP parameter out of bounds or non-finite".into(),
            ));
        }
        Ok(Self::new(
            28,
            &[qk_heads, d, v_heads, dv, conv_kernel, householders, has_min],
            &[eps, min_val],
        )?
        .read(0, raw, bytes(&[conv_dim, 4])?)
        .read(1, alpha, bytes(&[qk_heads, 4])?)
        .read(2, beta_logits, bytes(&[qk_heads, householders, 4])?)
        .read(3, gate, bytes(&[inner, 4])?)
        .read(4, conv_w, bytes(&[conv_dim, conv_kernel, 4])?)
        .read(5, a_w, bytes(&[v_heads, 4])?)
        .read(6, dt_bias, bytes(&[v_heads, 4])?)
        .read(7, norm_w, bytes(&[inner, 4])?)
        .write(8, conv_state, bytes(&[conv_dim, 3, 4])?)
        .write(9, rec_state, bytes(&[inner, d, 4])?)
        .write(10, out, bytes(&[inner, 4])?)
        .write(11, mixed, bytes(&[conv_dim, 4])?))
    }

    /// Appends one token's KV and indexer key. Writes signed scores for `pos + 1 > dsa_topk`.
    pub(crate) fn dsa_append_score(
        (pos, max_ctx): (usize, usize),
        (kv_heads, hd): (usize, usize),
        (dsa_heads, dsa_hd, dsa_topk): (usize, usize, usize),
        weight_scale: f32,
        (k, v, q_idx, w_idx, k_idx): (
            DeviceRange<'b>,
            DeviceRange<'b>,
            DeviceRange<'b>,
            DeviceRange<'b>,
            DeviceRange<'b>,
        ),
        (k_cache, v_cache, idx_cache, scores): (
            DeviceRange<'b>,
            DeviceRange<'b>,
            DeviceRange<'b>,
            DeviceRange<'b>,
        ),
    ) -> Result<Self, EngError> {
        if max_ctx == 0
            || max_ctx > 1_048_576
            || pos >= max_ctx
            || kv_heads == 0
            || kv_heads > 256
            || hd == 0
            || hd > 512
            || dsa_heads == 0
            || dsa_heads > 64
            || dsa_hd == 0
            || dsa_hd > 512
            || dsa_topk == 0
            || dsa_topk > 4096
            || !weight_scale.is_finite()
        {
            return Err(EngError::BadRequest(
                "DSA append/score parameter out of bounds".into(),
            ));
        }
        let kv_w = bytes(&[kv_heads, hd])?;
        Ok(Self::new(
            29,
            &[pos, max_ctx, kv_heads, hd, dsa_heads, dsa_hd, dsa_topk],
            &[weight_scale],
        )?
        .read(0, k, bytes(&[kv_w, 4])?)
        .read(1, v, bytes(&[kv_w, 4])?)
        .read(2, q_idx, bytes(&[dsa_heads, dsa_hd, 4])?)
        .read(3, w_idx, bytes(&[dsa_heads, 4])?)
        .read(4, k_idx, bytes(&[dsa_hd, 4])?)
        .write(5, k_cache, bytes(&[max_ctx, kv_w, 4])?)
        .write(6, v_cache, bytes(&[max_ctx, kv_w, 4])?)
        .write(7, idx_cache, bytes(&[max_ctx, dsa_hd, 4])?)
        .write(8, scores, bytes(&[max_ctx, 4])?))
    }

    /// Single-token GQA softmax attention over dense `0..=pos` or pre-selected `selected[0..dsa_topk]`.
    pub(crate) fn dsa_gqa(
        (pos, max_ctx): (usize, usize),
        (heads, kv_heads, hd, dsa_topk): (usize, usize, usize, usize),
        attn_scale: f32,
        (q, k_cache, v_cache, selected): (
            DeviceRange<'b>,
            DeviceRange<'b>,
            DeviceRange<'b>,
            DeviceRange<'b>,
        ),
        out: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        if max_ctx == 0
            || max_ctx > 1_048_576
            || pos >= max_ctx
            || heads == 0
            || heads > 256
            || kv_heads == 0
            || kv_heads > 256
            || !heads.is_multiple_of(kv_heads)
            || hd == 0
            || hd > 512
            || dsa_topk == 0
            || dsa_topk > 4096
            || !attn_scale.is_finite()
        {
            return Err(EngError::BadRequest(
                "DSA GQA parameter out of bounds".into(),
            ));
        }
        let q_w = bytes(&[heads, hd])?;
        let kv_w = bytes(&[kv_heads, hd])?;
        Ok(Self::new(
            34,
            &[pos, max_ctx, heads, kv_heads, hd, dsa_topk],
            &[attn_scale],
        )?
        .read(0, q, bytes(&[q_w, 4])?)
        .read(1, k_cache, bytes(&[max_ctx, kv_w, 4])?)
        .read(2, v_cache, bytes(&[max_ctx, kv_w, 4])?)
        .read(3, selected, bytes(&[dsa_topk, 4])?)
        .write(4, out, bytes(&[q_w, 4])?))
    }

    /// Single-token flat sigmoid-bias radix top-k router. It matches `f32` radix key with
    /// `NaN -> +inf`, lower-id tiebreak, and raw unbiased mass division. It is distinct from
    /// Nemotron 3.5's grouped routing and Flash-Next's multi-warp `router.cu` path.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "single-row wrapper kept for tests and legacy callers"
        )
    )]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sigmoid_bias_route(
        experts: usize,
        top_k: usize,
        bias_on_logits: bool,
        routed_scale: f32,
        logits: DeviceRange<'b>,
        bias: DeviceRange<'b>,
        out_ids: DeviceRange<'b>,
        out_weights: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        Self::sigmoid_bias_route_rows(
            1,
            experts,
            top_k,
            bias_on_logits,
            routed_scale,
            logits,
            bias,
            out_ids,
            out_weights,
        )
    }

    /// Batched [`Self::sigmoid_bias_route`] across `rows` rows in one parallel `<<<rows, 128>>>` launch.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors SIGMOID_BIAS_ROUTE slots"
    )]
    pub(crate) fn sigmoid_bias_route_rows(
        rows: usize,
        experts: usize,
        top_k: usize,
        bias_on_logits: bool,
        routed_scale: f32,
        logits: DeviceRange<'b>,
        bias: DeviceRange<'b>,
        out_ids: DeviceRange<'b>,
        out_weights: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        if !(1..=65535).contains(&rows)
            || !(1..=2048).contains(&experts)
            || !(1..=64).contains(&top_k)
            || top_k > experts
            || !routed_scale.is_finite()
        {
            return Err(EngError::BadRequest(
                "sigmoid_bias_route parameter out of bounds".into(),
            ));
        }
        Ok(Self::new(
            30,
            &[experts, top_k, usize::from(bias_on_logits), rows],
            &[routed_scale],
        )?
        .read(0, logits, bytes(&[rows, experts, 4])?)
        .read(1, bias, bytes(&[experts, 4])?)
        .write(2, out_ids, bytes(&[rows, top_k, 4])?)
        .write(3, out_weights, bytes(&[rows, top_k, 4])?))
    }

    /// Weighted reduction `out[d] = sum_r weights[r] * rows[r * dim + d]`.
    pub(crate) fn weighted_sum_rows(
        count: usize,
        dim: usize,
        rows: DeviceRange<'b>,
        weights: DeviceRange<'b>,
        out: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        if !(1..=64).contains(&count) || !(1..=65536).contains(&dim) {
            return Err(EngError::BadRequest(
                "weighted_sum_rows parameter out of bounds".into(),
            ));
        }
        Ok(Self::new(31, &[count, dim], &[])?
            .read(0, rows, bytes(&[count, dim, 4])?)
            .read(1, weights, bytes(&[count, 4])?)
            .write(2, out, bytes(&[dim, 4])?))
    }

    /// Elementwise vector addition `out[i] = a[i] + b[i]`.
    pub(crate) fn vec_add(
        count: usize,
        a: DeviceRange<'b>,
        b: DeviceRange<'b>,
        out: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        if !(1..=(1 << 30)).contains(&count) {
            return Err(EngError::BadRequest(
                "vec_add parameter out of bounds".into(),
            ));
        }
        Ok(Self::new(32, &[count], &[])?
            .read(0, a, bytes(&[count, 4])?)
            .read(1, b, bytes(&[count, 4])?)
            .write(2, out, bytes(&[count, 4])?))
    }

    /// Adds a scaled `[dim]` bias vector in place to every row of `[rows, dim]`.
    pub(crate) fn rows_add_scaled_bias(
        rows: usize,
        dim: usize,
        scale: f32,
        x: DeviceRange<'b>,
        bias: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        validate_rows_add_scaled_bias_raw(int(rows)?, int(dim)?, scale)?;
        Ok(Self::new(35, &[rows, dim], &[scale])?
            .write(0, x, bytes(&[rows, dim, 4])?)
            .read(1, bias, bytes(&[dim, 4])?))
    }

    /// Exact `f64` RMSNorm (`out[d] = x[d] * w[d] / sqrt(mean(x^2) + eps)`).
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "single-row wrapper kept for tests and legacy callers"
        )
    )]
    pub(crate) fn rms_plain(
        dim: usize,
        eps: f32,
        x: DeviceRange<'b>,
        w: DeviceRange<'b>,
        out: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        Self::rms_plain_rows(1, dim, eps, x, w, out)
    }

    /// Batched [`Self::rms_plain`] across `rows` rows in one `grid = rows` launch.
    pub(crate) fn rms_plain_rows(
        rows: usize,
        dim: usize,
        eps: f32,
        x: DeviceRange<'b>,
        w: DeviceRange<'b>,
        out: DeviceRange<'b>,
    ) -> Result<Self, EngError> {
        if !(1..=65535).contains(&rows)
            || !(1..=65536).contains(&dim)
            || !eps.is_finite()
            || eps <= 0.0
        {
            return Err(EngError::BadRequest(
                "rms_plain parameter out of bounds".into(),
            ));
        }
        Ok(Self::new(33, &[dim, rows], &[eps])?
            .read(0, x, bytes(&[rows, dim, 4])?)
            .read(1, w, bytes(&[dim, 4])?)
            .write(2, out, bytes(&[rows, dim, 4])?))
    }
}

/// The outputs of the activation rows: q8_1 rows for the quantized matvec, f32 rows for the
/// batched GEMM, or both. At least one is present.
pub(crate) struct RowOutputs<'b> {
    pub(crate) q8: Option<DeviceRange<'b>>,
    pub(crate) f32: Option<DeviceRange<'b>>,
}

impl<'b> RowOutputs<'b> {
    fn attach(self, mut op: BlockOp<'b>, rows: usize, w: usize) -> Result<BlockOp<'b>, EngError> {
        if self.q8.is_none() && self.f32.is_none() {
            return Err(EngError::BadRequest(
                "a block operation needs a q8_1 or an f32 output".into(),
            ));
        }
        if let Some(q8) = self.q8 {
            op = op.write(2, q8, q8_rows(w, rows)?);
        }
        if let Some(y) = self.f32 {
            op = op.write(3, y, bytes(&[rows, w, 4])?);
        }
        Ok(op)
    }
}

/// Query heads per attention block of the latent attention.
pub(crate) const MLA_GROUP: usize = 8;

/// The geometry of the absorbed latent attention: `n` token rows, `heads` query heads,
/// per-head `nope` and `rope` widths of the query, and the latent `rank`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MlaShape {
    pub(crate) n: usize,
    pub(crate) heads: usize,
    pub(crate) nope: usize,
    pub(crate) rope: usize,
    pub(crate) rank: usize,
}

/// The ranges `rda_pack` writes for the shared delta scan. That pack step reads `qkv` too.
pub(crate) struct RdaPacked<'b> {
    pub(crate) qkv: DeviceRange<'b>,
    pub(crate) decay: DeviceRange<'b>,
    pub(crate) proj: DeviceRange<'b>,
}

/// The ranges `rda_pack` only reads.
pub(crate) struct RdaInputs<'b> {
    pub(crate) g1: DeviceRange<'b>,
    pub(crate) dt_bias: DeviceRange<'b>,
    pub(crate) a: DeviceRange<'b>,
    pub(crate) beta: DeviceRange<'b>,
    pub(crate) delta: DeviceRange<'b>,
    pub(crate) g2: DeviceRange<'b>,
}

impl CudaContext {
    fn validate_block_op<'b>(&self, call: &BlockOp<'b>) -> Result<BlockOpsRaw<'b>, EngError> {
        if call.op == 1 {
            validate_hc_read_raw(
                call.ints[0],
                call.ints[1],
                call.ints[2],
                call.floats[0],
                call.floats[1],
            )?;
        } else if call.op == 35 {
            validate_rows_add_scaled_bias_raw(call.ints[0], call.ints[1], call.floats[0])?;
        }
        let mut slots: [Option<SlotRaw<'_>>; PTRS] = std::array::from_fn(|_| None);
        for (index, range, need, written) in &call.slots {
            if slots[*index].is_some() {
                return Err(EngError::BadRequest(format!(
                    "the block operation fills slot {} twice",
                    SLOT_NAMES[*index]
                )));
            }
            let align = if call.op == 1 && *index == 0 { 8 } else { 4 };
            require_fit(SLOT_NAMES[*index], range, *need, align)?;
            slots[*index] = Some(SlotRaw {
                range: self.raw_range(range)?,
                need: *need,
                written: *written,
            });
        }
        for (index, range, need, written) in &call.slots {
            if !written {
                continue;
            }
            let mine = Claim::of(SLOT_NAMES[*index], range, *need);
            for (other_index, other, other_need, _) in &call.slots {
                if other_index != index {
                    require_apart(
                        &mine,
                        &Claim::of(SLOT_NAMES[*other_index], other, *other_need),
                    )?;
                }
            }
        }
        Ok(BlockOpsRaw {
            op: call.op,
            ints: call.ints,
            floats: call.floats,
            slots,
        })
    }

    pub(crate) fn block_op(
        &self,
        stream: &DeviceStream,
        call: BlockOp<'_>,
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let raw = self.validate_block_op(&call)?;
        self.launch_on(stream, |stream_raw| block_ops_launch(stream_raw, &raw))
    }

    /// Collapses `rows` multi-stream residual rows (`[rows, streams, hidden]` f32) into contiguous
    /// `[rows, hidden]` f32 rows in `out` via per-row stream mean.
    pub(crate) fn hc_mean_rows(
        &self,
        stream: &DeviceStream,
        resid: &crate::kernels::cuda::DeviceBuffer,
        out: &crate::kernels::cuda::DeviceBuffer,
        rows: usize,
        streams: usize,
        hidden: usize,
    ) -> Result<(), EngError> {
        let (s_row, h_row) = (streams * hidden * 4, hidden * 4);
        for row in 0..rows {
            let src = resid.range(row * s_row, s_row)?;
            let dst = out.range(row * h_row, h_row)?;
            self.block_op(stream, BlockOp::hc_mean(0, hidden, src, dst)?)?;
        }
        Ok(())
    }

    /// Runs single-token DSA sparse GQA attention: `dsa_append_score` (op 29), signed 4-pass radix
    /// `qsa_select_signed` for `pos + 1 > dsa_topk`, and `dsa_gqa` (op 34). That selector replaces
    /// the retired serial `dsa_select_kernel`. All validation runs before any launch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dsa_attend(
        &self,
        stream: &DeviceStream,
        (pos, max_ctx): (usize, usize),
        (heads, kv_heads, hd): (usize, usize, usize),
        (dsa_heads, dsa_hd, dsa_topk): (usize, usize, usize),
        (attn_scale, weight_scale): (f32, f32),
        inputs: (
            DeviceRange<'_>,
            DeviceRange<'_>,
            DeviceRange<'_>,
            DeviceRange<'_>,
            DeviceRange<'_>,
            DeviceRange<'_>,
        ),
        state: (
            DeviceRange<'_>,
            DeviceRange<'_>,
            DeviceRange<'_>,
            DeviceRange<'_>,
            DeviceRange<'_>,
            DeviceRange<'_>,
        ),
    ) -> Result<(), EngError> {
        self.ensure_usable()?;
        let (q, k, v, q_idx, w_idx, k_idx) = inputs;
        let (k_cache, v_cache, idx_cache, scores, selected, out) = state;
        let append = BlockOp::dsa_append_score(
            (pos, max_ctx),
            (kv_heads, hd),
            (dsa_heads, dsa_hd, dsa_topk),
            weight_scale,
            (k, v, q_idx, w_idx, k_idx),
            (k_cache, v_cache, idx_cache, scores),
        )?;
        let gqa = BlockOp::dsa_gqa(
            (pos, max_ctx),
            (heads, kv_heads, hd, dsa_topk),
            attn_scale,
            (q, k_cache, v_cache, selected),
            out,
        )?;
        // Validate both BlockOps and all `selected` disjointness invariants before launching any
        // kernel, so a refused call cannot partially mutate caches or `scores`.
        let append_raw = self.validate_block_op(&append)?;
        let gqa_raw = self.validate_block_op(&gqa)?;
        if pos + 1 > dsa_topk {
            if dsa_topk > max_ctx {
                return Err(EngError::BadRequest("DSA top-k exceeds max_ctx".into()));
            }
            let sel = Claim::of("selected", &selected, dsa_topk * 4);
            for (index, other, other_need, _) in &append.slots {
                require_apart(&sel, &Claim::of(SLOT_NAMES[*index], other, *other_need))?;
            }
            for (index, other, other_need, _) in &gqa.slots {
                if *index != 3 {
                    require_apart(&sel, &Claim::of(SLOT_NAMES[*index], other, *other_need))?;
                }
            }
        }
        self.launch_on(stream, |stream_raw| {
            block_ops_launch(stream_raw, &append_raw)
        })?;
        if pos + 1 > dsa_topk {
            self.qsa_select_signed(
                stream,
                QsaSelectCall {
                    // `qsa_select_k<true>` only uses `m`, `ratio`, `cap_blocks`, `budget_blocks`,
                    // `pos0`, `scores`, and `blocks`; `heads = 1, dim = 32` satisfies `QsaDims::inside`
                    // without constraining DSA indexer head widths (e.g. `dsa_hd = 4` in unit tests
                    // or `dsa_heads * dsa_hd > QSA_MAX_QUERY_FLOATS`).
                    indexer: QsaIndexer {
                        heads: 1,
                        dim: 32,
                        rotary_dim: 2,
                        theta: 10000.0,
                        eps: 1e-6,
                        ratio: 1,
                        cap_blocks: max_ctx,
                    },
                    m: 1,
                    budget_blocks: dsa_topk,
                    position: QsaPosition::Host(pos),
                    scores,
                    blocks: selected,
                    status: None,
                },
            )?;
        }
        self.launch_on(stream, |stream_raw| block_ops_launch(stream_raw, &gqa_raw))
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod tests;
