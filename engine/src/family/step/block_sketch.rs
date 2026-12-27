//! Backend-agnostic Level-2 Quest-style `[n_kv_head][blocks][2][rank]` min/max block-summary
//! sketch geometry, exact IEEE-754 binary16 directed rounding, and host reference oracle.
//!
//! Each logical block of `block_tokens` positions stores one conservative `[lo, hi]` interval per
//! projected dimension `r` using directed rounding (`lo = round_down_f16`, `hi = round_up_f16`),
//! guaranteeing `f16_to_f32(lo[r]) <= z(t)[r] <= f16_to_f32(hi[r])` for every token `t` in the
//! block. For any projected query `qz`, the block upper bound
//! `sum_r max(qz[r] * lo[r], qz[r] * hi[r])` dominates `max_{t in block} (qz . z(t))` without
//! single-token needle dilution, while cutting sketch memory and scan traffic by
//! `block_tokens / 2` (64x at `block_tokens = 128`).

use crate::EngError;

pub(crate) const MAX_N_KV_HEAD: usize = 64;
pub(crate) const MAX_GROUP: usize = 16;
pub(crate) const MAX_PROJECTION: usize = 4096;
pub(crate) const MIN_HEAD_DIM: usize = 32;
pub(crate) const MAX_HEAD_DIM: usize = 1024;
pub(crate) const MIN_RANK: usize = 2;
pub(crate) const MAX_RANK: usize = 1024;

/// IEEE-754 binary16 `+inf`, `-inf`, and canonical quiet `NaN` bit patterns.
pub(crate) const F16_POS_INF: u16 = 0x7c00;
pub(crate) const F16_NEG_INF: u16 = 0xfc00;
pub(crate) const F16_QNAN: u16 = 0x7e00;
const F16_MAX_FINITE: f32 = 65_504.0;

/// Geometry for a Level-2 min/max block-summary sketch plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockSketchGeometry {
    pub(crate) n_q_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) layers: usize,
    pub(crate) capacity: usize,
    pub(crate) rank: usize,
    pub(crate) block_tokens: usize,
}

fn rule(detail: String) -> EngError {
    EngError::BadRequest(format!("block_sketch: {detail}"))
}

impl BlockSketchGeometry {
    pub(crate) fn group(&self) -> usize {
        self.n_q_head.checked_div(self.n_kv_head).unwrap_or(0)
    }

    pub(crate) fn blocks(&self) -> usize {
        if self.block_tokens == 0 {
            0
        } else {
            self.capacity.div_ceil(self.block_tokens)
        }
    }

    pub(crate) fn check(&self) -> Result<(), EngError> {
        let g = self.group();
        if self.n_kv_head < 1 || self.n_kv_head > MAX_N_KV_HEAD {
            return Err(rule(format!(
                "n_kv_head {} out of 1..={MAX_N_KV_HEAD}",
                self.n_kv_head
            )));
        }
        if g == 0 || g > MAX_GROUP || g * self.n_kv_head != self.n_q_head {
            return Err(rule(format!(
                "n_q_head {} over n_kv_head {} is not a group of 1..={MAX_GROUP}",
                self.n_q_head, self.n_kv_head
            )));
        }
        if !self.head_dim.is_multiple_of(MIN_HEAD_DIM)
            || !(MIN_HEAD_DIM..=MAX_HEAD_DIM).contains(&self.head_dim)
        {
            return Err(rule(format!(
                "head_dim {} must be a multiple of {MIN_HEAD_DIM} in {MIN_HEAD_DIM}..={MAX_HEAD_DIM}",
                self.head_dim
            )));
        }
        if self.layers < 1 || self.capacity < 1 {
            return Err(rule("layers and capacity must be nonzero".into()));
        }
        if self.block_tokens < 1 || self.block_tokens > self.capacity {
            return Err(rule(format!(
                "block_tokens {} must lie in 1..={}",
                self.block_tokens, self.capacity
            )));
        }
        if self.rank < MIN_RANK
            || self.rank > MAX_RANK
            || self.rank > self.head_dim
            || !self.rank.is_multiple_of(2)
        {
            return Err(rule(format!(
                "rank {} must be even in {MIN_RANK}..=min(head_dim={}, {MAX_RANK})",
                self.rank, self.head_dim
            )));
        }
        if g * self.rank > MAX_PROJECTION {
            return Err(rule(format!(
                "group {g} * rank {} exceeds {MAX_PROJECTION}",
                self.rank
            )));
        }
        Ok(())
    }

    /// Persistent device bytes for `[layers][n_kv_head][blocks][2][rank]` fp16 bounds.
    pub(crate) fn bounds_bytes(&self) -> Result<u64, EngError> {
        let elems = (self.layers as u64)
            .checked_mul(self.n_kv_head as u64)
            .and_then(|v| v.checked_mul(self.blocks() as u64))
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_mul(self.rank as u64))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| rule("bounds byte size overflow".into()))?;
        Ok(elems)
    }

    /// Per-layer scratch device bytes for `[n_kv_head][blocks]` f32 block scores.
    pub(crate) fn block_scores_bytes(&self) -> Result<u64, EngError> {
        (self.n_kv_head as u64)
            .checked_mul(self.blocks() as u64)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| rule("block_scores byte size overflow".into()))
    }

    /// Equivalent per-token `[layers][n_kv_head][capacity][rank]` fp16 sketch bytes for comparison.
    pub(crate) fn per_token_sketch_bytes(&self) -> Result<u64, EngError> {
        (self.layers as u64)
            .checked_mul(self.n_kv_head as u64)
            .and_then(|v| v.checked_mul(self.capacity as u64))
            .and_then(|v| v.checked_mul(self.rank as u64))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| rule("per_token_sketch byte size overflow".into()))
    }

    /// For a block-aligned `capacity`, the exact byte compression factor of block bounds relative
    /// to per-token sketches (`block_tokens / 2`).
    pub(crate) fn compression_ratio(&self) -> f64 {
        let b = self.bounds_bytes().unwrap_or(0);
        if b == 0 {
            0.0
        } else {
            self.per_token_sketch_bytes().unwrap_or(0) as f64 / b as f64
        }
    }
}

/// Converts IEEE-754 binary16 bits to exact `f32`.
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x03ff;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = u32::from(frac);
        let mut shift = 0u32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            shift += 1;
        }
        let e = (127 - 15 - shift + 1) << 23;
        let m = (f & 0x03ff) << 13;
        f32::from_bits(sign | e | m)
    } else if exp == 0x1f {
        if frac == 0 {
            f32::from_bits(sign | 0x7f80_0000)
        } else {
            f32::from_bits(sign | 0x7fc0_0000 | (u32::from(frac) << 13))
        }
    } else {
        let e = (u32::from(exp) + 127 - 15) << 23;
        let m = u32::from(frac) << 13;
        f32::from_bits(sign | e | m)
    }
}

/// Round-to-nearest-even `f32 -> f16` bits (canonical `0x7e00` for NaN).
pub(crate) fn f32_to_f16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return if frac == 0 {
            sign | F16_POS_INF
        } else {
            F16_QNAN
        };
    }
    let h_exp = exp - 127 + 15;
    if h_exp >= 0x1f {
        return sign | F16_POS_INF;
    }
    if h_exp <= 0 {
        if h_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - h_exp) as u32;
        let half = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let rem = mant & rem_mask;
        let mut q = mant >> shift;
        if rem > half || (rem == half && (q & 1) == 1) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let rem = frac & 0x1fff;
    let mut q = frac >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (q & 1) == 1) {
        q += 1;
    }
    if q == 0x0400 {
        let next_exp = h_exp + 1;
        if next_exp >= 0x1f {
            sign | F16_POS_INF
        } else {
            sign | ((next_exp as u16) << 10)
        }
    } else {
        sign | ((h_exp as u16) << 10) | (q as u16)
    }
}

fn step_f16_down(h: u16) -> u16 {
    if h == 0x0000 || h == 0x8000 {
        0x8001
    } else if (h & 0x8000) == 0 {
        h - 1
    } else if h < F16_NEG_INF {
        h + 1
    } else {
        h
    }
}

fn step_f16_up(h: u16) -> u16 {
    if h == 0x0000 || h == 0x8000 {
        0x0001
    } else if (h & 0x8000) == 0 {
        if h < F16_POS_INF { h + 1 } else { h }
    } else {
        h - 1
    }
}

/// Directed rounding toward `-inf` matching CUDA `__float2half_rd`, with canonical `0x7e00` NaN.
pub(crate) fn f32_to_f16_down(x: f32) -> u16 {
    if x.is_nan() {
        return F16_QNAN;
    }
    if x == f32::INFINITY {
        return F16_POS_INF;
    }
    if x == f32::NEG_INFINITY || x < -F16_MAX_FINITE {
        return F16_NEG_INF;
    }
    if x > F16_MAX_FINITE {
        return 0x7bff;
    }
    let h = f32_to_f16_rne(x);
    if f16_to_f32(h) > x {
        step_f16_down(h)
    } else {
        h
    }
}

/// Directed rounding toward `+inf` matching CUDA `__float2half_ru`, with canonical `0x7e00` NaN.
pub(crate) fn f32_to_f16_up(x: f32) -> u16 {
    if x.is_nan() {
        return F16_QNAN;
    }
    if x == f32::NEG_INFINITY {
        return F16_NEG_INF;
    }
    if x == f32::INFINITY || x > F16_MAX_FINITE {
        return F16_POS_INF;
    }
    if x < -F16_MAX_FINITE {
        return 0xfbff;
    }
    let h = f32_to_f16_rne(x);
    if f16_to_f32(h) < x { step_f16_up(h) } else { h }
}

fn is_nan_f16(h: u16) -> bool {
    (h & 0x7c00) == 0x7c00 && (h & 0x03ff) != 0
}

fn min_f16(a: u16, b: u16) -> u16 {
    if is_nan_f16(a) || is_nan_f16(b) {
        return F16_QNAN;
    }
    if f16_to_f32(a) <= f16_to_f32(b) { a } else { b }
}

fn max_f16(a: u16, b: u16) -> u16 {
    if is_nan_f16(a) || is_nan_f16(b) {
        return F16_QNAN;
    }
    if f16_to_f32(a) >= f16_to_f32(b) { a } else { b }
}

/// Initializes a single-layer `[n_kv_head][blocks][2][rank]` bounds plane to `lo=+inf, hi=-inf`.
pub(crate) fn init_bounds_plane(bounds: &mut [u16], n_kv_head: usize, blocks: usize, rank: usize) {
    assert_eq!(bounds.len(), n_kv_head * blocks * 2 * rank);
    for kvh in 0..n_kv_head {
        for b in 0..blocks {
            let base = ((kvh * blocks + b) * 2) * rank;
            bounds[base..base + rank].fill(F16_POS_INF);
            bounds[base + rank..base + 2 * rank].fill(F16_NEG_INF);
        }
    }
}

/// Host reference for `sparse_block_sketch_append_chunk`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_block_minmax_cpu(
    k: &[f32],
    basis: &[f32],
    bounds: &mut [u16],
    pos0: usize,
    rows: usize,
    n_kv_head: usize,
    head_dim: usize,
    rank: usize,
    block_tokens: usize,
    blocks: usize,
) {
    assert_eq!(k.len(), rows * n_kv_head * head_dim);
    assert_eq!(basis.len(), n_kv_head * rank * head_dim);
    assert_eq!(bounds.len(), n_kv_head * blocks * 2 * rank);
    for t in 0..rows {
        let blk = (pos0 + t) / block_tokens;
        assert!(blk < blocks, "block {blk} out of bounds {blocks}");
        for kvh in 0..n_kv_head {
            let k_row = &k[(t * n_kv_head + kvh) * head_dim..(t * n_kv_head + kvh + 1) * head_dim];
            let lo_base = ((kvh * blocks + blk) * 2) * rank;
            let hi_base = lo_base + rank;
            for r in 0..rank {
                let b_row = &basis[(kvh * rank + r) * head_dim..(kvh * rank + r + 1) * head_dim];
                let mut acc = 0.0f32;
                for d in 0..head_dim {
                    acc = k_row[d].mul_add(b_row[d], acc);
                }
                let lo = f32_to_f16_down(acc);
                let hi = f32_to_f16_up(acc);
                bounds[lo_base + r] = min_f16(bounds[lo_base + r], lo);
                bounds[hi_base + r] = max_f16(bounds[hi_base + r], hi);
            }
        }
    }
}

struct SketchScoreCtx<'a> {
    basis: &'a [f32],
    bounds: &'a [u16],
    group: usize,
    head_dim: usize,
    rank: usize,
    blocks: usize,
    past_blocks: usize,
    scale: f32,
}

impl SketchScoreCtx<'_> {
    fn project_query_group(
        &self,
        q_base: &[f32],
        s: usize,
        kvh: usize,
        qz: &mut [f32],
    ) -> Result<(), EngError> {
        for lane in 0..self.group {
            let q_row = &q_base[(kvh * self.group + lane) * self.head_dim..][..self.head_dim];
            for r in 0..self.rank {
                let b_row = &self.basis[(kvh * self.rank + r) * self.head_dim..][..self.head_dim];
                let mut acc = 0.0f32;
                for d in 0..self.head_dim {
                    acc = b_row[d].mul_add(q_row[d], acc);
                }
                if !acc.is_finite() {
                    return Err(rule(format!(
                        "non-finite projected query at s={s} kvh={kvh} lane={lane} r={r}"
                    )));
                }
                qz[lane * self.rank + r] = acc;
            }
        }
        Ok(())
    }

    fn accumulate_lane_softmax_mass(
        &self,
        s: usize,
        kvh: usize,
        lane: usize,
        lane_qz: &[f32],
        logits: &mut [f32],
        sample_scores: &mut [f32],
    ) -> Result<(), EngError> {
        let mut m = f32::NEG_INFINITY;
        for (b, logit) in logits.iter_mut().enumerate() {
            let lo_base = ((kvh * self.blocks + b) * 2) * self.rank;
            let hi_base = lo_base + self.rank;
            let mut dot = 0.0f32;
            for (r, &qz_r) in lane_qz.iter().enumerate().take(self.rank) {
                let lo_v = f16_to_f32(self.bounds[lo_base + r]);
                let hi_v = f16_to_f32(self.bounds[hi_base + r]);
                if !lo_v.is_finite() || !hi_v.is_finite() {
                    return Err(rule(format!(
                        "non-finite block bound at kvh={kvh} block={b} r={r}"
                    )));
                }
                dot += (qz_r * lo_v).max(qz_r * hi_v);
            }
            let l = dot * self.scale;
            if !l.is_finite() {
                return Err(rule(format!(
                    "non-finite block logit at s={s} kvh={kvh} lane={lane} block={b}"
                )));
            }
            *logit = l;
            if l > m {
                m = l;
            }
        }
        let sum: f32 = logits.iter().map(|&l| (l - m).exp()).sum();
        if !sum.is_finite() || sum <= 0.0 {
            return Err(rule(format!(
                "invalid softmax normalizer {sum} at s={s} kvh={kvh} lane={lane}"
            )));
        }
        let inv_s = 1.0 / sum;
        for b in 0..self.past_blocks {
            sample_scores[b] = (logits[b] - m).exp().mul_add(inv_s, sample_scores[b]);
        }
        Ok(())
    }
}

/// Host reference for `sparse_block_sketch_score`: computes exact Quest upper-bound softmax mass
/// over `0..past_blocks` per query sample and takes element-wise `max` across samples.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_blocks_minmax_cpu(
    q: &[f32],
    q_stride_floats: usize,
    basis: &[f32],
    bounds: &[u16],
    n_samples: usize,
    n_q_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    rank: usize,
    blocks: usize,
    past_blocks: usize,
    scale: f32,
) -> Result<Vec<f32>, EngError> {
    let group = n_q_head / n_kv_head;
    let q_row_len = n_q_head * head_dim;
    let stride = if n_samples == 1 {
        q_row_len
    } else {
        q_stride_floats
    };
    if n_samples == 0 || past_blocks == 0 || past_blocks > blocks || stride < q_row_len {
        return Err(rule("invalid host block-score dimensions".into()));
    }
    let ctx = SketchScoreCtx {
        basis,
        bounds,
        group,
        head_dim,
        rank,
        blocks,
        past_blocks,
        scale,
    };
    let mut out = vec![0.0f32; n_kv_head * blocks];
    let mut qz = vec![0.0f32; group * rank];
    let mut logits = vec![0.0f32; past_blocks];
    let mut sample_scores = vec![0.0f32; past_blocks];
    for s in 0..n_samples {
        let q_base = &q[s * stride..s * stride + q_row_len];
        for kvh in 0..n_kv_head {
            ctx.project_query_group(q_base, s, kvh, &mut qz)?;
            sample_scores.fill(0.0);
            for lane in 0..group {
                let lane_qz = &qz[lane * rank..(lane + 1) * rank];
                ctx.accumulate_lane_softmax_mass(
                    s,
                    kvh,
                    lane,
                    lane_qz,
                    &mut logits,
                    &mut sample_scores,
                )?;
            }
            for (b, &v) in sample_scores.iter().enumerate() {
                if !v.is_finite() || v < 0.0 {
                    return Err(rule(format!(
                        "invalid block score {v} at s={s} kvh={kvh} block={b}"
                    )));
                }
                let dst = &mut out[kvh * blocks + b];
                if v > *dst {
                    *dst = v;
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::step::sparse_exec::projection_basis;

    #[test]
    fn directed_f16_rounding_brackets_every_regime() {
        let samples = [
            0.0f32,
            -0.0,
            1e-10,
            -1e-10,
            5.960_464_5e-8,
            -5.960_464_5e-8,
            6.103_515_6e-5,
            1.0 / 3.0,
            -1.0 / 3.0,
            std::f32::consts::PI,
            -std::f32::consts::PI,
            65_504.0,
            -65_504.0,
            65_504.5,
            -65_504.5,
            100_000.0,
            -100_000.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for x in samples {
            let lo = f32_to_f16_down(x);
            let hi = f32_to_f16_up(x);
            assert!(
                f16_to_f32(lo) <= x && x <= f16_to_f32(hi),
                "x={x}: lo={} ({lo:#x}) hi={} ({hi:#x})",
                f16_to_f32(lo),
                f16_to_f32(hi)
            );
        }
        assert_eq!(f32_to_f16_down(1e-10), 0x0000);
        assert_eq!(f32_to_f16_up(1e-10), 0x0001);
        assert_eq!(f32_to_f16_down(-1e-10), 0x8001);
        assert_eq!(f32_to_f16_up(-1e-10), 0x8000);
        assert_eq!(f32_to_f16_down(65_504.5), 0x7bff);
        assert_eq!(f32_to_f16_up(65_504.5), F16_POS_INF);
        assert_eq!(f32_to_f16_down(-65_504.5), F16_NEG_INF);
        assert_eq!(f32_to_f16_up(-65_504.5), 0xfbff);
        assert_eq!(f32_to_f16_down(f32::NAN), F16_QNAN);
        assert_eq!(f32_to_f16_up(f32::NAN), F16_QNAN);
    }

    #[test]
    fn geometry_reports_64x_compression_at_bt_128() {
        let g = BlockSketchGeometry {
            n_q_head: 16,
            n_kv_head: 2,
            head_dim: 256,
            layers: 28,
            capacity: 262_144,
            rank: 16,
            block_tokens: 128,
        };
        g.check().expect("valid geometry");
        assert_eq!(g.blocks(), 2048);
        assert_eq!(g.bounds_bytes().unwrap(), 7 * 1024 * 1024);
        assert_eq!(g.per_token_sketch_bytes().unwrap(), 448 * 1024 * 1024);
        assert_eq!(g.block_scores_bytes().unwrap(), 16 * 1024);
        assert_eq!(g.compression_ratio(), 64.0);

        let mut odd_rank = g;
        odd_rank.rank = 15;
        assert!(odd_rank.check().is_err(), "odd rank must be refused");
    }

    #[test]
    fn quest_upper_bound_dominates_max_token_logit_with_zero_needle_dilution() {
        let (hq, hkv, hd, rank, bt, blocks) = (4usize, 2usize, 64usize, 16usize, 128usize, 6usize);
        let rows = bt * blocks;
        let basis = projection_basis(hkv, hd, rank);
        let mut k = vec![0.0f32; rows * hkv * hd];
        // Fill background with small low-energy alternating signal.
        for t in 0..rows {
            for h in 0..hkv {
                for d in 0..hd {
                    k[(t * hkv + h) * hd + d] =
                        0.05 * (((t * 17 + h * 13 + d * 7) % 11) as f32 - 5.0);
                }
            }
        }
        // Plant one single-token needle in block 3 at row 54 matching basis row 0 of head 0.
        let needle_row = 3 * bt + 54;
        let needle_scale = 8.0f32;
        for d in 0..hd {
            k[(needle_row * hkv) * hd + d] = needle_scale * basis[d];
        }
        let mut bounds = vec![0u16; hkv * blocks * 2 * rank];
        init_bounds_plane(&mut bounds, hkv, blocks, rank);
        append_block_minmax_cpu(&k, &basis, &mut bounds, 0, rows, hkv, hd, rank, bt, blocks);

        let mut q = vec![0.0f32; hq * hd];
        for lane in 0..(hq / hkv) {
            for d in 0..hd {
                q[lane * hd + d] = basis[d];
            }
        }
        // Check exact upper bound theorem for every block and query lane.
        let group = hq / hkv;
        for kvh in 0..hkv {
            for lane in 0..group {
                let q_row = &q[(kvh * group + lane) * hd..][..hd];
                let qz: Vec<f32> = (0..rank)
                    .map(|r| {
                        (0..hd)
                            .map(|d| basis[(kvh * rank + r) * hd + d] * q_row[d])
                            .sum()
                    })
                    .collect();
                for b in 0..blocks {
                    let lo_base = ((kvh * blocks + b) * 2) * rank;
                    let hi_base = lo_base + rank;
                    let ub: f32 = (0..rank)
                        .map(|r| {
                            let lo_v = f16_to_f32(bounds[lo_base + r]);
                            let hi_v = f16_to_f32(bounds[hi_base + r]);
                            (qz[r] * lo_v).max(qz[r] * hi_v)
                        })
                        .sum();
                    for off in 0..bt {
                        let t = b * bt + off;
                        let k_row = &k[(t * hkv + kvh) * hd..][..hd];
                        let tok_dot: f32 = (0..rank)
                            .map(|r| {
                                let z: f32 = (0..hd)
                                    .map(|d| basis[(kvh * rank + r) * hd + d] * k_row[d])
                                    .sum();
                                qz[r] * z
                            })
                            .sum();
                        assert!(
                            ub + 1e-4 >= tok_dot,
                            "kvh={kvh} lane={lane} b={b} t={t}: ub={ub} < tok_dot={tok_dot}"
                        );
                    }
                }
            }
        }

        let scores = score_blocks_minmax_cpu(
            &q,
            hq * hd,
            &basis,
            &bounds,
            1,
            hq,
            hkv,
            hd,
            rank,
            blocks,
            blocks,
            1.0 / (hd as f32).sqrt(),
        )
        .expect("block scores");
        let best_blk = (0..blocks)
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap();
        assert_eq!(
            best_blk, 3,
            "single-token needle in block 3 must win without dilution: {scores:?}"
        );
    }

    #[test]
    fn multi_query_takes_elementwise_max_and_nan_poisons() {
        let (hq, hkv, hd, rank, bt, blocks) = (2usize, 2usize, 32usize, 4usize, 4usize, 4usize);
        let basis = projection_basis(hkv, hd, rank);
        let mut k = vec![0.0f32; blocks * bt * hkv * hd];
        // Block 1 matches basis row 0 of head 0; block 2 matches basis row 1 of head 0.
        for d in 0..hd {
            k[(bt * hkv) * hd + d] = 6.0 * basis[d];
            k[(2 * bt * hkv) * hd + d] = 6.0 * basis[hd + d];
        }
        let mut bounds = vec![0u16; hkv * blocks * 2 * rank];
        init_bounds_plane(&mut bounds, hkv, blocks, rank);
        append_block_minmax_cpu(
            &k,
            &basis,
            &mut bounds,
            0,
            blocks * bt,
            hkv,
            hd,
            rank,
            bt,
            blocks,
        );
        // Sample 0 queries block 1; sample 1 (with padded stride) queries block 2.
        let stride = hq * hd + 8;
        let mut q = vec![0.0f32; 2 * stride];
        q[..hd].copy_from_slice(&basis[..hd]);
        q[stride..stride + hd].copy_from_slice(&basis[hd..2 * hd]);
        let scores = score_blocks_minmax_cpu(
            &q, stride, &basis, &bounds, 2, hq, hkv, hd, rank, blocks, blocks, 1.0,
        )
        .expect("multi-query scores");
        assert!(
            scores[1] > 0.9 && scores[2] > 0.9,
            "both samples' needles must survive max pooling: {scores:?}"
        );

        // NaN key poisons its block bound and makes scoring fail closed.
        k[0] = f32::NAN;
        append_block_minmax_cpu(
            &k[..hkv * hd],
            &basis,
            &mut bounds,
            0,
            1,
            hkv,
            hd,
            rank,
            bt,
            blocks,
        );
        assert!(is_nan_f16(bounds[0]), "NaN must poison block 0 lo bound");
        assert!(is_nan_f16(bounds[rank]), "NaN must poison block 0 hi bound");
        assert!(
            score_blocks_minmax_cpu(
                &q, stride, &basis, &bounds, 1, hq, hkv, hd, rank, blocks, blocks, 1.0,
            )
            .is_err(),
            "poisoned block bound must fail closed"
        );
    }
}
