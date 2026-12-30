#![cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(dead_code, reason = "staged for host-RAM cold-KV decode integration")
)]
//! Host-RAM-resident KV8 (`Int8G32`) cold-block decode attention partial engine.
//!
//! Relocates cold-KV attention computation directly to the host DDR5 memory where parked `Int8G32`
//! KV blocks reside. This avoids streaming hundreds of megabytes of cold KV across PCIe on every
//! decode token.
//!
//! Output partial `(m, l, acc)` matches the exact binary layout of one partial slot in
//! `attn_decode_q8_paged` (`PAGED_SPLITS = 128`). Thus the GPU combine kernel
//! (`attn_q8_paged_combine_k` / arbitrary-group combine) merges GPU hot-pool partials
//! and host-RAM cold partials in one exact FP32 online-softmax pass. This reduces cold-KV PCIe
//! H2D traffic by `>1,000×`.

use std::sync::Mutex;
use std::time::Duration;

use half::f16;

use crate::EngError;
use crate::kernels::cpu_pool::CpuPool;
use crate::kernels::kv8_cpu_attn_avx512 as avx512;
use crate::kernels::nvfp4_cpu::WaitPolicy;

const QUANT_GROUP: usize = 32;
const MAX_BLOCK_TOKENS: usize = 128;

/// Zero-copy view of one parked `Int8G32` KV block already resident in host DDR5 (`ParkStore`).
///
/// `payload` follows `BlockPlaneLayout::slice_ranges` order for `Int8G32`:
/// `[k_codes (n_kv_head × vt × D), k_scales (n_kv_head × vt × D/32 × 2),
///   v_codes (n_kv_head × vt × D), v_scales (n_kv_head × vt × D/32 × 2)]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Kv8ColdBlockRef<'a> {
    pub(crate) valid_tokens: usize,
    pub(crate) payload: &'a [u8],
}

/// Exact FP32 online-softmax partial across all query heads (`n_head = n_kv_head * gqa_group`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Kv8CpuPartial {
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    /// Per-head running max `m[h]` (`-INFINITY` for an empty partial).
    pub(crate) m: Vec<f32>,
    /// Per-head unnormalized exp sum `l[h]` (`0.0` for an empty partial).
    pub(crate) l: Vec<f32>,
    /// Per-head unnormalized weighted V accumulator `acc[h * head_dim .. (h + 1) * head_dim]`.
    pub(crate) acc: Vec<f32>,
}

impl Kv8CpuPartial {
    pub(crate) fn empty(n_head: usize, n_kv_head: usize, head_dim: usize) -> Self {
        Self {
            n_head,
            n_kv_head,
            head_dim,
            m: vec![f32::NEG_INFINITY; n_head],
            l: vec![0.0; n_head],
            acc: vec![0.0; n_head * head_dim],
        }
    }

    /// Reuses existing heap capacity to reset this partial with seeded reference maxima `m_seed`.
    fn reset_with_seed(
        &mut self,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        m_seed: &[f32],
    ) {
        self.n_head = n_head;
        self.n_kv_head = n_kv_head;
        self.head_dim = head_dim;
        self.m.clear();
        self.m.extend_from_slice(&m_seed[..n_head]);
        self.l.clear();
        self.l.resize(n_head, 0.0);
        self.acc.clear();
        self.acc.resize(n_head * head_dim, 0.0);
    }

    /// Merges `other` into `self` via exact FP32 online softmax rescaling.
    pub(crate) fn merge_from(&mut self, other: &Self) {
        debug_assert_eq!(self.n_head, other.n_head);
        debug_assert_eq!(self.head_dim, other.head_dim);
        let d = self.head_dim;
        for h in 0..self.n_head {
            let m_other = other.m[h];
            if other.l[h] == 0.0 && !m_other.is_nan() {
                continue;
            }
            let m_self = self.m[h];
            if self.l[h] == 0.0 && !m_self.is_nan() {
                self.m[h] = m_other;
                self.l[h] = other.l[h];
                self.acc[h * d..(h + 1) * d].copy_from_slice(&other.acc[h * d..(h + 1) * d]);
                continue;
            }
            let m_new = if m_self.is_nan() || m_other.is_nan() {
                f32::NAN
            } else {
                m_self.max(m_other)
            };
            let w_self = (m_self - m_new).exp();
            let w_other = (m_other - m_new).exp();
            self.m[h] = m_new;
            self.l[h] = self.l[h].mul_add(w_self, other.l[h] * w_other);
            let dst = &mut self.acc[h * d..(h + 1) * d];
            let src = &other.acc[h * d..(h + 1) * d];
            for i in 0..d {
                dst[i] = dst[i].mul_add(w_self, src[i] * w_other);
            }
        }
    }

    /// Finalizes `out[h][d] = acc[h][d] / l[h]` for testing and reference comparisons.
    #[cfg(test)]
    pub(crate) fn finalize_output(&self) -> Vec<f32> {
        let d = self.head_dim;
        let mut out = vec![0.0f32; self.n_head * d];
        for h in 0..self.n_head {
            let inv_l = 1.0 / self.l[h];
            for i in 0..d {
                out[h * d + i] = self.acc[h * d + i] * inv_l;
            }
        }
        out
    }

    /// Packs `self` into the exact byte layout expected by `attn_decode_q8_paged` at
    /// `slot_idx` (`0 <= slot_idx < max_splits`) for each KV head `kvh`:
    /// - `ml_bytes`: `n_kv_head` slices of `(gqa_group * 2 * 4)` bytes for `ml[kvh * max_splits + slot_idx]`
    /// - `ac_bytes`: `n_kv_head` slices of `(gqa_group * head_dim * 4)` bytes for `ac[kvh * max_splits + slot_idx]`
    pub(crate) fn pack_paged_slot_payloads(&self) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
        let gqa = self.n_head / self.n_kv_head;
        let d = self.head_dim;
        let mut ml_per_kvh = Vec::with_capacity(self.n_kv_head);
        let mut ac_per_kvh = Vec::with_capacity(self.n_kv_head);
        for kvh in 0..self.n_kv_head {
            let mut ml = Vec::with_capacity(gqa * 2 * 4);
            let mut ac = Vec::with_capacity(gqa * d * 4);
            for g in 0..gqa {
                let h = kvh * gqa + g;
                ml.extend_from_slice(&self.m[h].to_le_bytes());
                ml.extend_from_slice(&self.l[h].to_le_bytes());
                for &v in &self.acc[h * d..(h + 1) * d] {
                    ac.extend_from_slice(&v.to_le_bytes());
                }
            }
            ml_per_kvh.push(ml);
            ac_per_kvh.push(ac);
        }
        (ml_per_kvh, ac_per_kvh)
    }
}

/// Persistent multi-core host-RAM KV8 cold-attention executor reusing [`CpuPool`].
pub(crate) struct Kv8CpuAttnEngine {
    pool: CpuPool,
    /// Serializes concurrent `&self` callers sharing `chunk_partials`.
    call_lock: Mutex<()>,
    /// Pre-allocated per-worker partial accumulators (reused across layers with zero alloc churn).
    chunk_partials: Vec<Mutex<Kv8CpuPartial>>,
    force_scalar: bool,
}

impl Kv8CpuAttnEngine {
    /// Creates a persistent host-RAM attention pool with `threads` workers (including caller).
    pub(crate) fn new(threads: usize) -> Result<Self, EngError> {
        let n_threads = threads.max(1);
        let pool = CpuPool::new(
            n_threads,
            WaitPolicy::SpinThenPark(Duration::from_micros(200)),
        )?;
        let chunk_partials = (0..n_threads)
            .map(|_| Mutex::new(Kv8CpuPartial::empty(0, 0, 0)))
            .collect();
        Ok(Self {
            pool,
            call_lock: Mutex::new(()),
            chunk_partials,
            force_scalar: false,
        })
    }

    #[cfg(test)]
    pub(crate) fn new_with_scalar_override(
        threads: usize,
        force_scalar: bool,
    ) -> Result<Self, EngError> {
        let mut eng = Self::new(threads)?;
        eng.force_scalar = force_scalar;
        Ok(eng)
    }

    pub(crate) fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// Computes one exact FP32 online-softmax partial over all host-resident `blocks` for
    /// query `q` (`[n_head][head_dim]`, unscaled) and attention `scale`.
    ///
    /// Deterministic: chunks are reduced in strict block-index order (`0..chunks`) regardless of
    /// worker completion timing.
    pub(crate) fn attend_cold_blocks(
        &self,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
        scale: f32,
        q: &[f32],
        blocks: &[Kv8ColdBlockRef<'_>],
    ) -> Result<Kv8CpuPartial, EngError> {
        if n_kv_head == 0
            || n_head == 0
            || !n_head.is_multiple_of(n_kv_head)
            || head_dim == 0
            || !head_dim.is_multiple_of(QUANT_GROUP)
            || !(scale.is_finite() && scale > 0.0)
        {
            return Err(EngError::BadRequest(format!(
                "kv8_cpu_attn: invalid geometry n_head={n_head} n_kv_head={n_kv_head} head_dim={head_dim} scale={scale}"
            )));
        }
        let q_len = n_head.checked_mul(head_dim).ok_or_else(|| {
            EngError::BadRequest("kv8_cpu_attn: n_head * head_dim overflow".into())
        })?;
        if q.len() < q_len {
            return Err(EngError::BadRequest(format!(
                "kv8_cpu_attn: query len {} < {q_len}",
                q.len()
            )));
        }
        if blocks.is_empty() {
            return Ok(Kv8CpuPartial::empty(n_head, n_kv_head, head_dim));
        }

        let scales_per_row = head_dim / QUANT_GROUP;
        let bytes_per_token = head_dim
            .checked_add(scales_per_row.saturating_mul(2))
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_mul(n_kv_head))
            .ok_or_else(|| EngError::BadRequest("kv8_cpu_attn: bytes_per_token overflow".into()))?;
        for (idx, blk) in blocks.iter().enumerate() {
            if blk.valid_tokens == 0 || blk.valid_tokens > MAX_BLOCK_TOKENS {
                return Err(EngError::BadRequest(format!(
                    "kv8_cpu_attn: block {idx} valid_tokens={} outside 1..={MAX_BLOCK_TOKENS}",
                    blk.valid_tokens
                )));
            }
            let expected = blk
                .valid_tokens
                .checked_mul(bytes_per_token)
                .ok_or_else(|| {
                    EngError::BadRequest("kv8_cpu_attn: expected block payload overflow".into())
                })?;
            if blk.payload.len() != expected {
                return Err(EngError::Checkpoint(format!(
                    "kv8_cpu_attn: block {idx} payload {} B != expected {expected} B",
                    blk.payload.len()
                )));
            }
        }

        let q_scaled: Vec<f32> = q[..q_len].iter().map(|&v| v * scale).collect();
        let gqa = n_head / n_kv_head;
        let use_avx512 = !self.force_scalar
            && avx512::supported()
            && matches!(head_dim, 64 | 128 | 256)
            && gqa >= 1;

        let n_chunks = self.pool.threads().min(blocks.len()).max(1);

        // Seed exact lower-bound peak logits from Block 0 (attention sink) and the last cold block
        // so every worker chunk can skip negligible V reads (`< m_run - 24.0`) from block 0 onward
        // in one single pass without ever re-reading K.
        let mut m_seed = vec![f32::NEG_INFINITY; n_head];
        if use_avx512 && blocks.len() > n_chunks.saturating_mul(2) {
            let probe = [blocks[0], blocks[blocks.len() - 1]];
            let mut dummy_l = [];
            let mut dummy_acc = [];
            avx512::attend_blocks(
                n_kv_head,
                gqa,
                head_dim,
                &q_scaled,
                &probe,
                true,
                &mut m_seed,
                &mut dummy_l,
                &mut dummy_acc,
            );
        }

        let _call_guard = self.call_lock.lock().expect("kv8_cpu_attn call_lock");
        self.pool.run(n_chunks, |chunk_idx| {
            let start = (chunk_idx * blocks.len()) / n_chunks;
            let end = ((chunk_idx + 1) * blocks.len()) / n_chunks;
            let mut local = self.chunk_partials[chunk_idx].lock().expect("chunk mutex");
            local.reset_with_seed(n_head, n_kv_head, head_dim, &m_seed);
            if use_avx512 {
                let p = &mut *local;
                avx512::attend_blocks(
                    n_kv_head,
                    gqa,
                    head_dim,
                    &q_scaled,
                    &blocks[start..end],
                    false,
                    &mut p.m,
                    &mut p.l,
                    &mut p.acc,
                );
            } else {
                for blk in &blocks[start..end] {
                    accumulate_block_scalar(
                        blk.valid_tokens,
                        blk.payload,
                        n_kv_head,
                        gqa,
                        head_dim,
                        &q_scaled,
                        &mut local,
                    );
                }
            }
        });

        let mut merged = Kv8CpuPartial::empty(n_head, n_kv_head, head_dim);
        for slot in &self.chunk_partials[..n_chunks] {
            let p = slot.lock().expect("chunk mutex");
            merged.merge_from(&p);
        }
        Ok(merged)
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_block_scalar(
    valid_tokens: usize,
    payload: &[u8],
    n_kv_head: usize,
    gqa: usize,
    head_dim: usize,
    q_scaled: &[f32],
    out: &mut Kv8CpuPartial,
) {
    let scales_per_row = head_dim / QUANT_GROUP;
    let k_codes_head = valid_tokens * head_dim;
    let k_scales_head = valid_tokens * scales_per_row * 2;
    let k_codes_total = n_kv_head * k_codes_head;
    let k_scales_total = n_kv_head * k_scales_head;
    let v_codes_base = k_codes_total + k_scales_total;
    let v_scales_base = v_codes_base + k_codes_total;

    for kvh in 0..n_kv_head {
        let kc = &payload[kvh * k_codes_head..(kvh + 1) * k_codes_head];
        let ks = &payload
            [k_codes_total + kvh * k_scales_head..k_codes_total + (kvh + 1) * k_scales_head];
        let vc =
            &payload[v_codes_base + kvh * k_codes_head..v_codes_base + (kvh + 1) * k_codes_head];
        let vs = &payload
            [v_scales_base + kvh * k_scales_head..v_scales_base + (kvh + 1) * k_scales_head];

        accumulate_kv_head_scalar(
            valid_tokens,
            kvh,
            gqa,
            head_dim,
            q_scaled,
            kc,
            ks,
            vc,
            vs,
            out,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_kv_head_scalar(
    valid_tokens: usize,
    kvh: usize,
    gqa: usize,
    head_dim: usize,
    q_scaled: &[f32],
    k_codes: &[u8],
    k_scales: &[u8],
    v_codes: &[u8],
    v_scales: &[u8],
    out: &mut Kv8CpuPartial,
) {
    let scales_per_row = head_dim / QUANT_GROUP;
    let h0 = kvh * gqa;
    let mut scores = vec![0.0f32; gqa * valid_tokens];
    let mut m_blk = vec![f32::NEG_INFINITY; gqa];
    m_blk.copy_from_slice(&out.m[h0..h0 + gqa]);

    for t in 0..valid_tokens {
        let mut k_deq = [0.0f32; QUANT_GROUP];
        let mut dots = vec![0.0f32; gqa];
        for grp in 0..scales_per_row {
            let s_off = (t * scales_per_row + grp) * 2;
            let k_scale = f16::from_le_bytes([k_scales[s_off], k_scales[s_off + 1]]).to_f32();
            let base = grp * QUANT_GROUP;
            for i in 0..QUANT_GROUP {
                k_deq[i] = (k_codes[t * head_dim + base + i] as i8) as f32 * k_scale;
            }
            for g in 0..gqa {
                let q_row =
                    &q_scaled[(h0 + g) * head_dim + base..(h0 + g) * head_dim + base + QUANT_GROUP];
                let mut acc = 0.0f32;
                for i in 0..QUANT_GROUP {
                    acc = q_row[i].mul_add(k_deq[i], acc);
                }
                dots[g] += acc;
            }
        }
        for g in 0..gqa {
            scores[g * valid_tokens + t] = dots[g];
            if dots[g] > m_blk[g] || dots[g].is_nan() {
                m_blk[g] = dots[g];
            }
        }
    }

    let mut probs = vec![0.0f32; gqa * valid_tokens];
    for g in 0..gqa {
        let h = h0 + g;
        let corr = (out.m[h] - m_blk[g]).exp();
        let acc = &mut out.acc[h * head_dim..(h + 1) * head_dim];
        for v in acc.iter_mut() {
            *v *= corr;
        }
        let mut psum = 0.0f32;
        let m_new = m_blk[g];
        for t in 0..valid_tokens {
            let p = (scores[g * valid_tokens + t] - m_new).exp();
            probs[g * valid_tokens + t] = p;
            psum += p;
        }
        out.l[h] = out.l[h].mul_add(corr, psum);
        out.m[h] = m_new;
    }

    for t in 0..valid_tokens {
        let mut v_deq = [0.0f32; QUANT_GROUP];
        for grp in 0..scales_per_row {
            let s_off = (t * scales_per_row + grp) * 2;
            let v_scale = f16::from_le_bytes([v_scales[s_off], v_scales[s_off + 1]]).to_f32();
            let base = grp * QUANT_GROUP;
            for i in 0..QUANT_GROUP {
                v_deq[i] = (v_codes[t * head_dim + base + i] as i8) as f32 * v_scale;
            }
            for g in 0..gqa {
                let p = probs[g * valid_tokens + t];
                let dst = &mut out.acc
                    [(h0 + g) * head_dim + base..(h0 + g) * head_dim + base + QUANT_GROUP];
                for i in 0..QUANT_GROUP {
                    dst[i] = p.mul_add(v_deq[i], dst[i]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_q8_block(
        n_kv_head: usize,
        head_dim: usize,
        valid_tokens: usize,
        seed: u64,
    ) -> Vec<u8> {
        let scales_per_row = head_dim / QUANT_GROUP;
        let k_codes_len = n_kv_head * valid_tokens * head_dim;
        let k_scales_len = n_kv_head * valid_tokens * scales_per_row * 2;
        let mut out = Vec::with_capacity(2 * (k_codes_len + k_scales_len));
        let mut st = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut next_u32 = || -> u32 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st >> 32) as u32
        };
        // k_codes
        for _ in 0..k_codes_len {
            let v = ((next_u32() % 251) as i32 - 125) as i8;
            out.push(v as u8);
        }
        // k_scales
        for _ in 0..(n_kv_head * valid_tokens * scales_per_row) {
            let s = 0.002 + ((next_u32() % 100) as f32) * 0.0002;
            out.extend_from_slice(&f16::from_f32(s).to_le_bytes());
        }
        // v_codes
        for _ in 0..k_codes_len {
            let v = ((next_u32() % 251) as i32 - 125) as i8;
            out.push(v as u8);
        }
        // v_scales
        for _ in 0..(n_kv_head * valid_tokens * scales_per_row) {
            let s = 0.002 + ((next_u32() % 100) as f32) * 0.0002;
            out.extend_from_slice(&f16::from_f32(s).to_le_bytes());
        }
        out
    }

    /// Injects a strong key alignment into token `tok` of `payload` so that `q · k` peaks strongly
    /// for all query heads sharing `kvh`, exercising exact block/token V-skipping + seeded max.
    fn plant_peak_key(
        payload: &mut [u8],
        n_kv_head: usize,
        head_dim: usize,
        valid_tokens: usize,
        tok: usize,
        k_scale: f32,
        sign_pattern: &[f32],
    ) {
        let scales_per_row = head_dim / QUANT_GROUP;
        let k_codes_head = valid_tokens * head_dim;
        let k_scales_head = valid_tokens * scales_per_row * 2;
        let k_codes_total = n_kv_head * k_codes_head;
        for kvh in 0..n_kv_head {
            let kc_off = kvh * k_codes_head + tok * head_dim;
            for d in 0..head_dim {
                let c: i8 = if sign_pattern[d] >= 0.0 { 120 } else { -120 };
                payload[kc_off + d] = c as u8;
            }
            let ks_off = k_codes_total + kvh * k_scales_head + tok * scales_per_row * 2;
            let s_bytes = f16::from_f32(k_scale).to_le_bytes();
            for grp in 0..scales_per_row {
                payload[ks_off + grp * 2] = s_bytes[0];
                payload[ks_off + grp * 2 + 1] = s_bytes[1];
            }
        }
    }

    #[test]
    fn avx512_matches_scalar_and_multithreaded_merge_is_exact() {
        let n_head = 16;
        let n_kv_head = 2;
        let head_dim = 256;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q: Vec<f32> = (0..n_head * head_dim)
            .map(|i| (((i * 37 + 11) % 200) as f32 - 100.0) * 0.015)
            .collect();
        let payloads: Vec<(usize, Vec<u8>)> = vec![
            (128, synth_q8_block(n_kv_head, head_dim, 128, 1)),
            (128, synth_q8_block(n_kv_head, head_dim, 128, 2)),
            (128, synth_q8_block(n_kv_head, head_dim, 128, 3)),
            (73, synth_q8_block(n_kv_head, head_dim, 73, 4)),
        ];
        let refs: Vec<Kv8ColdBlockRef<'_>> = payloads
            .iter()
            .map(|(vt, p)| Kv8ColdBlockRef {
                valid_tokens: *vt,
                payload: p.as_slice(),
            })
            .collect();

        let scalar_1t = Kv8CpuAttnEngine::new_with_scalar_override(1, true).expect("scalar 1t");
        let fast_1t = Kv8CpuAttnEngine::new(1).expect("fast 1t");
        let fast_4t = Kv8CpuAttnEngine::new(4).expect("fast 4t");
        assert_eq!(scalar_1t.threads(), 1);
        assert_eq!(fast_1t.threads(), 1);
        assert_eq!(fast_4t.threads(), 4);

        let p_scalar = scalar_1t
            .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &refs)
            .expect("scalar");
        let p_fast_1t = fast_1t
            .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &refs)
            .expect("fast 1t");
        let p_fast_4t = fast_4t
            .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &refs)
            .expect("fast 4t");

        let out_scalar = p_scalar.finalize_output();
        let out_fast_1t = p_fast_1t.finalize_output();
        let out_fast_4t = p_fast_4t.finalize_output();
        let max_diff_simd = out_scalar
            .iter()
            .zip(&out_fast_1t)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_diff_mt = out_fast_1t
            .iter()
            .zip(&out_fast_4t)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_simd < 1e-5,
            "AVX-512 vs scalar drift {max_diff_simd} >= 1e-5"
        );
        assert!(
            max_diff_mt < 1e-5,
            "multi-thread merge vs 1-thread drift {max_diff_mt} >= 1e-5"
        );

        // Verify partial composition: splitting [0..2] (cold) + [2..4] (hot) and merging reproduces
        // full-sequence softmax exactly.
        let p_cold = fast_4t
            .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &refs[..2])
            .expect("cold");
        let p_hot = fast_4t
            .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &refs[2..])
            .expect("hot");
        let mut combined = p_hot;
        combined.merge_from(&p_cold);
        let out_comb = combined.finalize_output();
        let max_diff_split = out_scalar
            .iter()
            .zip(&out_comb)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_split < 1e-5,
            "hot+cold partial merge drift {max_diff_split} >= 1e-5"
        );

        // Verify exact paged slot payload byte sizing (16,512 B for Qwen3.6: 2 * (64 + 8192)).
        let (ml, ac) = combined.pack_paged_slot_payloads();
        assert_eq!(ml.len(), 2);
        assert_eq!(ac.len(), 2);
        assert_eq!(ml[0].len(), 8 * 2 * 4);
        assert_eq!(ac[0].len(), 8 * 256 * 4);
    }

    #[test]
    fn peaked_attention_sink_and_distant_needle_match_exact_scalar_reference() {
        let n_head = 16;
        let n_kv_head = 2;
        let head_dim = 256;
        let scale = 1.0 / (head_dim as f32).sqrt();
        // Construct a positive-biased query pattern so planted keys align strongly for all heads.
        let base_dir: Vec<f32> = (0..head_dim)
            .map(|d| if d % 3 == 0 { 1.2 } else { -0.9 })
            .collect();
        let mut q = vec![0.0f32; n_head * head_dim];
        for h in 0..n_head {
            for d in 0..head_dim {
                q[h * head_dim + d] = base_dir[d] * (1.0 + 0.03 * (h as f32));
            }
        }

        // 40 blocks (> 2 * 4 threads) triggers seeded m_seed from blocks[0] and blocks[39].
        // Block 0 holds an attention sink (~+28 logits); block 27 holds a stronger needle (~+38);
        // bulk blocks sit near 0 logits (< m_seed - 24.0) so they skip V reads completely.
        let mut payloads: Vec<(usize, Vec<u8>)> = (0..40)
            .map(|i| {
                (
                    128,
                    synth_q8_block(n_kv_head, head_dim, 128, 100 + i as u64),
                )
            })
            .collect();
        plant_peak_key(
            &mut payloads[0].1,
            n_kv_head,
            head_dim,
            128,
            2,
            0.015,
            &base_dir,
        );
        plant_peak_key(
            &mut payloads[27].1,
            n_kv_head,
            head_dim,
            128,
            91,
            0.022,
            &base_dir,
        );
        let refs: Vec<Kv8ColdBlockRef<'_>> = payloads
            .iter()
            .map(|(vt, p)| Kv8ColdBlockRef {
                valid_tokens: *vt,
                payload: p.as_slice(),
            })
            .collect();

        let scalar_1t = Kv8CpuAttnEngine::new_with_scalar_override(1, true).expect("scalar");
        let fast_4t = Kv8CpuAttnEngine::new(4).expect("fast 4t");

        let out_scalar = scalar_1t
            .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &refs)
            .expect("scalar")
            .finalize_output();
        let out_fast = fast_4t
            .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &refs)
            .expect("fast")
            .finalize_output();
        let max_diff = out_scalar
            .iter()
            .zip(&out_fast)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "peaked V-skip + seeded max vs exact scalar drift {max_diff} >= 1e-5"
        );
    }

    #[test]
    fn vnni_prescreen_handles_negative_scales_outliers_and_nan_fail_closed() {
        let n_head = 16;
        let n_kv_head = 2;
        let head_dim = 256;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let base_dir: Vec<f32> = (0..head_dim)
            .map(|d| if d % 3 == 0 { 1.2 } else { -0.9 })
            .collect();
        let mut q = vec![0.0f32; n_head * head_dim];
        for h in 0..n_head {
            for d in 0..head_dim {
                // Large-magnitude outlier query channels test proportional rounding slack.
                q[h * head_dim + d] = base_dir[d] * (4.0 + 0.15 * (h as f32));
            }
        }

        // Case 1: Negative k_scale on a high-logit needle block must fail closed to exact FP32.
        let mut payloads: Vec<(usize, Vec<u8>)> = (0..20)
            .map(|i| {
                (
                    128,
                    synth_q8_block(n_kv_head, head_dim, 128, 500 + i as u64),
                )
            })
            .collect();
        plant_peak_key(
            &mut payloads[0].1,
            n_kv_head,
            head_dim,
            128,
            0,
            0.008,
            &base_dir,
        );
        // Flip sign pattern with negative k_scale so (-k) * (-scale) still produces a strong +peak.
        let neg_dir: Vec<f32> = base_dir.iter().map(|&v| -v).collect();
        plant_peak_key(
            &mut payloads[11].1,
            n_kv_head,
            head_dim,
            128,
            55,
            -0.012,
            &neg_dir,
        );
        let refs: Vec<Kv8ColdBlockRef<'_>> = payloads
            .iter()
            .map(|(vt, p)| Kv8ColdBlockRef {
                valid_tokens: *vt,
                payload: p.as_slice(),
            })
            .collect();

        let scalar_1t = Kv8CpuAttnEngine::new_with_scalar_override(1, true).expect("scalar");
        let fast_4t = Kv8CpuAttnEngine::new(4).expect("fast 4t");
        let out_scalar = scalar_1t
            .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &refs)
            .expect("scalar")
            .finalize_output();
        let out_fast = fast_4t
            .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &refs)
            .expect("fast")
            .finalize_output();
        let max_diff = out_scalar
            .iter()
            .zip(&out_fast)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "negative k_scale + outlier q drift {max_diff} >= 1e-4"
        );

        // Case 2: NaN k_scale in a mid-stream block must propagate NaN (never silently skipped).
        let scales_per_row = head_dim / QUANT_GROUP;
        let k_codes_total = n_kv_head * 128 * head_dim;
        let nan_bytes = f16::NAN.to_le_bytes();
        payloads[12].1[k_codes_total] = nan_bytes[0];
        payloads[12].1[k_codes_total + 1] = nan_bytes[1];
        let refs_nan: Vec<Kv8ColdBlockRef<'_>> = payloads
            .iter()
            .map(|(vt, p)| Kv8ColdBlockRef {
                valid_tokens: *vt,
                payload: p.as_slice(),
            })
            .collect();
        let p_nan_scalar = scalar_1t
            .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &refs_nan)
            .expect("nan scalar");
        assert!(
            p_nan_scalar.m[0].is_nan(),
            "scalar NaN k_scale must propagate NaN"
        );
        let p_nan = fast_4t
            .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &refs_nan)
            .expect("nan");
        assert!(
            p_nan.m[0].is_nan(),
            "NaN k_scale must fail closed to exact FP32 and propagate NaN"
        );
        let _ = scales_per_row;
    }

    #[test]
    fn refuses_corrupt_payload_length_and_invalid_geometry_and_handles_empty_and_g4() {
        let eng = Kv8CpuAttnEngine::new(2).expect("eng");
        let q = vec![0.1f32; 16 * 256];
        let bad = [Kv8ColdBlockRef {
            valid_tokens: 128,
            payload: &[0u8; 128],
        }];
        assert!(
            eng.attend_cold_blocks(16, 2, 256, 0.0625, &q, &bad)
                .is_err()
        );
        let zero_vt = [Kv8ColdBlockRef {
            valid_tokens: 0,
            payload: &[],
        }];
        assert!(
            eng.attend_cold_blocks(16, 2, 256, 0.0625, &q, &zero_vt)
                .is_err()
        );
        let over_vt = [Kv8ColdBlockRef {
            valid_tokens: 129,
            payload: &[],
        }];
        assert!(
            eng.attend_cold_blocks(16, 2, 256, 0.0625, &q, &over_vt)
                .is_err()
        );
        assert!(
            eng.attend_cold_blocks(16, 2, 256, f32::NAN, &q, &[])
                .is_err()
        );

        // Empty block list returns identity partial for merge_from.
        let empty = eng
            .attend_cold_blocks(16, 2, 256, 0.0625, &q, &[])
            .expect("empty");
        assert_eq!(empty, Kv8CpuPartial::empty(16, 2, 256));

        // Geometry (G=4, D=128) executes cleanly on AVX-512 / scalar and merges with empty.
        let q_g4: Vec<f32> = (0..8 * 128)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.03)
            .collect();
        let blk_g4 = synth_q8_block(2, 128, 64, 99);
        let p_g4 = eng
            .attend_cold_blocks(
                8,
                2,
                128,
                1.0 / 128.0f32.sqrt(),
                &q_g4,
                &[Kv8ColdBlockRef {
                    valid_tokens: 64,
                    payload: &blk_g4,
                }],
            )
            .expect("g4 d128");
        let mut merged = Kv8CpuPartial::empty(8, 2, 128);
        merged.merge_from(&p_g4);
        assert_eq!(merged, p_g4);
        assert!(merged.finalize_output().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn cross_family_geometries_match_scalar_reference() {
        let geometries = [
            // SenseNova / Qwen3.5: G=4, D=256
            ("sensenova-g4-d256", 16usize, 4usize, 256usize, 20usize),
            // Flint: G=8, D=128
            ("flint-g8-d128", 32usize, 4usize, 128usize, 22usize),
            // Partial high half (5..=7): G=6, D=128
            ("partial-hi-g6-d128", 12usize, 2usize, 128usize, 20usize),
            // MiniCPM5: G=16, D=128 (exercises G > 8 chunking and 16-block L2 tiling)
            ("minicpm5-g16-d128", 32usize, 2usize, 128usize, 38usize),
            // Odd GQA ratio + tail token count: G=3, D=128
            ("odd-g3-d128", 6usize, 2usize, 128usize, 19usize),
            // Compact D=64 G=2
            ("compact-g2-d64", 4usize, 2usize, 64usize, 18usize),
        ];

        let scalar_1t = Kv8CpuAttnEngine::new_with_scalar_override(1, true).expect("scalar");
        let fast_4t = Kv8CpuAttnEngine::new(4).expect("fast 4t");

        for (label, n_head, n_kv_head, head_dim, n_blocks) in geometries {
            let scale = 1.0 / (head_dim as f32).sqrt();
            let base_dir: Vec<f32> = (0..head_dim)
                .map(|d| if d % 3 == 0 { 1.1 } else { -0.8 })
                .collect();
            let mut q = vec![0.0f32; n_head * head_dim];
            for h in 0..n_head {
                for d in 0..head_dim {
                    q[h * head_dim + d] = base_dir[d] * (1.0 + 0.025 * (h as f32));
                }
            }
            let mut payloads: Vec<(usize, Vec<u8>)> = (0..n_blocks)
                .map(|i| {
                    let vt = if i + 1 == n_blocks { 73 } else { 128 };
                    (vt, synth_q8_block(n_kv_head, head_dim, vt, 700 + i as u64))
                })
                .collect();
            plant_peak_key(
                &mut payloads[0].1,
                n_kv_head,
                head_dim,
                128,
                3,
                0.015,
                &base_dir,
            );
            plant_peak_key(
                &mut payloads[n_blocks / 2].1,
                n_kv_head,
                head_dim,
                128,
                61,
                0.022,
                &base_dir,
            );
            let refs: Vec<Kv8ColdBlockRef<'_>> = payloads
                .iter()
                .map(|(vt, p)| Kv8ColdBlockRef {
                    valid_tokens: *vt,
                    payload: p.as_slice(),
                })
                .collect();

            let p_scalar = scalar_1t
                .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &refs)
                .unwrap_or_else(|e| panic!("{label} scalar: {e:?}"));
            let p_fast = fast_4t
                .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &refs)
                .unwrap_or_else(|e| panic!("{label} fast: {e:?}"));

            let out_scalar = p_scalar.finalize_output();
            let out_fast = p_fast.finalize_output();
            let max_diff = out_scalar
                .iter()
                .zip(&out_fast)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 2e-5,
                "{label}: AVX-512 vs scalar output drift {max_diff} >= 2e-5"
            );
        }
    }

    #[test]
    #[ignore = "roofline microbenchmark for host DDR5 KV8 cold attention (run in --release)"]
    fn bench_kv8_cpu_attn_460k_roofline() {
        use std::time::Instant;
        let n_head = 16;
        let n_kv_head = 2;
        let head_dim = 256;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let n_blocks = 2564usize; // 328,192 cold tokens (exact Qwen3.6 460K single-layer cold set)
        let base_dir: Vec<f32> = (0..head_dim)
            .map(|d| if d % 3 == 0 { 1.2 } else { -0.9 })
            .collect();
        let mut q = vec![0.0f32; n_head * head_dim];
        for h in 0..n_head {
            for d in 0..head_dim {
                q[h * head_dim + d] = base_dir[d] * (1.0 + 0.03 * (h as f32));
            }
        }
        let mut payloads: Vec<Vec<u8>> = (0..n_blocks)
            .map(|i| synth_q8_block(n_kv_head, head_dim, 128, 1000 + i as u64))
            .collect();
        let uniform_refs: Vec<Kv8ColdBlockRef<'_>> = payloads
            .iter()
            .map(|p| Kv8ColdBlockRef {
                valid_tokens: 128,
                payload: p.as_slice(),
            })
            .collect();
        let total_kv_bytes = (n_blocks * payloads[0].len()) as f64;
        let total_k_bytes = total_kv_bytes * 0.5;
        let k_len = payloads[0].len() / 2;

        // Measure raw DDR5 sequential read ceiling over the exact K halves of all 2,564 blocks.
        let raw_pool = CpuPool::new(12, WaitPolicy::SpinThenPark(Duration::from_micros(200)))
            .expect("raw pool");
        let raw_iters = 10;
        let t_raw = Instant::now();
        for _ in 0..raw_iters {
            raw_pool.run(12, |tid| {
                let s = (tid * n_blocks) / 12;
                let e = ((tid + 1) * n_blocks) / 12;
                let mut acc = 0u64;
                for p in &payloads[s..e] {
                    let (chunks, _) = p[..k_len].as_chunks::<8>();
                    for c in chunks {
                        acc = acc.wrapping_add(u64::from_le_bytes(*c));
                    }
                }
                std::hint::black_box(acc);
            });
        }
        let raw_ms = t_raw.elapsed().as_secs_f64() * 1e3 / raw_iters as f64;
        let raw_gbps = (total_k_bytes / 1e9) / (raw_ms / 1e3);
        eprintln!(
            "ROOFLINE raw DDR5 read (K-only) threads=12: {raw_ms:6.2} ms/layer (10L={:6.1} ms) raw_bw={raw_gbps:5.2} GB/s",
            raw_ms * 10.0
        );

        for &threads in &[12usize, 16, 24] {
            let eng = Kv8CpuAttnEngine::new(threads).expect("eng");
            // Warmup
            let _ = eng
                .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &uniform_refs)
                .expect("warm");
            let t0 = Instant::now();
            let iters = 10;
            for _ in 0..iters {
                let p = eng
                    .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &uniform_refs)
                    .expect("run");
                std::hint::black_box(p.l[0]);
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let gbps = (total_kv_bytes / 1e9) / (ms / 1e3);
            eprintln!(
                "ROOFLINE uniform (0% V-skip) threads={threads:2}: {ms:6.2} ms/layer (10L={:6.1} ms) eff_kv_bw={gbps:5.2} GB/s",
                ms * 10.0
            );
        }

        // Plant attention sink at block 0 and distant needle at block 1800 -> ~99.9% V-skip.
        plant_peak_key(
            &mut payloads[0],
            n_kv_head,
            head_dim,
            128,
            1,
            0.015,
            &base_dir,
        );
        plant_peak_key(
            &mut payloads[1800],
            n_kv_head,
            head_dim,
            128,
            42,
            0.022,
            &base_dir,
        );
        let peaked_refs: Vec<Kv8ColdBlockRef<'_>> = payloads
            .iter()
            .map(|p| Kv8ColdBlockRef {
                valid_tokens: 128,
                payload: p.as_slice(),
            })
            .collect();

        for &threads in &[12usize, 16, 24] {
            let eng = Kv8CpuAttnEngine::new(threads).expect("eng");
            let _ = eng
                .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &peaked_refs)
                .expect("warm");
            let t0 = Instant::now();
            let iters = 10;
            for _ in 0..iters {
                let p = eng
                    .attend_cold_blocks(n_head, n_kv_head, head_dim, scale, &q, &peaked_refs)
                    .expect("run");
                std::hint::black_box(p.l[0]);
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let k_gbps = (total_k_bytes / 1e9) / (ms / 1e3);
            let kv_equiv_gbps = (total_kv_bytes / 1e9) / (ms / 1e3);
            eprintln!(
                "ROOFLINE peaked (V-skip ON)  threads={threads:2}: {ms:6.2} ms/layer (10L={:6.1} ms) k_bw={k_gbps:5.2} GB/s (kv_equiv={kv_equiv_gbps:5.2} GB/s)",
                ms * 10.0
            );
        }
    }
}
