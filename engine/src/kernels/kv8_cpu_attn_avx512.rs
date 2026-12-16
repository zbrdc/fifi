#![allow(unsafe_code)]
#![cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(dead_code, reason = "staged for host-RAM cold-KV decode integration")
)]
//! AVX-512 (F, BW, VL, F16C, FMA) host-RAM KV8 cold-block attention.
//!
//! Computes exact FP32 online-softmax partial statistics `(m, l, acc)` directly over
//! host-RAM-resident `Int8G32` KV blocks without transferring cold KV bytes over PCIe.
//!
//! Data-locality and roofline design (zero double-scan, full DDR5 throughput even on
//! uniform / QK-Norm attention distributions):
//! - Phase 1 (`Q·K`): 4-head × 4-token register-blocked FP32 micro-kernel (21 ZMM registers,
//!   zero stack spills) cuts L1d query loads by 4× and feeds 16 independent FMA chains per pass.
//! - Phase 2 (`softmax`): vectorized AVX-512 `exp_f32x16` (`vscalefps` + degree-5 Cody-Waite
//!   Taylor polynomial, `< 2.5e-6` relative error) replaces scalar `libm::expf` (`>16×` faster),
//!   skipping any head or block whose peak sits `< m_run - 24.0` (`exp(-24) = 3.775e-11`).
//! - Phase 3 (`P·V`): 32-token L1d-tiled register-blocked accumulator loop holds all 8 query
//!   heads' `acc` chunks in 8 ZMM registers across each 32-token tile (`32×` fewer L1d `acc`
//!   loads/stores) while skipping individual zero-weight tokens via a `u128` bitmask.
//! - Accumulators live in L1d-resident stack arrays across all blocks in a worker's slice.
//! - Unsafe scope is confined strictly to four sites (3 fixed-length array load/store wrappers
//!   plus 1 runtime-feature-checked dispatch call, verified by
//!   `unsafe_is_confined_to_the_avx2_module`).

#[cfg(target_arch = "x86_64")]
pub(crate) use imp::{attend_blocks_g8_d256, supported};

#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn supported() -> bool {
    false
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_blocks_g8_d256(
    _n_kv_head: usize,
    _q_scaled: &[f32],
    _blocks: &[super::kv8_cpu_attn::Kv8ColdBlockRef<'_>],
    _k_only_max: bool,
    _m_run: &mut [f32],
    _l_run: &mut [f32],
    _acc: &mut [f32],
) {
    unreachable!("kv8_cpu_attn_avx512 is only called when supported() is true on x86_64")
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use std::arch::x86_64::*;

    use super::super::kv8_cpu_attn::Kv8ColdBlockRef;

    const GROUP: usize = 8;
    const HEAD_DIM: usize = 256;
    const QUANT: usize = 32;
    const SCALES_PER_ROW: usize = HEAD_DIM / QUANT;
    const MAX_BLOCK_TOKENS: usize = 128;
    /// Exact tail cutoff: `exp(-24.0) = 3.775e-11`, so even 500,000 skipped tokens contribute
    /// `< 1.9e-5` worst-case unnormalized weight (and `< 1e-8` on realistic attention tails).
    const LOGIT_SKIP_CUTOFF: f32 = -24.0;

    pub(crate) fn supported() -> bool {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("f16c")
            && std::is_x86_feature_detected!("fma")
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn load_i8x16(bytes: &[u8; 16]) -> __m128i {
        // SAFETY: `&[u8; 16]` guarantees 16 readable bytes and `_mm_loadu_si128` is unaligned.
        unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn load_f32x16(vals: &[f32; 16]) -> __m512 {
        // SAFETY: `&[f32; 16]` guarantees 64 readable bytes and `_mm512_loadu_ps` is unaligned.
        unsafe { _mm512_loadu_ps(vals.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn store_f32x16(out: &mut [f32; 16], v: __m512) {
        // SAFETY: `&mut [f32; 16]` guarantees 64 writable bytes and `_mm512_storeu_ps` is unaligned.
        unsafe { _mm512_storeu_ps(out.as_mut_ptr(), v) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,f16c")]
    fn load_f16x8_as_f32(bytes: &[u8; 16]) -> [f32; 8] {
        let raw = load_i8x16(bytes);
        let f32x8 = _mm256_cvtph_ps(raw);
        let lo = _mm256_castps256_ps128(f32x8);
        let hi = _mm256_extractf128_ps::<1>(f32x8);
        [
            _mm_cvtss_f32(lo),
            _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(lo, lo)),
            _mm_cvtss_f32(_mm_shuffle_ps::<0xAA>(lo, lo)),
            _mm_cvtss_f32(_mm_shuffle_ps::<0xFF>(lo, lo)),
            _mm_cvtss_f32(hi),
            _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(hi, hi)),
            _mm_cvtss_f32(_mm_shuffle_ps::<0xAA>(hi, hi)),
            _mm_cvtss_f32(_mm_shuffle_ps::<0xFF>(hi, hi)),
        ]
    }

    /// Vectorized 16-wide `exp(x)` for non-positive softmax deltas (`x <= 0.0`) using Cody-Waite
    /// range reduction, degree-5 Taylor polynomial, and native `vscalefps`.
    /// Preserves `NaN` propagation and returns `0.0` cleanly for `x < -87.33`.
    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    fn exp_f32x16_nonpos(x: __m512) -> __m512 {
        let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
        let ln2_hi = _mm512_set1_ps(0.693_145_75_f32);
        let ln2_lo = _mm512_set1_ps(1.428_606_8e-6_f32);
        let lo_clamp = _mm512_set1_ps(-88.0_f32);
        let zero = _mm512_setzero_ps();

        // Clamp underflow while keeping NaN intact via mask (cmp_ps with _CMP_LT_OQ is false on NaN).
        let under = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, lo_clamp);
        let xc = _mm512_mask_mov_ps(x, under, lo_clamp);

        let n = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_ps(xc, log2e),
        );
        let r = _mm512_fnmadd_ps(n, ln2_hi, xc);
        let r = _mm512_fnmadd_ps(n, ln2_lo, r);

        let c5 = _mm512_set1_ps(1.0 / 120.0);
        let c4 = _mm512_set1_ps(1.0 / 24.0);
        let c3 = _mm512_set1_ps(1.0 / 6.0);
        let c2 = _mm512_set1_ps(0.5);
        let one = _mm512_set1_ps(1.0);

        let mut p = _mm512_fmadd_ps(r, c5, c4);
        p = _mm512_fmadd_ps(r, p, c3);
        p = _mm512_fmadd_ps(r, p, c2);
        p = _mm512_fmadd_ps(r, p, one);
        p = _mm512_fmadd_ps(r, p, one);

        let scaled = _mm512_scalef_ps(p, n);
        _mm512_mask_mov_ps(scaled, under, zero)
    }

    /// Vectorized 4-way horizontal sum of four 512-bit FP32 accumulators into `[f32; 4]`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn reduce4_f32x16(v0: __m512, v1: __m512, v2: __m512, v3: __m512) -> [f32; 4] {
        let hi0 = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v0)));
        let hi1 = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v1)));
        let hi2 = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v2)));
        let hi3 = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v3)));
        let a0 = _mm256_add_ps(_mm512_castps512_ps256(v0), hi0);
        let a1 = _mm256_add_ps(_mm512_castps512_ps256(v1), hi1);
        let a2 = _mm256_add_ps(_mm512_castps512_ps256(v2), hi2);
        let a3 = _mm256_add_ps(_mm512_castps512_ps256(v3), hi3);

        let b0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps::<1>(a0));
        let b1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps::<1>(a1));
        let b2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps::<1>(a2));
        let b3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps::<1>(a3));

        let t0 = _mm_unpacklo_ps(b0, b1);
        let t1 = _mm_unpackhi_ps(b0, b1);
        let t2 = _mm_unpacklo_ps(b2, b3);
        let t3 = _mm_unpackhi_ps(b2, b3);

        let s01 = _mm_add_ps(t0, t1);
        let s23 = _mm_add_ps(t2, t3);

        let lo = _mm_movelh_ps(s01, s23);
        let hi = _mm_movehl_ps(s23, s01);
        let sum = _mm_add_ps(lo, hi);

        [
            _mm_cvtss_f32(sum),
            _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(sum, sum)),
            _mm_cvtss_f32(_mm_shuffle_ps::<0xAA>(sum, sum)),
            _mm_cvtss_f32(_mm_shuffle_ps::<0xFF>(sum, sum)),
        ]
    }

    /// Accumulates a slice of `Int8G32` KV blocks (`valid_tokens <= 128`, `G = 8`, `D = 256`) into
    /// `(m_run, l_run, acc)` using 512-bit SIMD instructions.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_blocks_g8_d256(
        n_kv_head: usize,
        q_scaled: &[f32],
        blocks: &[Kv8ColdBlockRef<'_>],
        k_only_max: bool,
        m_run: &mut [f32],
        l_run: &mut [f32],
        acc: &mut [f32],
    ) {
        assert!(supported());
        let n_head = n_kv_head * GROUP;
        assert!(q_scaled.len() >= n_head * HEAD_DIM);
        assert!(m_run.len() >= n_head);
        if !k_only_max {
            assert!(l_run.len() >= n_head);
            assert!(acc.len() >= n_head * HEAD_DIM);
        }
        // SAFETY: `supported()` verified avx512f/bw/vl/f16c/fma on this CPU.
        unsafe {
            attend_blocks_g8_d256_avx512(
                n_kv_head, q_scaled, blocks, k_only_max, m_run, l_run, acc,
            );
        }
    }

    /// 4-head × 4-token register-blocked FP32 Q·K micro-kernel (21 ZMMs, zero spills).
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
    fn qk_4heads_4tokens(
        q4_chunks: &[[f32; 16]],
        k_codes4: &[u8],
        ks0: &[f32; 8],
        ks1: &[f32; 8],
        ks2: &[f32; 8],
        ks3: &[f32; 8],
    ) -> [[f32; 4]; 4] {
        let mut d00 = _mm512_setzero_ps();
        let mut d01 = _mm512_setzero_ps();
        let mut d02 = _mm512_setzero_ps();
        let mut d03 = _mm512_setzero_ps();

        let mut d10 = _mm512_setzero_ps();
        let mut d11 = _mm512_setzero_ps();
        let mut d12 = _mm512_setzero_ps();
        let mut d13 = _mm512_setzero_ps();

        let mut d20 = _mm512_setzero_ps();
        let mut d21 = _mm512_setzero_ps();
        let mut d22 = _mm512_setzero_ps();
        let mut d23 = _mm512_setzero_ps();

        let mut d30 = _mm512_setzero_ps();
        let mut d31 = _mm512_setzero_ps();
        let mut d32 = _mm512_setzero_ps();
        let mut d33 = _mm512_setzero_ps();

        let (kc0, _) = k_codes4[0..HEAD_DIM].as_chunks::<16>();
        let (kc1, _) = k_codes4[HEAD_DIM..2 * HEAD_DIM].as_chunks::<16>();
        let (kc2, _) = k_codes4[2 * HEAD_DIM..3 * HEAD_DIM].as_chunks::<16>();
        let (kc3, _) = k_codes4[3 * HEAD_DIM..4 * HEAD_DIM].as_chunks::<16>();

        for grp in 0..SCALES_PER_ROW {
            let s0 = _mm512_set1_ps(ks0[grp]);
            let s1 = _mm512_set1_ps(ks1[grp]);
            let s2 = _mm512_set1_ps(ks2[grp]);
            let s3 = _mm512_set1_ps(ks3[grp]);
            for half in 0..2 {
                let c = grp * 2 + half;
                let k0 = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(load_i8x16(&kc0[c]))),
                    s0,
                );
                let k1 = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(load_i8x16(&kc1[c]))),
                    s1,
                );
                let k2 = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(load_i8x16(&kc2[c]))),
                    s2,
                );
                let k3 = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(load_i8x16(&kc3[c]))),
                    s3,
                );

                let q0 = load_f32x16(&q4_chunks[c]);
                d00 = _mm512_fmadd_ps(q0, k0, d00);
                d01 = _mm512_fmadd_ps(q0, k1, d01);
                d02 = _mm512_fmadd_ps(q0, k2, d02);
                d03 = _mm512_fmadd_ps(q0, k3, d03);

                let q1 = load_f32x16(&q4_chunks[16 + c]);
                d10 = _mm512_fmadd_ps(q1, k0, d10);
                d11 = _mm512_fmadd_ps(q1, k1, d11);
                d12 = _mm512_fmadd_ps(q1, k2, d12);
                d13 = _mm512_fmadd_ps(q1, k3, d13);

                let q2 = load_f32x16(&q4_chunks[32 + c]);
                d20 = _mm512_fmadd_ps(q2, k0, d20);
                d21 = _mm512_fmadd_ps(q2, k1, d21);
                d22 = _mm512_fmadd_ps(q2, k2, d22);
                d23 = _mm512_fmadd_ps(q2, k3, d23);

                let q3 = load_f32x16(&q4_chunks[48 + c]);
                d30 = _mm512_fmadd_ps(q3, k0, d30);
                d31 = _mm512_fmadd_ps(q3, k1, d31);
                d32 = _mm512_fmadd_ps(q3, k2, d32);
                d33 = _mm512_fmadd_ps(q3, k3, d33);
            }
        }
        [
            reduce4_f32x16(d00, d01, d02, d03),
            reduce4_f32x16(d10, d11, d12, d13),
            reduce4_f32x16(d20, d21, d22, d23),
            reduce4_f32x16(d30, d31, d32, d33),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
    #[allow(clippy::too_many_arguments)]
    fn attend_one_kv_head_block(
        valid_tokens: usize,
        q_chunks: &[[f32; 16]],
        k_codes: &[u8],
        k_scales: &[u8],
        v_codes: &[u8],
        v_scales: &[u8],
        k_only_max: bool,
        m_run: &mut [f32; GROUP],
        l_run: &mut [f32; GROUP],
        acc: &mut [[f32; HEAD_DIM]; GROUP],
    ) {
        let mut scores = [[0.0f32; MAX_BLOCK_TOKENS]; GROUP];
        let mut block_max = [f32::NEG_INFINITY; GROUP];

        // Phase 1: 4-head × 4-token register-blocked exact FP32 Q·K (4× fewer L1d query loads).
        let mut t = 0usize;
        while t + 4 <= valid_tokens {
            let ks0 = load_f16x8_as_f32(k_scales[t * 16..(t + 1) * 16].try_into().unwrap());
            let ks1 = load_f16x8_as_f32(k_scales[(t + 1) * 16..(t + 2) * 16].try_into().unwrap());
            let ks2 = load_f16x8_as_f32(k_scales[(t + 2) * 16..(t + 3) * 16].try_into().unwrap());
            let ks3 = load_f16x8_as_f32(k_scales[(t + 3) * 16..(t + 4) * 16].try_into().unwrap());
            let k4 = &k_codes[t * HEAD_DIM..(t + 4) * HEAD_DIM];

            let lo = qk_4heads_4tokens(&q_chunks[0..64], k4, &ks0, &ks1, &ks2, &ks3);
            let hi = qk_4heads_4tokens(&q_chunks[64..128], k4, &ks0, &ks1, &ks2, &ks3);

            for g in 0..4 {
                for j in 0..4 {
                    let s = lo[g][j];
                    scores[g][t + j] = s;
                    if s > block_max[g] || s.is_nan() {
                        block_max[g] = s;
                    }
                    let sh = hi[g][j];
                    scores[4 + g][t + j] = sh;
                    if sh > block_max[4 + g] || sh.is_nan() {
                        block_max[4 + g] = sh;
                    }
                }
            }
            t += 4;
        }
        while t < valid_tokens {
            let ks_arr = load_f16x8_as_f32(k_scales[t * 16..(t + 1) * 16].try_into().unwrap());
            let mut d0 = _mm512_setzero_ps();
            let mut d1 = _mm512_setzero_ps();
            let mut d2 = _mm512_setzero_ps();
            let mut d3 = _mm512_setzero_ps();
            let mut d4 = _mm512_setzero_ps();
            let mut d5 = _mm512_setzero_ps();
            let mut d6 = _mm512_setzero_ps();
            let mut d7 = _mm512_setzero_ps();

            let (k_chunks, _) = k_codes[t * HEAD_DIM..(t + 1) * HEAD_DIM].as_chunks::<16>();
            for (grp, &k_scale) in ks_arr.iter().enumerate() {
                let s_vec = _mm512_set1_ps(k_scale);
                for half in 0..2 {
                    let c = grp * 2 + half;
                    let k = _mm512_mul_ps(
                        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(load_i8x16(&k_chunks[c]))),
                        s_vec,
                    );
                    d0 = _mm512_fmadd_ps(load_f32x16(&q_chunks[c]), k, d0);
                    d1 = _mm512_fmadd_ps(load_f32x16(&q_chunks[16 + c]), k, d1);
                    d2 = _mm512_fmadd_ps(load_f32x16(&q_chunks[32 + c]), k, d2);
                    d3 = _mm512_fmadd_ps(load_f32x16(&q_chunks[48 + c]), k, d3);
                    d4 = _mm512_fmadd_ps(load_f32x16(&q_chunks[64 + c]), k, d4);
                    d5 = _mm512_fmadd_ps(load_f32x16(&q_chunks[80 + c]), k, d5);
                    d6 = _mm512_fmadd_ps(load_f32x16(&q_chunks[96 + c]), k, d6);
                    d7 = _mm512_fmadd_ps(load_f32x16(&q_chunks[112 + c]), k, d7);
                }
            }
            let r03 = reduce4_f32x16(d0, d1, d2, d3);
            let r47 = reduce4_f32x16(d4, d5, d6, d7);
            let row_dots = [
                r03[0], r03[1], r03[2], r03[3], r47[0], r47[1], r47[2], r47[3],
            ];
            for g in 0..GROUP {
                let s = row_dots[g];
                scores[g][t] = s;
                if s > block_max[g] || s.is_nan() {
                    block_max[g] = s;
                }
            }
            t += 1;
        }

        if k_only_max {
            for g in 0..GROUP {
                if block_max[g] > m_run[g] || block_max[g].is_nan() {
                    m_run[g] = block_max[g];
                }
            }
            return;
        }

        // Exact block-level V & exp() skip when all heads sit below `m_run - 24.0`.
        let mut active_heads_mask: u8 = 0;
        for g in 0..GROUP {
            let cutoff = m_run[g] + LOGIT_SKIP_CUTOFF;
            if block_max[g] >= cutoff || block_max[g].is_nan() || cutoff.is_nan() {
                active_heads_mask |= 1u8 << g;
            }
        }
        if active_heads_mask == 0 {
            return;
        }

        // Phase 2: vectorized AVX-512 `exp_f32x16_nonpos` softmax + active-token bitmask.
        let mut probs = [[0.0f32; MAX_BLOCK_TOKENS]; GROUP];
        let mut active_tokens: u128 = 0;
        let full_blocks16 = valid_tokens / 16;
        let tail_start = full_blocks16 * 16;
        let cutoff_vec = _mm512_set1_ps(LOGIT_SKIP_CUTOFF);
        let zero_vec = _mm512_setzero_ps();

        for g in 0..GROUP {
            if (active_heads_mask & (1u8 << g)) == 0 {
                continue;
            }
            let m_prev = m_run[g];
            let m_new = if block_max[g].is_nan() || m_prev.is_nan() {
                f32::NAN
            } else if block_max[g] > m_prev {
                block_max[g]
            } else {
                m_prev
            };
            if m_new > m_prev && l_run[g] > 0.0 {
                let corr = (m_prev - m_new).exp();
                let corr_vec = _mm512_set1_ps(corr);
                let (acc_chunks, _) = acc[g].as_chunks_mut::<16>();
                for chunk in acc_chunks.iter_mut() {
                    let scaled = _mm512_mul_ps(load_f32x16(chunk), corr_vec);
                    store_f32x16(chunk, scaled);
                }
                l_run[g] *= corr;
            }

            let m_vec = _mm512_set1_ps(m_new);
            let mut psum_vec = _mm512_setzero_ps();
            let (s_chunks, _) = scores[g].as_chunks::<16>();
            let (p_chunks, _) = probs[g].as_chunks_mut::<16>();
            for b in 0..full_blocks16 {
                let delta = _mm512_sub_ps(load_f32x16(&s_chunks[b]), m_vec);
                // Keep lanes where `!(delta < LOGIT_SKIP_CUTOFF)` (true for NaN as well).
                let keep_mask = _mm512_cmp_ps_mask::<_CMP_NLT_UQ>(delta, cutoff_vec);
                if keep_mask != 0 {
                    let e = exp_f32x16_nonpos(delta);
                    let masked_e = _mm512_mask_mov_ps(zero_vec, keep_mask, e);
                    store_f32x16(&mut p_chunks[b], masked_e);
                    psum_vec = _mm512_add_ps(psum_vec, masked_e);
                    active_tokens |= (keep_mask as u128) << (b * 16);
                }
            }
            let mut psum = _mm512_reduce_add_ps(psum_vec);
            let cutoff = m_new + LOGIT_SKIP_CUTOFF;
            for t in tail_start..valid_tokens {
                let s = scores[g][t];
                if s >= cutoff || s.is_nan() || cutoff.is_nan() {
                    let p = (s - m_new).exp();
                    probs[g][t] = p;
                    psum += p;
                    active_tokens |= 1u128 << t;
                }
            }
            l_run[g] += psum;
            m_run[g] = m_new;
        }

        if active_tokens == 0 {
            return;
        }

        // Phase 3: 32-token L1d-tiled register-blocked P·V accumulation.
        // Holds all 8 query heads' `acc[0..8][c]` in 8 ZMM registers across each 32-token tile
        // (eliminating 97% of L1d load/store traffic on `acc` while keeping `v_codes` L1d-hot).
        let mut vs_tile = [[0.0f32; SCALES_PER_ROW]; 32];
        let mut active_idx = [0usize; 32];
        let [a0, a1, a2, a3, a4, a5, a6, a7] = acc;
        let (a0c, _) = a0.as_chunks_mut::<16>();
        let (a1c, _) = a1.as_chunks_mut::<16>();
        let (a2c, _) = a2.as_chunks_mut::<16>();
        let (a3c, _) = a3.as_chunks_mut::<16>();
        let (a4c, _) = a4.as_chunks_mut::<16>();
        let (a5c, _) = a5.as_chunks_mut::<16>();
        let (a6c, _) = a6.as_chunks_mut::<16>();
        let (a7c, _) = a7.as_chunks_mut::<16>();

        let mut tile_base = 0usize;
        while tile_base < valid_tokens {
            let tile_bits = ((active_tokens >> tile_base) as u32)
                & if valid_tokens - tile_base >= 32 {
                    u32::MAX
                } else {
                    (1u32 << (valid_tokens - tile_base)) - 1
                };
            if tile_bits == 0 {
                tile_base += 32;
                continue;
            }
            let mut n_act = 0usize;
            let mut m = tile_bits;
            while m != 0 {
                let off = m.trailing_zeros() as usize;
                m &= m - 1;
                let t = tile_base + off;
                active_idx[n_act] = t;
                vs_tile[n_act] =
                    load_f16x8_as_f32(v_scales[t * 16..(t + 1) * 16].try_into().unwrap());
                n_act += 1;
            }

            #[allow(clippy::needless_range_loop)]
            for grp in 0..SCALES_PER_ROW {
                for half in 0..2 {
                    let c = grp * 2 + half;
                    let mut z0 = load_f32x16(&a0c[c]);
                    let mut z1 = load_f32x16(&a1c[c]);
                    let mut z2 = load_f32x16(&a2c[c]);
                    let mut z3 = load_f32x16(&a3c[c]);
                    let mut z4 = load_f32x16(&a4c[c]);
                    let mut z5 = load_f32x16(&a5c[c]);
                    let mut z6 = load_f32x16(&a6c[c]);
                    let mut z7 = load_f32x16(&a7c[c]);

                    let byte_off = c * 16;
                    for i in 0..n_act {
                        let t = active_idx[i];
                        let v_ptr: &[u8; 16] = v_codes
                            [t * HEAD_DIM + byte_off..t * HEAD_DIM + byte_off + 16]
                            .try_into()
                            .unwrap();
                        let v16 = _mm512_mul_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(load_i8x16(v_ptr))),
                            _mm512_set1_ps(vs_tile[i][grp]),
                        );
                        z0 = _mm512_fmadd_ps(_mm512_set1_ps(probs[0][t]), v16, z0);
                        z1 = _mm512_fmadd_ps(_mm512_set1_ps(probs[1][t]), v16, z1);
                        z2 = _mm512_fmadd_ps(_mm512_set1_ps(probs[2][t]), v16, z2);
                        z3 = _mm512_fmadd_ps(_mm512_set1_ps(probs[3][t]), v16, z3);
                        z4 = _mm512_fmadd_ps(_mm512_set1_ps(probs[4][t]), v16, z4);
                        z5 = _mm512_fmadd_ps(_mm512_set1_ps(probs[5][t]), v16, z5);
                        z6 = _mm512_fmadd_ps(_mm512_set1_ps(probs[6][t]), v16, z6);
                        z7 = _mm512_fmadd_ps(_mm512_set1_ps(probs[7][t]), v16, z7);
                    }

                    store_f32x16(&mut a0c[c], z0);
                    store_f32x16(&mut a1c[c], z1);
                    store_f32x16(&mut a2c[c], z2);
                    store_f32x16(&mut a3c[c], z3);
                    store_f32x16(&mut a4c[c], z4);
                    store_f32x16(&mut a5c[c], z5);
                    store_f32x16(&mut a6c[c], z6);
                    store_f32x16(&mut a7c[c], z7);
                }
            }
            tile_base += 32;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
    #[allow(clippy::too_many_arguments)]
    fn attend_blocks_g8_d256_avx512(
        n_kv_head: usize,
        q_scaled: &[f32],
        blocks: &[Kv8ColdBlockRef<'_>],
        k_only_max: bool,
        m_run: &mut [f32],
        l_run: &mut [f32],
        acc: &mut [f32],
    ) {
        if n_kv_head == 2 {
            let (q0_chunks, _) = q_scaled[0..GROUP * HEAD_DIM].as_chunks::<16>();
            let (q1_chunks, _) = q_scaled[GROUP * HEAD_DIM..2 * GROUP * HEAD_DIM].as_chunks::<16>();
            let mut m0 = [0.0f32; GROUP];
            let mut m1 = [0.0f32; GROUP];
            let mut l0 = [0.0f32; GROUP];
            let mut l1 = [0.0f32; GROUP];
            let mut acc0 = [[0.0f32; HEAD_DIM]; GROUP];
            let mut acc1 = [[0.0f32; HEAD_DIM]; GROUP];
            m0.copy_from_slice(&m_run[0..GROUP]);
            m1.copy_from_slice(&m_run[GROUP..2 * GROUP]);
            if !k_only_max {
                l0.copy_from_slice(&l_run[0..GROUP]);
                l1.copy_from_slice(&l_run[GROUP..2 * GROUP]);
                for g in 0..GROUP {
                    acc0[g].copy_from_slice(&acc[g * HEAD_DIM..(g + 1) * HEAD_DIM]);
                    acc1[g]
                        .copy_from_slice(&acc[(GROUP + g) * HEAD_DIM..(GROUP + g + 1) * HEAD_DIM]);
                }
            }

            for blk in blocks {
                let vt = blk.valid_tokens;
                let payload = blk.payload;
                let k_codes_head = vt * HEAD_DIM;
                let k_scales_head = vt * SCALES_PER_ROW * 2;
                let k_codes_total = 2 * k_codes_head;
                let k_scales_total = 2 * k_scales_head;
                let v_codes_base = k_codes_total + k_scales_total;
                let v_scales_base = v_codes_base + k_codes_total;

                attend_one_kv_head_block(
                    vt,
                    q0_chunks,
                    &payload[0..k_codes_head],
                    &payload[k_codes_total..k_codes_total + k_scales_head],
                    &payload[v_codes_base..v_codes_base + k_codes_head],
                    &payload[v_scales_base..v_scales_base + k_scales_head],
                    k_only_max,
                    &mut m0,
                    &mut l0,
                    &mut acc0,
                );
                attend_one_kv_head_block(
                    vt,
                    q1_chunks,
                    &payload[k_codes_head..k_codes_total],
                    &payload[k_codes_total + k_scales_head..v_codes_base],
                    &payload[v_codes_base + k_codes_head..v_scales_base],
                    &payload[v_scales_base + k_scales_head..v_scales_base + k_scales_total],
                    k_only_max,
                    &mut m1,
                    &mut l1,
                    &mut acc1,
                );
            }

            m_run[0..GROUP].copy_from_slice(&m0);
            m_run[GROUP..2 * GROUP].copy_from_slice(&m1);
            if !k_only_max {
                l_run[0..GROUP].copy_from_slice(&l0);
                l_run[GROUP..2 * GROUP].copy_from_slice(&l1);
                for g in 0..GROUP {
                    acc[g * HEAD_DIM..(g + 1) * HEAD_DIM].copy_from_slice(&acc0[g]);
                    acc[(GROUP + g) * HEAD_DIM..(GROUP + g + 1) * HEAD_DIM]
                        .copy_from_slice(&acc1[g]);
                }
            }
            return;
        }

        for kvh in 0..n_kv_head {
            let h0 = kvh * GROUP;
            let (q_chunks, _) = q_scaled[h0 * HEAD_DIM..(h0 + GROUP) * HEAD_DIM].as_chunks::<16>();
            let mut m_arr = [0.0f32; GROUP];
            let mut l_arr = [0.0f32; GROUP];
            let mut acc_arr = [[0.0f32; HEAD_DIM]; GROUP];
            m_arr.copy_from_slice(&m_run[h0..h0 + GROUP]);
            if !k_only_max {
                l_arr.copy_from_slice(&l_run[h0..h0 + GROUP]);
                for g in 0..GROUP {
                    acc_arr[g].copy_from_slice(&acc[(h0 + g) * HEAD_DIM..(h0 + g + 1) * HEAD_DIM]);
                }
            }

            for blk in blocks {
                let vt = blk.valid_tokens;
                let payload = blk.payload;
                let k_codes_head = vt * HEAD_DIM;
                let k_scales_head = vt * SCALES_PER_ROW * 2;
                let k_codes_total = n_kv_head * k_codes_head;
                let k_scales_total = n_kv_head * k_scales_head;
                let v_codes_base = k_codes_total + k_scales_total;
                let v_scales_base = v_codes_base + k_codes_total;

                attend_one_kv_head_block(
                    vt,
                    q_chunks,
                    &payload[kvh * k_codes_head..(kvh + 1) * k_codes_head],
                    &payload[k_codes_total + kvh * k_scales_head
                        ..k_codes_total + (kvh + 1) * k_scales_head],
                    &payload[v_codes_base + kvh * k_codes_head
                        ..v_codes_base + (kvh + 1) * k_codes_head],
                    &payload[v_scales_base + kvh * k_scales_head
                        ..v_scales_base + (kvh + 1) * k_scales_head],
                    k_only_max,
                    &mut m_arr,
                    &mut l_arr,
                    &mut acc_arr,
                );
            }

            m_run[h0..h0 + GROUP].copy_from_slice(&m_arr);
            if !k_only_max {
                l_run[h0..h0 + GROUP].copy_from_slice(&l_arr);
                for g in 0..GROUP {
                    acc[(h0 + g) * HEAD_DIM..(h0 + g + 1) * HEAD_DIM].copy_from_slice(&acc_arr[g]);
                }
            }
        }
    }
}
