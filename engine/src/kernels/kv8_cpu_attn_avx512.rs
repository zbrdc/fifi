#![allow(unsafe_code)]
#![cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(dead_code, reason = "staged for host-RAM cold-KV decode integration")
)]
//! AVX-512 (F, BW, VL, F16C, FMA) host-RAM KV8 cold-block attention.
//!
//! Computes exact FP32 online-softmax partial statistics `(m, l, acc)` directly over
//! host-RAM-resident `Int8G32` KV blocks without transferring cold KV bytes over PCIe. The
//! module supports all power-of-two head dimensions `D in {64, 128, 256}` and arbitrary GQA
//! ratios `G >= 1` (partitioned into register-blocked chunks of up to 8 query heads).
//! Thus Qwen3.5/3.6, SenseNova, Flint, MiniCPM5, Nemotron, and other shared-KV families share
//! one vectorized implementation.
//!
//! Data-locality and roofline design (zero double-scan, full DDR5 throughput even on uniform /
//! QK-Norm attention distributions):
//! - Phase 1 (`Q·K`): register-blocked 4-head × 4-token FP32 micro-kernel (<= 21 ZMMs, zero stack
//!   spills) cuts L1d query loads by 4× and feeds independent FMA chains per pass.
//! - Phase 2 (`softmax`): vectorized AVX-512 `exp_f32x16` (`vscalefps` + degree-5 Cody-Waite Taylor
//!   polynomial, `< 2.5e-6` relative error) replaces scalar `libm::expf`, skipping any head
//!   or block whose peak sits `< m_run - 24.0` (`exp(-24) = 3.775e-11`).
//! - Phase 3 (`P·V`): 32-token L1d-tiled register-blocked accumulator loop holds all active query
//!   heads' `acc` chunks in ZMM registers across each 32-token tile. The loop skips zero-weight
//!   tokens via a `u128` bitmask.
//! - Unsafe scope is strictly confined and bounded by `unsafe_is_confined_to_the_avx2_module`.

#[cfg(target_arch = "x86_64")]
pub(crate) use imp::{attend_blocks, supported};

#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn supported() -> bool {
    false
}

#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_blocks(
    _n_kv_head: usize,
    _gqa: usize,
    _head_dim: usize,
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

    const MAX_CHUNK_G: usize = 8;
    const QUANT: usize = 32;
    const MAX_BLOCK_TOKENS: usize = 128;
    /// L2/L1-friendly block tile size for a KV head that serves `G > 8` query heads
    /// (`e.g. G = 16`).
    const MULTI_PASS_BLOCK_TILE: usize = 16;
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

    #[inline]
    #[target_feature(enable = "avx512f,f16c")]
    fn load_f16_scales<const SCALES_PER_ROW: usize>(bytes: &[u8]) -> [f32; SCALES_PER_ROW] {
        let need = SCALES_PER_ROW * 2;
        const { assert!(MAX_BLOCK_TOKENS == 128) };
        let full = if need == 16 {
            load_f16x8_as_f32(bytes[..16].try_into().unwrap())
        } else {
            let mut raw = [0u8; 16];
            raw[..need].copy_from_slice(&bytes[..need]);
            load_f16x8_as_f32(&raw)
        };
        let mut out = [0.0f32; SCALES_PER_ROW];
        out.copy_from_slice(&full[..SCALES_PER_ROW]);
        out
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

    /// Accumulates a slice of `Int8G32` KV blocks (`valid_tokens <= 128`, `D in {64, 128, 256}`,
    /// arbitrary `gqa >= 1`) into `(m_run, l_run, acc)` using 512-bit SIMD instructions.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_blocks(
        n_kv_head: usize,
        gqa: usize,
        head_dim: usize,
        q_scaled: &[f32],
        blocks: &[Kv8ColdBlockRef<'_>],
        k_only_max: bool,
        m_run: &mut [f32],
        l_run: &mut [f32],
        acc: &mut [f32],
    ) {
        assert!(supported());
        assert!(gqa >= 1);
        match head_dim {
            64 => attend_blocks_dim::<64, 2>(
                n_kv_head, gqa, q_scaled, blocks, k_only_max, m_run, l_run, acc,
            ),
            128 => attend_blocks_dim::<128, 4>(
                n_kv_head, gqa, q_scaled, blocks, k_only_max, m_run, l_run, acc,
            ),
            256 => attend_blocks_dim::<256, 8>(
                n_kv_head, gqa, q_scaled, blocks, k_only_max, m_run, l_run, acc,
            ),
            _ => unreachable!(
                "kv8_cpu_attn_avx512 supports head_dim in {{64, 128, 256}}, got {head_dim}"
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_blocks_dim<const HEAD_DIM: usize, const SCALES_PER_ROW: usize>(
        n_kv_head: usize,
        gqa: usize,
        q_scaled: &[f32],
        blocks: &[Kv8ColdBlockRef<'_>],
        k_only_max: bool,
        m_run: &mut [f32],
        l_run: &mut [f32],
        acc: &mut [f32],
    ) {
        const {
            assert!(HEAD_DIM == SCALES_PER_ROW * QUANT);
            assert!(HEAD_DIM.is_multiple_of(16));
        }
        let n_head = n_kv_head * gqa;
        assert!(q_scaled.len() >= n_head * HEAD_DIM);
        assert!(m_run.len() >= n_head);
        if !k_only_max {
            assert!(l_run.len() >= n_head);
            assert!(acc.len() >= n_head * HEAD_DIM);
        }
        // SAFETY: `supported()` verified avx512f/bw/vl/f16c/fma on this CPU.
        unsafe {
            attend_blocks_dim_avx512::<HEAD_DIM, SCALES_PER_ROW>(
                n_kv_head, gqa, q_scaled, blocks, k_only_max, m_run, l_run, acc,
            );
        }
    }

    /// 4-head × 4-token register-blocked FP32 Q·K micro-kernel (<= 21 ZMMs, zero spills).
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
    fn qk_4heads_4tokens<const HEAD_DIM: usize, const SCALES_PER_ROW: usize>(
        q_heads: [&[[f32; 16]]; 4],
        k_codes4: &[u8],
        ks0: &[f32; SCALES_PER_ROW],
        ks1: &[f32; SCALES_PER_ROW],
        ks2: &[f32; SCALES_PER_ROW],
        ks3: &[f32; SCALES_PER_ROW],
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

                let q0 = load_f32x16(&q_heads[0][c]);
                d00 = _mm512_fmadd_ps(q0, k0, d00);
                d01 = _mm512_fmadd_ps(q0, k1, d01);
                d02 = _mm512_fmadd_ps(q0, k2, d02);
                d03 = _mm512_fmadd_ps(q0, k3, d03);

                let q1 = load_f32x16(&q_heads[1][c]);
                d10 = _mm512_fmadd_ps(q1, k0, d10);
                d11 = _mm512_fmadd_ps(q1, k1, d11);
                d12 = _mm512_fmadd_ps(q1, k2, d12);
                d13 = _mm512_fmadd_ps(q1, k3, d13);

                let q2 = load_f32x16(&q_heads[2][c]);
                d20 = _mm512_fmadd_ps(q2, k0, d20);
                d21 = _mm512_fmadd_ps(q2, k1, d21);
                d22 = _mm512_fmadd_ps(q2, k2, d22);
                d23 = _mm512_fmadd_ps(q2, k3, d23);

                let q3 = load_f32x16(&q_heads[3][c]);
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
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
    fn qk_4heads_1token<const SCALES_PER_ROW: usize>(
        q_heads: [&[[f32; 16]]; 4],
        k_chunks: &[[u8; 16]],
        ks: &[f32; SCALES_PER_ROW],
    ) -> [f32; 4] {
        let mut d0 = _mm512_setzero_ps();
        let mut d1 = _mm512_setzero_ps();
        let mut d2 = _mm512_setzero_ps();
        let mut d3 = _mm512_setzero_ps();
        for (grp, &k_scale) in ks.iter().enumerate() {
            let s_vec = _mm512_set1_ps(k_scale);
            for half in 0..2 {
                let c = grp * 2 + half;
                let k = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(load_i8x16(&k_chunks[c]))),
                    s_vec,
                );
                d0 = _mm512_fmadd_ps(load_f32x16(&q_heads[0][c]), k, d0);
                d1 = _mm512_fmadd_ps(load_f32x16(&q_heads[1][c]), k, d1);
                d2 = _mm512_fmadd_ps(load_f32x16(&q_heads[2][c]), k, d2);
                d3 = _mm512_fmadd_ps(load_f32x16(&q_heads[3][c]), k, d3);
            }
        }
        reduce4_f32x16(d0, d1, d2, d3)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
    #[allow(clippy::too_many_arguments)]
    fn pv_accumulate_tile<
        const HEAD_DIM: usize,
        const SCALES_PER_ROW: usize,
        const EIGHT_HEADS: bool,
    >(
        n_act: usize,
        active_idx: &[usize; 32],
        vs_tile: &[[f32; SCALES_PER_ROW]; 32],
        v_codes: &[u8],
        probs: &[[f32; MAX_BLOCK_TOKENS]; MAX_CHUNK_G],
        acc: &mut [[f32; HEAD_DIM]; MAX_CHUNK_G],
    ) {
        let [a0, a1, a2, a3, a4, a5, a6, a7] = acc;
        let (a0c, _) = a0.as_chunks_mut::<16>();
        let (a1c, _) = a1.as_chunks_mut::<16>();
        let (a2c, _) = a2.as_chunks_mut::<16>();
        let (a3c, _) = a3.as_chunks_mut::<16>();
        let (a4c, _) = a4.as_chunks_mut::<16>();
        let (a5c, _) = a5.as_chunks_mut::<16>();
        let (a6c, _) = a6.as_chunks_mut::<16>();
        let (a7c, _) = a7.as_chunks_mut::<16>();

        #[allow(clippy::needless_range_loop)]
        for grp in 0..SCALES_PER_ROW {
            for half in 0..2 {
                let c = grp * 2 + half;
                let mut z0 = load_f32x16(&a0c[c]);
                let mut z1 = load_f32x16(&a1c[c]);
                let mut z2 = load_f32x16(&a2c[c]);
                let mut z3 = load_f32x16(&a3c[c]);
                let (mut z4, mut z5, mut z6, mut z7) = if EIGHT_HEADS {
                    (
                        load_f32x16(&a4c[c]),
                        load_f32x16(&a5c[c]),
                        load_f32x16(&a6c[c]),
                        load_f32x16(&a7c[c]),
                    )
                } else {
                    let z = _mm512_setzero_ps();
                    (z, z, z, z)
                };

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
                    if EIGHT_HEADS {
                        z4 = _mm512_fmadd_ps(_mm512_set1_ps(probs[4][t]), v16, z4);
                        z5 = _mm512_fmadd_ps(_mm512_set1_ps(probs[5][t]), v16, z5);
                        z6 = _mm512_fmadd_ps(_mm512_set1_ps(probs[6][t]), v16, z6);
                        z7 = _mm512_fmadd_ps(_mm512_set1_ps(probs[7][t]), v16, z7);
                    }
                }

                store_f32x16(&mut a0c[c], z0);
                store_f32x16(&mut a1c[c], z1);
                store_f32x16(&mut a2c[c], z2);
                store_f32x16(&mut a3c[c], z3);
                if EIGHT_HEADS {
                    store_f32x16(&mut a4c[c], z4);
                    store_f32x16(&mut a5c[c], z5);
                    store_f32x16(&mut a6c[c], z6);
                    store_f32x16(&mut a7c[c], z7);
                }
            }
        }
    }

    type QkBlockScores = ([[f32; MAX_BLOCK_TOKENS]; MAX_CHUNK_G], [f32; MAX_CHUNK_G]);

    #[inline]
    fn record_qk_score(
        scores: &mut [f32; MAX_BLOCK_TOKENS],
        block_max: &mut f32,
        t: usize,
        s: f32,
    ) {
        scores[t] = s;
        if s > *block_max || s.is_nan() {
            *block_max = s;
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
    fn qk_score_block<const HEAD_DIM: usize, const SCALES_PER_ROW: usize>(
        chunk_g: usize,
        valid_tokens: usize,
        q_lo: [&[[f32; 16]]; 4],
        q_hi: [&[[f32; 16]]; 4],
        k_codes: &[u8],
        k_scales: &[u8],
    ) -> QkBlockScores {
        let has_hi = chunk_g > 4;
        let lo_limit = chunk_g.min(4);
        let scale_bytes = SCALES_PER_ROW * 2;
        let mut scores = [[0.0f32; MAX_BLOCK_TOKENS]; MAX_CHUNK_G];
        let mut block_max = [f32::NEG_INFINITY; MAX_CHUNK_G];

        // 4-head × 4-token register-blocked exact FP32 Q·K.
        let mut t = 0usize;
        while t + 4 <= valid_tokens {
            let ks0 = load_f16_scales::<SCALES_PER_ROW>(&k_scales[t * scale_bytes..]);
            let ks1 = load_f16_scales::<SCALES_PER_ROW>(&k_scales[(t + 1) * scale_bytes..]);
            let ks2 = load_f16_scales::<SCALES_PER_ROW>(&k_scales[(t + 2) * scale_bytes..]);
            let ks3 = load_f16_scales::<SCALES_PER_ROW>(&k_scales[(t + 3) * scale_bytes..]);
            let k4 = &k_codes[t * HEAD_DIM..(t + 4) * HEAD_DIM];

            let lo =
                qk_4heads_4tokens::<HEAD_DIM, SCALES_PER_ROW>(q_lo, k4, &ks0, &ks1, &ks2, &ks3);
            for g in 0..lo_limit {
                for (j, &s) in lo[g].iter().enumerate() {
                    record_qk_score(&mut scores[g], &mut block_max[g], t + j, s);
                }
            }
            if has_hi {
                let hi =
                    qk_4heads_4tokens::<HEAD_DIM, SCALES_PER_ROW>(q_hi, k4, &ks0, &ks1, &ks2, &ks3);
                for g in 0..(chunk_g - 4) {
                    for (j, &s) in hi[g].iter().enumerate() {
                        record_qk_score(&mut scores[4 + g], &mut block_max[4 + g], t + j, s);
                    }
                }
            }
            t += 4;
        }
        while t < valid_tokens {
            let ks_arr = load_f16_scales::<SCALES_PER_ROW>(&k_scales[t * scale_bytes..]);
            let (k_chunks, _) = k_codes[t * HEAD_DIM..(t + 1) * HEAD_DIM].as_chunks::<16>();
            let r03 = qk_4heads_1token::<SCALES_PER_ROW>(q_lo, k_chunks, &ks_arr);
            for g in 0..lo_limit {
                record_qk_score(&mut scores[g], &mut block_max[g], t, r03[g]);
            }
            if has_hi {
                let r47 = qk_4heads_1token::<SCALES_PER_ROW>(q_hi, k_chunks, &ks_arr);
                for g in 0..(chunk_g - 4) {
                    record_qk_score(&mut scores[4 + g], &mut block_max[4 + g], t, r47[g]);
                }
            }
            t += 1;
        }
        (scores, block_max)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
    fn softmax_head_block<const HEAD_DIM: usize>(
        valid_tokens: usize,
        scores: &[f32; MAX_BLOCK_TOKENS],
        block_max: f32,
        m_run: &mut f32,
        l_run: &mut f32,
        acc: &mut [f32; HEAD_DIM],
        probs: &mut [f32; MAX_BLOCK_TOKENS],
    ) -> u128 {
        let full_blocks16 = valid_tokens / 16;
        let tail_start = full_blocks16 * 16;
        let cutoff_vec = _mm512_set1_ps(LOGIT_SKIP_CUTOFF);
        let zero_vec = _mm512_setzero_ps();
        let mut active_tokens: u128 = 0;

        let m_prev = *m_run;
        let m_new = if block_max.is_nan() || m_prev.is_nan() {
            f32::NAN
        } else if block_max > m_prev {
            block_max
        } else {
            m_prev
        };
        if m_new > m_prev && *l_run > 0.0 {
            let corr = (m_prev - m_new).exp();
            let corr_vec = _mm512_set1_ps(corr);
            let (acc_chunks, _) = acc.as_chunks_mut::<16>();
            for chunk in acc_chunks.iter_mut() {
                let scaled = _mm512_mul_ps(load_f32x16(chunk), corr_vec);
                store_f32x16(chunk, scaled);
            }
            *l_run *= corr;
        }

        let m_vec = _mm512_set1_ps(m_new);
        let mut psum_vec = _mm512_setzero_ps();
        let (s_chunks, _) = scores.as_chunks::<16>();
        let (p_chunks, _) = probs.as_chunks_mut::<16>();
        for b in 0..full_blocks16 {
            let delta = _mm512_sub_ps(load_f32x16(&s_chunks[b]), m_vec);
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
            let s = scores[t];
            if s >= cutoff || s.is_nan() || cutoff.is_nan() {
                let p = (s - m_new).exp();
                probs[t] = p;
                psum += p;
                active_tokens |= 1u128 << t;
            }
        }
        *l_run += psum;
        *m_run = m_new;
        active_tokens
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
    fn pv_accumulate_block<const HEAD_DIM: usize, const SCALES_PER_ROW: usize>(
        has_hi: bool,
        valid_tokens: usize,
        active_tokens: u128,
        v_codes: &[u8],
        v_scales: &[u8],
        probs: &[[f32; MAX_BLOCK_TOKENS]; MAX_CHUNK_G],
        acc: &mut [[f32; HEAD_DIM]; MAX_CHUNK_G],
    ) {
        let scale_bytes = SCALES_PER_ROW * 2;
        let mut vs_tile = [[0.0f32; SCALES_PER_ROW]; 32];
        let mut active_idx = [0usize; 32];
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
                vs_tile[n_act] = load_f16_scales::<SCALES_PER_ROW>(&v_scales[t * scale_bytes..]);
                n_act += 1;
            }

            if has_hi {
                pv_accumulate_tile::<HEAD_DIM, SCALES_PER_ROW, true>(
                    n_act,
                    &active_idx,
                    &vs_tile,
                    v_codes,
                    probs,
                    acc,
                );
            } else {
                pv_accumulate_tile::<HEAD_DIM, SCALES_PER_ROW, false>(
                    n_act,
                    &active_idx,
                    &vs_tile,
                    v_codes,
                    probs,
                    acc,
                );
            }
            tile_base += 32;
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
    #[allow(clippy::too_many_arguments)]
    fn attend_one_kv_head_block<const HEAD_DIM: usize, const SCALES_PER_ROW: usize>(
        chunk_g: usize,
        valid_tokens: usize,
        q_chunk_raw: &[f32],
        k_codes: &[u8],
        k_scales: &[u8],
        v_codes: &[u8],
        v_scales: &[u8],
        k_only_max: bool,
        m_run: &mut [f32; MAX_CHUNK_G],
        l_run: &mut [f32; MAX_CHUNK_G],
        acc: &mut [[f32; HEAD_DIM]; MAX_CHUNK_G],
    ) {
        let q_chunks_per_head = HEAD_DIM / 16;
        let (all_q, _) = q_chunk_raw[..chunk_g * HEAD_DIM].as_chunks::<16>();
        let qh = |g: usize| -> &[[f32; 16]] {
            let idx = g.min(chunk_g - 1);
            &all_q[idx * q_chunks_per_head..(idx + 1) * q_chunks_per_head]
        };
        let q_lo = [qh(0), qh(1), qh(2), qh(3)];
        let has_hi = chunk_g > 4;
        let q_hi = [qh(4), qh(5), qh(6), qh(7)];

        // Phase 1: 4-head × 4-token register-blocked exact FP32 Q·K.
        let (scores, block_max) = qk_score_block::<HEAD_DIM, SCALES_PER_ROW>(
            chunk_g,
            valid_tokens,
            q_lo,
            q_hi,
            k_codes,
            k_scales,
        );

        if k_only_max {
            for g in 0..chunk_g {
                if block_max[g] > m_run[g] || block_max[g].is_nan() {
                    m_run[g] = block_max[g];
                }
            }
            return;
        }

        // Exact block-level V & exp() skip when all heads sit below `m_run - 24.0`.
        let mut active_heads_mask: u8 = 0;
        for g in 0..chunk_g {
            let cutoff = m_run[g] + LOGIT_SKIP_CUTOFF;
            if block_max[g] >= cutoff || block_max[g].is_nan() || cutoff.is_nan() {
                active_heads_mask |= 1u8 << g;
            }
        }
        if active_heads_mask == 0 {
            return;
        }

        // Phase 2: vectorized AVX-512 `exp_f32x16_nonpos` softmax + active-token bitmask.
        let mut probs = [[0.0f32; MAX_BLOCK_TOKENS]; MAX_CHUNK_G];
        let mut active_tokens: u128 = 0;
        for g in 0..chunk_g {
            if (active_heads_mask & (1u8 << g)) == 0 {
                continue;
            }
            active_tokens |= softmax_head_block::<HEAD_DIM>(
                valid_tokens,
                &scores[g],
                block_max[g],
                &mut m_run[g],
                &mut l_run[g],
                &mut acc[g],
                &mut probs[g],
            );
        }

        if active_tokens == 0 {
            return;
        }

        // Phase 3: 32-token L1d-tiled register-blocked P·V accumulation.
        pv_accumulate_block::<HEAD_DIM, SCALES_PER_ROW>(
            has_hi,
            valid_tokens,
            active_tokens,
            v_codes,
            v_scales,
            &probs,
            acc,
        );
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
    #[allow(clippy::too_many_arguments)]
    fn run_head_chunk<const HEAD_DIM: usize, const SCALES_PER_ROW: usize>(
        kvh: usize,
        n_kv_head: usize,
        h_start: usize,
        chunk_g: usize,
        q_scaled: &[f32],
        blocks: &[Kv8ColdBlockRef<'_>],
        k_only_max: bool,
        m_run: &mut [f32],
        l_run: &mut [f32],
        acc: &mut [f32],
    ) {
        let mut m_arr = [0.0f32; MAX_CHUNK_G];
        let mut l_arr = [0.0f32; MAX_CHUNK_G];
        let mut acc_arr = [[0.0f32; HEAD_DIM]; MAX_CHUNK_G];
        m_arr[..chunk_g].copy_from_slice(&m_run[h_start..h_start + chunk_g]);
        if !k_only_max {
            l_arr[..chunk_g].copy_from_slice(&l_run[h_start..h_start + chunk_g]);
            for g in 0..chunk_g {
                acc_arr[g]
                    .copy_from_slice(&acc[(h_start + g) * HEAD_DIM..(h_start + g + 1) * HEAD_DIM]);
            }
        }
        let q_slice = &q_scaled[h_start * HEAD_DIM..(h_start + chunk_g) * HEAD_DIM];

        for blk in blocks {
            let vt = blk.valid_tokens;
            let payload = blk.payload;
            let k_codes_head = vt * HEAD_DIM;
            let k_scales_head = vt * SCALES_PER_ROW * 2;
            let k_codes_total = n_kv_head * k_codes_head;
            let k_scales_total = n_kv_head * k_scales_head;
            let v_codes_base = k_codes_total + k_scales_total;
            let v_scales_base = v_codes_base + k_codes_total;

            attend_one_kv_head_block::<HEAD_DIM, SCALES_PER_ROW>(
                chunk_g,
                vt,
                q_slice,
                &payload[kvh * k_codes_head..(kvh + 1) * k_codes_head],
                &payload[k_codes_total + kvh * k_scales_head
                    ..k_codes_total + (kvh + 1) * k_scales_head],
                &payload
                    [v_codes_base + kvh * k_codes_head..v_codes_base + (kvh + 1) * k_codes_head],
                &payload[v_scales_base + kvh * k_scales_head
                    ..v_scales_base + (kvh + 1) * k_scales_head],
                k_only_max,
                &mut m_arr,
                &mut l_arr,
                &mut acc_arr,
            );
        }

        m_run[h_start..h_start + chunk_g].copy_from_slice(&m_arr[..chunk_g]);
        if !k_only_max {
            l_run[h_start..h_start + chunk_g].copy_from_slice(&l_arr[..chunk_g]);
            for g in 0..chunk_g {
                acc[(h_start + g) * HEAD_DIM..(h_start + g + 1) * HEAD_DIM]
                    .copy_from_slice(&acc_arr[g]);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
    #[allow(clippy::too_many_arguments)]
    fn attend_blocks_dim_avx512<const HEAD_DIM: usize, const SCALES_PER_ROW: usize>(
        n_kv_head: usize,
        gqa: usize,
        q_scaled: &[f32],
        blocks: &[Kv8ColdBlockRef<'_>],
        k_only_max: bool,
        m_run: &mut [f32],
        l_run: &mut [f32],
        acc: &mut [f32],
    ) {
        if n_kv_head == 2 && gqa <= MAX_CHUNK_G {
            let mut m0 = [0.0f32; MAX_CHUNK_G];
            let mut m1 = [0.0f32; MAX_CHUNK_G];
            let mut l0 = [0.0f32; MAX_CHUNK_G];
            let mut l1 = [0.0f32; MAX_CHUNK_G];
            let mut acc0 = [[0.0f32; HEAD_DIM]; MAX_CHUNK_G];
            let mut acc1 = [[0.0f32; HEAD_DIM]; MAX_CHUNK_G];
            m0[..gqa].copy_from_slice(&m_run[0..gqa]);
            m1[..gqa].copy_from_slice(&m_run[gqa..2 * gqa]);
            if !k_only_max {
                l0[..gqa].copy_from_slice(&l_run[0..gqa]);
                l1[..gqa].copy_from_slice(&l_run[gqa..2 * gqa]);
                for g in 0..gqa {
                    acc0[g].copy_from_slice(&acc[g * HEAD_DIM..(g + 1) * HEAD_DIM]);
                    acc1[g].copy_from_slice(&acc[(gqa + g) * HEAD_DIM..(gqa + g + 1) * HEAD_DIM]);
                }
            }
            let q0 = &q_scaled[0..gqa * HEAD_DIM];
            let q1 = &q_scaled[gqa * HEAD_DIM..2 * gqa * HEAD_DIM];

            for blk in blocks {
                let vt = blk.valid_tokens;
                let payload = blk.payload;
                let k_codes_head = vt * HEAD_DIM;
                let k_scales_head = vt * SCALES_PER_ROW * 2;
                let k_codes_total = 2 * k_codes_head;
                let k_scales_total = 2 * k_scales_head;
                let v_codes_base = k_codes_total + k_scales_total;
                let v_scales_base = v_codes_base + k_codes_total;

                attend_one_kv_head_block::<HEAD_DIM, SCALES_PER_ROW>(
                    gqa,
                    vt,
                    q0,
                    &payload[0..k_codes_head],
                    &payload[k_codes_total..k_codes_total + k_scales_head],
                    &payload[v_codes_base..v_codes_base + k_codes_head],
                    &payload[v_scales_base..v_scales_base + k_scales_head],
                    k_only_max,
                    &mut m0,
                    &mut l0,
                    &mut acc0,
                );
                attend_one_kv_head_block::<HEAD_DIM, SCALES_PER_ROW>(
                    gqa,
                    vt,
                    q1,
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

            m_run[0..gqa].copy_from_slice(&m0[..gqa]);
            m_run[gqa..2 * gqa].copy_from_slice(&m1[..gqa]);
            if !k_only_max {
                l_run[0..gqa].copy_from_slice(&l0[..gqa]);
                l_run[gqa..2 * gqa].copy_from_slice(&l1[..gqa]);
                for g in 0..gqa {
                    acc[g * HEAD_DIM..(g + 1) * HEAD_DIM].copy_from_slice(&acc0[g]);
                    acc[(gqa + g) * HEAD_DIM..(gqa + g + 1) * HEAD_DIM].copy_from_slice(&acc1[g]);
                }
            }
            return;
        }

        // Single pass per KV head when `gqa <= 8`; tile `blocks` in cache-hot groups when `gqa > 8`
        // so all head chunks of a KV head share L1d/L2-resident KV blocks instead of re-streaming RAM.
        let tile_len = if gqa <= MAX_CHUNK_G {
            blocks.len().max(1)
        } else {
            MULTI_PASS_BLOCK_TILE
        };
        for kvh in 0..n_kv_head {
            let h0 = kvh * gqa;
            for blk_tile in blocks.chunks(tile_len) {
                let mut g_off = 0usize;
                while g_off < gqa {
                    let chunk_g = (gqa - g_off).min(MAX_CHUNK_G);
                    run_head_chunk::<HEAD_DIM, SCALES_PER_ROW>(
                        kvh,
                        n_kv_head,
                        h0 + g_off,
                        chunk_g,
                        q_scaled,
                        blk_tile,
                        k_only_max,
                        m_run,
                        l_run,
                        acc,
                    );
                    g_off += chunk_g;
                }
            }
        }
    }
}
