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
//! Data-locality design (Relocate computation to resident host DDR5):
//! - Each 32-element quantized key/value group is loaded from DDR5 once, dequantized in ZMM
//!   registers (`vpmovsxbd` + `vcvtdq2ps` + `vcvtph2ps`), and reused across all `G = 8` query
//!   heads sharing that KV head.
//! - Unsafe scope is confined strictly to four fixed-length array load/store wrappers plus the
//!   runtime-feature-checked dispatch call (verified by `unsafe_is_confined_to_the_avx2_module`).

#[cfg(target_arch = "x86_64")]
pub(crate) use imp::{attend_kv_head_block_g8_d256, supported};

#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn supported() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use std::arch::x86_64::*;

    const GROUP: usize = 8;
    const HEAD_DIM: usize = 256;
    const QUANT: usize = 32;
    const SCALES_PER_ROW: usize = HEAD_DIM / QUANT;
    const MAX_BLOCK_TOKENS: usize = 128;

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
        let mut out = [0.0f32; 8];
        // SAFETY: `&mut [f32; 8]` guarantees 32 writable bytes and `_mm256_storeu_ps` is unaligned.
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), f32x8) };
        out
    }

    /// Accumulates one `Int8G32` KV block (`valid_tokens <= 128`, `G = 8`, `D = 256`) for a single
    /// KV head into running `(m_run, l_run, acc)` using 512-bit SIMD instructions.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_kv_head_block_g8_d256(
        valid_tokens: usize,
        q_scaled: &[f32],
        k_codes: &[u8],
        k_scales: &[u8],
        v_codes: &[u8],
        v_scales: &[u8],
        m_run: &mut [f32; GROUP],
        l_run: &mut [f32; GROUP],
        acc: &mut [[f32; HEAD_DIM]; GROUP],
    ) {
        assert!(supported());
        assert!(valid_tokens > 0 && valid_tokens <= MAX_BLOCK_TOKENS);
        assert!(q_scaled.len() >= GROUP * HEAD_DIM);
        assert!(k_codes.len() >= valid_tokens * HEAD_DIM);
        assert!(k_scales.len() >= valid_tokens * SCALES_PER_ROW * 2);
        assert!(v_codes.len() >= valid_tokens * HEAD_DIM);
        assert!(v_scales.len() >= valid_tokens * SCALES_PER_ROW * 2);
        // SAFETY: `supported()` verified the required 512-bit SIMD features on this CPU.
        unsafe {
            attend_kv_head_block_g8_d256_avx512(
                valid_tokens,
                q_scaled,
                k_codes,
                k_scales,
                v_codes,
                v_scales,
                m_run,
                l_run,
                acc,
            );
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c,fma")]
    #[allow(clippy::too_many_arguments)]
    fn attend_kv_head_block_g8_d256_avx512(
        valid_tokens: usize,
        q_scaled: &[f32],
        k_codes: &[u8],
        k_scales: &[u8],
        v_codes: &[u8],
        v_scales: &[u8],
        m_run: &mut [f32; GROUP],
        l_run: &mut [f32; GROUP],
        acc: &mut [[f32; HEAD_DIM]; GROUP],
    ) {
        let mut scores = [[0.0f32; MAX_BLOCK_TOKENS]; GROUP];
        let mut m_blk = *m_run;

        // Pre-slice query rows into `[8][16]` ZMM-aligned chunks (zero overhead inside token loop).
        let (q_chunks, _) = q_scaled[..GROUP * HEAD_DIM].as_chunks::<16>();

        // Phase 1: Q·K scores for all 8 query heads per key row (each K byte loaded once).
        for t in 0..valid_tokens {
            let ks_slice: &[u8; 16] = k_scales[t * 16..(t + 1) * 16].try_into().unwrap();
            let ks_arr = load_f16x8_as_f32(ks_slice);

            let mut d0 = _mm512_setzero_ps();
            let mut d1 = _mm512_setzero_ps();
            let mut d2 = _mm512_setzero_ps();
            let mut d3 = _mm512_setzero_ps();
            let mut d4 = _mm512_setzero_ps();
            let mut d5 = _mm512_setzero_ps();
            let mut d6 = _mm512_setzero_ps();
            let mut d7 = _mm512_setzero_ps();

            let (k_chunks, _) = k_codes[t * HEAD_DIM..(t + 1) * HEAD_DIM].as_chunks::<16>();
            for grp in 0..SCALES_PER_ROW {
                let s_vec = _mm512_set1_ps(ks_arr[grp]);
                for half in 0..2 {
                    let c = grp * 2 + half;
                    let k16_i8 = load_i8x16(&k_chunks[c]);
                    let k16_f32 =
                        _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(k16_i8)), s_vec);
                    d0 = _mm512_fmadd_ps(load_f32x16(&q_chunks[c]), k16_f32, d0);
                    d1 = _mm512_fmadd_ps(load_f32x16(&q_chunks[16 + c]), k16_f32, d1);
                    d2 = _mm512_fmadd_ps(load_f32x16(&q_chunks[32 + c]), k16_f32, d2);
                    d3 = _mm512_fmadd_ps(load_f32x16(&q_chunks[48 + c]), k16_f32, d3);
                    d4 = _mm512_fmadd_ps(load_f32x16(&q_chunks[64 + c]), k16_f32, d4);
                    d5 = _mm512_fmadd_ps(load_f32x16(&q_chunks[80 + c]), k16_f32, d5);
                    d6 = _mm512_fmadd_ps(load_f32x16(&q_chunks[96 + c]), k16_f32, d6);
                    d7 = _mm512_fmadd_ps(load_f32x16(&q_chunks[112 + c]), k16_f32, d7);
                }
            }
            let row_dots = [
                _mm512_reduce_add_ps(d0),
                _mm512_reduce_add_ps(d1),
                _mm512_reduce_add_ps(d2),
                _mm512_reduce_add_ps(d3),
                _mm512_reduce_add_ps(d4),
                _mm512_reduce_add_ps(d5),
                _mm512_reduce_add_ps(d6),
                _mm512_reduce_add_ps(d7),
            ];
            for g in 0..GROUP {
                scores[g][t] = row_dots[g];
                if row_dots[g] > m_blk[g] {
                    m_blk[g] = row_dots[g];
                }
            }
        }

        // Phase 2: exact FP32 online-softmax rescale + probabilities for this block.
        let mut probs = [[0.0f32; GROUP]; MAX_BLOCK_TOKENS];
        for g in 0..GROUP {
            let corr = (m_run[g] - m_blk[g]).exp();
            let corr_vec = _mm512_set1_ps(corr);
            let (acc_chunks, _) = acc[g].as_chunks_mut::<16>();
            for chunk in acc_chunks.iter_mut() {
                store_f32x16(chunk, _mm512_mul_ps(load_f32x16(chunk), corr_vec));
            }
            let mut psum = 0.0f32;
            let m_new = m_blk[g];
            for t in 0..valid_tokens {
                let p = (scores[g][t] - m_new).exp();
                probs[t][g] = p;
                psum += p;
            }
            l_run[g] = l_run[g].mul_add(corr, psum);
            m_run[g] = m_new;
        }

        // Phase 3: P·V accumulation (each V byte loaded once, reused across all 8 query heads).
        for t in 0..valid_tokens {
            let vs_slice: &[u8; 16] = v_scales[t * 16..(t + 1) * 16].try_into().unwrap();
            let vs_arr = load_f16x8_as_f32(vs_slice);

            let p0 = _mm512_set1_ps(probs[t][0]);
            let p1 = _mm512_set1_ps(probs[t][1]);
            let p2 = _mm512_set1_ps(probs[t][2]);
            let p3 = _mm512_set1_ps(probs[t][3]);
            let p4 = _mm512_set1_ps(probs[t][4]);
            let p5 = _mm512_set1_ps(probs[t][5]);
            let p6 = _mm512_set1_ps(probs[t][6]);
            let p7 = _mm512_set1_ps(probs[t][7]);

            let (v_chunks, _) = v_codes[t * HEAD_DIM..(t + 1) * HEAD_DIM].as_chunks::<16>();
            let [a0, a1, a2, a3, a4, a5, a6, a7] = acc;
            let (a0c, _) = a0.as_chunks_mut::<16>();
            let (a1c, _) = a1.as_chunks_mut::<16>();
            let (a2c, _) = a2.as_chunks_mut::<16>();
            let (a3c, _) = a3.as_chunks_mut::<16>();
            let (a4c, _) = a4.as_chunks_mut::<16>();
            let (a5c, _) = a5.as_chunks_mut::<16>();
            let (a6c, _) = a6.as_chunks_mut::<16>();
            let (a7c, _) = a7.as_chunks_mut::<16>();

            for grp in 0..SCALES_PER_ROW {
                let s_vec = _mm512_set1_ps(vs_arr[grp]);
                for half in 0..2 {
                    let c = grp * 2 + half;
                    let v16_i8 = load_i8x16(&v_chunks[c]);
                    let v16_f32 =
                        _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v16_i8)), s_vec);
                    store_f32x16(
                        &mut a0c[c],
                        _mm512_fmadd_ps(p0, v16_f32, load_f32x16(&a0c[c])),
                    );
                    store_f32x16(
                        &mut a1c[c],
                        _mm512_fmadd_ps(p1, v16_f32, load_f32x16(&a1c[c])),
                    );
                    store_f32x16(
                        &mut a2c[c],
                        _mm512_fmadd_ps(p2, v16_f32, load_f32x16(&a2c[c])),
                    );
                    store_f32x16(
                        &mut a3c[c],
                        _mm512_fmadd_ps(p3, v16_f32, load_f32x16(&a3c[c])),
                    );
                    store_f32x16(
                        &mut a4c[c],
                        _mm512_fmadd_ps(p4, v16_f32, load_f32x16(&a4c[c])),
                    );
                    store_f32x16(
                        &mut a5c[c],
                        _mm512_fmadd_ps(p5, v16_f32, load_f32x16(&a5c[c])),
                    );
                    store_f32x16(
                        &mut a6c[c],
                        _mm512_fmadd_ps(p6, v16_f32, load_f32x16(&a6c[c])),
                    );
                    store_f32x16(
                        &mut a7c[c],
                        _mm512_fmadd_ps(p7, v16_f32, load_f32x16(&a7c[c])),
                    );
                }
            }
        }
    }
}
