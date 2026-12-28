/*
 * In-house Ampere INT8 Tensor Core Prefill GEMM for Q8_0, Q5_0, Q6_K, and NVFP4.
 *
 * Shares the universal Q8_1 activation layout and stateless 1-hop Stream-K
 * epilogue from gemm_q_common.cuh:
 *   - Q8_0 (272 B / 256 values): 16-byte cp.async.cg, zero-shuffle SMEM decode
 *   - Q5_0 (176 B / 256 values): 16-byte cp.async.cg, carry-free high-bit scatter
 *   - Q6_K (210 B / 256 values): overlapped K=128 CTA unpack -> unified K=16-scaled MMA
 *   - NVFP4 (144 B / 256 values): zero-LUT E2M1 + UE4M3 CTA unpack -> unified K=16-scaled MMA
 *     with optional per-column epilogue y_scale
 */
#pragma once

#include <type_traits>
#include "gemm_q_common.cuh"
#include "resident/env_switch.cuh"

namespace gemm_q_ampere {

enum class WeightType {
    Q8_0,
    Q5_0,
    Q6_K,
    NVFP4,
};

template <WeightType WTYPE>
__host__ __device__ __forceinline__ int typed_k_iters(int k) {
    if constexpr (WTYPE == WeightType::NVFP4) {
        return k >> 7;
    } else if constexpr (WTYPE == WeightType::Q8_0 || WTYPE == WeightType::Q5_0) {
        return (k + 255) >> 8;
    } else {
        return k >> 8;
    }
}

__device__ __forceinline__ int swiz_word_idx(int row, int widx) {
    return (((widx >> 2) ^ (row & 7)) << 2) | (widx & 3);
}

/* ============================================================================
 * 16-byte L1-bypass cp.async.cg loaders for Q8_0 (272B) and Q5_0 (176B)
 *
 * SMEM row strides are padded to 304 B (Q8_0: 76 words, 76 mod 32 = 12) and
 * 208 B (Q5_0: 52 words, 52 mod 32 = 20) so:
 *   1. Both remain 16-byte aligned and preserve zero-conflict SMEM bank strides
 *      across the 8 warp rows.
 *   2. Non-256-aligned K multiples of 64 (68 B/44 B per K=64 -> 4-byte aligned)
 *      can align down to 16 bytes (offset in {0,4,8,12}) and stream 18 or 12
 *      16-byte cp.async.cg chunks per row instead of 68/44 4-byte copies.
 * ============================================================================ */

constexpr int kQ8SmemRowStride = 304;
constexpr int kQ5SmemRowStride = 208;

template <WeightType WTYPE>
__host__ __device__ constexpr bool typed_supports_sub256_k() {
    return WTYPE == WeightType::Q8_0 || WTYPE == WeightType::Q5_0;
}

template <int BM, bool W_EVICT_FIRST = false>
__device__ __forceinline__ void issue_w_q8_0_k256(
        uint8_t *dst_w, const uint8_t * __restrict__ w,
        int kb, int tile_m, int rows, int n_k256_total, int tx) {
    constexpr int CHUNKS    = 17;
    constexpr int ROW_BYTES = 272;
    constexpr int TOTAL_Q   = BM * CHUNKS;
    constexpr int STEPS     = (TOTAL_Q + 255) / 256;
    const uint32_t w_row_bytes = static_cast<uint32_t>(n_k256_total) * ROW_BYTES;
    const uint32_t k_off       = static_cast<uint32_t>(kb) * ROW_BYTES;

    int r = tx / CHUNKS;
    int q = tx - r * CHUNKS;
    #pragma unroll 1
    for (int s = 0; s < STEPS; ++s) {
        const int idx = s * 256 + tx;
        if (TOTAL_Q % 256 == 0 || idx < TOTAL_Q) {
            const int grow = tile_m + r;
            const bool valid = grow < rows;
            const uint8_t *src = valid
                ? (w + static_cast<size_t>(grow) * w_row_bytes + k_off + q * 16)
                : w;
            if constexpr (W_EVICT_FIRST) {
                cp_async_cg_16_evict_first(dst_w + r * ROW_BYTES + q * 16, src, valid,
                                           l2_policy_evict_first());
            } else {
                cp_async_cg_16(dst_w + r * ROW_BYTES + q * 16, src, valid);
            }
            r += 15;
            q += 1;
            if (q >= CHUNKS) { q -= CHUNKS; r += 1; }
        }
    }
}

template <int BM, bool W_EVICT_FIRST = false>
__device__ __forceinline__ void issue_w_q8_0_k256_k64(
        uint8_t *dst_w, const uint8_t * __restrict__ w,
        int kb, int tile_m, int rows, int n_k64_total, int tx) {
    constexpr int CHUNKS  = 18;  /* 18 * 16 = 288 B >= 272 + 12 */
    constexpr int TOTAL_Q = BM * CHUNKS;
    constexpr int STEPS   = (TOTAL_Q + 255) / 256;
    const size_t w_row_bytes        = static_cast<size_t>(n_k64_total) * 68u;
    const size_t total_tensor_bytes = static_cast<size_t>(rows) * w_row_bytes;
    const size_t k_off              = static_cast<size_t>(kb) * 272u;
    const int rem_k64               = n_k64_total - kb * 4;
    const bool full_kb              = (rem_k64 >= 4);
    const size_t valid_bytes        = full_kb ? 272u : static_cast<size_t>(rem_k64) * 68u;

    int r = tx / CHUNKS;
    int c = tx - r * CHUNKS;
    #pragma unroll 1
    for (int s = 0; s < STEPS; ++s) {
        const int idx = s * 256 + tx;
        if (TOTAL_Q % 256 == 0 || idx < TOTAL_Q) {
            uint8_t *dst = dst_w + r * kQ8SmemRowStride + c * 16;
            const int grow = tile_m + r;
            if (grow >= rows) {
                cp_async_cg_16(dst, w, false);
            } else {
                const size_t row_off     = static_cast<size_t>(grow) * w_row_bytes + k_off;
                const size_t aligned_off = row_off & ~static_cast<size_t>(15u);
                const size_t valid_end   = row_off + valid_bytes;
                const size_t src_off     = aligned_off + static_cast<size_t>(c) * 16u;
                if (src_off + 16u <= valid_end ||
                    (full_kb && src_off < valid_end && src_off + 16u <= total_tensor_bytes)) {
                    if constexpr (W_EVICT_FIRST) {
                        cp_async_cg_16_evict_first(dst, w + src_off, true,
                                                   l2_policy_evict_first());
                    } else {
                        cp_async_cg_16(dst, w + src_off, true);
                    }
                } else if (src_off < valid_end) {
                    const size_t rem_words = (valid_end - src_off) >> 2;
                    #pragma unroll
                    for (int w4 = 0; w4 < 4; ++w4) {
                        const bool v = static_cast<size_t>(w4) < rem_words;
                        cp_async_ca_4(dst + w4 * 4, v ? (w + src_off + w4 * 4) : w, v);
                    }
                } else {
                    cp_async_cg_16(dst, w, false);
                }
            }
            r += 14;
            c += 4;
            if (c >= CHUNKS) { c -= CHUNKS; r += 1; }
        }
    }
}

template <int BM, bool W_EVICT_FIRST = false>
__device__ __forceinline__ void issue_w_q5_0_k256(
        uint8_t *dst_w, const uint8_t * __restrict__ w,
        int kb, int tile_m, int rows, int n_k256_total, int tx) {
    constexpr int CHUNKS    = 11;
    constexpr int ROW_BYTES = 176;
    constexpr int TOTAL_Q   = BM * CHUNKS;
    constexpr int STEPS     = (TOTAL_Q + 255) / 256;
    const uint32_t w_row_bytes = static_cast<uint32_t>(n_k256_total) * ROW_BYTES;
    const uint32_t k_off       = static_cast<uint32_t>(kb) * ROW_BYTES;

    int r = tx / CHUNKS;
    int q = tx - r * CHUNKS;
    #pragma unroll 1
    for (int s = 0; s < STEPS; ++s) {
        const int idx = s * 256 + tx;
        if (TOTAL_Q % 256 == 0 || idx < TOTAL_Q) {
            const int grow = tile_m + r;
            const bool valid = grow < rows;
            const uint8_t *src = valid
                ? (w + static_cast<size_t>(grow) * w_row_bytes + k_off + q * 16)
                : w;
            if constexpr (W_EVICT_FIRST) {
                cp_async_cg_16_evict_first(dst_w + r * ROW_BYTES + q * 16, src, valid,
                                           l2_policy_evict_first());
            } else {
                cp_async_cg_16(dst_w + r * ROW_BYTES + q * 16, src, valid);
            }
            r += 23;
            q += 3;
            if (q >= CHUNKS) { q -= CHUNKS; r += 1; }
        }
    }
}

template <int BM, bool W_EVICT_FIRST = false>
__device__ __forceinline__ void issue_w_q5_0_k256_k64(
        uint8_t *dst_w, const uint8_t * __restrict__ w,
        int kb, int tile_m, int rows, int n_k64_total, int tx) {
    constexpr int CHUNKS  = 12;  /* 12 * 16 = 192 B >= 176 + 12 */
    constexpr int TOTAL_Q = BM * CHUNKS;
    constexpr int STEPS   = (TOTAL_Q + 255) / 256;
    const size_t w_row_bytes        = static_cast<size_t>(n_k64_total) * 44u;
    const size_t total_tensor_bytes = static_cast<size_t>(rows) * w_row_bytes;
    const size_t k_off              = static_cast<size_t>(kb) * 176u;
    const int rem_k64               = n_k64_total - kb * 4;
    const bool full_kb              = (rem_k64 >= 4);
    const size_t valid_bytes        = full_kb ? 176u : static_cast<size_t>(rem_k64) * 44u;

    int r = tx / CHUNKS;
    int c = tx - r * CHUNKS;
    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        const int idx = s * 256 + tx;
        if (TOTAL_Q % 256 == 0 || idx < TOTAL_Q) {
            uint8_t *dst = dst_w + r * kQ5SmemRowStride + c * 16;
            const int grow = tile_m + r;
            if (grow >= rows) {
                cp_async_cg_16(dst, w, false);
            } else {
                const size_t row_off     = static_cast<size_t>(grow) * w_row_bytes + k_off;
                const size_t aligned_off = row_off & ~static_cast<size_t>(15u);
                const size_t valid_end   = row_off + valid_bytes;
                const size_t src_off     = aligned_off + static_cast<size_t>(c) * 16u;
                if (src_off + 16u <= valid_end ||
                    (full_kb && src_off < valid_end && src_off + 16u <= total_tensor_bytes)) {
                    if constexpr (W_EVICT_FIRST) {
                        cp_async_cg_16_evict_first(dst, w + src_off, true,
                                                   l2_policy_evict_first());
                    } else {
                        cp_async_cg_16(dst, w + src_off, true);
                    }
                } else if (src_off < valid_end) {
                    const size_t rem_words = (valid_end - src_off) >> 2;
                    #pragma unroll
                    for (int w4 = 0; w4 < 4; ++w4) {
                        const bool v = static_cast<size_t>(w4) < rem_words;
                        cp_async_ca_4(dst + w4 * 4, v ? (w + src_off + w4 * 4) : w, v);
                    }
                } else {
                    cp_async_cg_16(dst, w, false);
                }
            }
            r += 21;
            c += 4;
            if (c >= CHUNKS) { c -= CHUNKS; r += 1; }
        }
    }
}

/* ============================================================================
 * Software-pipelined, CTA-level NVFP4 K=128 unpacker
 * ============================================================================ */

template <int BM>
__device__ __forceinline__ void prefetch_w_nvfp4(
        uint32_t &d4_reg,
        uint2 qs_reg[BM == 128 ? 4 : 2],
        const uint8_t * __restrict__ w,
        int kh128, int tile_m, int rows, int n_k128_total, int tx) {
    const uint32_t row_bytes = static_cast<uint32_t>(n_k128_total) * 72u;
    const uint32_t k_off     = static_cast<uint32_t>(kh128) * 72u;
    const int max_row = rows - 1;

    if constexpr (BM == 128) {
        const int r = tx >> 1;
        const int blk = tx & 1;
        const int grow = min(tile_m + r, max_row);
        const uint32_t *bptr = reinterpret_cast<const uint32_t *>(
            w + static_cast<size_t>(grow) * row_bytes + k_off + blk * 36);
        d4_reg = bptr[0];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            qs_reg[s].x = bptr[1 + 2 * s + 0];
            qs_reg[s].y = bptr[1 + 2 * s + 1];
        }
    } else {
        const int r = tx >> 2;
        const int blk = (tx >> 1) & 1;
        const int hb = tx & 1;
        const int grow = min(tile_m + r, max_row);
        const uint32_t *bptr = reinterpret_cast<const uint32_t *>(
            w + static_cast<size_t>(grow) * row_bytes + k_off + blk * 36);
        d4_reg = bptr[0];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            qs_reg[s].x = bptr[1 + hb * 4 + 2 * s + 0];
            qs_reg[s].y = bptr[1 + hb * 4 + 2 * s + 1];
        }
    }
}

template <int BM>
__device__ __forceinline__ void store_w_nvfp4(
        uint32_t *s_wq_u32,
        float *s_wsc,
        uint32_t d4_reg,
        const uint2 qs_reg[BM == 128 ? 4 : 2],
        int tx) {
    if constexpr (BM == 128) {
        const int r = tx >> 1;
        const int blk = tx & 1;
        const int swiz_row = r & 7;
        float sc[4];
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const uint32_t q0 = qs_reg[sub].x;
            const uint32_t q1 = qs_reg[sub].y;
            uint4 packed;
            packed.x = e2m1_nibbles_to_s8x4(q0 & 0x0F0F0F0Fu);
            packed.y = e2m1_nibbles_to_s8x4(q1 & 0x0F0F0F0Fu);
            packed.z = e2m1_nibbles_to_s8x4((q0 >> 4) & 0x0F0F0F0Fu);
            packed.w = e2m1_nibbles_to_s8x4((q1 >> 4) & 0x0F0F0F0Fu);
            const int ch = (blk * 4 + sub) ^ swiz_row;
            *reinterpret_cast<uint4 *>(s_wq_u32 + r * 32 + ch * 4) = packed;
            sc[sub] = ue4m3_to_fp32_half(static_cast<uint8_t>((d4_reg >> (sub * 8)) & 0xFFu));
        }
        *reinterpret_cast<float4 *>(s_wsc + r * 8 + blk * 4) = make_float4(sc[0], sc[1], sc[2], sc[3]);
    } else {
        const int r = tx >> 2;
        const int blk = (tx >> 1) & 1;
        const int hb = tx & 1;
        const int swiz_row = r & 7;
        float sc[2];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int sub = hb * 2 + s;
            const uint32_t q0 = qs_reg[s].x;
            const uint32_t q1 = qs_reg[s].y;
            uint4 packed;
            packed.x = e2m1_nibbles_to_s8x4(q0 & 0x0F0F0F0Fu);
            packed.y = e2m1_nibbles_to_s8x4(q1 & 0x0F0F0F0Fu);
            packed.z = e2m1_nibbles_to_s8x4((q0 >> 4) & 0x0F0F0F0Fu);
            packed.w = e2m1_nibbles_to_s8x4((q1 >> 4) & 0x0F0F0F0Fu);
            const int ch = (blk * 4 + sub) ^ swiz_row;
            *reinterpret_cast<uint4 *>(s_wq_u32 + r * 32 + ch * 4) = packed;
            sc[s] = ue4m3_to_fp32_half(static_cast<uint8_t>((d4_reg >> (sub * 8)) & 0xFFu));
        }
        *reinterpret_cast<float2 *>(s_wsc + r * 8 + blk * 4 + hb * 2) = make_float2(sc[0], sc[1]);
    }
}

/* Aligned-down 16-byte cp.async.cg raw loader + SMEM unpacker for NVFP4 K=128 (72 B / row).
 * Each row's K=128 block is 8-byte aligned (align_off in {0, 8}), so 5 x 16 B = 80 B covers it
 * with coalesced L1-bypass copies and zero live prefetch registers across the MMA loop. */
template <int BM, bool W_EVICT_FIRST = false>
__device__ __forceinline__ void issue_w_nvfp4_raw(
        uint8_t *s_raw,
        const uint8_t * __restrict__ w,
        int kh128, int tile_m, int rows, int n_k128_total, int tx) {
    constexpr int CHUNKS = 5;
    constexpr int RAW_ROW = 80;
    constexpr int TOTAL_Q = BM * CHUNKS;
    constexpr int STEPS = (TOTAL_Q + 255) / 256;
    const size_t row_bytes = static_cast<size_t>(n_k128_total) * 72u;
    const size_t k_off     = static_cast<size_t>(kh128) * 72u;
    const int max_row = rows - 1;
    const bool safe_bulk = (tile_m + BM < rows) || (kh128 + 1 < n_k128_total);

    int r = tx / CHUNKS;
    int c = tx - r * CHUNKS;
    if (safe_bulk) {
        #pragma unroll 1
        for (int s = 0; s < STEPS; ++s) {
            const int idx = s * 256 + tx;
            if (TOTAL_Q % 256 == 0 || idx < TOTAL_Q) {
                const int grow = min(tile_m + r, max_row);
                const uint8_t *bptr = w + static_cast<size_t>(grow) * row_bytes + k_off;
                const uint32_t align_off =
                    static_cast<uint32_t>(reinterpret_cast<uintptr_t>(bptr) & 15u);
                if constexpr (W_EVICT_FIRST) {
                    cp_async_cg_16_evict_first(s_raw + r * RAW_ROW + c * 16,
                                               (bptr - align_off) + c * 16, true,
                                               l2_policy_evict_first());
                } else {
                    cp_async_cg_16(s_raw + r * RAW_ROW + c * 16, (bptr - align_off) + c * 16, true);
                }
            }
            r += 51;
            c += 1;
            if (c >= CHUNKS) { c -= CHUNKS; r += 1; }
        }
    } else {
        #pragma unroll 1
        for (int s = 0; s < STEPS; ++s) {
            const int idx = s * 256 + tx;
            if (TOTAL_Q % 256 == 0 || idx < TOTAL_Q) {
                const int grow = min(tile_m + r, max_row);
                const uint8_t *bptr = w + static_cast<size_t>(grow) * row_bytes + k_off;
                const uint32_t align_off =
                    static_cast<uint32_t>(reinterpret_cast<uintptr_t>(bptr) & 15u);
                const uint8_t *src = (bptr - align_off) + c * 16;
                uint8_t *dst = s_raw + r * RAW_ROW + c * 16;
                if (c < 4 || grow < max_row || align_off != 0u) {
                    if constexpr (W_EVICT_FIRST) {
                        cp_async_cg_16_evict_first(dst, src, true, l2_policy_evict_first());
                    } else {
                        cp_async_cg_16(dst, src, true);
                    }
                } else {
                    cp_async_ca_4(dst + 0, src + 0, true);
                    cp_async_ca_4(dst + 4, src + 4, true);
                }
            }
            r += 51;
            c += 1;
            if (c >= CHUNKS) { c -= CHUNKS; r += 1; }
        }
    }
}

template <int BM>
__device__ __forceinline__ void unpack_w_nvfp4_raw(
        uint32_t *s_wq_u32,
        float *s_wsc,
        const uint8_t *s_raw,
        uint32_t w_align,
        int kh128, int tile_m, int rows, int n_k128_total, int tx) {
    static_assert(BM == 128, "unpack_w_nvfp4_raw expects BM == 128 (2 blocks/row across 256 threads)");
    const int max_row = rows - 1;
    const uint32_t n_k128_u = static_cast<uint32_t>(n_k128_total);
    const uint32_t kh_u = static_cast<uint32_t>(kh128);
    const int r = tx >> 1;
    const int blk = tx & 1;
    const int grow = min(tile_m + r, max_row);
    const uint32_t align_off =
        (w_align + ((static_cast<uint32_t>(grow) * n_k128_u + kh_u) & 1u) * 8u) & 15u;
    const uint32_t *bptr =
        reinterpret_cast<const uint32_t *>(s_raw + r * 80 + align_off + blk * 36);
    const uint32_t d4_reg = bptr[0];
    const int swiz_row = r & 7;
    float sc[4];
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const uint32_t q0 = bptr[1 + 2 * sub + 0];
        const uint32_t q1 = bptr[1 + 2 * sub + 1];
        uint4 packed;
        packed.x = e2m1_nibbles_to_s8x4(q0 & 0x0F0F0F0Fu);
        packed.y = e2m1_nibbles_to_s8x4(q1 & 0x0F0F0F0Fu);
        packed.z = e2m1_nibbles_to_s8x4((q0 >> 4) & 0x0F0F0F0Fu);
        packed.w = e2m1_nibbles_to_s8x4((q1 >> 4) & 0x0F0F0F0Fu);
        const int ch = (blk * 4 + sub) ^ swiz_row;
        *reinterpret_cast<uint4 *>(s_wq_u32 + r * 32 + ch * 4) = packed;
        sc[sub] = ue4m3_to_fp32_half(static_cast<uint8_t>((d4_reg >> (sub * 8)) & 0xFFu));
    }
    *reinterpret_cast<float4 *>(s_wsc + r * 8 + blk * 4) =
        make_float4(sc[0], sc[1], sc[2], sc[3]);
}

/* ============================================================================
 * Zero-shuffle, zero-bank-conflict in-register SMEM decoders (Q8_0, Q5_0)
 * ============================================================================ */

template <bool EVEN_G>
__device__ __forceinline__ void load_q8_0_row(
        uint32_t &a_lo, uint32_t &a_hi, float &d_out,
        const uint8_t *blk, int tid) {
    if constexpr (EVEN_G) {
        d_out = load_half_b2(blk);
        const uint32_t u0 = *reinterpret_cast<const uint32_t *>(blk + tid * 4);
        const uint32_t u1 = *reinterpret_cast<const uint32_t *>(blk + 4 + tid * 4);
        const uint32_t u2 = *reinterpret_cast<const uint32_t *>(blk + 16 + tid * 4);
        const uint32_t u3 = *reinterpret_cast<const uint32_t *>(blk + 20 + tid * 4);
        a_lo = __byte_perm(u0, u1, 0x5432);
        a_hi = __byte_perm(u2, u3, 0x5432);
    } else {
        d_out = load_half_b2(blk);
        a_lo  = *reinterpret_cast<const uint32_t *>(blk + 2 + tid * 4);
        a_hi  = *reinterpret_cast<const uint32_t *>(blk + 18 + tid * 4);
    }
}

template <bool EVEN_G>
__device__ __forceinline__ void load_q5_0_row(
        uint32_t &a_lo, uint32_t &a_hi, float &d_out,
        const uint8_t *blk, int tid) {
    uint32_t ql, qh;
    if constexpr (EVEN_G) {
        d_out = load_half_b2(blk);
        qh = load_u32_b2(blk + 2) >> (4 * tid);
        const uint32_t u0 = *reinterpret_cast<const uint32_t *>(blk + 4 + tid * 4);
        const uint32_t u1 = *reinterpret_cast<const uint32_t *>(blk + 8 + tid * 4);
        ql = __byte_perm(u0, u1, 0x5432);
    } else {
        d_out = load_half_b2(blk);
        qh    = (*reinterpret_cast<const uint32_t *>(blk + 2)) >> (4 * tid);
        ql    = *reinterpret_cast<const uint32_t *>(blk + 6 + tid * 4);
    }

    const uint32_t h0 = ((qh & 0xFu) * 0x02040810u) & 0x10101010u;
    const uint32_t h1 = (((qh >> 16) & 0xFu) * 0x02040810u) & 0x10101010u;
    a_lo = __vsubss4(((ql >> 0) & 0x0F0F0F0Fu) | h0, 0x10101010u);
    a_hi = __vsubss4(((ql >> 4) & 0x0F0F0F0Fu) | h1, 0x10101010u);
}

/* ============================================================================
 * Two-stage cp.async.cg.16 raw-to-SMEM Q6_K loader + SMEM-to-ldmatrix unpacker
 *
 * Each Q6_K block is 210 bytes (2-byte aligned). Aligning down to 16 bytes
 * yields an even offset align_off in [0, 14] and spans at most 14 + 210 = 224
 * bytes (14 x 16-byte chunks). Whenever tile_m + BM < rows or kb + 1 < n_k256,
 * at least 420 bytes follow the block start inside the weight tensor, so all
 * 14 chunks load via branchless 16-byte cp.async.cg. On the sole trailing
 * boundary block (grow == rows - 1 && kb == n_k256 - 1), chunk 13 copies only
 * the exact (2 + align_off) / 2 valid uint16_t words.
 * ============================================================================ */

template <int BM, bool W_EVICT_FIRST = false>
__device__ __forceinline__ void issue_w_q6_k_raw(
        uint8_t *s_raw,
        const uint8_t * __restrict__ w,
        int kb, int tile_m, int rows, int n_k256_total, int tx) {
    const size_t row_bytes = static_cast<size_t>(n_k256_total) * 210u;
    const size_t k_off     = static_cast<size_t>(kb) * 210u;
    const int max_row = rows - 1;
    const bool safe_bulk = (tile_m + BM < rows) || (kb + 1 < n_k256_total);

    int r = tx / 14;
    int c = tx - r * 14;

    constexpr int CHUNKS_TOTAL = BM * 14;
    constexpr int STEPS = (CHUNKS_TOTAL + 255) / 256;
    if (safe_bulk) {
        if constexpr (BM == 128) {
            #pragma unroll 1
            for (int s = 0; s < STEPS; ++s) {
                const int grow = min(tile_m + r, max_row);
                const uint8_t *bptr = w + static_cast<size_t>(grow) * row_bytes + k_off;
                const uint32_t align_off = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(bptr) & 15u);
                if constexpr (W_EVICT_FIRST) {
                    cp_async_cg_16_evict_first(s_raw + r * 224 + c * 16, (bptr - align_off) + c * 16,
                                               true, l2_policy_evict_first());
                } else {
                    cp_async_cg_16(s_raw + r * 224 + c * 16, (bptr - align_off) + c * 16, true);
                }
                r += 18;
                c += 4;
                if (c >= 14) { c -= 14; r += 1; }
            }
        } else {
            #pragma unroll
            for (int s = 0; s < STEPS; ++s) {
                if (CHUNKS_TOTAL % 256 == 0 || s * 256 + tx < CHUNKS_TOTAL) {
                    const int grow = min(tile_m + r, max_row);
                    const uint8_t *bptr = w + static_cast<size_t>(grow) * row_bytes + k_off;
                    const uint32_t align_off = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(bptr) & 15u);
                    if constexpr (W_EVICT_FIRST) {
                        cp_async_cg_16_evict_first(s_raw + r * 224 + c * 16,
                                                   (bptr - align_off) + c * 16, true,
                                                   l2_policy_evict_first());
                    } else {
                        cp_async_cg_16(s_raw + r * 224 + c * 16, (bptr - align_off) + c * 16, true);
                    }
                }
                r += 18;
                c += 4;
                if (c >= 14) { c -= 14; r += 1; }
            }
        }
    } else {
        #pragma unroll 1
        for (int s = 0; s < STEPS; ++s) {
            if (CHUNKS_TOTAL % 256 == 0 || s * 256 + tx < CHUNKS_TOTAL) {
                const int grow = min(tile_m + r, max_row);
                const uint8_t *bptr = w + static_cast<size_t>(grow) * row_bytes + k_off;
                const uint32_t align_off = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(bptr) & 15u);
                const uint8_t *src = (bptr - align_off) + c * 16;
                uint8_t *dst = s_raw + r * 224 + c * 16;
                if (c < 13 || grow < max_row) {
                    if constexpr (W_EVICT_FIRST) {
                        cp_async_cg_16_evict_first(dst, src, true, l2_policy_evict_first());
                    } else {
                        cp_async_cg_16(dst, src, true);
                    }
                } else {
                    const int n_u16 = static_cast<int>((2u + align_off) >> 1);
                    const uint16_t *s16 = reinterpret_cast<const uint16_t *>(src);
                    uint16_t *d16 = reinterpret_cast<uint16_t *>(dst);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < n_u16) d16[i] = s16[i];
                    }
                }
            }
            r += 18;
            c += 4;
            if (c >= 14) { c -= 14; r += 1; }
        }
    }
}

template <int BM>
__device__ __forceinline__ void unpack_w_q6_k_half(
        uint32_t *s_wq_u32,
        float *s_wsc,
        const uint8_t *s_raw,
        uint32_t w_align,
        int kb, int half, int tile_m, int rows, int n_k256_total, int tx) {
    const int sub_row_id = tx >> 4;
    const int txi = tx & 15;
    const int qh_idx = txi & 7;
    const int qh_sh = ((txi >> 3) & 1) << 1;
    const int swiz0 = swiz_word_idx(sub_row_id, txi + 0);
    const int swiz1 = swiz_word_idx(sub_row_id, txi + 16);
    const int max_row = rows - 1;
    const uint32_t n_k256_u = static_cast<uint32_t>(n_k256_total);
    const uint32_t kb_u = static_cast<uint32_t>(kb);

    constexpr int STEPS = BM / 16;
    if constexpr (BM == 128) {
        #pragma unroll 1
        for (int s = 0; s < STEPS; ++s) {
            const int r = s * 16 + sub_row_id;
            const int grow = min(tile_m + r, max_row);
            /* 210 mod 16 == 2; unsigned 32-bit multiply is exact mod 16. */
            const uint32_t align_off =
                (w_align + (static_cast<uint32_t>(grow) * n_k256_u + kb_u) * 2u) & 15u;
            const uint8_t *sr = s_raw + r * 224 + align_off;

            const uint32_t ql = load_u32_b2(sr + half * 64 + txi * 4);
            const uint32_t qh = load_u32_b2(sr + 128 + half * 32 + qh_idx * 4);

            const uint32_t ql0 = (ql >> 0) & 0x0F0F0F0Fu;
            const uint32_t ql1 = (ql >> 4) & 0x0F0F0F0Fu;
            const uint32_t qh0 = ((qh >> qh_sh) << 4) & 0x30303030u;
            const uint32_t qh1 =  (qh >> qh_sh)       & 0x30303030u;

            s_wq_u32[r * 32 + swiz0] = __vsubss4(ql0 | qh0, 0x20202020u);
            s_wq_u32[r * 32 + swiz1] = __vsubss4(ql1 | qh1, 0x20202020u);

            if (txi < 8) {
                const float d = load_half_b2(sr + 208);
                const int8_t sc = reinterpret_cast<const int8_t *>(sr + 192 + half * 8)[txi];
                s_wsc[r * 8 + txi] = d * static_cast<float>(sc);
            }
        }
    } else {
        #pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            const int r = s * 16 + sub_row_id;
            const int grow = min(tile_m + r, max_row);
            const uint32_t align_off =
                (w_align + (static_cast<uint32_t>(grow) * n_k256_u + kb_u) * 2u) & 15u;
            const uint8_t *sr = s_raw + r * 224 + align_off;

            const uint32_t ql = load_u32_b2(sr + half * 64 + txi * 4);
            const uint32_t qh = load_u32_b2(sr + 128 + half * 32 + qh_idx * 4);

            const uint32_t ql0 = (ql >> 0) & 0x0F0F0F0Fu;
            const uint32_t ql1 = (ql >> 4) & 0x0F0F0F0Fu;
            const uint32_t qh0 = ((qh >> qh_sh) << 4) & 0x30303030u;
            const uint32_t qh1 =  (qh >> qh_sh)       & 0x30303030u;

            s_wq_u32[r * 32 + swiz0] = __vsubss4(ql0 | qh0, 0x20202020u);
            s_wq_u32[r * 32 + swiz1] = __vsubss4(ql1 | qh1, 0x20202020u);

            if (txi < 8) {
                const float d = load_half_b2(sr + 208);
                const int8_t sc = reinterpret_cast<const int8_t *>(sr + 192 + half * 8)[txi];
                s_wsc[r * 8 + txi] = d * static_cast<float>(sc);
            }
        }
    }
}

/* ============================================================================
 * Shared-memory sizing
 * ============================================================================ */

template <WeightType WTYPE, bool SUB256_K = false>
__host__ __device__ constexpr int w_stage_bytes(int BM) {
    if constexpr (WTYPE == WeightType::Q8_0) {
        return SUB256_K ? (BM * kQ8SmemRowStride) : (BM * 272);
    } else if constexpr (WTYPE == WeightType::Q5_0) {
        return SUB256_K ? (BM * kQ5SmemRowStride) : (BM * 176);
    } else {
        return BM * 128 + BM * 32;
    }
}

template <WeightType WTYPE, bool SUB256_K = false, bool NVFP4_RAW_PIPE = false>
__host__ __device__ constexpr int w_total_bytes(int BM, int BN) {
    if constexpr (WTYPE == WeightType::Q6_K) {
        const int raw_bufs = (BN <= 32) ? 2 : 1;
        return raw_bufs * (BM * 224) + BM * 160;
    } else if constexpr (WTYPE == WeightType::NVFP4 && NVFP4_RAW_PIPE) {
        return BM * 80 + BM * 160;
    } else {
        return 2 * w_stage_bytes<WTYPE, SUB256_K>(BM);
    }
}

template <WeightType WTYPE>
__host__ __device__ constexpr int xq_stage_bytes(int BN) {
    if constexpr (WTYPE == WeightType::Q8_0) {
        return (BN <= 32) ? (BN * 128) : (BN * 64);
    } else {
        return BN * 128;
    }
}

template <WeightType WTYPE>
__host__ __device__ constexpr int xd_stage_bytes(int BN) {
    if constexpr (WTYPE == WeightType::Q8_0) {
        return ((BN <= 32) ? 4 : 2) * BN * static_cast<int>(sizeof(float));
    } else {
        return 4 * BN * static_cast<int>(sizeof(float));
    }
}

template <WeightType WTYPE, int BM, int BN, bool SUB256_K = false, bool NVFP4_RAW_PIPE = false>
__host__ __device__ constexpr size_t type_smem_bytes() {
    constexpr size_t smem_main =
        static_cast<size_t>(w_total_bytes<WTYPE, SUB256_K, NVFP4_RAW_PIPE>(BM, BN)) +
        2u * static_cast<size_t>(xq_stage_bytes<WTYPE>(BN)) +
        2u * static_cast<size_t>(xd_stage_bytes<WTYPE>(BN));
    constexpr size_t smem_epi = static_cast<size_t>(BM) * static_cast<size_t>(BN) * sizeof(float);
    return (smem_main > smem_epi) ? smem_main : smem_epi;
}

/* ============================================================================
 * Unified K=256 Tile Processor for Q8_0, Q5_0, Q6_K, and NVFP4
 * ============================================================================ */

template <WeightType WTYPE, int BM, int BN, int WARPS_M, int WARPS_N, bool TRAILING_SYNC,
          bool GROUPED = false, bool W_EVICT_FIRST = false, bool SUB256_K = false,
          bool NVFP4_RAW_PIPE = false>
__device__ __forceinline__ void process_typed_tile(
        uint8_t *smem,
        const uint8_t * __restrict__ w,
        const int8_t  * __restrict__ x_qs,
        const float   * __restrict__ x_ds,
        float * __restrict__ dst,
        float * __restrict__ fixup_buf,
        uint32_t * __restrict__ sk_flags,
        uint32_t sk_epoch,
        const uint32_t *sk_epi,
        const float * __restrict__ y_scale,
        const int * __restrict__ ids_dst,
        int *s_dst_col,
        int rows, int col_end, int x_cols, int x_cols_pad, int ld,
        int k_total,
        int tile_m, int tile_n,
        int kb_start, int kb_end) {
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int M_TILES = WM / 16;
    constexpr int N_TILES = WN / 8;
    constexpr int N_GRP   = (N_TILES >= 8) ? 4 : N_TILES;

    constexpr int W_STAGE_BYTES  = w_stage_bytes<WTYPE, SUB256_K>(BM);
    constexpr int W_TOTAL_BYTES  = w_total_bytes<WTYPE, SUB256_K, NVFP4_RAW_PIPE>(BM, BN);
    constexpr int XQ_STAGE_BYTES = xq_stage_bytes<WTYPE>(BN);
    constexpr int XD_STAGE_BYTES = xd_stage_bytes<WTYPE>(BN);

    constexpr int XQ_BASE = W_TOTAL_BYTES;
    constexpr int XD_BASE = XQ_BASE + 2 * XQ_STAGE_BYTES;

    auto sw_ptr  = [&](int buf) -> uint8_t * { return smem + buf * W_STAGE_BYTES; };
    auto sxq_ptr = [&](int buf) -> uint8_t * { return smem + XQ_BASE + buf * XQ_STAGE_BYTES; };
    auto sxd_ptr = [&](int buf) -> float *   { return reinterpret_cast<float *>(smem + XD_BASE + buf * XD_STAGE_BYTES); };

    const int tx = static_cast<int>(threadIdx.x);
    const int warp_id = tx >> 5;
    const int lane = tx & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;

    const int warp_m = (warp_id / WARPS_N) * WM;
    const int warp_n = (warp_id % WARPS_N) * WN;

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    if constexpr (WTYPE == WeightType::Q8_0) {
        const int n_k256_total = k_total >> 8;
        const int n_k64_total  = k_total >> 6;
        int q8_row_off0[M_TILES], q8_row_off1[M_TILES];
        if constexpr (SUB256_K) {
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int r0 = warp_m + mi * 16 + group_id;
                const int g0 = min(tile_m + r0, rows - 1);
                const int g1 = min(tile_m + r0 + 8, rows - 1);
                const uint32_t a0 = (static_cast<uint32_t>(g0) * static_cast<uint32_t>(n_k64_total) * 4u) & 15u;
                const uint32_t a1 = (static_cast<uint32_t>(g1) * static_cast<uint32_t>(n_k64_total) * 4u) & 15u;
                q8_row_off0[mi] = r0 * kQ8SmemRowStride + static_cast<int>(a0);
                q8_row_off1[mi] = (r0 + 8) * kQ8SmemRowStride + static_cast<int>(a1);
            }
        }
        auto issue_w_q8 = [&](uint8_t *dst_w, int kb) {
            if constexpr (SUB256_K) {
                issue_w_q8_0_k256_k64<BM, W_EVICT_FIRST>(dst_w, w, kb, tile_m, rows, n_k64_total, tx);
            } else {
                issue_w_q8_0_k256<BM, W_EVICT_FIRST>(dst_w, w, kb, tile_m, rows, n_k256_total, tx);
            }
        };
        if constexpr (BN <= 32) {
            issue_w_q8(sw_ptr(0), kb_start);
            issue_x_k128<BN, false, GROUPED>(sxq_ptr(0), sxd_ptr(0), nullptr, x_qs, x_ds, kb_start * 2, tile_n, col_end, x_cols, x_cols_pad, tx);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            auto run_q8_sub128 = [&](const uint8_t *sw, const uint8_t *sxq, const float *sxd,
                                     int g256, int g128, auto even_tag) {
                constexpr bool EVEN_G = decltype(even_tag)::value;
                uint32_t a_frag[M_TILES][4];
                float dA0[M_TILES], dA1[M_TILES];
                if constexpr (BM == 128 && GROUPED) { asm volatile("" : "+r"(g256)); }
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    if constexpr (SUB256_K) {
                        if constexpr (!TRAILING_SYNC) {
                            const int r0 = warp_m + mi * 16 + group_id;
                            const int g0 = min(tile_m + r0, rows - 1);
                            const int g1 = min(tile_m + r0 + 8, rows - 1);
                            const uint32_t a0 = (static_cast<uint32_t>(g0) * static_cast<uint32_t>(n_k64_total) * 4u) & 15u;
                            const uint32_t a1 = (static_cast<uint32_t>(g1) * static_cast<uint32_t>(n_k64_total) * 4u) & 15u;
                            load_q8_0_row<EVEN_G>(a_frag[mi][0], a_frag[mi][2], dA0[mi],
                                                  sw + r0 * kQ8SmemRowStride + static_cast<int>(a0) + g256 * 34, tid);
                            load_q8_0_row<EVEN_G>(a_frag[mi][1], a_frag[mi][3], dA1[mi],
                                                  sw + (r0 + 8) * kQ8SmemRowStride + static_cast<int>(a1) + g256 * 34, tid);
                        } else {
                            load_q8_0_row<EVEN_G>(a_frag[mi][0], a_frag[mi][2], dA0[mi],
                                                  sw + q8_row_off0[mi] + g256 * 34, tid);
                            load_q8_0_row<EVEN_G>(a_frag[mi][1], a_frag[mi][3], dA1[mi],
                                                  sw + q8_row_off1[mi] + g256 * 34, tid);
                        }
                    } else {
                        const int r0 = warp_m + mi * 16 + group_id;
                        load_q8_0_row<EVEN_G>(a_frag[mi][0], a_frag[mi][2], dA0[mi],
                                              sw + r0 * 272 + g256 * 34, tid);
                        load_q8_0_row<EVEN_G>(a_frag[mi][1], a_frag[mi][3], dA1[mi],
                                              sw + (r0 + 8) * 272 + g256 * 34, tid);
                    }
                }

                const int b_ch = g128 * 2 + ((lane >> 3) & 1);
                #pragma unroll
                for (int n0 = 0; n0 < N_TILES; n0 += N_GRP) {
                    uint32_t b0[N_GRP], b1[N_GRP];
                    float2 dB[N_GRP];
                    #pragma unroll
                    for (int k = 0; k < N_GRP; ++k) {
                        const int col0 = warp_n + (n0 + k) * 8;
                        const int c_ld = col0 + (lane & 7);
                        const int swiz_ch = b_ch ^ (c_ld & 7);
                        ldmatrix_x2(b0[k], b1[k], sxq + c_ld * 128 + swiz_ch * 16);
                        dB[k] = *reinterpret_cast<const float2 *>(
                            sxd + g128 * BN + col0 + tid * 2);
                    }

                    #pragma unroll
                    for (int k = 0; k < N_GRP; ++k) {
                        const int ni = n0 + k;
                        int c_reg[M_TILES][4];
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            mma_m16n8k32_s8(
                                c_reg[mi][0], c_reg[mi][1], c_reg[mi][2], c_reg[mi][3],
                                a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                b0[k], b1[k]);
                        }
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            const float s00 = dA0[mi] * dB[k].x;
                            const float s01 = dA0[mi] * dB[k].y;
                            const float s10 = dA1[mi] * dB[k].x;
                            const float s11 = dA1[mi] * dB[k].y;
                            acc[mi][ni][0] = fmaf(s00, static_cast<float>(c_reg[mi][0]), acc[mi][ni][0]);
                            acc[mi][ni][1] = fmaf(s01, static_cast<float>(c_reg[mi][1]), acc[mi][ni][1]);
                            acc[mi][ni][2] = fmaf(s10, static_cast<float>(c_reg[mi][2]), acc[mi][ni][2]);
                            acc[mi][ni][3] = fmaf(s11, static_cast<float>(c_reg[mi][3]), acc[mi][ni][3]);
                        }
                    }
                }
            };

            #pragma unroll 1
            for (int kb = kb_start; kb < kb_end; ++kb) {
                const int w_cur = (kb - kb_start) & 1;
                const int w_nxt = w_cur ^ 1;
                const bool has_next = (kb + 1) < kb_end;
                const bool has_hi = (kb * 4 + 2) < n_k64_total;
                const uint8_t *sw = sw_ptr(w_cur);
                if constexpr (BM == 128 && (SUB256_K || TRAILING_SYNC || GROUPED)) { asm volatile("" : "+r"(tile_m), "+r"(tile_n), "+l"(sw)); }

                if (has_hi) {
                    issue_x_k128<BN, false, GROUPED>(sxq_ptr(1), sxd_ptr(1), nullptr, x_qs, x_ds, kb * 2 + 1, tile_n, col_end, x_cols, x_cols_pad, tx);
                    cp_async_commit();
                    if (has_next) {
                        issue_w_q8(sw_ptr(w_nxt), kb + 1);
                        cp_async_commit();
                    }
                }

                #pragma unroll 1
                for (int gp = 0; gp < 2; ++gp) {
                    run_q8_sub128(sw, sxq_ptr(0), sxd_ptr(0), gp * 2 + 0, gp * 2 + 0, std::true_type{});
                    run_q8_sub128(sw, sxq_ptr(0), sxd_ptr(0), gp * 2 + 1, gp * 2 + 1, std::false_type{});
                }

                if (!has_hi) {
                    break;
                }

                if (has_next) cp_async_wait<1>(); else cp_async_wait<0>();
                __syncthreads();

                if (has_next) {
                    issue_x_k128<BN, false, GROUPED>(sxq_ptr(0), sxd_ptr(0), nullptr, x_qs, x_ds, (kb + 1) * 2, tile_n, col_end, x_cols, x_cols_pad, tx);
                    cp_async_commit();
                }

                #pragma unroll 1
                for (int gp = 0; gp < 2; ++gp) {
                    run_q8_sub128(sw, sxq_ptr(1), sxd_ptr(1), 4 + gp * 2 + 0, gp * 2 + 0, std::true_type{});
                    run_q8_sub128(sw, sxq_ptr(1), sxd_ptr(1), 4 + gp * 2 + 1, gp * 2 + 1, std::false_type{});
                }

                if (has_next) {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }
        } else {
            issue_w_q8(sw_ptr(0), kb_start);
            issue_x_k64<BN, GROUPED>(sxq_ptr(0), sxd_ptr(0), x_qs, x_ds, kb_start * 4, tile_n, col_end, x_cols, x_cols_pad, tx);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            auto run_q8_sub = [&](const uint8_t *sw, const uint8_t *sxq, const float *sxd,
                                  int g256, int g64, auto even_tag) {
                constexpr bool EVEN_G = decltype(even_tag)::value;
                uint32_t a_frag[M_TILES][4];
                float dA0[M_TILES], dA1[M_TILES];
                if constexpr (BM == 128 && GROUPED) { asm volatile("" : "+r"(g256)); }
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    if constexpr (SUB256_K) {
                        if constexpr (!TRAILING_SYNC) {
                            const int r0 = warp_m + mi * 16 + group_id;
                            const int g0 = min(tile_m + r0, rows - 1);
                            const int g1 = min(tile_m + r0 + 8, rows - 1);
                            const uint32_t a0 = (static_cast<uint32_t>(g0) * static_cast<uint32_t>(n_k64_total) * 4u) & 15u;
                            const uint32_t a1 = (static_cast<uint32_t>(g1) * static_cast<uint32_t>(n_k64_total) * 4u) & 15u;
                            load_q8_0_row<EVEN_G>(a_frag[mi][0], a_frag[mi][2], dA0[mi],
                                                  sw + r0 * kQ8SmemRowStride + static_cast<int>(a0) + g256 * 34, tid);
                            load_q8_0_row<EVEN_G>(a_frag[mi][1], a_frag[mi][3], dA1[mi],
                                                  sw + (r0 + 8) * kQ8SmemRowStride + static_cast<int>(a1) + g256 * 34, tid);
                        } else {
                            load_q8_0_row<EVEN_G>(a_frag[mi][0], a_frag[mi][2], dA0[mi],
                                                  sw + q8_row_off0[mi] + g256 * 34, tid);
                            load_q8_0_row<EVEN_G>(a_frag[mi][1], a_frag[mi][3], dA1[mi],
                                                  sw + q8_row_off1[mi] + g256 * 34, tid);
                        }
                    } else {
                        const int r0 = warp_m + mi * 16 + group_id;
                        load_q8_0_row<EVEN_G>(a_frag[mi][0], a_frag[mi][2], dA0[mi],
                                              sw + r0 * 272 + g256 * 34, tid);
                        load_q8_0_row<EVEN_G>(a_frag[mi][1], a_frag[mi][3], dA1[mi],
                                              sw + (r0 + 8) * 272 + g256 * 34, tid);
                    }
                }

                const int b_ch = g64 * 2 + ((lane >> 3) & 1);
                #pragma unroll
                for (int n0 = 0; n0 < N_TILES; n0 += N_GRP) {
                    uint32_t b0[N_GRP], b1[N_GRP];
                    float2 dB[N_GRP];
                    #pragma unroll
                    for (int k = 0; k < N_GRP; ++k) {
                        const int col0 = warp_n + (n0 + k) * 8;
                        const int c_ld = col0 + (lane & 7);
                        const int swiz_ch = b_ch ^ ((c_ld >> 1) & 3);
                        ldmatrix_x2(b0[k], b1[k], sxq + c_ld * 64 + swiz_ch * 16);
                        dB[k] = *reinterpret_cast<const float2 *>(
                            sxd + g64 * BN + col0 + tid * 2);
                    }

                    #pragma unroll
                    for (int k = 0; k < N_GRP; ++k) {
                        const int ni = n0 + k;
                        int c_reg[M_TILES][4];
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            mma_m16n8k32_s8(
                                c_reg[mi][0], c_reg[mi][1], c_reg[mi][2], c_reg[mi][3],
                                a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                b0[k], b1[k]);
                        }
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            const float s00 = dA0[mi] * dB[k].x;
                            const float s01 = dA0[mi] * dB[k].y;
                            const float s10 = dA1[mi] * dB[k].x;
                            const float s11 = dA1[mi] * dB[k].y;
                            acc[mi][ni][0] = fmaf(s00, static_cast<float>(c_reg[mi][0]), acc[mi][ni][0]);
                            acc[mi][ni][1] = fmaf(s01, static_cast<float>(c_reg[mi][1]), acc[mi][ni][1]);
                            acc[mi][ni][2] = fmaf(s10, static_cast<float>(c_reg[mi][2]), acc[mi][ni][2]);
                            acc[mi][ni][3] = fmaf(s11, static_cast<float>(c_reg[mi][3]), acc[mi][ni][3]);
                        }
                    }
                }
            };

            #pragma unroll 1
            for (int kb = kb_start; kb < kb_end; ++kb) {
                const int w_cur = (kb - kb_start) & 1;
                const int w_nxt = w_cur ^ 1;
                const bool has_next = (kb + 1) < kb_end;
                const bool has_hi = (kb * 4 + 2) < n_k64_total;
                const uint8_t *sw = sw_ptr(w_cur);
                if constexpr (BM == 128 && (SUB256_K || TRAILING_SYNC || GROUPED)) { asm volatile("" : "+r"(tile_m), "+r"(tile_n), "+l"(sw)); }

                if (has_hi) {
                    issue_x_k64<BN, GROUPED>(sxq_ptr(1), sxd_ptr(1), x_qs, x_ds, kb * 4 + 1, tile_n, col_end, x_cols, x_cols_pad, tx);
                    cp_async_commit();
                    if (has_next) {
                        issue_w_q8(sw_ptr(w_nxt), kb + 1);
                        cp_async_commit();
                    }

                    run_q8_sub(sw, sxq_ptr(0), sxd_ptr(0), 0, 0, std::true_type{});
                    run_q8_sub(sw, sxq_ptr(0), sxd_ptr(0), 1, 1, std::false_type{});

                    if (has_next) cp_async_wait<1>(); else cp_async_wait<0>();
                    __syncthreads();

                    #pragma unroll 1
                    for (int q = 1; q < 3; ++q) {
                        const int x_cur = q & 1;
                        const int x_nxt = x_cur ^ 1;
                        issue_x_k64<BN, GROUPED>(sxq_ptr(x_nxt), sxd_ptr(x_nxt), x_qs, x_ds, kb * 4 + q + 1, tile_n, col_end, x_cols, x_cols_pad, tx);
                        cp_async_commit();

                        run_q8_sub(sw, sxq_ptr(x_cur), sxd_ptr(x_cur), q * 2 + 0, 0, std::true_type{});
                        run_q8_sub(sw, sxq_ptr(x_cur), sxd_ptr(x_cur), q * 2 + 1, 1, std::false_type{});

                        cp_async_wait<0>();
                        __syncthreads();
                    }

                    if (has_next) {
                        issue_x_k64<BN, GROUPED>(sxq_ptr(0), sxd_ptr(0), x_qs, x_ds, (kb + 1) * 4, tile_n, col_end, x_cols, x_cols_pad, tx);
                        cp_async_commit();
                    }

                    run_q8_sub(sw, sxq_ptr(1), sxd_ptr(1), 6, 0, std::true_type{});
                    run_q8_sub(sw, sxq_ptr(1), sxd_ptr(1), 7, 1, std::false_type{});

                    if (has_next) {
                        cp_async_wait<0>();
                        __syncthreads();
                    }
                } else {
                    const bool has_q1 = (kb * 4 + 1) < n_k64_total;
                    if (has_q1) {
                        issue_x_k64<BN, GROUPED>(sxq_ptr(1), sxd_ptr(1), x_qs, x_ds, kb * 4 + 1, tile_n, col_end, x_cols, x_cols_pad, tx);
                        cp_async_commit();
                    }
                    run_q8_sub(sw, sxq_ptr(0), sxd_ptr(0), 0, 0, std::true_type{});
                    run_q8_sub(sw, sxq_ptr(0), sxd_ptr(0), 1, 1, std::false_type{});
                    if (has_q1) {
                        cp_async_wait<0>();
                        __syncthreads();
                        run_q8_sub(sw, sxq_ptr(1), sxd_ptr(1), 2, 0, std::true_type{});
                        run_q8_sub(sw, sxq_ptr(1), sxd_ptr(1), 3, 1, std::false_type{});
                    }
                    break;
                }
            }
        }
    } else if constexpr (WTYPE == WeightType::Q5_0) {
        const int n_k256_total = k_total >> 8;
        const int n_k64_total  = k_total >> 6;
        int q5_row_off0[M_TILES], q5_row_off1[M_TILES];
        if constexpr (SUB256_K) {
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int r0 = warp_m + mi * 16 + group_id;
                const int g0 = min(tile_m + r0, rows - 1);
                const int g1 = min(tile_m + r0 + 8, rows - 1);
                const uint32_t a0 = (static_cast<uint32_t>(g0) * static_cast<uint32_t>(n_k64_total) * 12u) & 15u;
                const uint32_t a1 = (static_cast<uint32_t>(g1) * static_cast<uint32_t>(n_k64_total) * 12u) & 15u;
                q5_row_off0[mi] = r0 * kQ5SmemRowStride + static_cast<int>(a0);
                q5_row_off1[mi] = (r0 + 8) * kQ5SmemRowStride + static_cast<int>(a1);
            }
        }
        auto issue_w_q5 = [&](uint8_t *dst_w, int kb) {
            if constexpr (SUB256_K) {
                issue_w_q5_0_k256_k64<BM, W_EVICT_FIRST>(dst_w, w, kb, tile_m, rows, n_k64_total, tx);
            } else {
                issue_w_q5_0_k256<BM, W_EVICT_FIRST>(dst_w, w, kb, tile_m, rows, n_k256_total, tx);
            }
        };
        issue_w_q5(sw_ptr(0), kb_start);
        issue_x_k128<BN, false, GROUPED>(sxq_ptr(0), sxd_ptr(0), nullptr, x_qs, x_ds, kb_start * 2, tile_n, col_end, x_cols, x_cols_pad, tx);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        auto run_q5_sub = [&](const uint8_t *sw, const uint8_t *sxq, const float *sxd,
                              int g256, int g128, auto even_tag) {
            constexpr bool EVEN_G = decltype(even_tag)::value;
            uint32_t a_frag[M_TILES][4];
            float dA0[M_TILES], dA1[M_TILES];
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                if constexpr (SUB256_K) {
                    load_q5_0_row<EVEN_G>(a_frag[mi][0], a_frag[mi][2], dA0[mi],
                                          sw + q5_row_off0[mi] + g256 * 22, tid);
                    load_q5_0_row<EVEN_G>(a_frag[mi][1], a_frag[mi][3], dA1[mi],
                                          sw + q5_row_off1[mi] + g256 * 22, tid);
                } else {
                    const int r0 = warp_m + mi * 16 + group_id;
                    load_q5_0_row<EVEN_G>(a_frag[mi][0], a_frag[mi][2], dA0[mi],
                                          sw + r0 * 176 + g256 * 22, tid);
                    load_q5_0_row<EVEN_G>(a_frag[mi][1], a_frag[mi][3], dA1[mi],
                                          sw + (r0 + 8) * 176 + g256 * 22, tid);
                }
            }

            const int b_ch = g128 * 2 + ((lane >> 3) & 1);
            #pragma unroll
            for (int n0 = 0; n0 < N_TILES; n0 += N_GRP) {
                uint32_t b0[N_GRP], b1[N_GRP];
                float2 dB[N_GRP];
                #pragma unroll
                for (int k = 0; k < N_GRP; ++k) {
                    const int col0 = warp_n + (n0 + k) * 8;
                    const int c_ld = col0 + (lane & 7);
                    const int swiz_ch = b_ch ^ (c_ld & 7);
                    ldmatrix_x2(b0[k], b1[k], sxq + c_ld * 128 + swiz_ch * 16);
                    dB[k] = *reinterpret_cast<const float2 *>(
                        sxd + g128 * BN + col0 + tid * 2);
                }

                #pragma unroll
                for (int k = 0; k < N_GRP; ++k) {
                    const int ni = n0 + k;
                    int c_reg[M_TILES][4];
                    #pragma unroll
                    for (int mi = 0; mi < M_TILES; ++mi) {
                        mma_m16n8k32_s8(
                            c_reg[mi][0], c_reg[mi][1], c_reg[mi][2], c_reg[mi][3],
                            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            b0[k], b1[k]);
                    }
                    #pragma unroll
                    for (int mi = 0; mi < M_TILES; ++mi) {
                        const float s00 = dA0[mi] * dB[k].x;
                        const float s01 = dA0[mi] * dB[k].y;
                        const float s10 = dA1[mi] * dB[k].x;
                        const float s11 = dA1[mi] * dB[k].y;
                        acc[mi][ni][0] = fmaf(s00, static_cast<float>(c_reg[mi][0]), acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(s01, static_cast<float>(c_reg[mi][1]), acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(s10, static_cast<float>(c_reg[mi][2]), acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(s11, static_cast<float>(c_reg[mi][3]), acc[mi][ni][3]);
                    }
                }
            }
        };

        for (int kb = kb_start; kb < kb_end; ++kb) {
            const int w_cur = (kb - kb_start) & 1;
            const int w_nxt = w_cur ^ 1;
            const bool has_next = (kb + 1) < kb_end;
            const bool has_hi = (kb * 4 + 2) < n_k64_total;
            const uint8_t *sw = sw_ptr(w_cur);

            if (has_hi) {
                issue_x_k128<BN, false, GROUPED>(sxq_ptr(1), sxd_ptr(1), nullptr, x_qs, x_ds, kb * 2 + 1, tile_n, col_end, x_cols, x_cols_pad, tx);
                cp_async_commit();
                if (has_next) {
                    issue_w_q5(sw_ptr(w_nxt), kb + 1);
                    cp_async_commit();
                }
            }

            #pragma unroll 1
            for (int gp = 0; gp < 2; ++gp) {
                run_q5_sub(sw, sxq_ptr(0), sxd_ptr(0), gp * 2 + 0, gp * 2 + 0, std::true_type{});
                run_q5_sub(sw, sxq_ptr(0), sxd_ptr(0), gp * 2 + 1, gp * 2 + 1, std::false_type{});
            }

            if (!has_hi) {
                break;
            }

            if (has_next) cp_async_wait<1>(); else cp_async_wait<0>();
            __syncthreads();

            if (has_next) {
                issue_x_k128<BN, false, GROUPED>(sxq_ptr(0), sxd_ptr(0), nullptr, x_qs, x_ds, (kb + 1) * 2, tile_n, col_end, x_cols, x_cols_pad, tx);
                cp_async_commit();
            }

            #pragma unroll 1
            for (int gp = 0; gp < 2; ++gp) {
                run_q5_sub(sw, sxq_ptr(1), sxd_ptr(1), 4 + gp * 2 + 0, gp * 2 + 0, std::true_type{});
                run_q5_sub(sw, sxq_ptr(1), sxd_ptr(1), 4 + gp * 2 + 1, gp * 2 + 1, std::false_type{});
            }

            if (has_next) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    } else {
        auto run_k16_scaled_half = [&](const uint8_t *swq, const float *swsc,
                                       const uint8_t *sxq, const float *sxd) {
            constexpr int K16_N_GRP = (N_TILES >= 8) ? 2 : N_TILES;
            #pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                uint32_t a_frag[M_TILES][4];
                float2 s0[M_TILES], s1[M_TILES];
                const int a_ch = g * 2 + ((lane >> 4) & 1);
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    const int r = warp_m + mi * 16 + (lane & 15);
                    const int swiz_ch = a_ch ^ (r & 7);
                    ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                swq + r * 128 + swiz_ch * 16);
                    const int r0 = warp_m + mi * 16 + group_id;
                    s0[mi] = *reinterpret_cast<const float2 *>(swsc + r0 * 8 + g * 2);
                    s1[mi] = *reinterpret_cast<const float2 *>(swsc + (r0 + 8) * 8 + g * 2);
                }

                const int b_ch = g * 2 + ((lane >> 3) & 1);
                #pragma unroll
                for (int n0 = 0; n0 < N_TILES; n0 += K16_N_GRP) {
                    uint32_t b0[K16_N_GRP], b1[K16_N_GRP];
                    float2 dB[K16_N_GRP];
                    #pragma unroll
                    for (int k = 0; k < K16_N_GRP; ++k) {
                        const int col0 = warp_n + (n0 + k) * 8;
                        const int c_ld = col0 + (lane & 7);
                        const int swiz_ch = b_ch ^ (c_ld & 7);
                        ldmatrix_x2(b0[k], b1[k], sxq + c_ld * 128 + swiz_ch * 16);
                        dB[k] = *reinterpret_cast<const float2 *>(
                            sxd + g * BN + col0 + tid * 2);
                    }

                    #pragma unroll
                    for (int k = 0; k < K16_N_GRP; ++k) {
                        const int ni = n0 + k;
                        int c0[M_TILES][4], c1[M_TILES][4];
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            mma_m16n8k16_s8(c0[mi][0], c0[mi][1], c0[mi][2], c0[mi][3],
                                            a_frag[mi][0], a_frag[mi][1], b0[k]);
                            mma_m16n8k16_s8(c1[mi][0], c1[mi][1], c1[mi][2], c1[mi][3],
                                            a_frag[mi][2], a_frag[mi][3], b1[k]);
                        }
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            const float v0 = fmaf(static_cast<float>(c0[mi][0]), s0[mi].x, static_cast<float>(c1[mi][0]) * s0[mi].y);
                            const float v1 = fmaf(static_cast<float>(c0[mi][1]), s0[mi].x, static_cast<float>(c1[mi][1]) * s0[mi].y);
                            const float v2 = fmaf(static_cast<float>(c0[mi][2]), s1[mi].x, static_cast<float>(c1[mi][2]) * s1[mi].y);
                            const float v3 = fmaf(static_cast<float>(c0[mi][3]), s1[mi].x, static_cast<float>(c1[mi][3]) * s1[mi].y);
                            acc[mi][ni][0] = fmaf(v0, dB[k].x, acc[mi][ni][0]);
                            acc[mi][ni][1] = fmaf(v1, dB[k].y, acc[mi][ni][1]);
                            acc[mi][ni][2] = fmaf(v2, dB[k].x, acc[mi][ni][2]);
                            acc[mi][ni][3] = fmaf(v3, dB[k].y, acc[mi][ni][3]);
                        }
                    }
                }
            }
        };

        if constexpr (WTYPE == WeightType::NVFP4) {
            const int n_k128_total = k_total >> 7;
            if constexpr (NVFP4_RAW_PIPE) {
                uint8_t *s_raw = smem;
                uint8_t *swq   = smem + BM * 80;
                float   *swsc  = reinterpret_cast<float *>(smem + BM * 80 + BM * 128);
                const uint32_t w_align = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(w) & 15u);

                issue_w_nvfp4_raw<BM, W_EVICT_FIRST>(s_raw, w, kb_start, tile_m, rows, n_k128_total, tx);
                issue_x_k128<BN, false, GROUPED>(sxq_ptr(0), sxd_ptr(0), nullptr, x_qs, x_ds,
                                                 kb_start, tile_n, col_end, x_cols, x_cols_pad, tx);
                cp_async_commit();
                cp_async_wait<0>();
                __syncthreads();
                unpack_w_nvfp4_raw<BM>(reinterpret_cast<uint32_t *>(swq), swsc, s_raw, w_align,
                                       kb_start, tile_m, rows, n_k128_total, tx);
                __syncthreads();

                #pragma unroll 1
                for (int kh = kb_start; kh < kb_end; ++kh) {
                    const int cur = (kh - kb_start) & 1;
                    const int nxt = cur ^ 1;
                    const bool has_next = (kh + 1) < kb_end;

                    if (has_next) {
                        issue_w_nvfp4_raw<BM, W_EVICT_FIRST>(s_raw, w, kh + 1, tile_m, rows, n_k128_total, tx);
                        issue_x_k128<BN, false, GROUPED>(sxq_ptr(nxt), sxd_ptr(nxt), nullptr,
                                                         x_qs, x_ds, kh + 1, tile_n, col_end,
                                                         x_cols, x_cols_pad, tx);
                        cp_async_commit();
                    }

                    if constexpr (BM == 128 && GROUPED) { asm volatile("" : "+r"(tile_m), "+r"(tile_n), "+l"(swq), "+l"(swsc)); }
                    run_k16_scaled_half(swq, swsc, sxq_ptr(cur), sxd_ptr(cur));

                    if (has_next) {
                        cp_async_wait<0>();
                        __syncthreads();
                        unpack_w_nvfp4_raw<BM>(reinterpret_cast<uint32_t *>(swq), swsc, s_raw,
                                               w_align, kh + 1, tile_m, rows, n_k128_total, tx);
                        __syncthreads();
                    }
                }
            } else {
                uint32_t d4_reg;
                uint2 qs_reg[BM == 128 ? 4 : 2];
                issue_x_k128<BN, false, GROUPED>(sxq_ptr(0), sxd_ptr(0), nullptr, x_qs, x_ds, kb_start, tile_n, col_end, x_cols, x_cols_pad, tx);
                cp_async_commit();
                prefetch_w_nvfp4<BM>(d4_reg, qs_reg, w, kb_start, tile_m, rows, n_k128_total, tx);
                store_w_nvfp4<BM>(reinterpret_cast<uint32_t *>(sw_ptr(0)),
                                  reinterpret_cast<float *>(sw_ptr(0) + BM * 128),
                                  d4_reg, qs_reg, tx);
                cp_async_wait<0>();
                __syncthreads();

                for (int kh = kb_start; kh < kb_end; ++kh) {
                    const int cur = (kh - kb_start) & 1;
                    const int nxt = cur ^ 1;
                    const bool has_next = (kh + 1) < kb_end;

                    if (has_next) {
                        issue_x_k128<BN, false, GROUPED>(sxq_ptr(nxt), sxd_ptr(nxt), nullptr, x_qs, x_ds, kh + 1, tile_n, col_end, x_cols, x_cols_pad, tx);
                        cp_async_commit();
                        prefetch_w_nvfp4<BM>(d4_reg, qs_reg, w, kh + 1, tile_m, rows, n_k128_total, tx);
                    }

                    run_k16_scaled_half(sw_ptr(cur), reinterpret_cast<const float *>(sw_ptr(cur) + BM * 128),
                                        sxq_ptr(cur), sxd_ptr(cur));

                    if (has_next) {
                        store_w_nvfp4<BM>(reinterpret_cast<uint32_t *>(sw_ptr(nxt)),
                                          reinterpret_cast<float *>(sw_ptr(nxt) + BM * 128),
                                          d4_reg, qs_reg, tx);
                        cp_async_wait<0>();
                        __syncthreads();
                    }
                }
            }
        } else {
            const int n_k256_total = k_total >> 8;
            constexpr int RAW_BUFS    = (BN <= 32) ? 2 : 1;
            constexpr int RAW_STAGE   = BM * 224;
            constexpr int UNPACK_BASE = RAW_BUFS * RAW_STAGE;
            auto sraw_ptr = [&](int b) -> uint8_t * { return smem + b * RAW_STAGE; };
            uint8_t *swq  = smem + UNPACK_BASE;
            float   *swsc = reinterpret_cast<float *>(smem + UNPACK_BASE + BM * 128);
            const uint32_t w_align = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(w) & 15u);

            if constexpr (BN <= 32) {
                issue_w_q6_k_raw<BM, W_EVICT_FIRST>(sraw_ptr(0), w, kb_start, tile_m, rows, n_k256_total, tx);
                issue_x_k128<BN, false, GROUPED>(sxq_ptr(0), sxd_ptr(0), nullptr, x_qs, x_ds, kb_start * 2, tile_n, col_end, x_cols, x_cols_pad, tx);
                cp_async_commit();
                cp_async_wait<0>();
                __syncthreads();

                #pragma unroll 1
                for (int kb = kb_start; kb < kb_end; ++kb) {
                    const int w_cur = (kb - kb_start) & 1;
                    const int w_nxt = w_cur ^ 1;
                    const bool has_next = (kb + 1) < kb_end;

                    issue_x_k128<BN, false, GROUPED>(sxq_ptr(1), sxd_ptr(1), nullptr, x_qs, x_ds, kb * 2 + 1, tile_n, col_end, x_cols, x_cols_pad, tx);
                    cp_async_commit();
                    if (has_next) {
                        issue_w_q6_k_raw<BM, W_EVICT_FIRST>(sraw_ptr(w_nxt), w, kb + 1, tile_m, rows, n_k256_total, tx);
                        cp_async_commit();
                    }

                    unpack_w_q6_k_half<BM>(reinterpret_cast<uint32_t *>(swq), swsc, sraw_ptr(w_cur),
                                           w_align, kb, 0, tile_m, rows, n_k256_total, tx);
                    __syncthreads();
                    run_k16_scaled_half(swq, swsc, sxq_ptr(0), sxd_ptr(0));

                    if (has_next) cp_async_wait<1>(); else cp_async_wait<0>();
                    __syncthreads();

                    if (has_next) {
                        issue_x_k128<BN, false, GROUPED>(sxq_ptr(0), sxd_ptr(0), nullptr, x_qs, x_ds, (kb + 1) * 2, tile_n, col_end, x_cols, x_cols_pad, tx);
                        cp_async_commit();
                    }

                    unpack_w_q6_k_half<BM>(reinterpret_cast<uint32_t *>(swq), swsc, sraw_ptr(w_cur),
                                           w_align, kb, 1, tile_m, rows, n_k256_total, tx);
                    __syncthreads();
                    run_k16_scaled_half(swq, swsc, sxq_ptr(1), sxd_ptr(1));

                    if (has_next) {
                        cp_async_wait<0>();
                        __syncthreads();
                    }
                }
            } else {
                const int kh_start = kb_start * 2;
                const int kh_end   = kb_end * 2;
                issue_w_q6_k_raw<BM, W_EVICT_FIRST>(sraw_ptr(0), w, kb_start, tile_m, rows, n_k256_total, tx);
                issue_x_k128<BN, false, GROUPED>(sxq_ptr(0), sxd_ptr(0), nullptr, x_qs, x_ds, kh_start, tile_n, col_end, x_cols, x_cols_pad, tx);
                cp_async_commit();
                cp_async_wait<0>();
                __syncthreads();
                unpack_w_q6_k_half<BM>(reinterpret_cast<uint32_t *>(swq), swsc, sraw_ptr(0),
                                       w_align, kb_start, 0, tile_m, rows, n_k256_total, tx);
                __syncthreads();

                #pragma unroll 1
                for (int kh = kh_start; kh < kh_end; ++kh) {
                    const int cur = (kh - kh_start) & 1;
                    const int nxt = cur ^ 1;
                    const int kh_n = kh + 1;
                    const bool has_next = kh_n < kh_end;
                    if (has_next) {
                        if ((kh_n & 1) == 0) {
                            issue_w_q6_k_raw<BM, W_EVICT_FIRST>(sraw_ptr(0), w, kh_n >> 1, tile_m, rows, n_k256_total, tx);
                        }
                        issue_x_k128<BN, false, GROUPED>(sxq_ptr(nxt), sxd_ptr(nxt), nullptr, x_qs, x_ds, kh_n, tile_n, col_end, x_cols, x_cols_pad, tx);
                        cp_async_commit();
                    }
                    if constexpr (BM == 128 && GROUPED) { asm volatile("" : "+r"(tile_m), "+r"(tile_n), "+l"(swq), "+l"(swsc)); }
                    run_k16_scaled_half(swq, swsc, sxq_ptr(cur), sxd_ptr(cur));
                    if (has_next) {
                        cp_async_wait<0>();
                        __syncthreads();
                        unpack_w_q6_k_half<BM>(reinterpret_cast<uint32_t *>(swq), swsc, sraw_ptr(0),
                                               w_align, kh_n >> 1, kh_n & 1, tile_m, rows, n_k256_total, tx);
                        __syncthreads();
                    }
                }
            }
        }
    }

    int pred_lo = 0, pred_hi = -1;
    EpiMode epi_mode = EpiMode::DirectDst;
    if constexpr (TRAILING_SYNC) {
        const uint32_t pr = sk_epi[6];
        pred_lo = static_cast<int>(static_cast<int16_t>(pr & 0xFFFFu));
        pred_hi = static_cast<int>(static_cast<int16_t>(pr >> 16));
        epi_mode = static_cast<EpiMode>(sk_epi[11]);
    }
    constexpr bool HAS_Y_SCALE = (WTYPE == WeightType::NVFP4);
    store_epilogue<BM, BN, M_TILES, N_TILES, TRAILING_SYNC, HAS_Y_SCALE, GROUPED>(
        smem, acc, dst, fixup_buf, sk_flags, sk_epoch, pred_lo, pred_hi, epi_mode, y_scale,
        ids_dst, s_dst_col, warp_m, warp_n, group_id, tid, tx, tile_m, tile_n, rows, col_end, ld);
}

#ifdef GEMM_Q_DEFINE_DENSE_HELPERS
template <WeightType WTYPE, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS,
          bool W_EVICT_FIRST = false, bool SUB256_K = false>
__global__ void __launch_bounds__(256, MIN_BLOCKS)
gemm_q_type_dp_kernel(
        const uint8_t * __restrict__ w,
        const int8_t  * __restrict__ x_qs,
        const float   * __restrict__ x_ds,
        float * __restrict__ dst,
        const float * __restrict__ y_scale,
        int rows, int k, int m, int m_pad, int ld,
        int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t smem[];
    const int n_k_iters = typed_k_iters<WTYPE>(k);
    const int z = static_cast<int>(blockIdx.z);
    const int kb_start = (n_k_iters * z) / split_k;
    const int kb_end = (n_k_iters * (z + 1)) / split_k;
    if (kb_start >= kb_end) return;

    float *out_base = (split_k == 1)
        ? dst
        : (dst + static_cast<size_t>(blockIdx.z) * static_cast<size_t>(m) * static_cast<size_t>(rows));
    const int out_ld = (split_k == 1) ? ld : rows;
    const float *ys = (split_k == 1) ? y_scale : nullptr;
    const int tiles_m = static_cast<int>(gridDim.x);
    const int tiles_n = static_cast<int>(gridDim.y);
    int tm, tn;
    swizzle_tile_2d<4>(
        static_cast<int>(blockIdx.x) + static_cast<int>(blockIdx.y) * tiles_m,
        tiles_m, tiles_n, tm, tn);
    process_typed_tile<WTYPE, BM, BN, WARPS_M, WARPS_N, false, false, W_EVICT_FIRST, SUB256_K>(
        smem, w, x_qs, x_ds, out_base, nullptr, nullptr, 0u, nullptr, ys, nullptr, nullptr,
        rows, m, m, m_pad, out_ld, k,
        tm * BM, tn * BN,
        kb_start, kb_end);
#else
    (void)w; (void)x_qs; (void)x_ds; (void)dst; (void)y_scale;
    (void)rows; (void)k; (void)m; (void)m_pad; (void)ld; (void)split_k;
#endif
}

template <WeightType WTYPE, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS,
          bool W_EVICT_FIRST = false, bool SUB256_K = false>
__global__ void __launch_bounds__(256, MIN_BLOCKS)
gemm_q_type_streamk_kernel(
        const uint8_t * __restrict__ w,
        const int8_t  * __restrict__ x_qs,
        const float   * __restrict__ x_ds,
        float * __restrict__ dst,
        float * __restrict__ fixup_buf,
        uint32_t * __restrict__ sk_flags,
        uint32_t sk_epoch,
        const float * __restrict__ y_scale,
        int rows, int k, int m, int m_pad, int ld,
        int tiles_m, uint32_t sk_q, uint32_t sk_r) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ uint32_t sk_st[12];
    const uint32_t n_k256 = static_cast<uint32_t>(typed_k_iters<WTYPE>(k));
    if (threadIdx.x == 0u) {
        const uint32_t iter_start = sk_iter_at(static_cast<int>(blockIdx.x), sk_q, sk_r);
        const uint32_t iter_end   = sk_iter_at(static_cast<int>(blockIdx.x) + 1, sk_q, sk_r);
        if (iter_start >= iter_end) {
            sk_st[7] = 3u;
        } else {
            const uint32_t t_first       = iter_start / n_k256;
            const uint32_t k_first_start = iter_start - t_first * n_k256;
            const uint32_t t_last        = (iter_end - 1u) / n_k256;
            const uint32_t k_last_end    = iter_end - t_last * n_k256;
            const bool has_tail_fixup    = (k_last_end < n_k256);
            const bool has_head_reduce   = (k_first_start > 0u) && (t_first < t_last || !has_tail_fixup);
            uint32_t mid_t   = (k_first_start == 0u) ? t_first : (t_first + 1u);
            uint32_t mid_end = has_tail_fixup ? t_last : (t_last + 1u);
            if (t_first == t_last && has_tail_fixup) mid_t = mid_end;
            int pred_lo = 0, pred_hi = -1;
            if (has_head_reduce) {
                pred_hi = static_cast<int>(blockIdx.x) - 1;
                int p = pred_hi;
                const uint32_t tile_iter_lo = t_first * n_k256;
                while (p > 0 && sk_iter_at(p, sk_q, sk_r) > tile_iter_lo) --p;
                pred_lo = p;
            }
            sk_st[0] = t_first;
            sk_st[1] = k_first_start;
            sk_st[2] = t_last;
            sk_st[3] = k_last_end;
            sk_st[4] = mid_t;
            sk_st[5] = mid_end;
            sk_st[6] = static_cast<uint32_t>(pred_lo & 0xFFFF) |
                       (static_cast<uint32_t>(pred_hi & 0xFFFF) << 16);
            const uint32_t init_phase = has_tail_fixup ? 0u : ((mid_t < mid_end) ? 1u : (has_head_reduce ? 2u : 3u));
            sk_st[7] = init_phase | (has_head_reduce ? 8u : 0u);
        }
    }
    __syncthreads();

    while (true) {
        if (threadIdx.x == 0u) {
            uint32_t ph = sk_st[7] & 3u;
            if (ph < 3u) {
                uint32_t t_cur, kb_s, kb_e, emode;
                uint32_t mid_t = sk_st[4];
                const uint32_t mid_end = sk_st[5];
                const uint32_t head_bit = sk_st[7] & 8u;
                if (ph == 0u) {
                    const uint32_t t_first = sk_st[0];
                    const uint32_t t_last  = sk_st[2];
                    t_cur = t_last;
                    kb_s  = (t_first == t_last) ? sk_st[1] : 0u;
                    kb_e  = sk_st[3];
                    emode = static_cast<uint32_t>(EpiMode::WriteFixup);
                    ph = (mid_t < mid_end) ? 1u : (head_bit ? 2u : 3u);
                } else if (ph == 1u) {
                    t_cur = mid_t++;
                    kb_s  = 0u;
                    kb_e  = n_k256;
                    emode = static_cast<uint32_t>(EpiMode::DirectDst);
                    if (mid_t >= mid_end) ph = head_bit ? 2u : 3u;
                } else {
                    t_cur = sk_st[0];
                    kb_s  = sk_st[1];
                    kb_e  = n_k256;
                    emode = static_cast<uint32_t>(EpiMode::ReduceAndDst);
                    ph = 3u;
                }
                /* Pack (tm, tn) into sk_st[8]: m <= 4096 => tn < 512 (9 bits), tm < 2^23. */
                constexpr int SK_GROUP_M =
                    (WTYPE == WeightType::Q8_0 || WTYPE == WeightType::Q6_K) ? 8
                    : (WTYPE == WeightType::Q5_0)                            ? 4
                                                                             : 2;
                const int tiles_n = (m + BN - 1) / BN;
                int tm, tn;
                swizzle_tile_2d<SK_GROUP_M>(static_cast<int>(t_cur), tiles_m, tiles_n, tm, tn);
                sk_st[4]  = mid_t;
                sk_st[7]  = ph | head_bit;
                sk_st[8]  = static_cast<uint32_t>(tm) | (static_cast<uint32_t>(tn) << 23);
                sk_st[9]  = kb_s;
                sk_st[10] = kb_e;
                sk_st[11] = emode;
            } else {
                sk_st[11] = 0xFFFFFFFFu;
            }
        }
        __syncthreads();
        if (sk_st[11] == 0xFFFFFFFFu) break;

        const uint32_t packed_tile = sk_st[8];
        const int tm = static_cast<int>(packed_tile & 0x7FFFFFu);
        const int tn = static_cast<int>(packed_tile >> 23);
        process_typed_tile<WTYPE, BM, BN, WARPS_M, WARPS_N, true, false, W_EVICT_FIRST, SUB256_K>(
            smem, w, x_qs, x_ds, dst, fixup_buf, sk_flags, sk_epoch, sk_st, y_scale, nullptr, nullptr,
            rows, m, m, m_pad, ld, k,
            tm * BM, tn * BN,
            static_cast<int>(sk_st[9]), static_cast<int>(sk_st[10]));
    }
#else
    (void)w; (void)x_qs; (void)x_ds; (void)dst; (void)fixup_buf;
    (void)sk_flags; (void)sk_epoch; (void)y_scale; (void)rows; (void)k; (void)m;
    (void)m_pad; (void)ld; (void)tiles_m; (void)sk_q; (void)sk_r;
#endif
}

template <WeightType WTYPE, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS,
          bool W_EVICT_FIRST = false, bool SUB256_K = false>
inline cudaError_t launch_typed_dp_impl(const uint8_t *w, const int8_t *x_qs, const float *x_ds,
                                        float *dst, void *scratch, size_t scratch_bytes,
                                        const float *y_scale, int rows, int k, int m, int ld,
                                        int split_k, int device, cudaStream_t stream) {
    if (split_k > 1) {
        const size_t need = static_cast<size_t>(split_k) * static_cast<size_t>(m) *
                            static_cast<size_t>(rows) * sizeof(float);
        if (scratch == nullptr || scratch_bytes < need) {
            return cudaErrorInvalidValue;
        }
    }
    constexpr size_t smem = type_smem_bytes<WTYPE, BM, BN, SUB256_K>();
    static std::atomic<uint64_t> done_mask{0ULL};
    cudaError_t err = ensure_kernel_attrs(
        gemm_q_type_dp_kernel<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, SUB256_K>,
        smem, device, done_mask);
    if (err != cudaSuccess) {
        return err;
    }
    const int m_pad = pad16(m);
    const dim3 grid(static_cast<unsigned>(ceil_div_i64(rows, BM)),
                    static_cast<unsigned>(ceil_div_i64(m, BN)),
                    static_cast<unsigned>(split_k));
    float *target = (split_k == 1) ? dst : reinterpret_cast<float *>(scratch);
    gemm_q_type_dp_kernel<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, SUB256_K>
        <<<grid, 256u, smem, stream>>>(w, x_qs, x_ds, target, y_scale, rows, k, m, m_pad, ld, split_k);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    if (split_k > 1) {
        const float *red_ys = (WTYPE == WeightType::NVFP4) ? y_scale : nullptr;
        return launch_splitk_reduce(reinterpret_cast<const float *>(scratch), dst, red_ys,
                                    rows, m, ld, split_k, device, stream);
    }
    return cudaSuccess;
}

template <WeightType WTYPE, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS,
          bool W_EVICT_FIRST = false>
inline cudaError_t launch_typed_dp(const uint8_t *w, const int8_t *x_qs, const float *x_ds,
                                   float *dst, void *scratch, size_t scratch_bytes,
                                   const float *y_scale, int rows, int k, int m, int ld,
                                   int split_k, int device, cudaStream_t stream) {
    if constexpr (typed_supports_sub256_k<WTYPE>()) {
        if ((k & 255) != 0) {
            return launch_typed_dp_impl<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, true>(
                w, x_qs, x_ds, dst, scratch, scratch_bytes, y_scale, rows, k, m, ld, split_k, device, stream);
        }
    }
    return launch_typed_dp_impl<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, false>(
        w, x_qs, x_ds, dst, scratch, scratch_bytes, y_scale, rows, k, m, ld, split_k, device, stream);
}

template <WeightType WTYPE, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS,
          bool W_EVICT_FIRST = false, bool SUB256_K = false>
inline cudaError_t typed_streamk_slots_impl(int nsm, int device, int *out_slots) {
    constexpr size_t smem = type_smem_bytes<WTYPE, BM, BN, SUB256_K>();
    static std::atomic<uint64_t> done_mask{0ULL};
    static std::atomic<int> active_cache[64];
    int max_active = 0;
    cudaError_t err = streamk_active_ctas_per_sm(
        gemm_q_type_streamk_kernel<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, SUB256_K>,
        smem, device, done_mask, active_cache, &max_active);
    if (err != cudaSuccess) {
        return err;
    }
    const int capped = (max_active < MIN_BLOCKS) ? max_active : MIN_BLOCKS;
    *out_slots = capped * nsm;
    return cudaSuccess;
}

template <WeightType WTYPE, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS,
          bool W_EVICT_FIRST = false>
inline cudaError_t typed_streamk_slots(int k, int nsm, int device, int *out_slots) {
    if constexpr (typed_supports_sub256_k<WTYPE>()) {
        if ((k & 255) != 0) {
            return typed_streamk_slots_impl<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, true>(
                nsm, device, out_slots);
        }
    }
    return typed_streamk_slots_impl<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, false>(
        nsm, device, out_slots);
}

template <WeightType WTYPE, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS,
          bool W_EVICT_FIRST = false, bool SUB256_K = false>
inline cudaError_t launch_typed_streamk_impl(const uint8_t *w, const int8_t *x_qs, const float *x_ds,
                                             float *dst, void *fixup, size_t fixup_bytes,
                                             const float *y_scale, int rows, int k, int m, int ld,
                                             int n_blocks, int device, cudaStream_t stream) {
    const size_t flags_raw = static_cast<size_t>(n_blocks) * sizeof(uint32_t);
    const size_t flags_bytes = align256(flags_raw);
    const size_t partials_bytes =
        static_cast<size_t>(n_blocks) * static_cast<size_t>(BM) * static_cast<size_t>(BN) * sizeof(float);
    if (fixup == nullptr || fixup_bytes < flags_bytes + partials_bytes) {
        return cudaErrorInvalidValue;
    }
    constexpr size_t smem = type_smem_bytes<WTYPE, BM, BN, SUB256_K>();
    static std::atomic<uint64_t> done_mask{0ULL};
    cudaError_t err = ensure_kernel_attrs(
        gemm_q_type_streamk_kernel<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, SUB256_K>,
        smem, device, done_mask);
    if (err != cudaSuccess) {
        return err;
    }
    uint32_t *sk_flags = reinterpret_cast<uint32_t *>(fixup);
    float *fixup_partials = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(fixup) + flags_bytes);
    err = cudaMemsetAsync(sk_flags, 0, flags_raw, stream);
    if (err != cudaSuccess) {
        return err;
    }
    const int m_pad = pad16(m);
    const int tiles_m = static_cast<int>(ceil_div_i64(rows, BM));
    const int tiles_n = static_cast<int>(ceil_div_i64(m, BN));
    const uint32_t total_iters = static_cast<uint32_t>(tiles_m) *
                                 static_cast<uint32_t>(tiles_n) *
                                 static_cast<uint32_t>(typed_k_iters<WTYPE>(k));
    const uint32_t sk_q = total_iters / static_cast<uint32_t>(n_blocks);
    const uint32_t sk_r = total_iters % static_cast<uint32_t>(n_blocks);
    gemm_q_type_streamk_kernel<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, SUB256_K>
        <<<static_cast<unsigned>(n_blocks), 256u, smem, stream>>>(
            w, x_qs, x_ds, dst, fixup_partials, sk_flags, 1u, y_scale,
            rows, k, m, m_pad, ld, tiles_m, sk_q, sk_r);
    return cudaGetLastError();
}

template <WeightType WTYPE, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS,
          bool W_EVICT_FIRST = false>
inline cudaError_t launch_typed_streamk(const uint8_t *w, const int8_t *x_qs, const float *x_ds,
                                        float *dst, void *fixup, size_t fixup_bytes,
                                        const float *y_scale, int rows, int k, int m, int ld,
                                        int n_blocks, int device, cudaStream_t stream) {
    if constexpr (typed_supports_sub256_k<WTYPE>()) {
        if ((k & 255) != 0) {
            return launch_typed_streamk_impl<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, true>(
                w, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale, rows, k, m, ld, n_blocks, device, stream);
        }
    }
    return launch_typed_streamk_impl<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, false>(
        w, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale, rows, k, m, ld, n_blocks, device, stream);
}

template <WeightType WTYPE>
constexpr bool typed_supports_weight_evict_first() {
    return WTYPE == WeightType::Q8_0 || WTYPE == WeightType::Q5_0 ||
           WTYPE == WeightType::Q6_K || WTYPE == WeightType::NVFP4;
}

template <WeightType WTYPE, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS>
inline cudaError_t typed_single_tile_streamk_slots(int k, int nsm, int device, int *out_slots) {
    if constexpr (typed_supports_weight_evict_first<WTYPE>()) {
        if (gemm_q_weight_evict_first_enabled()) {
            return typed_streamk_slots<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, true>(
                k, nsm, device, out_slots);
        }
    }
    return typed_streamk_slots<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, false>(
        k, nsm, device, out_slots);
}

template <WeightType WTYPE, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS>
inline cudaError_t launch_typed_single_tile_dp(
        const uint8_t *w, const int8_t *x_qs, const float *x_ds,
        float *dst, void *scratch, size_t scratch_bytes,
        const float *y_scale, int rows, int k, int m, int ld,
        int split_k, int device, cudaStream_t stream) {
    if constexpr (typed_supports_weight_evict_first<WTYPE>()) {
        if (gemm_q_weight_evict_first_enabled()) {
            return launch_typed_dp<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, true>(
                w, x_qs, x_ds, dst, scratch, scratch_bytes, y_scale,
                rows, k, m, ld, split_k, device, stream);
        }
    }
    return launch_typed_dp<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, false>(
        w, x_qs, x_ds, dst, scratch, scratch_bytes, y_scale,
        rows, k, m, ld, split_k, device, stream);
}

template <WeightType WTYPE, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS>
inline cudaError_t launch_typed_single_tile_streamk(
        const uint8_t *w, const int8_t *x_qs, const float *x_ds,
        float *dst, void *fixup, size_t fixup_bytes,
        const float *y_scale, int rows, int k, int m, int ld,
        int n_blocks, int device, cudaStream_t stream) {
    if constexpr (typed_supports_weight_evict_first<WTYPE>()) {
        if (gemm_q_weight_evict_first_enabled()) {
            return launch_typed_streamk<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, true>(
                w, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale,
                rows, k, m, ld, n_blocks, device, stream);
        }
    }
    return launch_typed_streamk<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, false>(
        w, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale,
        rows, k, m, ld, n_blocks, device, stream);
}

template <WeightType WTYPE>
constexpr int typed_small_m_streamk_min_m() {
    /* On SM86, Q8_0 64x16/64x32 DP already hits ~658-678 GB/s when ntiles <= slots, so
     * Stream-K fixup overhead outweighs wave-fill until m >= 64 (or ntiles > slots). */
    return (WTYPE == WeightType::Q8_0) ? 64 : 16;
}

template <WeightType WTYPE>
inline cudaError_t typed_required_fixup_bytes(int rows, int k, int m, int nsm, int device,
                                              size_t *out_bytes) {
    const int n_k256 = typed_k_iters<WTYPE>(k);
    const int64_t nsm64 = static_cast<int64_t>(nsm);
    *out_bytes = 0u;
    if constexpr (WTYPE == WeightType::Q5_0) {
        if (m <= 8 && (k & 255) == 0 && gemm_q_bn8_enabled()) {
            const int64_t ntiles = ceil_div_i64(rows, 128);
            const int sk = choose_split_k(ntiles, n_k256, nsm, 4);
            *out_bytes = (sk > 1) ? (static_cast<size_t>(sk) * static_cast<size_t>(m) *
                                     static_cast<size_t>(rows) * sizeof(float)) : 0u;
            return cudaSuccess;
        }
    }
    if (m <= 16) {
        const int64_t ntiles = ceil_div_i64(rows, 64) * ceil_div_i64(m, 16);
        int slots = 0;
        cudaError_t err = typed_single_tile_streamk_slots<WTYPE, 64, 16, 4, 2, 2>(k, nsm, device, &slots);
        if (err != cudaSuccess) return err;
        const int64_t slots64 = static_cast<int64_t>(slots);
        if ((m >= typed_small_m_streamk_min_m<WTYPE>() || ntiles > slots64) &&
            should_use_small_m_streamk(ntiles, n_k256, slots)) {
            *out_bytes = align256(static_cast<size_t>(slots) * sizeof(uint32_t)) +
                         static_cast<size_t>(slots) * 64u * 16u * sizeof(float);
            return cudaSuccess;
        }
        const int sk = choose_split_k(ntiles, n_k256, nsm, 4);
        *out_bytes = (sk > 1) ? (static_cast<size_t>(sk) * static_cast<size_t>(m) *
                                 static_cast<size_t>(rows) * sizeof(float)) : 0u;
        return cudaSuccess;
    } else if (m <= 32) {
        const int64_t ntiles = ceil_div_i64(rows, 64) * ceil_div_i64(m, 32);
        int slots = 0;
        cudaError_t err = typed_single_tile_streamk_slots<WTYPE, 64, 32, 4, 2, 2>(k, nsm, device, &slots);
        if (err != cudaSuccess) return err;
        const int64_t slots64 = static_cast<int64_t>(slots);
        if ((m >= typed_small_m_streamk_min_m<WTYPE>() || ntiles > slots64) &&
            should_use_small_m_streamk(ntiles, n_k256, slots)) {
            *out_bytes = align256(static_cast<size_t>(slots) * sizeof(uint32_t)) +
                         static_cast<size_t>(slots) * 64u * 32u * sizeof(float);
            return cudaSuccess;
        }
        const int sk = choose_split_k(ntiles, n_k256, nsm, 4);
        *out_bytes = (sk > 1) ? (static_cast<size_t>(sk) * static_cast<size_t>(m) *
                                 static_cast<size_t>(rows) * sizeof(float)) : 0u;
        return cudaSuccess;
    } else if (m <= 64) {
        const int64_t ntiles = ceil_div_i64(rows, 64) * ceil_div_i64(m, 64);
        int slots = 0;
        cudaError_t err = typed_single_tile_streamk_slots<WTYPE, 64, 64, 4, 2, 2>(k, nsm, device, &slots);
        if (err != cudaSuccess) return err;
        if (should_use_small_m_streamk(ntiles, n_k256, slots)) {
            *out_bytes = align256(static_cast<size_t>(slots) * sizeof(uint32_t)) +
                         static_cast<size_t>(slots) * 64u * 64u * sizeof(float);
            return cudaSuccess;
        }
        const int sk = choose_split_k(ntiles, n_k256, nsm, 4);
        *out_bytes = (sk > 1) ? (static_cast<size_t>(sk) * static_cast<size_t>(m) *
                                 static_cast<size_t>(rows) * sizeof(float)) : 0u;
        return cudaSuccess;
    } else {
        const int64_t tiles_n = ceil_div_i64(m, 128);
        const int64_t ntiles = ceil_div_i64(rows, 128) * tiles_n;
        const int64_t total_iters = ntiles * static_cast<int64_t>(n_k256);
        if (total_iters < 10LL * nsm64) {
            const int64_t ntiles64 = ceil_div_i64(rows, 64) * ceil_div_i64(m, 64);
            int slots = 0;
            cudaError_t err = typed_streamk_slots<WTYPE, 64, 64, 4, 2, 2>(k, nsm, device, &slots);
            if (err != cudaSuccess) return err;
            const int64_t slots64 = static_cast<int64_t>(slots);
            const int64_t waves = ceil_div_i64(ntiles64, slots64);
            const int64_t eff_pct = (100LL * ntiles64) / (slots64 * waves);
            if (ntiles64 >= nsm64 && streamk_candidate(eff_pct) &&
                ntiles64 * static_cast<int64_t>(n_k256) >= slots64 * 2LL) {
                *out_bytes = align256(static_cast<size_t>(slots) * sizeof(uint32_t)) +
                             static_cast<size_t>(slots) * 64u * 64u * sizeof(float);
                return cudaSuccess;
            }
            const int sk = choose_split_k(ntiles64, n_k256, nsm, 2);
            *out_bytes = (sk > 1) ? (static_cast<size_t>(sk) * static_cast<size_t>(m) *
                                     static_cast<size_t>(rows) * sizeof(float)) : 0u;
            return cudaSuccess;
        }
        const int64_t waves = ceil_div_i64(ntiles, nsm64);
        const int64_t eff_pct = (100LL * ntiles) / (nsm64 * waves);
        if (!streamk_candidate(eff_pct)) {
            return cudaSuccess;
        }
        int slots = 0;
        cudaError_t err = (tiles_n == 1)
            ? typed_single_tile_streamk_slots<WTYPE, 128, 128, 4, 2, 1>(k, nsm, device, &slots)
            : typed_streamk_slots<WTYPE, 128, 128, 4, 2, 1>(k, nsm, device, &slots);
        if (err != cudaSuccess) return err;
        *out_bytes = align256(static_cast<size_t>(slots) * sizeof(uint32_t)) +
                     static_cast<size_t>(slots) * 128u * 128u * sizeof(float);
        return cudaSuccess;
    }
}

template <WeightType WTYPE>
inline cudaError_t launch_typed_dense(const void *w, const int8_t *x_qs, const float *x_ds,
                                      float *dst, void *fixup, size_t fixup_bytes,
                                      const float *y_scale, int rows, int k, int m, int ld,
                                      int nsm, int device, cudaStream_t stream) {
    const uint8_t *wb = reinterpret_cast<const uint8_t *>(w);
    const int n_k256 = typed_k_iters<WTYPE>(k);
    const int64_t nsm64 = static_cast<int64_t>(nsm);

    if constexpr (WTYPE == WeightType::Q5_0) {
        if (m <= 8 && (k & 255) == 0 && gemm_q_bn8_enabled()) {
            constexpr int BM = 128, BN = 8;
            const int64_t ntiles = ceil_div_i64(rows, BM);
            const int sk = choose_split_k(ntiles, n_k256, nsm, 4);
            /* Call launch_typed_dp_impl<..., SUB256_K=false> directly so k % 256 != 0
             * (55,552 B SMEM) stays on 64x16 and never instantiates an unreachable MB=2 kernel. */
            if (gemm_q_weight_evict_first_enabled()) {
                return launch_typed_dp_impl<WTYPE, BM, BN, 8, 1, 2, true, false>(
                    wb, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale, rows, k, m, ld, sk, device,
                    stream);
            }
            return launch_typed_dp_impl<WTYPE, BM, BN, 8, 1, 2, false, false>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale, rows, k, m, ld, sk, device,
                stream);
        }
    }
    if (m <= 16) {
        constexpr int BM = 64, BN = 16;
        const int64_t ntiles = ceil_div_i64(rows, BM) * ceil_div_i64(m, BN);
        int slots = 0;
        cudaError_t err = typed_single_tile_streamk_slots<WTYPE, BM, BN, 4, 2, 2>(k, nsm, device, &slots);
        if (err != cudaSuccess) return err;
        const int64_t slots64 = static_cast<int64_t>(slots);
        if ((m >= typed_small_m_streamk_min_m<WTYPE>() || ntiles > slots64) &&
            should_use_small_m_streamk(ntiles, n_k256, slots)) {
            return launch_typed_single_tile_streamk<WTYPE, BM, BN, 4, 2, 2>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale, rows, k, m, ld, slots, device, stream);
        } else {
            const int sk = choose_split_k(ntiles, n_k256, nsm, 4);
            return launch_typed_single_tile_dp<WTYPE, BM, BN, 4, 2, 2>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale, rows, k, m, ld, sk, device, stream);
        }
    } else if (m <= 32) {
        constexpr int BM = 64, BN = 32;
        const int64_t ntiles = ceil_div_i64(rows, BM) * ceil_div_i64(m, BN);
        int slots = 0;
        cudaError_t err = typed_single_tile_streamk_slots<WTYPE, BM, BN, 4, 2, 2>(k, nsm, device, &slots);
        if (err != cudaSuccess) return err;
        const int64_t slots64 = static_cast<int64_t>(slots);
        if ((m >= typed_small_m_streamk_min_m<WTYPE>() || ntiles > slots64) &&
            should_use_small_m_streamk(ntiles, n_k256, slots)) {
            return launch_typed_single_tile_streamk<WTYPE, BM, BN, 4, 2, 2>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale, rows, k, m, ld, slots, device, stream);
        }
        const int sk = choose_split_k(ntiles, n_k256, nsm, 4);
        return launch_typed_single_tile_dp<WTYPE, BM, BN, 4, 2, 2>(
            wb, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale, rows, k, m, ld, sk, device, stream);
    } else if (m <= 64) {
        constexpr int BM = 64, BN = 64;
        const int64_t ntiles = ceil_div_i64(rows, BM) * ceil_div_i64(m, BN);
        int slots = 0;
        cudaError_t err = typed_single_tile_streamk_slots<WTYPE, BM, BN, 4, 2, 2>(k, nsm, device, &slots);
        if (err != cudaSuccess) return err;
        if (should_use_small_m_streamk(ntiles, n_k256, slots)) {
            return launch_typed_single_tile_streamk<WTYPE, BM, BN, 4, 2, 2>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale, rows, k, m, ld, slots, device, stream);
        } else {
            const int sk = choose_split_k(ntiles, n_k256, nsm, 4);
            return launch_typed_single_tile_dp<WTYPE, BM, BN, 4, 2, 2>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale, rows, k, m, ld, sk, device, stream);
        }
    } else {
        constexpr int BM = 128, BN = 128;
        const int64_t tiles_m = ceil_div_i64(rows, BM);
        const int64_t tiles_n = ceil_div_i64(m, BN);
        const int64_t ntiles = tiles_m * tiles_n;
        const int64_t total_iters = ntiles * static_cast<int64_t>(n_k256);
        if (total_iters < 10LL * nsm64) {
            const int64_t ntiles64 = ceil_div_i64(rows, 64) * ceil_div_i64(m, 64);
            int slots = 0;
            cudaError_t err = typed_streamk_slots<WTYPE, 64, 64, 4, 2, 2>(k, nsm, device, &slots);
            if (err != cudaSuccess) return err;
            const int64_t slots64 = static_cast<int64_t>(slots);
            const int64_t waves = ceil_div_i64(ntiles64, slots64);
            const int64_t eff_pct = (100LL * ntiles64) / (slots64 * waves);
            if (ntiles64 >= nsm64 && streamk_candidate(eff_pct) &&
                ntiles64 * static_cast<int64_t>(n_k256) >= slots64 * 2LL) {
                return launch_typed_streamk<WTYPE, 64, 64, 4, 2, 2>(
                    wb, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale, rows, k, m, ld, slots, device, stream);
            } else {
                const int sk = choose_split_k(ntiles64, n_k256, nsm, 2);
                return launch_typed_dp<WTYPE, 64, 64, 4, 2, 2>(
                    wb, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale, rows, k, m, ld, sk, device, stream);
            }
        } else {
            const int64_t waves = ceil_div_i64(ntiles, nsm64);
            const int64_t eff_pct = (100LL * ntiles) / (nsm64 * waves);
            if (!streamk_candidate(eff_pct)) {
                return (tiles_n == 1)
                    ? launch_typed_single_tile_dp<WTYPE, BM, BN, 4, 2, 1>(
                        wb, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale, rows, k, m, ld, 1, device, stream)
                    : launch_typed_dp<WTYPE, BM, BN, 4, 2, 1>(
                        wb, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale, rows, k, m, ld, 1, device, stream);
            } else {
                int slots = 0;
                cudaError_t err = (tiles_n == 1)
                    ? typed_single_tile_streamk_slots<WTYPE, BM, BN, 4, 2, 1>(k, nsm, device, &slots)
                    : typed_streamk_slots<WTYPE, BM, BN, 4, 2, 1>(k, nsm, device, &slots);
                if (err != cudaSuccess) return err;
                return (tiles_n == 1)
                    ? launch_typed_single_tile_streamk<WTYPE, BM, BN, 4, 2, 1>(
                        wb, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale, rows, k, m, ld, slots, device, stream)
                    : launch_typed_streamk<WTYPE, BM, BN, 4, 2, 1>(
                        wb, x_qs, x_ds, dst, fixup, fixup_bytes, y_scale, rows, k, m, ld, slots, device, stream);
            }
        }
    }
}
#endif  // GEMM_Q_DEFINE_DENSE_HELPERS

#ifdef GEMM_Q_DEFINE_MMID_HELPERS
template <WeightType WTYPE, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS,
          bool SUB256_K = false, bool NVFP4_RAW_PIPE = false>
__global__ void __launch_bounds__(256, MIN_BLOCKS)
gemm_q_type_mmid_kernel(
        const uint8_t * __restrict__ w,
        const int8_t  * __restrict__ x_qs,
        const float   * __restrict__ x_ds,
        const int     * __restrict__ ids_dst,
        const int     * __restrict__ expert_bounds,
        float * __restrict__ dst,
        const float * __restrict__ y_scale,
        size_t expert_stride,
        int rows, int k, int n_experts, int total_cols, int total_cols_pad, int ld,
        int tiles_m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ int grp[3];
    __shared__ int s_dst_col[BN];
    const int tm = static_cast<int>(blockIdx.x % static_cast<unsigned>(tiles_m));
    const int ct = static_cast<int>(blockIdx.x / static_cast<unsigned>(tiles_m));
    find_grouped_tile(expert_bounds, n_experts, BN, ct, grp);
    __syncthreads();
    if (grp[0] < 0) return;

    const uint8_t *w_expert = w + static_cast<size_t>(grp[0]) * expert_stride;
    const int n_k_iters = typed_k_iters<WTYPE>(k);
    process_typed_tile<WTYPE, BM, BN, WARPS_M, WARPS_N, false, true, false, SUB256_K,
                       NVFP4_RAW_PIPE>(
        smem, w_expert, x_qs, x_ds, dst, nullptr, nullptr, 0u, nullptr, y_scale, ids_dst, s_dst_col,
        rows, grp[2], total_cols, total_cols_pad, ld, k,
        tm * BM, grp[1], 0, n_k_iters);
#else
    (void)w; (void)x_qs; (void)x_ds; (void)ids_dst; (void)expert_bounds;
    (void)dst; (void)y_scale; (void)expert_stride; (void)rows; (void)k;
    (void)n_experts; (void)total_cols; (void)total_cols_pad; (void)ld; (void)tiles_m;
#endif
}

template <WeightType WTYPE, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS,
          bool SUB256_K = false, bool NVFP4_RAW_PIPE = false>
inline cudaError_t launch_typed_mmid_tile_impl(
        const uint8_t *w, const int8_t *x_qs, const float *x_ds,
        const int *ids_dst, const int *expert_bounds, float *dst, const float *y_scale,
        size_t expert_stride, int rows, int k, int n_experts, int total_cols, int ld,
        int device, cudaStream_t stream) {
    constexpr size_t smem = type_smem_bytes<WTYPE, BM, BN, SUB256_K, NVFP4_RAW_PIPE>();
    static std::atomic<uint64_t> done_mask{0ULL};
    cudaError_t err = ensure_kernel_attrs(
        gemm_q_type_mmid_kernel<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, SUB256_K,
                                NVFP4_RAW_PIPE>,
        smem, device, done_mask);
    if (err != cudaSuccess) {
        return err;
    }
    const int total_cols_pad = pad16(total_cols);
    const int64_t tiles_m = ceil_div_i64(rows, BM);
    const int64_t active_experts = (total_cols < n_experts) ? total_cols : n_experts;
    const int64_t max_col_tiles = ceil_div_i64(total_cols, BN) + active_experts;
    const int64_t total_blocks = tiles_m * max_col_tiles;
    gemm_q_type_mmid_kernel<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, SUB256_K, NVFP4_RAW_PIPE>
        <<<static_cast<unsigned>(total_blocks), 256u, smem, stream>>>(
            w, x_qs, x_ds, ids_dst, expert_bounds, dst, y_scale, expert_stride,
            rows, k, n_experts, total_cols, total_cols_pad, ld, static_cast<int>(tiles_m));
    return cudaGetLastError();
}

template <WeightType WTYPE, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS,
          bool NVFP4_RAW_PIPE = false>
inline cudaError_t launch_typed_mmid_tile(
        const uint8_t *w, const int8_t *x_qs, const float *x_ds,
        const int *ids_dst, const int *expert_bounds, float *dst, const float *y_scale,
        size_t expert_stride, int rows, int k, int n_experts, int total_cols, int ld,
        int device, cudaStream_t stream) {
    if constexpr (typed_supports_sub256_k<WTYPE>()) {
        if ((k & 255) != 0) {
            return launch_typed_mmid_tile_impl<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, true,
                                               NVFP4_RAW_PIPE>(
                w, x_qs, x_ds, ids_dst, expert_bounds, dst, y_scale, expert_stride,
                rows, k, n_experts, total_cols, ld, device, stream);
        }
    }
    return launch_typed_mmid_tile_impl<WTYPE, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, false,
                                       NVFP4_RAW_PIPE>(
        w, x_qs, x_ds, ids_dst, expert_bounds, dst, y_scale, expert_stride,
        rows, k, n_experts, total_cols, ld, device, stream);
}

/* Policy for the 128x64 (2 CTAs/SM) cp.async.cg.16 raw-staged NVFP4 MMID path
 * on large MoE prefill chunks (mean > 64 tokens/expert):
 *   cc_major < 8 -> always false (explicit opt-in never bypasses sm_80+ requirement)
 *   "0"/"false"/"off" -> explicit rollback to legacy 128x128/64x64 on every card
 *   "1"/"true"/"on" -> explicit opt-in on any Ampere+ card (sm_80+)
 *   unset -> enabled by default on qualified sm_86 hardware; other compute
 *   capabilities keep legacy dispatch until qualified on hardware.
 *   any other set value (empty/unknown) -> fails closed (false). */
constexpr bool nvfp4_mmid_fast_selected(const char *value, int cc_major, int cc_minor) {
    return fifi_cuda_env::tri_state_sm86_default_selected(value, cc_major, cc_minor);
}

static_assert(nvfp4_mmid_fast_selected(nullptr, 8, 6), "nvfp4 mmid fast default on qualified sm_86");
static_assert(!nvfp4_mmid_fast_selected("", 8, 6), "nvfp4 mmid fast empty fails closed");
static_assert(!nvfp4_mmid_fast_selected("bogus", 8, 6), "nvfp4 mmid fast bogus fails closed");
static_assert(!nvfp4_mmid_fast_selected("0", 8, 6), "nvfp4 mmid fast explicit rollback on sm_86");
static_assert(!nvfp4_mmid_fast_selected("false", 8, 6), "nvfp4 mmid fast word rollback on sm_86");
static_assert(nvfp4_mmid_fast_selected("1", 8, 6), "nvfp4 mmid fast explicit opt-in on sm_86");
static_assert(nvfp4_mmid_fast_selected("true", 8, 6), "nvfp4 mmid fast word opt-in on sm_86");
static_assert(!nvfp4_mmid_fast_selected(nullptr, 8, 9), "nvfp4 mmid fast stays opt-in on sm_89");
static_assert(nvfp4_mmid_fast_selected("1", 8, 9), "nvfp4 mmid fast explicit opt-in on sm_89");
static_assert(!nvfp4_mmid_fast_selected("0", 8, 9), "nvfp4 mmid fast rollback on sm_89");
static_assert(!nvfp4_mmid_fast_selected(nullptr, 8, 0), "nvfp4 mmid fast stays opt-in on sm_80");
static_assert(!nvfp4_mmid_fast_selected(nullptr, 7, 5), "nvfp4 mmid fast stays off on sm_75");
static_assert(!nvfp4_mmid_fast_selected("1", 7, 5),
              "nvfp4 mmid fast explicit =1 never bypasses sm_80+ requirement");

inline bool nvfp4_mmid_fast_enabled(int device) {
    static std::atomic<int> cached[64]{};
    const bool trackable = (device >= 0 && device < 64);
    if (trackable) {
        const int state = cached[device].load(std::memory_order_acquire);
        if (state != 0) {
            return state == 2;
        }
    }
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        return false;
    }
    const bool enabled = nvfp4_mmid_fast_selected(std::getenv("FIFI_CUDA_NVFP4_MMID_FAST"),
                                                  major, minor);
    if (trackable) {
        cached[device].store(enabled ? 2 : 1, std::memory_order_release);
    }
    return enabled;
}

template <WeightType WTYPE>
inline cudaError_t launch_typed_mmid(
        const void *w, const int8_t *x_qs, const float *x_ds,
        const int *ids_dst, const int *expert_bounds, float *dst, const float *y_scale,
        size_t expert_stride, int rows, int k, int n_experts, int total_cols, int m, int ld,
        int device, cudaStream_t stream) {
    const uint8_t *wb = reinterpret_cast<const uint8_t *>(w);
    const int64_t tc = static_cast<int64_t>(total_cols);
    const int64_t ne = static_cast<int64_t>(n_experts);
    if constexpr (WTYPE == WeightType::NVFP4) {
        if (nvfp4_mmid_fast_enabled(device) && m > 64 && tc > 64LL * ne) {
            return launch_typed_mmid_tile<WTYPE, 128, 64, 4, 2, 2, true>(
                wb, x_qs, x_ds, ids_dst, expert_bounds, dst, y_scale, expert_stride,
                rows, k, n_experts, total_cols, ld, device, stream);
        }
    }
    if (m <= 16 || tc <= 16LL * ne) {
        return launch_typed_mmid_tile<WTYPE, 64, 16, 4, 2, 2>(
            wb, x_qs, x_ds, ids_dst, expert_bounds, dst, y_scale, expert_stride,
            rows, k, n_experts, total_cols, ld, device, stream);
    } else if (m <= 32 || tc <= 32LL * ne) {
        return launch_typed_mmid_tile<WTYPE, 64, 32, 4, 2, 2>(
            wb, x_qs, x_ds, ids_dst, expert_bounds, dst, y_scale, expert_stride,
            rows, k, n_experts, total_cols, ld, device, stream);
    } else if (m <= 64 || tc <= 96LL * ne) {
        return launch_typed_mmid_tile<WTYPE, 64, 64, 4, 2, 2>(
            wb, x_qs, x_ds, ids_dst, expert_bounds, dst, y_scale, expert_stride,
            rows, k, n_experts, total_cols, ld, device, stream);
    } else {
        return launch_typed_mmid_tile<WTYPE, 128, 128, 4, 2, 1>(
            wb, x_qs, x_ds, ids_dst, expert_bounds, dst, y_scale, expert_stride,
            rows, k, n_experts, total_cols, ld, device, stream);
    }
}
#endif  // GEMM_Q_DEFINE_MMID_HELPERS

}  // namespace gemm_q_ampere
