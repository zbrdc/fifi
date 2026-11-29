/*
 * In-house Ampere INT8 Tensor Core Prefill GEMM (dense and grouped mmid) for
 * GGUF codebook and 2-bit weight formats:
 *   - K=256 super-blocks: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ1_S (19),
 *     IQ3_S (21), IQ2_S (22), IQ4_XS (23), IQ1_M (29)
 *   - K=128 grid blocks:  IQ4_NL (20, 4x32B=72B), Q2_0 (42, 2x64B=36B)
 *
 * Reuses the universal Q8_1 activation layout and shared sm_80+ primitives from
 * gemm_q_common.cuh and the exact window decoders from resident/gguf_decode.cuh:
 *   - Two-stage cp.async.cg.16 raw-to-SMEM loader (boundary-safe for any even block size)
 *   - All-256-thread CTA unpack directly to swizzled int8 + float scales
 *   - Exact x8 packed int8 transform for IQ1_S/IQ1_M (+/-0.125 shift -> int8 in [-9, 9])
 *   - Fast mma.m16n8k32.s8 for 32-element-scaled types (IQ4_NL, Q2_0, IQ4_XS, IQ3_XXS,
 *     IQ3_S, IQ2_XXS, IQ1_S) and mma.m16n8k16.s8 for 16-element-scaled types (IQ2_XS,
 *     IQ2_S, IQ1_M)
 *   - Lookup tables ride by-value kernel arguments (never __constant__; see
 *     native/constant_bank_guard.rs) and are staged into SMEM once per CTA
 *     after grouped empty-tile early exit.
 */
#pragma once

#include <type_traits>

#include "prefill/gemm_q_common.cuh"
#include "resident/gguf_decode.cuh"

namespace gemm_q_ampere {

template <class T>
__host__ __device__ constexpr bool cb_is_k128() {
    return T::kWinPerBlock <= 2;
}

/* Types with a single scale per 32-element window (wn.s0 == wn.s1) use mma.m16n8k32.s8
 * (half the MMA and scale-FMA count of mma.m16n8k16.s8). */
template <class T>
__host__ __device__ constexpr bool cb_k32_scale() {
    return std::is_same_v<T, gguf::Iq4Nl> || std::is_same_v<T, gguf::Q2_0> ||
           std::is_same_v<T, gguf::Iq4Xs> || std::is_same_v<T, gguf::Iq3Xxs> ||
           std::is_same_v<T, gguf::Iq3S> || std::is_same_v<T, gguf::Iq2Xxs> ||
           std::is_same_v<T, gguf::Iq1S>;
}

/* Native bytes loaded per row per step: 128 values for K=128 types, 256 values for K=256 types. */
template <class T>
__host__ __device__ constexpr int cb_step_bytes() {
    static_assert(!T::kHasMin, "gemm_q_codebook does not support kHasMin types");
    static_assert((T::kBlockBytes & 1) == 0, "GGUF block bytes must be even");
    if constexpr (cb_is_k128<T>()) {
        static_assert(4 % T::kWinPerBlock == 0, "K=128 types must divide 4 windows evenly");
        constexpr int bytes = (4 / T::kWinPerBlock) * T::kBlockBytes;
        static_assert(bytes >= 32, "bulk cp.async tail safety requires >= 32-byte steps");
        return bytes;
    } else {
        static_assert(T::kWinPerBlock == 8, "K=256 types must hold 8 windows per block");
        static_assert(T::kBlockBytes >= 32, "bulk cp.async tail safety requires >= 32-byte blocks");
        return T::kBlockBytes;
    }
}

template <class T>
__host__ __device__ constexpr int cb_raw_chunks() {
    return (cb_step_bytes<T>() + 14 + 15) / 16;
}

template <class T>
__host__ __device__ constexpr int cb_raw_stride() {
    return cb_raw_chunks<T>() * 16;
}

template <class T>
__host__ __device__ constexpr int cb_raw_bufs(int BN) {
    return (cb_is_k128<T>() || BN <= 32) ? 2 : 1;
}

template <class T>
__host__ __device__ constexpr int cb_swsc_bytes(int BM) {
    return BM * (cb_k32_scale<T>() ? 16 : 32);
}

template <class T, int BM, int BN>
__host__ __device__ constexpr size_t cb_smem_bytes() {
    constexpr int RAW_BUFS  = cb_raw_bufs<T>(BN);
    constexpr int RAW_STAGE = BM * cb_raw_stride<T>();
    constexpr int W_BYTES   = RAW_BUFS * RAW_STAGE + BM * 128 + cb_swsc_bytes<T>(BM);
    constexpr int X_BYTES   = 2 * (BN * 128 + 4 * BN * static_cast<int>(sizeof(float)));
    constexpr int TAB_BYTES = T::kTabWords * 4;
    constexpr size_t main_b = static_cast<size_t>(W_BYTES + X_BYTES + TAB_BYTES);
    constexpr size_t epi_b  = static_cast<size_t>(BM) * static_cast<size_t>(BN) * sizeof(float);
    return (main_b > epi_b) ? main_b : epi_b;
}

__device__ __forceinline__ int cb_swiz_word_idx(int row, int widx) {
    return (((widx >> 2) ^ (row & 7)) << 2) | (widx & 3);
}

/* Two-stage cp.async.cg.16 raw weight loader (boundary-safe for any even step size >= 32B). */
template <class T, int BM>
__device__ __forceinline__ void issue_w_cb_raw(
        uint8_t *s_raw,
        const uint8_t * __restrict__ w,
        int step_idx, int tile_m, int rows, int n_steps_total, int tx) {
    constexpr int STEP_BYTES   = cb_step_bytes<T>();
    constexpr int CHUNKS       = cb_raw_chunks<T>();
    constexpr int STRIDE       = cb_raw_stride<T>();
    constexpr int CHUNKS_TOTAL = BM * CHUNKS;
    constexpr int STEPS        = (CHUNKS_TOTAL + 255) / 256;
    constexpr int DR           = 256 / CHUNKS;
    constexpr int DC           = 256 % CHUNKS;

    const size_t row_bytes = static_cast<size_t>(n_steps_total) * static_cast<size_t>(STEP_BYTES);
    const size_t k_off     = static_cast<size_t>(step_idx) * static_cast<size_t>(STEP_BYTES);
    const int max_row      = rows - 1;
    const bool safe_bulk   = (tile_m + BM < rows) || (step_idx + 1 < n_steps_total);

    int r = tx / CHUNKS;
    int c = tx - r * CHUNKS;

    if (safe_bulk) {
        #pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            if (CHUNKS_TOTAL % 256 == 0 || s * 256 + tx < CHUNKS_TOTAL) {
                const int grow = min(tile_m + r, max_row);
                const uint8_t *bptr = w + static_cast<size_t>(grow) * row_bytes + k_off;
                const uint32_t align_off = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(bptr) & 15u);
                cp_async_cg_16(s_raw + r * STRIDE + c * 16, (bptr - align_off) + c * 16, true);
            }
            r += DR;
            c += DC;
            if (c >= CHUNKS) { c -= CHUNKS; r += 1; }
        }
    } else {
        #pragma unroll 1
        for (int s = 0; s < STEPS; ++s) {
            if (CHUNKS_TOTAL % 256 == 0 || s * 256 + tx < CHUNKS_TOTAL) {
                const int grow = min(tile_m + r, max_row);
                const uint8_t *bptr = w + static_cast<size_t>(grow) * row_bytes + k_off;
                const uint32_t align_off = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(bptr) & 15u);
                const uint8_t *src = (bptr - align_off) + c * 16;
                uint8_t *dst = s_raw + r * STRIDE + c * 16;
                const uint32_t valid_bytes = align_off + static_cast<uint32_t>(STEP_BYTES);
                if (grow < max_row || (static_cast<uint32_t>(c + 1) * 16u) <= valid_bytes) {
                    cp_async_cg_16(dst, src, true);
                } else if (static_cast<uint32_t>(c) * 16u < valid_bytes) {
                    const int n_u16 = static_cast<int>((valid_bytes - static_cast<uint32_t>(c) * 16u) >> 1);
                    const uint16_t *s16 = reinterpret_cast<const uint16_t *>(src);
                    uint16_t *d16 = reinterpret_cast<uint16_t *>(dst);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < n_u16) d16[i] = s16[i];
                    }
                }
            }
            r += DR;
            c += DC;
            if (c >= CHUNKS) { c -= CHUNKS; r += 1; }
        }
    }
}

/* All-256-thread CTA unpack of one K=128 tile (4 windows of 32 weights per row). */
template <class T, int BM>
__device__ __forceinline__ void unpack_w_cb_half(
        uint32_t *s_wq_u32,
        float *s_wsc,
        const uint8_t *s_raw,
        const uint32_t *stab,
        uint32_t w_align,
        int step_idx, int half, int tile_m, int rows, int n_steps_total, int tx) {
    constexpr int STEP_BYTES = cb_step_bytes<T>();
    constexpr int STRIDE     = cb_raw_stride<T>();
    constexpr int STEPS      = BM / 64;
    constexpr uint32_t MOD   = static_cast<uint32_t>(STEP_BYTES & 15);
    const int r_in           = tx >> 2;
    const int wi             = tx & 3;
    const int max_row        = rows - 1;
    const uint32_t ns_u      = static_cast<uint32_t>(n_steps_total);
    const uint32_t si_u      = static_cast<uint32_t>(step_idx);

    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        const int r = s * 64 + r_in;
        const int grow = min(tile_m + r, max_row);
        const uint32_t align_off = (w_align + (static_cast<uint32_t>(grow) * ns_u + si_u) * MOD) & 15u;
        const uint8_t *sr = s_raw + r * STRIDE + align_off;

        gguf::Win wn;
        if constexpr (cb_is_k128<T>()) {
            const uint8_t *blk = sr + (wi / T::kWinPerBlock) * T::kBlockBytes;
            T::decode(T::load(blk, wi % T::kWinPerBlock), stab, wn);
        } else {
            T::decode(T::load(sr, half * 4 + wi), stab, wn);
        }

        if constexpr (T::kHasAdd) {
            /* IQ1_S / IQ1_M: grid bytes are in {-1, 0, +1} and a[l] is +/-0.125 = +/-1/8.
             * Scaling weights by 8 yields exact int8 values in {-9, -7, -1, +1, +7, +9}
             * with scales s0 * 0.125f and s1 * 0.125f, eliminating kHasAdd entirely. */
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t d4 = (wn.a[l] < 0.0f) ? 0xFFFFFFFFu : 0x01010101u;
                const uint32_t w0 = (static_cast<uint32_t>(wn.w[2 * l]) << 3) & 0xF8F8F8F8u;
                const uint32_t w1 = (static_cast<uint32_t>(wn.w[2 * l + 1]) << 3) & 0xF8F8F8F8u;
                wn.w[2 * l]     = static_cast<int>(__vadd4(w0, d4));
                wn.w[2 * l + 1] = static_cast<int>(__vadd4(w1, d4));
            }
            wn.s0 *= 0.125f;
            wn.s1 *= 0.125f;
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_wq_u32[r * 32 + cb_swiz_word_idx(r, wi * 8 + j)] = static_cast<uint32_t>(wn.w[j]);
        }
        if constexpr (cb_k32_scale<T>()) {
            s_wsc[r * 4 + wi] = wn.s0;
        } else {
            s_wsc[r * 8 + wi * 2 + 0] = wn.s0;
            s_wsc[r * 8 + wi * 2 + 1] = wn.s1;
        }
    }
}

template <class T, int BM, int BN, int WARPS_M, int WARPS_N, bool GROUPED>
__device__ __forceinline__ void process_codebook_tile(
        uint8_t *smem,
        const uint8_t * __restrict__ w,
        const int8_t  * __restrict__ x_qs,
        const float   * __restrict__ x_ds,
        float * __restrict__ dst,
        const int * __restrict__ ids_dst,
        int *s_dst_col,
        const gguf::Tab<T::kTabWords> &tab,
        int rows, int col_end, int x_cols, int x_cols_pad, int ld,
        int n_steps_total,
        int tile_m, int tile_n,
        int step_start, int step_end) {
    constexpr int WM        = BM / WARPS_M;
    constexpr int WN        = BN / WARPS_N;
    constexpr int M_TILES   = WM / 16;
    constexpr int N_TILES   = WN / 8;
    constexpr int K32_N_GRP = (N_TILES >= 8) ? 4 : N_TILES;
    constexpr int K16_N_GRP = (N_TILES >= 8) ? 2 : N_TILES;

    constexpr int RAW_BUFS    = cb_raw_bufs<T>(BN);
    constexpr int RAW_STAGE   = BM * cb_raw_stride<T>();
    constexpr int UNPACK_BASE = RAW_BUFS * RAW_STAGE;
    constexpr int XQ_STAGE    = BN * 128;
    constexpr int XD_STAGE    = 4 * BN * static_cast<int>(sizeof(float));
    constexpr int XQ_BASE     = UNPACK_BASE + BM * 128 + cb_swsc_bytes<T>(BM);
    constexpr int XD_BASE     = XQ_BASE + 2 * XQ_STAGE;
    constexpr int TAB_BASE    = XD_BASE + 2 * XD_STAGE;

    auto sraw_ptr = [&](int b) -> uint8_t * { return smem + b * RAW_STAGE; };
    uint8_t *swq  = smem + UNPACK_BASE;
    float   *swsc = reinterpret_cast<float *>(smem + UNPACK_BASE + BM * 128);
    auto sxq_ptr  = [&](int b) -> uint8_t * { return smem + XQ_BASE + b * XQ_STAGE; };
    auto sxd_ptr  = [&](int b) -> float *   { return reinterpret_cast<float *>(smem + XD_BASE + b * XD_STAGE); };
    uint32_t *stab = reinterpret_cast<uint32_t *>(smem + TAB_BASE);

    const int tx = static_cast<int>(threadIdx.x);
    const int warp_id = tx >> 5;
    const int lane = tx & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const int warp_m = (warp_id / WARPS_N) * WM;
    const int warp_n = (warp_id % WARPS_N) * WN;

    if constexpr (T::kHostTabWords > 0) {
        gguf::stage_table<T::kTabWords, 256>(tab, stab);
    }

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

    auto run_half = [&](const uint8_t *wq, const float *wsc,
                        const uint8_t *xq, const float *xd) {
        if constexpr (cb_k32_scale<T>()) {
            #pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                uint32_t a_frag[M_TILES][4];
                float dA0[M_TILES], dA1[M_TILES];
                const int a_ch = g * 2 + ((lane >> 4) & 1);
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    const int r = warp_m + mi * 16 + (lane & 15);
                    const int swiz_ch = a_ch ^ (r & 7);
                    ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                wq + r * 128 + swiz_ch * 16);
                    const int r0 = warp_m + mi * 16 + group_id;
                    dA0[mi] = wsc[r0 * 4 + g];
                    dA1[mi] = wsc[(r0 + 8) * 4 + g];
                }

                const int b_ch = g * 2 + ((lane >> 3) & 1);
                #pragma unroll
                for (int n0 = 0; n0 < N_TILES; n0 += K32_N_GRP) {
                    uint32_t b0[K32_N_GRP], b1[K32_N_GRP];
                    float2 dB[K32_N_GRP];
                    #pragma unroll
                    for (int k = 0; k < K32_N_GRP; ++k) {
                        const int col0 = warp_n + (n0 + k) * 8;
                        const int c_ld = col0 + (lane & 7);
                        const int swiz_ch = b_ch ^ (c_ld & 7);
                        ldmatrix_x2(b0[k], b1[k], xq + c_ld * 128 + swiz_ch * 16);
                        dB[k] = *reinterpret_cast<const float2 *>(xd + g * BN + col0 + tid * 2);
                    }

                    #pragma unroll
                    for (int k = 0; k < K32_N_GRP; ++k) {
                        const int ni = n0 + k;
                        int c_reg[M_TILES][4];
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            mma_m16n8k32_s8(c_reg[mi][0], c_reg[mi][1], c_reg[mi][2], c_reg[mi][3],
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
            }
        } else {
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
                                wq + r * 128 + swiz_ch * 16);
                    const int r0 = warp_m + mi * 16 + group_id;
                    s0[mi] = *reinterpret_cast<const float2 *>(wsc + r0 * 8 + g * 2);
                    s1[mi] = *reinterpret_cast<const float2 *>(wsc + (r0 + 8) * 8 + g * 2);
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
                        ldmatrix_x2(b0[k], b1[k], xq + c_ld * 128 + swiz_ch * 16);
                        dB[k] = *reinterpret_cast<const float2 *>(xd + g * BN + col0 + tid * 2);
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
                            const float v0 = fmaf(static_cast<float>(c0[mi][0]), s0[mi].x,
                                                  static_cast<float>(c1[mi][0]) * s0[mi].y);
                            const float v1 = fmaf(static_cast<float>(c0[mi][1]), s0[mi].x,
                                                  static_cast<float>(c1[mi][1]) * s0[mi].y);
                            const float v2 = fmaf(static_cast<float>(c0[mi][2]), s1[mi].x,
                                                  static_cast<float>(c1[mi][2]) * s1[mi].y);
                            const float v3 = fmaf(static_cast<float>(c0[mi][3]), s1[mi].x,
                                                  static_cast<float>(c1[mi][3]) * s1[mi].y);
                            acc[mi][ni][0] = fmaf(v0, dB[k].x, acc[mi][ni][0]);
                            acc[mi][ni][1] = fmaf(v1, dB[k].y, acc[mi][ni][1]);
                            acc[mi][ni][2] = fmaf(v2, dB[k].x, acc[mi][ni][2]);
                            acc[mi][ni][3] = fmaf(v3, dB[k].y, acc[mi][ni][3]);
                        }
                    }
                }
            }
        }
    };

    const uint32_t w_align = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(w) & 15u);

    if constexpr (cb_is_k128<T>()) {
        issue_w_cb_raw<T, BM>(sraw_ptr(0), w, step_start, tile_m, rows, n_steps_total, tx);
        issue_x_k128<BN, false, GROUPED>(sxq_ptr(0), sxd_ptr(0), nullptr, x_qs, x_ds,
                                         step_start, tile_n, col_end, x_cols, x_cols_pad, tx);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
        unpack_w_cb_half<T, BM>(reinterpret_cast<uint32_t *>(swq), swsc, sraw_ptr(0),
                                stab, w_align, step_start, 0, tile_m, rows, n_steps_total, tx);
        __syncthreads();

        #pragma unroll 1
        for (int kh = step_start; kh < step_end; ++kh) {
            const int cur = (kh - step_start) & 1;
            const int nxt = cur ^ 1;
            const int kh_n = kh + 1;
            const bool has_next = kh_n < step_end;
            if (has_next) {
                issue_w_cb_raw<T, BM>(sraw_ptr(nxt), w, kh_n, tile_m, rows, n_steps_total, tx);
                issue_x_k128<BN, false, GROUPED>(sxq_ptr(nxt), sxd_ptr(nxt), nullptr, x_qs, x_ds,
                                                 kh_n, tile_n, col_end, x_cols, x_cols_pad, tx);
                cp_async_commit();
            }
            run_half(swq, swsc, sxq_ptr(cur), sxd_ptr(cur));
            if (has_next) {
                cp_async_wait<0>();
                __syncthreads();
                unpack_w_cb_half<T, BM>(reinterpret_cast<uint32_t *>(swq), swsc, sraw_ptr(nxt),
                                        stab, w_align, kh_n, 0, tile_m, rows, n_steps_total, tx);
                __syncthreads();
            }
        }
    } else if constexpr (BN <= 32) {
        issue_w_cb_raw<T, BM>(sraw_ptr(0), w, step_start, tile_m, rows, n_steps_total, tx);
        issue_x_k128<BN, false, GROUPED>(sxq_ptr(0), sxd_ptr(0), nullptr, x_qs, x_ds,
                                         step_start * 2, tile_n, col_end, x_cols, x_cols_pad, tx);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        #pragma unroll 1
        for (int kb = step_start; kb < step_end; ++kb) {
            const int w_cur = (kb - step_start) & 1;
            const int w_nxt = w_cur ^ 1;
            const bool has_next = (kb + 1) < step_end;

            issue_x_k128<BN, false, GROUPED>(sxq_ptr(1), sxd_ptr(1), nullptr, x_qs, x_ds,
                                             kb * 2 + 1, tile_n, col_end, x_cols, x_cols_pad, tx);
            cp_async_commit();
            if (has_next) {
                issue_w_cb_raw<T, BM>(sraw_ptr(w_nxt), w, kb + 1, tile_m, rows, n_steps_total, tx);
                cp_async_commit();
            }

            unpack_w_cb_half<T, BM>(reinterpret_cast<uint32_t *>(swq), swsc, sraw_ptr(w_cur),
                                    stab, w_align, kb, 0, tile_m, rows, n_steps_total, tx);
            __syncthreads();
            run_half(swq, swsc, sxq_ptr(0), sxd_ptr(0));

            if (has_next) cp_async_wait<1>(); else cp_async_wait<0>();
            __syncthreads();

            if (has_next) {
                issue_x_k128<BN, false, GROUPED>(sxq_ptr(0), sxd_ptr(0), nullptr, x_qs, x_ds,
                                                 (kb + 1) * 2, tile_n, col_end, x_cols, x_cols_pad, tx);
                cp_async_commit();
            }

            unpack_w_cb_half<T, BM>(reinterpret_cast<uint32_t *>(swq), swsc, sraw_ptr(w_cur),
                                    stab, w_align, kb, 1, tile_m, rows, n_steps_total, tx);
            __syncthreads();
            run_half(swq, swsc, sxq_ptr(1), sxd_ptr(1));

            if (has_next) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    } else {
        const int kh_start = step_start * 2;
        const int kh_end   = step_end * 2;
        issue_w_cb_raw<T, BM>(sraw_ptr(0), w, step_start, tile_m, rows, n_steps_total, tx);
        issue_x_k128<BN, false, GROUPED>(sxq_ptr(0), sxd_ptr(0), nullptr, x_qs, x_ds,
                                         kh_start, tile_n, col_end, x_cols, x_cols_pad, tx);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
        unpack_w_cb_half<T, BM>(reinterpret_cast<uint32_t *>(swq), swsc, sraw_ptr(0),
                                stab, w_align, step_start, 0, tile_m, rows, n_steps_total, tx);
        __syncthreads();

        #pragma unroll 1
        for (int kh = kh_start; kh < kh_end; ++kh) {
            const int cur = (kh - kh_start) & 1;
            const int nxt = cur ^ 1;
            const int kh_n = kh + 1;
            const bool has_next = kh_n < kh_end;
            if (has_next) {
                if ((kh_n & 1) == 0) {
                    issue_w_cb_raw<T, BM>(sraw_ptr(0), w, kh_n >> 1, tile_m, rows, n_steps_total, tx);
                }
                issue_x_k128<BN, false, GROUPED>(sxq_ptr(nxt), sxd_ptr(nxt), nullptr, x_qs, x_ds,
                                                 kh_n, tile_n, col_end, x_cols, x_cols_pad, tx);
                cp_async_commit();
            }
            run_half(swq, swsc, sxq_ptr(cur), sxd_ptr(cur));
            if (has_next) {
                cp_async_wait<0>();
                __syncthreads();
                unpack_w_cb_half<T, BM>(reinterpret_cast<uint32_t *>(swq), swsc, sraw_ptr(0),
                                        stab, w_align, kh_n >> 1, kh_n & 1, tile_m, rows,
                                        n_steps_total, tx);
                __syncthreads();
            }
        }
    }

    store_epilogue<BM, BN, M_TILES, N_TILES, false, false, GROUPED>(
        smem, acc, dst, nullptr, nullptr, 0u, 0, -1, EpiMode::DirectDst, nullptr,
        ids_dst, s_dst_col, warp_m, warp_n, group_id, tid, tx, tile_m, tile_n, rows, col_end, ld);
}

template <class T>
inline bool copy_codebook_tab(const void *table, size_t table_bytes, gguf::Tab<T::kTabWords> &tab) {
    if (table_bytes != 4u * static_cast<size_t>(T::kHostTabWords) ||
        (table_bytes != 0u && table == nullptr)) {
        return false;
    }
    std::memset(&tab, 0, sizeof(tab));
    if (table_bytes != 0u) {
        std::memcpy(&tab, table, table_bytes);
    }
    return true;
}

#ifdef GEMM_Q_DEFINE_DENSE_HELPERS
template <class T, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS>
__global__ void __launch_bounds__(256, MIN_BLOCKS)
gemm_q_codebook_dp_kernel(
        const uint8_t * __restrict__ w,
        const int8_t  * __restrict__ x_qs,
        const float   * __restrict__ x_ds,
        float * __restrict__ dst,
        gguf::Tab<T::kTabWords> tab,
        int rows, int k, int m, int m_pad, int ld,
        int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t smem[];
    const int n_steps = cb_is_k128<T>() ? (k >> 7) : (k >> 8);
    const int z = static_cast<int>(blockIdx.z);
    const int s_start = (n_steps * z) / split_k;
    const int s_end = (n_steps * (z + 1)) / split_k;
    if (s_start >= s_end) return;

    float *out_base = (split_k == 1)
        ? dst
        : (dst + static_cast<size_t>(blockIdx.z) * static_cast<size_t>(m) * static_cast<size_t>(rows));
    const int out_ld = (split_k == 1) ? ld : rows;
    const int tiles_m = static_cast<int>(gridDim.x);
    const int tiles_n = static_cast<int>(gridDim.y);
    int tm, tn;
    swizzle_tile_2d<4>(
        static_cast<int>(blockIdx.x) + static_cast<int>(blockIdx.y) * tiles_m,
        tiles_m, tiles_n, tm, tn);
    process_codebook_tile<T, BM, BN, WARPS_M, WARPS_N, false>(
        smem, w, x_qs, x_ds, out_base, nullptr, nullptr, tab,
        rows, m, m, m_pad, out_ld, n_steps,
        tm * BM, tn * BN, s_start, s_end);
#else
    (void)w; (void)x_qs; (void)x_ds; (void)dst; (void)tab;
    (void)rows; (void)k; (void)m; (void)m_pad; (void)ld; (void)split_k;
#endif
}

template <class T, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS>
inline cudaError_t launch_cb_dp(
        const uint8_t *w, const int8_t *x_qs, const float *x_ds,
        float *dst, void *scratch, size_t scratch_bytes,
        const gguf::Tab<T::kTabWords> &tab,
        int rows, int k, int m, int ld, int split_k, int device, cudaStream_t stream) {
    if (split_k > 1) {
        const size_t need = static_cast<size_t>(split_k) * static_cast<size_t>(m) *
                            static_cast<size_t>(rows) * sizeof(float);
        if (scratch == nullptr || scratch_bytes < need) {
            return cudaErrorInvalidValue;
        }
    }
    constexpr size_t smem = cb_smem_bytes<T, BM, BN>();
    static std::atomic<uint64_t> done_mask{0ULL};
    cudaError_t err = ensure_kernel_attrs(
        gemm_q_codebook_dp_kernel<T, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS>, smem, device, done_mask);
    if (err != cudaSuccess) {
        return err;
    }
    const int m_pad = pad16(m);
    const dim3 grid(static_cast<unsigned>(ceil_div_i64(rows, BM)),
                    static_cast<unsigned>(ceil_div_i64(m, BN)),
                    static_cast<unsigned>(split_k));
    float *target = (split_k == 1) ? dst : reinterpret_cast<float *>(scratch);
    gemm_q_codebook_dp_kernel<T, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS>
        <<<grid, 256u, smem, stream>>>(w, x_qs, x_ds, target, tab, rows, k, m, m_pad, ld, split_k);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        gguf::note_argument_failure(err, sizeof(tab));
        return err;
    }
    if (split_k > 1) {
        return launch_splitk_reduce(reinterpret_cast<const float *>(scratch), dst, nullptr,
                                    rows, m, ld, split_k, device, stream);
    }
    return cudaSuccess;
}

inline int cb_dense_split_k(int rows, int k, int m, int bm, int bn, int nsm, bool is_k128) {
    const int n_steps = is_k128 ? (k >> 7) : (k >> 8);
    const int64_t ntiles = ceil_div_i64(rows, bm) * ceil_div_i64(m, bn);
    const int max_sk = (bn <= 32) ? 4 : 2;
    const int sk = choose_split_k(ntiles, n_steps, nsm, max_sk);
    if (sk <= 1) return 1;
    /* Cap split_k so scratch stays within inference_cuda_gemm_q_fixup_bytes(nsm). */
    const size_t max_fixup = static_cast<size_t>(nsm) * 128u * 128u * sizeof(float);
    const size_t per_sk = static_cast<size_t>(m) * static_cast<size_t>(rows) * sizeof(float);
    if (per_sk == 0u || static_cast<size_t>(sk) * per_sk > max_fixup) {
        return 1;
    }
    return sk;
}

inline size_t cb_required_fixup_bytes(int rows, int k, int m, int nsm, bool is_k128) {
    const int bm = (m <= 64) ? 64 : 128;
    const int bn = (m <= 16) ? 16 : ((m <= 32) ? 32 : ((m <= 64) ? 64 : 128));
    const int sk = cb_dense_split_k(rows, k, m, bm, bn, nsm, is_k128);
    return (sk > 1) ? static_cast<size_t>(sk) * static_cast<size_t>(m) *
                          static_cast<size_t>(rows) * sizeof(float)
                    : 0u;
}

template <class T>
inline cudaError_t launch_codebook_dense(
        const void *w, const int8_t *x_qs, const float *x_ds,
        float *dst, void *fixup, size_t fixup_bytes,
        const void *table, size_t table_bytes,
        int rows, int k, int m, int ld, int nsm, int device, cudaStream_t stream) {
    gguf::Tab<T::kTabWords> tab;
    if (!copy_codebook_tab<T>(table, table_bytes, tab)) {
        return cudaErrorInvalidValue;
    }
    constexpr bool k128 = cb_is_k128<T>();
    const uint8_t *wb = reinterpret_cast<const uint8_t *>(w);
    if (m <= 16) {
        const int sk = cb_dense_split_k(rows, k, m, 64, 16, nsm, k128);
        return launch_cb_dp<T, 64, 16, 4, 2, 2>(wb, x_qs, x_ds, dst, fixup, fixup_bytes, tab,
                                                rows, k, m, ld, sk, device, stream);
    } else if (m <= 32) {
        const int sk = cb_dense_split_k(rows, k, m, 64, 32, nsm, k128);
        return launch_cb_dp<T, 64, 32, 4, 2, 2>(wb, x_qs, x_ds, dst, fixup, fixup_bytes, tab,
                                                rows, k, m, ld, sk, device, stream);
    } else if (m <= 64) {
        const int sk = cb_dense_split_k(rows, k, m, 64, 64, nsm, k128);
        return launch_cb_dp<T, 64, 64, 4, 2, 2>(wb, x_qs, x_ds, dst, fixup, fixup_bytes, tab,
                                                rows, k, m, ld, sk, device, stream);
    } else {
        const int sk = cb_dense_split_k(rows, k, m, 128, 128, nsm, k128);
        return launch_cb_dp<T, 128, 128, 4, 2, 1>(wb, x_qs, x_ds, dst, fixup, fixup_bytes, tab,
                                                  rows, k, m, ld, sk, device, stream);
    }
}
#endif  // GEMM_Q_DEFINE_DENSE_HELPERS

#ifdef GEMM_Q_DEFINE_MMID_HELPERS
template <class T, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS>
__global__ void __launch_bounds__(256, MIN_BLOCKS)
gemm_q_codebook_mmid_kernel(
        const uint8_t * __restrict__ w,
        const int8_t  * __restrict__ x_qs,
        const float   * __restrict__ x_ds,
        const int     * __restrict__ ids_dst,
        const int     * __restrict__ expert_bounds,
        float * __restrict__ dst,
        gguf::Tab<T::kTabWords> tab,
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
    const int n_steps = cb_is_k128<T>() ? (k >> 7) : (k >> 8);
    process_codebook_tile<T, BM, BN, WARPS_M, WARPS_N, true>(
        smem, w_expert, x_qs, x_ds, dst, ids_dst, s_dst_col, tab,
        rows, grp[2], total_cols, total_cols_pad, ld, n_steps,
        tm * BM, grp[1], 0, n_steps);
#else
    (void)w; (void)x_qs; (void)x_ds; (void)ids_dst; (void)expert_bounds;
    (void)dst; (void)tab; (void)expert_stride; (void)rows; (void)k;
    (void)n_experts; (void)total_cols; (void)total_cols_pad; (void)ld; (void)tiles_m;
#endif
}

template <class T, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS>
inline cudaError_t launch_cb_mmid_tile(
        const uint8_t *w, const int8_t *x_qs, const float *x_ds,
        const int *ids_dst, const int *expert_bounds, float *dst,
        const gguf::Tab<T::kTabWords> &tab,
        size_t expert_stride, int rows, int k, int n_experts, int total_cols, int ld,
        int device, cudaStream_t stream) {
    constexpr size_t smem = cb_smem_bytes<T, BM, BN>();
    static std::atomic<uint64_t> done_mask{0ULL};
    cudaError_t err = ensure_kernel_attrs(
        gemm_q_codebook_mmid_kernel<T, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS>,
        smem, device, done_mask);
    if (err != cudaSuccess) {
        return err;
    }
    const int total_cols_pad = pad16(total_cols);
    const int64_t tiles_m = ceil_div_i64(rows, BM);
    const int64_t active_experts = (total_cols < n_experts) ? total_cols : n_experts;
    const int64_t max_col_tiles = ceil_div_i64(total_cols, BN) + active_experts;
    const int64_t total_blocks = tiles_m * max_col_tiles;
    gemm_q_codebook_mmid_kernel<T, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS>
        <<<static_cast<unsigned>(total_blocks), 256u, smem, stream>>>(
            w, x_qs, x_ds, ids_dst, expert_bounds, dst, tab, expert_stride,
            rows, k, n_experts, total_cols, total_cols_pad, ld, static_cast<int>(tiles_m));
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        gguf::note_argument_failure(err, sizeof(tab));
    }
    return err;
}

template <class T>
inline cudaError_t launch_codebook_mmid(
        const void *w, const int8_t *x_qs, const float *x_ds,
        const int *ids_dst, const int *expert_bounds, float *dst,
        const void *table, size_t table_bytes,
        size_t expert_stride, int rows, int k, int n_experts, int total_cols, int m, int ld,
        int device, cudaStream_t stream) {
    gguf::Tab<T::kTabWords> tab;
    if (!copy_codebook_tab<T>(table, table_bytes, tab)) {
        return cudaErrorInvalidValue;
    }
    const uint8_t *wb = reinterpret_cast<const uint8_t *>(w);
    const int64_t tc = static_cast<int64_t>(total_cols);
    const int64_t ne = static_cast<int64_t>(n_experts);
    if (m <= 16 || tc <= 16LL * ne) {
        return launch_cb_mmid_tile<T, 64, 16, 4, 2, 2>(
            wb, x_qs, x_ds, ids_dst, expert_bounds, dst, tab, expert_stride,
            rows, k, n_experts, total_cols, ld, device, stream);
    } else if (m <= 32 || tc <= 32LL * ne) {
        return launch_cb_mmid_tile<T, 64, 32, 4, 2, 2>(
            wb, x_qs, x_ds, ids_dst, expert_bounds, dst, tab, expert_stride,
            rows, k, n_experts, total_cols, ld, device, stream);
    } else if (m <= 64 || tc <= 96LL * ne) {
        return launch_cb_mmid_tile<T, 64, 64, 4, 2, 2>(
            wb, x_qs, x_ds, ids_dst, expert_bounds, dst, tab, expert_stride,
            rows, k, n_experts, total_cols, ld, device, stream);
    } else {
        return launch_cb_mmid_tile<T, 128, 128, 4, 2, 1>(
            wb, x_qs, x_ds, ids_dst, expert_bounds, dst, tab, expert_stride,
            rows, k, n_experts, total_cols, ld, device, stream);
    }
}
#endif  // GEMM_Q_DEFINE_MMID_HELPERS

}  // namespace gemm_q_ampere
