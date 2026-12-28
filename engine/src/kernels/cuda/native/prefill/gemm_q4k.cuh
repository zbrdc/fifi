/*
 * In-house Ampere INT8 + TF32 Tensor Core Q4_K / Q5_K Prefill GEMM.
 *
 * Operates directly on native GGUF block_q4_K (144 B / 256 values) and
 * block_q5_K (176 B / 256 values) weights and the universal Q8_1 activation
 * layout produced by quantize_q8_1_kernel. Supports both data-parallel (with
 * optional Split-K) and in-kernel 1-hop Stream-K schedules with zero static
 * device state and zero register spills.
 */
#pragma once

#include <type_traits>
#include "gemm_q_common.cuh"

namespace gemm_q_ampere {

template <int BM, int BN, int WARPS_M, int WARPS_N, bool TRAILING_SYNC, bool GROUPED = false,
          bool W_EVICT_FIRST = false, bool IS_Q5K = false>
__device__ __forceinline__ void process_q4k_tile(
        uint8_t *smem,
        const uint8_t * __restrict__ w,
        const int8_t  * __restrict__ x_qs,
        const float   * __restrict__ x_ds,
        float * __restrict__ dst,
        float * __restrict__ fixup_buf,
        uint32_t * __restrict__ sk_flags,
        uint32_t sk_epoch,
        const uint32_t *sk_epi,
        const int * __restrict__ ids_dst,
        int *s_dst_col,
        int rows, int col_end, int x_cols, int x_cols_pad, int ld,
        int n_k256_total,
        int tile_m, int tile_n,
        int kb_start, int kb_end) {
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int M_TILES = WM / 16;
    constexpr int N_TILES = WN / 8;

    constexpr int BLOCK_BYTES    = IS_Q5K ? 176 : 144;
    constexpr int QS_OFF         = IS_Q5K ? 48 : 16;
    constexpr int W_STAGE_BYTES  = BM * BLOCK_BYTES;
    constexpr int XQ_STAGE_BYTES = BN * 128;
    constexpr int XD_STRIDE      = BN;
    constexpr int XS_STRIDE      = BN + 8;
    constexpr int XD_STAGE_BYTES = 4 * XD_STRIDE * static_cast<int>(sizeof(float));
    constexpr int XS_STAGE_BYTES = 4 * XS_STRIDE * static_cast<int>(sizeof(float));

    constexpr int XQ_BASE = 2 * W_STAGE_BYTES;
    constexpr int XD_BASE = XQ_BASE + 2 * XQ_STAGE_BYTES;
    constexpr int XS_BASE = XD_BASE + 2 * XD_STAGE_BYTES;

    auto sw_ptr  = [&](int buf) -> uint8_t * { return smem + buf * W_STAGE_BYTES; };
    auto sxq_ptr = [&](int buf) -> uint8_t * { return smem + XQ_BASE + buf * XQ_STAGE_BYTES; };
    auto sxd_ptr = [&](int buf) -> float * { return reinterpret_cast<float *>(smem + XD_BASE + buf * XD_STAGE_BYTES); };
    auto sxs_ptr = [&](int buf) -> float * { return reinterpret_cast<float *>(smem + XS_BASE + buf * XS_STAGE_BYTES); };

    const int tx = static_cast<int>(threadIdx.x);
    const int warp_id = tx >> 5;
    const int lane = tx & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;

    const int warp_m = (warp_id / WARPS_N) * WM;
    const int warp_n = (warp_id % WARPS_N) * WN;

    const uint32_t w_row_bytes = static_cast<uint32_t>(n_k256_total) * static_cast<uint32_t>(BLOCK_BYTES);

    auto issue_w = [&](int kb, int buf) {
        constexpr int W_CHUNKS  = BLOCK_BYTES / 16;  /* 9 for Q4_K, 11 for Q5_K */
        constexpr int TOTAL_W_Q = BM * W_CHUNKS;
        constexpr int W_STEPS   = (TOTAL_W_Q + 255) / 256;
        constexpr int R_STEP    = 256 / W_CHUNKS;    /* 28 for Q4_K, 23 for Q5_K */
        constexpr int Q_STEP    = 256 % W_CHUNKS;    /* 4 for Q4_K, 3 for Q5_K */
        uint8_t *dst_w = sw_ptr(buf);
        int r = tx / W_CHUNKS;
        int q = tx - r * W_CHUNKS;
        #pragma unroll 1
        for (int s = 0; s < W_STEPS; ++s) {
            if constexpr (BM == 128) {
                asm volatile("" : "+r"(r), "+r"(q));
            }
            const int idx = s * 256 + tx;
            if (TOTAL_W_Q % 256 == 0 || idx < TOTAL_W_Q) {
                const int grow = tile_m + r;
                const bool valid = grow < rows;
                const uint8_t *src = valid
                    ? (w + static_cast<size_t>(grow) * w_row_bytes +
                       static_cast<size_t>(kb) * static_cast<size_t>(BLOCK_BYTES) + q * 16)
                    : w;
                if constexpr (W_EVICT_FIRST) {
                    cp_async_cg_16_evict_first(dst_w + r * BLOCK_BYTES + q * 16, src, valid,
                                               l2_policy_evict_first());
                } else {
                    cp_async_cg_16(dst_w + r * BLOCK_BYTES + q * 16, src, valid);
                }
                r += R_STEP;
                q += Q_STEP;
                if (q >= W_CHUNKS) { q -= W_CHUNKS; r += 1; }
            }
        }
    };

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

    issue_w(kb_start, 0);
    issue_x_k128<BN, true, GROUPED>(sxq_ptr(0), sxd_ptr(0), sxs_ptr(0), x_qs, x_ds, kb_start * 2, tile_n, col_end, x_cols, x_cols_pad, tx);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    auto run_subblock = [&](const uint32_t a_frag[M_TILES][4],
                            const float dA0[M_TILES], const float dA1[M_TILES],
                            const uint8_t *sxq, const float *sxd,
                            int g_in_half) {
        constexpr int N_GRP = (N_TILES >= 8) ? ((TRAILING_SYNC || GROUPED) ? 1 : 4) : N_TILES;
        const int ch_ld = g_in_half * 2 + ((lane >> 3) & 1);

        #pragma unroll
        for (int n0 = 0; n0 < N_TILES; n0 += N_GRP) {
            uint32_t b0[N_GRP], b1[N_GRP];
            float2 dB[N_GRP];
            #pragma unroll
            for (int k = 0; k < N_GRP; ++k) {
                const int col0 = warp_n + (n0 + k) * 8;
                const int c_ld = col0 + (lane & 7);
                const int swiz_ch = ch_ld ^ (c_ld & 7);
                ldmatrix_x2(b0[k], b1[k], sxq + c_ld * 128 + swiz_ch * 16);
                dB[k] = *reinterpret_cast<const float2 *>(
                    sxd + g_in_half * XD_STRIDE + col0 + tid * 2);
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

    auto compute_half_int8 = [&](const uint8_t *sw, const uint8_t *sxq, const float *sxd,
                                 const float d_r0[M_TILES], const float d_r1[M_TILES],
                                 const uint32_t sc_r0[M_TILES], const uint32_t sc_r1[M_TILES],
                                 auto chunk_base_tag) {
        constexpr int CHUNK_BASE = decltype(chunk_base_tag)::value;
        #pragma unroll 1
        for (int ch_in_half = 0; ch_in_half < 2; ++ch_in_half) {
            const int chunk = CHUNK_BASE + ch_in_half;
            const int g0 = ch_in_half * 2;
            const int g1 = g0 + 1;

            uint32_t rawA[M_TILES][4];
            [[maybe_unused]] uint32_t qhA[M_TILES][4];
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int r = warp_m + mi * 16 + (lane & 15);
                const int h16 = (lane >> 4) & 1;
                ldmatrix_x4(rawA[mi][0], rawA[mi][1], rawA[mi][2], rawA[mi][3],
                            sw + r * BLOCK_BYTES + QS_OFF + chunk * 32 + h16 * 16);
                if constexpr (IS_Q5K) {
                    ldmatrix_x4(qhA[mi][0], qhA[mi][1], qhA[mi][2], qhA[mi][3],
                                sw + r * BLOCK_BYTES + 16 + h16 * 16);
                }
            }

            {
                uint32_t a_lo[M_TILES][4];
                float dA0[M_TILES], dA1[M_TILES];
                const int sh0 = 8 * g0;
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    if constexpr (IS_Q5K) {
                        const int qh_sh0 = (CHUNK_BASE == 0) ? (4 - 2 * ch_in_half) : (2 * ch_in_half);
                        if constexpr (CHUNK_BASE == 0) {
                            a_lo[mi][0] = (rawA[mi][0] & 0x0F0F0F0Fu) | ((qhA[mi][0] << qh_sh0) & 0x10101010u);
                            a_lo[mi][1] = (rawA[mi][1] & 0x0F0F0F0Fu) | ((qhA[mi][1] << qh_sh0) & 0x10101010u);
                            a_lo[mi][2] = (rawA[mi][2] & 0x0F0F0F0Fu) | ((qhA[mi][2] << qh_sh0) & 0x10101010u);
                            a_lo[mi][3] = (rawA[mi][3] & 0x0F0F0F0Fu) | ((qhA[mi][3] << qh_sh0) & 0x10101010u);
                        } else {
                            a_lo[mi][0] = (rawA[mi][0] & 0x0F0F0F0Fu) | ((qhA[mi][0] >> qh_sh0) & 0x10101010u);
                            a_lo[mi][1] = (rawA[mi][1] & 0x0F0F0F0Fu) | ((qhA[mi][1] >> qh_sh0) & 0x10101010u);
                            a_lo[mi][2] = (rawA[mi][2] & 0x0F0F0F0Fu) | ((qhA[mi][2] >> qh_sh0) & 0x10101010u);
                            a_lo[mi][3] = (rawA[mi][3] & 0x0F0F0F0Fu) | ((qhA[mi][3] >> qh_sh0) & 0x10101010u);
                        }
                    } else {
                        a_lo[mi][0] = rawA[mi][0] & 0x0F0F0F0Fu;
                        a_lo[mi][1] = rawA[mi][1] & 0x0F0F0F0Fu;
                        a_lo[mi][2] = rawA[mi][2] & 0x0F0F0F0Fu;
                        a_lo[mi][3] = rawA[mi][3] & 0x0F0F0F0Fu;
                    }
                    dA0[mi] = d_r0[mi] * static_cast<float>((sc_r0[mi] >> sh0) & 0xFFu);
                    dA1[mi] = d_r1[mi] * static_cast<float>((sc_r1[mi] >> sh0) & 0xFFu);
                }
                run_subblock(a_lo, dA0, dA1, sxq, sxd, g0);
            }

            {
                float dA0[M_TILES], dA1[M_TILES];
                const int sh1 = 8 * g1;
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    if constexpr (IS_Q5K) {
                        const int qh_sh1 = (CHUNK_BASE == 0) ? (3 - 2 * ch_in_half) : (1 + 2 * ch_in_half);
                        if constexpr (CHUNK_BASE == 0) {
                            rawA[mi][0] = ((rawA[mi][0] >> 4) & 0x0F0F0F0Fu) | ((qhA[mi][0] << qh_sh1) & 0x10101010u);
                            rawA[mi][1] = ((rawA[mi][1] >> 4) & 0x0F0F0F0Fu) | ((qhA[mi][1] << qh_sh1) & 0x10101010u);
                            rawA[mi][2] = ((rawA[mi][2] >> 4) & 0x0F0F0F0Fu) | ((qhA[mi][2] << qh_sh1) & 0x10101010u);
                            rawA[mi][3] = ((rawA[mi][3] >> 4) & 0x0F0F0F0Fu) | ((qhA[mi][3] << qh_sh1) & 0x10101010u);
                        } else {
                            rawA[mi][0] = ((rawA[mi][0] >> 4) & 0x0F0F0F0Fu) | ((qhA[mi][0] >> qh_sh1) & 0x10101010u);
                            rawA[mi][1] = ((rawA[mi][1] >> 4) & 0x0F0F0F0Fu) | ((qhA[mi][1] >> qh_sh1) & 0x10101010u);
                            rawA[mi][2] = ((rawA[mi][2] >> 4) & 0x0F0F0F0Fu) | ((qhA[mi][2] >> qh_sh1) & 0x10101010u);
                            rawA[mi][3] = ((rawA[mi][3] >> 4) & 0x0F0F0F0Fu) | ((qhA[mi][3] >> qh_sh1) & 0x10101010u);
                        }
                    } else {
                        rawA[mi][0] = (rawA[mi][0] >> 4) & 0x0F0F0F0Fu;
                        rawA[mi][1] = (rawA[mi][1] >> 4) & 0x0F0F0F0Fu;
                        rawA[mi][2] = (rawA[mi][2] >> 4) & 0x0F0F0F0Fu;
                        rawA[mi][3] = (rawA[mi][3] >> 4) & 0x0F0F0F0Fu;
                    }
                    dA0[mi] = d_r0[mi] * static_cast<float>((sc_r0[mi] >> sh1) & 0xFFu);
                    dA1[mi] = d_r1[mi] * static_cast<float>((sc_r1[mi] >> sh1) & 0xFFu);
                }
                run_subblock(rawA, dA0, dA1, sxq, sxd, g1);
            }
        }
    };

    #pragma unroll 1
    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int w_cur = (kb - kb_start) & 1;
        const int w_nxt = w_cur ^ 1;
        const bool has_next = (kb + 1) < kb_end;
        const uint8_t *sw = sw_ptr(w_cur);

        if constexpr ((TRAILING_SYNC || GROUPED) && BM == 128) {
            asm volatile("" : "+r"(tile_m), "+r"(tile_n), "+l"(sw));
        }
        issue_x_k128<BN, true, GROUPED>(sxq_ptr(1), sxd_ptr(1), sxs_ptr(w_cur * 2 + 1), x_qs, x_ds, kb * 2 + 1, tile_n, col_end, x_cols, x_cols_pad, tx);
        cp_async_commit();
        if (has_next) {
            issue_w(kb + 1, w_nxt);
            cp_async_commit();
        }

        {
            float d_r0[M_TILES], d_r1[M_TILES];
            uint32_t sc03_r0[M_TILES], sc03_r1[M_TILES];
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int r0 = warp_m + mi * 16 + group_id;
                const uint2 h0 = *reinterpret_cast<const uint2 *>(sw + r0 * BLOCK_BYTES);
                const uint2 h1 = *reinterpret_cast<const uint2 *>(sw + (r0 + 8) * BLOCK_BYTES);
                d_r0[mi] = __half2float(*reinterpret_cast<const __half *>(&h0.x));
                d_r1[mi] = __half2float(*reinterpret_cast<const __half *>(&h1.x));
                sc03_r0[mi] = h0.y & 0x3F3F3F3Fu;
                sc03_r1[mi] = h1.y & 0x3F3F3F3Fu;
            }
            compute_half_int8(sw, sxq_ptr(0), sxd_ptr(0), d_r0, d_r1, sc03_r0, sc03_r1,
                              std::integral_constant<int, 0>{});
        }

        if (has_next) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (has_next) {
            issue_x_k128<BN, true, GROUPED>(sxq_ptr(0), sxd_ptr(0), sxs_ptr(w_nxt * 2 + 0), x_qs, x_ds, (kb + 1) * 2, tile_n, col_end, x_cols, x_cols_pad, tx);
            cp_async_commit();
        }

        {
            float d_r0[M_TILES], d_r1[M_TILES];
            uint32_t sc47_r0[M_TILES], sc47_r1[M_TILES];
            uint32_t mA[M_TILES][4];
            const int shift_t = 8 * tid;

            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int r0 = warp_m + mi * 16 + group_id;
                const uint4 h0 = *reinterpret_cast<const uint4 *>(sw + r0 * BLOCK_BYTES);
                const uint4 h1 = *reinterpret_cast<const uint4 *>(sw + (r0 + 8) * BLOCK_BYTES);
                const float2 dm0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0.x));
                const float2 dm1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1.x));
                d_r0[mi] = dm0.x;
                d_r1[mi] = dm1.x;
                sc47_r0[mi] = (h0.w & 0x0F0F0F0Fu) | ((h0.y >> 2) & 0x30303030u);
                sc47_r1[mi] = (h1.w & 0x0F0F0F0Fu) | ((h1.y >> 2) & 0x30303030u);

                const uint32_t mn03_0 = h0.z & 0x3F3F3F3Fu;
                const uint32_t mn47_0 = ((h0.w >> 4) & 0x0F0F0F0Fu) | ((h0.z >> 2) & 0x30303030u);
                const uint32_t mn03_1 = h1.z & 0x3F3F3F3Fu;
                const uint32_t mn47_1 = ((h1.w >> 4) & 0x0F0F0F0Fu) | ((h1.z >> 2) & 0x30303030u);

                const float neg_dm0 = -dm0.y;
                const float neg_dm1 = -dm1.y;
                mA[mi][0] = f32_to_tf32(neg_dm0 * static_cast<float>((mn03_0 >> shift_t) & 0xFFu));
                mA[mi][1] = f32_to_tf32(neg_dm1 * static_cast<float>((mn03_1 >> shift_t) & 0xFFu));
                mA[mi][2] = f32_to_tf32(neg_dm0 * static_cast<float>((mn47_0 >> shift_t) & 0xFFu));
                mA[mi][3] = f32_to_tf32(neg_dm1 * static_cast<float>((mn47_1 >> shift_t) & 0xFFu));
            }

            const float *sxs0 = sxs_ptr(w_cur * 2 + 0);
            const float *sxs1 = sxs_ptr(w_cur * 2 + 1);
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                const int col = warp_n + ni * 8 + group_id;
                const uint32_t sB0_tf32 = f32_to_tf32(sxs0[tid * XS_STRIDE + col]);
                const uint32_t sB1_tf32 = f32_to_tf32(sxs1[tid * XS_STRIDE + col]);
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    mma_m16n8k8_tf32_acc(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        mA[mi][0], mA[mi][1], mA[mi][2], mA[mi][3],
                        sB0_tf32, sB1_tf32);
                }
            }

            compute_half_int8(sw, sxq_ptr(1), sxd_ptr(1), d_r0, d_r1, sc47_r0, sc47_r1,
                              std::integral_constant<int, 2>{});
        }

        if (has_next) {
            cp_async_wait<0>();
            __syncthreads();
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
    store_epilogue<BM, BN, M_TILES, N_TILES, TRAILING_SYNC, false, GROUPED>(
        smem, acc, dst, fixup_buf, sk_flags, sk_epoch, pred_lo, pred_hi, epi_mode, nullptr,
        ids_dst, s_dst_col, warp_m, warp_n, group_id, tid, tx, tile_m, tile_n, rows, col_end, ld);
}

template <int BM, int BN, bool IS_Q5K = false>
constexpr size_t q4k_smem_bytes() {
    constexpr size_t block_bytes = IS_Q5K ? 176u : 144u;
    constexpr size_t smem_main =
        2u * BM * block_bytes +
        2u * BN * 128u +
        2u * 4u * BN * sizeof(float) +
        4u * 4u * (BN + 8u) * sizeof(float);
    constexpr size_t smem_epi = static_cast<size_t>(BM) * static_cast<size_t>(BN) * sizeof(float);
    return (smem_main > smem_epi) ? smem_main : smem_epi;
}

#ifdef GEMM_Q_DEFINE_DENSE_HELPERS
template <int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS, bool W_EVICT_FIRST = false,
          bool IS_Q5K = false>
__global__ void __launch_bounds__(256, MIN_BLOCKS)
q4k_mma_dp_kernel(
        const uint8_t * __restrict__ w,
        const int8_t  * __restrict__ x_qs,
        const float   * __restrict__ x_ds,
        float * __restrict__ dst,
        int rows, int k, int m, int m_pad, int ld,
        int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t smem[];
    const int n_k256 = k >> 8;
    const int z = static_cast<int>(blockIdx.z);
    const int kb_start = (n_k256 * z) / split_k;
    const int kb_end = (n_k256 * (z + 1)) / split_k;
    if (kb_start >= kb_end) return;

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
    process_q4k_tile<BM, BN, WARPS_M, WARPS_N, false, false, W_EVICT_FIRST, IS_Q5K>(
        smem, w, x_qs, x_ds, out_base, nullptr, nullptr, 0u, nullptr, nullptr, nullptr,
        rows, m, m, m_pad, out_ld, n_k256,
        tm * BM, tn * BN,
        kb_start, kb_end);
#else
    (void)w; (void)x_qs; (void)x_ds; (void)dst;
    (void)rows; (void)k; (void)m; (void)m_pad; (void)ld; (void)split_k;
#endif
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS, bool W_EVICT_FIRST = false,
          bool IS_Q5K = false>
__global__ void __launch_bounds__(256, MIN_BLOCKS)
q4k_mma_streamk_kernel(
        const uint8_t * __restrict__ w,
        const int8_t  * __restrict__ x_qs,
        const float   * __restrict__ x_ds,
        float * __restrict__ dst,
        float * __restrict__ fixup_buf,
        uint32_t * __restrict__ sk_flags,
        uint32_t sk_epoch,
        int rows, int k, int m, int m_pad, int ld,
        int tiles_m, uint32_t sk_q, uint32_t sk_r) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ uint32_t sk_st[12];
    const uint32_t n_k256 = static_cast<uint32_t>(k >> 8);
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
                sk_st[4]  = mid_t;
                sk_st[7]  = ph | head_bit;
                sk_st[8]  = t_cur;
                sk_st[9]  = kb_s;
                sk_st[10] = kb_e;
                sk_st[11] = emode;
            } else {
                sk_st[11] = 0xFFFFFFFFu;
            }
        }
        __syncthreads();
        if (sk_st[11] == 0xFFFFFFFFu) break;

        const uint32_t t_cur = sk_st[8];
        const int tm = static_cast<int>(t_cur % static_cast<uint32_t>(tiles_m));
        const int tn = static_cast<int>(t_cur / static_cast<uint32_t>(tiles_m));
        process_q4k_tile<BM, BN, WARPS_M, WARPS_N, true, false, W_EVICT_FIRST, IS_Q5K>(
            smem, w, x_qs, x_ds, dst, fixup_buf, sk_flags, sk_epoch, sk_st, nullptr, nullptr,
            rows, m, m, m_pad, ld, static_cast<int>(n_k256),
            tm * BM, tn * BN,
            static_cast<int>(sk_st[9]), static_cast<int>(sk_st[10]));
    }
#else
    (void)w; (void)x_qs; (void)x_ds; (void)dst; (void)fixup_buf;
    (void)sk_flags; (void)sk_epoch; (void)rows; (void)k; (void)m;
    (void)m_pad; (void)ld; (void)tiles_m; (void)sk_q; (void)sk_r;
#endif
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS, bool W_EVICT_FIRST = false,
          bool IS_Q5K = false>
inline cudaError_t launch_q4k_dp(const uint8_t *w, const int8_t *x_qs, const float *x_ds,
                                 float *dst, void *scratch, size_t scratch_bytes,
                                 int rows, int k, int m, int ld, int split_k,
                                 int device, cudaStream_t stream) {
    if (split_k > 1) {
        const size_t need = static_cast<size_t>(split_k) * static_cast<size_t>(m) *
                            static_cast<size_t>(rows) * sizeof(float);
        if (scratch == nullptr || scratch_bytes < need) {
            return cudaErrorInvalidValue;
        }
    }
    constexpr size_t smem = q4k_smem_bytes<BM, BN, IS_Q5K>();
    static std::atomic<uint64_t> done_mask{0ULL};
    cudaError_t err = ensure_kernel_attrs(
        q4k_mma_dp_kernel<BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, IS_Q5K>,
        smem, device, done_mask);
    if (err != cudaSuccess) {
        return err;
    }
    const int m_pad = pad16(m);
    const dim3 grid(static_cast<unsigned>(ceil_div_i64(rows, BM)),
                    static_cast<unsigned>(ceil_div_i64(m, BN)),
                    static_cast<unsigned>(split_k));
    float *target = (split_k == 1) ? dst : reinterpret_cast<float *>(scratch);
    q4k_mma_dp_kernel<BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, IS_Q5K>
        <<<grid, 256u, smem, stream>>>(w, x_qs, x_ds, target, rows, k, m, m_pad, ld, split_k);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    if (split_k > 1) {
        return launch_splitk_reduce(reinterpret_cast<const float *>(scratch), dst, nullptr,
                                    rows, m, ld, split_k, device, stream);
    }
    return cudaSuccess;
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS, bool W_EVICT_FIRST = false,
          bool IS_Q5K = false>
inline cudaError_t launch_q4k_streamk(const uint8_t *w, const int8_t *x_qs, const float *x_ds,
                                      float *dst, void *fixup, size_t fixup_bytes,
                                      int rows, int k, int m, int ld,
                                      int n_blocks, int device, cudaStream_t stream) {
    const size_t flags_raw = static_cast<size_t>(n_blocks) * sizeof(uint32_t);
    const size_t flags_bytes = align256(flags_raw);
    const size_t partials_bytes =
        static_cast<size_t>(n_blocks) * static_cast<size_t>(BM) * static_cast<size_t>(BN) * sizeof(float);
    if (fixup == nullptr || fixup_bytes < flags_bytes + partials_bytes) {
        return cudaErrorInvalidValue;
    }
    constexpr size_t smem = q4k_smem_bytes<BM, BN, IS_Q5K>();
    static std::atomic<uint64_t> done_mask{0ULL};
    static std::atomic<int> active_cache[64];
    int max_active = 0;
    cudaError_t err = streamk_active_ctas_per_sm(
        q4k_mma_streamk_kernel<BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, IS_Q5K>,
        smem, device, done_mask, active_cache, &max_active);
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
                                 static_cast<uint32_t>(k >> 8);
    const uint32_t sk_q = total_iters / static_cast<uint32_t>(n_blocks);
    const uint32_t sk_r = total_iters % static_cast<uint32_t>(n_blocks);
    q4k_mma_streamk_kernel<BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, IS_Q5K>
        <<<static_cast<unsigned>(n_blocks), 256u, smem, stream>>>(
            w, x_qs, x_ds, dst, fixup_partials, sk_flags, 1u,
            rows, k, m, m_pad, ld, tiles_m, sk_q, sk_r);
    return cudaGetLastError();
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS, bool W_EVICT_FIRST = false,
          bool IS_Q5K = false>
inline cudaError_t q4k_streamk_slots(int nsm, int device, int *out_slots) {
    constexpr size_t smem = q4k_smem_bytes<BM, BN, IS_Q5K>();
    static std::atomic<uint64_t> done_mask{0ULL};
    static std::atomic<int> active_cache[64];
    int max_active = 0;
    cudaError_t err = streamk_active_ctas_per_sm(
        q4k_mma_streamk_kernel<BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, IS_Q5K>,
        smem, device, done_mask, active_cache, &max_active);
    if (err != cudaSuccess) {
        return err;
    }
    const int capped = (max_active < MIN_BLOCKS) ? max_active : MIN_BLOCKS;
    *out_slots = capped * nsm;
    return cudaSuccess;
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS, bool IS_Q5K = false>
inline cudaError_t q4k_small_m_streamk_slots(int nsm, int device, bool ef, int *out_slots) {
    return ef ? q4k_streamk_slots<BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, true, IS_Q5K>(
                    nsm, device, out_slots)
              : q4k_streamk_slots<BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, false, IS_Q5K>(
                    nsm, device, out_slots);
}

inline constexpr int q4k_small_m_streamk_min_m(bool is_q5k) {
    /* On SM86, Q5_K 64x16 DP already hits ~614 GB/s at m=16 (4096x12288), so Stream-K fixup
     * overhead regresses it slightly (+3.6%). Gate Q5_K small-M Stream-K to m >= 32. */
    return is_q5k ? 32 : 16;
}

inline cudaError_t q4k_required_fixup_bytes(int rows, int k, int m, int nsm, int device,
                                            bool is_q5k, size_t *out_bytes) {
    const int n_k256 = k >> 8;
    const int64_t nsm64 = static_cast<int64_t>(nsm);
    const bool ef = gemm_q_weight_evict_first_enabled();
    *out_bytes = 0u;
    if (m <= 8 && gemm_q_bn8_enabled()) {
        const int64_t ntiles = ceil_div_i64(rows, 128);
        const int sk = choose_split_k(ntiles, n_k256, nsm, 4);
        *out_bytes = (sk > 1) ? (static_cast<size_t>(sk) * static_cast<size_t>(m) *
                                 static_cast<size_t>(rows) * sizeof(float)) : 0u;
        return cudaSuccess;
    }
    if (m <= 16) {
        const int64_t ntiles = ceil_div_i64(rows, 64) * ceil_div_i64(m, 16);
        if (m >= q4k_small_m_streamk_min_m(is_q5k)) {
            int slots = 0;
            cudaError_t err = is_q5k
                ? q4k_small_m_streamk_slots<64, 16, 4, 2, 2, true>(nsm, device, ef, &slots)
                : q4k_small_m_streamk_slots<64, 16, 4, 2, 2, false>(nsm, device, ef, &slots);
            if (err != cudaSuccess) return err;
            if (should_use_small_m_streamk(ntiles, n_k256, slots)) {
                *out_bytes = align256(static_cast<size_t>(slots) * sizeof(uint32_t)) +
                             static_cast<size_t>(slots) * 64u * 16u * sizeof(float);
                return cudaSuccess;
            }
        }
        const int sk = choose_split_k(ntiles, n_k256, nsm, 4);
        *out_bytes = (sk > 1) ? (static_cast<size_t>(sk) * static_cast<size_t>(m) *
                                 static_cast<size_t>(rows) * sizeof(float)) : 0u;
        return cudaSuccess;
    } else if (m <= 32) {
        const int64_t ntiles = ceil_div_i64(rows, 64) * ceil_div_i64(m, 32);
        int slots = 0;
        cudaError_t err = is_q5k
            ? q4k_small_m_streamk_slots<64, 32, 4, 2, 2, true>(nsm, device, ef, &slots)
            : q4k_small_m_streamk_slots<64, 32, 4, 2, 2, false>(nsm, device, ef, &slots);
        if (err != cudaSuccess) return err;
        if (should_use_small_m_streamk(ntiles, n_k256, slots)) {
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
        cudaError_t err = is_q5k
            ? q4k_small_m_streamk_slots<64, 64, 2, 4, 2, true>(nsm, device, ef, &slots)
            : q4k_small_m_streamk_slots<64, 64, 2, 4, 2, false>(nsm, device, ef, &slots);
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
        const int64_t ntiles = ceil_div_i64(rows, 128) * ceil_div_i64(m, 128);
        const int64_t total_iters = ntiles * static_cast<int64_t>(n_k256);
        if (total_iters < 10LL * nsm64) {
            const int64_t ntiles64 = ceil_div_i64(rows, 64) * ceil_div_i64(m, 64);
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
        *out_bytes = align256(static_cast<size_t>(nsm) * sizeof(uint32_t)) +
                     static_cast<size_t>(nsm) * 128u * 128u * sizeof(float);
        return cudaSuccess;
    }
}

template <bool IS_Q5K = false>
inline cudaError_t launch_q4k_dense(const void *w, const int8_t *x_qs, const float *x_ds,
                                    float *dst, void *fixup, size_t fixup_bytes,
                                    int rows, int k, int m, int ld,
                                    int nsm, int device, cudaStream_t stream) {
    const uint8_t *wb = reinterpret_cast<const uint8_t *>(w);
    const int n_k256 = k >> 8;
    const int64_t nsm64 = static_cast<int64_t>(nsm);

    const bool ef = gemm_q_weight_evict_first_enabled();

    if (m <= 8 && gemm_q_bn8_enabled()) {
        constexpr int BM = 128, BN = 8;
        const int64_t ntiles = ceil_div_i64(rows, BM);
        const int sk = choose_split_k(ntiles, n_k256, nsm, 4);
        return ef
            ? launch_q4k_dp<BM, BN, 8, 1, 2, true, IS_Q5K>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, sk, device, stream)
            : launch_q4k_dp<BM, BN, 8, 1, 2, false, IS_Q5K>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, sk, device, stream);
    }
    if (m <= 16) {
        constexpr int BM = 64, BN = 16;
        const int64_t ntiles = ceil_div_i64(rows, BM) * ceil_div_i64(m, BN);
        if (m >= q4k_small_m_streamk_min_m(IS_Q5K)) {
            int slots = 0;
            cudaError_t err = q4k_small_m_streamk_slots<BM, BN, 4, 2, 2, IS_Q5K>(
                nsm, device, ef, &slots);
            if (err != cudaSuccess) return err;
            if (should_use_small_m_streamk(ntiles, n_k256, slots)) {
                return ef
                    ? launch_q4k_streamk<BM, BN, 4, 2, 2, true, IS_Q5K>(
                        wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, slots, device, stream)
                    : launch_q4k_streamk<BM, BN, 4, 2, 2, false, IS_Q5K>(
                        wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, slots, device, stream);
            }
        }
        const int sk = choose_split_k(ntiles, n_k256, nsm, 4);
        return ef
            ? launch_q4k_dp<BM, BN, 4, 2, 2, true, IS_Q5K>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, sk, device, stream)
            : launch_q4k_dp<BM, BN, 4, 2, 2, false, IS_Q5K>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, sk, device, stream);
    } else if (m <= 32) {
        constexpr int BM = 64, BN = 32;
        const int64_t ntiles = ceil_div_i64(rows, BM) * ceil_div_i64(m, BN);
        int slots = 0;
        cudaError_t err = q4k_small_m_streamk_slots<BM, BN, 4, 2, 2, IS_Q5K>(
            nsm, device, ef, &slots);
        if (err != cudaSuccess) return err;
        if (should_use_small_m_streamk(ntiles, n_k256, slots)) {
            return ef
                ? launch_q4k_streamk<BM, BN, 4, 2, 2, true, IS_Q5K>(
                    wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, slots, device, stream)
                : launch_q4k_streamk<BM, BN, 4, 2, 2, false, IS_Q5K>(
                    wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, slots, device, stream);
        }
        const int sk = choose_split_k(ntiles, n_k256, nsm, 4);
        return ef
            ? launch_q4k_dp<BM, BN, 4, 2, 2, true, IS_Q5K>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, sk, device, stream)
            : launch_q4k_dp<BM, BN, 4, 2, 2, false, IS_Q5K>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, sk, device, stream);
    } else if (m <= 64) {
        constexpr int BM = 64, BN = 64;
        const int64_t ntiles = ceil_div_i64(rows, BM) * ceil_div_i64(m, BN);
        int slots = 0;
        cudaError_t err = q4k_small_m_streamk_slots<BM, BN, 2, 4, 2, IS_Q5K>(
            nsm, device, ef, &slots);
        if (err != cudaSuccess) return err;
        if (should_use_small_m_streamk(ntiles, n_k256, slots)) {
            return ef
                ? launch_q4k_streamk<BM, BN, 2, 4, 2, true, IS_Q5K>(
                    wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, slots, device, stream)
                : launch_q4k_streamk<BM, BN, 2, 4, 2, false, IS_Q5K>(
                    wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, slots, device, stream);
        }
        const int sk = choose_split_k(ntiles, n_k256, nsm, 4);
        return ef
            ? launch_q4k_dp<BM, BN, 2, 4, 2, true, IS_Q5K>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, sk, device, stream)
            : launch_q4k_dp<BM, BN, 2, 4, 2, false, IS_Q5K>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, sk, device, stream);
    } else {
        constexpr int BM = 128, BN = 128;
        const int64_t tiles_m = ceil_div_i64(rows, BM);
        const int64_t tiles_n = ceil_div_i64(m, BN);
        const int64_t ntiles = tiles_m * tiles_n;
        const int64_t total_iters = ntiles * static_cast<int64_t>(n_k256);
        if (total_iters < 10LL * nsm64) {
            const int64_t ntiles64 = ceil_div_i64(rows, 64) * ceil_div_i64(m, 64);
            const int sk = choose_split_k(ntiles64, n_k256, nsm, 2);
            return launch_q4k_dp<64, 64, 2, 4, 2, false, IS_Q5K>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, sk, device, stream);
        } else {
            const int64_t waves = ceil_div_i64(ntiles, nsm64);
            const int64_t eff_pct = (100LL * ntiles) / (nsm64 * waves);
            const bool single_tile_ef = (tiles_n == 1) && ef;
            if (!streamk_candidate(eff_pct)) {
                return single_tile_ef
                    ? launch_q4k_dp<BM, BN, 4, 2, 1, true, IS_Q5K>(
                        wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, 1, device, stream)
                    : launch_q4k_dp<BM, BN, 4, 2, 1, false, IS_Q5K>(
                        wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, 1, device, stream);
            } else {
                return single_tile_ef
                    ? launch_q4k_streamk<BM, BN, 4, 2, 1, true, IS_Q5K>(
                        wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, nsm, device, stream)
                    : launch_q4k_streamk<BM, BN, 4, 2, 1, false, IS_Q5K>(
                        wb, x_qs, x_ds, dst, fixup, fixup_bytes, rows, k, m, ld, nsm, device, stream);
            }
        }
    }
}
#endif  // GEMM_Q_DEFINE_DENSE_HELPERS

#ifdef GEMM_Q_DEFINE_MMID_HELPERS
template <int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS, bool IS_Q5K = false>
__global__ void __launch_bounds__(256, MIN_BLOCKS)
q4k_mma_mmid_kernel(
        const uint8_t * __restrict__ w,
        const int8_t  * __restrict__ x_qs,
        const float   * __restrict__ x_ds,
        const int     * __restrict__ ids_dst,
        const int     * __restrict__ expert_bounds,
        float * __restrict__ dst,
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
    const int n_k256 = k >> 8;
    process_q4k_tile<BM, BN, WARPS_M, WARPS_N, false, true, false, IS_Q5K>(
        smem, w_expert, x_qs, x_ds, dst, nullptr, nullptr, 0u, nullptr, ids_dst, s_dst_col,
        rows, grp[2], total_cols, total_cols_pad, ld, n_k256,
        tm * BM, grp[1], 0, n_k256);
#else
    (void)w; (void)x_qs; (void)x_ds; (void)ids_dst; (void)expert_bounds;
    (void)dst; (void)expert_stride; (void)rows; (void)k; (void)n_experts;
    (void)total_cols; (void)total_cols_pad; (void)ld; (void)tiles_m;
#endif
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS, bool IS_Q5K = false>
inline cudaError_t launch_q4k_mmid_tile(
        const uint8_t *w, const int8_t *x_qs, const float *x_ds,
        const int *ids_dst, const int *expert_bounds, float *dst,
        size_t expert_stride, int rows, int k, int n_experts, int total_cols, int ld,
        int device, cudaStream_t stream) {
    constexpr size_t smem = q4k_smem_bytes<BM, BN, IS_Q5K>();
    static std::atomic<uint64_t> done_mask{0ULL};
    cudaError_t err = ensure_kernel_attrs(
        q4k_mma_mmid_kernel<BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, IS_Q5K>, smem, device, done_mask);
    if (err != cudaSuccess) {
        return err;
    }
    const int total_cols_pad = pad16(total_cols);
    const int64_t tiles_m = ceil_div_i64(rows, BM);
    const int64_t active_experts = (total_cols < n_experts) ? total_cols : n_experts;
    const int64_t max_col_tiles = ceil_div_i64(total_cols, BN) + active_experts;
    const int64_t total_blocks = tiles_m * max_col_tiles;
    q4k_mma_mmid_kernel<BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, IS_Q5K>
        <<<static_cast<unsigned>(total_blocks), 256u, smem, stream>>>(
            w, x_qs, x_ds, ids_dst, expert_bounds, dst, expert_stride,
            rows, k, n_experts, total_cols, total_cols_pad, ld, static_cast<int>(tiles_m));
    return cudaGetLastError();
}

template <bool IS_Q5K = false>
inline cudaError_t launch_q4k_mmid(
        const void *w, const int8_t *x_qs, const float *x_ds,
        const int *ids_dst, const int *expert_bounds, float *dst,
        size_t expert_stride, int rows, int k, int n_experts, int total_cols, int m, int ld,
        int device, cudaStream_t stream) {
    const uint8_t *wb = reinterpret_cast<const uint8_t *>(w);
    const int64_t tc = static_cast<int64_t>(total_cols);
    const int64_t ne = static_cast<int64_t>(n_experts);
    if (m <= 16 || tc <= 16LL * ne) {
        return launch_q4k_mmid_tile<64, 16, 4, 2, 2, IS_Q5K>(
            wb, x_qs, x_ds, ids_dst, expert_bounds, dst, expert_stride,
            rows, k, n_experts, total_cols, ld, device, stream);
    } else if (m <= 32 || tc <= 32LL * ne) {
        return launch_q4k_mmid_tile<64, 32, 4, 2, 2, IS_Q5K>(
            wb, x_qs, x_ds, ids_dst, expert_bounds, dst, expert_stride,
            rows, k, n_experts, total_cols, ld, device, stream);
    } else if (m <= 64 || tc <= 96LL * ne) {
        return launch_q4k_mmid_tile<64, 64, 2, 4, 2, IS_Q5K>(
            wb, x_qs, x_ds, ids_dst, expert_bounds, dst, expert_stride,
            rows, k, n_experts, total_cols, ld, device, stream);
    } else {
        return launch_q4k_mmid_tile<128, 128, 4, 2, 1, IS_Q5K>(
            wb, x_qs, x_ds, ids_dst, expert_bounds, dst, expert_stride,
            rows, k, n_experts, total_cols, ld, device, stream);
    }
}
#endif  // GEMM_Q_DEFINE_MMID_HELPERS

}  // namespace gemm_q_ampere
