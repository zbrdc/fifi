/*
 * In-house Ampere INT8 Tensor Core Prefill GEMM (dense and grouped mmid) for
 * GGUF codebook and 2-bit weight formats:
 *   - K=256 super-blocks: Q2_K (10, default-off), Q3_K (11), IQ2_XXS (16), IQ2_XS (17),
 *     IQ3_XXS (18), IQ1_S (19), IQ3_S (21), IQ2_S (22), IQ4_XS (23), IQ1_M (29)
 *   - K=128 grid blocks:  Q4_0 (2, 4x32B=72B), IQ4_NL (20, 4x32B=72B), Q2_0 (42, 2x64B=36B),
 *     MXFP4 (39, 4x32B=68B)
 *
 * Reuses the universal Q8_1 activation layout and shared sm_80+ primitives from
 * gemm_q_common.cuh and the exact window decoders from resident/gguf_decode.cuh:
 *   - Two-stage cp.async.cg.16 raw-to-SMEM loader (boundary-safe for any even block size)
 *   - All-256-thread CTA unpack directly to swizzled int8 + float scales (plus per-16
 *     float mins for kHasMin types such as Q2_K)
 *   - Exact x8 packed int8 transform for IQ1_S/IQ1_M (+/-0.125 shift -> int8 in [-9, 9])
 *   - Fast mma.m16n8k32.s8 for 32-element-scaled types (Q4_0, IQ4_NL, Q2_0, MXFP4, IQ4_XS,
 *     IQ3_XXS, IQ3_S, IQ2_XXS, IQ1_S) and mma.m16n8k16.s8 for 16-element-scaled types (Q2_K,
 *     Q3_K, IQ2_XS, IQ2_S, IQ1_M); kHasMin types compute per-16 activation qsum16 in-register
 *     via mma.m16n8k16.s8 with A = 0x01010101u (zero extra SMEM or x_ds ABI changes)
 *   - Lookup tables ride by-value kernel arguments (never __constant__; see
 *     native/constant_bank_guard.rs) and are staged into SMEM once per CTA
 *     after grouped empty-tile early exit.
 */
#pragma once

#include <atomic>
#include <type_traits>

#include "prefill/gemm_q_common.cuh"
#include "resident/env_switch.cuh"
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
    return std::is_same_v<T, gguf::Q4_0> || std::is_same_v<T, gguf::Iq4Nl> ||
           std::is_same_v<T, gguf::Q2_0> || std::is_same_v<T, gguf::Iq4Xs> ||
           std::is_same_v<T, gguf::Iq3Xxs> || std::is_same_v<T, gguf::Iq3S> ||
           std::is_same_v<T, gguf::Iq2Xxs> || std::is_same_v<T, gguf::Iq1S> ||
           std::is_same_v<T, gguf::Mxfp4>;
}

/* Native bytes loaded per row per step: 128 values for K=128 types, 256 values for K=256 types. */
template <class T>
__host__ __device__ constexpr int cb_step_bytes() {
    static_assert(!T::kHasMin || !cb_k32_scale<T>(), "kHasMin types require 16-element scaling");
    if constexpr (cb_is_k128<T>()) {
        static_assert(4 % T::kWinPerBlock == 0, "K=128 types must divide 4 windows evenly");
        constexpr int bytes = (4 / T::kWinPerBlock) * T::kBlockBytes;
        static_assert((bytes & 1) == 0, "GGUF K=128 step bytes must be even");
        static_assert(((bytes / 2) & 1) == 0, "GGUF K=64 half-step bytes must be even");
        static_assert(bytes >= 32, "bulk cp.async tail safety requires >= 32-byte steps");
        return bytes;
    } else {
        static_assert((T::kBlockBytes & 1) == 0, "GGUF block bytes must be even");
        static_assert(T::kWinPerBlock == 8, "K=256 types must hold 8 windows per block");
        static_assert(T::kBlockBytes >= 32, "bulk cp.async tail safety requires >= 32-byte blocks");
        return T::kBlockBytes;
    }
}

template <class T>
__host__ __device__ constexpr int cb_raw_chunks() {
    constexpr int step = cb_step_bytes<T>();
    // Callers guarantee 16-byte aligned w and expert_stride; K=64 tails allow 2-byte step mod 4.
    constexpr int align_step = cb_is_k128<T>() ? (step / 2) : step;
    constexpr int max_align = ((align_step & 3) == 0) ? 12 : 14;
    return (step + max_align + 15) / 16;
}

template <class T>
__host__ __device__ constexpr int cb_raw_stride() {
    return cb_raw_chunks<T>() * 16;
}

template <class T>
__host__ __device__ constexpr int cb_raw_bufs(int BN, int RAW_BUFS_OVR = 0) {
    if (RAW_BUFS_OVR > 0) {
        return RAW_BUFS_OVR;
    }
    return (cb_is_k128<T>() || BN <= 32) ? 2 : 1;
}

template <class T>
__host__ __device__ constexpr int cb_swsc_bytes(int BM) {
    return BM * (cb_k32_scale<T>() ? 16 : 32);
}

template <class T>
__host__ __device__ constexpr int cb_swmn_bytes(int BM) {
    return T::kHasMin ? (BM * 32) : 0;
}

template <class T, int BM, int BN, int X_BUFS = 2, int RAW_BUFS_OVR = 0>
__host__ __device__ constexpr size_t cb_smem_bytes() {
    static_assert(X_BUFS == 1 || X_BUFS == 2, "X_BUFS must be 1 or 2");
    constexpr int RAW_BUFS  = cb_raw_bufs<T>(BN, RAW_BUFS_OVR);
    constexpr int RAW_STAGE = BM * cb_raw_stride<T>();
    constexpr int W_BYTES   = RAW_BUFS * RAW_STAGE + BM * 128 +
                              cb_swsc_bytes<T>(BM) + cb_swmn_bytes<T>(BM);
    constexpr int X_BYTES   = X_BUFS * (BN * 128 + 4 * BN * static_cast<int>(sizeof(float)));
    constexpr int TAB_BYTES = T::kTabWords * 4;
    constexpr size_t main_b = static_cast<size_t>(W_BYTES + X_BYTES + TAB_BYTES);
    constexpr size_t epi_b  = static_cast<size_t>(BM) * static_cast<size_t>(BN) * sizeof(float);
    return (main_b > epi_b) ? main_b : epi_b;
}

/* Compact 2-CTA/SM grouped codebook tiles (<= 49,168 B dynamic + 384 B static on 128x64
 * [268 B padded to 128 B alignment; 256 B on 128x32] + 1,024 B CUDA reserved -> <= 50,576 B
 * allocated <= 51,200 B = 100 KiB / 2, fitting 2 co-resident CTAs per SM on sm_86/sm_89/sm_120
 * and sm_80/sm_87/sm_90):
 *   - K=128 types (Q4_0, IQ4_NL, Q2_0, MXFP4): 1 raw + 2 X buffers for both 128x64 and 128x32.
 *   - K=256 types with <= 4 KiB LUT (Q2_K [46,096 B dynamic -> 47,504 B / 47,376 B total],
 *     Q3_K, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS):
 *     1 raw + 1 X buffer for 128x64, 1 raw + 2 X buffers for 128x32.
 *     Note: mmid<Q2K, 128x64> schedules to the full 128-reg __launch_bounds__(256, 2) ceiling
 *     with 0 B stack/spills on sm_86/sm_89 (matching Q3_K and IQ2_XS 128x64); narrowing c0/c1
 *     and reloading wsc inside the mi loop did not reduce ptxas reg count below 128.
 *   - Large-LUT types (IQ2_S 8 KiB, IQ1_S/IQ1_M 16 KiB) stay on legacy tiles (1 CTA/SM otherwise). */
template <class T>
__host__ __device__ constexpr int cb_compact_x_bufs_64() {
    return cb_is_k128<T>() ? 2 : 1;
}

template <class T>
__host__ __device__ constexpr bool cb_compact_fits_2cta() {
    constexpr size_t kMaxCompactDynSmem = 49168u;
    return cb_smem_bytes<T, 128, 64, cb_compact_x_bufs_64<T>(), 1>() <= kMaxCompactDynSmem &&
           cb_smem_bytes<T, 128, 32, 2, 1>() <= kMaxCompactDynSmem;
}

/* At large tokens/expert (tc > 96 * ne, m > 64), 128x64 (2 CTAs/SM) beats 128x128 on
 * IQ4_NL/Q2_0/IQ3_XXS/IQ2_XXS; IQ3_S/IQ2_XS/IQ4_XS keep legacy 128x128 to avoid regressions. */
template <class T>
__host__ __device__ constexpr bool cb_compact_wins_large_tc() {
    return std::is_same_v<T, gguf::Iq4Nl> || std::is_same_v<T, gguf::Q2_0> ||
           std::is_same_v<T, gguf::Iq3Xxs> || std::is_same_v<T, gguf::Iq2Xxs>;
}

static_assert(cb_compact_fits_2cta<gguf::Q4_0>() && cb_compact_fits_2cta<gguf::Iq4Nl>() &&
              cb_compact_fits_2cta<gguf::Q2_0>() && cb_compact_fits_2cta<gguf::Q2K>() &&
              cb_compact_fits_2cta<gguf::Q3K>() &&
              cb_compact_fits_2cta<gguf::Iq4Xs>() && cb_compact_fits_2cta<gguf::Iq3Xxs>() &&
              cb_compact_fits_2cta<gguf::Iq3S>() && cb_compact_fits_2cta<gguf::Iq2Xxs>() &&
              cb_compact_fits_2cta<gguf::Iq2Xs>() && cb_compact_fits_2cta<gguf::Mxfp4>(),
              "compact 128x64/128x32 tiles must fit 2 CTAs/SM for <= 4 KiB LUT codebook types");
static_assert(!cb_compact_fits_2cta<gguf::Iq2S>() && !cb_compact_fits_2cta<gguf::Iq1S>() &&
              !cb_compact_fits_2cta<gguf::Iq1M>(),
              "large-LUT codebook types (>= 8 KiB) must stay on legacy tiles");

/* Effective grouped codebook MMID tile selector code (shared by launch_codebook_mmid and
 * the test dispatch query inference_cuda_gemm_q_codebook_mmid_tile). */
enum CbMmidTileCode : int {
    kCbTileInvalid = 0,
    kCbTile64x16 = 1,
    kCbTile64x32 = 2,
    kCbTile64x64 = 3,
    kCbTile128x128 = 4,
    kCbTile128x32Compact = 5,
    kCbTile128x64Compact = 6,
};

/* Capability-aware tri-state policy for compact 2-CTA/SM grouped codebook tiles:
 *   cc_major < 8 -> always false (explicit opt-in never bypasses architecture compatibility)
 *   "0"/"false"/"off" -> explicit rollback to legacy 64x16/64x32/64x64/128x128 tiles everywhere
 *   "1"/"true"/"on"   -> explicit opt-in on any Ampere+ card (sm_80+)
 *   unset             -> automatically enabled on qualified sm_86 hardware; other sm_80+ cards
 *                        keep legacy tiles until live serving performance is qualified.
 *   other set value   -> fails closed (false).
 * Read once per process per device. Bitwise identical to legacy tiles. */
constexpr bool gemm_q_codebook_compact_selected(const char *value, int cc_major, int cc_minor) {
    return fifi_cuda_env::tri_state_sm86_default_selected(value, cc_major, cc_minor);
}

static_assert(gemm_q_codebook_compact_selected(nullptr, 8, 6),
              "compact codebook default on qualified sm_86");
static_assert(!gemm_q_codebook_compact_selected("", 8, 6),
              "compact codebook empty string fails closed");
static_assert(!gemm_q_codebook_compact_selected("bogus", 8, 6),
              "compact codebook unknown string fails closed");
static_assert(!gemm_q_codebook_compact_selected("0", 8, 6),
              "compact codebook explicit rollback on sm_86");
static_assert(gemm_q_codebook_compact_selected("1", 8, 6),
              "compact codebook explicit opt-in on sm_86");
static_assert(!gemm_q_codebook_compact_selected(nullptr, 8, 9),
              "compact codebook stays opt-in on sm_89 until live serving qualification");
static_assert(gemm_q_codebook_compact_selected("1", 8, 9),
              "compact codebook explicit opt-in on sm_89");
static_assert(!gemm_q_codebook_compact_selected("0", 8, 9),
              "compact codebook explicit rollback on sm_89");
static_assert(!gemm_q_codebook_compact_selected(nullptr, 8, 0),
              "compact codebook stays opt-in on sm_80");
static_assert(gemm_q_codebook_compact_selected("1", 8, 0),
              "compact codebook explicit opt-in on sm_80");
static_assert(!gemm_q_codebook_compact_selected(nullptr, 9, 0),
              "compact codebook stays opt-in on sm_90");
static_assert(!gemm_q_codebook_compact_selected(nullptr, 7, 5),
              "compact codebook stays off on sm_75");
static_assert(!gemm_q_codebook_compact_selected("1", 7, 5),
              "compact codebook explicit =1 never bypasses sm_80+ requirement");

inline bool gemm_q_codebook_compact_enabled(int device) {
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
    const bool enabled = gemm_q_codebook_compact_selected(
        std::getenv("FIFI_CUDA_GEMM_Q_CODEBOOK_COMPACT"), major, minor);
    if (trackable) {
        cached[device].store(enabled ? 2 : 1, std::memory_order_release);
    }
    return enabled;
}

template <class T>
constexpr CbMmidTileCode cb_select_mmid_tile(
        int rows, int n_experts, int total_cols, int m, bool compact_enabled) {
    const int64_t tc = static_cast<int64_t>(total_cols);
    const int64_t ne = static_cast<int64_t>(n_experts);
    if constexpr (cb_compact_fits_2cta<T>()) {
        if (rows >= 128 && compact_enabled) {
            if (m <= 16 || tc <= 8LL * ne) {
                return kCbTile64x16;
            } else if (m <= 32 || tc <= 24LL * ne) {
                return kCbTile128x32Compact;
            } else if (m <= 64 || tc <= 96LL * ne || cb_compact_wins_large_tc<T>()) {
                return kCbTile128x64Compact;
            } else {
                return kCbTile128x128;
            }
        }
    }
    if (m <= 16 || tc <= 16LL * ne) {
        return kCbTile64x16;
    } else if (m <= 32 || tc <= 32LL * ne) {
        return kCbTile64x32;
    } else if (m <= 64 || tc <= 96LL * ne) {
        return kCbTile64x64;
    } else {
        return kCbTile128x128;
    }
}

__device__ __forceinline__ int cb_swiz_word_idx(int row, int widx) {
    return (((widx >> 2) ^ (row & 7)) << 2) | (widx & 3);
}

/* Two-stage cp.async.cg.16 raw weight loader (boundary-safe for any even step size >= 32B). */
template <class T, int BM, bool NO_UNROLL = false, bool W_EVICT_FIRST = false>
__device__ __forceinline__ void issue_w_cb_raw(
        uint8_t *s_raw,
        const uint8_t * __restrict__ w,
        int step_idx, int tile_m, int rows, int n_steps_total,
        size_t row_bytes, bool has_tail64, int tx) {
    constexpr int STEP_BYTES   = cb_step_bytes<T>();
    constexpr int CHUNKS       = cb_raw_chunks<T>();
    constexpr int STRIDE       = cb_raw_stride<T>();
    constexpr int CHUNKS_TOTAL = BM * CHUNKS;
    constexpr int STEPS        = (CHUNKS_TOTAL + 255) / 256;
    constexpr int DR           = 256 / CHUNKS;
    constexpr int DC           = 256 % CHUNKS;

    const size_t k_off     = static_cast<size_t>(step_idx) * static_cast<size_t>(STEP_BYTES);
    const bool is_tail64   = cb_is_k128<T>() && has_tail64 && (step_idx + 1 == n_steps_total);
    const uint32_t valid_step = is_tail64
        ? static_cast<uint32_t>(STEP_BYTES / 2)
        : static_cast<uint32_t>(STEP_BYTES);
    const bool k_tail_safe = (cb_is_k128<T>() && has_tail64)
        ? (step_idx + 2 < n_steps_total)
        : (step_idx + 1 < n_steps_total);
    const int max_row      = rows - 1;
    const bool safe_bulk   = !is_tail64 && ((tile_m + BM < rows) || k_tail_safe);

    int r = tx / CHUNKS;
    int c = tx - r * CHUNKS;

    if (safe_bulk) {
        auto load_step = [&](int s) {
            if constexpr (NO_UNROLL) {
                asm volatile("" : "+r"(r), "+r"(c));
            }
            if (CHUNKS_TOTAL % 256 == 0 || s * 256 + tx < CHUNKS_TOTAL) {
                const int grow = min(tile_m + r, max_row);
                const uint8_t *bptr = w + static_cast<size_t>(grow) * row_bytes + k_off;
                const uint32_t align_off = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(bptr) & 15u);
                if constexpr (W_EVICT_FIRST) {
                    cp_async_cg_16_evict_first(s_raw + r * STRIDE + c * 16,
                                               (bptr - align_off) + c * 16, true,
                                               l2_policy_evict_first());
                } else {
                    cp_async_cg_16(s_raw + r * STRIDE + c * 16, (bptr - align_off) + c * 16, true);
                }
            }
            r += DR;
            c += DC;
            if (c >= CHUNKS) { c -= CHUNKS; r += 1; }
        };
        if constexpr (NO_UNROLL) {
            #pragma unroll 1
            for (int s = 0; s < STEPS; ++s) {
                load_step(s);
            }
        } else {
            #pragma unroll
            for (int s = 0; s < STEPS; ++s) {
                load_step(s);
            }
        }
    } else {
        const size_t rem_row = row_bytes - k_off;
        const uint32_t tail_bytes = is_tail64
            ? valid_step
            : static_cast<uint32_t>(rem_row < static_cast<size_t>(CHUNKS * 16)
                                        ? rem_row
                                        : static_cast<size_t>(CHUNKS * 16));
        #pragma unroll 1
        for (int s = 0; s < STEPS; ++s) {
            if (CHUNKS_TOTAL % 256 == 0 || s * 256 + tx < CHUNKS_TOTAL) {
                const int grow = min(tile_m + r, max_row);
                const uint8_t *bptr = w + static_cast<size_t>(grow) * row_bytes + k_off;
                const uint32_t align_off = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(bptr) & 15u);
                const uint8_t *src = (bptr - align_off) + c * 16;
                uint8_t *dst = s_raw + r * STRIDE + c * 16;
                const uint32_t valid_bytes = align_off + tail_bytes;
                if ((!is_tail64 && grow < max_row) ||
                    (static_cast<uint32_t>(c + 1) * 16u) <= valid_bytes) {
                    if constexpr (W_EVICT_FIRST) {
                        cp_async_cg_16_evict_first(dst, src, true, l2_policy_evict_first());
                    } else {
                        cp_async_cg_16(dst, src, true);
                    }
                } else if (static_cast<uint32_t>(c) * 16u < valid_bytes) {
                    const int n_u16 = static_cast<int>((valid_bytes - static_cast<uint32_t>(c) * 16u) >> 1);
                    const uint16_t *s16 = reinterpret_cast<const uint16_t *>(src);
                    uint16_t *d16 = reinterpret_cast<uint16_t *>(dst);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        /* Zero-pad the partial tail chunk so Mxfp4::load_interior's 5th word stays initialized. */
                        d16[i] = (i < n_u16) ? s16[i] : static_cast<uint16_t>(0);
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
template <class T, int BM, bool NO_UNROLL = false>
__device__ __forceinline__ void unpack_w_cb_half(
        uint32_t *s_wq_u32,
        float *s_wsc,
        float *s_wmn,
        const uint8_t *s_raw,
        const uint32_t *stab,
        uint32_t w_align,
        int step_idx, int half, int tile_m, int rows, int n_steps_total,
        uint32_t row_mod, bool has_tail64, int tx) {
    constexpr int STEP_BYTES = cb_step_bytes<T>();
    constexpr int STRIDE     = cb_raw_stride<T>();
    constexpr int STEPS      = BM / 64;
    constexpr uint32_t MOD   = static_cast<uint32_t>(STEP_BYTES & 15);
    int r_in                 = tx >> 2;
    const int wi             = tx & 3;
    const int max_row        = rows - 1;
    const uint32_t si_u      = static_cast<uint32_t>(step_idx) & 15u;
    const bool is_tail64     = cb_is_k128<T>() && has_tail64 && (step_idx + 1 == n_steps_total);

    auto unpack_step = [&](int s) {
        if constexpr (NO_UNROLL) {
            asm volatile("" : "+r"(r_in));
        }
        const int r = s * 64 + r_in;
        if (cb_is_k128<T>() && is_tail64 && wi >= 2) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_wq_u32[r * 32 + cb_swiz_word_idx(r, wi * 8 + j)] = 0u;
            }
            if constexpr (cb_k32_scale<T>()) {
                s_wsc[r * 4 + wi] = 0.0f;
            } else {
                s_wsc[r * 8 + wi * 2 + 0] = 0.0f;
                s_wsc[r * 8 + wi * 2 + 1] = 0.0f;
                if constexpr (T::kHasMin) {
                    s_wmn[r * 8 + wi * 2 + 0] = 0.0f;
                    s_wmn[r * 8 + wi * 2 + 1] = 0.0f;
                }
            }
            return;
        }
        const int grow = min(tile_m + r, max_row);
        const uint32_t align_off = (w_align + (static_cast<uint32_t>(grow) & 15u) * row_mod + si_u * MOD) & 15u;
        const uint8_t *sr = s_raw + r * STRIDE + align_off;

        gguf::Win wn;
        if constexpr (std::is_same_v<T, gguf::Mxfp4>) {
            /* s_raw stride is 96 B (16 B-aligned rows, step=68 B, max_align=14):
             * wi <= 3 => ((14 + 51) & ~3) + 20 = 84 <= 96 B, strictly inside row SMEM. */
            const auto raw = gguf::Mxfp4::load_interior(sr + wi * gguf::Mxfp4::kBlockBytes);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                wn.w[i]     = static_cast<int>(e2m1_nibbles_to_s8x4(raw.q[i] & 0x0F0F0F0Fu));
                wn.w[4 + i] = static_cast<int>(e2m1_nibbles_to_s8x4((raw.q[i] >> 4) & 0x0F0F0F0Fu));
            }
            wn.s0 = raw.d;
            wn.s1 = raw.d;
        } else if constexpr (cb_is_k128<T>()) {
            const uint8_t *blk = sr + (wi / T::kWinPerBlock) * T::kBlockBytes;
            T::decode(T::load(blk, wi % T::kWinPerBlock), stab, wn);
        } else {
            T::decode(T::load(sr, half * 4 + wi), stab, wn);
        }

        if constexpr (T::kHasAdd) {
            gguf::fold_add_shift(wn);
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
            if constexpr (T::kHasMin) {
                s_wmn[r * 8 + wi * 2 + 0] = wn.m0;
                s_wmn[r * 8 + wi * 2 + 1] = wn.m1;
            }
        }
    };
    if constexpr (NO_UNROLL) {
        #pragma unroll 1
        for (int s = 0; s < STEPS; ++s) {
            unpack_step(s);
        }
    } else {
        #pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            unpack_step(s);
        }
    }
}

template <class T, int BM, int BN, int WARPS_M, int WARPS_N, bool GROUPED,
          int X_BUFS = 2, int RAW_BUFS_OVR = 0, bool W_EVICT_FIRST = false>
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
        int n_steps_total, size_t row_bytes, bool has_tail64,
        int tile_m, int tile_n,
        int step_start, int step_end) {
    static_assert(X_BUFS == 1 || X_BUFS == 2, "X_BUFS must be 1 or 2");
    constexpr int WM        = BM / WARPS_M;
    constexpr int WN        = BN / WARPS_N;
    constexpr int M_TILES   = WM / 16;
    constexpr int N_TILES   = WN / 8;
    constexpr bool COMPACT_TILE = (BM == 128 && BN <= 64);
    constexpr bool COMPACT_64   = (GROUPED && (BM == 128) && (BN == 64)) ||
                                  (T::kHasMin && (BM == 64) && (BN == 64));
    constexpr int K32_N_GRP = COMPACT_TILE ? 1 : ((N_TILES >= 8) ? 4 : N_TILES);
    constexpr int K16_N_GRP = COMPACT_64
        ? 1
        : (COMPACT_TILE ? ((N_TILES >= 2) ? 2 : 1) : ((N_TILES >= 8) ? 2 : N_TILES));
    static_assert(N_TILES % K32_N_GRP == 0 && N_TILES % K16_N_GRP == 0,
                  "MMA N-group size must divide N_TILES evenly");

    constexpr int RAW_BUFS    = cb_raw_bufs<T>(BN, RAW_BUFS_OVR);
    static_assert(RAW_BUFS == 1 || RAW_BUFS == 2, "RAW_BUFS must be 1 or 2");
    constexpr int RAW_STAGE   = BM * cb_raw_stride<T>();
    constexpr int UNPACK_BASE = RAW_BUFS * RAW_STAGE;
    constexpr int XQ_STAGE    = BN * 128;
    constexpr int XD_STAGE    = 4 * BN * static_cast<int>(sizeof(float));
    constexpr int XQ_BASE     = UNPACK_BASE + BM * 128 + cb_swsc_bytes<T>(BM) + cb_swmn_bytes<T>(BM);
    constexpr int XD_BASE     = XQ_BASE + X_BUFS * XQ_STAGE;
    constexpr int TAB_BASE    = XD_BASE + X_BUFS * XD_STAGE;

    auto sraw_ptr = [&](int b) -> uint8_t * { return smem + (RAW_BUFS == 2 ? b * RAW_STAGE : 0); };
    uint8_t *swq  = smem + UNPACK_BASE;
    float   *swsc = reinterpret_cast<float *>(smem + UNPACK_BASE + BM * 128);
    float   *swmn = T::kHasMin
        ? reinterpret_cast<float *>(smem + UNPACK_BASE + BM * 128 + cb_swsc_bytes<T>(BM))
        : nullptr;
    auto sxq_ptr  = [&](int b) -> uint8_t * { return smem + XQ_BASE + (X_BUFS == 2 ? b * XQ_STAGE : 0); };
    auto sxd_ptr  = [&](int b) -> float *   { return reinterpret_cast<float *>(smem + XD_BASE + (X_BUFS == 2 ? b * XD_STAGE : 0)); };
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

    auto run_half = [&](const uint8_t *wq, const float *wsc, const float *wmn,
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
                        int qs0_0 = 0, qs0_1 = 0, qs1_0 = 0, qs1_1 = 0;
                        if constexpr (T::kHasMin) {
                            /* All-1s A computes exact per-16 activation int8 sums qsum16 in-register
                             * without changing the universal per-32 x_ds ABI or staging s_xs16. */
                            int dummy2, dummy3;
                            mma_m16n8k16_s8(qs0_0, qs0_1, dummy2, dummy3,
                                            0x01010101u, 0x01010101u, b0[k]);
                            mma_m16n8k16_s8(qs1_0, qs1_1, dummy2, dummy3,
                                            0x01010101u, 0x01010101u, b1[k]);
                        }
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            mma_m16n8k16_s8(c0[mi][0], c0[mi][1], c0[mi][2], c0[mi][3],
                                            a_frag[mi][0], a_frag[mi][1], b0[k]);
                            mma_m16n8k16_s8(c1[mi][0], c1[mi][1], c1[mi][2], c1[mi][3],
                                            a_frag[mi][2], a_frag[mi][3], b1[k]);
                        }
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            float v0 = fmaf(static_cast<float>(c0[mi][0]), s0[mi].x,
                                            static_cast<float>(c1[mi][0]) * s0[mi].y);
                            float v1 = fmaf(static_cast<float>(c0[mi][1]), s0[mi].x,
                                            static_cast<float>(c1[mi][1]) * s0[mi].y);
                            float v2 = fmaf(static_cast<float>(c0[mi][2]), s1[mi].x,
                                            static_cast<float>(c1[mi][2]) * s1[mi].y);
                            float v3 = fmaf(static_cast<float>(c0[mi][3]), s1[mi].x,
                                            static_cast<float>(c1[mi][3]) * s1[mi].y);
                            if constexpr (T::kHasMin) {
                                /* Load per-16 mins inside the mi loop to avoid holding m0/m1 live
                                 * across ldmatrix/MMA and keep 128-reg mb=2 kernels spill-free. */
                                const int r0 = warp_m + mi * 16 + group_id;
                                const float2 m0 = *reinterpret_cast<const float2 *>(wmn + r0 * 8 + g * 2);
                                const float2 m1 = *reinterpret_cast<const float2 *>(wmn + (r0 + 8) * 8 + g * 2);
                                v0 -= fmaf(static_cast<float>(qs0_0), m0.x,
                                           static_cast<float>(qs1_0) * m0.y);
                                v1 -= fmaf(static_cast<float>(qs0_1), m0.x,
                                           static_cast<float>(qs1_1) * m0.y);
                                v2 -= fmaf(static_cast<float>(qs0_0), m1.x,
                                           static_cast<float>(qs1_0) * m1.y);
                                v3 -= fmaf(static_cast<float>(qs0_1), m1.x,
                                           static_cast<float>(qs1_1) * m1.y);
                            }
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
    const uint32_t row_mod = static_cast<uint32_t>(row_bytes & 15u);
    /* Active-column half-tile skip for grouped MoE CTAs whose tail holds <= BN/2 columns:
     * skips loading dead X columns [BN/2, BN) and skips upper warps (warp_n >= BN/2) with
     * zero intra-warp or barrier divergence (acc starts zeroed, s_dst_col masks >= col_end). */
    constexpr bool USE_HALF_N = GROUPED && (WARPS_N == 2) && (BN >= 32);
    const bool small_n = USE_HALF_N && (col_end - tile_n <= BN / 2);

    auto issue_x_cb = [&](uint8_t *dst_xq, float *dst_xd, int k128) {
        if constexpr (USE_HALF_N) {
            if (small_n) {
                issue_x_k128<BN, false, GROUPED, BN / 2, COMPACT_64>(
                    dst_xq, dst_xd, nullptr, x_qs, x_ds,
                    k128, tile_n, col_end, x_cols, x_cols_pad, tx);
                return;
            }
        }
        issue_x_k128<BN, false, GROUPED, BN, COMPACT_64>(
            dst_xq, dst_xd, nullptr, x_qs, x_ds,
            k128, tile_n, col_end, x_cols, x_cols_pad, tx);
    };

    auto run_half_active = [&](const uint8_t *wq, const float *wsc, const float *wmn,
                               const uint8_t *xq, const float *xd) {
        if constexpr (USE_HALF_N) {
            if (small_n && warp_n >= BN / 2) {
                return;
            }
        }
        run_half(wq, wsc, wmn, xq, xd);
    };

    if constexpr (X_BUFS == 1) {
        static_assert(RAW_BUFS == 1, "single-buffered X path requires RAW_BUFS == 1");
        const int kh_start = cb_is_k128<T>() ? step_start : (step_start * 2);
        const int kh_end   = cb_is_k128<T>() ? step_end   : (step_end * 2);
        issue_w_cb_raw<T, BM, COMPACT_64, W_EVICT_FIRST>(sraw_ptr(0), w, step_start, tile_m, rows, n_steps_total, row_bytes, has_tail64, tx);
        issue_x_cb(sxq_ptr(0), sxd_ptr(0), kh_start);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
        unpack_w_cb_half<T, BM, COMPACT_64>(reinterpret_cast<uint32_t *>(swq), swsc, swmn, sraw_ptr(0),
                                            stab, w_align, step_start, 0, tile_m, rows, n_steps_total, row_mod, has_tail64, tx);
        __syncthreads();

        #pragma unroll 1
        for (int kh = kh_start; kh < kh_end; ++kh) {
            const int kh_n = kh + 1;
            const bool has_next = kh_n < kh_end;
            const bool need_raw = cb_is_k128<T>() || ((kh_n & 1) == 0);
            if (has_next && need_raw) {
                const int w_step = cb_is_k128<T>() ? kh_n : (kh_n >> 1);
                issue_w_cb_raw<T, BM, COMPACT_64, W_EVICT_FIRST>(sraw_ptr(0), w, w_step, tile_m, rows, n_steps_total, row_bytes, has_tail64, tx);
                cp_async_commit();
            }
            run_half_active(swq, swsc, swmn, sxq_ptr(0), sxd_ptr(0));
            if (has_next) {
                __syncthreads();
                issue_x_cb(sxq_ptr(0), sxd_ptr(0), kh_n);
                cp_async_commit();
                if (need_raw) {
                    /* Wait for earlier raw-weight group while X async copy stays in flight. */
                    cp_async_wait<1>();
                    __syncthreads();
                }
                const int w_step = cb_is_k128<T>() ? kh_n : (kh_n >> 1);
                const int w_half = cb_is_k128<T>() ? 0 : (kh_n & 1);
                unpack_w_cb_half<T, BM, COMPACT_64>(reinterpret_cast<uint32_t *>(swq), swsc, swmn, sraw_ptr(0),
                                                    stab, w_align, w_step, w_half, tile_m, rows,
                                                    n_steps_total, row_mod, has_tail64, tx);
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    } else if constexpr (cb_is_k128<T>() && RAW_BUFS == 2) {
        issue_w_cb_raw<T, BM, COMPACT_64, W_EVICT_FIRST>(sraw_ptr(0), w, step_start, tile_m, rows, n_steps_total, row_bytes, has_tail64, tx);
        issue_x_cb(sxq_ptr(0), sxd_ptr(0), step_start);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
        unpack_w_cb_half<T, BM, COMPACT_64>(reinterpret_cast<uint32_t *>(swq), swsc, swmn, sraw_ptr(0),
                                            stab, w_align, step_start, 0, tile_m, rows, n_steps_total, row_mod, has_tail64, tx);
        __syncthreads();

        #pragma unroll 1
        for (int kh = step_start; kh < step_end; ++kh) {
            const int cur = (kh - step_start) & 1;
            const int nxt = cur ^ 1;
            const int kh_n = kh + 1;
            const bool has_next = kh_n < step_end;
            if (has_next) {
                issue_w_cb_raw<T, BM, COMPACT_64, W_EVICT_FIRST>(sraw_ptr(nxt), w, kh_n, tile_m, rows, n_steps_total, row_bytes, has_tail64, tx);
                issue_x_cb(sxq_ptr(nxt), sxd_ptr(nxt), kh_n);
                cp_async_commit();
            }
            run_half_active(swq, swsc, swmn, sxq_ptr(cur), sxd_ptr(cur));
            if (has_next) {
                cp_async_wait<0>();
                __syncthreads();
                unpack_w_cb_half<T, BM, COMPACT_64>(reinterpret_cast<uint32_t *>(swq), swsc, swmn, sraw_ptr(nxt),
                                                    stab, w_align, kh_n, 0, tile_m, rows, n_steps_total, row_mod, has_tail64, tx);
                __syncthreads();
            }
        }
    } else if constexpr (!cb_is_k128<T>() && BN <= 32 && RAW_BUFS == 2) {
        issue_w_cb_raw<T, BM, COMPACT_64, W_EVICT_FIRST>(sraw_ptr(0), w, step_start, tile_m, rows, n_steps_total, row_bytes, has_tail64, tx);
        issue_x_cb(sxq_ptr(0), sxd_ptr(0), step_start * 2);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        #pragma unroll 1
        for (int kb = step_start; kb < step_end; ++kb) {
            const int w_cur = (kb - step_start) & 1;
            const int w_nxt = w_cur ^ 1;
            const bool has_next = (kb + 1) < step_end;

            issue_x_cb(sxq_ptr(1), sxd_ptr(1), kb * 2 + 1);
            cp_async_commit();
            if (has_next) {
                issue_w_cb_raw<T, BM, COMPACT_64, W_EVICT_FIRST>(sraw_ptr(w_nxt), w, kb + 1, tile_m, rows, n_steps_total, row_bytes, has_tail64, tx);
                cp_async_commit();
            }

            unpack_w_cb_half<T, BM, COMPACT_64>(reinterpret_cast<uint32_t *>(swq), swsc, swmn, sraw_ptr(w_cur),
                                                stab, w_align, kb, 0, tile_m, rows, n_steps_total, row_mod, has_tail64, tx);
            __syncthreads();
            run_half_active(swq, swsc, swmn, sxq_ptr(0), sxd_ptr(0));

            if (has_next) cp_async_wait<1>(); else cp_async_wait<0>();
            __syncthreads();

            if (has_next) {
                issue_x_cb(sxq_ptr(0), sxd_ptr(0), (kb + 1) * 2);
                cp_async_commit();
            }

            unpack_w_cb_half<T, BM, COMPACT_64>(reinterpret_cast<uint32_t *>(swq), swsc, swmn, sraw_ptr(w_cur),
                                                stab, w_align, kb, 1, tile_m, rows, n_steps_total, row_mod, has_tail64, tx);
            __syncthreads();
            run_half_active(swq, swsc, swmn, sxq_ptr(1), sxd_ptr(1));

            if (has_next) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    } else {
        const int kh_start = cb_is_k128<T>() ? step_start : (step_start * 2);
        const int kh_end   = cb_is_k128<T>() ? step_end   : (step_end * 2);
        issue_w_cb_raw<T, BM, COMPACT_64, W_EVICT_FIRST>(sraw_ptr(0), w, step_start, tile_m, rows, n_steps_total, row_bytes, has_tail64, tx);
        issue_x_cb(sxq_ptr(0), sxd_ptr(0), kh_start);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
        unpack_w_cb_half<T, BM, COMPACT_64>(reinterpret_cast<uint32_t *>(swq), swsc, swmn, sraw_ptr(0),
                                            stab, w_align, step_start, 0, tile_m, rows, n_steps_total, row_mod, has_tail64, tx);
        __syncthreads();

        #pragma unroll 1
        for (int kh = kh_start; kh < kh_end; ++kh) {
            const int cur = (kh - kh_start) & 1;
            const int nxt = cur ^ 1;
            const int kh_n = kh + 1;
            const bool has_next = kh_n < kh_end;
            if (has_next) {
                if (cb_is_k128<T>() || (kh_n & 1) == 0) {
                    const int w_step = cb_is_k128<T>() ? kh_n : (kh_n >> 1);
                    issue_w_cb_raw<T, BM, COMPACT_64, W_EVICT_FIRST>(sraw_ptr(0), w, w_step, tile_m, rows, n_steps_total, row_bytes, has_tail64, tx);
                }
                issue_x_cb(sxq_ptr(nxt), sxd_ptr(nxt), kh_n);
                cp_async_commit();
            }
            run_half_active(swq, swsc, swmn, sxq_ptr(cur), sxd_ptr(cur));
            if (has_next) {
                cp_async_wait<0>();
                __syncthreads();
                const int w_step = cb_is_k128<T>() ? kh_n : (kh_n >> 1);
                const int w_half = cb_is_k128<T>() ? 0 : (kh_n & 1);
                unpack_w_cb_half<T, BM, COMPACT_64>(reinterpret_cast<uint32_t *>(swq), swsc, swmn, sraw_ptr(0),
                                                    stab, w_align, w_step, w_half, tile_m, rows,
                                                    n_steps_total, row_mod, has_tail64, tx);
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
template <class T, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS,
          bool W_EVICT_FIRST = false, int RAW_BUFS_OVR = 0>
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
    const int n_steps = cb_is_k128<T>() ? ((k + 64) >> 7) : (k >> 8);
    const bool has_tail64 = cb_is_k128<T>() && ((k & 64) != 0);
    const size_t row_bytes = cb_is_k128<T>()
        ? (static_cast<size_t>(k >> 6) * static_cast<size_t>(cb_step_bytes<T>() / 2))
        : (static_cast<size_t>(n_steps) * static_cast<size_t>(cb_step_bytes<T>()));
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
    process_codebook_tile<T, BM, BN, WARPS_M, WARPS_N, false, 2, RAW_BUFS_OVR, W_EVICT_FIRST>(
        smem, w, x_qs, x_ds, out_base, nullptr, nullptr, tab,
        rows, m, m, m_pad, out_ld, n_steps, row_bytes, has_tail64,
        tm * BM, tn * BN, s_start, s_end);
#else
    (void)w; (void)x_qs; (void)x_ds; (void)dst; (void)tab;
    (void)rows; (void)k; (void)m; (void)m_pad; (void)ld; (void)split_k;
#endif
}

template <class T, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS,
          bool W_EVICT_FIRST = false, int RAW_BUFS_OVR = 0>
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
    constexpr size_t smem = cb_smem_bytes<T, BM, BN, 2, RAW_BUFS_OVR>();
    static std::atomic<uint64_t> done_mask{0ULL};
    cudaError_t err = ensure_kernel_attrs(
        gemm_q_codebook_dp_kernel<T, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST,
                                  RAW_BUFS_OVR>,
        smem, device, done_mask);
    if (err != cudaSuccess) {
        return err;
    }
    const int m_pad = pad16(m);
    const dim3 grid(static_cast<unsigned>(ceil_div_i64(rows, BM)),
                    static_cast<unsigned>(ceil_div_i64(m, BN)),
                    static_cast<unsigned>(split_k));
    float *target = (split_k == 1) ? dst : reinterpret_cast<float *>(scratch);
    gemm_q_codebook_dp_kernel<T, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, W_EVICT_FIRST, RAW_BUFS_OVR>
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
    const int n_steps = is_k128 ? ((k + 64) >> 7) : (k >> 8);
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

template <class T>
__host__ __device__ constexpr int cb_bn8_min_blocks() {
    return (cb_smem_bytes<T, 128, 8, 2, 1>() <= 49168u) ? 2 : 1;
}

inline size_t cb_required_fixup_bytes(int rows, int k, int m, int nsm, bool is_k128) {
    const bool use_bn8 = (m <= 8) && gemm_q_bn8_enabled();
    const int bm = (use_bn8 || m > 64) ? 128 : 64;
    const int bn = use_bn8 ? 8 : ((m <= 16) ? 16 : ((m <= 32) ? 32 : ((m <= 64) ? 64 : 128)));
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
    const bool ef = gemm_q_weight_evict_first_enabled();
    if (m <= 8 && gemm_q_bn8_enabled()) {
        const int sk = cb_dense_split_k(rows, k, m, 128, 8, nsm, k128);
        return ef
            ? launch_cb_dp<T, 128, 8, 8, 1, cb_bn8_min_blocks<T>(), true, 1>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, tab, rows, k, m, ld, sk, device, stream)
            : launch_cb_dp<T, 128, 8, 8, 1, cb_bn8_min_blocks<T>(), false, 1>(
                wb, x_qs, x_ds, dst, fixup, fixup_bytes, tab, rows, k, m, ld, sk, device, stream);
    }
    if (m <= 16) {
        const int sk = cb_dense_split_k(rows, k, m, 64, 16, nsm, k128);
        return ef
            ? launch_cb_dp<T, 64, 16, 4, 2, 2, true>(wb, x_qs, x_ds, dst, fixup, fixup_bytes, tab,
                                                     rows, k, m, ld, sk, device, stream)
            : launch_cb_dp<T, 64, 16, 4, 2, 2, false>(wb, x_qs, x_ds, dst, fixup, fixup_bytes, tab,
                                                      rows, k, m, ld, sk, device, stream);
    } else if (m <= 32) {
        const int sk = cb_dense_split_k(rows, k, m, 64, 32, nsm, k128);
        return ef
            ? launch_cb_dp<T, 64, 32, 4, 2, 2, true>(wb, x_qs, x_ds, dst, fixup, fixup_bytes, tab,
                                                     rows, k, m, ld, sk, device, stream)
            : launch_cb_dp<T, 64, 32, 4, 2, 2, false>(wb, x_qs, x_ds, dst, fixup, fixup_bytes, tab,
                                                      rows, k, m, ld, sk, device, stream);
    } else if (m <= 64) {
        const int sk = cb_dense_split_k(rows, k, m, 64, 64, nsm, k128);
        return ef
            ? launch_cb_dp<T, 64, 64, 4, 2, 2, true>(wb, x_qs, x_ds, dst, fixup, fixup_bytes, tab,
                                                     rows, k, m, ld, sk, device, stream)
            : launch_cb_dp<T, 64, 64, 4, 2, 2, false>(wb, x_qs, x_ds, dst, fixup, fixup_bytes, tab,
                                                      rows, k, m, ld, sk, device, stream);
    } else {
        const int sk = cb_dense_split_k(rows, k, m, 128, 128, nsm, k128);
        const bool single_tile_ef = (m <= 128) && ef;
        return single_tile_ef
            ? launch_cb_dp<T, 128, 128, 4, 2, 1, true>(wb, x_qs, x_ds, dst, fixup, fixup_bytes, tab,
                                                       rows, k, m, ld, sk, device, stream)
            : launch_cb_dp<T, 128, 128, 4, 2, 1, false>(wb, x_qs, x_ds, dst, fixup, fixup_bytes, tab,
                                                        rows, k, m, ld, sk, device, stream);
    }
}
#endif  // GEMM_Q_DEFINE_DENSE_HELPERS

#ifdef GEMM_Q_DEFINE_MMID_HELPERS
template <class T, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS,
          int X_BUFS = 2, int RAW_BUFS_OVR = 0>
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
    const int n_steps = cb_is_k128<T>() ? ((k + 64) >> 7) : (k >> 8);
    const bool has_tail64 = cb_is_k128<T>() && ((k & 64) != 0);
    const size_t row_bytes = cb_is_k128<T>()
        ? (static_cast<size_t>(k >> 6) * static_cast<size_t>(cb_step_bytes<T>() / 2))
        : (static_cast<size_t>(n_steps) * static_cast<size_t>(cb_step_bytes<T>()));
    process_codebook_tile<T, BM, BN, WARPS_M, WARPS_N, true, X_BUFS, RAW_BUFS_OVR>(
        smem, w_expert, x_qs, x_ds, dst, ids_dst, s_dst_col, tab,
        rows, grp[2], total_cols, total_cols_pad, ld, n_steps, row_bytes, has_tail64,
        tm * BM, grp[1], 0, n_steps);
#else
    (void)w; (void)x_qs; (void)x_ds; (void)ids_dst; (void)expert_bounds;
    (void)dst; (void)tab; (void)expert_stride; (void)rows; (void)k;
    (void)n_experts; (void)total_cols; (void)total_cols_pad; (void)ld; (void)tiles_m;
#endif
}

template <class T, int BM, int BN, int WARPS_M, int WARPS_N, int MIN_BLOCKS,
          int X_BUFS = 2, int RAW_BUFS_OVR = 0>
inline cudaError_t launch_cb_mmid_tile(
        const uint8_t *w, const int8_t *x_qs, const float *x_ds,
        const int *ids_dst, const int *expert_bounds, float *dst,
        const gguf::Tab<T::kTabWords> &tab,
        size_t expert_stride, int rows, int k, int n_experts, int total_cols, int ld,
        int device, cudaStream_t stream) {
    constexpr size_t smem = cb_smem_bytes<T, BM, BN, X_BUFS, RAW_BUFS_OVR>();
    static std::atomic<uint64_t> done_mask{0ULL};
    cudaError_t err = ensure_kernel_attrs(
        gemm_q_codebook_mmid_kernel<T, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, X_BUFS, RAW_BUFS_OVR>,
        smem, device, done_mask);
    if (err != cudaSuccess) {
        return err;
    }
    const int total_cols_pad = pad16(total_cols);
    const int64_t tiles_m = ceil_div_i64(rows, BM);
    const int64_t active_experts = (total_cols < n_experts) ? total_cols : n_experts;
    const int64_t max_col_tiles = ceil_div_i64(total_cols, BN) + active_experts;
    const int64_t total_blocks = tiles_m * max_col_tiles;
    gemm_q_codebook_mmid_kernel<T, BM, BN, WARPS_M, WARPS_N, MIN_BLOCKS, X_BUFS, RAW_BUFS_OVR>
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
    const CbMmidTileCode tile = cb_select_mmid_tile<T>(
        rows, n_experts, total_cols, m, gemm_q_codebook_compact_enabled(device));
    switch (tile) {
    case kCbTile64x16:
        return launch_cb_mmid_tile<T, 64, 16, 4, 2, 2>(
            wb, x_qs, x_ds, ids_dst, expert_bounds, dst, tab, expert_stride,
            rows, k, n_experts, total_cols, ld, device, stream);
    case kCbTile64x32:
        return launch_cb_mmid_tile<T, 64, 32, 4, 2, 2>(
            wb, x_qs, x_ds, ids_dst, expert_bounds, dst, tab, expert_stride,
            rows, k, n_experts, total_cols, ld, device, stream);
    case kCbTile64x64:
        return launch_cb_mmid_tile<T, 64, 64, 4, 2, 2>(
            wb, x_qs, x_ds, ids_dst, expert_bounds, dst, tab, expert_stride,
            rows, k, n_experts, total_cols, ld, device, stream);
    case kCbTile128x128:
        return launch_cb_mmid_tile<T, 128, 128, 4, 2, 1>(
            wb, x_qs, x_ds, ids_dst, expert_bounds, dst, tab, expert_stride,
            rows, k, n_experts, total_cols, ld, device, stream);
    case kCbTile128x32Compact:
        if constexpr (cb_compact_fits_2cta<T>()) {
            return launch_cb_mmid_tile<T, 128, 32, 4, 2, 2, 2, 1>(
                wb, x_qs, x_ds, ids_dst, expert_bounds, dst, tab, expert_stride,
                rows, k, n_experts, total_cols, ld, device, stream);
        }
        return cudaErrorInvalidValue;
    case kCbTile128x64Compact:
        if constexpr (cb_compact_fits_2cta<T>()) {
            constexpr int X64 = cb_compact_x_bufs_64<T>();
            return launch_cb_mmid_tile<T, 128, 64, 4, 2, 2, X64, 1>(
                wb, x_qs, x_ds, ids_dst, expert_bounds, dst, tab, expert_stride,
                rows, k, n_experts, total_cols, ld, device, stream);
        }
        return cudaErrorInvalidValue;
    default:
        return cudaErrorInvalidValue;
    }
}
#endif  // GEMM_Q_DEFINE_MMID_HELPERS

}  // namespace gemm_q_ampere
