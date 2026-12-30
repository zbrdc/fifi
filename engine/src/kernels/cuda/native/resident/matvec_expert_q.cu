/*
 * In-house routed-expert q8_1 matvec for fifteen native GGUF formats (Q3_K, Q4_K, Q5_0, Q6_K, Q8_0,
 * IQ4_NL, Q2_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS). No vendored headers,
 * no shared memory, no block-level barriers, and no constant-bank or static device lookup tables.
 *
 * Geometry:
 * - Standard quantized formats (Q3_K, Q4_K, Q5_0, Q6_K, Q8_0) run 4 warps per CTA (128 threads)
 *   with LanesPerRow in {8, 16, 32} selected by total active output rows and k divisibility. At
 *   LanesPerRow = 8, four rows in a warp share the same q8_1 window through L1 warp broadcast and
 *   reduce with a 3-step sub-warp XOR tree.
 * - Codebook and 2-bit formats (IQ4_NL, Q2_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
 *   IQ3_S, IQ4_XS) run plain dots at 2 warps per CTA (64 threads, LanesPerRow = 8) to keep CTA
 *   counts high and register pressure low: 1 row/thread (8 rows/CTA) for IQ4_NL, Q2_0, IQ2_XXS,
 *   IQ3_XXS, and IQ4_XS, and 2 sequential rows/thread (16 rows/CTA, amortizing q8_1 loads) for
 *   IQ1_S, IQ1_M, IQ2_XS, IQ2_S, and IQ3_S. Fused GLU dots reuse loaded q8_1 words across up and
 *   gate stacks in one K-loop at 4 warps per CTA (128 threads, LanesPerRow = 8, 16 rows/CTA).
 *
 * Every exported entry has C linkage, takes C types only, validates all arguments before any CUDA
 * call, and wraps its body in try/catch.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/k4_scales.cuh"
#include "resident/matvec_common.cuh"
#include "resident/matvec_expert_q.h"

namespace {

constexpr int kTypeQ50 = 6;
constexpr int kTypeQ80 = 8;
constexpr int kTypeQ3K = 11;
constexpr int kTypeQ4K = 12;
constexpr int kTypeQ6K = 14;
constexpr int kTypeIq2Xxs = 16;
constexpr int kTypeIq2Xs = 17;
constexpr int kTypeIq3Xxs = 18;
constexpr int kTypeIq1S = 19;
constexpr int kTypeIq4Nl = 20;
constexpr int kTypeIq3S = 21;
constexpr int kTypeIq2S = 22;
constexpr int kTypeIq4Xs = 23;
constexpr int kTypeIq1M = 29;
constexpr int kTypeQ20 = 42;

constexpr int kMaxUsed = 32;
constexpr size_t kXBlock = 36u;

constexpr size_t kIq1sTableBytes = 2048u * sizeof(uint32_t);
constexpr size_t kIq2xxsTableBytes = 256u * sizeof(uint64_t);
constexpr size_t kIq2xsTableBytes = 512u * sizeof(uint64_t);
constexpr size_t kIq2sTableBytes = 1024u * sizeof(uint64_t);
constexpr size_t kIq3xxsTableBytes = 256u * sizeof(uint32_t);
constexpr size_t kIq3sTableBytes = 512u * sizeof(uint32_t);

struct TypeLayout {
    int block_values;
    size_t block_bytes;
    size_t table_bytes;
    size_t table_align;
};

TypeLayout type_layout(int type) {
    switch (type) {
    case kTypeQ3K:
        return {256, 110u, 0u, 1u};
    case kTypeQ4K:
        return {256, 144u, 0u, 1u};
    case kTypeQ50:
        return {32, 22u, 0u, 1u};
    case kTypeQ6K:
        return {256, 210u, 0u, 1u};
    case kTypeQ80:
        return {32, 34u, 0u, 1u};
    case kTypeIq4Nl:
        return {32, 18u, 0u, 1u};
    case kTypeQ20:
        return {64, 18u, 0u, 1u};
    case kTypeIq1S:
        return {256, 50u, kIq1sTableBytes, 4u};
    case kTypeIq1M:
        return {256, 56u, kIq1sTableBytes, 4u};
    case kTypeIq2Xxs:
        return {256, 66u, kIq2xxsTableBytes, 8u};
    case kTypeIq2Xs:
        return {256, 74u, kIq2xsTableBytes, 8u};
    case kTypeIq2S:
        return {256, 82u, kIq2sTableBytes, 8u};
    case kTypeIq3Xxs:
        return {256, 98u, kIq3xxsTableBytes, 4u};
    case kTypeIq3S:
        return {256, 110u, kIq3sTableBytes, 4u};
    case kTypeIq4Xs:
        return {256, 136u, 0u, 1u};
    default:
        return {0, 0u, 0u, 1u};
    }
}

bool aligned(const void *p, size_t alignment) {
    return (reinterpret_cast<uintptr_t>(p) % alignment) == 0u;
}

bool range_ok(const void *p, size_t bytes) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    return addr <= UINTPTR_MAX - bytes;
}

bool apart(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    const uintptr_t sa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t sb = reinterpret_cast<uintptr_t>(b);
    return sa + a_bytes <= sb || sb + b_bytes <= sa;
}

bool mul_overflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) {
        return true;
    }
    *out = a * b;
    return false;
}

bool resolve_y_slots(const void *out_slots, size_t y_slots, int n_used, size_t *out_total) {
    if (out_slots == nullptr) {
        if (y_slots != 0u) {
            return false;
        }
        *out_total = static_cast<size_t>(n_used);
        return true;
    }
    if (!aligned(out_slots, 4u) || y_slots < static_cast<size_t>(n_used) ||
        y_slots > static_cast<size_t>(kMaxUsed)) {
        return false;
    }
    *out_total = y_slots;
    return true;
}

__device__ __forceinline__ int resolve_out_slot(const int32_t *out_slots, int slot, int y_slots) {
    if (out_slots == nullptr) {
        return slot;
    }
    const int out_slot = out_slots[slot];
    return (out_slot >= 0 && out_slot < y_slots) ? out_slot : -1;
}

__device__ __forceinline__ float half_at(const unsigned char *p) {
    return __half2float(__ldg(reinterpret_cast<const __half *>(p)));
}

__device__ __forceinline__ float silu_exact(float x) {
    return x / (1.0f + expf(-x));
}

template <int LanesPerRow>
__device__ __forceinline__ unsigned row_lane_mask(int group) {
    if constexpr (LanesPerRow == 32) {
        (void)group;
        return 0xFFFFFFFFu;
    } else if constexpr (LanesPerRow == 16) {
        return 0xFFFFu << (group * 16);
    } else {
        return 0xFFu << (group * 8);
    }
}

template <int LanesPerRow, bool HasGate>
__device__ __forceinline__ void finish_row(unsigned mask, int sub, float acc, float gate_acc,
                                           float *yslot, int row) {
#pragma unroll
    for (int off = LanesPerRow >> 1; off >= 1; off >>= 1) {
        acc += __shfl_xor_sync(mask, acc, off, 32);
        if constexpr (HasGate) {
            gate_acc += __shfl_xor_sync(mask, gate_acc, off, 32);
        }
    }
    if (sub == 0) {
        yslot[row] = HasGate ? (silu_exact(gate_acc) * acc) : acc;
    }
}

__device__ __forceinline__ void finish_row2_lanes8(unsigned mask, int sub, float acc0, float acc1,
                                                   float *yslot, int row0, bool live1) {
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        acc0 += __shfl_xor_sync(mask, acc0, off, 32);
        acc1 += __shfl_xor_sync(mask, acc1, off, 32);
    }
    if (sub == 0) {
        yslot[row0] = acc0;
        if (live1) {
            yslot[row0 + 1] = acc1;
        }
    }
}

/* ============================================================================
 * Standard quantized formats: Q3_K, Q4_K, Q5_0, Q6_K, Q8_0 (128 threads/CTA)
 * ============================================================================ */

/* Q3_K: 110-byte super-block (2-byte aligned): 32 high-bit bytes, 64 2-bit code bytes, 12 packed
 * 6-bit signed group scales (scale - 32), f16 d last. No min term. Two 16-elem halves per 32-elem
 * sub-block; two scoped loops keep register pressure low. */
template <bool EvictFirst>
__device__ __forceinline__ float q3k_sub_dot(const unsigned char *blk, int sub8,
                                             const int (&a)[8], float dx) {
    const int half = sub8 >> 2;
    const unsigned shift = 2u * static_cast<unsigned>(sub8 & 3);
    const int row_s = sub8 >> 1;
    const int col0 = (sub8 & 1) << 1;
    const unsigned lo_shift = 4u * static_cast<unsigned>(row_s >> 1);
    const unsigned hi_shift = 2u * static_cast<unsigned>(row_s);
    const unsigned lo_base = static_cast<unsigned>((col0 + 4 * row_s) & 7);
    const float d = half_at(blk + 108);
    const uint32_t lo_u16 =
        static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t *>(blk + 96u + lo_base)));
    const uint32_t hi_u16 =
        static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t *>(blk + 104u + col0)));
    const unsigned nib0 = (lo_u16 >> lo_shift) & 0x0Fu;
    const unsigned nib1 = (lo_u16 >> (8u + lo_shift)) & 0x0Fu;
    const unsigned h2_0 = (hi_u16 >> hi_shift) & 3u;
    const unsigned h2_1 = (hi_u16 >> (8u + hi_shift)) & 3u;
    const float s0 = __fmul_rn(d, static_cast<float>(static_cast<int>(nib0 | (h2_0 << 4)) - 32));
    const float s1 = __fmul_rn(d, static_cast<float>(static_cast<int>(nib1 | (h2_1 << 4)) - 32));

    const unsigned char *pq = blk + 32 + 32 * half;
    const unsigned char *ph = blk;
    int sumi0 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t qw = fifi_matvec::u32_align2_ldg_opt(pq + 4 * i, EvictFirst);
        const uint32_t hw = fifi_matvec::u32_align2_ldg_opt(ph + 4 * i, EvictFirst);
        const uint32_t v = ((qw >> shift) & 0x03030303u) | (((hw >> sub8) & 0x01010101u) << 2);
        sumi0 = __dp4a(static_cast<int>(__vsub4(v, 0x04040404u)), a[i], sumi0);
    }
    int sumi1 = 0;
#pragma unroll
    for (int i = 4; i < 8; ++i) {
        const uint32_t qw = fifi_matvec::u32_align2_ldg_opt(pq + 4 * i, EvictFirst);
        const uint32_t hw = fifi_matvec::u32_align2_ldg_opt(ph + 4 * i, EvictFirst);
        const uint32_t v = ((qw >> shift) & 0x03030303u) | (((hw >> sub8) & 0x01010101u) << 2);
        sumi1 = __dp4a(static_cast<int>(__vsub4(v, 0x04040404u)), a[i], sumi1);
    }
    return dx * fmaf(s0, static_cast<float>(sumi0), s1 * static_cast<float>(sumi1));
}

template <bool HasGate, int LanesPerRow, bool EvictFirst>
__global__ void __launch_bounds__(128, HasGate ? 6 : 8)
expert_q3k(const unsigned char *__restrict__ w_stack,
           const unsigned char *__restrict__ gate_stack,
           const int32_t *__restrict__ ids,
           const unsigned char *__restrict__ x_q8,
           float *__restrict__ y,
           int rows, int n_sb, int n_expert, int x_per_slot,
           size_t x_row_bytes, int y_slot_stride,
           const int32_t *__restrict__ out_slots, int y_slots) {
    constexpr int kGroupsPerWarp = 32 / LanesPerRow;
    constexpr int kRowsPerCta = 4 * kGroupsPerWarp;
    constexpr int kSbStep = LanesPerRow / 8;

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane / LanesPerRow;
    const int sub = lane & (LanesPerRow - 1);
    const int row = static_cast<int>(blockIdx.x) * kRowsPerCta + warp * kGroupsPerWarp + group;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0 && row < rows) {
            yslot[row] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if (row >= rows) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_sb) * 110u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row)) * row_bytes;
    const unsigned char *w_row = w_stack + expert_off;
    const unsigned char *g_row = HasGate ? (gate_stack + expert_off) : nullptr;
    const unsigned char *x_base =
        x_q8 + (x_per_slot ? static_cast<size_t>(out_slot) * x_row_bytes : 0u);

    const int sub8 = sub & 7;
    const int sb0 = sub >> 3;

    float acc = 0.0f;
    float gate_acc = 0.0f;
    for (int sb = sb0; sb < n_sb; sb += kSbStep) {
        const unsigned char *act = x_base + static_cast<size_t>(sb * 8 + sub8) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(sb) * 110u;
        acc += q3k_sub_dot<EvictFirst>(w_row + off, sub8, a, dx);
        if constexpr (HasGate) {
            gate_acc += q3k_sub_dot<EvictFirst>(g_row + off, sub8, a, dx);
        }
    }

    finish_row<LanesPerRow, HasGate>(row_lane_mask<LanesPerRow>(group), sub, acc, gate_acc,
                                     yslot, row);
}

template <bool Aligned16, bool EvictFirst>
__device__ __forceinline__ float q4k_sub_dot(const unsigned char *blk, int sub8,
                                             const int (&a)[8], float dx, int sum_x) {
    const __half2 dm = __ldg(reinterpret_cast<const __half2 *>(blk));
    const float d = __low2float(dm);
    const float dmin = __high2float(dm);
    unsigned sc, mn;
    scale_min_k4(blk + 4, sub8, sc, mn);
    const unsigned char *code = blk + 16 + 32 * (sub8 >> 1);
    const int hi = sub8 & 1;

    int sumi = 0;
    if constexpr (Aligned16) {
        const uint4 *v = reinterpret_cast<const uint4 *>(code);
        const uint4 lo = fifi_matvec::ld_u4_ldg_opt(&v[0], EvictFirst);
        const uint4 up = fifi_matvec::ld_u4_ldg_opt(&v[1], EvictFirst);
        const uint32_t q[8] = {lo.x, lo.y, lo.z, lo.w, up.x, up.y, up.z, up.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t nib = hi ? ((q[i] >> 4) & 0x0F0F0F0Fu) : (q[i] & 0x0F0F0F0Fu);
            sumi = __dp4a(static_cast<int>(nib), a[i], sumi);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t qw = fifi_matvec::u32_align2_ldg_opt(code + 4 * i, EvictFirst);
            const uint32_t nib = hi ? ((qw >> 4) & 0x0F0F0F0Fu) : (qw & 0x0F0F0F0Fu);
            sumi = __dp4a(static_cast<int>(nib), a[i], sumi);
        }
    }
    return dx * fmaf(d * static_cast<float>(sc), static_cast<float>(sumi),
                     -(dmin * static_cast<float>(mn)) * static_cast<float>(sum_x));
}

template <bool HasGate, bool Aligned16, int LanesPerRow, bool EvictFirst>
__global__ void __launch_bounds__(128, 8)
expert_q4k(const unsigned char *__restrict__ w_stack,
           const unsigned char *__restrict__ gate_stack,
           const int32_t *__restrict__ ids,
           const unsigned char *__restrict__ x_q8,
           float *__restrict__ y,
           int rows, int n_sb, int n_expert, int x_per_slot,
           size_t x_row_bytes, int y_slot_stride,
           const int32_t *__restrict__ out_slots, int y_slots) {
    constexpr int kGroupsPerWarp = 32 / LanesPerRow;
    constexpr int kRowsPerCta = 4 * kGroupsPerWarp;
    constexpr int kSbStep = LanesPerRow / 8;

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane / LanesPerRow;
    const int sub = lane & (LanesPerRow - 1);
    const int row = static_cast<int>(blockIdx.x) * kRowsPerCta + warp * kGroupsPerWarp + group;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0 && row < rows) {
            yslot[row] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if (row >= rows) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_sb) * 144u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row)) * row_bytes;
    const unsigned char *w_row = w_stack + expert_off;
    const unsigned char *g_row = HasGate ? (gate_stack + expert_off) : nullptr;
    const unsigned char *x_base =
        x_q8 + (x_per_slot ? static_cast<size_t>(out_slot) * x_row_bytes : 0u);

    const int sub8 = sub & 7;
    const int sb0 = sub >> 3;

    float acc = 0.0f;
    float gate_acc = 0.0f;
    constexpr int kUnroll = 2;
#pragma unroll kUnroll
    for (int sb = sb0; sb < n_sb; sb += kSbStep) {
        const unsigned char *act = x_base + static_cast<size_t>(sb * 8 + sub8) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
        int sum_x = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
            sum_x = __dp4a(0x01010101, a[i], sum_x);
        }
        const size_t off = static_cast<size_t>(sb) * 144u;
        acc += q4k_sub_dot<Aligned16, EvictFirst>(w_row + off, sub8, a, dx, sum_x);
        if constexpr (HasGate) {
            gate_acc += q4k_sub_dot<Aligned16, EvictFirst>(g_row + off, sub8, a, dx, sum_x);
        }
    }

    finish_row<LanesPerRow, HasGate>(row_lane_mask<LanesPerRow>(group), sub, acc, gate_acc,
                                     yslot, row);
}

template <bool EvictFirst>
__device__ __forceinline__ float q50_block_dot(const unsigned char *blk, const int (&a)[8],
                                               float dx) {
    const float d = half_at(blk);
    const uint32_t qh = fifi_matvec::u32_align2_ldg(blk + 2);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q4 = fifi_matvec::u32_align2_ldg_opt(blk + 6 + 4 * i, EvictFirst);
        const uint32_t h_lo = qh >> (4 * i);
        const uint32_t hi0 = ((h_lo & 1u) << 4) | ((h_lo & 2u) << 11) |
                             ((h_lo & 4u) << 18) | ((h_lo & 8u) << 25);
        const uint32_t h_hi = qh >> (16 + 4 * i);
        const uint32_t hi1 = ((h_hi & 1u) << 4) | ((h_hi & 2u) << 11) |
                             ((h_hi & 4u) << 18) | ((h_hi & 8u) << 25);
        const int w_lo = static_cast<int>(__vsub4((q4 & 0x0F0F0F0Fu) | hi0, 0x10101010u));
        const int w_hi = static_cast<int>(__vsub4(((q4 >> 4) & 0x0F0F0F0Fu) | hi1, 0x10101010u));
        sumi = __dp4a(w_lo, a[i], sumi);
        sumi = __dp4a(w_hi, a[4 + i], sumi);
    }
    return (d * dx) * static_cast<float>(sumi);
}

template <bool HasGate, int LanesPerRow, bool EvictFirst>
__global__ void __launch_bounds__(128, 8)
expert_q50(const unsigned char *__restrict__ w_stack,
           const unsigned char *__restrict__ gate_stack,
           const int32_t *__restrict__ ids,
           const unsigned char *__restrict__ x_q8,
           float *__restrict__ y,
           int rows, int n_blocks, int n_expert, int x_per_slot,
           size_t x_row_bytes, int y_slot_stride,
           const int32_t *__restrict__ out_slots, int y_slots) {
    constexpr int kGroupsPerWarp = 32 / LanesPerRow;
    constexpr int kRowsPerCta = 4 * kGroupsPerWarp;

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane / LanesPerRow;
    const int sub = lane & (LanesPerRow - 1);
    const int row = static_cast<int>(blockIdx.x) * kRowsPerCta + warp * kGroupsPerWarp + group;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0 && row < rows) {
            yslot[row] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if (row >= rows) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_blocks) * 22u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row)) * row_bytes;
    const unsigned char *w_row = w_stack + expert_off;
    const unsigned char *g_row = HasGate ? (gate_stack + expert_off) : nullptr;
    const unsigned char *x_base =
        x_q8 + (x_per_slot ? static_cast<size_t>(out_slot) * x_row_bytes : 0u);

    float acc = 0.0f;
    float gate_acc = 0.0f;
    constexpr int kUnroll = 2;
#pragma unroll kUnroll
    for (int b = sub; b < n_blocks; b += LanesPerRow) {
        const unsigned char *act = x_base + static_cast<size_t>(b) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(b) * 22u;
        acc += q50_block_dot<EvictFirst>(w_row + off, a, dx);
        if constexpr (HasGate) {
            gate_acc += q50_block_dot<EvictFirst>(g_row + off, a, dx);
        }
    }

    finish_row<LanesPerRow, HasGate>(row_lane_mask<LanesPerRow>(group), sub, acc, gate_acc,
                                     yslot, row);
}

/* Two scoped halves keep ql0 and ql1 non-overlapping in registers (zero spills). */
template <bool EvictFirst>
__device__ __forceinline__ float q6k_lane_dot(const unsigned char *blk, int half, int c,
                                              const int (&a)[8], const float (&dx)[4]) {
    const unsigned char *pql0 = blk + 64 * half + 8 * c;
    const unsigned char *pqh = blk + 128 + 32 * half + 8 * c;
    const int sc_off = 192 + 8 * half + (c >> 1);
    const float d = half_at(blk + 208);

    const uint32_t qhx = fifi_matvec::u32_align2_ldg_opt(pqh, EvictFirst);
    const uint32_t qhy = fifi_matvec::u32_align2_ldg_opt(pqh + 4, EvictFirst);

    float sumf;
    {
        const uint32_t ql0x = fifi_matvec::u32_align2_ldg_opt(pql0, EvictFirst);
        const uint32_t ql0y = fifi_matvec::u32_align2_ldg_opt(pql0 + 4, EvictFirst);
        const int sc0 = static_cast<int>(static_cast<int8_t>(__ldg(&blk[sc_off + 0])));
        const int sc2 = static_cast<int>(static_cast<int8_t>(__ldg(&blk[sc_off + 4])));
        const int w00 = static_cast<int>(
            __vsub4((ql0x & 0x0F0F0F0Fu) | ((qhx & 0x03030303u) << 4), 0x20202020u));
        const int w01 = static_cast<int>(
            __vsub4((ql0y & 0x0F0F0F0Fu) | ((qhy & 0x03030303u) << 4), 0x20202020u));
        const int dot0 = __dp4a(w01, a[1], __dp4a(w00, a[0], 0));
        const int w20 = static_cast<int>(
            __vsub4(((ql0x >> 4) & 0x0F0F0F0Fu) | (((qhx >> 4) & 0x03030303u) << 4), 0x20202020u));
        const int w21 = static_cast<int>(
            __vsub4(((ql0y >> 4) & 0x0F0F0F0Fu) | (((qhy >> 4) & 0x03030303u) << 4), 0x20202020u));
        const int dot2 = __dp4a(w21, a[5], __dp4a(w20, a[4], 0));
        sumf = fmaf(dx[0], static_cast<float>(sc0 * dot0), dx[2] * static_cast<float>(sc2 * dot2));
    }
    {
        const uint32_t ql1x = fifi_matvec::u32_align2_ldg_opt(pql0 + 32, EvictFirst);
        const uint32_t ql1y = fifi_matvec::u32_align2_ldg_opt(pql0 + 36, EvictFirst);
        const int sc1 = static_cast<int>(static_cast<int8_t>(__ldg(&blk[sc_off + 2])));
        const int sc3 = static_cast<int>(static_cast<int8_t>(__ldg(&blk[sc_off + 6])));
        const int w10 = static_cast<int>(
            __vsub4((ql1x & 0x0F0F0F0Fu) | (((qhx >> 2) & 0x03030303u) << 4), 0x20202020u));
        const int w11 = static_cast<int>(
            __vsub4((ql1y & 0x0F0F0F0Fu) | (((qhy >> 2) & 0x03030303u) << 4), 0x20202020u));
        const int dot1 = __dp4a(w11, a[3], __dp4a(w10, a[2], 0));
        const int w30 = static_cast<int>(
            __vsub4(((ql1x >> 4) & 0x0F0F0F0Fu) | (((qhx >> 6) & 0x03030303u) << 4), 0x20202020u));
        const int w31 = static_cast<int>(
            __vsub4(((ql1y >> 4) & 0x0F0F0F0Fu) | (((qhy >> 6) & 0x03030303u) << 4), 0x20202020u));
        const int dot3 = __dp4a(w31, a[7], __dp4a(w30, a[6], 0));
        sumf = fmaf(dx[1], static_cast<float>(sc1 * dot1),
                    fmaf(dx[3], static_cast<float>(sc3 * dot3), sumf));
    }
    return d * sumf;
}

template <bool HasGate, int LanesPerRow, bool EvictFirst>
__global__ void __launch_bounds__(128, HasGate ? 6 : 8)
expert_q6k(const unsigned char *__restrict__ w_stack,
           const unsigned char *__restrict__ gate_stack,
           const int32_t *__restrict__ ids,
           const unsigned char *__restrict__ x_q8,
           float *__restrict__ y,
           int rows, int n_sb, int n_expert, int x_per_slot,
           size_t x_row_bytes, int y_slot_stride,
           const int32_t *__restrict__ out_slots, int y_slots) {
    constexpr int kGroupsPerWarp = 32 / LanesPerRow;
    constexpr int kRowsPerCta = 4 * kGroupsPerWarp;
    constexpr int kSbStep = LanesPerRow / 8;

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane / LanesPerRow;
    const int sub = lane & (LanesPerRow - 1);
    const int row = static_cast<int>(blockIdx.x) * kRowsPerCta + warp * kGroupsPerWarp + group;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0 && row < rows) {
            yslot[row] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if (row >= rows) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_sb) * 210u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row)) * row_bytes;
    const unsigned char *w_row = w_stack + expert_off;
    const unsigned char *g_row = HasGate ? (gate_stack + expert_off) : nullptr;
    const unsigned char *x_base =
        x_q8 + (x_per_slot ? static_cast<size_t>(out_slot) * x_row_bytes : 0u);

    const int sub8 = sub & 7;
    const int sb0 = sub >> 3;
    const int half = sub8 >> 2;
    const int c = sub8 & 3;

    float acc = 0.0f;
    float gate_acc = 0.0f;
    for (int sb = sb0; sb < n_sb; sb += kSbStep) {
        int a[8];
        float dx[4];
        const unsigned char *act_base = x_base + static_cast<size_t>(sb * 8 + 4 * half) * kXBlock;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const unsigned char *act = act_base + static_cast<size_t>(q) * kXBlock;
            dx[q] = half_at(act);
            const int *aq = reinterpret_cast<const int *>(act + 4);
            a[2 * q] = __ldg(&aq[2 * c]);
            a[2 * q + 1] = __ldg(&aq[2 * c + 1]);
        }
        const size_t off = static_cast<size_t>(sb) * 210u;
        acc += q6k_lane_dot<EvictFirst>(w_row + off, half, c, a, dx);
        if constexpr (HasGate) {
            gate_acc += q6k_lane_dot<EvictFirst>(g_row + off, half, c, a, dx);
        }
    }

    finish_row<LanesPerRow, HasGate>(row_lane_mask<LanesPerRow>(group), sub, acc, gate_acc,
                                     yslot, row);
}

template <bool EvictFirst>
__device__ __forceinline__ float q80_block_dot(const unsigned char *blk, const int (&a)[8],
                                               float dx) {
    const float d = half_at(blk);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sumi = __dp4a(static_cast<int>(fifi_matvec::u32_align2_ldg_opt(blk + 2 + 4 * i, EvictFirst)),
                      a[i], sumi);
    }
    return (d * dx) * static_cast<float>(sumi);
}

template <bool HasGate, int LanesPerRow, bool EvictFirst>
__global__ void __launch_bounds__(128, 8)
expert_q80(const unsigned char *__restrict__ w_stack,
           const unsigned char *__restrict__ gate_stack,
           const int32_t *__restrict__ ids,
           const unsigned char *__restrict__ x_q8,
           float *__restrict__ y,
           int rows, int n_blocks, int n_expert, int x_per_slot,
           size_t x_row_bytes, int y_slot_stride,
           const int32_t *__restrict__ out_slots, int y_slots) {
    constexpr int kGroupsPerWarp = 32 / LanesPerRow;
    constexpr int kRowsPerCta = 4 * kGroupsPerWarp;

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane / LanesPerRow;
    const int sub = lane & (LanesPerRow - 1);
    const int row = static_cast<int>(blockIdx.x) * kRowsPerCta + warp * kGroupsPerWarp + group;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0 && row < rows) {
            yslot[row] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if (row >= rows) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_blocks) * 34u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row)) * row_bytes;
    const unsigned char *w_row = w_stack + expert_off;
    const unsigned char *g_row = HasGate ? (gate_stack + expert_off) : nullptr;
    const unsigned char *x_base =
        x_q8 + (x_per_slot ? static_cast<size_t>(out_slot) * x_row_bytes : 0u);

    float acc = 0.0f;
    float gate_acc = 0.0f;
    constexpr int kUnroll = 2;
#pragma unroll kUnroll
    for (int b = sub; b < n_blocks; b += LanesPerRow) {
        const unsigned char *act = x_base + static_cast<size_t>(b) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(b) * 34u;
        acc += q80_block_dot<EvictFirst>(w_row + off, a, dx);
        if constexpr (HasGate) {
            gate_acc += q80_block_dot<EvictFirst>(g_row + off, a, dx);
        }
    }

    finish_row<LanesPerRow, HasGate>(row_lane_mask<LanesPerRow>(group), sub, acc, gate_acc,
                                     yslot, row);
}

/* ============================================================================
 * Codebook and 2-bit formats: IQ4_NL, Q2_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
 * IQ4_XS
 *   - Plain (HasGate=false): 64 threads/CTA, LanesPerRow=8
 *       r1 (8 rows/CTA): IQ4_NL, Q2_0, IQ2_XXS, IQ3_XXS, IQ4_XS
 *       r2 (16 rows/CTA, sequential 2 rows/thread): IQ1_S, IQ1_M, IQ2_XS, IQ2_S, IQ3_S
 *   - Fused (HasGate=true): 128 threads/CTA, LanesPerRow=8, r1 (16 rows/CTA)
 * ============================================================================ */

__device__ __forceinline__ int2 iq4nl_lookup8(uint32_t q4) {
    /* 16 signed int8 entries of kvalues_iq4nl packed into four immediate registers. */
    constexpr uint32_t kT0 = 0xbfad9881u;
    constexpr uint32_t kT1 = 0xf6eaddcfu;
    constexpr uint32_t kT2 = 0x26190d01u;
    constexpr uint32_t kT3 = 0x71594535u;
    const uint32_t sel_hi = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(kT0, kT1, q4);
    const uint32_t hi0 = __byte_perm(kT2, kT3, q4);
    const uint32_t t0 = __byte_perm(lo0, hi0, sel_hi);
    const uint32_t q4h = q4 >> 16;
    const uint32_t lo1 = __byte_perm(kT0, kT1, q4h);
    const uint32_t hi1 = __byte_perm(kT2, kT3, q4h);
    const uint32_t t1 = __byte_perm(lo1, hi1, sel_hi >> 16);
    return make_int2(static_cast<int>(__byte_perm(t0, t1, 0x6420u)),
                     static_cast<int>(__byte_perm(t0, t1, 0x7531u)));
}

template <bool EvictFirst>
__device__ __forceinline__ float iq4nl_block_dot(const unsigned char *blk, const int (&a)[8],
                                                 float dx) {
    const float d = half_at(blk);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int2 v = iq4nl_lookup8(fifi_matvec::u32_align2_ldg_opt(blk + 2 + 4 * i, EvictFirst));
        sumi = __dp4a(v.x, a[i], sumi);
        sumi = __dp4a(v.y, a[4 + i], sumi);
    }
    return (d * dx) * static_cast<float>(sumi);
}

template <bool HasGate, int Threads, int MinBlocks, bool EvictFirst>
__global__ void __launch_bounds__(Threads, MinBlocks)
expert_iq4nl(const unsigned char *__restrict__ w_stack,
             const unsigned char *__restrict__ gate_stack,
             const int32_t *__restrict__ ids,
             const unsigned char *__restrict__ x_q8,
             float *__restrict__ y,
             int rows, int n_blocks, int n_expert, int x_per_slot,
             size_t x_row_bytes, int y_slot_stride,
             const int32_t *__restrict__ out_slots, int y_slots) {
    constexpr int kRowsPerCta = (Threads / 32) * 4;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane >> 3;
    const int sub = lane & 7;
    const int row = static_cast<int>(blockIdx.x) * kRowsPerCta + warp * 4 + group;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0 && row < rows) {
            yslot[row] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if (row >= rows) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_blocks) * 18u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row)) * row_bytes;
    const unsigned char *w_row = w_stack + expert_off;
    const unsigned char *g_row = HasGate ? (gate_stack + expert_off) : nullptr;
    const unsigned char *x_base =
        x_q8 + (x_per_slot ? static_cast<size_t>(out_slot) * x_row_bytes : 0u);

    float acc = 0.0f;
    float gate_acc = 0.0f;
    for (int b = sub; b < n_blocks; b += 8) {
        const unsigned char *act = x_base + static_cast<size_t>(b) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(b) * 18u;
        acc += iq4nl_block_dot<EvictFirst>(w_row + off, a, dx);
        if constexpr (HasGate) {
            gate_acc += iq4nl_block_dot<EvictFirst>(g_row + off, a, dx);
        }
    }

    finish_row<8, HasGate>(0xFFu << (group * 8), sub, acc, gate_acc, yslot, row);
}

template <bool EvictFirst>
__device__ __forceinline__ float q20_win_dot(const unsigned char *blk, int half_idx,
                                             const int (&a)[8], float dx) {
    const float d = half_at(blk);
    const uint16_t *qs16 = reinterpret_cast<const uint16_t *>(blk + 2 + 8 * half_idx);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t q = static_cast<uint32_t>(fifi_matvec::ld_u16_ldg_opt(&qs16[j], EvictFirst));
        const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, q);
        const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, q >> 2);
        const int qx = static_cast<int>(__byte_perm(qe, qo, 0x5140u));
        const int qy = static_cast<int>(__byte_perm(qe, qo, 0x7362u));
        sumi = __dp4a(qx, a[2 * j], sumi);
        sumi = __dp4a(qy, a[2 * j + 1], sumi);
    }
    return (d * dx) * static_cast<float>(sumi);
}

template <bool HasGate, int Threads, int MinBlocks, bool EvictFirst>
__global__ void __launch_bounds__(Threads, MinBlocks)
expert_q20(const unsigned char *__restrict__ w_stack,
           const unsigned char *__restrict__ gate_stack,
           const int32_t *__restrict__ ids,
           const unsigned char *__restrict__ x_q8,
           float *__restrict__ y,
           int rows, int n_win, int n_expert, int x_per_slot,
           size_t x_row_bytes, int y_slot_stride,
           const int32_t *__restrict__ out_slots, int y_slots) {
    constexpr int kRowsPerCta = (Threads / 32) * 4;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane >> 3;
    const int sub = lane & 7;
    const int row = static_cast<int>(blockIdx.x) * kRowsPerCta + warp * 4 + group;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0 && row < rows) {
            yslot[row] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if (row >= rows) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_win >> 1) * 18u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row)) * row_bytes;
    const unsigned char *w_row = w_stack + expert_off;
    const unsigned char *g_row = HasGate ? (gate_stack + expert_off) : nullptr;
    const unsigned char *x_base =
        x_q8 + (x_per_slot ? static_cast<size_t>(out_slot) * x_row_bytes : 0u);

    float acc = 0.0f;
    float gate_acc = 0.0f;
    for (int w = sub; w < n_win; w += 8) {
        const unsigned char *act = x_base + static_cast<size_t>(w) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t boff = static_cast<size_t>(w >> 1) * 18u;
        const int half_idx = w & 1;
        acc += q20_win_dot<EvictFirst>(w_row + boff, half_idx, a, dx);
        if constexpr (HasGate) {
            gate_acc += q20_win_dot<EvictFirst>(g_row + boff, half_idx, a, dx);
        }
    }

    finish_row<8, HasGate>(0xFFu << (group * 8), sub, acc, gate_acc, yslot, row);
}

/* Fold the packed {0, 1, 2} grid and delta (+/-0.125 - 1.0) into exact signed int8 values
 * {-9, -7, -1, +1, +7, +9} with scale * 0.125f, eliminating sum_x dp4a (matching prefill
 * gemm_q_codebook.cuh and inkling_gate_cached.cuh). */
template <bool EvictFirst>
__device__ __forceinline__ float iq1s_win_dot(const unsigned char *blk, int sub8,
                                              const uint32_t *__restrict__ grid_ptr,
                                              const int (&a)[8], float dx) {
    const float d = half_at(blk);
    const uint32_t qs = fifi_matvec::u32_align2_ldg_opt(blk + 2 + 4 * sub8, EvictFirst);
    const uint32_t qh =
        static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t *>(blk + 34 + 2 * sub8)));
    uint32_t g[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx = ((qs >> (8 * l)) & 0xFFu) | (((qh >> (3 * l)) & 7u) << 8);
        g[l] = __ldg(&grid_ptr[idx]);
    }
    const uint32_t bias = (qh & 0x8000u) ? 0x09090909u : 0x07070707u;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int w_lo = static_cast<int>(__vsub4((g[l] & 0x0F0F0F0Fu) << 3, bias));
        const int w_hi = static_cast<int>(__vsub4(((g[l] >> 4) & 0x0F0F0F0Fu) << 3, bias));
        sumi = __dp4a(w_lo, a[2 * l], sumi);
        sumi = __dp4a(w_hi, a[2 * l + 1], sumi);
    }
    const float d1q = d * (0.125f * static_cast<float>(((qh >> 11) & 0x0Eu) + 1u));
    return (d1q * dx) * static_cast<float>(sumi);
}

/* Plain IQ1_S: 64 threads/CTA (2 warps), LanesPerRow=8, 2 sequential rows/thread (16 rows/CTA). */
template <bool EvictFirst>
__global__ void __launch_bounds__(64, 16)
expert_iq1s_plain(const unsigned char *__restrict__ w_stack,
                  const int32_t *__restrict__ ids,
                  const unsigned char *__restrict__ x_q8,
                  const uint32_t *__restrict__ grid_ptr,
                  float *__restrict__ y,
                  int rows, int n_sb, int n_expert, int x_per_slot,
                  size_t x_row_bytes, int y_slot_stride,
                  const int32_t *__restrict__ out_slots, int y_slots) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane >> 3;
    const int sub = lane & 7;
    const int row0 = static_cast<int>(blockIdx.x) * 16 + (warp * 4 + group) * 2;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0) {
            if (row0 < rows) {
                yslot[row0] = __int_as_float(0x7fc00000);
            }
            if (row0 + 1 < rows) {
                yslot[row0 + 1] = __int_as_float(0x7fc00000);
            }
        }
        return;
    }
    if (row0 >= rows) {
        return;
    }
    const bool live1 = (row0 + 1 < rows);

    const size_t row_bytes = static_cast<size_t>(n_sb) * 50u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row0)) * row_bytes;
    const unsigned char *w0 = w_stack + expert_off;
    const unsigned char *w1 = live1 ? (w0 + row_bytes) : w0;
    const unsigned char *x_base =
        x_q8 + (x_per_slot ? static_cast<size_t>(out_slot) * x_row_bytes : 0u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char *act = x_base + static_cast<size_t>(sb * 8 + sub) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(sb) * 50u;
        acc0 += iq1s_win_dot<EvictFirst>(w0 + off, sub, grid_ptr, a, dx);
        acc1 += iq1s_win_dot<EvictFirst>(w1 + off, sub, grid_ptr, a, dx);
    }

    finish_row2_lanes8(0xFFu << (group * 8), sub, acc0, acc1, yslot, row0, live1);
}

/* Fused GLU IQ1_S: 128 threads/CTA (4 warps), LanesPerRow=8, 16 rows/CTA. */
template <bool EvictFirst>
__global__ void __launch_bounds__(128, 8)
expert_iq1s_glu(const unsigned char *__restrict__ w_stack,
                const unsigned char *__restrict__ gate_stack,
                const int32_t *__restrict__ ids,
                const unsigned char *__restrict__ x_q8,
                const uint32_t *__restrict__ grid_ptr,
                float *__restrict__ y,
                int rows, int n_sb, int n_expert, int y_slot_stride,
                const int32_t *__restrict__ out_slots, int y_slots) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane >> 3;
    const int sub = lane & 7;
    const int row = static_cast<int>(blockIdx.x) * 16 + warp * 4 + group;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0 && row < rows) {
            yslot[row] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if (row >= rows) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_sb) * 50u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row)) * row_bytes;
    const unsigned char *w_row = w_stack + expert_off;
    const unsigned char *g_row = gate_stack + expert_off;

    float acc = 0.0f;
    float gate_acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char *act = x_q8 + static_cast<size_t>(sb * 8 + sub) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(sb) * 50u;
        acc += iq1s_win_dot<EvictFirst>(w_row + off, sub, grid_ptr, a, dx);
        gate_acc += iq1s_win_dot<EvictFirst>(g_row + off, sub, grid_ptr, a, dx);
    }

    finish_row<8, true>(0xFFu << (group * 8), sub, acc, gate_acc, yslot, row);
}

/* IQ1_M: 56-byte super-block (4-byte aligned): 32 grid index bytes, 16 qh bytes, four u16 scale
 * words at +48 whose top nibbles assemble the f16 super scale d. Reuses the nibble-packed 8 KiB
 * IQ1S_GRID at offset 0 with per-group delta sign folded into bias (0x09 vs 0x07). */
template <bool EvictFirst>
__device__ __forceinline__ float iq1m_win_dot(const unsigned char *blk, int sub8,
                                              const uint32_t *__restrict__ grid_ptr,
                                              const int (&a)[8], float dx) {
    const uint32_t qs = fifi_matvec::ld_u32_ldg_opt(
        reinterpret_cast<const uint32_t *>(blk + 4 * sub8), EvictFirst);
    const uint32_t qh = static_cast<uint32_t>(fifi_matvec::ld_u16_ldg_opt(
        reinterpret_cast<const uint16_t *>(blk + 32 + 2 * sub8), EvictFirst));
    const uint32_t sc_lo = __ldg(reinterpret_cast<const uint32_t *>(blk + 48));
    const uint32_t sc_hi = __ldg(reinterpret_cast<const uint32_t *>(blk + 52));
    const uint32_t dbits = ((sc_lo >> 12) & 0x000Fu) | ((sc_lo >> 24) & 0x00F0u) |
                           ((sc_hi >> 4) & 0x0F00u) | ((sc_hi >> 16) & 0xF000u);
    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(dbits)));
    const uint32_t word_pair = (sub8 < 4) ? sc_lo : sc_hi;
    const uint32_t word = (word_pair >> (16 * ((sub8 >> 1) & 1))) & 0xFFFFu;
    const int shift = 6 * (sub8 & 1);
    const int ls0 = static_cast<int>(2u * ((word >> shift) & 7u) + 1u);
    const int ls1 = static_cast<int>(2u * ((word >> (shift + 3)) & 7u) + 1u);

    uint32_t g[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t nib = (qh >> (4 * l)) & 0x0Fu;
        const uint32_t idx = ((qs >> (8 * l)) & 0xFFu) | ((nib & 7u) << 8);
        g[l] = __ldg(&grid_ptr[idx]);
    }
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t nib = (qh >> (4 * l)) & 0x0Fu;
        const uint32_t bias = (nib & 8u) ? 0x09090909u : 0x07070707u;
        const int w_lo = static_cast<int>(__vsub4((g[l] & 0x0F0F0F0Fu) << 3, bias));
        const int w_hi = static_cast<int>(__vsub4(((g[l] >> 4) & 0x0F0F0F0Fu) << 3, bias));
        if (l < 2) {
            sumi0 = __dp4a(w_lo, a[2 * l], sumi0);
            sumi0 = __dp4a(w_hi, a[2 * l + 1], sumi0);
        } else {
            sumi1 = __dp4a(w_lo, a[2 * l], sumi1);
            sumi1 = __dp4a(w_hi, a[2 * l + 1], sumi1);
        }
    }
    return (0.125f * d * dx) * static_cast<float>(sumi0 * ls0 + sumi1 * ls1);
}

/* Plain IQ1_M: 64 threads/CTA (2 warps), LanesPerRow=8, 2 sequential rows/thread (16 rows/CTA). */
template <bool EvictFirst>
__global__ void __launch_bounds__(64, 16)
expert_iq1m_plain(const unsigned char *__restrict__ w_stack,
                  const int32_t *__restrict__ ids,
                  const unsigned char *__restrict__ x_q8,
                  const uint32_t *__restrict__ grid_ptr,
                  float *__restrict__ y,
                  int rows, int n_sb, int n_expert, int x_per_slot,
                  size_t x_row_bytes, int y_slot_stride,
                  const int32_t *__restrict__ out_slots, int y_slots) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane >> 3;
    const int sub = lane & 7;
    const int row0 = static_cast<int>(blockIdx.x) * 16 + (warp * 4 + group) * 2;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0) {
            if (row0 < rows) {
                yslot[row0] = __int_as_float(0x7fc00000);
            }
            if (row0 + 1 < rows) {
                yslot[row0 + 1] = __int_as_float(0x7fc00000);
            }
        }
        return;
    }
    if (row0 >= rows) {
        return;
    }
    const bool live1 = (row0 + 1 < rows);

    const size_t row_bytes = static_cast<size_t>(n_sb) * 56u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row0)) * row_bytes;
    const unsigned char *w0 = w_stack + expert_off;
    const unsigned char *w1 = live1 ? (w0 + row_bytes) : w0;
    const unsigned char *x_base =
        x_q8 + (x_per_slot ? static_cast<size_t>(out_slot) * x_row_bytes : 0u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char *act = x_base + static_cast<size_t>(sb * 8 + sub) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(sb) * 56u;
        acc0 += iq1m_win_dot<EvictFirst>(w0 + off, sub, grid_ptr, a, dx);
        acc1 += iq1m_win_dot<EvictFirst>(w1 + off, sub, grid_ptr, a, dx);
    }

    finish_row2_lanes8(0xFFu << (group * 8), sub, acc0, acc1, yslot, row0, live1);
}

/* Fused GLU IQ1_M: 128 threads/CTA (4 warps), LanesPerRow=8, 16 rows/CTA. */
template <bool EvictFirst>
__global__ void __launch_bounds__(128, 8)
expert_iq1m_glu(const unsigned char *__restrict__ w_stack,
                const unsigned char *__restrict__ gate_stack,
                const int32_t *__restrict__ ids,
                const unsigned char *__restrict__ x_q8,
                const uint32_t *__restrict__ grid_ptr,
                float *__restrict__ y,
                int rows, int n_sb, int n_expert, int y_slot_stride,
                const int32_t *__restrict__ out_slots, int y_slots) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane >> 3;
    const int sub = lane & 7;
    const int row = static_cast<int>(blockIdx.x) * 16 + warp * 4 + group;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0 && row < rows) {
            yslot[row] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if (row >= rows) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_sb) * 56u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row)) * row_bytes;
    const unsigned char *w_row = w_stack + expert_off;
    const unsigned char *g_row = gate_stack + expert_off;

    float acc = 0.0f;
    float gate_acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char *act = x_q8 + static_cast<size_t>(sb * 8 + sub) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(sb) * 56u;
        acc += iq1m_win_dot<EvictFirst>(w_row + off, sub, grid_ptr, a, dx);
        gate_acc += iq1m_win_dot<EvictFirst>(g_row + off, sub, grid_ptr, a, dx);
    }

    finish_row<8, true>(0xFFu << (group * 8), sub, acc, gate_acc, yslot, row);
}

__device__ __forceinline__ uint32_t unpack_ksigns7(uint32_t v7) {
    const uint32_t v = v7 & 0x7Fu;
    const uint32_t s = v | ((static_cast<uint32_t>(__popc(static_cast<int>(v))) & 1u) << 7);
    return s * 0x01010101u;
}

/* Negates each packed byte of g where the matching low-nibble bit of nib is set.
 * Callers require every byte of g in [1, 255] so (~byte) + 1 cannot carry across bytes. */
__device__ __forceinline__ int apply_signs4(uint32_t g, uint32_t nib) {
    const uint32_t b = ((nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = b * 0xFFu;
    return static_cast<int>((g ^ m) + b);
}

template <bool EvictFirst>
__device__ __forceinline__ float iq2xxs_win_dot(const unsigned char *blk, int sub8,
                                                const uint2 *__restrict__ grid_ptr,
                                                const int (&a)[8], float dx) {
    const float d = half_at(blk);
    const uint32_t q2 = fifi_matvec::u32_align2_ldg_opt(blk + 2 + 8 * sub8, EvictFirst);
    const uint32_t aux32 = fifi_matvec::u32_align2_ldg_opt(blk + 6 + 8 * sub8, EvictFirst);
    uint2 gp[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        gp[l] = __ldg(&grid_ptr[(q2 >> (8 * l)) & 0xFFu]);
    }
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t signs = unpack_ksigns7(aux32 >> (7 * l));
        const uint32_t s0 = __vcmpne4(signs & 0x08040201u, 0u);
        const uint32_t s1 = __vcmpne4(signs & 0x80402010u, 0u);
        const int g0 = static_cast<int>(__vsub4(gp[l].x ^ s0, s0));
        const int g1 = static_cast<int>(__vsub4(gp[l].y ^ s1, s1));
        sumi = __dp4a(g0, a[2 * l], sumi);
        sumi = __dp4a(g1, a[2 * l + 1], sumi);
    }
    const int ls = static_cast<int>((aux32 >> 27) | 1u);
    return (0.125f * d * dx) * static_cast<float>(sumi * ls);
}

template <bool HasGate, int Threads, int MinBlocks, bool EvictFirst>
__global__ void __launch_bounds__(Threads, MinBlocks)
expert_iq2xxs(const unsigned char *__restrict__ w_stack,
              const unsigned char *__restrict__ gate_stack,
              const int32_t *__restrict__ ids,
              const unsigned char *__restrict__ x_q8,
              const uint2 *__restrict__ grid_ptr,
              float *__restrict__ y,
              int rows, int n_sb, int n_expert, int x_per_slot,
              size_t x_row_bytes, int y_slot_stride,
              const int32_t *__restrict__ out_slots, int y_slots) {
    constexpr int kRowsPerCta = (Threads / 32) * 4;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane >> 3;
    const int sub = lane & 7;
    const int row = static_cast<int>(blockIdx.x) * kRowsPerCta + warp * 4 + group;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0 && row < rows) {
            yslot[row] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if (row >= rows) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_sb) * 66u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row)) * row_bytes;
    const unsigned char *w_row = w_stack + expert_off;
    const unsigned char *g_row = HasGate ? (gate_stack + expert_off) : nullptr;
    const unsigned char *x_base =
        x_q8 + (x_per_slot ? static_cast<size_t>(out_slot) * x_row_bytes : 0u);

    float acc = 0.0f;
    float gate_acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char *act = x_base + static_cast<size_t>(sb * 8 + sub) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(sb) * 66u;
        acc += iq2xxs_win_dot<EvictFirst>(w_row + off, sub, grid_ptr, a, dx);
        if constexpr (HasGate) {
            gate_acc += iq2xxs_win_dot<EvictFirst>(g_row + off, sub, grid_ptr, a, dx);
        }
    }

    finish_row<8, HasGate>(0xFFu << (group * 8), sub, acc, gate_acc, yslot, row);
}

template <bool EvictFirst>
__device__ __forceinline__ float iq2xs_win_dot(const unsigned char *blk, int sub8,
                                               const uint2 *__restrict__ grid_ptr,
                                               const int (&a)[8], float dx) {
    const float d = half_at(blk);
    const uint32_t v0 = fifi_matvec::u32_align2_ldg_opt(blk + 2 + 8 * sub8, EvictFirst);
    const uint32_t v1 = fifi_matvec::u32_align2_ldg_opt(blk + 6 + 8 * sub8, EvictFirst);
    const uint32_t sc = static_cast<uint32_t>(__ldg(&blk[66 + sub8]));
    const int ls0 = static_cast<int>(2u * (sc & 0x0Fu) + 1u);
    const int ls1 = static_cast<int>(2u * (sc >> 4) + 1u);
    uint2 gp[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t u16 = ((l < 2 ? v0 : v1) >> (16 * (l & 1))) & 0xFFFFu;
        gp[l] = __ldg(&grid_ptr[u16 & 0x1FFu]);
    }
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t u16 = ((l < 2 ? v0 : v1) >> (16 * (l & 1))) & 0xFFFFu;
        const uint32_t signs = unpack_ksigns7(u16 >> 9);
        const uint32_t s0 = __vcmpne4(signs & 0x08040201u, 0u);
        const uint32_t s1 = __vcmpne4(signs & 0x80402010u, 0u);
        const int g0 = static_cast<int>(__vsub4(gp[l].x ^ s0, s0));
        const int g1 = static_cast<int>(__vsub4(gp[l].y ^ s1, s1));
        if (l < 2) {
            sumi0 = __dp4a(g0, a[2 * l], sumi0);
            sumi0 = __dp4a(g1, a[2 * l + 1], sumi0);
        } else {
            sumi1 = __dp4a(g0, a[2 * l], sumi1);
            sumi1 = __dp4a(g1, a[2 * l + 1], sumi1);
        }
    }
    return (0.125f * d * dx) * static_cast<float>(sumi0 * ls0 + sumi1 * ls1);
}

/* Plain IQ2_XS: 64 threads/CTA (2 warps), LanesPerRow=8, 2 sequential rows/thread (16 rows/CTA). */
template <bool EvictFirst>
__global__ void __launch_bounds__(64, 16)
expert_iq2xs_plain(const unsigned char *__restrict__ w_stack,
                   const int32_t *__restrict__ ids,
                   const unsigned char *__restrict__ x_q8,
                   const uint2 *__restrict__ grid_ptr,
                   float *__restrict__ y,
                   int rows, int n_sb, int n_expert, int x_per_slot,
                   size_t x_row_bytes, int y_slot_stride,
                   const int32_t *__restrict__ out_slots, int y_slots) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane >> 3;
    const int sub = lane & 7;
    const int row0 = static_cast<int>(blockIdx.x) * 16 + (warp * 4 + group) * 2;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0) {
            if (row0 < rows) {
                yslot[row0] = __int_as_float(0x7fc00000);
            }
            if (row0 + 1 < rows) {
                yslot[row0 + 1] = __int_as_float(0x7fc00000);
            }
        }
        return;
    }
    if (row0 >= rows) {
        return;
    }
    const bool live1 = (row0 + 1 < rows);

    const size_t row_bytes = static_cast<size_t>(n_sb) * 74u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row0)) * row_bytes;
    const unsigned char *w0 = w_stack + expert_off;
    const unsigned char *w1 = live1 ? (w0 + row_bytes) : w0;
    const unsigned char *x_base =
        x_q8 + (x_per_slot ? static_cast<size_t>(out_slot) * x_row_bytes : 0u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char *act = x_base + static_cast<size_t>(sb * 8 + sub) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(sb) * 74u;
        acc0 += iq2xs_win_dot<EvictFirst>(w0 + off, sub, grid_ptr, a, dx);
        acc1 += iq2xs_win_dot<EvictFirst>(w1 + off, sub, grid_ptr, a, dx);
    }

    finish_row2_lanes8(0xFFu << (group * 8), sub, acc0, acc1, yslot, row0, live1);
}

/* Fused GLU IQ2_XS: 128 threads/CTA (4 warps), LanesPerRow=8, 16 rows/CTA. */
template <bool EvictFirst>
__global__ void __launch_bounds__(128, 8)
expert_iq2xs_glu(const unsigned char *__restrict__ w_stack,
                 const unsigned char *__restrict__ gate_stack,
                 const int32_t *__restrict__ ids,
                 const unsigned char *__restrict__ x_q8,
                 const uint2 *__restrict__ grid_ptr,
                 float *__restrict__ y,
                 int rows, int n_sb, int n_expert, int y_slot_stride,
                 const int32_t *__restrict__ out_slots, int y_slots) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane >> 3;
    const int sub = lane & 7;
    const int row = static_cast<int>(blockIdx.x) * 16 + warp * 4 + group;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0 && row < rows) {
            yslot[row] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if (row >= rows) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_sb) * 74u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row)) * row_bytes;
    const unsigned char *w_row = w_stack + expert_off;
    const unsigned char *g_row = gate_stack + expert_off;

    float acc = 0.0f;
    float gate_acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char *act = x_q8 + static_cast<size_t>(sb * 8 + sub) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(sb) * 74u;
        acc += iq2xs_win_dot<EvictFirst>(w_row + off, sub, grid_ptr, a, dx);
        gate_acc += iq2xs_win_dot<EvictFirst>(g_row + off, sub, grid_ptr, a, dx);
    }

    finish_row<8, true>(0xFFu << (group * 8), sub, acc, gate_acc, yslot, row);
}

template <bool EvictFirst>
__device__ __forceinline__ float iq2s_win_dot(const unsigned char *blk, int sub8,
                                              const uint2 *__restrict__ grid_ptr,
                                              const int (&a)[8], float dx) {
    const float d = half_at(blk);
    const uint32_t qs = fifi_matvec::u32_align2_ldg_opt(blk + 2 + 4 * sub8, EvictFirst);
    const uint32_t signs_w = fifi_matvec::u32_align2_ldg_opt(blk + 34 + 4 * sub8, EvictFirst);
    const uint32_t qh = static_cast<uint32_t>(__ldg(&blk[66 + sub8]));
    const uint32_t sc = static_cast<uint32_t>(__ldg(&blk[74 + sub8]));
    const int ls0 = static_cast<int>(2u * (sc & 0x0Fu) + 1u);
    const int ls1 = static_cast<int>(2u * (sc >> 4) + 1u);
    uint2 gp[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx = ((qs >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
        gp[l] = __ldg(&grid_ptr[idx]);
    }
    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t sb_byte = (signs_w >> (8 * l)) & 0xFFu;
        const uint32_t s0 = __vcmpne4(((sb_byte & 0x03u) << 7) | ((sb_byte & 0x0Cu) << 21), 0u);
        const uint32_t s1 = __vcmpne4(((sb_byte & 0x30u) << 3) | ((sb_byte & 0xC0u) << 17), 0u);
        const int g0 = static_cast<int>(__vsub4(gp[l].x ^ s0, s0));
        const int g1 = static_cast<int>(__vsub4(gp[l].y ^ s1, s1));
        if (l < 2) {
            sumi0 = __dp4a(g0, a[2 * l], sumi0);
            sumi0 = __dp4a(g1, a[2 * l + 1], sumi0);
        } else {
            sumi1 = __dp4a(g0, a[2 * l], sumi1);
            sumi1 = __dp4a(g1, a[2 * l + 1], sumi1);
        }
    }
    return (0.125f * d * dx) * static_cast<float>(sumi0 * ls0 + sumi1 * ls1);
}

/* Plain IQ2_S: 64 threads/CTA (2 warps), LanesPerRow=8, 2 sequential rows/thread (16 rows/CTA). */
template <bool EvictFirst>
__global__ void __launch_bounds__(64, 16)
expert_iq2s_plain(const unsigned char *__restrict__ w_stack,
                  const int32_t *__restrict__ ids,
                  const unsigned char *__restrict__ x_q8,
                  const uint2 *__restrict__ grid_ptr,
                  float *__restrict__ y,
                  int rows, int n_sb, int n_expert, int x_per_slot,
                  size_t x_row_bytes, int y_slot_stride,
                  const int32_t *__restrict__ out_slots, int y_slots) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane >> 3;
    const int sub = lane & 7;
    const int row0 = static_cast<int>(blockIdx.x) * 16 + (warp * 4 + group) * 2;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0) {
            if (row0 < rows) {
                yslot[row0] = __int_as_float(0x7fc00000);
            }
            if (row0 + 1 < rows) {
                yslot[row0 + 1] = __int_as_float(0x7fc00000);
            }
        }
        return;
    }
    if (row0 >= rows) {
        return;
    }
    const bool live1 = (row0 + 1 < rows);

    const size_t row_bytes = static_cast<size_t>(n_sb) * 82u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row0)) * row_bytes;
    const unsigned char *w0 = w_stack + expert_off;
    const unsigned char *w1 = live1 ? (w0 + row_bytes) : w0;
    const unsigned char *x_base =
        x_q8 + (x_per_slot ? static_cast<size_t>(out_slot) * x_row_bytes : 0u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char *act = x_base + static_cast<size_t>(sb * 8 + sub) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(sb) * 82u;
        acc0 += iq2s_win_dot<EvictFirst>(w0 + off, sub, grid_ptr, a, dx);
        acc1 += iq2s_win_dot<EvictFirst>(w1 + off, sub, grid_ptr, a, dx);
    }

    finish_row2_lanes8(0xFFu << (group * 8), sub, acc0, acc1, yslot, row0, live1);
}

/* Fused GLU IQ2_S: 128 threads/CTA (4 warps), LanesPerRow=8, 16 rows/CTA. */
template <bool EvictFirst>
__global__ void __launch_bounds__(128, 8)
expert_iq2s_glu(const unsigned char *__restrict__ w_stack,
                const unsigned char *__restrict__ gate_stack,
                const int32_t *__restrict__ ids,
                const unsigned char *__restrict__ x_q8,
                const uint2 *__restrict__ grid_ptr,
                float *__restrict__ y,
                int rows, int n_sb, int n_expert, int y_slot_stride,
                const int32_t *__restrict__ out_slots, int y_slots) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane >> 3;
    const int sub = lane & 7;
    const int row = static_cast<int>(blockIdx.x) * 16 + warp * 4 + group;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0 && row < rows) {
            yslot[row] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if (row >= rows) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_sb) * 82u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row)) * row_bytes;
    const unsigned char *w_row = w_stack + expert_off;
    const unsigned char *g_row = gate_stack + expert_off;

    float acc = 0.0f;
    float gate_acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char *act = x_q8 + static_cast<size_t>(sb * 8 + sub) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(sb) * 82u;
        acc += iq2s_win_dot<EvictFirst>(w_row + off, sub, grid_ptr, a, dx);
        gate_acc += iq2s_win_dot<EvictFirst>(g_row + off, sub, grid_ptr, a, dx);
    }

    finish_row<8, true>(0xFFu << (group * 8), sub, acc, gate_acc, yslot, row);
}

template <bool EvictFirst>
__device__ __forceinline__ float iq4xs_win_dot(const unsigned char *blk, int sub8,
                                               const int (&a)[8], float dx) {
    const float d = half_at(blk);
    const uint32_t scales_h =
        static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t *>(blk + 2)));
    const uint32_t sc_l = static_cast<uint32_t>(__ldg(&blk[4 + (sub8 >> 1)]));
    const uint32_t lo = (sc_l >> (4 * (sub8 & 1))) & 0x0Fu;
    const uint32_t hi = (scales_h >> (2 * sub8)) & 3u;
    const int ls = static_cast<int>(lo | (hi << 4)) - 32;
    const float dl = d * static_cast<float>(ls);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        /* IQ4_XS super-block size is 136 bytes (136 % 4 == 0), so blk + 8 + 16 * sub8 + 4 * i
         * stays 4-byte aligned whenever w_stack is 4-byte aligned. */
        const int2 v = iq4nl_lookup8(fifi_matvec::ld_u32_ldg_opt(
            reinterpret_cast<const uint32_t *>(blk + 8 + 16 * sub8 + 4 * i), EvictFirst));
        sumi = __dp4a(v.x, a[i], sumi);
        sumi = __dp4a(v.y, a[4 + i], sumi);
    }
    return (dl * dx) * static_cast<float>(sumi);
}

template <bool HasGate, int Threads, int MinBlocks, bool EvictFirst>
__global__ void __launch_bounds__(Threads, MinBlocks)
expert_iq4xs(const unsigned char *__restrict__ w_stack,
             const unsigned char *__restrict__ gate_stack,
             const int32_t *__restrict__ ids,
             const unsigned char *__restrict__ x_q8,
             float *__restrict__ y,
             int rows, int n_sb, int n_expert, int x_per_slot,
             size_t x_row_bytes, int y_slot_stride,
             const int32_t *__restrict__ out_slots, int y_slots) {
    constexpr int kRowsPerCta = (Threads / 32) * 4;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane >> 3;
    const int sub = lane & 7;
    const int row = static_cast<int>(blockIdx.x) * kRowsPerCta + warp * 4 + group;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0 && row < rows) {
            yslot[row] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if (row >= rows) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_sb) * 136u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row)) * row_bytes;
    const unsigned char *w_row = w_stack + expert_off;
    const unsigned char *g_row = HasGate ? (gate_stack + expert_off) : nullptr;
    const unsigned char *x_base =
        x_q8 + (x_per_slot ? static_cast<size_t>(out_slot) * x_row_bytes : 0u);

    float acc = 0.0f;
    float gate_acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char *act = x_base + static_cast<size_t>(sb * 8 + sub) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(sb) * 136u;
        acc += iq4xs_win_dot<EvictFirst>(w_row + off, sub, a, dx);
        if constexpr (HasGate) {
            gate_acc += iq4xs_win_dot<EvictFirst>(g_row + off, sub, a, dx);
        }
    }

    finish_row<8, HasGate>(0xFFu << (group * 8), sub, acc, gate_acc, yslot, row);
}

template <bool EvictFirst>
__device__ __forceinline__ float iq3xxs_win_dot(const unsigned char *blk, int sub8,
                                                const uint32_t *__restrict__ grid_ptr,
                                                const int (&a)[8], float dx) {
    const float d = half_at(blk);
    uint32_t q0, q1;
    fifi_matvec::load_u32x2_align2_ldg_opt(blk + 2 + 8 * sub8, q0, q1, EvictFirst);
    const uint32_t aux32 = fifi_matvec::u32_align2_ldg_opt(blk + 66 + 4 * sub8, EvictFirst);
    uint2 gp[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx_pair = (l < 2 ? q0 : q1) >> (16 * (l & 1));
        gp[l].x = __ldg(&grid_ptr[idx_pair & 0xFFu]);
        gp[l].y = __ldg(&grid_ptr[(idx_pair >> 8) & 0xFFu]);
    }
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t v = (aux32 >> (7 * l)) & 0x7Fu;
        const uint32_t sg = v | ((static_cast<uint32_t>(__popc(static_cast<int>(v))) & 1u) << 7);
        const int g0 = apply_signs4(gp[l].x, sg);
        const int g1 = apply_signs4(gp[l].y, sg >> 4);
        sumi = __dp4a(g0, a[2 * l], sumi);
        sumi = __dp4a(g1, a[2 * l + 1], sumi);
    }
    const int ls = static_cast<int>((aux32 >> 27) | 1u);
    return (0.25f * d * dx) * static_cast<float>(sumi * ls);
}

template <bool HasGate, int Threads, int MinBlocks, bool EvictFirst>
__global__ void __launch_bounds__(Threads, MinBlocks)
expert_iq3xxs(const unsigned char *__restrict__ w_stack,
              const unsigned char *__restrict__ gate_stack,
              const int32_t *__restrict__ ids,
              const unsigned char *__restrict__ x_q8,
              const uint32_t *__restrict__ grid_ptr,
              float *__restrict__ y,
              int rows, int n_sb, int n_expert, int x_per_slot,
              size_t x_row_bytes, int y_slot_stride,
              const int32_t *__restrict__ out_slots, int y_slots) {
    constexpr int kRowsPerCta = (Threads / 32) * 4;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane >> 3;
    const int sub = lane & 7;
    const int row = static_cast<int>(blockIdx.x) * kRowsPerCta + warp * 4 + group;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0 && row < rows) {
            yslot[row] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if (row >= rows) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_sb) * 98u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row)) * row_bytes;
    const unsigned char *w_row = w_stack + expert_off;
    const unsigned char *g_row = HasGate ? (gate_stack + expert_off) : nullptr;
    const unsigned char *x_base =
        x_q8 + (x_per_slot ? static_cast<size_t>(out_slot) * x_row_bytes : 0u);

    float acc = 0.0f;
    float gate_acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char *act = x_base + static_cast<size_t>(sb * 8 + sub) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(sb) * 98u;
        acc += iq3xxs_win_dot<EvictFirst>(w_row + off, sub, grid_ptr, a, dx);
        if constexpr (HasGate) {
            gate_acc += iq3xxs_win_dot<EvictFirst>(g_row + off, sub, grid_ptr, a, dx);
        }
    }

    finish_row<8, HasGate>(0xFFu << (group * 8), sub, acc, gate_acc, yslot, row);
}

struct Iq3sWinRaw {
    float d;
    uint32_t q0;
    uint32_t q1;
    uint32_t qh;
    uint32_t signs_w;
    int ls;
};

template <bool EvictFirst>
__device__ __forceinline__ Iq3sWinRaw iq3s_load_raw(const unsigned char *blk, int sub8) {
    Iq3sWinRaw r;
    r.d = half_at(blk);
    fifi_matvec::load_u32x2_align2_ldg_opt(blk + 2 + 8 * sub8, r.q0, r.q1, EvictFirst);
    r.qh = static_cast<uint32_t>(__ldg(&blk[66 + sub8]));
    r.signs_w = fifi_matvec::u32_align2_ldg_opt(blk + 74 + 4 * sub8, EvictFirst);
    const uint32_t sc_byte = static_cast<uint32_t>(__ldg(&blk[106 + (sub8 >> 1)]));
    r.ls = static_cast<int>(2u * ((sc_byte >> (4 * (sub8 & 1))) & 0x0Fu) + 1u);
    return r;
}

__device__ __forceinline__ float iq3s_dot_raw(const Iq3sWinRaw &r,
                                              const uint32_t *__restrict__ grid_ptr,
                                              const int (&a)[8], float dx) {
    uint2 gp[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx_pair = (l < 2 ? r.q0 : r.q1) >> (16 * (l & 1));
        const uint32_t i1 = (idx_pair & 0xFFu) | ((r.qh << (8 - 2 * l)) & 256u);
        const uint32_t i2 = ((idx_pair >> 8) & 0xFFu) | ((r.qh << (7 - 2 * l)) & 256u);
        gp[l].x = __ldg(&grid_ptr[i1]);
        gp[l].y = __ldg(&grid_ptr[i2]);
    }
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int g0 = apply_signs4(gp[l].x, r.signs_w >> (8 * l));
        const int g1 = apply_signs4(gp[l].y, r.signs_w >> (8 * l + 4));
        sumi = __dp4a(g0, a[2 * l], sumi);
        sumi = __dp4a(g1, a[2 * l + 1], sumi);
    }
    return (r.d * dx) * static_cast<float>(sumi * r.ls);
}

/* Plain IQ3_S: 64 threads/CTA (2 warps), LanesPerRow=8, 2 sequential rows/thread (16 rows/CTA). */
template <bool EvictFirst>
__global__ void __launch_bounds__(64, 16)
expert_iq3s_plain(const unsigned char *__restrict__ w_stack,
                  const int32_t *__restrict__ ids,
                  const unsigned char *__restrict__ x_q8,
                  const uint32_t *__restrict__ grid_ptr,
                  float *__restrict__ y,
                  int rows, int n_sb, int n_expert, int x_per_slot,
                  size_t x_row_bytes, int y_slot_stride,
                  const int32_t *__restrict__ out_slots, int y_slots) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane >> 3;
    const int sub = lane & 7;
    const int row0 = static_cast<int>(blockIdx.x) * 16 + (warp * 4 + group) * 2;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0) {
            if (row0 < rows) {
                yslot[row0] = __int_as_float(0x7fc00000);
            }
            if (row0 + 1 < rows) {
                yslot[row0 + 1] = __int_as_float(0x7fc00000);
            }
        }
        return;
    }
    if (row0 >= rows) {
        return;
    }
    const bool live1 = (row0 + 1 < rows);

    const size_t row_bytes = static_cast<size_t>(n_sb) * 110u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row0)) * row_bytes;
    const unsigned char *w0 = w_stack + expert_off;
    const unsigned char *w1 = live1 ? (w0 + row_bytes) : w0;
    const unsigned char *x_base =
        x_q8 + (x_per_slot ? static_cast<size_t>(out_slot) * x_row_bytes : 0u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char *act = x_base + static_cast<size_t>(sb * 8 + sub) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(sb) * 110u;
        const Iq3sWinRaw r0 = iq3s_load_raw<EvictFirst>(w0 + off, sub);
        const Iq3sWinRaw r1 = iq3s_load_raw<EvictFirst>(w1 + off, sub);
        acc0 += iq3s_dot_raw(r0, grid_ptr, a, dx);
        acc1 += iq3s_dot_raw(r1, grid_ptr, a, dx);
    }

    finish_row2_lanes8(0xFFu << (group * 8), sub, acc0, acc1, yslot, row0, live1);
}

/* Fused GLU IQ3_S: 128 threads/CTA (4 warps), LanesPerRow=8, 16 rows/CTA. */
template <bool EvictFirst>
__global__ void __launch_bounds__(128, 8)
expert_iq3s_glu(const unsigned char *__restrict__ w_stack,
                const unsigned char *__restrict__ gate_stack,
                const int32_t *__restrict__ ids,
                const unsigned char *__restrict__ x_q8,
                const uint32_t *__restrict__ grid_ptr,
                float *__restrict__ y,
                int rows, int n_sb, int n_expert, int y_slot_stride,
                const int32_t *__restrict__ out_slots, int y_slots) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int group = lane >> 3;
    const int sub = lane & 7;
    const int row = static_cast<int>(blockIdx.x) * 16 + warp * 4 + group;
    const int slot = static_cast<int>(blockIdx.y);
    const int out_slot = resolve_out_slot(out_slots, slot, y_slots);
    if (out_slot < 0) {
        return;
    }
    const uint32_t id = static_cast<uint32_t>(ids[slot]);
    float *yslot = y + static_cast<size_t>(out_slot) * static_cast<size_t>(y_slot_stride);

    if (id >= static_cast<uint32_t>(n_expert)) {
        if (sub == 0 && row < rows) {
            yslot[row] = __int_as_float(0x7fc00000);
        }
        return;
    }
    if (row >= rows) {
        return;
    }

    const size_t row_bytes = static_cast<size_t>(n_sb) * 110u;
    const size_t expert_off =
        (static_cast<size_t>(id) * static_cast<size_t>(rows) + static_cast<size_t>(row)) * row_bytes;
    const unsigned char *w_row = w_stack + expert_off;
    const unsigned char *g_row = gate_stack + expert_off;

    float acc = 0.0f;
    float gate_acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const unsigned char *act = x_q8 + static_cast<size_t>(sb * 8 + sub) * kXBlock;
        const float dx = half_at(act);
        const int *aq = reinterpret_cast<const int *>(act + 4);
        int a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = __ldg(&aq[i]);
        }
        const size_t off = static_cast<size_t>(sb) * 110u;
        const Iq3sWinRaw rw = iq3s_load_raw<EvictFirst>(w_row + off, sub);
        const Iq3sWinRaw rg = iq3s_load_raw<EvictFirst>(g_row + off, sub);
        acc += iq3s_dot_raw(rw, grid_ptr, a, dx);
        gate_acc += iq3s_dot_raw(rg, grid_ptr, a, dx);
    }

    finish_row<8, true>(0xFFu << (group * 8), sub, acc, gate_acc, yslot, row);
}

/* Dispatch helper for Q3_K, Q4_K, Q5_0, Q6_K, Q8_0: chooses wider sub-warp row sharing only
 * when total active output rows are modest and k divides the wider stride without tail waste. */
template <bool HasGate, bool EvictFirst>
void launch_standard(int type, const unsigned char *w, const unsigned char *g,
                     const int32_t *ids, const unsigned char *x, int x_per_slot,
                     size_t x_row_bytes, float *y, int y_slot_stride,
                     const int32_t *out_slots, int y_slots,
                     int rows, int k, int n_expert, int n_used, cudaStream_t st) {
    const int64_t total_rows = static_cast<int64_t>(rows) * static_cast<int64_t>(n_used);
    auto grid_for = [&](int lanes) {
        const unsigned rows_per_cta = static_cast<unsigned>(4 * (32 / lanes));
        return dim3(1u + static_cast<unsigned>(rows - 1) / rows_per_cta,
                    static_cast<unsigned>(n_used));
    };

    switch (type) {
    case kTypeQ3K: {
        const int n_sb = k / 256;
        if (total_rows <= 4096 && n_sb >= 8 && ((n_sb & 3) == 0)) {
            expert_q3k<HasGate, 32, EvictFirst><<<grid_for(32), 128, 0, st>>>(
                w, g, ids, x, y, rows, n_sb, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                out_slots, y_slots);
        } else if (n_sb >= 2 && ((n_sb & 1) == 0)) {
            expert_q3k<HasGate, 16, EvictFirst><<<grid_for(16), 128, 0, st>>>(
                w, g, ids, x, y, rows, n_sb, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                out_slots, y_slots);
        } else {
            expert_q3k<HasGate, 8, EvictFirst><<<grid_for(8), 128, 0, st>>>(
                w, g, ids, x, y, rows, n_sb, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                out_slots, y_slots);
        }
        break;
    }
    case kTypeQ4K: {
        const int n_sb = k / 256;
        const bool a16 = aligned(w, 16u) && (!HasGate || aligned(g, 16u));
        const bool wide32 = total_rows <= 16384 && n_sb >= 8 && ((n_sb & 3) == 0);
        const bool wide16 = (n_sb & 1) == 0;
        if (wide32) {
            const dim3 grid = grid_for(32);
            if (a16) {
                expert_q4k<HasGate, true, 32, EvictFirst><<<grid, 128, 0, st>>>(
                    w, g, ids, x, y, rows, n_sb, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                    out_slots, y_slots);
            } else {
                expert_q4k<HasGate, false, 32, EvictFirst><<<grid, 128, 0, st>>>(
                    w, g, ids, x, y, rows, n_sb, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                    out_slots, y_slots);
            }
        } else if (wide16) {
            const dim3 grid = grid_for(16);
            if (a16) {
                expert_q4k<HasGate, true, 16, EvictFirst><<<grid, 128, 0, st>>>(
                    w, g, ids, x, y, rows, n_sb, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                    out_slots, y_slots);
            } else {
                expert_q4k<HasGate, false, 16, EvictFirst><<<grid, 128, 0, st>>>(
                    w, g, ids, x, y, rows, n_sb, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                    out_slots, y_slots);
            }
        } else {
            const dim3 grid = grid_for(8);
            if (a16) {
                expert_q4k<HasGate, true, 8, EvictFirst><<<grid, 128, 0, st>>>(
                    w, g, ids, x, y, rows, n_sb, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                    out_slots, y_slots);
            } else {
                expert_q4k<HasGate, false, 8, EvictFirst><<<grid, 128, 0, st>>>(
                    w, g, ids, x, y, rows, n_sb, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                    out_slots, y_slots);
            }
        }
        break;
    }
    case kTypeQ50: {
        const int n_blk = k / 32;
        if (total_rows <= 4096 && n_blk >= 64 && ((n_blk & 31) == 0)) {
            expert_q50<HasGate, 32, EvictFirst><<<grid_for(32), 128, 0, st>>>(
                w, g, ids, x, y, rows, n_blk, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                out_slots, y_slots);
        } else if (total_rows <= 8192 && n_blk >= 32 && ((n_blk & 15) == 0)) {
            expert_q50<HasGate, 16, EvictFirst><<<grid_for(16), 128, 0, st>>>(
                w, g, ids, x, y, rows, n_blk, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                out_slots, y_slots);
        } else {
            expert_q50<HasGate, 8, EvictFirst><<<grid_for(8), 128, 0, st>>>(
                w, g, ids, x, y, rows, n_blk, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                out_slots, y_slots);
        }
        break;
    }
    case kTypeQ6K: {
        const int n_sb = k / 256;
        if (total_rows <= 4096 && n_sb >= 8 && ((n_sb & 3) == 0)) {
            expert_q6k<HasGate, 32, EvictFirst><<<grid_for(32), 128, 0, st>>>(
                w, g, ids, x, y, rows, n_sb, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                out_slots, y_slots);
        } else if (n_sb >= 2 && ((n_sb & 1) == 0)) {
            expert_q6k<HasGate, 16, EvictFirst><<<grid_for(16), 128, 0, st>>>(
                w, g, ids, x, y, rows, n_sb, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                out_slots, y_slots);
        } else {
            expert_q6k<HasGate, 8, EvictFirst><<<grid_for(8), 128, 0, st>>>(
                w, g, ids, x, y, rows, n_sb, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                out_slots, y_slots);
        }
        break;
    }
    case kTypeQ80: {
        const int n_blk = k / 32;
        if (total_rows <= 4096 && n_blk >= 64 && ((n_blk & 31) == 0)) {
            expert_q80<HasGate, 32, EvictFirst><<<grid_for(32), 128, 0, st>>>(
                w, g, ids, x, y, rows, n_blk, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                out_slots, y_slots);
        } else {
            expert_q80<HasGate, 8, EvictFirst><<<grid_for(8), 128, 0, st>>>(
                w, g, ids, x, y, rows, n_blk, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                out_slots, y_slots);
        }
        break;
    }
    default:
        break;
    }
}

template <bool EvictFirst>
void launch_codebook(int type, const unsigned char *w, const unsigned char *g,
                     const int32_t *ids, const unsigned char *x, const void *table,
                     int x_per_slot, size_t x_row_bytes, float *y, int y_slot_stride,
                     const int32_t *out_slots, int y_slots,
                     int rows, int k, int n_expert, int n_used, cudaStream_t st) {
    const dim3 grid8(1u + static_cast<unsigned>(rows - 1) / 8u, static_cast<unsigned>(n_used));
    const dim3 grid16(1u + static_cast<unsigned>(rows - 1) / 16u, static_cast<unsigned>(n_used));
    const bool has_gate = (g != nullptr);

    switch (type) {
    case kTypeIq4Nl:
        if (has_gate) {
            expert_iq4nl<true, 128, 8, EvictFirst><<<grid16, 128, 0, st>>>(
                w, g, ids, x, y, rows, k / 32, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                out_slots, y_slots);
        } else {
            expert_iq4nl<false, 64, 16, EvictFirst><<<grid8, 64, 0, st>>>(
                w, nullptr, ids, x, y, rows, k / 32, n_expert, x_per_slot, x_row_bytes,
                y_slot_stride, out_slots, y_slots);
        }
        break;
    case kTypeQ20:
        if (has_gate) {
            expert_q20<true, 128, 8, EvictFirst><<<grid16, 128, 0, st>>>(
                w, g, ids, x, y, rows, k / 32, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                out_slots, y_slots);
        } else {
            expert_q20<false, 64, 16, EvictFirst><<<grid8, 64, 0, st>>>(
                w, nullptr, ids, x, y, rows, k / 32, n_expert, x_per_slot, x_row_bytes,
                y_slot_stride, out_slots, y_slots);
        }
        break;
    case kTypeIq1S: {
        const auto *grid_ptr = static_cast<const uint32_t *>(table);
        if (has_gate) {
            expert_iq1s_glu<EvictFirst><<<grid16, 128, 0, st>>>(
                w, g, ids, x, grid_ptr, y, rows, k / 256, n_expert, y_slot_stride, out_slots,
                y_slots);
        } else {
            expert_iq1s_plain<EvictFirst><<<grid16, 64, 0, st>>>(
                w, ids, x, grid_ptr, y, rows, k / 256, n_expert, x_per_slot, x_row_bytes,
                y_slot_stride, out_slots, y_slots);
        }
        break;
    }
    case kTypeIq1M: {
        const auto *grid_ptr = static_cast<const uint32_t *>(table);
        if (has_gate) {
            expert_iq1m_glu<EvictFirst><<<grid16, 128, 0, st>>>(
                w, g, ids, x, grid_ptr, y, rows, k / 256, n_expert, y_slot_stride, out_slots,
                y_slots);
        } else {
            expert_iq1m_plain<EvictFirst><<<grid16, 64, 0, st>>>(
                w, ids, x, grid_ptr, y, rows, k / 256, n_expert, x_per_slot, x_row_bytes,
                y_slot_stride, out_slots, y_slots);
        }
        break;
    }
    case kTypeIq2Xxs: {
        const auto *grid_ptr = static_cast<const uint2 *>(table);
        if (has_gate) {
            expert_iq2xxs<true, 128, 8, EvictFirst><<<grid16, 128, 0, st>>>(
                w, g, ids, x, grid_ptr, y, rows, k / 256, n_expert, x_per_slot, x_row_bytes,
                y_slot_stride, out_slots, y_slots);
        } else {
            expert_iq2xxs<false, 64, 16, EvictFirst><<<grid8, 64, 0, st>>>(
                w, nullptr, ids, x, grid_ptr, y, rows, k / 256, n_expert, x_per_slot, x_row_bytes,
                y_slot_stride, out_slots, y_slots);
        }
        break;
    }
    case kTypeIq2Xs: {
        const auto *grid_ptr = static_cast<const uint2 *>(table);
        if (has_gate) {
            expert_iq2xs_glu<EvictFirst><<<grid16, 128, 0, st>>>(
                w, g, ids, x, grid_ptr, y, rows, k / 256, n_expert, y_slot_stride, out_slots,
                y_slots);
        } else {
            expert_iq2xs_plain<EvictFirst><<<grid16, 64, 0, st>>>(
                w, ids, x, grid_ptr, y, rows, k / 256, n_expert, x_per_slot, x_row_bytes,
                y_slot_stride, out_slots, y_slots);
        }
        break;
    }
    case kTypeIq2S: {
        const auto *grid_ptr = static_cast<const uint2 *>(table);
        if (has_gate) {
            expert_iq2s_glu<EvictFirst><<<grid16, 128, 0, st>>>(
                w, g, ids, x, grid_ptr, y, rows, k / 256, n_expert, y_slot_stride, out_slots,
                y_slots);
        } else {
            expert_iq2s_plain<EvictFirst><<<grid16, 64, 0, st>>>(
                w, ids, x, grid_ptr, y, rows, k / 256, n_expert, x_per_slot, x_row_bytes,
                y_slot_stride, out_slots, y_slots);
        }
        break;
    }
    case kTypeIq3Xxs: {
        const auto *grid_ptr = static_cast<const uint32_t *>(table);
        if (has_gate) {
            expert_iq3xxs<true, 128, 8, EvictFirst><<<grid16, 128, 0, st>>>(
                w, g, ids, x, grid_ptr, y, rows, k / 256, n_expert, x_per_slot, x_row_bytes,
                y_slot_stride, out_slots, y_slots);
        } else {
            expert_iq3xxs<false, 64, 16, EvictFirst><<<grid8, 64, 0, st>>>(
                w, nullptr, ids, x, grid_ptr, y, rows, k / 256, n_expert, x_per_slot, x_row_bytes,
                y_slot_stride, out_slots, y_slots);
        }
        break;
    }
    case kTypeIq3S: {
        const auto *grid_ptr = static_cast<const uint32_t *>(table);
        if (has_gate) {
            expert_iq3s_glu<EvictFirst><<<grid16, 128, 0, st>>>(
                w, g, ids, x, grid_ptr, y, rows, k / 256, n_expert, y_slot_stride, out_slots,
                y_slots);
        } else {
            expert_iq3s_plain<EvictFirst><<<grid16, 64, 0, st>>>(
                w, ids, x, grid_ptr, y, rows, k / 256, n_expert, x_per_slot, x_row_bytes,
                y_slot_stride, out_slots, y_slots);
        }
        break;
    }
    case kTypeIq4Xs:
        if (has_gate) {
            expert_iq4xs<true, 128, 8, EvictFirst><<<grid16, 128, 0, st>>>(
                w, g, ids, x, y, rows, k / 256, n_expert, x_per_slot, x_row_bytes, y_slot_stride,
                out_slots, y_slots);
        } else {
            expert_iq4xs<false, 64, 16, EvictFirst><<<grid8, 64, 0, st>>>(
                w, nullptr, ids, x, y, rows, k / 256, n_expert, x_per_slot, x_row_bytes,
                y_slot_stride, out_slots, y_slots);
        }
        break;
    default:
        break;
    }
}

}  // namespace

extern "C" int inference_cuda_matvec_expert_q_launch(
    const inference_cuda_matvec_expert_q_args *args, size_t table_bytes, size_t x_row_bytes,
    void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (args == NULL || stream == NULL || args->reserved != 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const TypeLayout layout = type_layout(args->type);
        const int k = args->k;
        const int rows = args->rows;
        const int n_expert = args->n_expert;
        const int n_used = args->n_used;
        const int per_slot = args->x_per_slot;
        const int y_slot_stride = args->y_slot_stride;
        if (layout.block_values == 0 || args->w_stack == NULL || args->ids == NULL ||
            args->x_q8 == NULL || args->y == NULL || k <= 0 || k % layout.block_values != 0 ||
            rows < 1 || n_expert < 1 || n_used < 1 || n_used > kMaxUsed || n_used > n_expert ||
            (per_slot != 0 && per_slot != 1) || y_slot_stride < rows ||
            !aligned(args->w_stack, 4u) || !aligned(args->ids, 4u) || !aligned(args->x_q8, 4u) ||
            !aligned(args->y, 4u)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        size_t y_total = 0u;
        if (!resolve_y_slots(args->out_slots, args->y_slots, n_used, &y_total)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (layout.table_bytes == 0u) {
            if (args->table != NULL || table_bytes != 0u) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
        } else {
            if (args->table == NULL || table_bytes != layout.table_bytes ||
                !aligned(args->table, layout.table_align)) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
        }
        const size_t min_x_row = static_cast<size_t>(k / 32) * kXBlock;
        if (x_row_bytes < min_x_row || (x_row_bytes & 3u) != 0u) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }

        size_t row_bytes = 0u;
        size_t total_rows = 0u;
        size_t w_bytes = 0u;
        size_t x_bytes = 0u;
        size_t y_stride_span = 0u;
        size_t y_elems = 0u;
        size_t y_bytes = 0u;
        const size_t ids_bytes = static_cast<size_t>(n_used) * sizeof(int32_t);
        if (mul_overflow(static_cast<size_t>(k / layout.block_values), layout.block_bytes,
                         &row_bytes) ||
            mul_overflow(static_cast<size_t>(n_expert), static_cast<size_t>(rows), &total_rows) ||
            mul_overflow(total_rows, row_bytes, &w_bytes) ||
            mul_overflow(x_row_bytes, static_cast<size_t>(per_slot ? y_total : 1u), &x_bytes) ||
            mul_overflow(static_cast<size_t>(y_total - 1u), static_cast<size_t>(y_slot_stride),
                         &y_stride_span) ||
            y_stride_span > SIZE_MAX - static_cast<size_t>(rows) ||
            ((y_elems = y_stride_span + static_cast<size_t>(rows)), false) ||
            mul_overflow(y_elems, sizeof(float), &y_bytes)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }

        if (!range_ok(args->w_stack, w_bytes) || !range_ok(args->ids, ids_bytes) ||
            !range_ok(args->x_q8, x_bytes) || !range_ok(args->y, y_bytes) ||
            !apart(args->y, y_bytes, args->w_stack, w_bytes) ||
            !apart(args->y, y_bytes, args->ids, ids_bytes) ||
            !apart(args->y, y_bytes, args->x_q8, x_bytes) ||
            (args->out_slots != NULL &&
             (!range_ok(args->out_slots, ids_bytes) ||
              !apart(args->y, y_bytes, args->out_slots, ids_bytes)))) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (args->glu_gate != NULL) {
            if (per_slot != 0 || !aligned(args->glu_gate, 4u) ||
                !range_ok(args->glu_gate, w_bytes) ||
                !apart(args->y, y_bytes, args->glu_gate, w_bytes)) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
        }
        if (table_bytes > 0u) {
            if (!range_ok(args->table, table_bytes) ||
                !apart(args->y, y_bytes, args->table, table_bytes)) {
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
        }

        const auto *w = static_cast<const unsigned char *>(args->w_stack);
        const auto *g = static_cast<const unsigned char *>(args->glu_gate);
        const auto *ids = static_cast<const int32_t *>(args->ids);
        const auto *x = static_cast<const unsigned char *>(args->x_q8);
        const auto *out_slots = static_cast<const int32_t *>(args->out_slots);
        const int y_slots = static_cast<int>(y_total);
        const auto st = static_cast<cudaStream_t>(stream);
        const bool evict_first = fifi_matvec::matvec_weight_evict_first_enabled();

        if (args->type == kTypeQ3K || args->type == kTypeQ4K || args->type == kTypeQ50 ||
            args->type == kTypeQ6K || args->type == kTypeQ80) {
            if (g != nullptr) {
                if (evict_first) {
                    launch_standard<true, true>(args->type, w, g, ids, x, per_slot, x_row_bytes,
                                                args->y, y_slot_stride, out_slots, y_slots, rows, k,
                                                n_expert, n_used, st);
                } else {
                    launch_standard<true, false>(args->type, w, g, ids, x, per_slot, x_row_bytes,
                                                 args->y, y_slot_stride, out_slots, y_slots, rows,
                                                 k, n_expert, n_used, st);
                }
            } else {
                if (evict_first) {
                    launch_standard<false, true>(args->type, w, nullptr, ids, x, per_slot,
                                                 x_row_bytes, args->y, y_slot_stride, out_slots,
                                                 y_slots, rows, k, n_expert, n_used, st);
                } else {
                    launch_standard<false, false>(args->type, w, nullptr, ids, x, per_slot,
                                                  x_row_bytes, args->y, y_slot_stride, out_slots,
                                                  y_slots, rows, k, n_expert, n_used, st);
                }
            }
        } else {
            if (evict_first) {
                launch_codebook<true>(args->type, w, g, ids, x, args->table, per_slot, x_row_bytes,
                                      args->y, y_slot_stride, out_slots, y_slots, rows, k, n_expert,
                                      n_used, st);
            } else {
                launch_codebook<false>(args->type, w, g, ids, x, args->table, per_slot, x_row_bytes,
                                       args->y, y_slot_stride, out_slots, y_slots, rows, k,
                                       n_expert, n_used, st);
            }
        }

        Failure failure;
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
