/*
 * Shared CUDA split-KV decode primitives for resident quantized and float attention kernels.
 *
 * Consolidates the fixed-order GQA warp reductions (G = 4, 8, 16), streaming global loads
 * (`ld.global.cs` u16/u32/v2.u32 with unaligned fallback), and exact 0-ULP register-level
 * int8->f32 byte-perm unpacking previously duplicated across `attn_decode.cu`,
 * `attn_decode_q8.cu`, `attn_decode_q8_paged.cu`, and `kv8_block_table.cu`.
 *
 * Design transfer contract for KVQ / future low-bit formats (Int4G32, Int6G32, NVFP4) and
 * heterogeneous KV caches:
 *   1. GQA tile sizing & register isolation (`attn_q8_peak_part_k<D, kMany, kHadamard, G>`):
 *      - Keep query+V live state (`qv[G][D/128]`) and softmax/output accumulators (`acc_t[G][D/32]`)
 *        in disjoint lexical scopes across a tile of `kPeakTile = 8192 / G` keys so 256-thread
 *        blocks hit <= 128 registers, 0 local-memory spills, and 2 blocks/SM (33.3% occupancy on
 *        sm_86, shared memory <= 42,208 B) uniformly for D in {128, 256} and G in {8, 16}.
 *      - Future D=128 G=16 callers for Int4G32 / Int6G32 / NVFP4 keep the exact same `kPeakTile`,
 *        shared softmax staging (`s_sc[G][257]` -> `s_p[kPeakTile/8][G]` or equivalent), and
 *        `reduce_gqa<G>` reduction order without touching register budget.
 *   2. Streaming packed loads & register unpacking:
 *      - `ld_cs_u32` (32-bit, 4 int8 / 8 int4 / 8 fp4 codes per lane per step for D=128) and
 *        `ld_cs_u2` / `ld_cs_u2_4b` (64-bit, 8 int8 codes per lane per step for D=256) bypass L1
 *        cache pollution during long-context KV scans.
 *      - `unpack4_f32_exact` decodes 4 signed bytes via XOR `0x80808080` + `__byte_perm` into
 *        `0x4B000000` + `-8388736.0f` (`1 FMA` bias add, zero `int2float`, zero bank conflicts).
 *        Future Int4G32 / NVFP4 kernels can stack nibble shift/mask before the same `__byte_perm`
 *        trick (for Int4) or LUT/bit-unpack while sharing `load_code<D>` / `ld_cs_*` and
 *        `reduce_gqa<G>`.
 */
#ifndef INFERENCE_CUDA_RESIDENT_KV_DECODE_PRIMITIVES_CUH
#define INFERENCE_CUDA_RESIDENT_KV_DECODE_PRIMITIVES_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <type_traits>

namespace kv_decode {

__device__ __forceinline__ float warp_max_a(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_sum_a(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float h2f(unsigned short bits) {
    return __half2float(__ushort_as_half(bits));
}

// Reduces four per-lane partial sums (one per query head, G = 4) over the 32 lanes with 6 shuffles
// in fixed order: lane l with (l & 7) == 0 holds the full sum of head
// ((l >> 4) & 1) * 2 + ((l >> 3) & 1).
__device__ __forceinline__ float reduce4(const float (&a)[4], int lane, int &head) {
    const unsigned full = 0xffffffffu;
    const bool h16 = lane & 16, h8 = lane & 8;
    float b[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float keep = h16 ? a[i + 2] : a[i], give = h16 ? a[i] : a[i + 2];
        b[i] = keep + __shfl_xor_sync(full, give, 16);
    }
    const float keep = h8 ? b[1] : b[0], give = h8 ? b[0] : b[1];
    float d = keep + __shfl_xor_sync(full, give, 8);
    d += __shfl_xor_sync(full, d, 4);
    d += __shfl_xor_sync(full, d, 2);
    d += __shfl_xor_sync(full, d, 1);
    head = (h16 ? 2 : 0) + (h8 ? 1 : 0);
    return d;
}

// Reduces eight per-lane partial sums (one per query head, G = 8) over the 32 lanes with 9 shuffles
// in fixed order: lane l with (l & 3) == 0 holds the full sum of head
// ((l >> 4) & 1) * 4 + ((l >> 3) & 1) * 2 + ((l >> 2) & 1).
__device__ __forceinline__ float reduce8(const float (&a)[8], int lane, int &head) {
    const unsigned full = 0xffffffffu;
    const bool h16 = lane & 16, h8 = lane & 8, h4 = lane & 4;
    float b[4], c[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float keep = h16 ? a[i + 4] : a[i], give = h16 ? a[i] : a[i + 4];
        b[i] = keep + __shfl_xor_sync(full, give, 16);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float keep = h8 ? b[i + 2] : b[i], give = h8 ? b[i] : b[i + 2];
        c[i] = keep + __shfl_xor_sync(full, give, 8);
    }
    const float keep = h4 ? c[1] : c[0], give = h4 ? c[0] : c[1];
    float d = keep + __shfl_xor_sync(full, give, 4);
    d += __shfl_xor_sync(full, d, 2);
    d += __shfl_xor_sync(full, d, 1);
    head = (h16 ? 4 : 0) + (h8 ? 2 : 0) + (h4 ? 1 : 0);
    return d;
}

// Reduces sixteen per-lane partial sums (one per query head, G = 16) over the 32 lanes with 16 shuffles
// in fixed order: lane l with (l & 1) == 0 holds the full sum of head
// ((l >> 4) & 1) * 8 + ((l >> 3) & 1) * 4 + ((l >> 2) & 1) * 2 + ((l >> 1) & 1).
__device__ __forceinline__ float reduce16(const float (&a)[16], int lane, int &head) {
    const unsigned full = 0xffffffffu;
    const bool h16 = lane & 16, h8 = lane & 8, h4 = lane & 4, h2 = lane & 2;
    float b[8], c[4], d[2];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float keep = h16 ? a[i + 8] : a[i], give = h16 ? a[i] : a[i + 8];
        b[i] = keep + __shfl_xor_sync(full, give, 16);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float keep = h8 ? b[i + 4] : b[i], give = h8 ? b[i] : b[i + 4];
        c[i] = keep + __shfl_xor_sync(full, give, 8);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float keep = h4 ? c[i + 2] : c[i], give = h4 ? c[i] : c[i + 2];
        d[i] = keep + __shfl_xor_sync(full, give, 4);
    }
    const float keep = h2 ? d[1] : d[0], give = h2 ? d[0] : d[1];
    float e = keep + __shfl_xor_sync(full, give, 2);
    e += __shfl_xor_sync(full, e, 1);
    head = (h16 ? 8 : 0) + (h8 ? 4 : 0) + (h4 ? 2 : 0) + (h2 ? 1 : 0);
    return e;
}

// Dispatches fixed-order warp GQA reduction across G in {4, 8, 16}.
template <int G>
__device__ __forceinline__ float reduce_gqa(const float (&a)[G], int lane, int &head) {
    static_assert(G == 4 || G == 8 || G == 16, "kv_decode::reduce_gqa supports G in {4, 8, 16}");
    if constexpr (G == 4) {
        return reduce4(a, lane, head);
    } else if constexpr (G == 8) {
        return reduce8(a, lane, head);
    } else {
        return reduce16(a, lane, head);
    }
}

// Exact 0-ULP int8x4 -> float32x4 register unpack via XOR sign-flip + __byte_perm into 2^23..2^24.
__device__ __forceinline__ void unpack4_f32_exact(unsigned u_raw, float (&out)[4]) {
    const unsigned magic = 0x4B000000u;
    const float neg_bias = -8388736.0f;
    const unsigned u = u_raw ^ 0x80808080u;
    out[0] = __uint_as_float(__byte_perm(u, magic, 0x7650)) + neg_bias;
    out[1] = __uint_as_float(__byte_perm(u, magic, 0x7651)) + neg_bias;
    out[2] = __uint_as_float(__byte_perm(u, magic, 0x7652)) + neg_bias;
    out[3] = __uint_as_float(__byte_perm(u, magic, 0x7653)) + neg_bias;
}

__device__ __forceinline__ unsigned short ld_cs_u16(const unsigned short *ptr) {
    unsigned short r;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(r) : "l"(ptr));
    return r;
}

__device__ __forceinline__ unsigned int ld_cs_u32(const void *ptr) {
    unsigned int r;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(ptr));
    return r;
}

__device__ __forceinline__ uint2 ld_cs_u2(const void *ptr) {
    uint2 r;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(ptr));
    return r;
}

__device__ __forceinline__ uint2 ld_cs_u2_4b(const signed char *ptr) {
    uint2 r;
    const unsigned int *p = reinterpret_cast<const unsigned int *>(ptr);
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r.x) : "l"(p));
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r.y) : "l"(p + 1));
    return r;
}

template <int D>
using CodeWordT = std::conditional_t<D == 256, uint2, unsigned int>;

template <int D>
__device__ __forceinline__ CodeWordT<D> load_code(const signed char *ptr, bool aligned8) {
    static_assert(D == 128 || D == 256, "kv_decode::load_code supports D in {128, 256}");
    if constexpr (D == 256) {
        return aligned8 ? ld_cs_u2(ptr) : ld_cs_u2_4b(ptr);
    } else {
        return ld_cs_u32(ptr);
    }
}

}  // namespace kv_decode

#endif /* INFERENCE_CUDA_RESIDENT_KV_DECODE_PRIMITIVES_CUH */
