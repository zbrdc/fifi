/*
 * Shared Ampere INT8 Tensor Core Prefill Quantized GEMM backbone.
 *
 * Infrastructure shared by Q4_K, Q8_0, Q5_0, Q6_K, and NVFP4:
 *   - Guarded sm_80+ PTX primitives: cp.async.cg (16B), ldmatrix.shared (x2, x4),
 *     mma.m16n8k32.s8, mma.m16n8k16.s8, mma.m16n8k8.tf32,
 *     st.release.gpu.global.u32 / ld.acquire.gpu.global.u32
 *   - Universal Q8_1 activation quantizer (128-bit loads/stores, strided input,
 *     full FP32 block scale and sum)
 *   - Compile-time unrolled, bank-conflict-free activation async loaders
 *   - Zero-LUT E2M1 nibble and UE4M3 scale decoders (no constant-bank tables)
 *   - Stateless in-kernel 1-hop Stream-K epilogue and strided Split-K reduction
 */
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "l2_policy.cuh"
#include "resident/env_switch.cuh"

namespace gemm_q_ampere {

/* ============================================================================
 * PTX Primitives (Ampere sm_80+; clean no-op stubs for pre-Ampere arch passes)
 * ============================================================================ */

__device__ __forceinline__ uint32_t smem_u32(const void *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
#else
    (void)ptr;
    return 0u;
#endif
}

__device__ __forceinline__ void cp_async_cg_16(void *smem_ptr, const void *gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = smem_u32(smem_ptr);
    const int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst), "l"(gmem_ptr), "r"(src_bytes)
    );
#else
    (void)smem_ptr;
    (void)gmem_ptr;
    (void)pred;
#endif
}

__device__ __forceinline__ uint64_t l2_policy_evict_first() {
    return fifi_l2::evict_first_policy();
}

__device__ __forceinline__ void cp_async_cg_16_evict_first(
        void *smem_ptr, const void *gmem_ptr, bool pred, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = smem_u32(smem_ptr);
    const int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
        :: "r"(dst), "l"(gmem_ptr), "r"(src_bytes), "l"(policy)
    );
#else
    (void)smem_ptr;
    (void)gmem_ptr;
    (void)pred;
    (void)policy;
#endif
}

__device__ __forceinline__ void cp_async_ca_4(void *smem_ptr, const void *gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = smem_u32(smem_ptr);
    const int src_bytes = pred ? 4 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
        :: "r"(dst), "l"(gmem_ptr), "r"(src_bytes)
    );
#else
    (void)smem_ptr;
    (void)gmem_ptr;
    (void)pred;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ void st_release_u32(uint32_t *ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
#else
    (void)ptr;
    (void)val;
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_u32(const uint32_t *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t val;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(val) : "l"(ptr) : "memory");
    return val;
#else
    (void)ptr;
    return 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t &r0, uint32_t &r1,
                                            uint32_t &r2, uint32_t &r3,
                                            const void *smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
#else
    (void)smem_ptr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t &r0, uint32_t &r1,
                                            const void *smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
#else
    (void)smem_ptr;
    r0 = r1 = 0u;
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8(
        int &d0, int &d1, int &d2, int &d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0)
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = d1 = d2 = d3 = 0;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_s8(
        int &d0, int &d1, int &d2, int &d3,
        uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(b0),
          "r"(0), "r"(0), "r"(0), "r"(0)
    );
#else
    (void)a0; (void)a1; (void)b0;
    d0 = d1 = d2 = d3 = 0;
#endif
}

__device__ __forceinline__ uint32_t f32_to_tf32(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    (void)x;
    return 0u;
#endif
}

__device__ __forceinline__ void mma_m16n8k8_tf32_acc(
        float &d0, float &d1, float &d2, float &d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t load_u32_b2(const void *ptr) {
    const uint16_t *p = reinterpret_cast<const uint16_t *>(ptr);
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
}

__device__ __forceinline__ float load_half_b2(const void *ptr) {
    __half h;
    *reinterpret_cast<uint16_t *>(&h) = *reinterpret_cast<const uint16_t *>(ptr);
    return __half2float(h);
}

/* Zero-LUT E2M1 nibble decoder: 4 nibbles in low-4 bits of each byte -> 4 exact signed int8 (2x E2M1). */
__device__ __forceinline__ uint32_t e2m1_nibbles_to_s8x4(uint32_t nib) {
    const uint32_t m = nib & 0x07070707u;
    const uint32_t t = m | (m >> 4);
    const uint32_t sel = __byte_perm(t, 0u, 0x4420u);
    const uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t sgn = (nib & 0x08080808u) >> 3;
    const uint32_t mask = sgn * 0xFFu;
    return __vadd4(mag ^ mask, sgn);
}

/* Exact branchless UE4M3 -> FP32 * 0.5f (cancels the 2x factor in e2m1_nibbles_to_s8x4).
 * Matches GGUF NVFP4: 0x00 and 0x80 -> 0, 0x7F -> 0, 0xFF -> 240.0f (= 480.0 / 2). */
__device__ __forceinline__ float ue4m3_to_fp32_half(uint8_t x) {
    const bool valid = (x != 0u) && (x != 0x7Fu);
    const uint32_t exp = (x >> 3) & 0xFu;
    const uint32_t man = x & 0x7u;
    const float normal = __uint_as_float(((exp + 119u) << 23) | (man << 20));
    const float subn   = static_cast<float>(man) * (1.0f / 1024.0f);
    return valid ? ((exp == 0u) ? subn : normal) : 0.0f;
}

/* ============================================================================
 * Host Helpers (per-device function attributes, occupancy, sizing, alignment)
 * ============================================================================ */

/* L2-aware super-tile CTA rasterization: exact bijection pid in [0, tiles_m * tiles_n) <-> (tm, tn).
 * Groups GROUP_M adjacent M-tiles across all N-tiles so concurrent CTAs share weight rows in L2
 * without tail-group skew when tiles_m is not a multiple of GROUP_M. */
template <int GROUP_M>
__device__ __forceinline__ void swizzle_tile_2d(
        int pid, int tiles_m, int tiles_n, int &tm, int &tn) {
    if constexpr (GROUP_M <= 1) {
        tn = pid / tiles_m;
        tm = pid - tn * tiles_m;
    } else {
        const int group_size = GROUP_M * tiles_n;
        const int gid = pid / group_size;
        const int first_tm = gid * GROUP_M;
        const int gm = min(GROUP_M, tiles_m - first_tm);
        const int in_g = pid - gid * group_size;
        tm = first_tm + (in_g % gm);
        tn = in_g / gm;
    }
}

/* Single-N-tile (tiles_n == 1: m <= 64, and 65 <= m <= 128 on the 128x128 path)
 * dense weight loads have zero cross-CTA reuse, so deprioritizing streamed
 * weights via L2::evict_first keeps activations hot in L2 with zero persisting
 * carve-out. Defaults to enabled; set FIFI_CUDA_GEMM_Q_WEIGHT_EVICT_FIRST=0 to
 * roll back to plain L2-normal loads. Read once per process. */
inline bool gemm_q_weight_evict_first_enabled() {
    static const bool enabled = []() {
        const char *env = std::getenv("FIFI_CUDA_GEMM_Q_WEIGHT_EVICT_FIRST");
        return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

/* Opt-in default-off switch for the 128x8 (WARPS_M=8, WARPS_N=1, MIN_BLOCKS=2) dense tile
 * when m <= 8. Scoped to verified winning formats Q4_K (40,192 B), Q5_K (48,384 B), and Q5_0
 * with k % 256 == 0 (47,360 B); Q5_0 with k % 256 != 0 (31,232 B on 64x16), Q6_K, Q8_0, NVFP4,
 * and codebook types stay on 64x16. Matches fifi_cuda_env::parse_default_off_named: only
 * trimmed 1/true/on opts in. */
constexpr bool gemm_q_bn8_selected(const char *raw) {
    if (raw == nullptr) return false;
    return fifi_cuda_env::eq_ascii_ci_trimmed(raw, "1") ||
           fifi_cuda_env::eq_ascii_ci_trimmed(raw, "true") ||
           fifi_cuda_env::eq_ascii_ci_trimmed(raw, "on");
}

static_assert(!gemm_q_bn8_selected(nullptr), "bn8 unset stays off");
static_assert(!gemm_q_bn8_selected(""), "bn8 empty stays off");
static_assert(!gemm_q_bn8_selected("auto"), "bn8 auto stays off");
static_assert(!gemm_q_bn8_selected("0"), "bn8 0 stays off");
static_assert(!gemm_q_bn8_selected("0 "), "bn8 trimmed 0 stays off");
static_assert(!gemm_q_bn8_selected("false"), "bn8 false stays off");
static_assert(!gemm_q_bn8_selected("off"), "bn8 off stays off");
static_assert(!gemm_q_bn8_selected("no"), "bn8 no stays off");
static_assert(!gemm_q_bn8_selected("yes"), "bn8 yes fails closed like parse_default_off_named");
static_assert(!gemm_q_bn8_selected("bogus"), "bn8 bogus fails closed");
static_assert(gemm_q_bn8_selected("1"), "bn8 1 opts in");
static_assert(gemm_q_bn8_selected(" true "), "bn8 trimmed true opts in");
static_assert(gemm_q_bn8_selected("ON"), "bn8 ON opts in");

inline bool gemm_q_bn8_enabled() {
    static const bool enabled =
        fifi_cuda_env::parse_default_off_named("FIFI_CUDA_GEMM_Q_BN8",
                                               std::getenv("FIFI_CUDA_GEMM_Q_BN8"));
    return enabled;
}

__host__ __device__ __forceinline__ int pad16(int v) {
    return (v + 15) & ~15;
}

__host__ __device__ __forceinline__ int pad128(int v) {
    return (v + 127) & ~127;
}

__host__ __device__ __forceinline__ size_t align256(size_t v) {
    return (v + 255u) & ~static_cast<size_t>(255u);
}

inline int64_t ceil_div_i64(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

/* Sets carveout and opt-in dynamic shared memory once per device for KernelFn.
 * Setting MaxShared carveout on zero-SMEM helper kernels too avoids Ampere
 * L1/SMEM carveout-reconfiguration stalls between quantize/reduce and GEMM. */
template <typename KernelFn>
inline cudaError_t ensure_kernel_attrs(KernelFn kernel, size_t smem_bytes, int device,
                                       std::atomic<uint64_t> &done_mask) {
    const bool trackable = (device >= 0 && device < 64);
    const uint64_t bit = trackable ? (1ULL << static_cast<unsigned>(device)) : 0ULL;
    if (trackable && (done_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
        return cudaSuccess;
    }
    cudaError_t err = cudaFuncSetAttribute(
        kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) {
        return err;
    }
    if (smem_bytes > 44u * 1024u) {
        err = cudaFuncSetAttribute(
            kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes));
        if (err != cudaSuccess) {
            return err;
        }
    }
    if (trackable) {
        done_mask.fetch_or(bit, std::memory_order_release);
    }
    return cudaSuccess;
}

/* Queries and caches runtime co-resident CTAs/SM for a 256-thread Stream-K kernel
 * so lock-free 1-hop spin-wait never exceeds hardware co-residency on any cc >= 80 SKU. */
template <typename KernelFn>
inline cudaError_t streamk_active_ctas_per_sm(KernelFn kernel, size_t smem_bytes, int device,
                                              std::atomic<uint64_t> &attr_mask,
                                              std::atomic<int> cached_blocks[64],
                                              int *out_blocks) {
    cudaError_t err = ensure_kernel_attrs(kernel, smem_bytes, device, attr_mask);
    if (err != cudaSuccess) {
        return err;
    }
    const bool trackable = (device >= 0 && device < 64);
    if (trackable) {
        const int cached = cached_blocks[device].load(std::memory_order_acquire);
        if (cached > 0) {
            *out_blocks = cached;
            return cudaSuccess;
        }
    }
    int active = 0;
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, 256, smem_bytes);
    if (err != cudaSuccess) {
        return err;
    }
    if (active < 1) {
        return cudaErrorLaunchOutOfResources;
    }
    if (trackable) {
        cached_blocks[device].store(active, std::memory_order_release);
    }
    *out_blocks = active;
    return cudaSuccess;
}

/* Code-consistent Q8_1 quantization of 4 FP32 values per lane (32 values per 8-lane group):
 * stores int8 codes clamped to [-127, 127], FP32 block scale d = amax / 127, and code-consistent
 * sum s = d * sum(q_i) so offset terms (-m * s) cancel identically with the quantized activations. */
__device__ __forceinline__ void quantize_q8_1_store_4(
        float4 v, int8_t * __restrict__ x_qs, float * __restrict__ x_ds,
        int k128, int in128, int col, int cols, int cols_pad) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 8));
    }

    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int q0 = max(-127, min(127, __float2int_rn(v.x * inv_d)));
    const int q1 = max(-127, min(127, __float2int_rn(v.y * inv_d)));
    const int q2 = max(-127, min(127, __float2int_rn(v.z * inv_d)));
    const int q3 = max(-127, min(127, __float2int_rn(v.w * inv_d)));

    char4 q;
    q.x = static_cast<int8_t>(q0);
    q.y = static_cast<int8_t>(q1);
    q.z = static_cast<int8_t>(q2);
    q.w = static_cast<int8_t>(q3);

    int qsum = (q0 + q1) + (q2 + q3);
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xffffffffu, qsum, off, 8);
    }
    const float sum = d * static_cast<float>(qsum);

    const uint32_t q_u32 = *reinterpret_cast<const uint32_t *>(&q);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int grp4 = lane & ~3;
    const uint32_t w0 = __shfl_sync(0xffffffffu, q_u32, grp4 + 0);
    const uint32_t w1 = __shfl_sync(0xffffffffu, q_u32, grp4 + 1);
    const uint32_t w2 = __shfl_sync(0xffffffffu, q_u32, grp4 + 2);
    const uint32_t w3 = __shfl_sync(0xffffffffu, q_u32, grp4 + 3);

    const size_t blk_idx = static_cast<size_t>(k128) * static_cast<size_t>(cols) + col;
    if ((lane & 3) == 0) {
        *reinterpret_cast<uint4 *>(x_qs + blk_idx * 128u + in128) = make_uint4(w0, w1, w2, w3);
    }
    if ((lane & 7) == 0) {
        const int g = in128 >> 5;
        const size_t ds_base = static_cast<size_t>(k128) * 8u * static_cast<size_t>(cols_pad);
        x_ds[ds_base + static_cast<size_t>(g) * static_cast<size_t>(cols_pad) + col] = d;
        x_ds[ds_base + static_cast<size_t>(4 + g) * static_cast<size_t>(cols_pad) + col] = sum;
    }
}

#ifdef GEMM_Q_DEFINE_DENSE_HELPERS
/* ============================================================================
 * Universal Q8_1 Activation Quantizer (128-bit LDG.128 + STG.128)
 * ============================================================================ */

__global__ void quantize_q8_1_kernel(
        const float * __restrict__ x,
        int8_t * __restrict__ x_qs,
        float * __restrict__ x_ds,
        int k, int row_stride, int m, int m_pad) {
    const int col = static_cast<int>(blockIdx.x);
    const int k_pad = pad128(k);
    const int k_base = static_cast<int>(blockIdx.y) * 512 + static_cast<int>(threadIdx.x) * 4;
    if (k_base >= k_pad) return;

    const int k128 = k_base >> 7;
    const int in128 = k_base & 127;

    if (col >= m) {
        if ((threadIdx.x & 7u) == 0u) {
            const int g = in128 >> 5;
            const size_t ds_base = static_cast<size_t>(k128) * 8u * static_cast<size_t>(m_pad);
            x_ds[ds_base + static_cast<size_t>(g) * static_cast<size_t>(m_pad) + col] = 0.0f;
            x_ds[ds_base + static_cast<size_t>(4 + g) * static_cast<size_t>(m_pad) + col] = 0.0f;
        }
        return;
    }

    const float4 v = (k_base < k)
        ? *reinterpret_cast<const float4 *>(
              x + static_cast<size_t>(col) * static_cast<size_t>(row_stride) + k_base)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    quantize_q8_1_store_4(v, x_qs, x_ds, k128, in128, col, m, m_pad);
}

inline cudaError_t launch_quantize_q8_1(const float *x, void *y, int k, int row_stride, int m,
                                        int device, cudaStream_t stream) {
    static std::atomic<uint64_t> done_mask{0ULL};
    /* Keep MaxShared carveout matching GEMM kernels to avoid L1/SMEM carveout-switch stalls. */
    cudaError_t err = ensure_kernel_attrs(quantize_q8_1_kernel, 0u, device, done_mask);
    if (err != cudaSuccess) {
        return err;
    }
    const int m_pad = pad16(m);
    const int k_pad = pad128(k);
    const size_t qs_bytes = static_cast<size_t>(k_pad) * static_cast<size_t>(m);
    int8_t *x_qs = reinterpret_cast<int8_t *>(y);
    float *x_ds = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(y) + qs_bytes);
    const dim3 grid(static_cast<unsigned>(m_pad), static_cast<unsigned>((k_pad + 511) / 512), 1u);
    const dim3 block(128u, 1u, 1u);
    quantize_q8_1_kernel<<<grid, block, 0, stream>>>(x, x_qs, x_ds, k, row_stride, m, m_pad);
    return cudaGetLastError();
}
#endif  // GEMM_Q_DEFINE_DENSE_HELPERS

/* ============================================================================
 * Shared Activation Async Loaders (Dense & Grouped Expert-Contiguous)
 * ============================================================================ */

template <int BN, bool LOAD_SUM, bool GROUPED = false, int ACTIVE_N = BN, bool NO_UNROLL = false>
__device__ __forceinline__ void issue_x_k128(
        uint8_t *dst_xq, float *dst_xd, float *dst_xs,
        const int8_t * __restrict__ x_qs,
        const float * __restrict__ x_ds,
        int k128, int tile_n, int col_end, int x_cols, int x_cols_pad, int tx) {
    static_assert(ACTIVE_N > 0 && ACTIVE_N <= BN && (ACTIVE_N & 3) == 0,
                  "ACTIVE_N must be a positive multiple of 4 <= BN");
    constexpr int TOTAL_XQ_Q = ACTIVE_N * 8;
    constexpr int XQ_STEPS   = (TOTAL_XQ_Q + 255) / 256;
    constexpr int XD_STRIDE  = BN;
    constexpr int XS_STRIDE  = BN + 8;

    const size_t base_blk = static_cast<size_t>(k128) * static_cast<size_t>(x_cols);
    const size_t ds_base  = static_cast<size_t>(k128) * 8u * static_cast<size_t>(x_cols_pad);

    auto copy_xq = [&](int s) {
        if constexpr (NO_UNROLL) {
            asm volatile("" : "+r"(s));
        }
        const int idx = s * 256 + tx;
        if (TOTAL_XQ_Q % 256 == 0 || idx < TOTAL_XQ_Q) {
            const int c = idx >> 3;
            const int ch = idx & 7;
            const int gcol = tile_n + c;
            const bool valid = gcol < col_end;
            const int swiz_ch = ch ^ (c & 7);
            const void *src = valid
                ? static_cast<const void *>(x_qs + (base_blk + gcol) * 128u + ch * 16)
                : static_cast<const void *>(x_qs);
            cp_async_cg_16(dst_xq + c * 128 + swiz_ch * 16, src, valid);
        }
    };
    if constexpr (NO_UNROLL) {
        #pragma unroll 1
        for (int s = 0; s < XQ_STEPS; ++s) {
            copy_xq(s);
        }
    } else {
        #pragma unroll
        for (int s = 0; s < XQ_STEPS; ++s) {
            copy_xq(s);
        }
    }

    if constexpr (!GROUPED) {
        constexpr int Q_PER_ROW  = ACTIVE_N / 4;
        constexpr int TOTAL_DS_Q = 4 * Q_PER_ROW;
        constexpr int DS_STEPS   = (TOTAL_DS_Q + 255) / 256;
        auto copy_ds = [&](int s) {
            if constexpr (NO_UNROLL) {
                asm volatile("" : "+r"(s));
            }
            const int idx = s * 256 + tx;
            if (TOTAL_DS_Q % 256 == 0 || idx < TOTAL_DS_Q) {
                const int g = idx / Q_PER_ROW;
                const int q = idx - g * Q_PER_ROW;
                const int c = q * 4;
                const int gcol = tile_n + c;
                const bool valid = gcol < col_end;
                const void *src_d = valid
                    ? static_cast<const void *>(x_ds + ds_base + static_cast<size_t>(g) * x_cols_pad + gcol)
                    : static_cast<const void *>(x_ds);
                cp_async_cg_16(dst_xd + g * XD_STRIDE + c, src_d, valid);
                if constexpr (LOAD_SUM) {
                    const void *src_s = valid
                        ? static_cast<const void *>(x_ds + ds_base + static_cast<size_t>(4 + g) * x_cols_pad + gcol)
                        : static_cast<const void *>(x_ds);
                    cp_async_cg_16(dst_xs + g * XS_STRIDE + c, src_s, valid);
                }
            }
        };
        if constexpr (NO_UNROLL) {
            #pragma unroll 1
            for (int s = 0; s < DS_STEPS; ++s) {
                copy_ds(s);
            }
        } else {
            #pragma unroll
            for (int s = 0; s < DS_STEPS; ++s) {
                copy_ds(s);
            }
        }
    } else {
        /* Grouped expert_bounds[e] can be arbitrary (not 4-aligned), so use 4-byte cp.async.ca. */
        constexpr int TOTAL_DS = 4 * ACTIVE_N;
        constexpr int DS_STEPS = (TOTAL_DS + 255) / 256;
        auto copy_ds_g = [&](int s) {
            if constexpr (NO_UNROLL) {
                asm volatile("" : "+r"(s));
            }
            const int idx = s * 256 + tx;
            if (TOTAL_DS % 256 == 0 || idx < TOTAL_DS) {
                const int g = idx / ACTIVE_N;
                const int c = idx - g * ACTIVE_N;
                const int gcol = tile_n + c;
                const bool valid = gcol < col_end;
                const void *src_d = valid
                    ? static_cast<const void *>(x_ds + ds_base + static_cast<size_t>(g) * x_cols_pad + gcol)
                    : static_cast<const void *>(x_ds);
                cp_async_ca_4(dst_xd + g * XD_STRIDE + c, src_d, valid);
                if constexpr (LOAD_SUM) {
                    const void *src_s = valid
                        ? static_cast<const void *>(x_ds + ds_base + static_cast<size_t>(4 + g) * x_cols_pad + gcol)
                        : static_cast<const void *>(x_ds);
                    cp_async_ca_4(dst_xs + g * XS_STRIDE + c, src_s, valid);
                }
            }
        };
        if constexpr (NO_UNROLL) {
            #pragma unroll 1
            for (int s = 0; s < DS_STEPS; ++s) {
                copy_ds_g(s);
            }
        } else {
            #pragma unroll
            for (int s = 0; s < DS_STEPS; ++s) {
                copy_ds_g(s);
            }
        }
    }
}

template <int BN, bool GROUPED = false>
__device__ __forceinline__ void issue_x_k64(
        uint8_t *dst_xq, float *dst_xd,
        const int8_t * __restrict__ x_qs,
        const float * __restrict__ x_ds,
        int k64, int tile_n, int col_end, int x_cols, int x_cols_pad, int tx) {
    constexpr int TOTAL_XQ_Q = BN * 4;
    constexpr int XQ_STEPS   = (TOTAL_XQ_Q + 255) / 256;

    const int k128   = k64 >> 1;
    const int half64 = k64 & 1;
    const size_t base_blk = static_cast<size_t>(k128) * static_cast<size_t>(x_cols);
    const size_t ds_base  = static_cast<size_t>(k128) * 8u * static_cast<size_t>(x_cols_pad);

    #pragma unroll
    for (int s = 0; s < XQ_STEPS; ++s) {
        const int idx = s * 256 + tx;
        if (TOTAL_XQ_Q % 256 == 0 || idx < TOTAL_XQ_Q) {
            const int c = idx >> 2;
            const int ch = idx & 3;
            const int gcol = tile_n + c;
            const bool valid = gcol < col_end;
            const int swiz_ch = ch ^ ((c >> 1) & 3);
            const void *src = valid
                ? static_cast<const void *>(x_qs + (base_blk + gcol) * 128u + (half64 * 4 + ch) * 16)
                : static_cast<const void *>(x_qs);
            cp_async_cg_16(dst_xq + c * 64 + swiz_ch * 16, src, valid);
        }
    }

    if constexpr (!GROUPED) {
        constexpr int Q_PER_ROW  = BN / 4;
        constexpr int TOTAL_DS_Q = 2 * Q_PER_ROW;
        constexpr int DS_STEPS   = (TOTAL_DS_Q + 255) / 256;
        #pragma unroll
        for (int s = 0; s < DS_STEPS; ++s) {
            const int idx = s * 256 + tx;
            if (TOTAL_DS_Q % 256 == 0 || idx < TOTAL_DS_Q) {
                const int g = idx / Q_PER_ROW;
                const int q = idx - g * Q_PER_ROW;
                const int c = q * 4;
                const int gcol = tile_n + c;
                const bool valid = gcol < col_end;
                const void *src_d = valid
                    ? static_cast<const void *>(x_ds + ds_base + static_cast<size_t>(half64 * 2 + g) * x_cols_pad + gcol)
                    : static_cast<const void *>(x_ds);
                cp_async_cg_16(dst_xd + g * BN + c, src_d, valid);
            }
        }
    } else {
        constexpr int TOTAL_DS = 2 * BN;
        constexpr int DS_STEPS = (TOTAL_DS + 255) / 256;
        #pragma unroll
        for (int s = 0; s < DS_STEPS; ++s) {
            const int idx = s * 256 + tx;
            if (TOTAL_DS % 256 == 0 || idx < TOTAL_DS) {
                const int g = idx / BN;
                const int c = idx - g * BN;
                const int gcol = tile_n + c;
                const bool valid = gcol < col_end;
                const void *src_d = valid
                    ? static_cast<const void *>(x_ds + ds_base + static_cast<size_t>(half64 * 2 + g) * x_cols_pad + gcol)
                    : static_cast<const void *>(x_ds);
                cp_async_ca_4(dst_xd + g * BN + c, src_d, valid);
            }
        }
    }
}

/* Warp-cooperative grouped tile locator: maps column tile index `tile` into
 * {expert, tile_col_lo, expert_col_hi}, or out[0] = -1 when past the last tile. */
__device__ __forceinline__ void find_grouped_tile(
        const int * __restrict__ bounds, int n_experts, int bn, int tile, int out[3]) {
    if (threadIdx.x < 32u) {
        const int lane = static_cast<int>(threadIdx.x);
        const int per = (n_experts + 31) / 32;
        const int e0 = min(lane * per, n_experts);
        const int e1 = min(e0 + per, n_experts);
        int count = 0;
        for (int e = e0; e < e1; ++e) {
            const int ne = bounds[e + 1] - bounds[e];
            if (ne > 0) {
                count += (ne + bn - 1) / bn;
            }
        }
        int inclusive = count;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inclusive, off);
            if (lane >= off) {
                inclusive += v;
            }
        }
        const int exclusive = inclusive - count;
        const unsigned owner = __ballot_sync(0xffffffffu, tile >= exclusive && tile < inclusive);
        if (owner == 0u) {
            if (lane == 0) {
                out[0] = -1;
            }
        } else if (lane == __ffs(owner) - 1) {
            int t = tile - exclusive;
            for (int e = e0; e < e1; ++e) {
                const int lo = bounds[e];
                const int hi = bounds[e + 1];
                const int ne = hi - lo;
                if (ne <= 0) continue;
                const int tiles = (ne + bn - 1) / bn;
                if (t < tiles) {
                    out[0] = e;
                    out[1] = lo + t * bn;
                    out[2] = hi;
                    break;
                }
                t -= tiles;
            }
        }
    }
}

/* ============================================================================
 * Stateless In-Kernel Lock-Free 1-Hop Stream-K Synchronization & Epilogue
 * ============================================================================ */

__host__ __device__ __forceinline__ uint32_t sk_iter_at(int b, uint32_t q, uint32_t r) {
    const uint32_t ub = static_cast<uint32_t>(b);
    return ub * q + (ub < r ? ub : r);
}

enum class EpiMode : int {
    DirectDst = 0,
    WriteFixup = 1,
    ReduceAndDst = 2,
};

template <int BM, int BN, int M_TILES, int N_TILES, bool TRAILING_SYNC, bool HAS_Y_SCALE = false,
          bool SCATTER_DST = false>
__device__ __forceinline__ void store_epilogue(
        uint8_t *smem,
        const float acc[M_TILES][N_TILES][4],
        float * __restrict__ dst,
        float * __restrict__ fixup_buf,
        uint32_t * __restrict__ sk_flags,
        uint32_t sk_epoch,
        int pred_lo, int pred_hi,
        EpiMode epi_mode,
        const float * __restrict__ y_scale,
        const int * __restrict__ ids_dst,
        int *s_dst_col,
        int warp_m, int warp_n, int group_id, int tid, int tx,
        int tile_m, int tile_n, int rows, int col_end, int ld) {
    __syncthreads();
    float *s_out = reinterpret_cast<float *>(smem);

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int r0 = warp_m + mi * 16 + group_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            const int c0 = warp_n + ni * 8 + tid * 2;
            s_out[(c0 + 0) * BM + r0] = acc[mi][ni][0];
            s_out[(c0 + 1) * BM + r0] = acc[mi][ni][1];
            s_out[(c0 + 0) * BM + r1] = acc[mi][ni][2];
            s_out[(c0 + 1) * BM + r1] = acc[mi][ni][3];
        }
    }
    if constexpr (SCATTER_DST) {
        if (tx < BN) {
            const int gcol = tile_n + tx;
            s_dst_col[tx] = (gcol < col_end) ? ids_dst[gcol] : -1;
        }
    }
    __syncthreads();

    constexpr int TOTAL_F4 = (BM * BN) / 4;
    constexpr int F4_STEPS = (TOTAL_F4 + 255) / 256;

    if (epi_mode == EpiMode::WriteFixup) {
        float *my_fixup = fixup_buf + static_cast<size_t>(blockIdx.x) * (BM * BN);
        #pragma unroll 1
        for (int s = 0; s < F4_STEPS; ++s) {
            const int idx = s * 256 + tx;
            if (TOTAL_F4 % 256 == 0 || idx < TOTAL_F4) {
                *reinterpret_cast<float4 *>(my_fixup + idx * 4) =
                    *reinterpret_cast<const float4 *>(s_out + idx * 4);
            }
        }
        __syncthreads();
        if (tx == 0) {
            st_release_u32(sk_flags + blockIdx.x, sk_epoch);
        }
        if constexpr (TRAILING_SYNC) {
            __syncthreads();
        }
        return;
    }

    if (epi_mode == EpiMode::ReduceAndDst) {
        if (tx == 0) {
            for (int p = pred_lo; p <= pred_hi; ++p) {
                while (ld_acquire_u32(sk_flags + p) != sk_epoch) {}
            }
        }
        __syncthreads();
        for (int p = pred_lo; p <= pred_hi; ++p) {
            const float *p_buf = fixup_buf + static_cast<size_t>(p) * (BM * BN);
            #pragma unroll 1
            for (int s = 0; s < F4_STEPS; ++s) {
                const int idx = s * 256 + tx;
                if (TOTAL_F4 % 256 == 0 || idx < TOTAL_F4) {
                    float4 cur = *reinterpret_cast<const float4 *>(s_out + idx * 4);
                    const float4 pv = *reinterpret_cast<const float4 *>(p_buf + idx * 4);
                    cur.x += pv.x; cur.y += pv.y; cur.z += pv.z; cur.w += pv.w;
                    *reinterpret_cast<float4 *>(s_out + idx * 4) = cur;
                }
            }
        }
        __syncthreads();
    }

    const bool dst_vec4_ok =
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) && ((ld & 3) == 0);
    if (dst_vec4_ok && tile_m + BM <= rows) {
        #pragma unroll 1
        for (int s = 0; s < F4_STEPS; ++s) {
            const int idx = s * 256 + tx;
            if (TOTAL_F4 % 256 == 0 || idx < TOTAL_F4) {
                const int col_in = idx / (BM / 4);
                const int row_in = (idx % (BM / 4)) * 4;
                const int gcol = tile_n + col_in;
                const int grow = tile_m + row_in;
                int out_col = gcol;
                bool col_valid = gcol < col_end;
                if constexpr (SCATTER_DST) {
                    out_col = s_dst_col[col_in];
                    col_valid = out_col >= 0;
                }
                if (col_valid) {
                    float4 v = *reinterpret_cast<const float4 *>(s_out + col_in * BM + row_in);
                    if constexpr (HAS_Y_SCALE) {
                        if (y_scale != nullptr) {
                            const float ys = y_scale[out_col];
                            v.x *= ys; v.y *= ys; v.z *= ys; v.w *= ys;
                        }
                    }
                    const size_t dst_off =
                        static_cast<size_t>(out_col) * static_cast<size_t>(ld) + grow;
                    *reinterpret_cast<float4 *>(dst + dst_off) = v;
                }
            }
        }
    } else {
        #pragma unroll 1
        for (int s = 0; s < F4_STEPS; ++s) {
            const int idx = s * 256 + tx;
            if (TOTAL_F4 % 256 == 0 || idx < TOTAL_F4) {
                const int col_in = idx / (BM / 4);
                const int row_in = (idx % (BM / 4)) * 4;
                const int gcol = tile_n + col_in;
                const int grow = tile_m + row_in;
                int out_col = gcol;
                bool col_valid = gcol < col_end;
                if constexpr (SCATTER_DST) {
                    out_col = s_dst_col[col_in];
                    col_valid = out_col >= 0;
                }
                if (col_valid) {
                    float ys = 1.0f;
                    if constexpr (HAS_Y_SCALE) {
                        if (y_scale != nullptr) {
                            ys = y_scale[out_col];
                        }
                    }
                    const size_t dst_off =
                        static_cast<size_t>(out_col) * static_cast<size_t>(ld) + grow;
                    if (dst_vec4_ok && grow + 3 < rows) {
                        float4 v = *reinterpret_cast<const float4 *>(s_out + col_in * BM + row_in);
                        if constexpr (HAS_Y_SCALE) {
                            if (y_scale != nullptr) {
                                v.x *= ys; v.y *= ys; v.z *= ys; v.w *= ys;
                            }
                        }
                        *reinterpret_cast<float4 *>(dst + dst_off) = v;
                    } else {
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            if (grow + t < rows) {
                                float val = s_out[col_in * BM + row_in + t];
                                if constexpr (HAS_Y_SCALE) {
                                    if (y_scale != nullptr) val *= ys;
                                }
                                dst[dst_off + t] = val;
                            }
                        }
                    }
                }
            }
        }
    }
    if constexpr (TRAILING_SYNC) {
        __syncthreads();
    }
}

#ifdef GEMM_Q_DEFINE_DENSE_HELPERS
/* ============================================================================
 * Shared Split-K Reduction Kernel (supports arbitrary ld and optional y_scale)
 * ============================================================================ */

__global__ void splitk_reduce_kernel(
        const float * __restrict__ partials,
        float * __restrict__ dst,
        const float * __restrict__ y_scale,
        int rows, int m, int ld, int split_k) {
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(m);
    const bool fast_vec4 = (y_scale == nullptr) && (ld == rows) &&
                           ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
                           ((total & 3u) == 0u);
    if (fast_vec4) {
        const size_t idx4 = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                            static_cast<size_t>(threadIdx.x);
        const size_t off = idx4 * 4u;
        if (off >= total) return;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < split_k; ++s) {
            const float4 v = *reinterpret_cast<const float4 *>(
                partials + static_cast<size_t>(s) * total + off);
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        *reinterpret_cast<float4 *>(dst + off) = acc;
    } else {
        const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
        const size_t rows_sz = static_cast<size_t>(rows);
        for (size_t off = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                          static_cast<size_t>(threadIdx.x);
             off < total;
             off += stride) {
            const size_t col = off / rows_sz;
            const size_t row = off - col * rows_sz;
            float acc = 0.0f;
            for (int s = 0; s < split_k; ++s) {
                acc += partials[static_cast<size_t>(s) * total + off];
            }
            if (y_scale != nullptr) {
                acc *= y_scale[col];
            }
            dst[col * static_cast<size_t>(ld) + row] = acc;
        }
    }
}

/* One decision for scratch sizing and launch. The qualification entry keeps the real
 * occupancy, tile and quantizer, but never combines independently rounded partials. */
#ifdef INFERENCE_CUDA_ARMS_QUALIFICATION
inline thread_local bool dense_full_k = false;
#else
inline constexpr bool dense_full_k = false;
#endif

inline bool streamk_candidate(int64_t eff_pct) {
    return !dense_full_k && eff_pct < 90LL;
}

inline int choose_split_k(int64_t ntiles, int n_k_steps, int nsm, int max_split) {
    const int64_t nsm64 = static_cast<int64_t>(nsm);
    if (dense_full_k || ntiles >= nsm64) return 1;
    int best_s = 1;
    for (int s = 2; s <= max_split; ++s) {
        if (n_k_steps < s * 2) break;
        if (ntiles * static_cast<int64_t>(best_s) < nsm64) {
            best_s = s;
        }
    }
    return best_s;
}

/* Decide whether persistent 1-hop Stream-K across `slots` resident CTAs fills the GPU better
 * than data-parallel Split-K for small-to-medium M (`16 <= m <= 64`). Leaves shapes that already
 * fill >= 90% of a resident wave on zero-fixup DP. */
inline bool should_use_small_m_streamk(int64_t ntiles, int n_k_steps, int slots) {
    if (slots <= 0 || ntiles <= 0 || n_k_steps <= 0) return false;
    const int64_t slots64 = static_cast<int64_t>(slots);
    const int64_t waves = ceil_div_i64(ntiles, slots64);
    const int64_t eff_pct = (100LL * ntiles) / (slots64 * waves);
    return streamk_candidate(eff_pct) && (ntiles * static_cast<int64_t>(n_k_steps)) >= (slots64 * 2LL);
}

inline cudaError_t launch_splitk_reduce(const float *scratch, float *dst, const float *y_scale,
                                        int rows, int m, int ld, int split_k, int device,
                                        cudaStream_t stream) {
    static std::atomic<uint64_t> done_mask{0ULL};
    /* Keep MaxShared carveout matching GEMM kernels to avoid L1/SMEM carveout-switch stalls. */
    cudaError_t err = ensure_kernel_attrs(splitk_reduce_kernel, 0u, device, done_mask);
    if (err != cudaSuccess) {
        return err;
    }
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(m);
    const bool fast_vec4 = (y_scale == nullptr) && (ld == rows) &&
                           ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
                           ((total & 3u) == 0u);
    if (fast_vec4) {
        const size_t n4 = total / 4u;
        const unsigned grid_x = static_cast<unsigned>((n4 + 255u) / 256u);
        splitk_reduce_kernel<<<grid_x, 256u, 0, stream>>>(
            scratch, dst, nullptr, rows, m, ld, split_k);
    } else {
        const size_t blocks = (total + 255u) / 256u;
        const unsigned grid_x = static_cast<unsigned>(blocks < 4096u ? blocks : 4096u);
        splitk_reduce_kernel<<<grid_x, 256u, 0, stream>>>(
            scratch, dst, y_scale, rows, m, ld, split_k);
    }
    return cudaGetLastError();
}
#endif  // GEMM_Q_DEFINE_DENSE_HELPERS

}  // namespace gemm_q_ampere
