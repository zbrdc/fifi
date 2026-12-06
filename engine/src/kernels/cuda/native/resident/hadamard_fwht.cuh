/* Shared device Walsh-Hadamard (`D_l * H_D`, D in {128, 256}) helpers for fused KV8 append and
 * KV8 split-KV decode kernels.
 *
 * Forward:  R x   = H_D (D_l x)
 * Inverse:  R^T y = D_l (H_D y)
 * where H_D is normalized Sylvester Walsh-Hadamard (H_D^T = H_D, H_D^2 = I) and D_l = diag(+-1)
 * is deterministic from sign_seed (D_l = I when sign_seed == 0; transform disabled when
 * sign_seed == kHadamardSkipSeed).
 */
#ifndef INFERENCE_CUDA_RESIDENT_HADAMARD_FWHT_CUH
#define INFERENCE_CUDA_RESIDENT_HADAMARD_FWHT_CUH

#include <stdint.h>

namespace inference {

constexpr uint64_t kHadamardSkipSeed = UINT64_MAX;

__device__ __forceinline__ float hadamard_rademacher_sign(uint64_t seed, int idx) {
    if (seed == 0ULL) {
        return 1.0f;
    }
    uint64_t z = seed + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(idx + 1);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return (z & 1ULL) ? -1.0f : 1.0f;
}

/* Normalized orthogonal FWHT of length D (D in {128, 256}).
 * Safe both when blockDim.x == D and when blockDim.x == 256 with D == 128: every thread
 * participates in all barriers, while only threads `d < D` read/write `smem[0..D-1]`. */
template <int D>
__device__ __forceinline__ float fwht_block(float v, float *smem) {
    static_assert(D == 128 || D == 256, "fwht_block supports D=128 or D=256");
    const int d = threadIdx.x;
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, stride);
        v = ((d & stride) == 0) ? (v + other) : (other - v);
    }
    if (d < D) {
        smem[d] = v;
    }
    __syncthreads();
#pragma unroll
    for (int stride = 32; stride < D; stride <<= 1) {
        float next = v;
        if (d < D) {
            const float other = smem[d ^ stride];
            next = ((d & stride) == 0) ? (v + other) : (other - v);
        }
        __syncthreads();
        if (d < D) {
            smem[d] = next;
            v = next;
        }
        __syncthreads();
    }
    constexpr float kNorm = (D == 256) ? 0.0625f : 0.08838834764831844f;  // 1 / sqrt(D)
    return v * kNorm;
}

template <int N>
__device__ __forceinline__ void fwht_local_pow2(float (&x)[N]) {
#pragma unroll
    for (int stride = 1; stride < N; stride <<= 1) {
#pragma unroll
        for (int base = 0; base < N; base += (stride << 1)) {
#pragma unroll
            for (int j = 0; j < stride; ++j) {
                const float u = x[base + j];
                const float w = x[base + j + stride];
                x[base + j] = u + w;
                x[base + j + stride] = u - w;
            }
        }
    }
}

__device__ __forceinline__ void fwht_128_warp_impl(float (&v)[4], uint64_t sign_seed,
                                                   bool forward, bool strided) {
    const int lane = threadIdx.x & 31;
    auto sign_at = [&](int i) -> float {
        if (sign_seed == kHadamardSkipSeed) return 1.0f;
        const int col = strided ? (lane + 32 * i) : (4 * lane + i);
        return hadamard_rademacher_sign(sign_seed, col);
    };
    if (forward) {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= sign_at(i);
    }
    if (!strided) {
        fwht_local_pow2<4>(v);
    }
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], stride);
            v[i] = ((lane & stride) == 0) ? (v[i] + other) : (other - v[i]);
        }
    }
    if (strided) {
        fwht_local_pow2<4>(v);
    }
    constexpr float kNorm128 = 0.08838834764831844f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= kNorm128;
        if (!forward) {
            v[i] *= sign_at(i);
        }
    }
}

/* Zero-smem warp-level D_l * H_128 when lane l owns contiguous cols `4*l + 0..3`. */
__device__ __forceinline__ void fwht_128_warp_contig(float (&v)[4], uint64_t sign_seed,
                                                     bool forward) {
    fwht_128_warp_impl(v, sign_seed, forward, false);
}

/* Zero-smem warp-level D_l * H_128 when lane l owns strided cols `l + 32*(0..3)`. */
__device__ __forceinline__ void fwht_128_warp_strided(float (&v)[4], uint64_t sign_seed,
                                                      bool forward) {
    fwht_128_warp_impl(v, sign_seed, forward, true);
}

/* Zero-smem MMA sub-warp (4 threads `t = lane & 3`) D_l * H_128 for row elements
 * `x[2*n + e]` at dim `d = 8*n + 2*t + e` (`n = 0..15`, `e = 0..1`). */
__device__ __forceinline__ void fwht_128_mma_4lane(float (&x)[32], uint64_t sign_seed,
                                                   bool forward) {
    const int t = threadIdx.x & 3;
    auto apply_sign = [&]() {
        if (sign_seed == kHadamardSkipSeed) return;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                x[2 * n + e] *= hadamard_rademacher_sign(sign_seed, 8 * n + 2 * t + e);
            }
        }
    };
    if (forward) {
        apply_sign();
    }
    fwht_local_pow2<32>(x);
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        const float o1 = __shfl_xor_sync(0xffffffffu, x[k], 1);
        x[k] = ((t & 1) == 0) ? (x[k] + o1) : (o1 - x[k]);
        const float o2 = __shfl_xor_sync(0xffffffffu, x[k], 2);
        x[k] = ((t & 2) == 0) ? (x[k] + o2) : (o2 - x[k]);
    }
    constexpr float kNorm128 = 0.08838834764831844f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        x[k] *= kNorm128;
    }
    if (!forward) {
        apply_sign();
    }
}

}  // namespace inference

#endif /* INFERENCE_CUDA_RESIDENT_HADAMARD_FWHT_CUH */
