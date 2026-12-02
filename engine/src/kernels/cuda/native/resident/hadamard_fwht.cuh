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

}  // namespace inference

#endif /* INFERENCE_CUDA_RESIDENT_HADAMARD_FWHT_CUH */
