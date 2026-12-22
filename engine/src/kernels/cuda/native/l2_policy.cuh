/*
 * Shared Ampere+ (sm_80+) L2 streaming cache-policy helpers for native CUDA kernels.
 *
 * Centralizes `createpolicy.fractional.L2::evict_first.b64` so prefill GEMMs,
 * resident quantized matvecs, and derived KV attention share one definition.
 *
 * Safety contract for non-volatile `ld.global.nc.L1::evict_last.L2::cache_hint`:
 * callers may only pass immutable read-only pointers during the kernel launch
 * (never aliased by writes in the same kernel). Using `L1::evict_last` avoids
 * the sm_86 sector-eviction penalty measured on 2-byte-aligned streaming loads
 * while still marking cache lines `L2::evict_first` so hot activations and KV
 * metadata stay resident in L2.
 */
#ifndef INFERENCE_CUDA_L2_POLICY_CUH
#define INFERENCE_CUDA_L2_POLICY_CUH

#include <cuda_runtime.h>

#include <stdint.h>

namespace fifi_l2 {

__device__ __forceinline__ uint64_t evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint16_t ld_u16_nc_evict_first(const uint16_t *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t v;
    asm("ld.global.nc.L1::evict_last.L2::cache_hint.u16 %0, [%1], %2;"
        : "=h"(v)
        : "l"(p), "l"(evict_first_policy()));
    return v;
#else
    return __ldcs(p);
#endif
}

__device__ __forceinline__ uint32_t ld_u32_nc_evict_first(const uint32_t *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm("ld.global.nc.L1::evict_last.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v)
        : "l"(p), "l"(evict_first_policy()));
    return v;
#else
    return __ldcs(p);
#endif
}

__device__ __forceinline__ uint4 ld_u4_nc_evict_first(const uint4 *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm("ld.global.nc.L1::evict_last.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(evict_first_policy()));
    return v;
#else
    return __ldcs(p);
#endif
}

}  // namespace fifi_l2

#endif  // INFERENCE_CUDA_L2_POLICY_CUH
