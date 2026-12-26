/* Shared Ampere+ (sm_80+) L2 cache persistence and stream access-policy window implementation
 * (contract: native/resident/l2_policy.h). */
#include <cuda_runtime.h>

#include <cmath>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"
#include "device.h"
#include "resident/l2_policy.h"

namespace {

bool query_caps(inference_cuda_l2_policy_caps *out, Failure &failure) {
    int dev = 0;
    failure.record(cudaGetDevice(&dev), INFERENCE_CUDA_STAGE_LAUNCH);
    if (!failure.ok()) {
        return false;
    }
    int l2 = 0, max_persist = 0, max_win = 0;
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 < 0) {
        l2 = 0;
    }
    if (cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev) !=
            cudaSuccess ||
        max_persist < 0) {
        max_persist = 0;
    }
    if (cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, dev) !=
            cudaSuccess ||
        max_win < 0) {
        max_win = 0;
    }
    // Consume any benign unsupported-attribute error on older drivers.
    (void)cudaGetLastError();
    out->l2_bytes = l2;
    out->max_persist_bytes = max_persist;
    out->max_window_bytes = max_win;
    return true;
}

bool prop_from_code(int code, cudaAccessProperty *out) {
    switch (code) {
    case INFERENCE_CUDA_L2_PROP_NORMAL:
        *out = cudaAccessPropertyNormal;
        return true;
    case INFERENCE_CUDA_L2_PROP_STREAMING:
        *out = cudaAccessPropertyStreaming;
        return true;
    case INFERENCE_CUDA_L2_PROP_PERSISTING:
        *out = cudaAccessPropertyPersisting;
        return true;
    default:
        return false;
    }
}

}  // namespace

extern "C" int inference_cuda_l2_policy_query(inference_cuda_l2_policy_caps *out_caps,
                                              int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (out_caps == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        *out_caps = {0, 0, 0};
        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, out_stage)) {
            return static_cast<int>(sticky);
        }
        Failure failure;
        inference_cuda_l2_policy_caps caps{0, 0, 0};
        if (query_caps(&caps, failure)) {
            *out_caps = caps;
        }
        (void)cudaGetLastError();
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_l2_persist_set(size_t requested_bytes, size_t *out_applied_bytes,
                                             int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (out_applied_bytes == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        *out_applied_bytes = 0;
        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, out_stage)) {
            return static_cast<int>(sticky);
        }
        Failure failure;
        inference_cuda_l2_policy_caps caps{0, 0, 0};
        if (query_caps(&caps, failure)) {
            if (caps.max_persist_bytes == 0) {
                (void)cudaGetLastError();
                report_stage(out_stage, failure.stage);
                return static_cast<int>(failure.err);
            }
            const size_t cap = static_cast<size_t>(caps.max_persist_bytes) & ~static_cast<size_t>(255);
            const size_t applied =
                (requested_bytes < cap ? requested_bytes : cap) & ~static_cast<size_t>(255);
            if (requested_bytes > 0 && applied == 0) {
                (void)cudaGetLastError();
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            if (requested_bytes == 0) {
                failure.record(cudaCtxResetPersistingL2Cache(), INFERENCE_CUDA_STAGE_LAUNCH);
            }
            if (failure.ok()) {
                failure.record(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, applied),
                               INFERENCE_CUDA_STAGE_LAUNCH);
            }
            if (failure.ok()) {
                *out_applied_bytes = applied;
            }
        }
        (void)cudaGetLastError();
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_l2_persist_reset(int *out_stage) {
    size_t applied = 0;
    return inference_cuda_l2_persist_set(0, &applied, out_stage);
}

extern "C" int inference_cuda_stream_l2_window_set(void *stream, const void *base_ptr,
                                                   size_t num_bytes, float hit_ratio,
                                                   int hit_prop, int miss_prop, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        cudaAccessProperty hp = cudaAccessPropertyNormal;
        cudaAccessProperty mp = cudaAccessPropertyNormal;
        if (stream == NULL || !std::isfinite(hit_ratio) || hit_ratio < 0.0f || hit_ratio > 1.0f ||
            !prop_from_code(hit_prop, &hp) || !prop_from_code(miss_prop, &mp) ||
            (num_bytes > 0 && base_ptr == NULL)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, out_stage)) {
            return static_cast<int>(sticky);
        }
        Failure failure;
        inference_cuda_l2_policy_caps caps{0, 0, 0};
        if (query_caps(&caps, failure)) {
            if (caps.max_window_bytes == 0) {
                (void)cudaGetLastError();
                report_stage(out_stage, failure.stage);
                return static_cast<int>(failure.err);
            }
            if (num_bytes > static_cast<size_t>(caps.max_window_bytes)) {
                (void)cudaGetLastError();
                return INFERENCE_CUDA_INVALID_ARGUMENT;
            }
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr =
                (num_bytes > 0) ? const_cast<void *>(base_ptr) : NULL;
            attr.accessPolicyWindow.num_bytes = num_bytes;
            attr.accessPolicyWindow.hitRatio = (num_bytes > 0) ? hit_ratio : 0.0f;
            attr.accessPolicyWindow.hitProp = (num_bytes > 0) ? hp : cudaAccessPropertyNormal;
            attr.accessPolicyWindow.missProp = (num_bytes > 0) ? mp : cudaAccessPropertyNormal;
            failure.record(cudaStreamSetAttribute(static_cast<cudaStream_t>(stream),
                                                  cudaStreamAttributeAccessPolicyWindow, &attr),
                           INFERENCE_CUDA_STAGE_LAUNCH);
        }
        (void)cudaGetLastError();
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_stream_l2_window_clear(void *stream, int *out_stage) {
    return inference_cuda_stream_l2_window_set(stream, NULL, 0, 0.0f,
                                                INFERENCE_CUDA_L2_PROP_NORMAL,
                                                INFERENCE_CUDA_L2_PROP_NORMAL, out_stage);
}
