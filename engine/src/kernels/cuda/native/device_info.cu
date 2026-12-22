#include <cuda_runtime.h>

#include "abi.h"
#include "abi_device.h"
#include "device.h"

extern "C" int inference_cuda_device_integrated(int *out_integrated) {
    try {
        if (out_integrated == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        *out_integrated = 0;
        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, NULL))
            return static_cast<int>(sticky);
        int device = 0;
        int value = 0;
        cudaError_t err = cudaGetDevice(&device);
        if (err == cudaSuccess) {
            err = cudaDeviceGetAttribute(&value, cudaDevAttrIntegrated, device);
        }
        (void)cudaGetLastError();
        if (err != cudaSuccess) {
            return (int)err;
        }
        *out_integrated = value != 0 ? 1 : 0;
        return INFERENCE_CUDA_OK;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_device_attributes(int *out_sm_count,
                                                 int *out_cc_major,
                                                 int *out_cc_minor,
                                                 char *out_bus_id,
                                                 int *out_l2_cache_bytes,
                                                 int *out_max_persisting_l2_bytes) {
    try {
        if (out_sm_count == NULL || out_cc_major == NULL ||
            out_cc_minor == NULL || out_bus_id == NULL ||
            out_l2_cache_bytes == NULL || out_max_persisting_l2_bytes == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        *out_sm_count = 0;
        *out_cc_major = 0;
        *out_cc_minor = 0;
        out_bus_id[0] = '\0';
        *out_l2_cache_bytes = 0;
        *out_max_persisting_l2_bytes = 0;
        const cudaError_t sticky = cudaPeekAtLastError();
        if (sticky != cudaSuccess && sticky_prior(sticky, NULL))
            return static_cast<int>(sticky);
        int device = 0;
        cudaError_t err = cudaGetDevice(&device);
        if (err == cudaSuccess)
            err = cudaDeviceGetAttribute(out_sm_count,
                                         cudaDevAttrMultiProcessorCount, device);
        if (err == cudaSuccess)
            err = cudaDeviceGetAttribute(out_cc_major,
                                         cudaDevAttrComputeCapabilityMajor, device);
        if (err == cudaSuccess)
            err = cudaDeviceGetAttribute(out_cc_minor,
                                         cudaDevAttrComputeCapabilityMinor, device);
        if (err == cudaSuccess) {
            if (cudaDeviceGetPCIBusId(out_bus_id, INFERENCE_CUDA_BUS_ID_BYTES, device) !=
                cudaSuccess) {
                out_bus_id[0] = '\0';
            }
            int l2 = 0;
            if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) == cudaSuccess &&
                l2 > 0) {
                *out_l2_cache_bytes = l2;
            }
#if CUDART_VERSION >= 11000
            int max_persist = 0;
            if (cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize,
                                       device) == cudaSuccess &&
                max_persist > 0) {
                *out_max_persisting_l2_bytes = max_persist;
            }
#endif
        }
        (void)cudaGetLastError();
        if (err != cudaSuccess) {
            out_bus_id[0] = '\0';
            *out_l2_cache_bytes = 0;
            *out_max_persisting_l2_bytes = 0;
            return (int)err;
        }
        return INFERENCE_CUDA_OK;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

/* Test support: free and total device memory, so the microbench can skip large
 * shapes when the device is nearly full. */
extern "C" int inference_cuda_mem_info(size_t *out_free, size_t *out_total, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (out_free == NULL || out_total == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        size_t free_bytes = 0, total_bytes = 0;
        const cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes);
        // Consume at the handling point: err is surfaced by the return below, so
        // the slot must not keep it pending for the next entry's prior check.
        (void)cudaGetLastError();
        if (err == cudaSuccess) {
            *out_free = free_bytes;
            *out_total = total_bytes;
        }
        report_stage(out_stage, err == cudaSuccess ? INFERENCE_CUDA_STAGE_NONE
                                                   : INFERENCE_CUDA_STAGE_SYNCHRONIZE);
        return (int)err;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
