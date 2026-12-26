/*
 * Device-property queries of the CUDA adapter. Host only: nothing here
 * allocates, copies or launches. Like abi.h, a function returns an int status
 * (INFERENCE_CUDA_OK, a negative adapter status, or a positive cudaError_t) and
 * clears the thread's pending non-sticky CUDA error before it returns.
 */
#ifndef INFERENCE_CUDA_ABI_DEVICE_H
#define INFERENCE_CUDA_ABI_DEVICE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* A PCI bus id buffer: "0000:01:00.0" is 12 chars + NUL; 16 is the size
 * cudaDeviceGetPCIBusId documents. */
#define INFERENCE_CUDA_BUS_ID_BYTES 16

/* Writes 1 to *out_integrated when the calling thread's current device shares
 * physical memory with the host (cudaDevAttrIntegrated: a Jetson), else 0.
 * *out_integrated is 0 on failure. */
int inference_cuda_device_integrated(int *out_integrated);

/* Writes the calling thread's current device's multiprocessor count,
 * compute capability (major, minor), PCI bus id as a NUL-terminated string
 * into out_bus_id (INFERENCE_CUDA_BUS_ID_BYTES bytes), total L2 cache size in
 * bytes (cudaDevAttrL2CacheSize), maximum persisting L2 cache carve-out in
 * bytes (cudaDevAttrMaxPersistingL2CacheSize; 0 when unavailable), and maximum
 * access-policy window size in bytes (cudaDevAttrMaxAccessPolicyWindowSize; 0
 * when unavailable). Required int outs are 0 on failure and out_bus_id is
 * empty; optional L2 outs are 0 when the driver declines the attribute. */
int inference_cuda_device_attributes(int *out_sm_count, int *out_cc_major,
                                     int *out_cc_minor, char *out_bus_id,
                                     int *out_l2_cache_bytes,
                                     int *out_max_persisting_l2_bytes,
                                     int *out_max_access_policy_window_bytes);

/* Test support: free and total device memory (cudaMemGetInfo). */
int inference_cuda_mem_info(size_t *out_free, size_t *out_total, int *out_stage);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_CUDA_ABI_DEVICE_H */
