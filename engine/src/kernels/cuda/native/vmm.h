/*
 * Optional stock-driver CUDA Virtual Memory Management (VMM) adapter (native/vmm.h).
 *
 * Resolves CUDA Driver API VMM entry points dynamically at runtime through the CUDA runtime
 * entry-point query so builds carry zero link-time dependency on libcuda and run cleanly inside
 * driverless containers as well as on integrated or older devices without VMM support.
 */
#ifndef INFERENCE_CUDA_VMM_H
#define INFERENCE_CUDA_VMM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Adapter-local status codes disjoint from INFERENCE_CUDA_OK (0), INVALID_ARGUMENT (-1),
 * and NATIVE_EXCEPTION (-2). Positive codes are CUresult / cudaError_t values. */
#define INFERENCE_CUDA_VMM_DRIVER_UNAVAILABLE (-3)
#define INFERENCE_CUDA_VMM_UNSUPPORTED (-4)
#define INFERENCE_CUDA_VMM_GRANULARITY_INVALID (-5)
#define INFERENCE_CUDA_VMM_OOM 2

/* Structured probe refusal reason written to *out_reason_code when *out_supported == 0. */
#define INFERENCE_CUDA_VMM_REASON_SUPPORTED 0
#define INFERENCE_CUDA_VMM_REASON_DRIVER_UNAVAILABLE 1
#define INFERENCE_CUDA_VMM_REASON_DEVICE_UNSUPPORTED 2
#define INFERENCE_CUDA_VMM_REASON_INVALID_GRANULARITY 3
#define INFERENCE_CUDA_VMM_REASON_QUERY_FAILED 4

/* Probes VMM support and runtime minimum/recommended physical allocation granularities on
 * `device`. Missing drivers, cardless hosts, unsupported devices, and invalid granularities
 * write *out_supported = 0 and a structured *out_reason_code while returning INFERENCE_CUDA_OK. */
int inference_cuda_vmm_probe(int device,
                             int *out_supported,
                             size_t *out_min_granularity,
                             size_t *out_rec_granularity,
                             int *out_reason_code);

int inference_cuda_vmm_reserve(size_t bytes, size_t alignment, uint64_t *out_va);
int inference_cuda_vmm_free_va(uint64_t va, size_t bytes);

int inference_cuda_vmm_create(int device, size_t bytes, uint64_t *out_handle);
int inference_cuda_vmm_release(uint64_t handle);

int inference_cuda_vmm_map(uint64_t va, size_t bytes, uint64_t handle);
int inference_cuda_vmm_set_access_rw(uint64_t va, size_t bytes, int device);
int inference_cuda_vmm_set_access_none(uint64_t va, size_t bytes, int device);
int inference_cuda_vmm_unmap(uint64_t va, size_t bytes);

/* Human-readable message for adapter-local or CUDA driver VMM status codes. */
const char *inference_cuda_vmm_status_message(int status);

/* Stream-ordered sanitization and verification helpers for published VMM ranges. */
int inference_cuda_vmm_zero_async(uint64_t va, size_t bytes, void *stream, int *out_stage);
int inference_cuda_vmm_fill_u8_async(uint64_t va,
                                     size_t bytes,
                                     uint8_t value,
                                     void *stream,
                                     int *out_stage);
int inference_cuda_vmm_read_bytes_sync(uint64_t va,
                                       uint8_t *out_host,
                                       size_t bytes,
                                       void *stream,
                                       int *out_stage);
int inference_cuda_vmm_add_u32_launch(uint64_t va,
                                      size_t count,
                                      uint32_t addend,
                                      void *stream,
                                      int *out_stage);
int inference_cuda_vmm_read_u32_sync(uint64_t va,
                                     uint32_t *out_host,
                                     size_t count,
                                     void *stream,
                                     int *out_stage);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_CUDA_VMM_H */
