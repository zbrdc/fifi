/*
 * Helpers shared by the CUDA adapter files: first-failure tracking and an
 * owning device buffer. C++ only; nothing here crosses the C ABI.
 */
#ifndef INFERENCE_CUDA_DEVICE_H
#define INFERENCE_CUDA_DEVICE_H

#include <cuda_runtime.h>

#include <atomic>
#include <stddef.h>
#include <stdint.h>

#include "abi.h"

/* First failure of a device call and its stage. Later failures are dropped
 * so that cleanup can still run after the first one. The first failure
 * prints to stderr once so a latched terminal state is self-explaining. */
#include <cstdio>

static inline const char *stage_name(int stage) {
    switch (stage) {
    case INFERENCE_CUDA_STAGE_NONE: return "none";
    case INFERENCE_CUDA_STAGE_ALLOCATE: return "allocate";
    case INFERENCE_CUDA_STAGE_COPY: return "copy";
    case INFERENCE_CUDA_STAGE_LAUNCH: return "launch";
    case INFERENCE_CUDA_STAGE_SYNCHRONIZE: return "synchronize";
    case INFERENCE_CUDA_STAGE_STICKY_PRIOR: return "sticky-prior";
    default: return "unknown";
    }
}

struct Failure {
    cudaError_t err = cudaSuccess;
    int stage = INFERENCE_CUDA_STAGE_NONE;

    bool ok() const { return err == cudaSuccess; }

    void record(cudaError_t next, int next_stage) {
        if (ok() && next != cudaSuccess) {
            err = next;
            stage = next_stage;
            // First-error capture: name the CUDA error and stage so the
            // terminal latch is self-explaining instead of silent.
            std::fprintf(stderr,
                         "CUDA FIRST ERROR: %s (code %d) at stage %s\n",
                         cudaGetErrorString(next), static_cast<int>(next),
                         stage_name(next_stage));
        }
    }
};

/* Owns one device allocation. The destructor frees it on every exit path,
 * including an exception. finish() frees it early and reports the status;
 * release() hands the allocation to the caller. */
template <typename T> struct DeviceBuffer {
    T *ptr = NULL;

    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    ~DeviceBuffer() { (void)finish(); }

    cudaError_t allocate(size_t bytes) {
        cudaError_t err = cudaMalloc((void **)&ptr, bytes);
        // cudaMalloc leaves ptr unspecified on failure; finish must not free it.
        if (err != cudaSuccess) {
            ptr = NULL;
        }
        return err;
    }

    cudaError_t finish() {
        cudaError_t err = ptr != NULL ? cudaFree(ptr) : cudaSuccess;
        ptr = NULL;
        return err;
    }

    T *release() {
        T *owned = ptr;
        ptr = NULL;
        return owned;
    }
};

static inline void report_stage(int *out_stage, int stage) {
    if (out_stage != NULL) {
        *out_stage = stage;
    }
}

/* Test hook counter: how many pending errors ABI entries have reported (and
 * consumed) on this thread. thread_local because it counts the per-thread
 * pending-error slot itself. Test-only read via the accessor in projector.cu;
 * no production code reads it. */
inline thread_local unsigned g_sticky_prior_reports = 0;

/* An error left pending by an earlier unchecked CUDA call, found at an ABI
 * entry: report it on stderr and consume it, then peek again. If the slot
 * still holds an error after the consume, treat it as a sticky,
 * context-corrupting error and fail the entry with
 * INFERENCE_CUDA_STAGE_STICKY_PRIOR; the Rust side then latches the backend
 * terminal, which is what an unrecoverable context deserves. No CUDA
 * document promises that a peek after a consuming read returns the code
 * again; the recheck is defensive, and its failure mode is safe either way:
 * if it never fires, the next real CUDA call fails and surfaces the same
 * broken context. A non-sticky pending error was a one-shot status of an
 * earlier call that nobody read; the entry proceeds normally after the
 * report, so served behaviour is unchanged except for the stderr line. A
 * successful CUDA call does not reset the slot, so the value the consuming
 * read returns is the value the entry peeked. */
static inline bool sticky_prior(cudaError_t pending, int *out_stage) {
    (void)cudaGetLastError();
    ++g_sticky_prior_reports;
    std::fprintf(stderr,
                 "CUDA STICKY PRIOR: %s (code %d) left pending by an earlier call\n",
                 cudaGetErrorString(pending), static_cast<int>(pending));
    if (cudaPeekAtLastError() == cudaSuccess) {
        return false;
    }
    report_stage(out_stage, INFERENCE_CUDA_STAGE_STICKY_PRIOR);
    return true;
}

/* Stable CUDA 12.0 Driver ABI requested via cudaGetDriverEntryPointByVersion on CUDA 12.5+,
 * keeping binary portability across CUDA 12.0+ host drivers while avoiding the CUDA 13.0
 * deprecation of cudaGetDriverEntryPoint. */
constexpr unsigned int kCudaDriverEntryAbiVersion = 12000u;

/* Resolve a CUDA Driver API symbol dynamically through the runtime without linking libcuda.
 * Drains any per-thread runtime error so probing on a driverless host never leaves a pending
 * error for subsequent CUDA runtime calls. */
template <typename Fn>
static inline cudaError_t
resolve_cuda_driver_entry(const char *symbol, Fn &out,
                          unsigned int abi_version = kCudaDriverEntryAbiVersion) {
    out = nullptr;
    void *raw = nullptr;
    cudaDriverEntryPointQueryResult query_status = cudaDriverEntryPointSymbolNotFound;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
    const cudaError_t err = cudaGetDriverEntryPointByVersion(
        symbol, &raw, abi_version, cudaEnableDefault, &query_status);
#else
    (void)abi_version;
    const cudaError_t err =
        cudaGetDriverEntryPoint(symbol, &raw, cudaEnableDefault, &query_status);
#endif
    (void)cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    if (query_status != cudaDriverEntryPointSuccess || raw == nullptr) {
        return cudaErrorSymbolNotFound;
    }
    static_assert(sizeof(Fn) == sizeof(void *), "function pointer width");
    __builtin_memcpy(&out, &raw, sizeof(Fn));
    return cudaSuccess;
}

/* Returns the active CUDA device id in [0, 32), or -1 if unavailable. */
static inline int current_cuda_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 32) return dev;
    (void)cudaGetLastError();
    return -1;
}

/* Queries total L2 cache bytes, maximum persisting L2 carve-out bytes, and
 * maximum access-policy window bytes for `device`. Any non-null out pointer
 * receives 0 when the driver declines the attribute or reports a negative
 * value. Drains benign unsupported-attribute runtime errors before returning. */
static inline void query_device_l2_attributes(int device, int *out_l2_bytes,
                                              int *out_max_persist_bytes,
                                              int *out_max_window_bytes) {
    if (out_l2_bytes != NULL) {
        int l2 = 0;
        *out_l2_bytes =
            (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) == cudaSuccess &&
             l2 > 0)
                ? l2
                : 0;
    }
    if (out_max_persist_bytes != NULL) {
        int max_persist = 0;
#if CUDART_VERSION >= 11000
        *out_max_persist_bytes =
            (cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize,
                                    device) == cudaSuccess &&
             max_persist > 0)
                ? max_persist
                : 0;
#else
        (void)max_persist;
        *out_max_persist_bytes = 0;
#endif
    }
    if (out_max_window_bytes != NULL) {
        int max_win = 0;
#if CUDART_VERSION >= 11000
        *out_max_window_bytes =
            (cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize,
                                    device) == cudaSuccess &&
             max_win > 0)
                ? max_win
                : 0;
#else
        (void)max_win;
        *out_max_window_bytes = 0;
#endif
    }
    (void)cudaGetLastError();
}

/* Cached per-device maximum opt-in shared memory per block (0 if unavailable). */
static inline int max_optin_shared_bytes(int device) {
    if (device < 0 || device >= 32) return 0;
    static std::atomic<int> cached[32]{};
    const int hit = cached[device].load(std::memory_order_acquire);
    if (hit != 0) return hit > 0 ? hit : 0;
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) !=
            cudaSuccess ||
        optin < 0) {
        (void)cudaGetLastError();
        cached[device].store(-1, std::memory_order_release);
        return 0;
    }
    cached[device].store(optin > 0 ? optin : -1, std::memory_order_release);
    return optin;
}

/* Requests max shared memory carveout (and optional dynamic SMEM opt-in cap) once per
 * (Tag, device), skipping cleanly during CUDA Graph capture. */
template <typename Tag, typename Kernel>
inline bool prefer_max_shared_carveout(Kernel kernel, void *stream, int device,
                                       size_t dynamic_cap_bytes = 0) {
    if (device < 0 || device >= 32) return false;
    static std::atomic<uint32_t> carve_mask{0};
    static std::atomic<uint32_t> optin_mask{0};
    const uint32_t bit = 1u << device;
    const bool need_optin = dynamic_cap_bytes > 48u * 1024u;
    const bool has_carve = (carve_mask.load(std::memory_order_acquire) & bit) != 0;
    const bool has_optin =
        !need_optin || (optin_mask.load(std::memory_order_acquire) & bit) != 0;
    if (has_carve && has_optin) return true;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing((cudaStream_t)stream, &cap) != cudaSuccess ||
        cap != cudaStreamCaptureStatusNone) {
        (void)cudaGetLastError();
        return false;
    }
    const void *fn = reinterpret_cast<const void *>(kernel);
    if (!has_carve) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
            (void)cudaGetLastError();
        }
        carve_mask.fetch_or(bit, std::memory_order_acq_rel);
    }
    if (!has_optin) {
        const int optin = max_optin_shared_bytes(device);
        const int top = (size_t)optin < dynamic_cap_bytes ? optin : (int)dynamic_cap_bytes;
        if (top <= 48 * 1024 ||
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, top) !=
                cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        optin_mask.fetch_or(bit, std::memory_order_acq_rel);
    }
    return true;
}

#endif /* INFERENCE_CUDA_DEVICE_H */
