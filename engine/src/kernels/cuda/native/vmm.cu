/*
 * Dynamic CUDA Driver API VMM adapter (native/vmm.cu).
 *
 * Resolves CUDA Driver VMM symbols dynamically through cudaGetDriverEntryPointByVersion
 * (CUDA 12.5+, requesting the stable 12.0 ABI) or cudaGetDriverEntryPoint (CUDA 12.1-12.4)
 * so builds keep zero link-time dependency on libcuda and work cleanly inside driverless
 * containers, on older drivers, and on devices without virtual memory management.
 */
#include <cuda.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#include <mutex>

#include "abi.h"
#include "device.h"
#include "vmm.h"

namespace {

static_assert(sizeof(CUdeviceptr) == sizeof(uint64_t), "CUdeviceptr must be 64-bit");
static_assert(sizeof(CUmemGenericAllocationHandle) == sizeof(uint64_t),
              "CUmemGenericAllocationHandle must be 64-bit");
static_assert(sizeof(CUdevice) == sizeof(int), "CUdevice must match int");
static_assert(static_cast<int>(CUDA_ERROR_OUT_OF_MEMORY) == INFERENCE_CUDA_VMM_OOM,
              "CUDA_ERROR_OUT_OF_MEMORY must match INFERENCE_CUDA_VMM_OOM");

constexpr unsigned int kAddThreads = 256u;
constexpr unsigned int kAddMaxBlocks = 65535u;
/* VMM APIs stabilized in CUDA 10.2; requesting CUDA 12.0 ABI keeps binary portability across
 * CUDA 12.0+ host drivers even when compiled with a newer CUDA 12.x toolkit. */
constexpr unsigned int kVmmDriverAbiVersion = 12000u;

struct VmmDriverTable {
    bool loaded = false;
    decltype(&::cuInit) cuInit = nullptr;
    decltype(&::cuDeviceGet) cuDeviceGet = nullptr;
    decltype(&::cuDeviceGetAttribute) cuDeviceGetAttribute = nullptr;
    decltype(&::cuMemGetAllocationGranularity) cuMemGetAllocationGranularity = nullptr;
    decltype(&::cuMemAddressReserve) cuMemAddressReserve = nullptr;
    decltype(&::cuMemAddressFree) cuMemAddressFree = nullptr;
    decltype(&::cuMemCreate) cuMemCreate = nullptr;
    decltype(&::cuMemRelease) cuMemRelease = nullptr;
    decltype(&::cuMemMap) cuMemMap = nullptr;
    decltype(&::cuMemUnmap) cuMemUnmap = nullptr;
    decltype(&::cuMemSetAccess) cuMemSetAccess = nullptr;
    decltype(&::cuGetErrorString) cuGetErrorString = nullptr;
};

template <typename Fn>
bool resolve_driver_entry(const char *symbol, Fn &out) {
    out = nullptr;
    void *raw = nullptr;
    cudaDriverEntryPointQueryResult query_status = cudaDriverEntryPointSymbolNotFound;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
    const cudaError_t err = cudaGetDriverEntryPointByVersion(
        symbol, &raw, kVmmDriverAbiVersion, cudaEnableDefault, &query_status);
#else
    const cudaError_t err =
        cudaGetDriverEntryPoint(symbol, &raw, cudaEnableDefault, &query_status);
#endif
    /* Drain any per-thread runtime error so probing on a driverless host never leaves a pending
     * error for subsequent unrelated CUDA runtime entries. */
    (void)cudaGetLastError();
    if (err != cudaSuccess || query_status != cudaDriverEntryPointSuccess || raw == nullptr) {
        return false;
    }
    static_assert(sizeof(Fn) == sizeof(void *), "function pointer width");
    __builtin_memcpy(&out, &raw, sizeof(Fn));
    return true;
}

std::once_flag g_vmm_once;
VmmDriverTable g_vmm;

const VmmDriverTable &driver_table() {
    std::call_once(g_vmm_once, []() {
        VmmDriverTable t;
        const bool ok =
            resolve_driver_entry("cuInit", t.cuInit) &&
            resolve_driver_entry("cuDeviceGet", t.cuDeviceGet) &&
            resolve_driver_entry("cuDeviceGetAttribute", t.cuDeviceGetAttribute) &&
            resolve_driver_entry("cuMemGetAllocationGranularity",
                                 t.cuMemGetAllocationGranularity) &&
            resolve_driver_entry("cuMemAddressReserve", t.cuMemAddressReserve) &&
            resolve_driver_entry("cuMemAddressFree", t.cuMemAddressFree) &&
            resolve_driver_entry("cuMemCreate", t.cuMemCreate) &&
            resolve_driver_entry("cuMemRelease", t.cuMemRelease) &&
            resolve_driver_entry("cuMemMap", t.cuMemMap) &&
            resolve_driver_entry("cuMemUnmap", t.cuMemUnmap) &&
            resolve_driver_entry("cuMemSetAccess", t.cuMemSetAccess);
        if (ok) {
            (void)resolve_driver_entry("cuGetErrorString", t.cuGetErrorString);
            t.loaded = true;
            g_vmm = t;
        }
    });
    return g_vmm;
}

bool is_absent_driver_status(CUresult rc) {
    return rc == CUDA_ERROR_NO_DEVICE || rc == CUDA_ERROR_STUB_LIBRARY ||
           rc == CUDA_ERROR_DEINITIALIZED || rc == CUDA_ERROR_SYSTEM_DRIVER_MISMATCH ||
           rc == CUDA_ERROR_NOT_INITIALIZED || static_cast<int>(rc) == 35;
}

bool is_power_of_two(size_t x) { return x != 0 && (x & (x - 1)) == 0; }
bool power_of_two_or_zero(size_t x) { return x == 0 || is_power_of_two(x); }

__global__ void vmm_add_u32_k(uint32_t *ptr, size_t count, uint32_t addend) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += stride) {
        ptr[i] += addend;
    }
}

int set_access_flags(uint64_t va, size_t bytes, int device, CUmemAccess_flags flags) {
    if (va == 0 || bytes == 0 || device < 0) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    const VmmDriverTable &drv = driver_table();
    if (!drv.loaded) {
        return INFERENCE_CUDA_VMM_DRIVER_UNAVAILABLE;
    }
    CUmemAccessDesc desc = {};
    desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = device;
    desc.flags = flags;
    return static_cast<int>(drv.cuMemSetAccess(static_cast<CUdeviceptr>(va), bytes, &desc, 1));
}

}  // namespace

extern "C" int inference_cuda_vmm_probe(int device,
                                        int *out_supported,
                                        size_t *out_min_granularity,
                                        size_t *out_rec_granularity,
                                        int *out_reason_code) {
    try {
        if (device < 0 || out_supported == nullptr || out_min_granularity == nullptr ||
            out_rec_granularity == nullptr || out_reason_code == nullptr) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        *out_supported = 0;
        *out_min_granularity = 0;
        *out_rec_granularity = 0;
        *out_reason_code = INFERENCE_CUDA_VMM_REASON_DRIVER_UNAVAILABLE;

        const VmmDriverTable &drv = driver_table();
        if (!drv.loaded) {
            return INFERENCE_CUDA_OK;
        }
        CUresult rc = drv.cuInit(0);
        if (rc != CUDA_SUCCESS) {
            *out_reason_code = is_absent_driver_status(rc)
                                   ? INFERENCE_CUDA_VMM_REASON_DRIVER_UNAVAILABLE
                                   : INFERENCE_CUDA_VMM_REASON_QUERY_FAILED;
            return is_absent_driver_status(rc) ? INFERENCE_CUDA_OK : static_cast<int>(rc);
        }
        CUdevice cu_dev = 0;
        rc = drv.cuDeviceGet(&cu_dev, device);
        if (rc != CUDA_SUCCESS) {
            *out_reason_code = is_absent_driver_status(rc)
                                   ? INFERENCE_CUDA_VMM_REASON_DRIVER_UNAVAILABLE
                                   : INFERENCE_CUDA_VMM_REASON_QUERY_FAILED;
            return is_absent_driver_status(rc) ? INFERENCE_CUDA_OK : static_cast<int>(rc);
        }
        int vmm_supported = 0;
        rc = drv.cuDeviceGetAttribute(
            &vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev);
        if (rc != CUDA_SUCCESS || vmm_supported == 0) {
            *out_reason_code = INFERENCE_CUDA_VMM_REASON_DEVICE_UNSUPPORTED;
            return INFERENCE_CUDA_OK;
        }

        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;

        size_t min_gran = 0;
        size_t rec_gran = 0;
        rc = drv.cuMemGetAllocationGranularity(
            &min_gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        if (rc != CUDA_SUCCESS || !is_power_of_two(min_gran)) {
            *out_reason_code = INFERENCE_CUDA_VMM_REASON_INVALID_GRANULARITY;
            return INFERENCE_CUDA_OK;
        }
        rc = drv.cuMemGetAllocationGranularity(
            &rec_gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
        if (rc == CUDA_ERROR_NOT_SUPPORTED) {
            rec_gran = min_gran;
        } else if (rc != CUDA_SUCCESS || !is_power_of_two(rec_gran) || rec_gran < min_gran ||
                   (rec_gran % min_gran) != 0) {
            *out_reason_code = INFERENCE_CUDA_VMM_REASON_INVALID_GRANULARITY;
            return INFERENCE_CUDA_OK;
        }

        *out_supported = 1;
        *out_min_granularity = min_gran;
        *out_rec_granularity = rec_gran;
        *out_reason_code = INFERENCE_CUDA_VMM_REASON_SUPPORTED;
        return INFERENCE_CUDA_OK;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_vmm_reserve(size_t bytes, size_t alignment, uint64_t *out_va) {
    try {
        if (bytes == 0 || out_va == nullptr || !power_of_two_or_zero(alignment)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        *out_va = 0;
        const VmmDriverTable &drv = driver_table();
        if (!drv.loaded) {
            return INFERENCE_CUDA_VMM_DRIVER_UNAVAILABLE;
        }
        CUresult rc = drv.cuInit(0);
        if (rc != CUDA_SUCCESS) {
            return static_cast<int>(rc);
        }
        CUdeviceptr ptr = 0;
        rc = drv.cuMemAddressReserve(&ptr, bytes, alignment, 0, 0);
        if (rc != CUDA_SUCCESS) {
            return static_cast<int>(rc);
        }
        *out_va = static_cast<uint64_t>(ptr);
        return INFERENCE_CUDA_OK;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_vmm_free_va(uint64_t va, size_t bytes) {
    try {
        if (va == 0 || bytes == 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const VmmDriverTable &drv = driver_table();
        if (!drv.loaded) {
            return INFERENCE_CUDA_VMM_DRIVER_UNAVAILABLE;
        }
        return static_cast<int>(drv.cuMemAddressFree(static_cast<CUdeviceptr>(va), bytes));
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_vmm_create(int device, size_t bytes, uint64_t *out_handle) {
    try {
        if (device < 0 || bytes == 0 || out_handle == nullptr) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        *out_handle = 0;
        const VmmDriverTable &drv = driver_table();
        if (!drv.loaded) {
            return INFERENCE_CUDA_VMM_DRIVER_UNAVAILABLE;
        }
        CUresult rc = drv.cuInit(0);
        if (rc != CUDA_SUCCESS) {
            return static_cast<int>(rc);
        }
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;
        CUmemGenericAllocationHandle handle = 0;
        rc = drv.cuMemCreate(&handle, bytes, &prop, 0);
        if (rc != CUDA_SUCCESS) {
            return static_cast<int>(rc);
        }
        *out_handle = static_cast<uint64_t>(handle);
        return INFERENCE_CUDA_OK;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_vmm_release(uint64_t handle) {
    try {
        const VmmDriverTable &drv = driver_table();
        if (!drv.loaded) {
            return INFERENCE_CUDA_VMM_DRIVER_UNAVAILABLE;
        }
        return static_cast<int>(
            drv.cuMemRelease(static_cast<CUmemGenericAllocationHandle>(handle)));
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_vmm_map(uint64_t va, size_t bytes, uint64_t handle) {
    try {
        if (va == 0 || bytes == 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const VmmDriverTable &drv = driver_table();
        if (!drv.loaded) {
            return INFERENCE_CUDA_VMM_DRIVER_UNAVAILABLE;
        }
        return static_cast<int>(drv.cuMemMap(
            static_cast<CUdeviceptr>(va), bytes, 0,
            static_cast<CUmemGenericAllocationHandle>(handle), 0));
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_vmm_set_access_rw(uint64_t va, size_t bytes, int device) {
    try {
        return set_access_flags(va, bytes, device, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_vmm_set_access_none(uint64_t va, size_t bytes, int device) {
    try {
        return set_access_flags(va, bytes, device, CU_MEM_ACCESS_FLAGS_PROT_NONE);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_vmm_unmap(uint64_t va, size_t bytes) {
    try {
        if (va == 0 || bytes == 0) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const VmmDriverTable &drv = driver_table();
        if (!drv.loaded) {
            return INFERENCE_CUDA_VMM_DRIVER_UNAVAILABLE;
        }
        return static_cast<int>(drv.cuMemUnmap(static_cast<CUdeviceptr>(va), bytes));
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" const char *inference_cuda_vmm_status_message(int status) {
    try {
        if (status == INFERENCE_CUDA_OK) {
            return "success";
        }
        if (status == INFERENCE_CUDA_INVALID_ARGUMENT) {
            return "invalid argument";
        }
        if (status == INFERENCE_CUDA_NATIVE_EXCEPTION) {
            return "native exception";
        }
        if (status == INFERENCE_CUDA_VMM_DRIVER_UNAVAILABLE) {
            return "CUDA driver VMM symbols unavailable";
        }
        if (status == INFERENCE_CUDA_VMM_UNSUPPORTED) {
            return "CUDA virtual memory management unsupported on device";
        }
        if (status == INFERENCE_CUDA_VMM_GRANULARITY_INVALID) {
            return "CUDA driver reported invalid VMM allocation granularity";
        }
        if (status > 0) {
            const VmmDriverTable &drv = driver_table();
            if (drv.loaded && drv.cuGetErrorString != nullptr) {
                const char *msg = nullptr;
                if (drv.cuGetErrorString(static_cast<CUresult>(status), &msg) == CUDA_SUCCESS &&
                    msg != nullptr) {
                    return msg;
                }
            }
            return cudaGetErrorString(static_cast<cudaError_t>(status));
        }
        return "unknown VMM status";
    } catch (...) {
        return "native exception";
    }
}

extern "C" int inference_cuda_vmm_zero_async(uint64_t va,
                                             size_t bytes,
                                             void *stream,
                                             int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (va == 0 || bytes == 0 || stream == nullptr) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Failure failure;
        failure.record(
            cudaMemsetAsync(reinterpret_cast<void *>(static_cast<uintptr_t>(va)), 0, bytes,
                            static_cast<cudaStream_t>(stream)),
            INFERENCE_CUDA_STAGE_LAUNCH);
        if (!failure.ok()) {
            (void)cudaGetLastError();
        }
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_vmm_fill_u8_async(uint64_t va,
                                                size_t bytes,
                                                uint8_t value,
                                                void *stream,
                                                int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (va == 0 || bytes == 0 || stream == nullptr) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Failure failure;
        failure.record(
            cudaMemsetAsync(reinterpret_cast<void *>(static_cast<uintptr_t>(va)),
                            static_cast<int>(value), bytes, static_cast<cudaStream_t>(stream)),
            INFERENCE_CUDA_STAGE_LAUNCH);
        if (!failure.ok()) {
            (void)cudaGetLastError();
        }
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_vmm_read_bytes_sync(uint64_t va,
                                                  uint8_t *out_host,
                                                  size_t bytes,
                                                  void *stream,
                                                  int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (va == 0 || out_host == nullptr || bytes == 0 || stream == nullptr) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        Failure failure;
        failure.record(
            cudaMemcpyAsync(out_host,
                            reinterpret_cast<const void *>(static_cast<uintptr_t>(va)), bytes,
                            cudaMemcpyDeviceToHost, s),
            INFERENCE_CUDA_STAGE_COPY);
        if (failure.ok()) {
            failure.record(cudaStreamSynchronize(s), INFERENCE_CUDA_STAGE_SYNCHRONIZE);
        }
        (void)cudaGetLastError();
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_vmm_add_u32_launch(uint64_t va,
                                                 size_t count,
                                                 uint32_t addend,
                                                 void *stream,
                                                 int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (va == 0 || (va % 4) != 0 || count == 0 || stream == nullptr) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        size_t blocks = count / kAddThreads + (count % kAddThreads != 0);
        if (blocks > kAddMaxBlocks) {
            blocks = kAddMaxBlocks;
        }
        Failure failure;
        vmm_add_u32_k<<<static_cast<unsigned int>(blocks), kAddThreads, 0,
                        static_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<uint32_t *>(static_cast<uintptr_t>(va)), count, addend);
        failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_vmm_read_u32_sync(uint64_t va,
                                                uint32_t *out_host,
                                                size_t count,
                                                void *stream,
                                                int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (va == 0 || (va % 4) != 0 || out_host == nullptr || count == 0 || stream == nullptr ||
            count > SIZE_MAX / sizeof(uint32_t)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        Failure failure;
        failure.record(
            cudaMemcpyAsync(out_host,
                            reinterpret_cast<const void *>(static_cast<uintptr_t>(va)),
                            count * sizeof(uint32_t), cudaMemcpyDeviceToHost, s),
            INFERENCE_CUDA_STAGE_COPY);
        if (failure.ok()) {
            failure.record(cudaStreamSynchronize(s), INFERENCE_CUDA_STAGE_SYNCHRONIZE);
        }
        (void)cudaGetLastError();
        report_stage(out_stage, failure.stage);
        return static_cast<int>(failure.err);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
