//! Raw FFI to the dynamic CUDA Driver VMM adapter (`native/vmm.cu`, declared in `native/vmm.h`).
//! Child module of `native.rs`, inheriting its `allow(unsafe_code)`.
//!
//! Safety invariants:
//! - Zero `-lcuda` link dependency: `vmm.cu` resolves driver symbols dynamically via
//!   `cudaGetDriverEntryPointByVersion` / `cudaGetDriverEntryPoint`.
//! - Every scalar, alignment, and buffer argument is validated before crossing the FFI boundary.
//! - Stream-ordered helpers (`zero_async`, `fill_u8_async`, `read_bytes_sync`, `add_u32_launch`,
//!   `read_u32_sync`) only touch virtual address ranges proved mapped with read-write access and
//!   held under an active backing lease by `kernels::cuda::vmm`.
//! - Callers hold `DispatchGuard` around driver state transitions and stream operations.

use std::ffi::{CStr, c_char, c_int, c_void};

use super::resident::RawStream;
use super::{DeviceFailure, STAGE_NONE, STATUS_INVALID_ARGUMENT, STATUS_OK, checked};

/// Matches `INFERENCE_CUDA_VMM_DRIVER_UNAVAILABLE` in `native/vmm.h`.
pub(in crate::kernels::cuda) const STATUS_DRIVER_UNAVAILABLE: c_int = -3;
/// Matches `INFERENCE_CUDA_VMM_OOM` (`CUDA_ERROR_OUT_OF_MEMORY`) in `native/vmm.h`.
pub(in crate::kernels::cuda) const STATUS_OOM: c_int = 2;

/// Matches `INFERENCE_CUDA_VMM_REASON_*` in `native/vmm.h`.
pub(in crate::kernels::cuda) const REASON_SUPPORTED: c_int = 0;
pub(in crate::kernels::cuda) const REASON_DRIVER_UNAVAILABLE: c_int = 1;
pub(in crate::kernels::cuda) const REASON_DEVICE_UNSUPPORTED: c_int = 2;
pub(in crate::kernels::cuda) const REASON_INVALID_GRANULARITY: c_int = 3;

unsafe extern "C" {
    #[link_name = "inference_cuda_vmm_probe"]
    fn vmm_probe_raw(
        device: c_int,
        out_supported: *mut c_int,
        out_min_granularity: *mut usize,
        out_rec_granularity: *mut usize,
        out_reason_code: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_vmm_reserve"]
    fn vmm_reserve_raw(bytes: usize, alignment: usize, out_va: *mut u64) -> c_int;
    #[link_name = "inference_cuda_vmm_free_va"]
    fn vmm_free_va_raw(va: u64, bytes: usize) -> c_int;
    #[link_name = "inference_cuda_vmm_create"]
    fn vmm_create_raw(device: c_int, bytes: usize, out_handle: *mut u64) -> c_int;
    #[link_name = "inference_cuda_vmm_release"]
    fn vmm_release_raw(handle: u64) -> c_int;
    #[link_name = "inference_cuda_vmm_map"]
    fn vmm_map_raw(va: u64, bytes: usize, handle: u64) -> c_int;
    #[link_name = "inference_cuda_vmm_set_access_rw"]
    fn vmm_set_access_rw_raw(va: u64, bytes: usize, device: c_int) -> c_int;
    #[link_name = "inference_cuda_vmm_set_access_none"]
    fn vmm_set_access_none_raw(va: u64, bytes: usize, device: c_int) -> c_int;
    #[link_name = "inference_cuda_vmm_unmap"]
    fn vmm_unmap_raw(va: u64, bytes: usize) -> c_int;
    #[link_name = "inference_cuda_vmm_status_message"]
    fn vmm_status_message_raw(status: c_int) -> *const c_char;
    #[link_name = "inference_cuda_vmm_zero_async"]
    fn vmm_zero_async_raw(
        va: u64,
        bytes: usize,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_vmm_fill_u8_async"]
    fn vmm_fill_u8_async_raw(
        va: u64,
        bytes: usize,
        value: u8,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_vmm_read_bytes_sync"]
    fn vmm_read_bytes_sync_raw(
        va: u64,
        out_host: *mut u8,
        bytes: usize,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_vmm_add_u32_launch"]
    fn vmm_add_u32_launch_raw(
        va: u64,
        count: usize,
        addend: u32,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
    #[link_name = "inference_cuda_vmm_read_u32_sync"]
    fn vmm_read_u32_sync_raw(
        va: u64,
        out_host: *mut u32,
        count: usize,
        stream: *mut c_void,
        out_stage: *mut c_int,
    ) -> c_int;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::kernels::cuda) struct RawVmmProbe {
    pub(in crate::kernels::cuda) supported: bool,
    pub(in crate::kernels::cuda) min_granularity: usize,
    pub(in crate::kernels::cuda) recommended_granularity: usize,
    pub(in crate::kernels::cuda) reason_code: c_int,
}

pub(in crate::kernels::cuda) fn status_message(status: c_int) -> String {
    // SAFETY: `inference_cuda_vmm_status_message` returns a static or driver-owned NUL-terminated
    // C string (or falls back to a static literal).
    let ptr = unsafe { vmm_status_message_raw(status) };
    if ptr.is_null() {
        return format!("VMM status {status}");
    }
    // SAFETY: `ptr` is non-null and NUL-terminated.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

pub(in crate::kernels::cuda) fn probe(device: c_int) -> Result<RawVmmProbe, c_int> {
    if device < 0 {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    let mut supported: c_int = 0;
    let mut min_gran: usize = 0;
    let mut rec_gran: usize = 0;
    let mut reason_code: c_int = REASON_DRIVER_UNAVAILABLE;
    // SAFETY: all four out pointers reference live writable stack scalars.
    let status = unsafe {
        vmm_probe_raw(
            device,
            &mut supported,
            &mut min_gran,
            &mut rec_gran,
            &mut reason_code,
        )
    };
    if status == STATUS_OK {
        Ok(RawVmmProbe {
            supported: supported != 0,
            min_granularity: min_gran,
            recommended_granularity: rec_gran,
            reason_code,
        })
    } else {
        Err(status)
    }
}

pub(in crate::kernels::cuda) fn reserve(bytes: usize, alignment: usize) -> Result<u64, c_int> {
    if bytes == 0 || !(alignment == 0 || alignment.is_power_of_two()) {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    let mut va: u64 = 0;
    // SAFETY: `va` is a live writable stack scalar.
    let status = unsafe { vmm_reserve_raw(bytes, alignment, &mut va) };
    if status == STATUS_OK && va != 0 {
        Ok(va)
    } else if status == STATUS_OK {
        Err(STATUS_INVALID_ARGUMENT)
    } else {
        Err(status)
    }
}

pub(in crate::kernels::cuda) fn free_va(va: u64, bytes: usize) -> Result<(), c_int> {
    if va == 0 || bytes == 0 {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    // SAFETY: `va` and `bytes` came from `reserve` and have zero active mappings.
    let status = unsafe { vmm_free_va_raw(va, bytes) };
    if status == STATUS_OK {
        Ok(())
    } else {
        Err(status)
    }
}

pub(in crate::kernels::cuda) fn create(device: c_int, bytes: usize) -> Result<u64, c_int> {
    if device < 0 || bytes == 0 {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    let mut handle: u64 = 0;
    // SAFETY: `handle` is a live writable stack scalar.
    let status = unsafe { vmm_create_raw(device, bytes, &mut handle) };
    if status == STATUS_OK {
        Ok(handle)
    } else {
        Err(status)
    }
}

pub(in crate::kernels::cuda) fn release(handle: u64) -> Result<(), c_int> {
    // SAFETY: `handle` is an unmapped `CUmemGenericAllocationHandle` with zero external references
    // released at most once by its owner.
    let status = unsafe { vmm_release_raw(handle) };
    if status == STATUS_OK {
        Ok(())
    } else {
        Err(status)
    }
}

pub(in crate::kernels::cuda) fn map(va: u64, bytes: usize, handle: u64) -> Result<(), c_int> {
    if va == 0 || bytes == 0 {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    // SAFETY: `va..va + bytes` lies inside an unmapped reserved virtual slot matching `handle`.
    let status = unsafe { vmm_map_raw(va, bytes, handle) };
    if status == STATUS_OK {
        Ok(())
    } else {
        Err(status)
    }
}

pub(in crate::kernels::cuda) fn set_access_rw(
    va: u64,
    bytes: usize,
    device: c_int,
) -> Result<(), c_int> {
    if va == 0 || bytes == 0 || device < 0 {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    // SAFETY: `va..va + bytes` is currently mapped by `map`.
    let status = unsafe { vmm_set_access_rw_raw(va, bytes, device) };
    if status == STATUS_OK {
        Ok(())
    } else {
        Err(status)
    }
}

pub(in crate::kernels::cuda) fn set_access_none(
    va: u64,
    bytes: usize,
    device: c_int,
) -> Result<(), c_int> {
    if va == 0 || bytes == 0 || device < 0 {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    // SAFETY: `va..va + bytes` is currently mapped and all readers have been excluded and drained.
    let status = unsafe { vmm_set_access_none_raw(va, bytes, device) };
    if status == STATUS_OK {
        Ok(())
    } else {
        Err(status)
    }
}

pub(in crate::kernels::cuda) fn unmap(va: u64, bytes: usize) -> Result<(), c_int> {
    if va == 0 || bytes == 0 {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    // SAFETY: readers were excluded and all async stream/event fences drained before unmapping.
    let status = unsafe { vmm_unmap_raw(va, bytes) };
    if status == STATUS_OK {
        Ok(())
    } else {
        Err(status)
    }
}

pub(in crate::kernels::cuda) fn zero_async(
    stream: &RawStream,
    va: u64,
    bytes: usize,
) -> Result<(), DeviceFailure> {
    if va == 0 || bytes == 0 {
        return Err(DeviceFailure {
            status: STATUS_INVALID_ARGUMENT,
            stage: STAGE_NONE,
        });
    }
    let mut stage = STAGE_NONE;
    // SAFETY: caller proved `va..va + bytes` is mapped with read-write access on `stream`'s device.
    let status = unsafe { vmm_zero_async_raw(va, bytes, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn fill_u8_async(
    stream: &RawStream,
    va: u64,
    bytes: usize,
    value: u8,
) -> Result<(), DeviceFailure> {
    if va == 0 || bytes == 0 {
        return Err(DeviceFailure {
            status: STATUS_INVALID_ARGUMENT,
            stage: STAGE_NONE,
        });
    }
    let mut stage = STAGE_NONE;
    // SAFETY: caller holds an active backing lease over published `va..va + bytes`.
    let status = unsafe { vmm_fill_u8_async_raw(va, bytes, value, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn read_bytes_sync(
    stream: &RawStream,
    va: u64,
    out: &mut [u8],
) -> Result<(), DeviceFailure> {
    if va == 0 || out.is_empty() {
        return Err(DeviceFailure {
            status: STATUS_INVALID_ARGUMENT,
            stage: STAGE_NONE,
        });
    }
    let mut stage = STAGE_NONE;
    // SAFETY: caller holds an active backing lease over published `va..va + out.len()` and `out`
    // is exclusively borrowed for the synchronous stream copy.
    let status = unsafe {
        vmm_read_bytes_sync_raw(va, out.as_mut_ptr(), out.len(), stream.as_ptr(), &mut stage)
    };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn add_u32_launch(
    stream: &RawStream,
    va: u64,
    count: usize,
    addend: u32,
) -> Result<(), DeviceFailure> {
    if va == 0 || !va.is_multiple_of(4) || count == 0 {
        return Err(DeviceFailure {
            status: STATUS_INVALID_ARGUMENT,
            stage: STAGE_NONE,
        });
    }
    let mut stage = STAGE_NONE;
    // SAFETY: caller holds an active backing lease over 4-aligned published `va..va + count * 4`.
    let status = unsafe { vmm_add_u32_launch_raw(va, count, addend, stream.as_ptr(), &mut stage) };
    checked(status, stage)
}

pub(in crate::kernels::cuda) fn read_u32_sync(
    stream: &RawStream,
    va: u64,
    out: &mut [u32],
) -> Result<(), DeviceFailure> {
    if va == 0 || !va.is_multiple_of(4) || out.is_empty() {
        return Err(DeviceFailure {
            status: STATUS_INVALID_ARGUMENT,
            stage: STAGE_NONE,
        });
    }
    let mut stage = STAGE_NONE;
    // SAFETY: caller holds an active backing lease over 4-aligned published `va..va + out.len()*4`.
    let status = unsafe {
        vmm_read_u32_sync_raw(va, out.as_mut_ptr(), out.len(), stream.as_ptr(), &mut stage)
    };
    checked(status, stage)
}
