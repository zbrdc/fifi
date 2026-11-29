//! Raw FFI to `native/ane_runtime.mm`.
//!
//! `unsafe` and `extern "C"` live only in this file. Every bridge function is `noexcept` and
//! catches Objective-C and C++ exceptions before returning a status code plus per-thread error text.
#![allow(unsafe_code)]

use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;

use crate::EngError;

unsafe extern "C" {
    #[link_name = "fifi_ane_last_error"]
    fn bridge_last_error(buffer: *mut c_char, capacity: usize) -> c_int;
    #[link_name = "fifi_ane_is_available"]
    fn bridge_is_available(out_available: *mut c_int) -> c_int;
    #[link_name = "fifi_ane_surface_new"]
    fn bridge_surface_new(
        bytes: usize,
        out_surface: *mut *mut c_void,
        out_alloc_bytes: *mut usize,
    ) -> c_int;
    #[link_name = "fifi_ane_surface_free"]
    fn bridge_surface_free(surface: *mut c_void);
    #[link_name = "fifi_ane_surface_write_f32_to_f16"]
    fn bridge_surface_write_f32_to_f16(
        surface: *mut c_void,
        src: *const f32,
        rows: usize,
        cols: usize,
        spatial: usize,
    ) -> c_int;
    #[link_name = "fifi_ane_surface_read_f16_to_f32"]
    fn bridge_surface_read_f16_to_f32(
        surface: *mut c_void,
        dst: *mut f32,
        rows: usize,
        cols: usize,
        spatial: usize,
    ) -> c_int;
    #[link_name = "fifi_ane_linear_new"]
    fn bridge_linear_new(
        in_dim: usize,
        out_dim: usize,
        spatial: usize,
        weight_f16: *const u16,
        out_prog: *mut *mut c_void,
    ) -> c_int;
    #[link_name = "fifi_ane_swiglu_mlp_new"]
    fn bridge_swiglu_mlp_new(
        hidden: usize,
        inter: usize,
        spatial: usize,
        w_gate_f16: *const u16,
        w_up_f16: *const u16,
        w_down_f16: *const u16,
        w_scale_f16: *const u16,
        out_prog: *mut *mut c_void,
    ) -> c_int;
    #[link_name = "fifi_ane_eval"]
    fn bridge_eval(
        prog: *mut c_void,
        in_surface: *mut c_void,
        out_surface: *mut c_void,
        out_ns: *mut u64,
    ) -> c_int;
    #[link_name = "fifi_ane_prog_free"]
    fn bridge_prog_free(prog: *mut c_void) -> c_int;
}

fn last_error() -> String {
    let mut buf = [0i8; 512];
    unsafe { bridge_last_error(buf.as_mut_ptr(), buf.len()) };
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn err(operation: &'static str, status: c_int) -> EngError {
    let msg = last_error();
    EngError::Backend {
        operation,
        message: if msg.is_empty() {
            format!("ANE runtime returned status {status}")
        } else {
            msg
        },
    }
}

pub(super) fn is_available() -> bool {
    let mut avail: c_int = 0;
    let status = unsafe { bridge_is_available(&mut avail) };
    status == 0 && avail != 0
}

pub(super) struct RawSurface {
    ptr: *mut c_void,
    alloc_bytes: usize,
}

// SAFETY: IOSurfaceRef is thread-safe for sharing across threads; callers synchronize host/GPU/ANE
// accesses via AneTicket completion or Metal frame drain.
unsafe impl Send for RawSurface {}
unsafe impl Sync for RawSurface {}

impl RawSurface {
    pub(super) fn new(bytes: usize) -> Result<Self, EngError> {
        let mut ptr: *mut c_void = ptr::null_mut();
        let mut alloc_bytes = 0usize;
        let status = unsafe { bridge_surface_new(bytes, &mut ptr, &mut alloc_bytes) };
        if status != 0 || ptr.is_null() {
            return Err(err("ane surface create", status));
        }
        Ok(Self { ptr, alloc_bytes })
    }

    pub(super) fn raw_ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub(super) fn alloc_bytes(&self) -> usize {
        self.alloc_bytes
    }

    pub(super) fn write_f32_to_f16(
        &self,
        src: &[f32],
        rows: usize,
        cols: usize,
        spatial: usize,
    ) -> Result<(), EngError> {
        if src.len() != rows.saturating_mul(cols) || rows == 0 || cols == 0 || rows > spatial {
            return Err(EngError::BadRequest(format!(
                "invalid ANE surface write shape: src={} rows={rows} cols={cols} spatial={spatial}",
                src.len()
            )));
        }
        let status =
            unsafe { bridge_surface_write_f32_to_f16(self.ptr, src.as_ptr(), rows, cols, spatial) };
        if status != 0 {
            return Err(err("ane surface write", status));
        }
        Ok(())
    }

    pub(super) fn read_f16_to_f32(
        &self,
        dst: &mut [f32],
        rows: usize,
        cols: usize,
        spatial: usize,
    ) -> Result<(), EngError> {
        if dst.len() != rows.saturating_mul(cols) || rows == 0 || cols == 0 || rows > spatial {
            return Err(EngError::BadRequest(format!(
                "invalid ANE surface read shape: dst={} rows={rows} cols={cols} spatial={spatial}",
                dst.len()
            )));
        }
        let status = unsafe {
            bridge_surface_read_f16_to_f32(self.ptr, dst.as_mut_ptr(), rows, cols, spatial)
        };
        if status != 0 {
            return Err(err("ane surface read", status));
        }
        Ok(())
    }
}

impl Drop for RawSurface {
    fn drop(&mut self) {
        unsafe { bridge_surface_free(self.ptr) };
    }
}

pub(super) struct RawProgram {
    ptr: *mut c_void,
}

// SAFETY: `ane_runtime.mm` serializes compilation, evaluation, and unload with `g_ane_mutex`.
unsafe impl Send for RawProgram {}
unsafe impl Sync for RawProgram {}

impl RawProgram {
    pub(super) fn linear_f16(
        in_dim: usize,
        out_dim: usize,
        spatial: usize,
        weight_f16: &[u16],
    ) -> Result<Self, EngError> {
        if weight_f16.len() != out_dim.saturating_mul(in_dim) {
            return Err(EngError::BadRequest(format!(
                "ANE linear weight len {} != out_dim*in_dim ({out_dim}*{in_dim})",
                weight_f16.len()
            )));
        }
        let mut ptr: *mut c_void = ptr::null_mut();
        let status =
            unsafe { bridge_linear_new(in_dim, out_dim, spatial, weight_f16.as_ptr(), &mut ptr) };
        if status != 0 || ptr.is_null() {
            return Err(err("ane linear compile", status));
        }
        Ok(Self { ptr })
    }

    pub(super) fn swiglu_mlp_f16(
        hidden: usize,
        inter: usize,
        spatial: usize,
        w_gate_f16: &[u16],
        w_up_f16: &[u16],
        w_down_f16: &[u16],
        w_scale_f16: Option<&[u16]>,
    ) -> Result<Self, EngError> {
        if w_gate_f16.len() != inter.saturating_mul(hidden)
            || w_up_f16.len() != inter.saturating_mul(hidden)
            || w_down_f16.len() != hidden.saturating_mul(inter)
        {
            return Err(EngError::BadRequest(
                "ANE SwiGLU MLP weight dimensions mismatch".to_owned(),
            ));
        }
        let scale_ptr = match w_scale_f16 {
            Some(s) => {
                if s.len() != hidden {
                    return Err(EngError::BadRequest(format!(
                        "ANE SwiGLU gate scale len {} != hidden ({hidden})",
                        s.len()
                    )));
                }
                s.as_ptr()
            }
            None => ptr::null(),
        };
        let mut ptr: *mut c_void = ptr::null_mut();
        let status = unsafe {
            bridge_swiglu_mlp_new(
                hidden,
                inter,
                spatial,
                w_gate_f16.as_ptr(),
                w_up_f16.as_ptr(),
                w_down_f16.as_ptr(),
                scale_ptr,
                &mut ptr,
            )
        };
        if status != 0 || ptr.is_null() {
            return Err(err("ane swiglu mlp compile", status));
        }
        Ok(Self { ptr })
    }

    pub(super) fn eval(
        &self,
        in_surface: &RawSurface,
        out_surface: &RawSurface,
    ) -> Result<u64, EngError> {
        let mut ns = 0u64;
        let status = unsafe { bridge_eval(self.ptr, in_surface.ptr, out_surface.ptr, &mut ns) };
        if status != 0 {
            return Err(err("ane evaluate", status));
        }
        Ok(ns)
    }
}

impl Drop for RawProgram {
    fn drop(&mut self) {
        let _ = unsafe { bridge_prog_free(self.ptr) };
    }
}
