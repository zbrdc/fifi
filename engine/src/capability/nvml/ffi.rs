//! Read-only dynamic FFI wrapper for NVIDIA Management Library (`libnvidia-ml.so.1`).
//!
//! Safety and scope invariants:
//! - Loaded dynamically at runtime via `dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL)`
//!   so builds carry no link-time dependency on `libnvidia-ml` and hosts without NVIDIA drivers
//!   degrade gracefully to `Unavailable`.
//! - Resolves **read-only** query symbols only — no power-limit, clock, persistence, or fan-control
//!   symbols are loaded or exposed.
//! - The initialized NVML session owns every `nvmlDevice_t` handle. Only the dedicated background
//!   sampler thread queries a handle, and only while `DynNvml` is alive. `Drop` calls
//!   `nvmlShutdown()` before `dlclose()`.

#![allow(unsafe_code)]

#[cfg(any(target_os = "linux", test))]
use super::GpuIdentity;
use super::NvmlBackend;
#[cfg(target_os = "linux")]
use super::RawGpuReading;

/// Filters discovered physical NVML devices according to `CUDA_VISIBLE_DEVICES`.
///
/// Follows CUDA runtime parsing semantics:
/// - Unset (`None`): all physical GPUs are visible in NVML index order.
/// - Empty or whitespace-only: hides all GPUs (returns an empty `Vec`).
/// - Comma-separated list parsed left-to-right. Each token selects either a physical
///   NVML device index (`0`, `1`, ...) or a GPU UUID / unique UUID prefix (`GPU-...`,
///   matched case-insensitively).
/// - A negative integer (`-1`) or unrecognized token terminates parsing (matching CUDA
///   runtime behavior). Duplicate selections keep only the first occurrence.
#[cfg(any(target_os = "linux", test))]
fn filter_visible_devices<T>(
    devices: Vec<T>,
    identity: impl Fn(&T) -> &GpuIdentity,
    cuda_visible_devices: Option<&str>,
) -> Vec<T> {
    let Some(raw) = cuda_visible_devices else {
        return devices;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let mut remaining: Vec<Option<T>> = devices.into_iter().map(Some).collect();
    let mut selected = Vec::new();
    let mut seen = Vec::<usize>::new();

    for token in trimmed.split(',') {
        let tok = token.trim();
        if tok.is_empty() {
            break;
        }
        let matched_pos = if let Ok(idx) = tok.parse::<i64>() {
            if idx < 0 {
                break;
            }
            let Ok(target_idx) = u32::try_from(idx) else {
                break;
            };
            remaining.iter().enumerate().find_map(|(pos, slot)| {
                slot.as_ref()
                    .is_some_and(|d| identity(d).index == target_idx)
                    .then_some(pos)
            })
        } else if tok.len() >= 4 && tok[..4].eq_ignore_ascii_case("GPU-") {
            let needle = tok.to_ascii_lowercase();
            let mut matches = remaining.iter().enumerate().filter_map(|(pos, slot)| {
                let d = slot.as_ref()?;
                let uuid_lower = identity(d).uuid.to_ascii_lowercase();
                (uuid_lower == needle || uuid_lower.starts_with(&needle)).then_some(pos)
            });
            match (matches.next(), matches.next()) {
                (Some(pos), None) => Some(pos),
                _ => None,
            }
        } else {
            break;
        };

        let Some(pos) = matched_pos else {
            // Check whether the token matched an already-selected device (deduplicate) vs invalid.
            let already_seen = seen
                .iter()
                .copied()
                .any(|prev_pos| prev_pos < remaining.len());
            if !already_seen {
                break;
            }
            // If an explicit index or UUID matched a previously moved slot, skip duplicate;
            // otherwise CUDA stops parsing at the first invalid entry.
            let dup = if let Ok(idx) = tok.parse::<u32>() {
                selected.iter().any(|d| identity(d).index == idx)
            } else if tok.len() >= 4 && tok[..4].eq_ignore_ascii_case("GPU-") {
                let needle = tok.to_ascii_lowercase();
                selected.iter().any(|d| {
                    let u = identity(d).uuid.to_ascii_lowercase();
                    u == needle || u.starts_with(&needle)
                })
            } else {
                false
            };
            if dup {
                continue;
            }
            break;
        };
        if let Some(dev) = remaining[pos].take() {
            seen.push(pos);
            selected.push(dev);
        }
    }

    selected
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void};
    use std::mem::MaybeUninit;

    const RTLD_LAZY: c_int = 0x00001;
    const RTLD_LOCAL: c_int = 0x00000;

    const NVML_SUCCESS: c_int = 0;
    const NVML_TEMPERATURE_GPU: c_uint = 0;
    const NVML_CLOCK_GRAPHICS: c_uint = 0;
    const NVML_CLOCK_MEM: c_uint = 2;
    const UUID_BUF_LEN: usize = 96;
    const NAME_BUF_LEN: usize = 96;

    type NvmlDevice = *mut c_void;

    #[repr(C)]
    struct NvmlPciInfo {
        bus_id_legacy: [c_char; 16],
        domain: c_uint,
        bus: c_uint,
        device: c_uint,
        pci_device_id: c_uint,
        pci_sub_system_id: c_uint,
        bus_id: [c_char; 32],
    }

    #[repr(C)]
    struct NvmlUtilization {
        gpu: c_uint,
        memory: c_uint,
    }

    #[repr(C)]
    struct NvmlMemory {
        total: c_ulonglong,
        free: c_ulonglong,
        used: c_ulonglong,
    }

    type FnInit = unsafe extern "C" fn() -> c_int;
    type FnShutdown = unsafe extern "C" fn() -> c_int;
    type FnDeviceGetCount = unsafe extern "C" fn(*mut c_uint) -> c_int;
    type FnDeviceGetHandleByIndex = unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> c_int;
    type FnDeviceGetString = unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> c_int;
    type FnDeviceGetPciInfo = unsafe extern "C" fn(NvmlDevice, *mut NvmlPciInfo) -> c_int;
    type FnDeviceGetUint = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int;
    type FnDeviceGetTotalEnergy = unsafe extern "C" fn(NvmlDevice, *mut c_ulonglong) -> c_int;
    type FnDeviceGetTemp = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> c_int;
    type FnDeviceGetUtil = unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> c_int;
    type FnDeviceGetClock = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> c_int;
    type FnDeviceGetMemory = unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> c_int;
    type FnDeviceGetThrottle = unsafe extern "C" fn(NvmlDevice, *mut c_ulonglong) -> c_int;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    struct LibGuard(*mut c_void);

    impl Drop for LibGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` came from a successful `dlopen` and is closed once.
                unsafe {
                    let _ = dlclose(self.0);
                }
            }
        }
    }

    /// SAFETY: `lib` must be a live handle returned by `dlopen` and `sym` must be a
    /// NUL-terminated ASCII symbol name whose C signature matches `F`.
    unsafe fn load_opt<F: Copy>(lib: *mut c_void, sym: &'static [u8]) -> Option<F> {
        debug_assert!(sym.ends_with(&[0]));
        debug_assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<*mut c_void>());
        let ptr = unsafe { dlsym(lib, sym.as_ptr().cast::<c_char>()) };
        if ptr.is_null() {
            None
        } else {
            // SAFETY: caller verified the symbol's C ABI matches `F` (a bare `extern "C" fn` pointer).
            Some(unsafe { std::mem::transmute_copy::<*mut c_void, F>(&ptr) })
        }
    }

    fn c_buf_to_string(buf: &[c_char]) -> String {
        let bytes: &[u8] =
            // SAFETY: `c_char` and `u8` have identical size and alignment; we only inspect up to NUL.
            unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len()) };
        let len = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        String::from_utf8_lossy(&bytes[..len]).trim().to_string()
    }

    struct DeviceEntry {
        identity: GpuIdentity,
        handle: NvmlDevice,
    }

    pub(in super::super) struct DynNvml {
        devices: Vec<DeviceEntry>,
        shutdown: FnShutdown,
        get_power_usage: Option<FnDeviceGetUint>,
        get_enforced_power_limit: Option<FnDeviceGetUint>,
        get_power_mgmt_limit: Option<FnDeviceGetUint>,
        get_total_energy: Option<FnDeviceGetTotalEnergy>,
        get_temperature: Option<FnDeviceGetTemp>,
        get_utilization: Option<FnDeviceGetUtil>,
        get_clock_info: Option<FnDeviceGetClock>,
        get_memory_info: Option<FnDeviceGetMemory>,
        get_throttle_reasons: Option<FnDeviceGetThrottle>,
        // Keep library handle last so `nvmlShutdown` runs before `dlclose`.
        _lib: LibGuard,
    }

    // SAFETY: `DynNvml` is constructed once and moved exclusively to the single background
    // sampler thread (`nvml-telemetry`), which performs all NVML queries and drops it.
    unsafe impl Send for DynNvml {}

    impl Drop for DynNvml {
        fn drop(&mut self) {
            // SAFETY: `nvmlInit_v2` succeeded during `open()` and `_lib` is still loaded.
            unsafe {
                let _ = (self.shutdown)();
            }
        }
    }

    impl DynNvml {
        pub(in super::super) fn open() -> Result<Self, String> {
            const LIB_NAME: &[u8] = b"libnvidia-ml.so.1\0";
            // SAFETY: NUL-terminated library name and valid POSIX `RTLD_*` flags.
            let raw_lib =
                unsafe { dlopen(LIB_NAME.as_ptr().cast::<c_char>(), RTLD_LAZY | RTLD_LOCAL) };
            if raw_lib.is_null() {
                return Err("libnvidia-ml.so.1 not found".to_string());
            }
            let lib = LibGuard(raw_lib);

            // SAFETY: each symbol name matches NVIDIA's `nvml.h` C ABI.
            let init: FnInit = unsafe { load_opt(lib.0, b"nvmlInit_v2\0") }
                .ok_or_else(|| "nvmlInit_v2 symbol missing".to_string())?;
            let shutdown: FnShutdown = unsafe { load_opt(lib.0, b"nvmlShutdown\0") }
                .ok_or_else(|| "nvmlShutdown symbol missing".to_string())?;
            let get_count: FnDeviceGetCount =
                unsafe { load_opt(lib.0, b"nvmlDeviceGetCount_v2\0") }
                    .ok_or_else(|| "nvmlDeviceGetCount_v2 symbol missing".to_string())?;
            let get_handle: FnDeviceGetHandleByIndex =
                unsafe { load_opt(lib.0, b"nvmlDeviceGetHandleByIndex_v2\0") }
                    .ok_or_else(|| "nvmlDeviceGetHandleByIndex_v2 symbol missing".to_string())?;
            let get_uuid: Option<FnDeviceGetString> =
                unsafe { load_opt(lib.0, b"nvmlDeviceGetUUID\0") };
            let get_name: Option<FnDeviceGetString> =
                unsafe { load_opt(lib.0, b"nvmlDeviceGetName\0") };
            let get_pci: Option<FnDeviceGetPciInfo> =
                unsafe { load_opt(lib.0, b"nvmlDeviceGetPciInfo_v3\0") }
                    .or_else(|| unsafe { load_opt(lib.0, b"nvmlDeviceGetPciInfo_v2\0") });
            let get_power_usage: Option<FnDeviceGetUint> =
                unsafe { load_opt(lib.0, b"nvmlDeviceGetPowerUsage\0") };
            let get_enforced_power_limit: Option<FnDeviceGetUint> =
                unsafe { load_opt(lib.0, b"nvmlDeviceGetEnforcedPowerLimit\0") };
            let get_power_mgmt_limit: Option<FnDeviceGetUint> =
                unsafe { load_opt(lib.0, b"nvmlDeviceGetPowerManagementLimit\0") };
            let get_total_energy: Option<FnDeviceGetTotalEnergy> =
                unsafe { load_opt(lib.0, b"nvmlDeviceGetTotalEnergyConsumption\0") };
            let get_temperature: Option<FnDeviceGetTemp> =
                unsafe { load_opt(lib.0, b"nvmlDeviceGetTemperature\0") };
            let get_utilization: Option<FnDeviceGetUtil> =
                unsafe { load_opt(lib.0, b"nvmlDeviceGetUtilizationRates\0") };
            let get_clock_info: Option<FnDeviceGetClock> =
                unsafe { load_opt(lib.0, b"nvmlDeviceGetClockInfo\0") };
            let get_memory_info: Option<FnDeviceGetMemory> =
                unsafe { load_opt(lib.0, b"nvmlDeviceGetMemoryInfo\0") };
            let get_throttle_reasons: Option<FnDeviceGetThrottle> =
                unsafe { load_opt(lib.0, b"nvmlDeviceGetCurrentClocksEventReasons\0") }.or_else(
                    || unsafe { load_opt(lib.0, b"nvmlDeviceGetCurrentClocksThrottleReasons\0") },
                );

            // SAFETY: initializing NVML session.
            let rc = unsafe { init() };
            if rc != NVML_SUCCESS {
                return Err(format!("nvmlInit_v2 failed with status {rc}"));
            }

            let mut nvml = Self {
                devices: Vec::new(),
                shutdown,
                get_power_usage,
                get_enforced_power_limit,
                get_power_mgmt_limit,
                get_total_energy,
                get_temperature,
                get_utilization,
                get_clock_info,
                get_memory_info,
                get_throttle_reasons,
                _lib: lib,
            };

            let mut count: c_uint = 0;
            // SAFETY: `count` is a valid writable scalar.
            let rc = unsafe { get_count(&mut count) };
            if rc != NVML_SUCCESS {
                return Err(format!("nvmlDeviceGetCount_v2 failed with status {rc}"));
            }
            if count == 0 {
                return Err("no NVIDIA GPUs visible to NVML".to_string());
            }

            for index in 0..count {
                let mut handle: NvmlDevice = std::ptr::null_mut();
                // SAFETY: `handle` is a writable pointer output.
                if unsafe { get_handle(index, &mut handle) } != NVML_SUCCESS || handle.is_null() {
                    continue;
                }
                let uuid = get_uuid
                    .and_then(|f| {
                        let mut buf = [0 as c_char; UUID_BUF_LEN];
                        // SAFETY: `buf` has length `UUID_BUF_LEN`.
                        (unsafe { f(handle, buf.as_mut_ptr(), UUID_BUF_LEN as c_uint) }
                            == NVML_SUCCESS)
                            .then(|| c_buf_to_string(&buf))
                    })
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("gpu-{index}"));
                let name = get_name
                    .and_then(|f| {
                        let mut buf = [0 as c_char; NAME_BUF_LEN];
                        // SAFETY: `buf` has length `NAME_BUF_LEN`.
                        (unsafe { f(handle, buf.as_mut_ptr(), NAME_BUF_LEN as c_uint) }
                            == NVML_SUCCESS)
                            .then(|| c_buf_to_string(&buf))
                    })
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "NVIDIA GPU".to_string());
                let pci_bus_id = get_pci
                    .and_then(|f| {
                        let mut pci = MaybeUninit::<NvmlPciInfo>::zeroed();
                        // SAFETY: `pci` matches `nvmlPciInfo_t` layout.
                        if unsafe { f(handle, pci.as_mut_ptr()) } == NVML_SUCCESS {
                            let pci = unsafe { pci.assume_init() };
                            let s = c_buf_to_string(&pci.bus_id);
                            if !s.is_empty() {
                                return Some(s);
                            }
                            let legacy = c_buf_to_string(&pci.bus_id_legacy);
                            if !legacy.is_empty() {
                                return Some(legacy);
                            }
                        }
                        None
                    })
                    .unwrap_or_else(|| format!("index:{index}"));
                nvml.devices.push(DeviceEntry {
                    identity: GpuIdentity {
                        index,
                        uuid,
                        name,
                        pci_bus_id,
                    },
                    handle,
                });
            }

            if nvml.devices.is_empty() {
                return Err("NVML reported GPUs but no device handles could be opened".to_string());
            }
            if let Ok(visible) = std::env::var("CUDA_VISIBLE_DEVICES") {
                let discovered = std::mem::take(&mut nvml.devices);
                nvml.devices = filter_visible_devices(discovered, |d| &d.identity, Some(&visible));
                if nvml.devices.is_empty() {
                    return Err("CUDA_VISIBLE_DEVICES hides all GPUs".to_string());
                }
            }
            Ok(nvml)
        }
    }

    impl NvmlBackend for DynNvml {
        fn device_identities(&self) -> Vec<GpuIdentity> {
            self.devices.iter().map(|d| d.identity.clone()).collect()
        }

        fn poll_device(&self, index: u32) -> RawGpuReading {
            let Some(dev) = self.devices.iter().find(|d| d.identity.index == index) else {
                return RawGpuReading::default();
            };
            let handle = dev.handle;

            let power_mw = self.get_power_usage.and_then(|f| {
                let mut v: c_uint = 0;
                (unsafe { f(handle, &mut v) } == NVML_SUCCESS).then_some(v)
            });
            let power_limit_mw = self
                .get_enforced_power_limit
                .and_then(|f| {
                    let mut v: c_uint = 0;
                    (unsafe { f(handle, &mut v) } == NVML_SUCCESS).then_some(v)
                })
                .or_else(|| {
                    self.get_power_mgmt_limit.and_then(|f| {
                        let mut v: c_uint = 0;
                        (unsafe { f(handle, &mut v) } == NVML_SUCCESS).then_some(v)
                    })
                });
            let total_energy_mj = self.get_total_energy.and_then(|f| {
                let mut v: c_ulonglong = 0;
                (unsafe { f(handle, &mut v) } == NVML_SUCCESS).then_some(v)
            });
            let temperature_c = self.get_temperature.and_then(|f| {
                let mut v: c_uint = 0;
                (unsafe { f(handle, NVML_TEMPERATURE_GPU, &mut v) } == NVML_SUCCESS).then_some(v)
            });
            let (gpu_util_pct, mem_util_pct) = self
                .get_utilization
                .and_then(|f| {
                    let mut u = MaybeUninit::<NvmlUtilization>::zeroed();
                    if unsafe { f(handle, u.as_mut_ptr()) } == NVML_SUCCESS {
                        let u = unsafe { u.assume_init() };
                        // Filter out `NVML_VALUE_NOT_AVAILABLE` (`u32::MAX`) or out-of-range values.
                        Some((
                            (u.gpu <= 100).then_some(u.gpu),
                            (u.memory <= 100).then_some(u.memory),
                        ))
                    } else {
                        None
                    }
                })
                .unwrap_or((None, None));
            let clock_graphics_mhz = self.get_clock_info.and_then(|f| {
                let mut v: c_uint = 0;
                (unsafe { f(handle, NVML_CLOCK_GRAPHICS, &mut v) } == NVML_SUCCESS).then_some(v)
            });
            let clock_memory_mhz = self.get_clock_info.and_then(|f| {
                let mut v: c_uint = 0;
                (unsafe { f(handle, NVML_CLOCK_MEM, &mut v) } == NVML_SUCCESS).then_some(v)
            });
            let (memory_used_bytes, memory_total_bytes) = self
                .get_memory_info
                .and_then(|f| {
                    let mut m = MaybeUninit::<NvmlMemory>::zeroed();
                    if unsafe { f(handle, m.as_mut_ptr()) } == NVML_SUCCESS {
                        let m = unsafe { m.assume_init() };
                        Some((Some(m.used), Some(m.total)))
                    } else {
                        None
                    }
                })
                .unwrap_or((None, None));
            let throttle_reasons = self.get_throttle_reasons.and_then(|f| {
                let mut v: c_ulonglong = 0;
                (unsafe { f(handle, &mut v) } == NVML_SUCCESS).then_some(v)
            });

            RawGpuReading {
                power_mw,
                power_limit_mw,
                total_energy_mj,
                temperature_c,
                gpu_util_pct,
                mem_util_pct,
                clock_graphics_mhz,
                clock_memory_mhz,
                memory_used_bytes,
                memory_total_bytes,
                throttle_reasons,
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub(super) fn open_system_nvml() -> Result<Box<dyn NvmlBackend>, String> {
    linux::DynNvml::open().map(|d| Box::new(d) as Box<dyn NvmlBackend>)
}

#[cfg(not(target_os = "linux"))]
pub(super) fn open_system_nvml() -> Result<Box<dyn NvmlBackend>, String> {
    Err("NVML telemetry is only supported on Linux".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_gpus() -> Vec<GpuIdentity> {
        vec![
            GpuIdentity {
                index: 0,
                uuid: "GPU-aaaa-0000".to_string(),
                name: "RTX 3090".to_string(),
                pci_bus_id: "00000000:01:00.0".to_string(),
            },
            GpuIdentity {
                index: 1,
                uuid: "GPU-bbbb-1111".to_string(),
                name: "RTX 3090".to_string(),
                pci_bus_id: "00000000:02:00.0".to_string(),
            },
            GpuIdentity {
                index: 2,
                uuid: "GPU-bbcc-2222".to_string(),
                name: "RTX 3090".to_string(),
                pci_bus_id: "00000000:03:00.0".to_string(),
            },
        ]
    }

    #[test]
    fn cuda_visible_devices_filter_handles_unset_empty_indices_uuids_and_truncation() {
        // Unset keeps all GPUs in order.
        let all = filter_visible_devices(sample_gpus(), |g| g, None);
        assert_eq!(
            all.iter().map(|g| g.index).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );

        // Empty or whitespace hides all GPUs.
        assert!(filter_visible_devices(sample_gpus(), |g| g, Some("")).is_empty());
        assert!(filter_visible_devices(sample_gpus(), |g| g, Some("   ")).is_empty());
        assert!(filter_visible_devices(sample_gpus(), |g| g, Some("-1")).is_empty());

        // Single index and reordered multi-index with deduplication.
        let single = filter_visible_devices(sample_gpus(), |g| g, Some("1"));
        assert_eq!(single.iter().map(|g| g.index).collect::<Vec<_>>(), vec![1]);

        let reordered = filter_visible_devices(sample_gpus(), |g| g, Some("2, 0, 2"));
        assert_eq!(
            reordered.iter().map(|g| g.index).collect::<Vec<_>>(),
            vec![2, 0]
        );

        // Case-insensitive UUID exact and unique prefix match; ambiguous prefix stops parsing.
        let by_uuid = filter_visible_devices(sample_gpus(), |g| g, Some("gpu-bbbb, Gpu-AaAa-0000"));
        assert_eq!(
            by_uuid.iter().map(|g| g.index).collect::<Vec<_>>(),
            vec![1, 0]
        );
        let ambiguous = filter_visible_devices(sample_gpus(), |g| g, Some("GPU-bb"));
        assert!(ambiguous.is_empty());

        // Negative or invalid token terminates parsing (CUDA semantics).
        let truncated = filter_visible_devices(sample_gpus(), |g| g, Some("1,-1,0"));
        assert_eq!(
            truncated.iter().map(|g| g.index).collect::<Vec<_>>(),
            vec![1]
        );
        let invalid = filter_visible_devices(sample_gpus(), |g| g, Some("0,bogus,2"));
        assert_eq!(invalid.iter().map(|g| g.index).collect::<Vec<_>>(), vec![0]);
    }
}
