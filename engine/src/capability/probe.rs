//! The one hardware probe behind `doctor` and `check`.
//!
//! Device memory comes from `kernels::cuda` (the same queries the loaders
//! use); host memory is parsed from `/proc/meminfo` on Linux. Families keep
//! their own admission-time reads for now; this probe is the user-facing
//! report, and consolidating the loaders onto it is follow-up work, not a
//! silent side effect of adding a report.

use super::Probe;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
use crate::family::mem::resource_cost::HardwareClass;
use serde::Serialize;

/// Which native backends are compiled into this binary. A build fact, not
/// a measurement: a compiled-in backend can still find no device.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CompiledBackends {
    pub cuda: bool,
    pub mlx: bool,
}

impl CompiledBackends {
    pub fn of_this_build() -> Self {
        Self {
            cuda: cfg!(all(feature = "native-cuda", target_os = "linux")),
            mlx: cfg!(all(
                feature = "native-mlx",
                target_os = "macos",
                target_arch = "aarch64"
            )),
        }
    }

    /// True when no GPU backend is compiled in: this binary can serve only
    /// the `fake` family, whatever the machine holds.
    pub fn none(&self) -> bool {
        !self.cuda && !self.mlx
    }
}

/// CUDA facts. Memory figures are for device 0, the default serving
/// device. A Qwen3.6 engine can also span the devices its
/// `cuda_devices` setting names; that placement has its own planner
/// and receipt at load (`family::qwen::qwen36::cuda::placement`), and this
/// probe does not reproduce it — multi-device figures are per-device
/// budgets, not one sum.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CudaFacts {
    pub device_count: Probe<usize>,
    pub first_device_integrated: Probe<bool>,
    pub first_device_free_bytes: Probe<u64>,
    pub first_device_total_bytes: Probe<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct HostFacts {
    pub mem_total_bytes: Probe<u64>,
    pub mem_available_bytes: Probe<u64>,
    /// The bytes of the budget a host plan keeps back (the OS floor, less inside a binding
    /// cgroup): read from the same host facts as the pair, so a report plans the host the way
    /// a start does. Not part of the report; `None` plans with the whole OS floor.
    #[serde(skip)]
    pub(crate) mem_floor_bytes: Option<u64>,
    /// How the budget was read (`HostFacts::provenance_note`); not part of the report JSON.
    #[serde(skip)]
    pub(crate) mem_provenance: Option<String>,
    pub cpu_threads: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct HardwareFacts {
    pub backends: CompiledBackends,
    pub cuda: CudaFacts,
    pub host: HostFacts,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn unavailable<T>(error: &crate::EngError) -> Probe<T> {
    Probe::Unavailable(super::describe_error(error))
}

/// Probe this machine once. Never call from a serving process: a failed
/// CUDA query latches the backend terminal (see the module docs).
pub fn probe() -> HardwareFacts {
    let backends = CompiledBackends::of_this_build();
    let cuda = if backends.cuda {
        probe_cuda()
    } else {
        let reason = "the CUDA backend is not compiled into this build".to_string();
        CudaFacts {
            device_count: Probe::Unavailable(reason.clone()),
            first_device_integrated: Probe::Unavailable(reason.clone()),
            first_device_free_bytes: Probe::Unavailable(reason.clone()),
            first_device_total_bytes: Probe::Unavailable(reason),
        }
    };
    HardwareFacts {
        backends,
        cuda,
        host: probe_host(),
    }
}

#[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
fn probe_cuda() -> CudaFacts {
    // `probe` only calls this when the same cfg compiled the backend in;
    // this arm exists so non-CUDA builds (which have no `kernels::cuda`
    // module at all) still type-check.
    let reason = "the CUDA backend is not compiled into this build".to_string();
    CudaFacts {
        device_count: Probe::Unavailable(reason.clone()),
        first_device_integrated: Probe::Unavailable(reason.clone()),
        first_device_free_bytes: Probe::Unavailable(reason.clone()),
        first_device_total_bytes: Probe::Unavailable(reason),
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn probe_cuda() -> CudaFacts {
    let count = crate::kernels::cuda::device_count();
    let device_count = match &count {
        Ok(n) => Probe::Measured(*n),
        Err(error) => unavailable(error),
    };
    if count != Ok(1) && !matches!(count, Ok(n) if n > 1) {
        let reason = match count {
            Ok(_) => "no CUDA device is present".to_string(),
            Err(error) => super::describe_error(&error),
        };
        return CudaFacts {
            device_count,
            first_device_integrated: Probe::Unavailable(reason.clone()),
            first_device_free_bytes: Probe::Unavailable(reason.clone()),
            first_device_total_bytes: Probe::Unavailable(reason),
        };
    }
    let integrated = match crate::kernels::cuda::device_is_integrated() {
        Ok(value) => Probe::Measured(value),
        Err(error) => unavailable(&error),
    };
    let (free, total) = match crate::kernels::cuda::memory_info_first_device() {
        Ok((free, total)) => (Probe::Measured(free as u64), Probe::Measured(total as u64)),
        Err(error) => (unavailable(&error), unavailable(&error)),
    };
    CudaFacts {
        device_count,
        first_device_integrated: integrated,
        first_device_free_bytes: free,
        first_device_total_bytes: total,
    }
}

/// Host facts only. Unlike `probe`, this is safe inside a serving
/// process: it reads the host memory figures and the CPU count, and makes no
/// CUDA call that could latch the backend. The memory pair comes from the
/// one host reader of `family::mem` (the cgroup-aware budget the families'
/// host guards admit against, so a preflight plan agrees with the start in a
/// capped container, on every Linux build); when the cgroup tree cannot be
/// verified, the pair is the bare `/proc/meminfo` figures with a logged
/// `cgroup budget unknown` line, so nothing that worked inside a container
/// goes dark.
pub(crate) fn probe_host() -> HostFacts {
    let (total, available, floor, provenance) = read_meminfo().map_or_else(
        |reason| {
            (
                Probe::Unavailable(reason.clone()),
                Probe::Unavailable(reason),
                None,
                None,
            )
        },
        |(total, available, floor, note)| {
            (
                Probe::Measured(total),
                Probe::Measured(available),
                Some(floor),
                Some(note),
            )
        },
    );
    HostFacts {
        mem_total_bytes: total,
        mem_available_bytes: available,
        mem_floor_bytes: floor,
        mem_provenance: provenance,
        cpu_threads: std::thread::available_parallelism().map_or(1, usize::from),
    }
}

fn read_meminfo() -> Result<(u64, u64, u64, String), String> {
    #[cfg(target_os = "linux")]
    {
        crate::family::mem::HostFacts::read("Hardware facts", "the host")
            .map(|host| {
                (
                    host.total(),
                    host.budget(),
                    host.kept_back(),
                    host.provenance_note(),
                )
            })
            .map_err(|error| format!("the host memory probe refused: {error:?}"))
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err("host memory probing is implemented on Linux only; on the MLX arm the load-time session plan is the memory authority".to_string())
    }
}

/// Resolves integrated vs discrete CUDA [`HardwareClass`] through the authoritative
/// [`MemoryTopologyClass`](crate::family::hardware_capability::MemoryTopologyClass) contract,
/// failing closed to [`HardwareClass::IntegratedCuda`] when the driver query is unavailable.
#[cfg(test)]
pub(crate) const fn resolve_cuda_hardware_class(integrated: Option<bool>) -> HardwareClass {
    HardwareClass::from_cuda_topology(
        crate::family::hardware_capability::MemoryTopologyClass::from_cuda_integrated(integrated),
    )
}

/// Resolves `(HardwareClass, Option<pci_bus_id>)` for an active serving CUDA context through
/// [`MemoryTopologyClass::from_cuda_context`](crate::family::hardware_capability::MemoryTopologyClass::from_cuda_context)
/// and the context's cached attributes (without switching active devices or latching the backend).
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn cuda_hardware_profile_for_context(
    ctx: &crate::kernels::cuda::CudaContext,
) -> (HardwareClass, Option<String>) {
    use crate::family::hardware_capability::MemoryTopologyClass;
    let topology = MemoryTopologyClass::from_cuda_context(ctx);
    let hardware = HardwareClass::from_cuda_topology(topology);
    let bus_id = if topology == MemoryTopologyClass::Discrete {
        ctx.device_attributes_cached()
            .ok()
            .map(|attrs| attrs.bus_id.clone())
            .filter(|id| !id.is_empty())
    } else {
        None
    };
    (hardware, bus_id)
}

#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(dead_code)
)]
fn pci_sysfs_address(bus_id: &str) -> Option<String> {
    let normalized = bus_id.trim().to_ascii_lowercase();
    let (domain, address) = normalized.split_once(':')?;
    if !(4..=8).contains(&domain.len()) || !domain.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let [bus_hi, bus_lo, b':', slot_hi, slot_lo, b'.', function] = address.as_bytes() else {
        return None;
    };
    if !bus_hi.is_ascii_hexdigit()
        || !bus_lo.is_ascii_hexdigit()
        || !matches!(slot_hi, b'0'..=b'1')
        || !slot_lo.is_ascii_hexdigit()
        || !matches!(function, b'0'..=b'7')
    {
        return None;
    }
    let domain = u32::from_str_radix(domain, 16).ok()?;
    Some(format!("{domain:04x}:{address}"))
}

#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(dead_code)
)]
fn parse_pcie_link_generation(text: &str) -> Option<u32> {
    let gts: f64 = text.split_whitespace().next()?.parse().ok()?;
    [32.0, 16.0, 8.0, 5.0, 2.5]
        .iter()
        .position(|rate| gts >= *rate)
        .map(|index| (5 - index) as u32)
}

#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(dead_code)
)]
fn read_pcie_link_in_dir(device_dir: &std::path::Path, speed_attr: &str) -> (u32, u32) {
    let link_gen = std::fs::read_to_string(device_dir.join(speed_attr))
        .ok()
        .and_then(|text| parse_pcie_link_generation(&text))
        .unwrap_or(0);
    let width = std::fs::read_to_string(device_dir.join("current_link_width"))
        .ok()
        .and_then(|text| text.trim().parse().ok())
        .unwrap_or(0);
    (link_gen, width)
}

/// Authoritative sysfs PCIe link capability reader (`max_link_speed` + `current_link_width`)
/// shared with `capability::tuning::HardwareFacts`. Accepts Linux and driver PCI addresses.
#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(dead_code)
)]
pub(crate) fn pcie_max_link_of(bus_id: &str, sysfs_root: &std::path::Path) -> (u32, u32) {
    let Some(address) = pci_sysfs_address(bus_id) else {
        return (0, 0);
    };
    read_pcie_link_in_dir(&sysfs_root.join(address), "max_link_speed")
}

#[cfg(target_os = "linux")]
#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(dead_code)
)]
pub(crate) fn active_nvidia_pcie_link_in(
    bus_id: Option<&str>,
    sysfs_root: &std::path::Path,
) -> Option<(u32, u32)> {
    let path = if let Some(bus_id) = bus_id {
        sysfs_root.join(pci_sysfs_address(bus_id)?)
    } else {
        let mut gpus = std::fs::read_dir(sysfs_root)
            .ok()?
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                std::fs::read_to_string(path.join("vendor"))
                    .is_ok_and(|vendor| vendor.trim() == "0x10de")
                    && std::fs::read_to_string(path.join("class"))
                        .is_ok_and(|class| class.trim().starts_with("0x03"))
            });
        // Count device identities before reading their rates. An unreadable link on a second
        // GPU does not establish that the context belongs to the first GPU.
        let only_gpu = gpus.next()?;
        if gpus.next().is_some() {
            return None;
        }
        only_gpu
    };
    let (link_gen, width) = read_pcie_link_in_dir(&path, "current_link_speed");
    (link_gen > 0 && width > 0).then_some((link_gen, width))
}

/// Returns the live negotiated `(generation, width)` from `/sys/bus/pci/devices` using the
/// bound `bus_id` when known, or the sole NVIDIA display device when unambiguous.
#[cfg(target_os = "linux")]
#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(dead_code)
)]
pub(crate) fn active_nvidia_pcie_link(bus_id: Option<&str>) -> Option<(u32, u32)> {
    active_nvidia_pcie_link_in(bus_id, std::path::Path::new("/sys/bus/pci/devices"))
}

#[cfg(not(target_os = "linux"))]
#[cfg_attr(
    not(any(test, all(feature = "native-cuda", target_os = "linux"))),
    allow(dead_code)
)]
pub(crate) fn active_nvidia_pcie_link(_bus_id: Option<&str>) -> Option<(u32, u32)> {
    None
}

#[cfg(test)]
mod tests {
    use super::CompiledBackends;

    /// `check` and the starts read the host through one function, so one machine has one
    /// budget whichever build asks: the report's total is the starts' total.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_report_reads_the_host_through_the_one_reader() {
        let report = super::probe_host();
        let facts = crate::family::mem::HostFacts::read("the test", "the test").unwrap();
        assert_eq!(
            report.mem_total_bytes,
            super::Probe::Measured(facts.total())
        );
        assert!(matches!(
            report.mem_available_bytes,
            super::Probe::Measured(bytes) if bytes > 0 && bytes <= facts.total()
        ));
    }

    #[test]
    fn compiled_backends_match_the_feature_gates() {
        let backends = CompiledBackends::of_this_build();
        assert_eq!(
            backends.cuda,
            cfg!(all(feature = "native-cuda", target_os = "linux"))
        );
        assert_eq!(
            backends.mlx,
            cfg!(all(
                feature = "native-mlx",
                target_os = "macos",
                target_arch = "aarch64"
            ))
        );
        assert_eq!(backends.none(), !backends.cuda && !backends.mlx);
    }

    #[test]
    fn cuda_hardware_classification_fails_closed_to_integrated() {
        use crate::family::mem::resource_cost::HardwareClass;
        assert_eq!(
            super::resolve_cuda_hardware_class(Some(false)),
            HardwareClass::DiscreteCuda
        );
        assert_eq!(
            super::resolve_cuda_hardware_class(Some(true)),
            HardwareClass::IntegratedCuda
        );
        assert_eq!(
            super::resolve_cuda_hardware_class(None),
            HardwareClass::IntegratedCuda
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn active_pcie_link_matches_the_device_and_rejects_ambiguous_discovery() {
        let sysfs = tempfile::tempdir().unwrap();
        let base = sysfs.path();
        let first = base.join("0000:05:00.0");
        let second = base.join("0000:0b:00.0");
        for device in [&first, &second] {
            std::fs::create_dir(device).unwrap();
            std::fs::write(device.join("vendor"), "0x10de\n").unwrap();
            std::fs::write(device.join("class"), "0x030200\n").unwrap();
        }
        std::fs::write(first.join("current_link_speed"), "8.0 GT/s PCIe\n").unwrap();
        std::fs::write(first.join("current_link_width"), "4\n").unwrap();

        assert_eq!(super::active_nvidia_pcie_link_in(None, base), None);
        assert_eq!(
            super::active_nvidia_pcie_link_in(Some("0000:05:00.0"), base),
            Some((3, 4))
        );
        assert_eq!(
            super::active_nvidia_pcie_link_in(Some("0000:0b:00.0"), base),
            None
        );
        std::fs::write(second.join("current_link_speed"), "16.0 GT/s PCIe\n").unwrap();
        std::fs::write(second.join("current_link_width"), "16\n").unwrap();
        std::fs::write(second.join("max_link_speed"), "32.0 GT/s PCIe\n").unwrap();
        assert_eq!(
            super::active_nvidia_pcie_link_in(Some(" 00000000:0B:00.0 "), base),
            Some((4, 16))
        );
        assert_eq!(super::pcie_max_link_of("00000000:0B:00.0", base), (5, 16));
        assert_eq!(
            super::active_nvidia_pcie_link_in(Some("bad-id"), base),
            None
        );

        std::fs::write(second.join("vendor"), "0x1002\n").unwrap();
        assert_eq!(super::active_nvidia_pcie_link_in(None, base), Some((3, 4)));
    }
}
