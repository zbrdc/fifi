//! The one hardware probe behind `doctor` and `check`.
//!
//! Device memory comes from `kernels::cuda` (the same queries the loaders use),
//! and host memory is parsed from `/proc/meminfo` on Linux. Families keep their
//! own admission-time reads for now. This probe is the user-facing report.
//! Consolidating the loaders onto it is follow-up work, not a silent side
//! effect of adding a report.

use super::Probe;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
use crate::family::mem::resource_cost::HardwareClass;
use serde::Serialize;

/// Which native backends are compiled into this binary. A build fact, not
/// a measurement: a compiled-in backend can still find no device.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CompiledBackends {
    pub cuda: bool,
    pub metal: bool,
    pub mlx: bool,
    /// The Vulkan backend for opt-in dense GGUF serving.
    pub vulkan: bool,
}

impl CompiledBackends {
    pub fn of_this_build() -> Self {
        Self {
            cuda: cfg!(all(feature = "native-cuda", target_os = "linux")),
            metal: cfg!(all(
                feature = "native-metal",
                target_os = "macos",
                target_arch = "aarch64"
            )),
            mlx: cfg!(all(
                feature = "native-mlx",
                target_os = "macos",
                target_arch = "aarch64"
            )),
            vulkan: cfg!(feature = "native-vulkan"),
        }
    }

    /// Names the compiled family backends in canonical order.
    pub fn compiled_names(&self) -> Vec<&'static str> {
        let mut names = Vec::new();
        if self.cuda {
            names.push("cuda");
        }
        if self.metal {
            names.push("metal");
        }
        if self.mlx {
            names.push("mlx");
        }
        if self.vulkan {
            names.push("vulkan");
        }
        names
    }

    /// True with no family backend compiled in. This binary serves only the `fake` family.
    pub fn none(&self) -> bool {
        !self.cuda && !self.metal && !self.mlx && !self.vulkan
    }
}

/// CUDA facts. Memory figures are for device 0, the default serving device. A
/// Qwen3.6 engine can also span the devices its `cuda_devices` setting names.
/// That placement has its own planner and receipt at load
/// (`family::qwen::qwen36::cuda::placement`), and this probe does not reproduce
/// it. Multi-device figures are per-device budgets, not one sum.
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
    /// cgroup). The value is read from the same host facts as the pair, so a report plans the
    /// host the way a start does. The value is not part of the report. `None` plans with the
    /// whole OS floor.
    #[serde(skip)]
    pub(crate) mem_floor_bytes: Option<u64>,
    /// This is how the budget was read (`HostFacts::provenance_note`). It is not part of
    /// the report JSON.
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

/// Host facts only. Unlike `probe`, this is safe inside a serving process. It
/// reads the host memory figures and the CPU count, and makes no CUDA call that
/// could latch the backend. The memory pair comes from the one host reader of
/// `family::mem`. That reader reads the cgroup-aware budget the families' host
/// guards admit against. Therefore a preflight plan agrees with the start in a
/// capped container, on every Linux build. For a cgroup tree that cannot be
/// verified, the pair is the bare `/proc/meminfo` figures with a logged `cgroup budget unknown`
/// line. Therefore nothing that worked inside a container goes dark.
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
/// failing closed to [`HardwareClass::IntegratedCuda`] for an unavailable driver query.
#[cfg(test)]
pub(crate) const fn resolve_cuda_hardware_class(integrated: Option<bool>) -> HardwareClass {
    HardwareClass::from_cuda_topology(
        crate::family::hardware_capability::MemoryTopologyClass::from_cuda_integrated(integrated),
    )
}

/// Resolves `(HardwareClass, Option<pci_bus_id>)` for an active serving CUDA context through
/// [`MemoryTopologyClass::from_cuda_integrated`](crate::family::hardware_capability::MemoryTopologyClass::from_cuda_integrated)
/// and the context's cached `cudaDevAttrIntegrated` attribute. That attribute is queried once on
/// first use, without switching active devices or latching the backend.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) fn cuda_hardware_profile_for_context(
    ctx: &crate::kernels::cuda::CudaContext,
) -> (HardwareClass, Option<String>) {
    use crate::family::hardware_capability::MemoryTopologyClass;
    let topology = MemoryTopologyClass::from_cuda_integrated(ctx.is_integrated().ok());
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

pub(crate) fn pci_sysfs_address(bus_id: &str) -> Option<String> {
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
/// bound `bus_id` where known, or the sole NVIDIA display device where unambiguous.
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

/// Source provenance for a [`MeasuredTransportDesc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TransportSource {
    /// Legacy conservative pageable-class defaults (active until a host probe is replay-qualified).
    ConservativeDefault,
    /// Empirically measured pinned H2D/D2H bandwidth and copy-latency floor.
    Measured,
}

/// Shared host-to-device, device-to-host, and peer-link transport descriptor consumed by both
/// `family::mem::kv_expert_arbitrage` and `family::kv_disk::cost_model`.
///
/// Unqualified callers stay on [`MeasuredTransportDesc::conservative_default`] so existing
/// arbitration and restore-cost defaults remain unchanged until replay qualification completes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct MeasuredTransportDesc {
    pub h2d_bytes_per_sec: f64,
    pub d2h_bytes_per_sec: f64,
    pub peer_link_bytes_per_sec: f64,
    pub copy_latency_floor_us: f64,
    pub source: TransportSource,
}

impl MeasuredTransportDesc {
    /// Legacy default host-to-device transfer bandwidth (12.0 GB/s).
    pub const DEFAULT_H2D_BYTES_PER_SEC: f64 = 12.0e9;
    /// Legacy default device-to-host transfer bandwidth (10.0 GB/s).
    pub const DEFAULT_D2H_BYTES_PER_SEC: f64 = 10.0e9;
    /// Legacy default heterogeneous peer-link bandwidth (12.5 GB/s).
    pub const DEFAULT_PEER_LINK_BYTES_PER_SEC: f64 = 12.5e9;

    /// Returns the legacy conservative defaults with [`TransportSource::ConservativeDefault`].
    pub const fn conservative_default() -> Self {
        Self {
            h2d_bytes_per_sec: Self::DEFAULT_H2D_BYTES_PER_SEC,
            d2h_bytes_per_sec: Self::DEFAULT_D2H_BYTES_PER_SEC,
            peer_link_bytes_per_sec: Self::DEFAULT_PEER_LINK_BYTES_PER_SEC,
            copy_latency_floor_us: 0.0,
            source: TransportSource::ConservativeDefault,
        }
    }

    /// Constructs a measured descriptor, rejecting non-finite or out-of-range values.
    pub fn measured(
        h2d_bytes_per_sec: f64,
        d2h_bytes_per_sec: f64,
        peer_link_bytes_per_sec: f64,
        copy_latency_floor_us: f64,
    ) -> Option<Self> {
        if !h2d_bytes_per_sec.is_finite()
            || h2d_bytes_per_sec <= 0.0
            || !d2h_bytes_per_sec.is_finite()
            || d2h_bytes_per_sec <= 0.0
            || !peer_link_bytes_per_sec.is_finite()
            || peer_link_bytes_per_sec <= 0.0
            || !copy_latency_floor_us.is_finite()
            || copy_latency_floor_us < 0.0
        {
            return None;
        }
        Some(Self {
            h2d_bytes_per_sec,
            d2h_bytes_per_sec,
            peer_link_bytes_per_sec,
            copy_latency_floor_us,
            source: TransportSource::Measured,
        })
    }

    /// Returns `true` only for a value populated from an empirical host
    /// measurement.
    pub const fn is_measured(self) -> bool {
        matches!(self.source, TransportSource::Measured)
    }

    /// Transfer time in milliseconds per MiB for the peer link.
    pub fn ms_per_mib_peer_link(self) -> f64 {
        (1_048_576.0 / self.peer_link_bytes_per_sec.max(1.0)) * 1_000.0
    }
}

impl Default for MeasuredTransportDesc {
    fn default() -> Self {
        Self::conservative_default()
    }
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
            backends.metal,
            cfg!(all(
                feature = "native-metal",
                target_os = "macos",
                target_arch = "aarch64"
            ))
        );
        assert_eq!(
            backends.mlx,
            cfg!(all(
                feature = "native-mlx",
                target_os = "macos",
                target_arch = "aarch64"
            ))
        );
        assert_eq!(backends.vulkan, cfg!(feature = "native-vulkan"));
        assert_eq!(
            backends.none(),
            !backends.cuda && !backends.metal && !backends.mlx && !backends.vulkan
        );
    }

    #[test]
    fn compiled_backends_names_and_none_cover_metal_and_vulkan() {
        let none = CompiledBackends {
            cuda: false,
            metal: false,
            mlx: false,
            vulkan: false,
        };
        assert!(none.none());
        assert!(none.compiled_names().is_empty());

        let vulkan_only = CompiledBackends {
            cuda: false,
            metal: false,
            mlx: false,
            vulkan: true,
        };
        assert!(!vulkan_only.none());
        assert_eq!(vulkan_only.compiled_names(), vec!["vulkan"]);

        let metal_only = CompiledBackends {
            cuda: false,
            metal: true,
            mlx: false,
            vulkan: false,
        };
        assert!(!metal_only.none());
        assert_eq!(metal_only.compiled_names(), vec!["metal"]);

        let all = CompiledBackends {
            cuda: true,
            metal: true,
            mlx: true,
            vulkan: true,
        };
        assert!(!all.none());
        assert_eq!(all.compiled_names(), vec!["cuda", "metal", "mlx", "vulkan"]);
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

    #[test]
    fn measured_transport_desc_defaults_and_validation() {
        let def = super::MeasuredTransportDesc::conservative_default();
        assert!(!def.is_measured());
        assert_eq!(def.h2d_bytes_per_sec, 12.0e9);
        assert_eq!(def.d2h_bytes_per_sec, 10.0e9);
        assert_eq!(def.peer_link_bytes_per_sec, 12.5e9);
        assert_eq!(def.copy_latency_floor_us, 0.0);
        // 1 MiB / 12.5 GB/s = 0.08388608 ms (matches legacy 0.084 ms/MiB constant).
        assert!((def.ms_per_mib_peer_link() - 0.083_886_08).abs() < 1e-9);

        assert!(super::MeasuredTransportDesc::measured(0.0, 10e9, 10e9, 0.0).is_none());
        assert!(super::MeasuredTransportDesc::measured(10e9, f64::NAN, 10e9, 0.0).is_none());
        assert!(super::MeasuredTransportDesc::measured(10e9, 10e9, -1.0, 0.0).is_none());
        assert!(super::MeasuredTransportDesc::measured(10e9, 10e9, 10e9, -0.1).is_none());

        let meas = super::MeasuredTransportDesc::measured(24.0e9, 20.0e9, 25.0e9, 14.0).unwrap();
        assert!(meas.is_measured());
        assert!((meas.ms_per_mib_peer_link() - 0.041_943_04).abs() < 1e-9);

        let untouched = crate::family::mem::kv_expert_arbitrage::ArbitratorConfig::default()
            .with_transport_desc(def);
        assert_eq!(untouched.park_transfer_ms_per_mib, 0.084);
        assert_eq!(untouched.active_reload_ms_per_mib, 0.168);

        let updated = crate::family::mem::kv_expert_arbitrage::ArbitratorConfig::default()
            .with_transport_desc(meas);
        assert!((updated.park_transfer_ms_per_mib - meas.ms_per_mib_peer_link()).abs() < 1e-12);
        assert!(
            (updated.active_reload_ms_per_mib - meas.ms_per_mib_peer_link() * 2.0).abs() < 1e-12
        );
    }
}
