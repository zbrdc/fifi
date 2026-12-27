//! Opt-in, read-only, low-frequency (1 Hz) native NVML GPU telemetry and
//! serving energy-efficiency accounting.
//!
//! Activated by `FIFI_NVML_TELEMETRY=1` (default `0`). In the disabled state, the process
//! loads no NVML library, spawns no background thread, and leaves the server's `/metrics` and
//! `/v1/slo` outputs unchanged.
//!
//! Design properties:
//! - **Off the hot path**: a dedicated `nvml-telemetry` thread wakes once per second on a
//!   `Condvar`, updates an `RwLock<NvmlTelemetrySnapshot>`, and exits immediately on `Drop`.
//! - **Read-only & resilient**: dynamically loads `libnvidia-ml.so.1` with query-only symbols.
//!   Missing libraries, driver/init failures, or per-metric permission errors degrade gracefully
//!   without blocking serving.
//! - **Honest efficiency accounting**: keeps request-level energy per token, active vs idle GPU
//!   energy, phase-attributed prefill/decode estimates, and SLO-timely tokens/J explicitly
//!   separated. These stay alongside the raw cumulative counters for exact Prometheus `rate()`.

mod ffi;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::EngError;
use crate::sched::slo::SloConfig;

/// Opt-in environment switch (`0` or `1`, default `0`) enabling 1 Hz read-only NVML telemetry.
pub(crate) const NVML_TELEMETRY_VAR: &str = "FIFI_NVML_TELEMETRY";

/// Default background sampling interval (1 Hz).
pub(crate) const DEFAULT_SAMPLE_INTERVAL: Duration = Duration::from_secs(1);

/// NVML clock event / throttle reason bitmask constants from `nvml.h`.
const REASON_GPU_IDLE: u64 = 0x001;
const REASON_APP_CLOCKS: u64 = 0x002;
const REASON_SW_POWER_CAP: u64 = 0x004;
const REASON_HW_SLOWDOWN: u64 = 0x008;
const REASON_SYNC_BOOST: u64 = 0x010;
const REASON_SW_THERMAL: u64 = 0x020;
const REASON_HW_THERMAL: u64 = 0x040;
const REASON_HW_POWER_BRAKE: u64 = 0x080;
const REASON_DISPLAY_CLOCK: u64 = 0x100;

/// Bitmask of active power or thermal throttling reasons (excluding benign `gpu_idle`).
const POWER_OR_THERMAL_MASK: u64 = REASON_SW_POWER_CAP
    | REASON_HW_SLOWDOWN
    | REASON_SW_THERMAL
    | REASON_HW_THERMAL
    | REASON_HW_POWER_BRAKE;

/// Parses [`NVML_TELEMETRY_VAR`]: unset or `"0"` disables NVML telemetry. `"1"` enables it. The
/// function refuses any other value with `BadRequest`.
pub(crate) fn parse_nvml_telemetry_env(raw: Option<&str>) -> Result<bool, EngError> {
    match raw {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(EngError::BadRequest(format!(
            "{NVML_TELEMETRY_VAR} must be '0' or '1', got '{other}'"
        ))),
    }
}

/// Validates [`NVML_TELEMETRY_VAR`] from the process environment (rejecting non-UTF-8).
pub(crate) fn read_nvml_telemetry_env() -> Result<bool, EngError> {
    match std::env::var(NVML_TELEMETRY_VAR) {
        Ok(value) => parse_nvml_telemetry_env(Some(&value)),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(std::env::VarError::NotUnicode(_)) => Err(EngError::BadRequest(format!(
            "{NVML_TELEMETRY_VAR} must be valid UTF-8 ('0' or '1')"
        ))),
    }
}

/// Stable per-GPU hardware identifiers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct GpuIdentity {
    pub(crate) index: u32,
    pub(crate) uuid: String,
    pub(crate) name: String,
    pub(crate) pci_bus_id: String,
}

/// Single point-in-time raw read from NVML for one GPU.
#[derive(Clone, Debug, Default)]
pub(super) struct RawGpuReading {
    pub(super) power_mw: Option<u32>,
    pub(super) power_limit_mw: Option<u32>,
    pub(super) total_energy_mj: Option<u64>,
    pub(super) temperature_c: Option<u32>,
    pub(super) gpu_util_pct: Option<u32>,
    pub(super) mem_util_pct: Option<u32>,
    pub(super) clock_graphics_mhz: Option<u32>,
    pub(super) clock_memory_mhz: Option<u32>,
    pub(super) memory_used_bytes: Option<u64>,
    pub(super) memory_total_bytes: Option<u64>,
    pub(super) throttle_reasons: Option<u64>,
}

/// Abstract read-only NVML backend so all sampling, energy-delta, throttle-decoding,
/// and efficiency logic can be unit-tested deterministically without GPU hardware.
pub(super) trait NvmlBackend: Send {
    fn device_identities(&self) -> Vec<GpuIdentity>;
    fn poll_device(&self, index: u32) -> RawGpuReading;
}

/// Decoded NVML clock throttle state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct ThrottleStatus {
    pub(crate) raw_mask: u64,
    pub(crate) power_or_thermal_throttled: bool,
    pub(crate) active_reasons: Vec<&'static str>,
}

/// Decodes an NVML `nvmlClocksEventReasons` / `nvmlClocksThrottleReasons` bitmask.
pub(crate) fn decode_throttle_reasons(mask: u64) -> ThrottleStatus {
    const TABLE: &[(u64, &str)] = &[
        (REASON_GPU_IDLE, "gpu_idle"),
        (REASON_APP_CLOCKS, "applications_clocks_setting"),
        (REASON_SW_POWER_CAP, "sw_power_cap"),
        (REASON_HW_SLOWDOWN, "hw_slowdown"),
        (REASON_SYNC_BOOST, "sync_boost"),
        (REASON_SW_THERMAL, "sw_thermal_slowdown"),
        (REASON_HW_THERMAL, "hw_thermal_slowdown"),
        (REASON_HW_POWER_BRAKE, "hw_power_brake_slowdown"),
        (REASON_DISPLAY_CLOCK, "display_clock_setting"),
    ];
    let active_reasons = TABLE
        .iter()
        .filter_map(|&(bit, label)| ((mask & bit) != 0).then_some(label))
        .collect();
    ThrottleStatus {
        raw_mask: mask,
        power_or_thermal_throttled: (mask & POWER_OR_THERMAL_MASK) != 0,
        active_reasons,
    }
}

/// How a GPU's cumulative energy counter was obtained.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum EnergySource {
    HardwareCounter,
    PowerIntegration,
    Unavailable,
}

impl EnergySource {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::HardwareCounter => "hardware_counter",
            Self::PowerIntegration => "power_integration",
            Self::Unavailable => "unavailable",
        }
    }
}

/// Latest telemetry snapshot for one GPU.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct GpuSnapshot {
    pub(crate) identity: GpuIdentity,
    pub(crate) power_watts: Option<f64>,
    pub(crate) power_limit_watts: Option<f64>,
    pub(crate) energy_joules_total: f64,
    pub(crate) active_energy_joules_total: f64,
    pub(crate) idle_energy_joules_total: f64,
    pub(crate) energy_source: EnergySource,
    pub(crate) temperature_celsius: Option<u32>,
    pub(crate) gpu_utilization_pct: Option<u32>,
    pub(crate) memory_utilization_pct: Option<u32>,
    pub(crate) clock_graphics_mhz: Option<u32>,
    pub(crate) clock_memory_mhz: Option<u32>,
    pub(crate) memory_used_bytes: Option<u64>,
    pub(crate) memory_total_bytes: Option<u64>,
    pub(crate) throttle: Option<ThrottleStatus>,
}

/// Lock-free process-wide serving counters updated once per completed inference request.
#[derive(Default)]
pub(crate) struct ServingTokenCounters {
    completed_requests: AtomicU64,
    prompt_tokens: AtomicU64,
    prefill_tokens: AtomicU64,
    decode_tokens: AtomicU64,
    timely_decode_tokens: AtomicU64,
    prefill_time_us: AtomicU64,
    decode_time_us: AtomicU64,
}

/// Point-in-time snapshot of [`ServingTokenCounters`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub(crate) struct ServingTokenSnapshot {
    pub(crate) completed_requests: u64,
    pub(crate) prompt_tokens: u64,
    pub(crate) prefill_tokens: u64,
    pub(crate) decode_tokens: u64,
    pub(crate) timely_decode_tokens: u64,
    pub(crate) prefill_time_us: u64,
    pub(crate) decode_time_us: u64,
}

/// Token counts, phase durations, and optional active SLO contract for one completed request.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CompletedRequestStats {
    pub(crate) prompt_tokens: u32,
    pub(crate) reused_tokens: u32,
    pub(crate) completion_tokens: u32,
    pub(crate) prefill: Option<Duration>,
    pub(crate) decode: Option<(u32, Duration)>,
    pub(crate) first_token: Option<Duration>,
    pub(crate) slo: Option<SloConfig>,
}

impl ServingTokenCounters {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Records one completed inference request (lock-free relaxed atomics).
    ///
    /// - `prefill_tokens` counts freshly prefilled prompt tokens (`prompt_tokens - reused_tokens`).
    /// - `timely_decode_tokens` counts `completion_tokens` for a request that satisfied every
    ///   configured budget and whose `slo` defines an explicit TTFT or TPOT contract.
    pub(crate) fn record_completed(&self, req: CompletedRequestStats) {
        let freshly_prefilled = req.prompt_tokens.saturating_sub(req.reused_tokens);
        self.completed_requests.fetch_add(1, Ordering::Relaxed);
        self.prompt_tokens
            .fetch_add(u64::from(req.prompt_tokens), Ordering::Relaxed);
        self.prefill_tokens
            .fetch_add(u64::from(freshly_prefilled), Ordering::Relaxed);
        self.decode_tokens
            .fetch_add(u64::from(req.completion_tokens), Ordering::Relaxed);

        if let Some(d) = req.prefill {
            let us = u64::try_from(d.as_micros()).unwrap_or(u64::MAX);
            self.prefill_time_us.fetch_add(us, Ordering::Relaxed);
        }
        if let Some((_, d)) = req.decode {
            let us = u64::try_from(d.as_micros()).unwrap_or(u64::MAX);
            self.decode_time_us.fetch_add(us, Ordering::Relaxed);
        }

        if let Some(cfg) = req.slo
            && cfg.mode != crate::sched::slo::SloMode::Off
            && (cfg.ttft_slo_ms.is_some() || cfg.tpot_slo_ms.is_some())
            && is_timely(cfg, req.first_token, req.decode)
        {
            self.timely_decode_tokens
                .fetch_add(u64::from(req.completion_tokens), Ordering::Relaxed);
        }
    }

    pub(crate) fn snapshot(&self) -> ServingTokenSnapshot {
        ServingTokenSnapshot {
            completed_requests: self.completed_requests.load(Ordering::Relaxed),
            prompt_tokens: self.prompt_tokens.load(Ordering::Relaxed),
            prefill_tokens: self.prefill_tokens.load(Ordering::Relaxed),
            decode_tokens: self.decode_tokens.load(Ordering::Relaxed),
            timely_decode_tokens: self.timely_decode_tokens.load(Ordering::Relaxed),
            prefill_time_us: self.prefill_time_us.load(Ordering::Relaxed),
            decode_time_us: self.decode_time_us.load(Ordering::Relaxed),
        }
    }
}

fn is_timely(
    cfg: SloConfig,
    first_token: Option<Duration>,
    decode: Option<(u32, Duration)>,
) -> bool {
    if let Some(ttft_budget_ms) = cfg.ttft_slo_ms {
        let Some(ttft) = first_token else {
            return false;
        };
        if ttft.as_secs_f64() * 1000.0 > ttft_budget_ms {
            return false;
        }
    }
    if let Some(tpot_budget_ms) = cfg.tpot_slo_ms
        && let Some((toks, dur)) = decode
        && toks > 0
    {
        let tpot_ms = (dur.as_secs_f64() * 1000.0) / f64::from(toks);
        if tpot_ms > tpot_budget_ms {
            return false;
        }
    }
    true
}

/// Serving energy efficiency summary separating request-level totals, phase-attributed
/// active-energy estimates, and SLO-timely tokens/J.
#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct ServingEfficiency {
    pub(crate) tokens: ServingTokenSnapshot,
    pub(crate) total_gpu_energy_joules: f64,
    pub(crate) active_gpu_energy_joules: f64,
    pub(crate) idle_gpu_energy_joules: f64,
    /// Request-level energy per completed request (includes prefill + decode + idle overhead).
    pub(crate) joules_per_completed_request: Option<f64>,
    /// Request-level energy per total processed token (`prefill + decode`).
    pub(crate) joules_per_total_token: Option<f64>,
    pub(crate) total_tokens_per_joule: Option<f64>,
    /// Request-level energy divided by generated decode tokens (explicitly includes prefill).
    pub(crate) joules_per_decode_token_request_level: Option<f64>,
    pub(crate) decode_tokens_per_joule_request_level: Option<f64>,
    /// Phase-attributed estimate: `active_gpu_energy * prefill_time_share / prefill_tokens`.
    pub(crate) joules_per_prefill_token_phase_est: Option<f64>,
    pub(crate) prefill_tokens_per_joule_phase_est: Option<f64>,
    /// Phase-attributed estimate: `active_gpu_energy * decode_time_share / decode_tokens`.
    pub(crate) joules_per_decode_token_phase_est: Option<f64>,
    pub(crate) decode_tokens_per_joule_phase_est: Option<f64>,
    /// SLO-timely decode tokens per total GPU joule (populated for an active SLO contract).
    pub(crate) timely_decode_tokens_per_joule: Option<f64>,
    pub(crate) joules_per_timely_decode_token: Option<f64>,
}

fn ratio(num: f64, den: f64) -> Option<f64> {
    if den > 0.0 && num.is_finite() && den.is_finite() {
        let v = num / den;
        v.is_finite().then_some(v)
    } else {
        None
    }
}

pub(crate) fn compute_efficiency(
    tokens: ServingTokenSnapshot,
    total_j: f64,
    active_j: f64,
    idle_j: f64,
) -> ServingEfficiency {
    let total_tokens = tokens.prefill_tokens.saturating_add(tokens.decode_tokens) as f64;
    let prefill_tokens = tokens.prefill_tokens as f64;
    let decode_tokens = tokens.decode_tokens as f64;
    let timely_tokens = tokens.timely_decode_tokens as f64;
    let completed = tokens.completed_requests as f64;
    let has_energy = total_j > 0.0;

    let total_phase_us = tokens.prefill_time_us.saturating_add(tokens.decode_time_us) as f64;
    let (prefill_j_est, decode_j_est) = if total_phase_us > 0.0 && active_j > 0.0 {
        let pf_share = (tokens.prefill_time_us as f64) / total_phase_us;
        let dc_share = (tokens.decode_time_us as f64) / total_phase_us;
        (active_j * pf_share, active_j * dc_share)
    } else {
        (0.0, 0.0)
    };

    ServingEfficiency {
        tokens,
        total_gpu_energy_joules: total_j,
        active_gpu_energy_joules: active_j,
        idle_gpu_energy_joules: idle_j,
        joules_per_completed_request: has_energy.then(|| ratio(total_j, completed)).flatten(),
        joules_per_total_token: has_energy.then(|| ratio(total_j, total_tokens)).flatten(),
        total_tokens_per_joule: (has_energy && total_tokens > 0.0)
            .then(|| ratio(total_tokens, total_j))
            .flatten(),
        joules_per_decode_token_request_level: has_energy
            .then(|| ratio(total_j, decode_tokens))
            .flatten(),
        decode_tokens_per_joule_request_level: (has_energy && decode_tokens > 0.0)
            .then(|| ratio(decode_tokens, total_j))
            .flatten(),
        joules_per_prefill_token_phase_est: (prefill_j_est > 0.0)
            .then(|| ratio(prefill_j_est, prefill_tokens))
            .flatten(),
        prefill_tokens_per_joule_phase_est: (prefill_j_est > 0.0 && prefill_tokens > 0.0)
            .then(|| ratio(prefill_tokens, prefill_j_est))
            .flatten(),
        joules_per_decode_token_phase_est: (decode_j_est > 0.0)
            .then(|| ratio(decode_j_est, decode_tokens))
            .flatten(),
        decode_tokens_per_joule_phase_est: (decode_j_est > 0.0 && decode_tokens > 0.0)
            .then(|| ratio(decode_tokens, decode_j_est))
            .flatten(),
        timely_decode_tokens_per_joule: (has_energy && timely_tokens > 0.0)
            .then(|| ratio(timely_tokens, total_j))
            .flatten(),
        joules_per_timely_decode_token: (has_energy && timely_tokens > 0.0)
            .then(|| ratio(total_j, timely_tokens))
            .flatten(),
    }
}

/// Complete NVML telemetry snapshot exposed to `/metrics` and `/v1/slo`.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct NvmlTelemetrySnapshot {
    pub(crate) available: bool,
    pub(crate) unavailable_reason: Option<String>,
    pub(crate) sample_interval_ms: u64,
    pub(crate) samples_total: u64,
    pub(crate) gpus: Vec<GpuSnapshot>,
    pub(crate) serving_efficiency: ServingEfficiency,
}

struct DeviceAccum {
    identity: GpuIdentity,
    last_energy_mj: Option<u64>,
    last_power_w: Option<f64>,
    last_sample: Option<Instant>,
    energy_joules_total: f64,
    active_energy_joules_total: f64,
    idle_energy_joules_total: f64,
    energy_source: EnergySource,
}

impl DeviceAccum {
    fn new(identity: GpuIdentity) -> Self {
        Self {
            identity,
            last_energy_mj: None,
            last_power_w: None,
            last_sample: None,
            energy_joules_total: 0.0,
            active_energy_joules_total: 0.0,
            idle_energy_joules_total: 0.0,
            energy_source: EnergySource::Unavailable,
        }
    }

    fn update(&mut self, reading: &RawGpuReading, now: Instant, is_active: bool) -> GpuSnapshot {
        let power_w = reading.power_mw.map(|mw| f64::from(mw) / 1000.0);
        let power_limit_w = reading.power_limit_mw.map(|mw| f64::from(mw) / 1000.0);

        let delta_j = match (
            self.last_sample,
            self.last_energy_mj,
            reading.total_energy_mj,
        ) {
            (Some(_), Some(prev_mj), Some(cur_mj)) if cur_mj >= prev_mj => {
                self.energy_source = EnergySource::HardwareCounter;
                (cur_mj - prev_mj) as f64 / 1000.0
            }
            (Some(prev_t), _, _) => {
                let dt_s = now.saturating_duration_since(prev_t).as_secs_f64();
                match (self.last_power_w, power_w) {
                    (Some(p0), Some(p1)) if dt_s > 0.0 => {
                        if self.energy_source == EnergySource::Unavailable {
                            self.energy_source = EnergySource::PowerIntegration;
                        }
                        0.5 * (p0 + p1) * dt_s
                    }
                    _ => 0.0,
                }
            }
            (None, _, Some(_)) => {
                self.energy_source = EnergySource::HardwareCounter;
                0.0
            }
            (None, _, None) => {
                if power_w.is_some() {
                    self.energy_source = EnergySource::PowerIntegration;
                }
                0.0
            }
        };

        if delta_j > 0.0 && delta_j.is_finite() {
            self.energy_joules_total += delta_j;
            if is_active {
                self.active_energy_joules_total += delta_j;
            } else {
                self.idle_energy_joules_total += delta_j;
            }
        }

        // Unconditionally overwrite previous baselines so a transient `None` sample never
        // double-counts an interval when the hardware counter resumes on a later tick.
        self.last_energy_mj = reading.total_energy_mj;
        self.last_power_w = power_w;
        self.last_sample = Some(now);

        GpuSnapshot {
            identity: self.identity.clone(),
            power_watts: power_w,
            power_limit_watts: power_limit_w,
            energy_joules_total: self.energy_joules_total,
            active_energy_joules_total: self.active_energy_joules_total,
            idle_energy_joules_total: self.idle_energy_joules_total,
            energy_source: self.energy_source,
            temperature_celsius: reading.temperature_c,
            gpu_utilization_pct: reading.gpu_util_pct,
            memory_utilization_pct: reading.mem_util_pct,
            clock_graphics_mhz: reading.clock_graphics_mhz,
            clock_memory_mhz: reading.clock_memory_mhz,
            memory_used_bytes: reading.memory_used_bytes,
            memory_total_bytes: reading.memory_total_bytes,
            throttle: reading.throttle_reasons.map(decode_throttle_reasons),
        }
    }
}

/// Owns the low-frequency background NVML sampler thread and latest snapshot.
pub(crate) struct NvmlSampler {
    latest: Arc<RwLock<NvmlTelemetrySnapshot>>,
    counters: Arc<ServingTokenCounters>,
    stop: Arc<(Mutex<bool>, Condvar)>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl NvmlSampler {
    /// Starts NVML telemetry for `FIFI_NVML_TELEMETRY=1` and returns `Ok(None)` in the
    /// disabled state.
    ///
    /// Never fails startup on missing NVML libraries, driver errors, or permissions:
    /// degrades gracefully to an `available = false` snapshot and logs once to stderr.
    pub(crate) fn start_from_env(
        counters: Arc<ServingTokenCounters>,
        has_active_work: Arc<dyn Fn() -> bool + Send + Sync>,
    ) -> Result<Option<Arc<Self>>, EngError> {
        if !read_nvml_telemetry_env()? {
            return Ok(None);
        }
        match ffi::open_system_nvml() {
            Ok(backend) => {
                let ids = backend.device_identities();
                eprintln!(
                    "nvml: {NVML_TELEMETRY_VAR}=1 started 1 Hz read-only telemetry for {} GPU(s)",
                    ids.len()
                );
                Ok(Some(Self::start_with_backend(
                    backend,
                    DEFAULT_SAMPLE_INTERVAL,
                    counters,
                    has_active_work,
                )))
            }
            Err(reason) => {
                eprintln!(
                    "nvml: {NVML_TELEMETRY_VAR}=1 unavailable ({reason}); continuing without GPU telemetry"
                );
                Ok(Some(Self::unavailable(
                    reason,
                    DEFAULT_SAMPLE_INTERVAL,
                    counters,
                )))
            }
        }
    }

    pub(crate) fn unavailable(
        reason: String,
        interval: Duration,
        counters: Arc<ServingTokenCounters>,
    ) -> Arc<Self> {
        let tokens = counters.snapshot();
        let initial = NvmlTelemetrySnapshot {
            available: false,
            unavailable_reason: Some(reason),
            sample_interval_ms: u64::try_from(interval.as_millis()).unwrap_or(1_000),
            samples_total: 0,
            gpus: Vec::new(),
            serving_efficiency: compute_efficiency(tokens, 0.0, 0.0, 0.0),
        };
        Arc::new(Self {
            latest: Arc::new(RwLock::new(initial)),
            counters,
            stop: Arc::new((Mutex::new(true), Condvar::new())),
            thread: Mutex::new(None),
        })
    }

    pub(super) fn start_with_backend(
        backend: Box<dyn NvmlBackend>,
        interval: Duration,
        counters: Arc<ServingTokenCounters>,
        has_active_work: Arc<dyn Fn() -> bool + Send + Sync>,
    ) -> Arc<Self> {
        let interval_ms = u64::try_from(interval.as_millis()).unwrap_or(1_000);
        let mut accums: Vec<DeviceAccum> = backend
            .device_identities()
            .into_iter()
            .map(DeviceAccum::new)
            .collect();

        // Take baseline sample synchronously before spawning so the first scrape immediately
        // has device identities, initial power/temp/clocks, and an energy reference point.
        let now = Instant::now();
        let mut prev_tokens = counters.snapshot();
        let init_active = has_active_work();
        let init_gpus: Vec<GpuSnapshot> = accums
            .iter_mut()
            .map(|a| {
                let r = backend.poll_device(a.identity.index);
                a.update(&r, now, init_active)
            })
            .collect();
        let initial = NvmlTelemetrySnapshot {
            available: true,
            unavailable_reason: None,
            sample_interval_ms: interval_ms,
            samples_total: 1,
            gpus: init_gpus,
            serving_efficiency: compute_efficiency(prev_tokens, 0.0, 0.0, 0.0),
        };

        let latest = Arc::new(RwLock::new(initial));
        let stop = Arc::new((Mutex::new(false), Condvar::new()));

        let latest_bg = Arc::clone(&latest);
        let counters_bg = Arc::clone(&counters);
        let stop_bg = Arc::clone(&stop);

        let handle = match std::thread::Builder::new()
            .name("nvml-telemetry".to_string())
            .spawn(move || {
                let mut samples_total: u64 = 1;
                let mut next_tick = now + interval;
                loop {
                    {
                        let (lock, cv) = &*stop_bg;
                        let mut guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
                        loop {
                            if *guard {
                                return;
                            }
                            let remaining = next_tick.saturating_duration_since(Instant::now());
                            if remaining.is_zero() {
                                break;
                            }
                            let (next_guard, _) = cv
                                .wait_timeout(guard, remaining)
                                .unwrap_or_else(PoisonError::into_inner);
                            guard = next_guard;
                        }
                    }

                    let tick_now = Instant::now();
                    // Advance fixed cadence without runaway catch-up if a tick overran.
                    next_tick = if tick_now >= next_tick + interval {
                        tick_now + interval
                    } else {
                        next_tick + interval
                    };
                    let cur_tokens = counters_bg.snapshot();
                    let counters_advanced = cur_tokens.completed_requests
                        != prev_tokens.completed_requests
                        || cur_tokens.decode_tokens != prev_tokens.decode_tokens
                        || cur_tokens.prefill_tokens != prev_tokens.prefill_tokens;
                    let is_active = has_active_work() || counters_advanced;
                    prev_tokens = cur_tokens;

                    let mut total_j = 0.0;
                    let mut active_j = 0.0;
                    let mut idle_j = 0.0;
                    let gpus: Vec<GpuSnapshot> = accums
                        .iter_mut()
                        .map(|a| {
                            let r = backend.poll_device(a.identity.index);
                            let snap = a.update(&r, tick_now, is_active);
                            total_j += snap.energy_joules_total;
                            active_j += snap.active_energy_joules_total;
                            idle_j += snap.idle_energy_joules_total;
                            snap
                        })
                        .collect();
                    samples_total = samples_total.saturating_add(1);

                    let next = NvmlTelemetrySnapshot {
                        available: true,
                        unavailable_reason: None,
                        sample_interval_ms: interval_ms,
                        samples_total,
                        gpus,
                        serving_efficiency: compute_efficiency(
                            cur_tokens, total_j, active_j, idle_j,
                        ),
                    };
                    let mut slot = latest_bg.write().unwrap_or_else(PoisonError::into_inner);
                    *slot = next;
                }
            }) {
            Ok(h) => Some(h),
            Err(err) => {
                let reason = format!("failed to spawn nvml-telemetry thread: {err}");
                eprintln!(
                    "nvml: {NVML_TELEMETRY_VAR}=1 unavailable ({reason}); continuing without GPU telemetry"
                );
                let mut slot = latest.write().unwrap_or_else(PoisonError::into_inner);
                slot.available = false;
                slot.unavailable_reason = Some(reason);
                slot.samples_total = 0;
                slot.gpus.clear();
                None
            }
        };

        Arc::new(Self {
            latest,
            counters,
            stop,
            thread: Mutex::new(handle),
        })
    }

    #[cfg(test)]
    pub(crate) fn from_static_snapshot_for_test(
        gpus: Vec<GpuSnapshot>,
        samples_total: u64,
        counters: Arc<ServingTokenCounters>,
    ) -> Arc<Self> {
        let tokens = counters.snapshot();
        let total_j: f64 = gpus.iter().map(|g| g.energy_joules_total).sum();
        let active_j: f64 = gpus.iter().map(|g| g.active_energy_joules_total).sum();
        let idle_j: f64 = gpus.iter().map(|g| g.idle_energy_joules_total).sum();
        let snap = NvmlTelemetrySnapshot {
            available: true,
            unavailable_reason: None,
            sample_interval_ms: 1_000,
            samples_total,
            gpus,
            serving_efficiency: compute_efficiency(tokens, total_j, active_j, idle_j),
        };
        Arc::new(Self {
            latest: Arc::new(RwLock::new(snap)),
            counters,
            stop: Arc::new((Mutex::new(true), Condvar::new())),
            thread: Mutex::new(None),
        })
    }

    /// Returns the latest NVML snapshot refreshed with current lock-free serving token counters.
    pub(crate) fn snapshot(&self) -> NvmlTelemetrySnapshot {
        let mut snap = self
            .latest
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let tokens = self.counters.snapshot();
        let total_j: f64 = snap.gpus.iter().map(|g| g.energy_joules_total).sum();
        let active_j: f64 = snap.gpus.iter().map(|g| g.active_energy_joules_total).sum();
        let idle_j: f64 = snap.gpus.iter().map(|g| g.idle_energy_joules_total).sum();
        snap.serving_efficiency = compute_efficiency(tokens, total_j, active_j, idle_j);
        snap
    }
}

impl Drop for NvmlSampler {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.stop;
            let mut stop = lock.lock().unwrap_or_else(PoisonError::into_inner);
            *stop = true;
            cv.notify_all();
        }
        if let Some(handle) = self
            .thread
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            && handle.thread().id() != std::thread::current().id()
        {
            let _ = handle.join();
        }
    }
}

#[cfg(all(test, feature = "native-cuda"))]
pub(crate) struct NvmlEnergyMeter {
    backend: Option<(Box<dyn NvmlBackend>, u32)>,
}

#[cfg(all(test, feature = "native-cuda"))]
impl NvmlEnergyMeter {
    pub(crate) fn open() -> Self {
        let backend = ffi::open_system_nvml().ok().and_then(|b| {
            let idx = b.device_identities().first()?.index;
            Some((b, idx))
        });
        Self { backend }
    }

    pub(crate) fn energy_mj(&self) -> Option<u64> {
        let (b, idx) = self.backend.as_ref()?;
        b.poll_device(*idx).total_energy_mj
    }

    pub(crate) fn delta_joules(&self, start_mj: Option<u64>) -> Option<f64> {
        let s = start_mj?;
        let e = self.energy_mj()?;
        Some(e.saturating_sub(s) as f64 / 1_000.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    struct MockBackend {
        identities: Vec<GpuIdentity>,
        readings: Mutex<Vec<Vec<RawGpuReading>>>,
        step: AtomicU64,
    }

    impl MockBackend {
        fn new(identities: Vec<GpuIdentity>, readings: Vec<Vec<RawGpuReading>>) -> Self {
            Self {
                identities,
                readings: Mutex::new(readings),
                step: AtomicU64::new(0),
            }
        }
    }

    impl NvmlBackend for MockBackend {
        fn device_identities(&self) -> Vec<GpuIdentity> {
            self.identities.clone()
        }

        fn poll_device(&self, index: u32) -> RawGpuReading {
            let guard = self.readings.lock().expect("mock lock");
            let dev_idx = self
                .identities
                .iter()
                .position(|id| id.index == index)
                .unwrap_or(0);
            let series = &guard[dev_idx];
            // Advance step on device 0 poll so multi-GPU ticks stay synchronized.
            let raw_step = if dev_idx == 0 {
                self.step.fetch_add(1, Ordering::Relaxed) as usize
            } else {
                self.step.load(Ordering::Relaxed).saturating_sub(1) as usize
            };
            series[raw_step.min(series.len() - 1)].clone()
        }
    }

    #[test]
    fn parse_nvml_telemetry_env_strictly_validates_values() {
        assert!(!parse_nvml_telemetry_env(None).expect("unset"));
        assert!(!parse_nvml_telemetry_env(Some("0")).expect("zero"));
        assert!(parse_nvml_telemetry_env(Some("1")).expect("one"));
        for bad in ["", "true", "false", "yes", "2", "on"] {
            assert!(
                parse_nvml_telemetry_env(Some(bad)).is_err(),
                "expected invalid value '{bad}' to be rejected"
            );
        }
    }

    #[test]
    fn decode_throttle_reasons_distinguishes_idle_from_power_and_thermal() {
        let idle = decode_throttle_reasons(REASON_GPU_IDLE);
        assert!(!idle.power_or_thermal_throttled);
        assert_eq!(idle.active_reasons, vec!["gpu_idle"]);

        let power = decode_throttle_reasons(REASON_SW_POWER_CAP | REASON_HW_THERMAL);
        assert!(power.power_or_thermal_throttled);
        assert_eq!(
            power.active_reasons,
            vec!["sw_power_cap", "hw_thermal_slowdown"]
        );

        let none = decode_throttle_reasons(0);
        assert!(!none.power_or_thermal_throttled);
        assert!(none.active_reasons.is_empty());
    }

    #[test]
    fn sampler_accumulates_multi_gpu_hardware_energy_and_efficiency_and_joins_cleanly() {
        let ids = vec![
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
        ];
        // GPU 0 has hardware energy counter (+100 J active); GPU 1 has unsupported energy counter
        // and falls back to power integration cleanly.
        let r0 = vec![
            RawGpuReading {
                power_mw: Some(300_000),
                power_limit_mw: Some(325_000),
                total_energy_mj: Some(1_000_000),
                temperature_c: Some(68),
                gpu_util_pct: Some(95),
                mem_util_pct: Some(80),
                clock_graphics_mhz: Some(1710),
                clock_memory_mhz: Some(9751),
                memory_used_bytes: Some(20 * 1024 * 1024 * 1024),
                memory_total_bytes: Some(24 * 1024 * 1024 * 1024),
                throttle_reasons: Some(REASON_SW_POWER_CAP),
            },
            RawGpuReading {
                power_mw: Some(310_000),
                power_limit_mw: Some(325_000),
                total_energy_mj: Some(1_100_000), // +100.0 J
                temperature_c: Some(70),
                gpu_util_pct: Some(98),
                mem_util_pct: Some(82),
                clock_graphics_mhz: Some(1695),
                clock_memory_mhz: Some(9751),
                memory_used_bytes: Some(20 * 1024 * 1024 * 1024),
                memory_total_bytes: Some(24 * 1024 * 1024 * 1024),
                throttle_reasons: Some(REASON_SW_POWER_CAP),
            },
        ];
        let r1 = vec![
            RawGpuReading {
                power_mw: Some(100_000),
                power_limit_mw: None,
                total_energy_mj: None, // unsupported -> fallback power integration
                temperature_c: Some(50),
                gpu_util_pct: Some(0),
                mem_util_pct: Some(0),
                clock_graphics_mhz: Some(210),
                clock_memory_mhz: Some(405),
                memory_used_bytes: Some(512 * 1024 * 1024),
                memory_total_bytes: Some(24 * 1024 * 1024 * 1024),
                throttle_reasons: Some(REASON_GPU_IDLE),
            },
            RawGpuReading {
                power_mw: Some(100_000),
                power_limit_mw: None,
                total_energy_mj: None,
                temperature_c: Some(50),
                gpu_util_pct: Some(0),
                mem_util_pct: Some(0),
                clock_graphics_mhz: Some(210),
                clock_memory_mhz: Some(405),
                memory_used_bytes: Some(512 * 1024 * 1024),
                memory_total_bytes: Some(24 * 1024 * 1024 * 1024),
                throttle_reasons: Some(REASON_GPU_IDLE),
            },
        ];

        let counters = Arc::new(ServingTokenCounters::new());
        let active_flag = Arc::new(AtomicBool::new(true));
        let active_cb = {
            let f = Arc::clone(&active_flag);
            Arc::new(move || f.load(Ordering::Relaxed))
        };

        let sampler = NvmlSampler::start_with_backend(
            Box::new(MockBackend::new(ids, vec![r0, r1])),
            Duration::from_millis(15),
            Arc::clone(&counters),
            active_cb,
        );

        // Record one completed timely request: 1000 prompt (200 reused -> 800 prefill), 200 decode,
        // 250ms prefill, 750ms decode, 260ms TTFT under a 2000ms TTFT / 50ms TPOT SLO.
        counters.record_completed(CompletedRequestStats {
            prompt_tokens: 1_000,
            reused_tokens: 200,
            completion_tokens: 200,
            prefill: Some(Duration::from_millis(250)),
            decode: Some((200, Duration::from_millis(750))),
            first_token: Some(Duration::from_millis(260)),
            slo: Some(SloConfig {
                mode: crate::sched::slo::SloMode::Auto,
                ttft_slo_ms: Some(2_000.0),
                tpot_slo_ms: Some(50.0),
                prefill_chunk_cap: None,
                adaptive_chunk: false,
                itl_target_ms: None,
            }),
        });

        // Wait for at least one background tick.
        let deadline = Instant::now() + Duration::from_secs(2);
        let snap = loop {
            let s = sampler.snapshot();
            if s.samples_total >= 2 {
                break s;
            }
            assert!(Instant::now() < deadline, "sampler tick timed out");
            std::thread::sleep(Duration::from_millis(5));
        };

        assert!(snap.available);
        assert_eq!(snap.gpus.len(), 2);
        assert_eq!(snap.gpus[0].identity.uuid, "GPU-aaaa-0000");
        assert_eq!(snap.gpus[0].energy_source, EnergySource::HardwareCounter);
        assert!((snap.gpus[0].energy_joules_total - 100.0).abs() < 1e-6);
        assert!(
            snap.gpus[0]
                .throttle
                .as_ref()
                .unwrap()
                .power_or_thermal_throttled
        );
        assert_eq!(snap.gpus[1].identity.uuid, "GPU-bbbb-1111");
        assert_eq!(snap.gpus[1].energy_source, EnergySource::PowerIntegration);
        assert!(snap.gpus[1].energy_joules_total > 0.0);
        assert!(
            !snap.gpus[1]
                .throttle
                .as_ref()
                .unwrap()
                .power_or_thermal_throttled
        );

        let eff = &snap.serving_efficiency;
        assert_eq!(eff.tokens.completed_requests, 1);
        assert_eq!(eff.tokens.prefill_tokens, 800);
        assert_eq!(eff.tokens.decode_tokens, 200);
        assert_eq!(eff.tokens.timely_decode_tokens, 200);
        assert!(eff.total_gpu_energy_joules >= 100.0);
        assert!(eff.joules_per_completed_request.unwrap() >= 100.0);
        assert!(
            eff.joules_per_decode_token_request_level.unwrap()
                > eff.joules_per_decode_token_phase_est.unwrap()
        );
        assert!(eff.timely_decode_tokens_per_joule.unwrap() > 0.0);

        // Drop joins promptly without waiting a full second.
        let drop_t0 = Instant::now();
        drop(sampler);
        assert!(drop_t0.elapsed() < Duration::from_millis(250));
    }

    #[test]
    fn unavailable_sampler_degrades_gracefully() {
        let counters = Arc::new(ServingTokenCounters::new());
        let sampler = NvmlSampler::unavailable(
            "libnvidia-ml.so.1 not found".to_string(),
            DEFAULT_SAMPLE_INTERVAL,
            counters,
        );
        let snap = sampler.snapshot();
        assert!(!snap.available);
        assert_eq!(
            snap.unavailable_reason.as_deref(),
            Some("libnvidia-ml.so.1 not found")
        );
        assert!(snap.gpus.is_empty());
        assert!(
            snap.serving_efficiency
                .joules_per_completed_request
                .is_none()
        );
        assert!(
            snap.serving_efficiency
                .joules_per_decode_token_request_level
                .is_none()
        );
    }

    #[test]
    fn zero_energy_omits_joules_per_ratios_and_transient_none_does_not_double_count() {
        let counters = ServingTokenCounters::new();
        counters.record_completed(CompletedRequestStats {
            prompt_tokens: 100,
            reused_tokens: 0,
            completion_tokens: 50,
            prefill: None,
            decode: None,
            first_token: None,
            slo: None,
        });
        let zero_eff = compute_efficiency(counters.snapshot(), 0.0, 0.0, 0.0);
        assert!(zero_eff.joules_per_completed_request.is_none());
        assert!(zero_eff.joules_per_total_token.is_none());
        assert!(zero_eff.joules_per_decode_token_request_level.is_none());
        assert!(zero_eff.joules_per_timely_decode_token.is_none());

        let mut acc = DeviceAccum::new(GpuIdentity {
            index: 0,
            uuid: "GPU-test".to_string(),
            name: "Test GPU".to_string(),
            pci_bus_id: "0000:01:00.0".to_string(),
        });
        let t0 = Instant::now();
        let r0 = RawGpuReading {
            power_mw: Some(200_000),
            total_energy_mj: Some(1_000_000),
            ..Default::default()
        };
        let r1_missed = RawGpuReading {
            power_mw: Some(200_000),
            total_energy_mj: None, // transient miss -> 1s * 200W = 200 J via power integration
            ..Default::default()
        };
        let r2_resumed = RawGpuReading {
            power_mw: Some(200_000),
            total_energy_mj: Some(1_400_000), // +400 J total since t0; must NOT add 400 J on top of 200 J!
            ..Default::default()
        };
        let r3_hw = RawGpuReading {
            power_mw: Some(200_000),
            total_energy_mj: Some(1_600_000), // +200 J hardware delta since t2
            ..Default::default()
        };
        let _ = acc.update(&r0, t0, true);
        let s1 = acc.update(&r1_missed, t0 + Duration::from_secs(1), true);
        assert!((s1.energy_joules_total - 200.0).abs() < 1e-3);
        let s2 = acc.update(&r2_resumed, t0 + Duration::from_secs(2), true);
        // [t1, t2] integrates 200W * 1s = 200J (total 400J), NOT 200 + 400 = 600J.
        assert!((s2.energy_joules_total - 400.0).abs() < 1e-3);
        let s3 = acc.update(&r3_hw, t0 + Duration::from_secs(3), true);
        assert!((s3.energy_joules_total - 600.0).abs() < 1e-3);
        assert_eq!(s3.energy_source, EnergySource::HardwareCounter);
    }

    #[test]
    fn compute_efficiency_keeps_reciprocal_pairs_symmetric_when_tokens_are_zero() {
        // Idle server: energy accumulated, zero requests / zero tokens served.
        let idle = compute_efficiency(ServingTokenSnapshot::default(), 120.0, 0.0, 120.0);
        assert!(idle.joules_per_completed_request.is_none());
        assert!(idle.joules_per_total_token.is_none());
        assert!(idle.total_tokens_per_joule.is_none());
        assert!(idle.joules_per_decode_token_request_level.is_none());
        assert!(idle.decode_tokens_per_joule_request_level.is_none());
        assert!(idle.joules_per_prefill_token_phase_est.is_none());
        assert!(idle.prefill_tokens_per_joule_phase_est.is_none());
        assert!(idle.joules_per_decode_token_phase_est.is_none());
        assert!(idle.decode_tokens_per_joule_phase_est.is_none());
        assert!(idle.timely_decode_tokens_per_joule.is_none());
        assert!(idle.joules_per_timely_decode_token.is_none());

        // 100% prefix-reused request: prefill_tokens == 0 with non-zero prefill_time_us.
        let reused_only = compute_efficiency(
            ServingTokenSnapshot {
                completed_requests: 1,
                prompt_tokens: 500,
                prefill_tokens: 0,
                decode_tokens: 100,
                timely_decode_tokens: 100,
                prefill_time_us: 10_000,
                decode_time_us: 90_000,
            },
            200.0,
            180.0,
            20.0,
        );
        assert!(reused_only.joules_per_prefill_token_phase_est.is_none());
        assert!(reused_only.prefill_tokens_per_joule_phase_est.is_none());
        let dc_j = reused_only.joules_per_decode_token_phase_est.unwrap();
        let dc_tj = reused_only.decode_tokens_per_joule_phase_est.unwrap();
        assert!((dc_j * dc_tj - 1.0).abs() < 1e-12);
        let req_j = reused_only.joules_per_decode_token_request_level.unwrap();
        let req_tj = reused_only.decode_tokens_per_joule_request_level.unwrap();
        assert!((req_j * req_tj - 1.0).abs() < 1e-12);
    }

    #[test]
    fn timely_decode_accounting_handles_slo_modes_and_breaches() {
        let slo_auto = SloConfig {
            mode: crate::sched::slo::SloMode::Auto,
            ttft_slo_ms: Some(500.0),
            tpot_slo_ms: Some(20.0),
            prefill_chunk_cap: None,
            adaptive_chunk: false,
            itl_target_ms: None,
        };
        // Meets both TTFT (400ms <= 500ms) and TPOT (10ms <= 20ms).
        assert!(is_timely(
            slo_auto,
            Some(Duration::from_millis(400)),
            Some((10, Duration::from_millis(100))),
        ));
        // Breaches TTFT (600ms > 500ms).
        assert!(!is_timely(
            slo_auto,
            Some(Duration::from_millis(600)),
            Some((10, Duration::from_millis(100))),
        ));
        // Missing TTFT with explicit TTFT budget fails closed.
        assert!(!is_timely(
            slo_auto,
            None,
            Some((10, Duration::from_millis(100))),
        ));
        // Breaches TPOT (25ms > 20ms).
        assert!(!is_timely(
            slo_auto,
            Some(Duration::from_millis(200)),
            Some((10, Duration::from_millis(250))),
        ));
        // Single-token reply (no inter-token decode step) passes when TTFT passes.
        assert!(is_timely(
            slo_auto,
            Some(Duration::from_millis(200)),
            Some((0, Duration::ZERO)),
        ));

        // SloMode::Off does not credit timely_decode_tokens even when budgets are populated.
        let counters = ServingTokenCounters::new();
        let mut slo_off = slo_auto;
        slo_off.mode = crate::sched::slo::SloMode::Off;
        counters.record_completed(CompletedRequestStats {
            prompt_tokens: 100,
            reused_tokens: 0,
            completion_tokens: 40,
            prefill: Some(Duration::from_millis(50)),
            decode: Some((39, Duration::from_millis(390))),
            first_token: Some(Duration::from_millis(60)),
            slo: Some(slo_off),
        });
        assert_eq!(counters.snapshot().timely_decode_tokens, 0);
    }
}
