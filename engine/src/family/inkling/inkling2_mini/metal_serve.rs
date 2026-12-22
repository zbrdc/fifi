//! Inkling 2 Mini native Metal backend selection, working-set admission estimates, KV format
//! resolution, prefix-reuse policy, and serving launcher.
//!
//! Shared Metal admission, prefill-chunk, and working-set helpers remain in
//! `crate::family::step::metal_serve`.

use std::path::Path;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use std::time::Instant;

use crate::EngError;
use crate::family::step::metal_profile::{is_qualified_m4_max_profile, probe_metal_device_profile};
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
use crate::family::step::metal_serve::{admit_metal_kept, metal_prefix_reuse_budget};
use crate::family::step::metal_serve::{check_metal_working_set_admission, parse_opt_in_flag};
use crate::sched::worker::{Engine, ReadyNote};
use crate::tokenizer::TokenizerBundle;

/// Maximum context limit qualified for default-on Inkling 2 Mini native Metal serving on M4 Max
/// using FP16 KV. Contexts above 262,144 (including 512K Int8 via
/// `FIFI_METAL_INKLING_KV_FORMAT=int8|auto`) remain explicit opt-in via
/// `FIFI_INKLING2_MINI_METAL=1`.
pub(crate) const METAL_INKLING_QUALIFIED_DEFAULT_CONTEXT_LIMIT: u32 = 262_144;

/// Global-visit KV cache format selection for Inkling 2 Mini native Metal serving.
/// Local sliding-window visits (`window = 1024`, ~160 MiB total) remain FP16 in all modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InklingMetalKvFormat {
    F16,
    Int8,
}

impl InklingMetalKvFormat {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Int8 => "int8",
        }
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) const fn relative_format(self) -> crate::kernels::metal::RelativeKvFormat {
        match self {
            Self::F16 => crate::kernels::metal::RelativeKvFormat::F16,
            Self::Int8 => crate::kernels::metal::RelativeKvFormat::Int8,
        }
    }
}

/// Estimates Inkling 2 Mini's resident Metal KV ring and scratch/decode bytes for
/// [`check_metal_working_set_admission`]:
/// - 40 local SWA visits capped at `min(context_limit, 1024)` rows of F16 K+V (`8 * 128 * 2 * 2` B/row)
/// - 8 global visits at `context_limit` rows of F16 (`8 * 128 * 2 * 2` B/row) or Int8
///   (`8 * 136 * 2` B/row, 128 int8 codes + 4 FP16 scales per head) K+V
/// - 256 MiB resident single-frame decode + grouped prefill scratch headroom (observed ~190 MiB).
pub(crate) fn inkling2_mini_metal_working_set_estimate_for(
    context_limit: u32,
    global_kv: InklingMetalKvFormat,
) -> (usize, usize) {
    const LOCAL_VISITS: usize = 40;
    const GLOBAL_VISITS: usize = 8;
    const LOCAL_WINDOW: usize = 1024;
    const F16_KV_ROW_BYTES: usize = 8 * 128 * 2 * 2;
    const INT8_KV_ROW_BYTES: usize = 8 * (128 + 4 * 2) * 2;
    const SCRATCH_AND_STATE_BYTES: usize = 256 << 20;

    let ctx = context_limit as usize;
    let local_bytes = LOCAL_VISITS
        .saturating_mul(ctx.min(LOCAL_WINDOW))
        .saturating_mul(F16_KV_ROW_BYTES);
    let global_row_bytes = match global_kv {
        InklingMetalKvFormat::F16 => F16_KV_ROW_BYTES,
        InklingMetalKvFormat::Int8 => INT8_KV_ROW_BYTES,
    };
    let global_bytes = GLOBAL_VISITS
        .saturating_mul(ctx)
        .saturating_mul(global_row_bytes);
    (
        local_bytes.saturating_add(global_bytes),
        SCRATCH_AND_STATE_BYTES,
    )
}

/// Estimates Inkling 2 Mini's resident Metal FP16 KV ring and scratch/decode bytes for
/// [`check_metal_working_set_admission`].
#[allow(dead_code)]
pub(crate) fn inkling2_mini_metal_working_set_estimate(context_limit: u32) -> (usize, usize) {
    inkling2_mini_metal_working_set_estimate_for(context_limit, InklingMetalKvFormat::F16)
}

/// Resolves the global-visit KV format for Inkling 2 Mini on Metal from
/// `FIFI_METAL_INKLING_KV_FORMAT`:
/// - Unset / empty / `f16` / `fp16`: FP16 global KV (default during qualification).
/// - `int8` / `q8`: Int8 per-32-group global KV (keeps 40 local SWA visits FP16).
/// - `auto`: FP16 when the FP16 working-set estimate fits within `working_set_bytes` (or when
///   `working_set_bytes == 0`), otherwise Int8 global KV.
/// - Any other value returns [`EngError::BadRequest`].
pub(crate) fn resolve_inkling_metal_global_kv_format(
    env_raw: Option<&str>,
    context_limit: u32,
    weights_bytes: usize,
    working_set_bytes: usize,
) -> Result<InklingMetalKvFormat, EngError> {
    match env_raw.map(str::trim) {
        None | Some("") => Ok(InklingMetalKvFormat::F16),
        Some(v) if v.eq_ignore_ascii_case("f16") || v.eq_ignore_ascii_case("fp16") => {
            Ok(InklingMetalKvFormat::F16)
        }
        Some(v) if v.eq_ignore_ascii_case("int8") || v.eq_ignore_ascii_case("q8") => {
            Ok(InklingMetalKvFormat::Int8)
        }
        Some(v) if v.eq_ignore_ascii_case("auto") => {
            let (kv_f16, scratch) = inkling2_mini_metal_working_set_estimate_for(
                context_limit,
                InklingMetalKvFormat::F16,
            );
            if check_metal_working_set_admission(
                "inkling2_mini",
                weights_bytes,
                kv_f16,
                scratch,
                context_limit as usize,
                working_set_bytes,
            )
            .is_ok()
            {
                Ok(InklingMetalKvFormat::F16)
            } else {
                Ok(InklingMetalKvFormat::Int8)
            }
        }
        Some(other) => Err(EngError::BadRequest(format!(
            "engine config: FIFI_METAL_INKLING_KV_FORMAT must be f16, int8, q8, or auto, got {other:?}"
        ))),
    }
}

/// Backend selection result for Inkling 2 Mini (`inkling2_mini`) serving on Apple Silicon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InklingMetalSelection {
    /// Explicit `FIFI_INKLING2_MINI_METAL=1` opt-in.
    ExplicitOptIn,
    /// Automatic default-on on qualified Apple M4 Max (`>= 28 GiB` working set, `<= 262,144`
    /// context with F16 KV, qualified Inkling 2 Mini safetensors format and geometry).
    QualifiedM4MaxDefault,
    /// Explicit `FIFI_INKLING2_MINI_METAL=0` rollback to the existing MLX backend.
    ExplicitRollback,
    /// Retain the existing compatible backend (MLX) by default.
    FallbackMlx(&'static str),
}

impl InklingMetalSelection {
    pub(crate) fn use_metal(self) -> bool {
        matches!(self, Self::ExplicitOptIn | Self::QualifiedM4MaxDefault)
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::ExplicitOptIn => "explicit FIFI_INKLING2_MINI_METAL=1",
            Self::QualifiedM4MaxDefault => {
                "default-on [qualified M4 Max; set FIFI_INKLING2_MINI_METAL=0 to roll back to MLX]"
            }
            Self::ExplicitRollback => "explicit rollback FIFI_INKLING2_MINI_METAL=0",
            Self::FallbackMlx(why) => why,
        }
    }
}

/// Verifies that `model_dir` holds a qualified Inkling 2 Mini safetensors checkpoint with the
/// fixed-loop geometry supported by the native Metal resident path (NOT GGUF or an unsupported
/// architecture/head geometry).
pub(crate) fn is_qualified_inkling2_mini_safetensors(model_dir: &Path) -> bool {
    if !model_dir.is_dir() {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(model_dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            return false;
        }
    }
    if !model_dir.join("model-00001-of-00001.safetensors").is_file() {
        return false;
    }
    let Ok(raw) = std::fs::read_to_string(model_dir.join("config.json")) else {
        return false;
    };
    let Ok(cfg) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    let model_type_ok = cfg.get("model_type").and_then(|v| v.as_str()) == Some("inkling2_loop");
    let arch_ok = cfg
        .get("architectures")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| {
            arr.iter()
                .any(|v| v.as_str() == Some("Inkling2LoopForConditionalGeneration"))
        });
    let Some(tc) = cfg.get("text_config").and_then(|v| v.as_object()) else {
        return false;
    };
    let u64_eq = |key: &str, expected: u64| tc.get(key).and_then(|v| v.as_u64()) == Some(expected);
    let Some(lc) = tc.get("loop_config").and_then(|v| v.as_object()) else {
        return false;
    };
    let loop_ok = lc.get("core_start").and_then(|v| v.as_u64()) == Some(6)
        && lc.get("core_end").and_then(|v| v.as_u64()) == Some(18)
        && lc.get("num_passes").and_then(|v| v.as_u64()) == Some(3)
        && lc.get("is_varloop").and_then(|v| v.as_bool()) == Some(false);
    model_type_ok
        && arch_ok
        && tc.get("model_type").and_then(|v| v.as_str()) == Some("inkling2_loop_text")
        && u64_eq("hidden_size", 2304)
        && u64_eq("num_hidden_layers", 24)
        && u64_eq("num_attention_heads", 24)
        && u64_eq("num_key_value_heads", 8)
        && u64_eq("head_dim", 128)
        && u64_eq("swa_num_attention_heads", 24)
        && u64_eq("swa_num_key_value_heads", 8)
        && u64_eq("swa_head_dim", 128)
        && u64_eq("d_rel", 16)
        && u64_eq("rel_extent", 1024)
        && u64_eq("sliding_window_size", 1024)
        && u64_eq("sconv_kernel_size", 4)
        && u64_eq("n_routed_experts", 128)
        && u64_eq("num_experts_per_tok", 8)
        && u64_eq("intermediate_size", 1152)
        && loop_ok
}

/// Pure backend selection policy for Inkling 2 Mini (`inkling2_mini`) native Metal serving:
/// - `FIFI_INKLING2_MINI_METAL=1`: explicit opt-in on Apple Silicon `native-metal` builds
///   (refused if `native-metal` is not compiled).
/// - `FIFI_INKLING2_MINI_METAL=0`: explicit rollback to the existing MLX backend on all hardware
///   and contexts.
/// - Unset/empty: promote to native Metal automatically only when `native-metal` is compiled,
///   `effective_context_limit <= 262_144`, the checkpoint is a qualified Inkling 2 Mini
///   safetensors directory with supported geometry, and the host matches the qualified Apple
///   M4 Max profile (`>= 28 GiB` working set). All other configurations retain the existing
///   compatible backend unchanged.
pub(crate) fn resolve_inkling2_mini_metal_selection(
    native_metal: bool,
    env_flag: Option<&str>,
    is_qualified_safetensors: bool,
    effective_context_limit: u32,
    device_profile: Option<(&str, usize)>,
) -> Result<InklingMetalSelection, EngError> {
    match env_flag.map(str::trim) {
        Some("1") => {
            check_inkling2_mini_metal_backend_with(native_metal)?;
            Ok(InklingMetalSelection::ExplicitOptIn)
        }
        Some("0") => Ok(InklingMetalSelection::ExplicitRollback),
        None | Some("") => {
            if !native_metal {
                return Ok(InklingMetalSelection::FallbackMlx(
                    "native-metal feature not compiled",
                ));
            }
            if effective_context_limit > METAL_INKLING_QUALIFIED_DEFAULT_CONTEXT_LIMIT {
                return Ok(InklingMetalSelection::FallbackMlx(
                    "context above 262,144 requires explicit FIFI_INKLING2_MINI_METAL=1",
                ));
            }
            if !is_qualified_safetensors {
                return Ok(InklingMetalSelection::FallbackMlx(
                    "checkpoint is not qualified Inkling 2 Mini safetensors geometry",
                ));
            }
            let Some((device_name, working_set_bytes)) = device_profile else {
                return Ok(InklingMetalSelection::FallbackMlx(
                    "Metal device unavailable",
                ));
            };
            if is_qualified_m4_max_profile(device_name, working_set_bytes) {
                Ok(InklingMetalSelection::QualifiedM4MaxDefault)
            } else {
                Ok(InklingMetalSelection::FallbackMlx(
                    "device outside qualified M4 Max >= 28 GiB profile",
                ))
            }
        }
        Some(other) => Err(EngError::BadRequest(format!(
            "engine config: FIFI_INKLING2_MINI_METAL must be 0 or 1, got {other:?}"
        ))),
    }
}

/// Evaluates the Inkling 2 Mini native Metal selection policy for the live process, checkpoint
/// path, and effective context limit.
pub(crate) fn inkling2_mini_metal_selection(
    model_dir: &Path,
    context_limit: Option<u32>,
) -> Result<InklingMetalSelection, EngError> {
    let native_metal = cfg!(all(
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    ));
    let raw = std::env::var("FIFI_INKLING2_MINI_METAL").ok();
    let trimmed = raw.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let effective_context = context_limit.unwrap_or(super::DEFAULT_CONTEXT);
    // Fast-path explicit env overrides, non-Metal builds, and contexts above 256K without probing disk or Metal.
    if trimmed.is_some()
        || !native_metal
        || effective_context > METAL_INKLING_QUALIFIED_DEFAULT_CONTEXT_LIMIT
    {
        return resolve_inkling2_mini_metal_selection(
            native_metal,
            trimmed,
            false,
            effective_context,
            None,
        );
    }
    let qualified_safetensors = is_qualified_inkling2_mini_safetensors(model_dir);
    if !qualified_safetensors {
        return resolve_inkling2_mini_metal_selection(
            native_metal,
            None,
            false,
            effective_context,
            None,
        );
    }
    let profile = probe_metal_device_profile();
    resolve_inkling2_mini_metal_selection(
        native_metal,
        None,
        true,
        effective_context,
        profile.as_ref().map(|(n, w)| (n.as_str(), *w)),
    )
}

/// Returns `true` when `FIFI_INKLING2_MINI_METAL=1` explicitly opts into native Metal serving for
/// Inkling 2 Mini (used by callers without a checkpoint path or context limit).
pub(crate) fn inkling2_mini_metal_selected_from_env() -> Result<bool, EngError> {
    let raw = std::env::var("FIFI_INKLING2_MINI_METAL").ok();
    parse_opt_in_flag("FIFI_INKLING2_MINI_METAL", raw.as_deref())
}

/// Resolves whether Inkling 2 Mini native Metal warm prefix reuse is permitted when
/// `prefix_reuse: true` is configured (Dan, 2026-12-01):
/// - `use_metal == false`: disabled (`false`).
/// - `FIFI_INKLING2_MINI_METAL_PREFIX_REUSE=0`: explicit rollback -> disabled (`false`).
/// - `FIFI_INKLING2_MINI_METAL_PREFIX_REUSE=1`: explicit opt-in -> enabled (`true`).
/// - Unset/empty: default-ON (`true`) ONLY within the qualified Apple M4 Max (`>= 28 GiB` working
///   set) and `context_limit <= 262,144` envelope; disabled (`false`) outside that envelope.
/// - Any other non-empty env value returns [`EngError::BadRequest`].
pub(crate) fn resolve_inkling2_mini_metal_prefix_reuse(
    use_metal: bool,
    env_raw: Option<&str>,
    effective_context: u32,
    device_profile: Option<(&str, usize)>,
) -> Result<bool, EngError> {
    if !use_metal {
        return Ok(false);
    }
    match env_raw.map(str::trim) {
        Some("0") => Ok(false),
        Some("1") => Ok(true),
        None | Some("") => {
            let qualified_hw =
                device_profile.is_some_and(|(name, ws)| is_qualified_m4_max_profile(name, ws));
            Ok(qualified_hw && effective_context <= METAL_INKLING_QUALIFIED_DEFAULT_CONTEXT_LIMIT)
        }
        Some(other) => Err(EngError::BadRequest(format!(
            "engine config: FIFI_INKLING2_MINI_METAL_PREFIX_REUSE must be 0 or 1, got {other:?}"
        ))),
    }
}

/// Evaluates whether Inkling 2 Mini native Metal warm prefix reuse is permitted for `(model_dir,
/// context_limit)` under the current Metal selection, hardware profile, and
/// `FIFI_INKLING2_MINI_METAL_PREFIX_REUSE` override.
pub(crate) fn inkling2_mini_metal_prefix_reuse_allowed(
    model_dir: &Path,
    context_limit: Option<u32>,
) -> Result<bool, EngError> {
    let selection = inkling2_mini_metal_selection(model_dir, context_limit)?;
    if !selection.use_metal() {
        return Ok(false);
    }
    let raw = std::env::var("FIFI_INKLING2_MINI_METAL_PREFIX_REUSE").ok();
    let trimmed = raw.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let effective_context = context_limit.unwrap_or(super::DEFAULT_CONTEXT);
    if trimmed.is_some() || effective_context > METAL_INKLING_QUALIFIED_DEFAULT_CONTEXT_LIMIT {
        return resolve_inkling2_mini_metal_prefix_reuse(true, trimmed, effective_context, None);
    }
    let profile = probe_metal_device_profile();
    resolve_inkling2_mini_metal_prefix_reuse(
        true,
        None,
        effective_context,
        profile.as_ref().map(|(n, w)| (n.as_str(), *w)),
    )
}

/// Returns `true` when compact native-format streaming NVMe persistence qualifies for automatic
/// default-on activation on Inkling 2 Mini Metal: qualified Apple M4 Max (`>= 28 GiB` working set),
/// FP16 global KV, and context ceiling through [`METAL_INKLING_QUALIFIED_DEFAULT_CONTEXT_LIMIT`]
/// (`262,144`). Explicit rollback via `FIFI_KV_CACHE=0` or `kv_cache.enabled = false` remains
/// honored by [`crate::family::kv_disk::plan_tier`].
pub(crate) fn resolve_inkling_metal_disk_tier_default(
    context_limit: u32,
    global_kv: InklingMetalKvFormat,
    device_profile: Option<(&str, usize)>,
) -> bool {
    global_kv == InklingMetalKvFormat::F16
        && context_limit <= METAL_INKLING_QUALIFIED_DEFAULT_CONTEXT_LIMIT
        && device_profile.is_some_and(|(name, ws)| is_qualified_m4_max_profile(name, ws))
}

/// Validates that this build supports native Metal serving for Inkling 2 Mini.
pub(crate) fn check_inkling2_mini_metal_backend() -> Result<(), EngError> {
    check_inkling2_mini_metal_backend_with(cfg!(all(
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    )))
}

pub(crate) fn check_inkling2_mini_metal_backend_with(native_metal: bool) -> Result<(), EngError> {
    if !native_metal {
        return Err(EngError::BadRequest(
            "Inkling 2 Mini Metal serving (FIFI_INKLING2_MINI_METAL=1) requires --features native-metal on Apple Silicon".to_owned(),
        ));
    }
    Ok(())
}

/// Starts an Inkling 2 Mini safetensors engine on native Metal (`CpuForward::enable_metal` +
/// shared `SerialDecode` with optional warm prefix reuse and compact framed NVMe persistence).
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn start_inkling2_mini_entry(
    model_dir: &Path,
    tokenizer_dir: &Path,
    context: u32,
    prefix_reuse: bool,
    kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
    selection: InklingMetalSelection,
    ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    use crate::family::engine_announce::spawn_planned_engine;
    use crate::family::executor::{KEPT_LIMITS, SerialDecode};
    use crate::family::inkling::inkling2::CpuForward;
    use crate::family::session::{DecodeSession, StoreLimits, TokenStepper};
    use crate::family::step::layout::PositionEncoding;
    use crate::family::step::state_disk::{
        framed_layout_rows, open_serial_disk_tier_framed_row_major,
    };

    const INKLING_METAL_PREFILL_CHUNK: usize = 64;

    check_inkling2_mini_metal_backend()?;
    let weights_bytes = model_dir
        .join("model-00001-of-00001.safetensors")
        .metadata()
        .map(|m| usize::try_from(m.len()).unwrap_or(usize::MAX))
        .unwrap_or(0);
    let device_profile = probe_metal_device_profile();
    let working_set_bytes = device_profile.as_ref().map_or(0, |(_, ws)| *ws);
    let kv_env = std::env::var("FIFI_METAL_INKLING_KV_FORMAT").ok();
    let global_kv = resolve_inkling_metal_global_kv_format(
        kv_env.as_deref(),
        context,
        weights_bytes,
        working_set_bytes,
    )?;
    let disk_tier_default_on = resolve_inkling_metal_disk_tier_default(
        context,
        global_kv,
        device_profile.as_ref().map(|(n, w)| (n.as_str(), *w)),
    );
    let (kv_bytes, scratch_bytes) =
        inkling2_mini_metal_working_set_estimate_for(context, global_kv);
    check_metal_working_set_admission(
        "inkling2_mini",
        weights_bytes,
        kv_bytes,
        scratch_bytes,
        context as usize,
        working_set_bytes,
    )?;
    let bundle = super::factory::load_tokenizer(tokenizer_dir)?;
    let text_identity = *bundle.identity();
    let eos = bundle.eos_token_ids().to_vec();
    let vocab_size = bundle.vocab_size();
    let root = model_dir.to_path_buf();
    let selection_label = selection.label();

    let (engine, context) = spawn_planned_engine(
        INKLING_METAL_PREFILL_CHUNK,
        ready_note,
        "inkling2_mini metal",
        move |stages, announce| {
            stages.begin("opening Inkling 2 Mini Metal weights");
            let t0 = Instant::now();
            let mut forward = CpuForward::open(&root, context as usize)?;
            forward.validate_tokenizer(vocab_size, &eos)?;
            forward.enable_metal_with_global_kv_format(global_kv.relative_format())?;
            let max_kept_bytes = if prefix_reuse {
                Some(forward.arm_metal_prefix_reuse(INKLING_METAL_PREFILL_CHUNK)?)
            } else {
                None
            };
            let mut disk_tier_note = String::new();
            let disk_tier = if prefix_reuse {
                let snapshot_shape = forward.armed_snapshot_shape().cloned().ok_or_else(|| {
                    EngError::BadRequest(
                        "Inkling Metal prefix reuse armed without snapshot shape".into(),
                    )
                })?;
                let frame_rows = framed_layout_rows(&snapshot_shape, context as usize)?;
                let weights_hex = CpuForward::weights_identity_digest(&root)?;
                let numeric_path = format!(
                    "metal;kv={};prefill={INKLING_METAL_PREFILL_CHUNK}",
                    global_kv.label()
                );
                let opened = open_serial_disk_tier_framed_row_major(
                    "inkling2_mini metal",
                    "inkling2_mini",
                    "inkling2_mini.metal",
                    "metal.apple-silicon",
                    kv_cache.as_ref(),
                    prefix_reuse,
                    weights_hex,
                    &text_identity,
                    &snapshot_shape,
                    context as usize,
                    &PositionEncoding::Relative,
                    INKLING_METAL_PREFILL_CHUNK,
                    numeric_path,
                    frame_rows,
                    disk_tier_default_on,
                )?;
                if opened.is_some() {
                    let mode = if disk_tier_default_on && kv_cache.is_none() {
                        ", auto"
                    } else {
                        ""
                    };
                    disk_tier_note = format!(", disk_tier=on (frame_rows={frame_rows}{mode})");
                }
                opened
            } else {
                None
            };
            stages.begin("warming Metal pipelines");
            let _ = forward.logits(0)?;
            forward.reset()?;
            let load_s = t0.elapsed().as_secs_f64();
            let (live_bytes, live_buffers) = forward.metal_stats();
            let sampler_vocab = forward.vocab_size() as usize;
            let ledger = crate::family::mem::resource_ledger::ResourceLedger::from_current_mac(
                (working_set_bytes > 0).then_some(working_set_bytes as u64),
                live_bytes as u64,
                None,
                false,
                0,
                0,
            );
            let mut exec = SerialDecode::new(forward, eos, sampler_vocab, context as usize)
                .with_resource_ledger(ledger);
            let prefix_note = match max_kept_bytes {
                Some(max_kept) => {
                    let budget = metal_prefix_reuse_budget(working_set_bytes, live_bytes);
                    let max_kept_mib = max_kept as f64 / (1024.0 * 1024.0);
                    let budget_mib = budget.map_or(0.0, |b| b as f64 / (1024.0 * 1024.0));
                    // When the persistent disk tier is active, allow worker.rs to emit all periodic
                    // checkpoints across up to 512K (32 * 16K + block + tip) so long cold prefills
                    // persist incremental PageChunk frames continuously while RAM stays capped by
                    // `budget`.
                    let limits = if disk_tier.is_some() {
                        StoreLimits {
                            roots: 0,
                            entries: 34,
                        }
                    } else {
                        KEPT_LIMITS
                    };
                    exec = exec
                        .with_reuse_limits(
                            INKLING_METAL_PREFILL_CHUNK,
                            budget,
                            admit_metal_kept,
                            limits,
                        )
                        .with_blocks_per_lineage();
                    if let Some(tier) = disk_tier {
                        exec = exec.with_disk_tier(tier);
                    }
                    format!(
                        ", prefix_reuse=true (entries={}, max_kept_mib={max_kept_mib:.1}, budget_mib={budget_mib:.1}{disk_tier_note})",
                        limits.entries
                    )
                }
                None => ", prefix_reuse=false".to_owned(),
            };
            eprintln!(
                "inkling2_mini metal: loaded {} in {load_s:.2}s (context_limit={context}, kv_format={}, selection={selection_label}, metal_live_mib={:.1}, metal_buffers={live_buffers}{prefix_note})",
                root.display(),
                global_kv.label(),
                live_bytes as f64 / (1024.0 * 1024.0),
            );
            announce(context);
            Ok((exec, DecodeSession::default()))
        },
    )?;

    Ok((engine, bundle, context))
}

#[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
pub(crate) fn start_inkling2_mini_entry(
    _model_dir: &Path,
    _tokenizer_dir: &Path,
    _context: u32,
    _prefix_reuse: bool,
    _kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
    _selection: InklingMetalSelection,
    _ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, u32), EngError> {
    check_inkling2_mini_metal_backend()?;
    unreachable!(
        "non-Metal inkling2_mini Metal start is rejected by check_inkling2_mini_metal_backend"
    )
}
