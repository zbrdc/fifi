//! Starts the Q36 CUDA engine for one `fifisrv` config entry. The calling thread handles the
//! tokenizer bundle and the rules. Then the engine thread builds everything CUDA inside `make`
//! so no CUDA value crosses a thread boundary.
//!
//! Lifetime: `spawn_engine` needs an executor without a lifetime, and `QwenResidentStep` borrows
//! its owners. Thus the engine leaks the projector, the weights, and the step resources with
//! `Box::leak` once per engine to give `QwenResidentStep<'static>`. An owning `Arc` variant would
//! rewrite the qualified step (>= 1,000 lines). The process builds ONE CUDA engine: `BuildGuard`
//! pins the flag before `spawn_engine` and commits it right after the leaks. Thus the guard refuses
//! every retry in the same process.
use crate::family::decode_step::layer_table::LayerTable;

use super::super::settings::{
    CudaFit, CudaFitAsk, DEFAULT_CUDA_PREFILL_CHUNK, KvDtype, NO_BUDGET_PIECE, Q36Settings,
    check_cuda_serves, choose_cuda_fit, tokenizer_pin,
};
use super::{
    card_load::{ModelWeights, checkpoint_card_loads},
    card_session::CardSession,
    card_step::CardStack,
    dims::{KvMode, StepDims, StepOptions, TieredPlan},
    pinned::{ROTARY_DIM, head_rows_of, min_free_after_load},
    placement::{
        PlacementPolicy, PlacementRequest, plan_placement, profiles_from_facts,
        report_hierarchical_headroom_on_refusal,
    },
    prefill_driver::{FIXED_ADMISSION_MARGIN, PrefillBudget},
    prefill_plan::Extra,
    resources::{PagedResourcesPlan, STEP_ROWS, StepResources, check_paged_modes},
    rules::QwenRules,
    step::{CaptureConfig, ChunkVerdict, QwenResidentStep},
    step_plan::{KernelScratch, StepPlan},
    tiered_load::{
        attach_tiered_parts, bank_slot_bytes, expert_quant, layer_slot_bytes,
        names_without_experts, planning_geometry, tiered_chunk_arm,
    },
};
use crate::family::decode_step::hadamard as kv_hadamard;
use crate::family::decode_step::shard::ShardTable;
use crate::family::decode_step::state_layout::{KvPool, StateLayout};
use crate::family::engine_announce::{Announcement, announce_failure, await_announced};
use crate::family::mem::card_short::{CardFigures, CardShort, CardVerdict, decide_for};
use crate::family::step::prefill_geometry::{
    PrefillFlagNames, PrefillGeometry, PrefillRequest, bool_flag, rows_flag,
};
use crate::family::step::route::{self, Backends, Persistence as DiskPersistence};
use crate::{
    EngError,
    family::{
        QWEN_PROTOCOL, QWEN3_6_35B_A3B,
        gguf_model::{GgufModel, Inventory, open_qwen3_6_35b_a3b},
        mem::Facts,
        project::cuda::{
            CudaProjector, CudaWeights, LoadOptions, Reserve, WeightLayout, load_card_group,
            native_load_bytes, served_admission,
        },
        qwen::qwen36::host::HostShape,
        session::DecodeSession,
    },
    kernels::cuda::peer::{
        PeerTopologyPolicy, enable_qualified_peer_links, plan_peer_execution_with_links,
        probe_device_set, probe_peer_link_profiles,
    },
    sched::worker::{Engine, ReadyNote, spawn_engine_noted},
    tokenizer::TokenizerBundle,
};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrefixMemory {
    Disabled,
    Pinned,
    DeviceTip,
}

impl PrefixMemory {
    fn from_flags(
        reuse: bool,
        pinned: Option<&std::ffi::OsStr>,
        device: Option<&std::ffi::OsStr>,
        default_on: bool,
    ) -> Self {
        let device = device.map_or(default_on, |value| value == "1");
        // Explicit device requests retain their pinned parent unless the pinned kill switch wins.
        let pinned = pinned.map_or(default_on || device, |value| value == "1");
        match (reuse && pinned, device) {
            (false, _) => Self::Disabled,
            (true, true) => Self::DeviceTip,
            (true, false) => Self::Pinned,
        }
    }
}

struct RuntimeModes {
    chunked: bool,
    /// `Q36_CUDA_CHUNK_PREFILL=0` was given: the rollback of the chunk path at every KV storage.
    chunk_off: bool,
    chunk_rows: u32,
    context_staging: bool,
    fixed_admission: bool,
    wide_stage: bool,
    prefix: PrefixMemory,
}

struct StartupPlan {
    reserve: u64,
    paged: Option<PagedResourcesPlan>,
    device_first_native: Option<usize>,
    verify: bool,
    allow_unpinned: bool,
    modes: RuntimeModes,
    /// The initial cells for the step state under on-demand growth by the sessions executor (the
    /// tiered rung). For that mode, the context names a cache ceiling rather than a reservation.
    initial_cells: Option<InitialCache>,
}

impl StartupPlan {
    /// Reserve only fixed storage before weights. Exact native fit wins after the load.
    fn new_device_first(
        settings: &Q36Settings,
        verify: bool,
        allow_unpinned: bool,
        modes: RuntimeModes,
    ) -> Result<Self, EngError> {
        let Some(limit) = settings.kv_offload_host_bytes else {
            return Self::new(settings, verify, allow_unpinned, modes);
        };
        let kv_mode = serve_kv_mode(settings)?;
        if kv_mode != KvMode::Int8G32 || settings.tiered.is_some() {
            return Err(EngError::BadRequest(
                "device-first KV requires Native Int8G32 without tiered experts".into(),
            ));
        }
        if limit == 0 || usize::try_from(limit).is_err() {
            return Err(EngError::BadRequest(
                "kv_offload_host_bytes must be positive and fit usize".into(),
            ));
        }
        settings.check_prefix_reuse_cap(settings.prefix_reuse)?;
        check_paged_modes(true, settings.capture, modes.chunked)?;
        let inventory = Inventory::for_spec(&QWEN3_6_35B_A3B)?;
        let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, ROTARY_DIM)?;
        let dims = StepDims::new(&shape, &inventory)?;
        let options = step_options(settings.context_limit, WeightLayout::Native, kv_mode)?;
        let state = StateLayout::new(&dims, &options)?;
        let scratch = KernelScratch::for_dims(&dims, STEP_ROWS, kv_mode)?;
        let step = StepPlan::new(&dims, STEP_ROWS, &options, &scratch)?;
        let reserve = state
            .bytes()?
            .checked_add(step.arena_bytes())
            .ok_or_else(|| {
                EngError::MemoryPlan("device-first resident reserve size overflows".into())
            })?;
        let native = reserve;
        let fixed = PagedResourcesPlan::fixed_device_bytes(&dims, &options)?;
        let reserve = u64::try_from(fixed.min(native))
            .map_err(|_| EngError::MemoryPlan("device-first fixed reserve exceeds u64".into()))?;
        Ok(Self {
            reserve,
            paged: None,
            device_first_native: Some(native),
            verify,
            allow_unpinned,
            modes,
            initial_cells: None,
        })
    }

    fn after_load(mut self, settings: &Q36Settings, free: usize) -> Result<Self, EngError> {
        let Some(native) = self.device_first_native else {
            return Ok(self);
        };
        let available = free.checked_sub(min_free_after_load()?).ok_or_else(|| {
            EngError::MemoryPlan("device-first load is below the free-memory floor".into())
        })?;
        if native <= available {
            self.reserve = u64::try_from(native)
                .map_err(|_| EngError::MemoryPlan("native reserve exceeds u64".into()))?;
            return Ok(self);
        }
        let fixed = usize::try_from(self.reserve)
            .map_err(|_| EngError::MemoryPlan("fixed cache reserve exceeds usize".into()))?;
        let budget = available.checked_sub(fixed).ok_or_else(|| {
            EngError::MemoryPlan("device-first fixed resources exceed free VRAM".into())
        })?;
        let inventory = Inventory::for_spec(&QWEN3_6_35B_A3B)?;
        let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, ROTARY_DIM)?;
        let dims = StepDims::new(&shape, &inventory)?;
        let options = step_options(
            settings.context_limit,
            WeightLayout::Native,
            KvMode::Int8G32,
        )?;
        let host_limit = settings
            .kv_offload_host_bytes
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(|| {
                EngError::BadRequest("device-first host quota is absent or invalid".into())
            })?;
        let cache = super::paging_store::device_first::DeviceCachePlan::new(
            &dims,
            options.context_tokens,
            budget,
            host_limit,
        )?;
        let paged = PagedResourcesPlan::new_cached(dims, &inventory, &options, cache)?;
        let device_bytes = paged.device_bytes()?;
        if device_bytes > available {
            return Err(EngError::MemoryPlan(
                "device cache resources exceed post-load VRAM".into(),
            ));
        }
        self.reserve = u64::try_from(device_bytes)
            .map_err(|_| EngError::MemoryPlan("device cache reserve exceeds u64".into()))?;
        self.paged = Some(paged);
        Ok(self)
    }

    fn new(
        settings: &Q36Settings,
        verify: bool,
        allow_unpinned: bool,
        modes: RuntimeModes,
    ) -> Result<Self, EngError> {
        let kv_mode = serve_kv_mode(settings)?;
        let capacity = context_tokens(settings.context_limit, kv_mode)?;
        let paged = match settings.kv_offload_host_bytes {
            None => None,
            Some(limit) => {
                settings.check_prefix_reuse_cap(settings.prefix_reuse)?;
                check_paged_modes(true, settings.capture, modes.chunked)?;
                let limit = usize::try_from(limit).map_err(|_| {
                    EngError::BadRequest("kv_offload_host_bytes exceeds usize".into())
                })?;
                let inventory = Inventory::for_spec(&QWEN3_6_35B_A3B)?;
                let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, ROTARY_DIM)?;
                let dims = StepDims::new(&shape, &inventory)?;
                let mut options =
                    step_options(settings.context_limit, WeightLayout::Native, kv_mode)?;
                options.tiered = tiered_plan_of(settings);
                Some(PagedResourcesPlan::new(dims, &inventory, &options, limit)?)
            }
        };
        let reserve = match &paged {
            Some(plan) => u64::try_from(plan.device_bytes()?)
                .map_err(|_| EngError::MemoryPlan("paged resource reserve exceeds u64".into()))?,
            None => kv_cache_bytes(capacity, kv_mode)?,
        };
        Ok(Self {
            reserve,
            paged,
            device_first_native: None,
            verify,
            allow_unpinned,
            modes,
            initial_cells: None,
        })
    }
}

/// The pinned checkpoint of the CUDA arm: the file NAME inside `model_dir` and its exact SIZE. Both
/// match the pinned identity that the qualification tool checks before every gated run. The start
/// checks the full-file SHA-256 beside them only for `Q36_VERIFY_GGUF_SHA256` equal to `1`. Hashing
/// 20 GB costs about 15-40 s per start (ESTIMATE), and the qualification script checks it.
pub(crate) const GGUF_NAME: &str = "Qwen3.6-35B-A3B-Q4_K_M.gguf";
pub(super) const GGUF_BYTES: u64 = 20_419_565_568;
const GGUF_SHA256: &str = "671e47e0ec53c665d048b98c3ecbfd5236b5ca9c3e02ed19fc8f81f7b85140c7";
/// The start checks the full-file SHA-256 only for a value of EXACTLY `1`. Unset or `0` leaves the
/// check off. Every OTHER spelling — `true`, `yes`, or an empty value — raises a typed refusal in
/// `make` after the CUDA context exists. Thus a misspelled promise cannot silently skip the check.
/// A value that Rust cannot read as UTF-8 reads as unset (std's `env::var`), so it leaves the
/// check off.
const VERIFY_SHA256_VAR: &str = "Q36_VERIFY_GGUF_SHA256";
/// The admission of a checkpoint other than the pinned file. With the pinned file absent, unset
/// or `1` serves the directory's `.gguf` (the highest-precision file among several). The strict
/// model open — architecture metadata, full tensor set, types, and dims — stays the gate. Thus only
/// a Qwen3.6-35B-A3B conversion loads. `0` keeps the pinned-only behavior. Every other spelling
/// raises a typed refusal at startup, just like `Q36_VERIFY_GGUF_SHA256`.
pub(crate) const ALLOW_UNPINNED_VAR: &str = "Q36_ALLOW_UNPINNED_GGUF";
const CHUNK_PREFILL_VAR: &str = "Q36_CUDA_CHUNK_PREFILL";
const CHUNK_ROWS_VAR: &str = "Q36_CUDA_CHUNK_ROWS";
const CONTEXT_STAGING_VAR: &str = "Q36_CUDA_KV8_STAGE_CONTEXT";
const FIXED_ADMISSION_VAR: &str = "Q36_CUDA_KV8_FIXED_ADMISSION";
const DEVICE_FIRST_VAR: &str = "Q36_CUDA_PAGED_DEVICE_FIRST";
const BANK_OVERLAP_VAR: &str = "Q36_CUDA_BANK_OVERLAP";
pub(super) const WIDE_STAGE_VAR: &str = "Q36_CUDA_CPF_STAGE_128K";

fn device_first_wanted(value: Option<&std::ffi::OsStr>) -> Result<bool, EngError> {
    bool_flag(DEVICE_FIRST_VAR, false, value)
}

fn require_device_first_room(free: usize, reserve: u64) -> Result<(), EngError> {
    let floor = min_free_after_load()?;
    let needed = usize::try_from(reserve)
        .ok()
        .and_then(|bytes| bytes.checked_add(floor))
        .ok_or_else(|| {
            EngError::MemoryPlan("device-first resident reserve plus headroom exceeds usize".into())
        })?;
    if free < needed {
        return Err(EngError::MemoryPlan(format!(
            "device-first fully-resident KV needs {needed} free bytes, found {free}"
        )));
    }
    Ok(())
}

fn chunk_prefill_rows(value: Option<&std::ffi::OsStr>) -> Result<u32, EngError> {
    rows_flag(CHUNK_ROWS_VAR, value)
}

fn chunk_prefill_wanted(kv: KvDtype, value: Option<&std::ffi::OsStr>) -> Result<bool, EngError> {
    bool_flag(CHUNK_PREFILL_VAR, matches!(kv, KvDtype::Q8), value)
}

/// Whether `Q36_CUDA_CHUNK_PREFILL=0` is set. The flag's default depends on the KV storage.
/// However, an explicit 0 rolls back the chunk path at every storage after `chunk_prefill_wanted`
/// checks the value.
fn chunk_rollback_requested(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|value| value == "0")
}

/// Whether the prefill arena is admitted. The FP16 storage chunks by default through the arena,
/// so the rollback blocks its admission. Int8G32 consults the flag itself.
fn arena_wanted(kv: KvMode, chunk_off: bool) -> bool {
    !(kv == KvMode::Fp16 && chunk_off)
}

fn context_staging_wanted(value: Option<&std::ffi::OsStr>) -> Result<bool, EngError> {
    bool_flag(CONTEXT_STAGING_VAR, true, value)
}

/// The wide 131072-row staged-split candidate is DEFAULT ON. Against the 32768-row stage, it gives
/// -7.4% TTFT at 128K and stays token-identical at 149731 and 127788 tokens with the same binary
/// and cold boots. `Q36_CUDA_CPF_STAGE_128K=0` rolls it back to the 32768-row default stage.
fn wide_stage_wanted(value: Option<&std::ffi::OsStr>) -> Result<bool, EngError> {
    bool_flag(WIDE_STAGE_VAR, true, value)
}

/// Whether `Q36_CUDA_BANK_OVERLAP=1` is set. Under this setting, a banked decode moves miss refills
/// to a copy stream. The MoE blocks start their resident-expert work before the wait and hide the
/// refill DMA under compute. Default off: the overlap is a measured, not assumed, win on the
/// small-VRAM banks it targets.
fn bank_overlap_wanted(value: Option<&std::ffi::OsStr>) -> Result<bool, EngError> {
    bool_flag(BANK_OVERLAP_VAR, false, value)
}

fn fixed_admission_wanted(
    kv: KvDtype,
    chunked: bool,
    context_staging: bool,
    value: Option<&std::ffi::OsStr>,
) -> Result<bool, EngError> {
    Ok(bool_flag(FIXED_ADMISSION_VAR, true, value)?
        && matches!(kv, KvDtype::Q8)
        && chunked
        && context_staging)
}

/// Any reason the wide CPF stage flag is inert. The wide candidate exists only inside fixed
/// admission. Name the mode that dropped fixed admission (or note that fixed admission itself is
/// off) instead of failing silently.
fn wide_stage_inert_reason(
    fixed_admission: bool,
    kv: KvDtype,
    chunked: bool,
    context_staging: bool,
    tiered: bool,
    host_offload: bool,
) -> Option<&'static str> {
    if fixed_admission {
        return None;
    }
    Some(if host_offload {
        "host KV offload"
    } else if tiered {
        "tiered mode"
    } else if !matches!(kv, KvDtype::Q8) {
        "non-Q8 KV dtype"
    } else if !chunked {
        "chunked prefill off (Q36_CUDA_CHUNK_PREFILL=0)"
    } else if !context_staging {
        "context staging off (Q36_CUDA_KV8_STAGE_CONTEXT=0)"
    } else {
        "fixed admission off (Q36_CUDA_KV8_FIXED_ADMISSION=0)"
    })
}

pub(super) fn prefill_headroom(fixed_admission: bool) -> usize {
    if fixed_admission {
        FIXED_ADMISSION_MARGIN
    } else {
        HEADROOM as usize
    }
}

/// Legacy admission headroom. The global free-after-load floor stays at 1 GiB even with fixed
/// admission using its measured margin. `load_options` explains `work: 0`.
const HEADROOM: u64 = crate::family::mem::DEVICE.load_headroom;

pub(super) static CUDA_ENGINE_BUILT: AtomicBool = AtomicBool::new(false);

pub(super) fn already_built() -> EngError {
    EngError::BadRequest("engine config: the CUDA Q36 backend builds one engine per process: its weights are leaked for the process lifetime and an in-process restart would leak 20 GB again; configure a single qwen3_6_35b_a3b entry and restart the process to reload".to_string())
}

/// The one-engine guard. `acquire` takes the flag before `spawn_engine`, and `commit` pins it right
/// after the first leak. `Drop` releases the flag only for a failure BEFORE the first leak. At
/// that point, nothing is on the device and a retry may build.
pub(super) struct BuildGuard {
    committed: bool,
}

impl BuildGuard {
    pub(super) fn acquire() -> Result<Self, EngError> {
        CUDA_ENGINE_BUILT
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| already_built())?;
        Ok(Self { committed: false })
    }

    /// Pins the flag. A failure from here on leaves the ~20 GB on the device. Thus the guard must
    /// refuse a retry in the same process rather than run it.
    pub(super) fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for BuildGuard {
    /// Releases the flag only uncommitted: a failure before the first leak owns nothing.
    fn drop(&mut self) {
        if !self.committed {
            CUDA_ENGINE_BUILT.store(false, Ordering::Release);
        }
    }
}

/// The start line of one MLX-only key the CUDA arm ignores (the settings record the names in the
/// order of `Q36Options`). `prefill_chunk` keeps its line until chunked CUDA prefill accepts the
/// key as the cap of `M_sess`.
pub(crate) fn ignored_mlx_line(key: &str) -> &'static str {
    match key {
        "cache_limit_bytes" => "q36 cuda: cache_limit_bytes is an MLX allocator key and is ignored",
        "session_cap_bytes" => "q36 cuda: session_cap_bytes is an MLX session key and is ignored",
        "prefill_chunk" => "q36 cuda: prefill_chunk is an MLX chunked-prefill key and is ignored",
        "prefix_store_entries" => {
            "q36 cuda: prefix_store_entries is an MLX prefix-store key and is ignored"
        }
        _ => "q36 cuda: an unknown key of the object is ignored",
    }
}

/// The start line of the session's prefill path: one line per session build, printed
/// after arena admission. The accept names the ADMITTED `M_sess`, and every refusal names its
/// reason. The match is exhaustive (no `_` arm), so a new verdict cannot go unlabelled. `make`
/// prints the line after `admit_prefill` returns. The host rows of `prefill_driver_tests` pin
/// the text. This function is `pub(super)` like the enum it takes. A `pub(crate)` fn cannot
/// expose the `pub(super)` verdict type, and every caller — `make`, the host row, the device
/// row — is in `cuda`.
pub(super) fn prefill_start_line(verdict: &ChunkVerdict) -> String {
    match verdict {
        ChunkVerdict::Ready { m_sess } => format!("q36 cuda: prefill chunk M_sess {m_sess}"),
        ChunkVerdict::TiledLayout => "q36 cuda: prefill per token: tiled layout".to_owned(),
        ChunkVerdict::Kv8 => "q36 cuda: prefill per token: 8-bit cache".to_owned(),
        ChunkVerdict::Tiered => "q36 cuda: prefill per token: tiered mode".to_owned(),
        ChunkVerdict::NoArena => "q36 cuda: prefill per token: no arena".to_owned(),
    }
}

fn kv8_prefill_start_line(verdict: &ChunkVerdict) -> String {
    let mode = if matches!(verdict, ChunkVerdict::Ready { .. }) {
        "chunked"
    } else {
        "per-token"
    };
    format!(
        "{} | KV8 mode={mode} | {CHUNK_PREFILL_VAR}=0 disables chunking",
        prefill_start_line(verdict)
    )
}

/// The pinned GGUF inside the artifact directory: the NAME is part of the identity, so the
/// join itself is the check.
pub(super) fn pinned_gguf(artifact: &Path) -> PathBuf {
    artifact.join(GGUF_NAME)
}

/// The GGUF to serve and whether it is the pinned file. The pinned file wins where present.
/// Otherwise, with unpinned admission on, the directory's `.gguf` serves, and an empty directory is
/// a typed refusal. A directory with several files serves the first from the ranking
/// (`gguf_select`: the largest, so the highest precision). A path to one `.gguf` file serves
/// that file.
pub(crate) fn select_gguf(
    artifact: &Path,
    allow_unpinned: bool,
) -> Result<(PathBuf, bool), EngError> {
    select_gguf_noted(artifact, allow_unpinned).map(|(path, pinned, _)| (path, pinned))
}

/// [`select_gguf`] and the log line that names the other candidates in a multi-file choice.
pub(crate) fn select_gguf_noted(
    artifact: &Path,
    allow_unpinned: bool,
) -> Result<(PathBuf, bool, Option<String>), EngError> {
    let pinned = pinned_gguf(artifact);
    if pinned.is_file() {
        return Ok((pinned, true, None));
    }
    if artifact.is_file()
        && artifact
            .file_name()
            .is_some_and(|name| name == std::ffi::OsStr::new(GGUF_NAME))
    {
        return Ok((artifact.to_path_buf(), true, None));
    }
    if !allow_unpinned {
        return Err(EngError::Checkpoint(format!(
            "cuda checkpoint: {} is missing (pinned: {GGUF_NAME}, {GGUF_BYTES} bytes); set \
             {ALLOW_UNPINNED_VAR}=1 to serve the directory's single .gguf of the family",
            pinned.display()
        )));
    }
    let (_, files) = crate::family::gguf_select::candidates(artifact)
        .map_err(|error| EngError::Checkpoint(format!("cuda checkpoint: {}", error.describe())))?;
    // The weights stream through the tier ladder, so the first file in rank order serves.
    let choice = crate::family::gguf_select::choose(&files, &|_| Ok(()))?;
    Ok((choice.chosen.path, false, choice.line))
}

pub(super) fn sha256_wanted(raw: Option<&str>) -> Result<bool, EngError> {
    match raw {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(EngError::BadRequest(format!(
            "{VERIFY_SHA256_VAR} must be 0 or 1, found {other:?}"
        ))),
    }
}

/// The `Q36_ALLOW_UNPINNED_GGUF` resolution, the same promise shape as `sha256_wanted`: unset and
/// `1` admit an unpinned checkpoint, `0` keeps the pinned-only behavior, and every other
/// spelling is a typed refusal.
pub(crate) fn allow_unpinned_wanted(raw: Option<&str>) -> Result<bool, EngError> {
    match raw {
        Some("0") => Ok(false),
        None | Some("1") => Ok(true),
        Some(other) => Err(EngError::BadRequest(format!(
            "{ALLOW_UNPINNED_VAR} must be 0 or 1, found {other:?}"
        ))),
    }
}

pub(super) fn file_sha256(path: &Path) -> Result<String, EngError> {
    let read = |error: std::io::Error| {
        EngError::Checkpoint(format!("cuda checkpoint: {}: {error}", path.display()))
    };
    let mut file = std::fs::File::open(path).map_err(read)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 4 << 20];
    loop {
        let count = file.read(&mut buffer).map_err(read)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// The full-file digest check, with the digest-and-elapsed log line printed only AFTER the
/// compare: a mismatch logs nothing here — its refusal names both digests.
pub(super) fn check_sha256(path: &Path, expected: &str) -> Result<(), EngError> {
    let began = Instant::now();
    let digest = file_sha256(path)?;
    if digest != expected {
        return Err(EngError::Checkpoint(format!(
            "cuda checkpoint: {} sha256 {digest} does not match the pinned file ({expected})",
            path.display()
        )));
    }
    eprintln!(
        "q36 cuda: gguf sha256 {digest} verified in {} s",
        began.elapsed().as_secs()
    );
    Ok(())
}

/// Checks the pinned identity of the GGUF. `select_gguf` ensures the NAME by construction. This
/// check always compares the exact SIZE from metadata alone, and hashes the full-file SHA-256 only
/// as `verify` asks. A checkpoint admitted by `Q36_ALLOW_UNPINNED_GGUF` has no pinned size
/// or digest (the EXL3 precedent). Its identity is the strict model open, so this check passes it
/// through. The caller (`start()`) resolves the toggle value itself. Thus a bad spelling is refused
/// at startup before any device work. Unset stays OFF with no error.
pub(crate) fn check_gguf_identity(path: &Path, verify: bool, pinned: bool) -> Result<(), EngError> {
    if !pinned {
        if verify {
            eprintln!(
                "q36 cuda: {VERIFY_SHA256_VAR}=1 has no pinned digest for {}; skipping",
                path.display()
            );
        }
        return Ok(());
    }
    let metadata = std::fs::metadata(path).map_err(|_| {
        EngError::Checkpoint(format!(
            "cuda checkpoint: {} is missing (pinned: {GGUF_NAME}, {GGUF_BYTES} bytes)",
            path.display()
        ))
    })?;
    let size = metadata.len();
    if size != GGUF_BYTES {
        // Another conversion under the same name: the strict model open decides whether it loads.
        eprintln!(
            "q36 cuda: {} has {size} bytes; the pinned {GGUF_NAME} has {GGUF_BYTES}; serving it",
            path.display()
        );
    }
    if verify {
        check_sha256(path, GGUF_SHA256)?;
    }
    Ok(())
}

pub(super) fn tiered_plan_of(settings: &Q36Settings) -> Option<TieredPlan> {
    settings.tiered.map(|tiered| TieredPlan {
        timeout_ms: tiered.timeout_ms,
        preload: tiered.preload,
        swaps_milli: tiered.swaps_milli,
        ..TieredPlan::from_slots(tiered.slots, tiered.threads)
    })
}

/// Refuses a tiered start with graph capture before any work. The settings refuse it too, and this
/// is the start's own check. The tiered step waits for the host inside every layer.
pub(super) fn check_tiered_start(settings: &Q36Settings) -> Result<(), EngError> {
    if settings.tiered.is_some() && settings.capture {
        return Err(EngError::BadRequest(
            "engine config: tiered and capture exclude each other: the tiered step is eager only"
                .to_owned(),
        ));
    }
    Ok(())
}

/// The checked KV mode of the parsed `kv_dtype` member and the layout the step runs. Absent
/// or `f32` maps to `Fp16` because the shared "f32" names the CONTROL cache, which is fp16 on the
/// CUDA arm. `q8` maps to `Int8G32`, which exists only as Native op lists. Thus the Tiled layout is
/// a typed refusal here, and `check_layout_rows` in the plan refuses it again.
pub(super) fn kv_mode_of(kv: KvDtype, layout: WeightLayout) -> Result<KvMode, EngError> {
    match (kv, layout) {
        (KvDtype::F32, _) | (KvDtype::F16, _) => Ok(KvMode::Fp16),
        (KvDtype::Q8, WeightLayout::Native) => Ok(KvMode::Int8G32),
        (KvDtype::Q8, WeightLayout::Tiled) => Err(EngError::BadRequest(
            "engine config: kv_dtype q8 builds the Int8G32 KV mode, which takes the native \
             layout; Tiled is the fp16 control path"
                .to_owned(),
        )),
        // The BF16 KV form exists on the MLX arm only.
        (KvDtype::Bf16, _) => Err(EngError::BadRequest(
            "engine config: kv_dtype bf16 is an MLX-arm KV form; the CUDA arm takes f32 (the \
             fp16 control cache) or q8"
                .to_owned(),
        )),
    }
}

/// The KV mode of the config for the serve admission. This resolves against the layout the load
/// PINS (`load_options` writes `WeightLayout::Native` outright), so admission needs no device work.
/// `make` derives the mode again from the loaded weights' OWN layout. Thus the step's mode always
/// agrees with the admission's.
pub(super) fn serve_kv_mode(settings: &Q36Settings) -> Result<KvMode, EngError> {
    kv_mode_of(settings.kv, WeightLayout::Native)
}

/// The session options: one committed DeltaNet slot, no forked experts, the KV mode of the config,
/// and the step layout. They also include the fixed KV capacity of `context_limit` positions (the
/// step's context limit IS this number). `make` calls this function AFTER the load with the loaded
/// weights' own layout (`device.layout()?`). Thus the step always runs the layout the device holds.
pub(super) fn step_options(
    context_limit: u32,
    layout: WeightLayout,
    kv_mode: KvMode,
) -> Result<StepOptions, EngError> {
    Ok(StepOptions {
        kv_mode,
        context_tokens: context_tokens(context_limit, kv_mode)?,
        delta_slots: 1,
        forked_experts: false,
        tiered: None,
        layout,
    })
}

/// `start` checks the limit with this before any device work.
pub(super) fn context_tokens(context_limit: u32, kv_mode: KvMode) -> Result<usize, EngError> {
    if context_limit < 2 {
        return Err(EngError::BadRequest(format!(
            "engine config: context_limit must be at least 2, found {context_limit}"
        )));
    }
    let context_tokens = usize::try_from(context_limit)
        .map_err(|_| EngError::BadRequest("engine config: context_limit exceeds usize".into()))?;
    kv_cache_bytes(context_tokens, kv_mode)?;
    Ok(context_tokens)
}

/// Bytes the resident KV pool will allocate, including each plane's alignment.
pub(super) fn kv_cache_bytes(context_tokens: usize, kv_mode: KvMode) -> Result<u64, EngError> {
    let inventory = Inventory::for_spec(&QWEN3_6_35B_A3B)?;
    let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, ROTARY_DIM)?;
    let dims = StepDims::new(&shape, &inventory)?;
    Ok(KvPool::new(&dims, kv_mode, context_tokens)?.total as u64)
}

/// The load options of the engine: THE ONE PLACE where the reserve terms and the load layout live.
/// The layout is written outright, never through a derived default. The layout is `Native`,
/// qualified on the 3090. The step follows the loaded weights, so this one field is the whole
/// switch. `work: 0` is right because `CudaProjector::new` allocates the matmul workspace
/// BEFORE admission reads the free figure. Counting it in `work` too would double-count it.
pub(super) fn load_options(kv_cache: u64, fixed_admission: bool) -> LoadOptions<'static> {
    LoadOptions {
        reserve: Reserve {
            kv_cache,
            work: 0,
            headroom: prefill_headroom(fixed_admission) as u64,
        },
        drop_page_cache: None,
        layout: WeightLayout::Native,
    }
}

pub(super) fn open_gguf(
    artifact: &Path,
    verify: bool,
    allow_unpinned: bool,
    expected_sha256: Option<&str>,
) -> Result<(GgufModel, PathBuf), EngError> {
    let (gguf, pinned, note) = select_gguf_noted(artifact, allow_unpinned)?;
    if let Some(line) = note {
        eprintln!("q36 cuda: {line}");
    }
    if !pinned {
        eprintln!(
            "q36 cuda: serving checkpoint {}, which is not the pinned file (the model open \
             validates it; {ALLOW_UNPINNED_VAR}=0 refuses it)",
            gguf.display()
        );
    }
    // An explicit content pin replaces the built-in digest, but not filename/size admission.
    check_gguf_identity(&gguf, verify && expected_sha256.is_none(), pinned)?;
    if let Some(expected) = expected_sha256 {
        check_sha256(&gguf, expected)?;
    }
    let model = open_qwen3_6_35b_a3b(&gguf, None)?;
    Ok((model, gguf))
}

/// The runtime modes that one settings record selects from the environment: the prefill path, the
/// admission style, and the prefix memory. The start asks it once. It asks again for the tiered
/// variant on a card too small to carry the load.
fn runtime_modes(settings: &Q36Settings) -> Result<RuntimeModes, EngError> {
    let chunked =
        chunk_prefill_wanted(settings.kv, std::env::var_os(CHUNK_PREFILL_VAR).as_deref())?;
    let chunk_off = chunk_rollback_requested(std::env::var_os(CHUNK_PREFILL_VAR).as_deref());
    let chunk_rows = if chunked {
        chunk_prefill_rows(std::env::var_os(CHUNK_ROWS_VAR).as_deref())?
    } else {
        512
    };
    check_tiered_start(settings)?;
    let context_staging = context_staging_wanted(std::env::var_os(CONTEXT_STAGING_VAR).as_deref())?;
    let wide_stage = wide_stage_wanted(std::env::var_os(WIDE_STAGE_VAR).as_deref())?;
    let fixed_admission = fixed_admission_wanted(
        settings.kv,
        chunked,
        context_staging,
        std::env::var_os(FIXED_ADMISSION_VAR).as_deref(),
    )? && settings.tiered.is_none()
        && settings.kv_offload_host_bytes.is_none();
    if let Some(reason) = wide_stage
        .then(|| {
            wide_stage_inert_reason(
                fixed_admission,
                settings.kv,
                chunked,
                context_staging,
                settings.tiered.is_some(),
                settings.kv_offload_host_bytes.is_some(),
            )
        })
        .flatten()
    {
        // Default ON: the inert note is operator-facing only when the flag
        // was explicitly set (unset+inert is the normal 131K/FP16/tiered
        // boot, not worth a line).
        if std::env::var_os(WIDE_STAGE_VAR).is_some() {
            eprintln!("q36 cuda: wide CPF stage flag has no effect: {reason}");
        }
    }
    let modes = RuntimeModes {
        chunked,
        chunk_off,
        chunk_rows,
        context_staging,
        fixed_admission,
        wide_stage,
        prefix: prefix_memory_from_env(settings),
    };
    Ok(modes)
}

/// Environment switch controlling whether Qwen3.6 CUDA serving routes to the shared `LoopStep`
/// executor (`family/step/loop_step/serve.rs`) or the specialist `QwenResidentStep`.
pub(crate) const SHARED_STEP_VAR: &str = "FIFI_Q36_SHARED_STEP";

/// The two backends of a Qwen3.6 CUDA start, as [`route::choose`] picks between them.
static BACKENDS: Backends = Backends {
    var: SHARED_STEP_VAR,
    label: "q36 cuda",
    specialist: "specialist QwenResidentStep",
};

/// The family key of the Qwen3.6 disk tier: its default directory and its plan. Routing and the
/// tier read the same one.
const KV_FAMILY: &str = "qwen36";

/// The prefix memory of a specialist start under the process environment.
fn prefix_memory_from_env(settings: &Q36Settings) -> PrefixMemory {
    PrefixMemory::from_flags(
        settings.prefix_reuse,
        std::env::var_os("Q36_CUDA_PINNED_PREFIX").as_deref(),
        std::env::var_os("Q36_CUDA_STATE_ONLY_PREFIX").as_deref(),
        settings.tiered.is_none(),
    )
}

/// Any reason a start of `settings` with prefix memory `prefix` has nothing for the disk tier
/// to persist.
/// A multi-GPU start opens no tier. Host-paged KV, `prefix_reuse` off, a switched-off pinned prefix
/// pool, and tiered experts keep no pinned prefixes. In those cases, the disk plan is off
/// regardless of the cache settings. Routing and the shared step's tier read the same answer.
/// Thus a start is disk-on for the exact cases where the specialist would open its tier.
fn disk_blocker(settings: &Q36Settings, prefix: PrefixMemory) -> Option<&'static str> {
    if settings.cuda_devices.len() > 1 {
        Some("a multi-GPU start opens no disk tier")
    } else if settings.kv_offload_host_bytes.is_some() {
        Some("host-paged KV keeps no prefix entries")
    } else if prefix == PrefixMemory::Disabled && settings.prefix_reuse {
        Some("the pinned prefix pool is off")
    } else if prefix == PrefixMemory::Disabled {
        Some("prefix reuse is off")
    } else {
        kv_disk_blocker(settings)
    }
}

/// The effective disk plan of `settings` under the process environment. It is off for a
/// [`disk_blocker`]. Otherwise, the config member, the environment override, and the build default
/// decide it. A malformed environment override is an error, just as during tier open. A typo must
/// not silently pick a backend.
fn disk_plan(settings: &Q36Settings) -> Result<crate::family::kv_disk::Plan, EngError> {
    crate::family::kv_disk::start_plan(
        settings.kv_cache.as_ref(),
        KV_FAMILY,
        disk_blocker(settings, prefix_memory_from_env(settings)),
    )
}

/// Whether a shared start of `settings` hosts its sessions in the pooled card step, the shared
/// path whose prefix store has a disk tier behind it.
fn shared_step_pools(settings: &Q36Settings, device_first: bool) -> bool {
    crate::family::step::loop_step::serve::pools_sessions(
        session_plan(settings, device_first),
        crate::family::step::spec_host::dflash2_requested(),
    )
}

/// Lists every requested setting not supported by [`start_shared_step`].
/// An empty list means the configuration is fully handled by the shared `LoopStep` executor.
pub(crate) fn shared_step_unsupported_reasons(
    settings: &Q36Settings,
    verify_sha256: bool,
    device_first: bool,
    disk: &DiskPersistence,
) -> Vec<&'static str> {
    let mut reasons = Vec::new();
    if settings.cuda_devices.len() > 1 {
        reasons.push("multi-GPU (cuda_devices)");
    }
    if settings.tiered.is_some() {
        reasons.push("tiered experts");
    }
    if settings.kv_offload_host_bytes.is_some() {
        reasons.push("host KV offload");
    }
    if let Some(reason) = route::disk_refusal(
        disk,
        shared_step_pools(settings, device_first),
        route::dormant_recall_requested(),
    ) {
        reasons.push(reason);
    }
    if settings.speculation.enabled() {
        reasons.push("config-level speculation");
    }
    if settings.gguf_sha256.is_some() || verify_sha256 {
        reasons.push("GGUF SHA-256 verification");
    }
    if device_first {
        reasons.push("device-first paged KV");
    }
    if settings.max_seqs_set
        && settings.max_seqs > 1
        && !crate::family::step::loop_step::step::step_pooled_sessions_from_env()
    {
        reasons.push("multi-sequence batching (max_seqs > 1)");
    }
    if !settings.kv_auto && settings.kv != KvDtype::Q8 {
        reasons.push("explicit non-Q8 kv_dtype");
    }
    reasons
}

/// Whether `settings` uses the single-card resident configuration handled by [`start_shared_step`].
#[cfg(test)]
pub(crate) fn shared_step_supports(settings: &Q36Settings) -> bool {
    shared_step_unsupported_reasons(settings, false, false, &disk_off()).is_empty()
}

#[cfg(test)]
fn disk_off() -> DiskPersistence {
    DiskPersistence::Off("test".into())
}

/// Resolves the [`route::Route`] of one start under the three-outcome contract of
/// [`shared_step_selected_with_env`], without logging.
#[cfg(test)]
pub(crate) fn shared_step_route(
    value: Option<&str>,
    verify_sha256: bool,
    device_first: bool,
    disk: &DiskPersistence,
    settings: &Q36Settings,
) -> Result<route::Route, EngError> {
    let reasons = shared_step_unsupported_reasons(settings, verify_sha256, device_first, disk);
    route::choose(&BACKENDS, value, &reasons, disk)
}

/// Resolves whether Qwen3.6 CUDA serving routes to [`start_shared_step`], enforcing the
/// three-outcome capability contract:
/// - Unset (`None`): selects shared `LoopStep` for a fully supported start. This includes disk
///   persistence on where the shared step keeps a disk tier. Otherwise, it automatically selects
///   the specialist `QwenResidentStep`.
/// - Explicit `"0"`: selects the specialist `QwenResidentStep`.
/// - Explicit `"1"`: selects shared `LoopStep` for a supported start, or rejects with `BadRequest`
///   naming every unsupported setting rather than silently dropping requested behavior.
pub(crate) fn shared_step_selected_with_env(
    value: Option<&str>,
    verify_sha256: bool,
    device_first: bool,
    disk: &DiskPersistence,
    settings: &Q36Settings,
) -> Result<bool, EngError> {
    let reasons = shared_step_unsupported_reasons(settings, verify_sha256, device_first, disk);
    route::select(&BACKENDS, value, &reasons, disk)
}

/// Resolves [`SHARED_STEP_VAR`] from the live process environment together with the CUDA startup
/// check and device-first toggles and the effective disk persistence.
pub(crate) fn shared_step_selected_from_env(settings: &Q36Settings) -> Result<bool, EngError> {
    let verify_sha256 = sha256_wanted(std::env::var(VERIFY_SHA256_VAR).ok().as_deref())?;
    let device_first = device_first_wanted(std::env::var_os(DEVICE_FIRST_VAR).as_deref())?;
    let disk = DiskPersistence::of(&disk_plan(settings)?);
    shared_step_selected_with_env(
        std::env::var(SHARED_STEP_VAR).ok().as_deref(),
        verify_sha256,
        device_first,
        &disk,
        settings,
    )
}

#[cfg(test)]
pub(crate) fn shared_step_selected(
    value: Option<&str>,
    settings: &Q36Settings,
) -> Result<bool, EngError> {
    shared_step_selected_with_env(value, false, false, &disk_off(), settings)
}

/// The names of the five prefill options the specialist route takes.
const PREFILL_FLAG_NAMES: PrefillFlagNames = PrefillFlagNames {
    chunk_prefill: CHUNK_PREFILL_VAR,
    chunk_rows: CHUNK_ROWS_VAR,
    context_staging: CONTEXT_STAGING_VAR,
    wide_stage: WIDE_STAGE_VAR,
    fixed_admission: FIXED_ADMISSION_VAR,
};

/// The meaning of an explicit `Q36_CUDA_*` prefill flag of the specialist on the shared `LoopStep`
/// route. `Q36_CUDA_CHUNK_ROWS` selects the rows of a prefill piece. The route checks this count
/// against the row projector's capacity after the model's hidden size is known. An explicit
/// `Q36_CUDA_KV8_FIXED_ADMISSION=1` is honoured by construction. The shared rule refuses the other
/// options the route cannot honour (one fixed reserve, no KV8 context staging or staged split)
/// before the tokenizer load. `FIFI_Q36_SHARED_STEP=0` is the route that honours every value.
fn shared_step_flags(
    var_os: impl Fn(&'static str) -> Option<std::ffi::OsString>,
) -> Result<(PrefillGeometry, bool), EngError> {
    let (chunk, rows, staging, wide, fixed) = (
        var_os(CHUNK_PREFILL_VAR),
        var_os(CHUNK_ROWS_VAR),
        var_os(CONTEXT_STAGING_VAR),
        var_os(WIDE_STAGE_VAR),
        var_os(FIXED_ADMISSION_VAR),
    );
    PrefillGeometry::from_request(
        &PrefillRequest {
            chunk_prefill: chunk.as_deref(),
            chunk_rows: rows.as_deref(),
            context_staging: staging.as_deref(),
            wide_stage: wide.as_deref(),
            fixed_admission: fixed.as_deref(),
        },
        &PREFILL_FLAG_NAMES,
        "q36 cuda shared LoopStep route",
        "set FIFI_Q36_SHARED_STEP=0 for the specialist route that honours it",
    )
}

/// Starts the shared `LoopStep` card executor (`family/step/loop_step/serve.rs`) for a Qwen3.6
/// GGUF checkpoint. It is default on for eligible single-card configs. `FIFI_Q36_SHARED_STEP=0`
/// opts out.
pub(crate) fn start_shared_step(
    settings: &Q36Settings,
    ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, Q36Settings), EngError> {
    let allow_unpinned = allow_unpinned_wanted(std::env::var(ALLOW_UNPINNED_VAR).ok().as_deref())?;
    // The specialist `start` makes the same checks and report before its tokenizer load: a
    // misspelled admission flag is refused and an ignored MLX key named on either path.
    check_start(settings)?;
    let (geometry, fixed_admission_explicit) = shared_step_flags(std::env::var_os)?;
    if fixed_admission_explicit {
        eprintln!(
            "q36 cuda: {FIXED_ADMISSION_VAR}=1 is the shared LoopStep route's only admission: it keeps one fixed reserve ({} MiB runtime floor plus the embedding table)",
            crate::family::mem::DEVICE.runtime_overhead_floor >> 20
        );
    }
    for key in &settings.ignored_mlx_keys {
        eprintln!("{}", ignored_mlx_line(key));
    }
    let bundle =
        TokenizerBundle::load_for(&settings.tokenizer_dir, &tokenizer_pin()?, QWEN_PROTOCOL)?;
    let (gguf, _, note) = select_gguf_noted(&settings.artifact, allow_unpinned)?;
    if let Some(line) = note {
        eprintln!("q36 cuda: {line}");
    }
    let eos = bundle.eos_token_ids().to_vec();
    let sampler_vocab = usize::try_from(bundle.vocab_size())
        .map_err(|_| EngError::Checkpoint("tokenizer vocabulary exceeds usize".into()))?;
    let limits = crate::weights::GgufLimits {
        max_header_bytes: 32 << 20,
        max_tensor_bytes: 8 << 30,
    };
    let header = crate::weights::shared_identity_header(&gguf, limits.max_header_bytes)?;
    // The disk tier the saved prefixes are kept on, when it is effectively on. The shared step
    // does not verify a pinned full-file digest, so none enters the entries' names.
    let disk = crate::family::step::state_disk::DiskPlan::of(disk_plan(settings)?, || {
        header_prefix_identity(&header, &gguf, None)
    })?;
    let trained = header
        .meta_u32("qwen35moe.context_length")
        .filter(|&n| n > 1)
        .ok_or_else(|| {
            EngError::Checkpoint("qwen35moe: invalid or missing context_length".into())
        })?;
    let requested = (!settings.context_auto).then_some(settings.context_limit);
    let sessions = session_plan(settings, false);
    let allow_single = !settings.max_seqs_set;
    let prefix_limits = crate::family::qwen::qwen36::settings::prefix_store_limits_of(
        settings.prefix_reuse,
        settings.prefix_store_entries,
    );
    let (engine, admitted) = crate::family::step::loop_step::serve::start_with_sessions(
        gguf,
        limits,
        ready_note,
        eos,
        sampler_vocab,
        trained,
        requested,
        sessions,
        allow_single,
        prefix_limits,
        crate::family::qwen::qwen36::settings::plain_prefix_limits_of(
            settings.prefix_reuse,
            settings.prefix_store_entries,
        ),
        disk,
        geometry,
        crate::family::qwen::recipe::ROUTED_EXPERTS,
        crate::family::qwen::recipe::model_of,
    )?;
    let mut served = settings.clone();
    served.context_limit = admitted;
    // Report the cache the started LoopStep actually resolved, in the shared vocabulary
    // (`KvFormat` pair + attached transform), not a settings-level approximation. The physical
    // LoopStep planes are `Int8G32` or `F16`; `KvDtype::Bf16` named the MLX form.
    let Some((pair, transform)) = engine.handle().kv_identity() else {
        return Err(EngError::Checkpoint(
            "q36 cuda: the started LoopStep published no KV identity".into(),
        ));
    };
    let (kv, kv_format, _) = crate::family::qwen::qwen36::settings::served_kv_identity(&pair);
    served.kv = kv;
    served.kv_format = Some(kv_format);
    served.kv_transform = Some(transform.tag());
    Ok((engine, bundle, served))
}

/// Loads and pins the tokenizer and builds the rules from the SAME loaded bundle BEFORE any device
/// work. A missing tokenizer file fails in seconds, not after a 20 GB upload. This function then
/// takes the one-engine guard and starts the engine thread. The state is `Loading` until `make`
/// returns. A load failure leaves `Error` with the message and releases the guard.
pub(crate) fn start(
    settings: &Q36Settings,
    ready_note: ReadyNote,
) -> Result<(Engine, TokenizerBundle, Q36Settings), EngError> {
    // The toggle is resolved HERE, before any work: a bad `Q36_VERIFY_GGUF_SHA256` spelling is
    // refused at startup, not on the engine thread after the projector exists; unset stays OFF
    // with no error (`sha256_wanted(None)` is `Ok(false)`, pinned in start_tests).
    let verify = sha256_wanted(std::env::var(VERIFY_SHA256_VAR).ok().as_deref())?;
    // Likewise the unpinned admission: a bad `Q36_ALLOW_UNPINNED_GGUF` spelling stops the start
    // before any weight is read; unset stays off.
    let allow_unpinned = allow_unpinned_wanted(std::env::var(ALLOW_UNPINNED_VAR).ok().as_deref())?;
    let device_first = device_first_wanted(std::env::var_os(DEVICE_FIRST_VAR).as_deref())?;
    let plan = startup_plan_of(settings, verify, allow_unpinned)?;
    for key in &settings.ignored_mlx_keys {
        eprintln!("{}", ignored_mlx_line(key));
    }
    let bundle =
        TokenizerBundle::load_for(&settings.tokenizer_dir, &tokenizer_pin()?, QWEN_PROTOCOL)?;
    let eos = bundle.eos_token_ids().to_vec();
    let sampler_vocab = usize::try_from(bundle.vocab_size())
        .map_err(|_| EngError::Checkpoint("tokenizer vocabulary exceeds usize".into()))?;
    let head_rows = head_rows_of()?;
    let rules = QwenRules::new(eos, sampler_vocab, head_rows)?;
    // The CUDA arm refuses the prefill budget, so its worker piece is the no-budget piece.
    let piece = usize::try_from(NO_BUDGET_PIECE).map_err(|_| {
        EngError::BadRequest("engine config: the worker piece exceeds usize".into())
    })?;
    let guard = BuildGuard::acquire()?;
    let owned = settings.clone();
    // A start that leaves the context or the cache form to the card gets them from the engine
    // thread once it has read the free memory; the server's request bound needs them before the
    // weights finish loading.
    let (announce, resolved) = if settings.context_auto || settings.kv_auto {
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        (Some(sender), Some(receiver))
    } else {
        (None, None)
    };
    let sessions = session_plan(&owned, device_first);
    // A named tiered member sized its banks itself: nothing is funded for sessions beside them,
    // so a count above one is refused here, before any weight is read.
    if let (Some(count), Some(_), true) = (sessions, owned.tiered, owned.max_seqs_set) {
        return Err(EngError::BadRequest(format!(
            "engine config: max_seqs {count} with a named tiered member: the member sizes the \
             banks and funds no sessions beside them; drop the member and the planner funds \
             them, or drop max_seqs"
        )));
    }
    // A start that named a session count asked for sessions: a step that cannot host them refuses.
    let allow_single = !owned.max_seqs_set;
    let on_demand = tiered_kv_on_demand(
        sessions,
        std::env::var_os("Q36_TIERED_KV_ON_DEMAND").as_deref(),
    );
    let engine = if let Some(seqs) = sessions {
        spawn_engine_noted(piece, ready_note, move |stages| {
            let (step, core) =
                make_announced(stages, owned, rules, plan, guard, announce, on_demand)?;
            crate::family::pooled_sessions::PooledSessions::new(step, core, seqs, allow_single)
        })?
    } else if owned.cuda_devices == [0] {
        spawn_engine_noted(piece, ready_note, move |stages| {
            make_announced(stages, owned, rules, plan, guard, announce, false)
        })?
    } else {
        spawn_engine_noted(piece, ready_note, move |stages| {
            make_multi(stages, owned, rules, plan, guard)
        })?
    };
    let served = match resolved {
        Some(receiver) => await_announced(&receiver, "q36 cuda", || engine.handle().failure())?,
        None => settings.clone(),
    };
    Ok((engine, bundle, served))
}

/// How many sessions a start serves and how it sizes them, or `None` for the one-session step.
///
/// A start that names no `max_seqs` runs the sessions executor for any form able to hold more
/// than one session. That form is the plain resident GGUF step on one card. The count then comes
/// from the cache pool, and `max_seqs` is only a cap. A named 1 keeps the one-session step.
fn session_plan(settings: &Q36Settings, device_first: bool) -> Option<usize> {
    if settings.cuda_devices != [0] {
        return None;
    }
    if settings.max_seqs_set {
        return (settings.max_seqs > 1).then_some(settings.max_seqs);
    }
    let plain = !settings.speculation.enabled()
        && settings.tiered.is_none()
        && settings.kv_offload_host_bytes.is_none()
        && !device_first
        && !super::sparse_exec::armed();
    // No fixed session cap: the context and memory planner funds the live count.
    plain.then_some(usize::MAX)
}

fn p2p_host_expert_bytes(name: &str, value: Option<&std::ffi::OsStr>) -> Result<u64, EngError> {
    match value {
        None => Ok(0),
        Some(value) => {
            crate::family::step::expert_placement::parse_strict_host_expert_bytes_override(
                name, value,
            )
        }
    }
}

#[cfg(test)]
pub(crate) fn check_worker_stack_refusal(admission: &crate::kernels::cuda::Admission) {
    use crate::kernels::cuda::peer_ring::{RingTransport, uniform_routes};
    let dims = super::common_tests::dims();
    let opts = step_options(16, WeightLayout::Native, KvMode::Fp16).unwrap();
    let table = ShardTable::new(&dims.shape, 2, 256).unwrap();
    assert!(matches!(CardStack::with_payload_and_routes(
        &dims, &opts, &[0,1], admission, &table, None, uniform_routes(2, RingTransport::HostStaged)
    ), Err(EngError::MemoryPlan(msg)) if msg.contains("worker sets")));
}

pub(super) fn card_session_options(hidden: usize) -> Result<(Option<usize>, bool), EngError> {
    let chunk_rows = super::card_prefill::configured_chunk_rows(
        std::env::var_os("Q36_P2P_CHUNK").as_deref(),
        hidden,
    )?;
    Ok((
        chunk_rows,
        std::env::var_os("Q36_P2P_PREFIX").is_some_and(|v| v == "1"),
    ))
}

/// The engine-thread half: everything CUDA is built here, in the gate's own order. The order is:
/// projector, memory figure, GGUF identity, open, load with admission, free-after-load floor, step
/// options from the loaded layout, and step resources. Then come the leaks, the step, and the
/// capture setting. The SHA-256 toggle arrives already resolved (`start()` checked it), so this
/// thread never reads the environment. The multi-device half of `make`: the eager whole-token
/// driver behind the same `DecodeSession` seam. The order follows the single-device gate:
/// device-set probe and peer enablement (formerly `check_device_set`, the probe-then-refuse gate),
/// GGUF identity, and shard table with per-card load plans. Next come one context and one resident
/// state per card, per-card loads through the session's own contexts, and the free-memory floor on
/// every card. Last come the leaks, the `BuildGuard` commit, and the session.
///
/// v1 refuses what the card path has no plan for: tiered expert banks, host-paged KV, and graph
/// capture. `check_cuda_serves` refuses an EXL3 pack and speculative decoding for every start. The
/// card kernels are native-layout only, so `kv_mode_of` sees `Native` exactly as the resident
/// step's load does.
fn make_multi(
    stages: &crate::sched::worker::Stages<'_>,
    settings: Q36Settings,
    rules: QwenRules,
    plan: StartupPlan,
    mut guard: BuildGuard,
) -> Result<(CardSession, DecodeSession), EngError> {
    if settings.tiered.is_some() {
        return Err(EngError::BadRequest(
            "cuda_devices: multi-device serving refuses the tiered expert banks".into(),
        ));
    }
    if settings.kv_offload_host_bytes.is_some() {
        return Err(EngError::BadRequest(
            "cuda_devices: multi-device serving refuses host-paged KV (kv_offload_host_bytes)"
                .into(),
        ));
    }
    if settings.capture {
        return Err(EngError::BadRequest(
            "cuda_devices: multi-device serving refuses graph capture".into(),
        ));
    }
    check_fused_inproj(
        settings.cuda_devices.len(),
        crate::family::project::cuda::gdn_fuse_inproj(),
    )?;
    stages.begin("probing devices");
    let facts = probe_device_set(&settings.cuda_devices)?;
    let link_profiles = probe_peer_link_profiles(&facts);
    let exec_plan =
        plan_peer_execution_with_links(&facts, PeerTopologyPolicy::from_env(), &link_profiles)
            .map_err(|refusal| {
                EngError::BadRequest(format!(
                    "cuda_devices {:?}: {refusal}",
                    settings.cuda_devices
                ))
            })?;
    if exec_plan.has_direct_p2p() {
        enable_qualified_peer_links(&facts, &exec_plan)?;
    }
    let first = &facts[0];
    eprintln!(
        "q36 cuda: devices {:?} probed: lead cc {}.{}, homogeneous_cc={}, transport={:?}, staged_bottleneck_gb_s={:?}",
        settings.cuda_devices,
        first.cc_major,
        first.cc_minor,
        exec_plan.homogeneous_cc,
        exec_plan.transport,
        exec_plan.min_staged_link_effective_gb_s(),
    );
    let (model, gguf) = open_gguf(
        &settings.artifact,
        plan.verify,
        plan.allow_unpinned,
        settings.gguf_sha256.as_deref(),
    )?;
    let inventory = Inventory::for_spec(&QWEN3_6_35B_A3B)?;
    let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, ROTARY_DIM)?;
    let dims = StepDims::new(&shape, &inventory)?;
    let kv_mode = kv_mode_of(settings.kv, WeightLayout::Native)?;
    let options = step_options(settings.context_limit, WeightLayout::Native, kv_mode)?;
    stages.begin("planning shards");
    let layers = LayerTable::new(&dims, &inventory)?;
    let weights = ModelWeights::from_checkpoint(&inventory, model.weights.header())?;
    // Experimental and default off: the bandwidth-waterfill placement
    // planner redistributes the sliceable roles instead of the even deal.
    // The planner budgets every sliced weight as card-resident, so each
    // card's host-expert budget is handed to it as free-byte relief: that
    // much sliced mass leaves the card for pinned host RAM at load. The
    // receipt's reason line says which candidate won and why.
    let waterfill = std::env::var_os("Q36_P2P_WATERFILL").is_some_and(|v| v == "1");
    let planned;
    let even_table;
    let table: &ShardTable = if waterfill {
        let mut profiles = profiles_from_facts(&facts);
        let host_expert_bytes = [
            p2p_host_expert_bytes(
                "Q36_P2P_HOST_EXPERT_BYTES_0",
                std::env::var_os("Q36_P2P_HOST_EXPERT_BYTES_0").as_deref(),
            )?,
            p2p_host_expert_bytes(
                "Q36_P2P_HOST_EXPERT_BYTES",
                std::env::var_os("Q36_P2P_HOST_EXPERT_BYTES").as_deref(),
            )?,
        ];
        for (profile, relief) in profiles.iter_mut().zip(host_expert_bytes) {
            profile.free_bytes += relief;
        }
        let policy = PlacementPolicy::default();
        let request = PlacementRequest {
            dims: &dims,
            kv_mode,
            weights: &weights,
            kv_capacity_rows: settings.context_limit as usize,
            delta_slots: options.delta_slots,
            profiles: &profiles,
            policy: &policy,
        };
        let plan = match plan_placement(&request) {
            Ok(plan) => plan,
            Err(err) => {
                report_hierarchical_headroom_on_refusal(
                    &profiles,
                    &policy,
                    &request,
                    512 * (1 << 20),
                );
                return Err(err);
            }
        };
        eprintln!(
            "q36 cuda: placement {} - {}",
            plan.receipt.chosen, plan.receipt.reason
        );
        planned = Some(plan);
        &planned.as_ref().expect("just set").table
    } else {
        even_table = ShardTable::new(&shape, settings.cuda_devices.len(), weights.column_block)?;
        &even_table
    };
    let loads = checkpoint_card_loads(table, &weights)?;
    // Experimental and default off. The original variable controls card 1;
    // the new card-0 variable leaves that existing setting compatible.
    let first_var = "Q36_P2P_HOST_EXPERT_BYTES_0";
    let second_var = "Q36_P2P_HOST_EXPERT_BYTES";
    let parse_card_override = |var| {
        std::env::var_os(var)
            .as_deref()
            .map(|value| p2p_host_expert_bytes(var, Some(value)))
            .transpose()
    };
    let env_overrides = [
        parse_card_override(first_var)?,
        parse_card_override(second_var)?,
    ];
    // The chunked session's layer sums carry m*hidden values, so the
    // mailbox payload grows past the eager cap when Q36_P2P_CHUNK is set
    // (capped at the transport's MAX_VALUES by max_chunk_rows).
    let (chunk_rows, prefix_enabled) = card_session_options(dims.shape.hidden)?;
    let chunk_payload = chunk_rows
        .map(|rows| {
            super::card_prefill::chunk_mailbox_values(rows, dims.shape.hidden, dims.shape.moe.top_k)
        })
        .transpose()?;
    // The chunked session runs typed attention on both cards. The whole path
    // is experimental and its two-card arms are unqualified, so the start
    // requires the adaptive arm (FIFI_CUDA_ATTN_PREFILL_ADAPT=1) as a
    // qualification gate: attention arms per device on every path, but no
    // two-card run has qualified the legacy arm here.
    if chunk_payload.is_some() {
        let adapt = std::env::var_os("FIFI_CUDA_ATTN_PREFILL_ADAPT");
        if !adapt.as_deref().is_some_and(|v| v == "1") {
            return Err(EngError::BadRequest(
                "Q36_P2P_CHUNK requires FIFI_CUDA_ATTN_PREFILL_ADAPT=1: the experimental \
                 two-card path is gated to the adaptive attention arm"
                    .into(),
            ));
        }
        eprintln!(
            "q36 cuda: Q36_P2P_CHUNK chunked prefill is experimental; its two-card arms are unqualified"
        );
    }
    let (stack, states) = CardStack::with_payload_and_routes(
        &dims,
        &options,
        &settings.cuda_devices,
        &served_admission(),
        table,
        chunk_payload,
        exec_plan.ring_routes(),
    )?;
    stack.transport().log_startup(
        "q36 cuda: card stack",
        exec_plan.transport,
        exec_plan.fallback_reason,
    );
    crate::family::mem::alloc_sampler::sample("q36_card_stack");
    stages.begin("loading weights");
    // CardStack already allocated the state pools and arenas on these contexts.
    // The borrowed loaders query free VRAM again, so only upload headroom is outstanding.
    let load = load_options(0, plan.modes.fixed_admission);
    let reserve_bytes = load.reserve.kv_cache + load.reserve.work + load.reserve.headroom;
    let mut card_plans: Vec<_> = (0..loads.len())
        .map(|c| super::card_weights::card_upload_plan(&loads[c], c))
        .collect();
    let spill_args: Vec<_> = (0..loads.len())
        .map(|c| {
            (
                &stack.contexts()[c],
                card_plans[c].names.as_slice(),
                card_plans[c].slices.as_slice(),
                reserve_bytes,
                env_overrides.get(c).copied().flatten(),
            )
        })
        .collect();
    let spill_plan = crate::family::step::expert_store::plan_multi_card_uploads(
        "q36 p2p",
        &model.weights,
        &spill_args,
    )?;
    if spill_plan.cards.len() != card_plans.len() {
        return Err(EngError::MemoryPlan("incomplete card spill plan".into()));
    }
    for (card, spill) in card_plans.iter_mut().zip(&spill_plan.cards) {
        card.host_expert_bytes = spill.planned_host_bytes;
    }
    let loaded = load_card_group(stack.contexts(), &model.weights, load, &card_plans)?;
    stages.begin("checking memory floors");
    for (card, context) in stack.contexts().iter().enumerate() {
        let info = context.memory_info()?;
        let floor = min_free_after_load()?;
        if info.free < floor {
            return Err(EngError::MemoryPlan(format!(
                "cuda admission: card {card} has {} bytes free after the load, below the {}-byte floor",
                info.free, floor
            )));
        }
        let metrics = loaded[card].physical_metrics(
            "q36 p2p",
            crate::kernels::cuda::device_is_integrated_on(context.device())?,
        )?;
        eprintln!(
            "q36 cuda: card {card} (device {}) weights loaded (device {} B, host-mapped {} B, logical {} B), free after load {} B",
            settings.cuda_devices[card],
            metrics.device_backed_bytes,
            metrics.host_mapped_bytes,
            metrics.logical_bytes(),
            info.free
        );
    }
    // LEAK: the same lifetime pattern as the single-device `make` - the stack,
    // the layer table and the weight sets are leaked for the process
    // lifetime, giving the session its 'static views; `guard.commit()` below
    // pins the one-engine flag, so any retry after this point is refused with
    // the documented text.
    let stack: &'static CardStack = Box::leak(Box::new(stack));
    let layers: &'static LayerTable = Box::leak(Box::new(layers));
    let loaded: &'static [CudaWeights] = Box::leak(loaded.into_boxed_slice());
    let weights: &'static [&'static CudaWeights] =
        Box::leak(loaded.iter().collect::<Vec<_>>().into_boxed_slice());
    guard.commit();
    let session = CardSession::new(
        stack,
        states,
        weights,
        layers,
        &inventory,
        &dims,
        &options,
        rules.eos,
        rules.sampler_vocab,
        // The identity half of the prefix path (see `gguf_prefix_identity`).
        gguf_prefix_identity(&model.weights, &gguf, settings.gguf_sha256.as_deref())?,
        // Experimental and default off: the card path's prefix save/restore
        // is wired but NOT yet qualified (the restore passed filler-agnostic
        // bench answers and failed a deeper turn-chain check; see the branch
        // doc). Q36_P2P_PREFIX=1 opts in.
        if prefix_enabled {
            crate::family::qwen::qwen36::settings::prefix_store_limits_of(
                settings.prefix_reuse,
                settings.prefix_store_entries,
            )
        } else {
            crate::family::session::StoreLimits {
                roots: 0,
                entries: 0,
            }
        },
        chunk_rows,
        // The score capability follows the device set: a mixed compute-capability set does
        // not score, whatever its opt-in let the ring do.
        exec_plan.homogeneous_cc,
    )?;
    // Experimental and default off: chunked prefill through both cards
    // (card_prefill.rs). Q36_P2P_CHUNK=<rows> sets the chunk size, capped
    // at MAX_VALUES/hidden; the views are freshly resolved from the same
    // leaked weights the session holds, so the chunk models live beside
    // the session in the enum. A refusal logs and leaves the per-token
    // path in place.
    Ok((session, DecodeSession::default()))
}

/// Multi-device serving refuses the GDN input-projection fusion. The fused `attn_qkv` matrix is a
/// row concatenation. Its multi-card slice plan (channel segments plus the z/beta/alpha siblings)
/// has neither a loader slice nor alignment tests. Refusing here keeps the sharded path on the four
/// separate projections that the shard table already deals.
fn check_fused_inproj(cards: usize, fused: bool) -> Result<(), EngError> {
    if cards > 1 && fused {
        return Err(EngError::BadRequest(
            "cuda_devices: multi-device serving refuses INFERENCE_CUDA_GDN_FUSE_INPROJ=1; the \
             fused input projection has no multi-card slice plan"
                .into(),
        ));
    }
    Ok(())
}

/// The card-short decision of one GGUF start, asked before any weight upload. The card's figures
/// are the ones the load's admission compares: native tensor bytes, KV reserve, headroom, and free
/// bytes. Thus a start that fits answers `None` and goes on unchanged. A card-short start that the
/// ladder fits on card plus host answers the tiered settings variant with its startup plan and the
/// decision. One that the ladder cannot carry prints why and goes on to the load's own refusal. A
/// config that names tiered experts, host-paged KV, or a device list is never asked.
fn lower_rung(
    projector: &CudaProjector,
    settings: &Q36Settings,
    plan: &StartupPlan,
    model: &GgufModel,
    on_demand: bool,
) -> Result<Option<(Q36Settings, StartupPlan, CardShort)>, EngError> {
    if plan.paged.is_some() || !settings.card_short_automatic(plan.device_first_native.is_some()) {
        return Ok(None);
    }
    let inventory = Inventory::for_spec(&QWEN3_6_35B_A3B)?;
    let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, ROTARY_DIM)?;
    let dims = StepDims::new(&shape, &inventory)?;
    let names = model.plan().device_names();
    let resident_names = names_without_experts(&names);
    let tensors = native_load_bytes(&model.weights, &names)?;
    let resident = native_load_bytes(&model.weights, &resident_names)?;
    let geometry = planning_geometry(&dims, &expert_quant(model.weights.header(), &dims)?)?;
    // The card and the host of this decision, read together.
    let facts = Facts::read_card(("q36 cuda tiered", "Qwen36"), projector.card_bytes())?;
    let free = facts.card_free();
    let initial = initial_cache(settings, &dims, plan.reserve, on_demand)?;
    let figures = CardFigures {
        free,
        tensors,
        expert_bytes: tensors.saturating_sub(resident),
        kv_cache: plan.reserve,
        kv_credit: initial.as_ref().map_or(0, |cache| cache.bank_credit),
        work: load_options(plan.reserve, plan.modes.fixed_admission)
            .reserve
            .work,
        headroom: prefill_headroom(plan.modes.fixed_admission) as u64,
        // The tiered variant runs with the fixed admission off: its banks admit with the legacy
        // headroom, so the ladder promises slots against that one.
        tiered_headroom: prefill_headroom(false) as u64,
        slot_bytes: bank_slot_bytes(geometry)?,
        after_load_floor: after_load_floor()?,
        session_part_bytes: session_part_bytes(
            &dims,
            settings,
            initial_cells(settings.context_limit),
        )?,
        sessions: planned_sessions(settings),
        sessions_named: settings.max_seqs_set,
        layers: dims.shape.kinds.len(),
        experts: dims.shape.moe.experts,
        top_k: dims.shape.moe.top_k,
    };
    match decide_for("q36 cuda", &figures, facts.host.budget()) {
        CardVerdict::Fits => Ok(None),
        CardVerdict::Refused { line } => {
            eprintln!("{line}");
            Ok(None)
        }
        CardVerdict::Short(short) => {
            let variant = settings.tiered_variant();
            let modes = runtime_modes(&variant)?;
            let mut variant_plan =
                StartupPlan::new(&variant, plan.verify, plan.allow_unpinned, modes)?;
            if settings.max_seqs_set && short.sessions < settings.max_seqs {
                return Err(EngError::MemoryPlan(format!(
                    "tiered: context {} cannot hold {} initial sessions",
                    settings.context_limit, settings.max_seqs
                )));
            }
            if let Some(initial) = initial {
                variant_plan.reserve = initial.bytes;
                variant_plan.initial_cells = Some(initial);
            }
            Ok(Some((variant, variant_plan, short)))
        }
    }
}

/// The load identity of a GGUF checkpoint for the prefix paths. It combines a header digest, a
/// sample of every tensor's bytes, the file length, and the modification time. It also includes any
/// pinned full-file digest from the operator, the pinned tokenizer digest, and the chat-template
/// digest. `gguf_identity_digest` says what a sample can miss. This identity is constant for one
/// loaded checkpoint, so folding it into a path leaves live save/restore behaviour unchanged.
fn gguf_prefix_identity(
    weights: &crate::weights::GgufWeights,
    gguf: &Path,
    pinned_sha256: Option<&str>,
) -> Result<crate::family::session::PrefixIdentity, EngError> {
    header_prefix_identity(weights.header(), gguf, pinned_sha256)
}

/// [`gguf_prefix_identity`] from the checkpoint's header alone, before its weights are open.
fn header_prefix_identity(
    header: &crate::weights::GgufHeader,
    gguf: &Path,
    pinned_sha256: Option<&str>,
) -> Result<crate::family::session::PrefixIdentity, EngError> {
    let digest = crate::weights::gguf_identity_digest(header, gguf, pinned_sha256)
        .map_err(|error| EngError::Checkpoint(format!("prefix identity: {error}")))?;
    let pin = tokenizer_pin()?;
    Ok(crate::family::session::PrefixIdentity::pinned(
        crate::weights::sha256_hex(&digest),
        crate::weights::sha256_hex(&pin.tokenizer_json),
        crate::weights::sha256_hex(&pin.chat_template_jinja),
    ))
}

/// The device bytes that the load's own admission asks for beside the weights at a cache form
/// and context. This includes the cache, the work, and the headroom of the plan that start
/// would run.
fn load_need_of<'a>(
    settings: &'a Q36Settings,
    plan: &'a StartupPlan,
) -> impl Fn(KvDtype, u32) -> Option<u64> + 'a {
    move |kv, context| {
        let variant = Q36Settings {
            kv,
            context_limit: context,
            ..settings.clone()
        };
        let modes = runtime_modes(&variant).ok()?;
        let probe = StartupPlan::new(&variant, plan.verify, plan.allow_unpinned, modes).ok()?;
        let reserve = load_options(probe.reserve, probe.modes.fixed_admission).reserve;
        probe
            .reserve
            .checked_add(reserve.work)?
            .checked_add(reserve.headroom)
    }
}

/// Whether the step can run the int8 cache. Its chunk prefill needs the prefill arena provided by
/// chunked prefill. Chunked prefill is the int8 cache's own default, and `Q36_CUDA_CHUNK_PREFILL=0`
/// switches it off. This reads the flag for the int8 form rather than the plan the config builds,
/// whose form is still undecided. The answer is the prefill admission's own predicate
/// (`needs_arena`). Thus the card choice never plans a form the step then refuses ("fixed prefill
/// admission: this step cannot use a chunk arena").
fn int8_cache_usable() -> bool {
    let chunked = match std::env::var_os(CHUNK_PREFILL_VAR) {
        // A malformed value fails closed; only an unset variable keeps the Q8 default.
        Some(value) => chunk_prefill_wanted(KvDtype::Q8, Some(&value)).unwrap_or(false),
        None => chunk_prefill_wanted(KvDtype::Q8, None).unwrap_or(true),
    };
    super::prefill_driver::needs_arena(WeightLayout::Native, KvMode::Int8G32, false, chunked)
}

/// Whether the prefill admission keeps a chunk arena for a cache form at a context, from the free
/// bytes before weight upload. It runs the admission's own rule for the form (the unfixed ladder
/// for fp16, `fixed_kv8_passes` for int8) over the state at that context. It holds back what the
/// weight load takes beyond its planned tensor bytes and the measurement band. It also charges the
/// headroom, the decode arena, and the device prefix tip as admission charges them. A question it
/// cannot answer is an error, never a yes.
fn prefill_admits_of<'a>(
    nsm: usize,
    settings: &'a Q36Settings,
    plan: &'a StartupPlan,
    (free, weights): (u64, u64),
) -> Result<impl Fn(KvDtype, u32) -> Result<bool, EngError> + 'a, EngError> {
    let dims = StepDims::new(
        &HostShape::from_spec(&QWEN3_6_35B_A3B, ROTARY_DIM)?,
        &Inventory::for_spec(&QWEN3_6_35B_A3B)?,
    )?;
    let tip = match plan.modes.prefix {
        PrefixMemory::DeviceTip => {
            crate::family::qwen::qwen36::settings::delta_state_bytes(&settings.spec)?
        }
        _ => 0,
    };
    let cap = chunk_prefill_rows(std::env::var_os(CHUNK_ROWS_VAR).as_deref())? as usize;
    let after_load = free
        .saturating_sub(weights)
        .saturating_sub(crate::family::mem::DEVICE.load_unplanned)
        .saturating_sub(crate::family::admission_sketch::ADMISSION_UNCERTAINTY_BAND_BYTES);
    let bytes = |value: u64| usize::try_from(value).unwrap_or(usize::MAX);
    Ok(move |kv: KvDtype, context: u32| {
        let mode = kv_mode_of(kv, WeightLayout::Native)?;
        let options = step_options(context, WeightLayout::Native, mode)?;
        let state = StateLayout::new(&dims, &options)?.bytes()?;
        let scratch = KernelScratch::for_dims(&dims, STEP_ROWS, mode)?;
        let decode = StepPlan::new(&dims, STEP_ROWS, &options, &scratch)?.arena_bytes();
        match mode {
            KvMode::Fp16 => super::prefill_plan::smallest_chunk_passes(
                &dims,
                nsm,
                bytes(after_load.saturating_sub(prefill_headroom(false) as u64)),
                (decode, bytes(tip)),
                state,
            ),
            KvMode::Int8G32 => {
                let resident = (state as u64) + (decode as u64) + tip;
                super::prefill_driver::fixed_kv8_passes(
                    &dims,
                    nsm,
                    (
                        bytes(after_load.saturating_sub(prefill_headroom(true) as u64)),
                        bytes(after_load.saturating_sub(resident)),
                    ),
                    (decode, bytes(tip)),
                    (state, context as usize, cap),
                )
            }
        }
    })
}

/// Whether `free` bytes hold `weights` and still leave `floor` free after the load.
fn weights_leave_the_floor(free: u64, weights: u64, floor: u64) -> bool {
    free >= weights.saturating_add(floor)
}

/// The memory receipt of a GGUF start, taken after the step and its banks exist. It records the
/// card used, the dense core, the share of the routed experts resident, and the bytes of each tier.
/// It sums the tier bytes layer by layer because a file with mixed record types has a size per
/// layer. `slots` is the bank depth of a tiered start, and `None` for a start holding every expert
/// on the card. `pinned` is what the engine's own host pool pins. `cache` is the key-value cache
/// it holds.
fn memory_receipt(
    projector: &CudaProjector,
    model: &GgufModel,
    dims: &StepDims,
    (slots, pinned): (Option<usize>, u64),
    cache: crate::family::mem::fill::CacheFigure,
) -> Result<crate::family::mem::fill::TierReceipt, EngError> {
    use crate::family::mem::fill::{LayerTier, TierReceipt};
    let info = projector.memory_info()?;
    let card = (
        u64::try_from(info.total).unwrap_or(0),
        u64::try_from(info.free).unwrap_or(0),
    );
    let names = model.plan().device_names();
    let dense = native_load_bytes(&model.weights, &names_without_experts(&names))?;
    let experts = u64::try_from(dims.shape.moe.experts).unwrap_or(0);
    let quants = expert_quant(model.weights.header(), dims)?;
    let held = slots.map_or(experts, |slots| u64::try_from(slots).unwrap_or(0));
    let layers: Vec<LayerTier> = layer_slot_bytes(dims, &quants)?
        .into_iter()
        .map(|slot_bytes| LayerTier {
            slots: held,
            slot_bytes,
        })
        .collect();
    Ok(TierReceipt::from_layers(card, dense, experts, &layers, pinned).with_cache(cache))
}

/// The cache of a pooled start at the cells where a session starts: the cells and the bytes. The
/// sessions executor builds its parts at these and grows them on demand.
struct InitialCache {
    cells: usize,
    bytes: u64,
    growth_reserve: u64,
    bank_credit: u64,
}

/// On-demand KV is opt-in (`Q36_TIERED_KV_ON_DEMAND=1`). The default keeps the full ceiling funded
/// at start. The 2026-11-23 default was withdrawn because its runs compared the flag with itself.
/// The path needs a card-short verdict with bank credit. `initial_cache` withholds that from a
/// 131072-cell ceiling, so it has no fidelity evidence.
fn tiered_kv_on_demand(sessions: Option<usize>, flag: Option<&std::ffi::OsStr>) -> bool {
    sessions.is_some() && flag == Some(std::ffi::OsStr::new("1"))
}

fn initial_cells(ceiling: u32) -> u32 {
    ceiling.min(crate::family::cell_pool::INITIAL_CELLS as u32)
}

fn initial_cache(
    settings: &Q36Settings,
    dims: &StepDims,
    full_reserve: u64,
    on_demand: bool,
) -> Result<Option<InitialCache>, EngError> {
    if !on_demand {
        return Ok(None);
    }
    let initial = initial_cells(settings.context_limit);
    let cells = initial as usize;
    let bytes = kv_cache_bytes(cells, serve_kv_mode(settings)?)?;
    let part = session_part_bytes(dims, settings, initial)?;
    let full_part = session_part_bytes(dims, settings, settings.context_limit)?;
    // During a grow the card holds both complete parts, including fixed state.
    let growth_reserve = full_part
        .saturating_mul(2)
        .saturating_sub(part)
        .saturating_sub(crate::family::mem::DEVICE.load_headroom);
    let bank_credit = full_reserve
        .saturating_sub(bytes)
        .saturating_sub(growth_reserve);
    // Keep the old plan where shrinking would not give any memory back to the banks.
    Ok((bank_credit > 0).then_some(InitialCache {
        cells,
        bytes,
        growth_reserve,
        bank_credit,
    }))
}

/// The sessions a start asks the lower rung to fund beside its banks: the named count, else the
/// tiered target. The planner takes what the card funds up to it.
fn planned_sessions(settings: &Q36Settings) -> usize {
    let target = if settings.max_seqs_set {
        settings.max_seqs
    } else {
        crate::family::seq_plan::GLOBAL_SESSION_TARGET
    };
    target.min((settings.context_limit / initial_cells(settings.context_limit).max(1)) as usize)
}

/// Device bytes of one session's part at its initial cells. This covers the planes, the DeltaNet,
/// and the convolution state that a session after the first keeps beside the banks.
fn session_part_bytes(
    dims: &StepDims,
    settings: &Q36Settings,
    cells: u32,
) -> Result<u64, EngError> {
    let kv_mode = kv_mode_of(settings.kv, WeightLayout::Native)?;
    let options = step_options(cells, WeightLayout::Native, kv_mode)?;
    Ok(u64::try_from(StateLayout::new(dims, &options)?.bytes()?).unwrap_or(u64::MAX))
}

/// The bytes that the weights must leave free after loading. This sums what the load takes beyond
/// the planned tensors plus the free-after-load floor that the start refuses below. The cache, the
/// work, and the headroom come after that check, so no context changes it.
fn after_load_floor() -> Result<u64, EngError> {
    let floor = u64::try_from(min_free_after_load()?).unwrap_or(u64::MAX);
    Ok(crate::family::mem::DEVICE
        .load_unplanned
        .saturating_add(floor))
}

/// Asks the card fit again with no prefill gate to check whether a fit exists at all. A fit
/// that exists only without the gate means the card fits the weights and a cache but no prefill
/// arena at any context. The start refuses that case by name.
fn require_prefill_room(
    settings: &Q36Settings,
    ask: CudaFitAsk,
    load_need: &dyn Fn(KvDtype, u32) -> Option<u64>,
) -> Result<(), EngError> {
    match choose_cuda_fit(&settings.spec, ask, load_need, &|_, _| Ok(true))? {
        Some(_) => Err(EngError::MemoryPlan(
            "q36 cuda: the card holds the weights and a KV cache but leaves no room for a prefill \
             arena at any context; name a smaller context_limit or a cache form that leaves \
             room"
                .to_owned(),
        )),
        None => Ok(()),
    }
}

/// The multiprocessor count the prefill admission sizes its chunk arena for.
fn device_nsm(projector: &CudaProjector) -> Result<usize, EngError> {
    projector.context().device_multiprocessors()
}

/// What the card choice reads from the device: the free bytes before the weights are uploaded and
/// the multiprocessor count.
#[derive(Clone, Copy)]
pub(crate) struct DeviceReading {
    pub(crate) free: u64,
    pub(crate) nsm: usize,
}

/// A card choice: the settings and startup plan of the cache form and context the card carries,
/// with the figures it was made from.
struct CardChoice {
    variant: Q36Settings,
    plan: StartupPlan,
    fit: CudaFit,
    free: u64,
}

/// The cache form and context for a start that left them to the card, from the device reading
/// and the weight bytes the load pins. It returns `None` for a config that fixes both. It gives the
/// same answer for a config fitting no form, which the lower rung or the load's own refusal
/// handles. The start and `check` both decide through this function.
fn card_choice(
    reading: DeviceReading,
    settings: &Q36Settings,
    plan: &StartupPlan,
    weights: u64,
    identity: Option<crate::family::kv_format::policy::CheckpointIdentity>,
    device: Option<&crate::family::execution_identity::DeviceRef>,
) -> Result<Option<CardChoice>, EngError> {
    if !(settings.kv_auto || settings.context_auto)
        || plan.paged.is_some()
        || plan.device_first_native.is_some()
        || !settings.card_short_automatic(false)
    {
        return Ok(None);
    }
    let free = reading.free;
    // A card that leaves the weights below the free-after-load floor holds no context: the lower
    // rung decides, before anything is uploaded (the same figure it is asked with).
    if !weights_leave_the_floor(free, weights, after_load_floor()?) {
        return Ok(None);
    }
    let ask = CudaFitAsk {
        free,
        weights,
        compact_usable: int8_cache_usable()
            && crate::family::kv_format::policy::int8_cache_qualified(
                &settings.spec,
                identity.as_ref(),
                device,
            ),
        kv: (!settings.kv_auto).then_some(settings.kv),
        context: (!settings.context_auto).then_some(settings.context_limit),
    };
    let load_need = load_need_of(settings, plan);
    let Some(fit) = choose_cuda_fit(
        &settings.spec,
        ask,
        &load_need,
        &prefill_admits_of(reading.nsm, settings, plan, (free, weights))?,
    )?
    else {
        require_prefill_room(settings, ask, &load_need)?;
        return Ok(None);
    };
    let variant = Q36Settings {
        kv: fit.form,
        context_limit: fit.context,
        ..settings.clone()
    };
    let modes = runtime_modes(&variant)?;
    let variant_plan = StartupPlan::new(&variant, plan.verify, plan.allow_unpinned, modes)?;
    Ok(Some(CardChoice {
        variant,
        plan: variant_plan,
        fit,
        free,
    }))
}

/// The cache form and context of a start that left them to the card, asked before any weight
/// upload. The free bytes are the ones the load's admission compares. The weight bytes are its
/// native tensors, so the choice charges what the load will. A start whose config fixes both
/// answers `None` and goes on unchanged. A start fitting no form gives the same answer, and the
/// lower rung or the load's own refusal handles it. The variant carries the chosen figures with its
/// own runtime modes and startup plan, since the cache form picks the prefill path.
fn card_fit(
    projector: &CudaProjector,
    settings: &Q36Settings,
    plan: &StartupPlan,
    model: &GgufModel,
) -> Result<Option<(Q36Settings, StartupPlan)>, EngError> {
    let weights = native_load_bytes(&model.weights, &model.plan().device_names())?;
    let reading = DeviceReading {
        free: u64::try_from(projector.memory_info()?.free).unwrap_or(u64::MAX),
        nsm: device_nsm(projector)?,
    };
    let Some(choice) = card_choice(
        reading,
        settings,
        plan,
        weights,
        crate::family::kv_format::policy::checkpoint_identity(model.weights.header()).ok(),
        projector.context().device_ref().ok(),
    )?
    else {
        return Ok(None);
    };
    let (free, fit) = (choice.free, choice.fit);
    let form = match fit.form {
        KvDtype::Q8 => "int8",
        KvDtype::F32 | KvDtype::F16 | KvDtype::Bf16 => "fp16",
    };
    if !settings.context_auto && fit.context < settings.context_limit {
        eprintln!(
            "q36 cuda: the named context_limit {} does not fit this card; starting at {}, the most the {form} KV cache holds beside the weights ({free} bytes free, {weights} bytes of weights)",
            settings.context_limit, fit.context
        );
    } else {
        eprintln!(
            "q36 cuda: context {} with the {form} KV cache, chosen from the card ({free} bytes free, {weights} bytes of weights); set context_limit and kv_dtype to override",
            fit.context
        );
    }
    Ok(Some((choice.variant, choice.plan)))
}

/// The startup checks that both CUDA starts make before reading the tokenizer. A setting no CUDA
/// start serves, or a misspelled admission flag, stops either path with the same message.
fn check_start(settings: &Q36Settings) -> Result<RuntimeModes, EngError> {
    kv_hadamard::check_q36_env(!settings.kv_auto && settings.kv != KvDtype::Q8)?;
    check_cuda_serves(settings)?;
    runtime_modes(settings)
}

/// The startup plan of settings, matching the one `start` builds before reading the card.
/// Thus `start` and `check` refuse an EXL3 pack or a speculative window with the same message
/// before reading any weight.
fn startup_plan_of(
    settings: &Q36Settings,
    verify: bool,
    allow_unpinned: bool,
) -> Result<StartupPlan, EngError> {
    let modes = check_start(settings)?;
    let device_first = device_first_wanted(std::env::var_os(DEVICE_FIRST_VAR).as_deref())?;
    if device_first {
        StartupPlan::new_device_first(settings, verify, allow_unpinned, modes)
    } else {
        StartupPlan::new(settings, verify, allow_unpinned, modes)
    }
}

/// The cache form and context a start with these settings would serve on this card, for `check`.
/// This uses the same choice `start` makes (`card_choice`), from the current card read and the
/// weights of the selected checkpoint. It returns `None` for settings that fix both, for a card
/// fitting no form, or for a checkpoint that cannot be opened. The load reports an unreadable
/// checkpoint itself.
pub(crate) fn planned_fit(settings: &Q36Settings) -> Result<Option<(KvDtype, u32)>, EngError> {
    let allow_unpinned = allow_unpinned_wanted(std::env::var(ALLOW_UNPINNED_VAR).ok().as_deref())?;
    let plan = startup_plan_of(settings, false, allow_unpinned)?;
    let (gguf, _, _) = select_gguf_noted(&settings.artifact, allow_unpinned)?;
    let model = open_qwen3_6_35b_a3b(&gguf, None)?;
    let weights = native_load_bytes(&model.weights, &model.plan().device_names())?;
    let projector = CudaProjector::new()?;
    let reading = DeviceReading {
        free: u64::try_from(projector.memory_info()?.free).unwrap_or(u64::MAX),
        nsm: device_nsm(&projector)?,
    };
    planned_fit_from(
        reading,
        settings,
        &plan,
        weights,
        crate::family::kv_format::policy::checkpoint_identity(model.weights.header()).ok(),
        projector.context().device_ref().ok(),
    )
}

/// `planned_fit` from figures already read.
fn planned_fit_from(
    reading: DeviceReading,
    settings: &Q36Settings,
    plan: &StartupPlan,
    weights: u64,
    identity: Option<crate::family::kv_format::policy::CheckpointIdentity>,
    device: Option<&crate::family::execution_identity::DeviceRef>,
) -> Result<Option<(KvDtype, u32)>, EngError> {
    Ok(
        card_choice(reading, settings, plan, weights, identity, device)?
            .map(|choice| (choice.variant.kv, choice.variant.context_limit)),
    )
}

/// Positions that `replan_smaller` subtracts from a card-planned context after admission
/// refuses it.
const REPLAN_STEP: u32 = 4096;

/// The plan of a start whose load refused the card-planned context. From a fresh read of free
/// bytes, it keeps the same cache form at the largest context below the refused one that now fits.
/// It returns `None` for a start that named both settings (nothing was planned) or where nothing
/// smaller fits.
fn replan_smaller(
    projector: &CudaProjector,
    settings: &Q36Settings,
    plan: &StartupPlan,
    model: &GgufModel,
) -> Result<Option<(Q36Settings, StartupPlan)>, EngError> {
    if !settings.context_auto || plan.paged.is_some() || plan.device_first_native.is_some() {
        return Ok(None);
    }
    let weights = native_load_bytes(&model.weights, &model.plan().device_names())?;
    let free = u64::try_from(projector.memory_info()?.free).unwrap_or(u64::MAX);
    if !weights_leave_the_floor(free, weights, after_load_floor()?) {
        return Ok(None);
    }
    let Some(fit) = choose_cuda_fit(
        &settings.spec,
        CudaFitAsk {
            free,
            weights,
            compact_usable: true,
            kv: Some(settings.kv),
            context: Some(settings.context_limit.saturating_sub(REPLAN_STEP)),
        },
        &load_need_of(settings, plan),
        &prefill_admits_of(device_nsm(projector)?, settings, plan, (free, weights))?,
    )?
    else {
        return Ok(None);
    };
    let variant = Q36Settings {
        context_limit: fit.context,
        ..settings.clone()
    };
    let modes = runtime_modes(&variant)?;
    let variant_plan = StartupPlan::new(&variant, plan.verify, plan.allow_unpinned, modes)?;
    eprintln!(
        "q36 cuda: the load's admission refused {} positions ({free} bytes free now); starting at {}",
        settings.context_limit, fit.context
    );
    Ok(Some((variant, variant_plan)))
}

fn make_announced(
    stages: &crate::sched::worker::Stages<'_>,
    settings: Q36Settings,
    rules: QwenRules,
    plan: StartupPlan,
    guard: BuildGuard,
    announce: Option<std::sync::mpsc::SyncSender<Announcement<Q36Settings>>>,
    on_demand: bool,
) -> Result<(QwenResidentStep<'static>, DecodeSession), EngError> {
    let built = make(
        stages,
        settings,
        rules,
        plan,
        guard,
        announce.as_ref(),
        on_demand,
    );
    announce_failure(&built, announce.as_ref());
    built
}

/// The engine-thread build reads the card and settles any cache form and context the start left
/// open. It then tells `start` what it serves and loads. [`make_announced`] reports any failure
/// before that announcement.
fn make(
    stages: &crate::sched::worker::Stages<'_>,
    settings: Q36Settings,
    rules: QwenRules,
    plan: StartupPlan,
    mut guard: BuildGuard,
    announce: Option<&std::sync::mpsc::SyncSender<Announcement<Q36Settings>>>,
    on_demand: bool,
) -> Result<(QwenResidentStep<'static>, DecodeSession), EngError> {
    let verify = plan.verify;
    let allow_unpinned = plan.allow_unpinned;
    stages.begin("initializing CUDA");
    crate::family::mem::alloc_sampler::phase("load");
    // Boxed, so the projector's own address stays put through the leak. The bound address is
    // its context's Rc allocation, which stays put either way.
    let projector = Box::new(CudaProjector::new()?);
    let binding = crate::family::mem::alloc_sampler::bind_context(projector.context());
    crate::family::mem::alloc_sampler::sample("q36_projector");
    let before = projector.memory_info()?;
    stages.begin("loading weights");
    let gguf = open_gguf(
        &settings.artifact,
        verify,
        allow_unpinned,
        settings.gguf_sha256.as_deref(),
    )?;
    // The cache form and context the config left open come from the free card.
    let (settings, plan) = match card_fit(&projector, &settings, &plan, &gguf.0)? {
        Some((variant, variant_plan)) => (variant, variant_plan),
        None => (settings, plan),
    };
    // The lower rung: a GGUF start the card cannot carry whole serves the tiered path when card
    // plus host can, instead of refusing at the load's admission.
    let (mut settings, mut plan, card_short) =
        match lower_rung(&projector, &settings, &plan, &gguf.0, on_demand)? {
            Some((variant, variant_plan, short)) => (variant, variant_plan, Some(short)),
            None => (settings, plan, None),
        };
    if let Some(announce) = announce {
        // A full slot means `start` already has an answer; a closed channel means it gave up.
        let _ = announce.try_send(Ok(settings.clone()));
    }
    let mut kv_cache = plan.reserve;
    let mut fixed_admission = plan.modes.fixed_admission;
    let tiered = tiered_plan_of(&settings);
    // A tiered load leaves the routed expert stacks in the file: the banks hold the hot ones.
    let (model, path) = &gguf;
    let device = match tiered {
        None => {
            match projector.load_model(model, load_options(kv_cache, fixed_admission)) {
                Ok(loaded) => loaded.device,
                // The card shrank between the plan and the load (a desktop process grew): plan
                // once more, from a fresh read, one step below the refused context.
                Err(refusal @ EngError::MemoryPlan(_)) => {
                    let Some((variant, variant_plan)) =
                        replan_smaller(&projector, &settings, &plan, model)?
                    else {
                        return Err(refusal);
                    };
                    settings = variant;
                    plan = variant_plan;
                    kv_cache = plan.reserve;
                    fixed_admission = plan.modes.fixed_admission;
                    projector
                        .load_model(model, load_options(kv_cache, fixed_admission))?
                        .device
                }
                Err(other) => return Err(other),
            }
        }
        Some(_) => {
            let names = model.plan().device_names();
            let names = names_without_experts(&names);
            projector.load(
                &model.weights,
                &names,
                load_options(kv_cache, fixed_admission),
            )?
        }
    };
    crate::family::mem::alloc_sampler::sample("q36_weights");
    let after = projector.memory_info()?;
    stages.begin("admitting memory");
    let floor = min_free_after_load()?;
    if after.free < floor {
        return Err(EngError::MemoryPlan(format!(
            "cuda admission: {} bytes free after the load is below the {}-byte floor",
            after.free, floor
        )));
    }
    let plan = plan.after_load(&settings, after.free)?;
    let StartupPlan {
        reserve: kv_cache,
        paged,
        device_first_native,
        modes,
        initial_cells,
        ..
    } = plan;
    let device_first = device_first_native.is_some();
    if device_first && paged.is_none() {
        require_device_first_room(after.free, kv_cache)?;
    }
    let inventory = Inventory::for_spec(&QWEN3_6_35B_A3B)?;
    let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, ROTARY_DIM)?;
    let dims = StepDims::new(&shape, &inventory)?;
    // The step layout is the loaded weights' own, never a constant or the load options: the
    // step's matvecs read the blocks the device holds (a mixed load is refused by layout()).
    // The KV mode is derived from the SAME parsed form against that layout (`kv_mode_of`),
    // so the step's mode always agrees with the admission's.
    let layout = device.layout()?;
    let kv_mode = kv_mode_of(settings.kv, layout)?;
    stages.begin("building the step");
    let mut options = step_options(settings.context_limit, layout, kv_mode)?;
    options.tiered = tiered;
    // The cache the context names is a ceiling: a start whose sessions grow on demand builds its
    // state at the initial cells and lets the banks take the rest of the card.
    let ceiling_cells = options.context_tokens;
    if let Some(initial) = &initial_cells {
        options.context_tokens = initial.cells;
    }
    let is_paged = paged.is_some();
    let head_dim = dims.shape.attn.head_dim;
    let res = match paged {
        Some(plan) => StepResources::allocate_paged(projector.context(), plan)?,
        None => StepResources::new(projector.context(), dims, &inventory, &options)?,
    };
    crate::family::mem::alloc_sampler::sample("q36_step_resources");
    // LEAK: the three owners are leaked for the process lifetime, giving
    // `QwenResidentStep<'static>`; an owning `Arc` variant would rewrite the qualified step
    // (>= 1,000 lines). `guard.commit()` right below pins the one-engine flag, so a retry after
    // ANY failure from here on — a `QwenResidentStep::new` or `set_capture_config` error leaves
    // the ~20 GB on the device — is refused with the documented text. A process whose engine
    // ended in Error or NativeFailed is restarted, not rebuilt.
    std::mem::forget(binding);
    let projector: &'static CudaProjector = Box::leak(projector);
    let weights: &'static CudaWeights = Box::leak(Box::new(device));
    let res: &'static StepResources = Box::leak(Box::new(res));
    guard.commit();
    let mut step = QwenResidentStep::new(projector.context(), res, weights, &options, rules)?;
    step.set_kv_transform(kv_hadamard::parse_specialist_env(
        kv_mode, is_paged, head_dim,
    )?)?;
    if initial_cells.is_some() {
        // The state is built small; the context the config named is what a session may grow to.
        step.set_ceiling_cells(ceiling_cells);
    }
    step.set_prefix_identity(gguf_prefix_identity(
        &model.weights,
        path,
        settings.gguf_sha256.as_deref(),
    )?);
    step.set_capture_config(CaptureConfig {
        capture: settings.capture,
        // Default off on serve; opt in via FIFI_STEP_SECTION_TIMING=1 (=0 rolls back).
        section_marks: crate::family::step::section_timing::step_section_timing_enabled()?,
    })?;
    // Q8 chunking defaults on at 1024 rows; overrides use the supported row ladder.
    // Other sessions keep DEFAULT_CUDA_PREFILL_CHUNK; MLX `prefill_chunk` is ignored.
    let kv8_chunked = modes.chunked && kv_mode == KvMode::Int8G32;
    step.set_kv8_chunked_prefill(kv8_chunked)?;
    step.set_m_sess_cap(if kv8_chunked {
        modes.chunk_rows
    } else {
        DEFAULT_CUDA_PREFILL_CHUNK
    });

    // The prefill arena: ONE admission after the load and the step build, from the post-load
    // snapshot less the selected headroom. Fixed mode also checks live free VRAM and refuses an
    // undersized plan; legacy mode may keep the per-token arm.
    if let Some(host_limit) = settings.kv_offload_host_bytes {
        let rows = res.paged.as_ref().and_then(|p| p.state.cache_rows());
        log_paged_kv(host_limit, device_first, rows, kv_cache);
    } else {
        if modes.prefix != PrefixMemory::Disabled {
            step.enable_pinned_prefix()?;
            enable_kv_disk(&mut step, &settings)?;
        }
        admit_resident_prefill(&mut step, &modes, kv_mode, tiered.is_some(), after.free)?;
    }
    let tiered_slots = attach_tiered_banks(
        &mut step,
        projector,
        &gguf,
        &res.dims,
        tiered,
        card_short.as_ref(),
        (
            initial_cells.as_ref().map_or(0, |c| c.growth_reserve),
            ceiling_cells,
            settings.prefix_reuse,
        ),
    )?;
    eprintln!(
        "q36 cuda: gguf weights resident ({} B), free after load {} B, context_limit {}, kv {}, \
         capture {}",
        before.free.saturating_sub(after.free),
        after.free,
        ceiling_cells,
        match options.kv_mode {
            KvMode::Fp16 => "fp16",
            KvMode::Int8G32 => "int8g32",
        },
        if settings.capture { "on" } else { "off" }
    );
    // The load's own reading is the first mark; the receipt is a report, never a reason to fail a
    // start that is otherwise good.
    step.record_free_vram("load", u64::try_from(after.free).unwrap_or(0));
    let cache = crate::family::mem::fill::CacheFigure {
        cells: u64::try_from(options.context_tokens).unwrap_or(0),
        bytes: kv_cache,
    };
    eprintln!(
        "{}",
        crate::family::mem::fill::report_line(
            "q36 cuda",
            memory_receipt(
                projector,
                model,
                &res.dims,
                (tiered_slots, step.tiered_pinned_bytes()),
                cache,
            ),
        )
    );
    Ok((step, DecodeSession::default()))
}

fn log_paged_kv(host_limit: u64, device_first: bool, rows: Option<usize>, kv_cache: u64) {
    if !device_first {
        eprintln!(
            "q36 cuda: host-paged KV, host limit {host_limit} B, physical state/arena/attention reserve {kv_cache} B; prefix reuse, capture and chunked prefill disabled"
        );
    } else if let Some(rows) = rows {
        eprintln!(
            "q36 cuda: device-first KV, cached rows {rows}, host overflow limit {host_limit} B, physical state/arena/attention reserve {kv_cache} B"
        );
    } else {
        eprintln!(
            "q36 cuda: device-first KV, fully resident; native state/arena reserve {kv_cache} B, host payloads absent"
        );
    }
}

fn admit_resident_prefill(
    step: &mut QwenResidentStep<'_>,
    modes: &RuntimeModes,
    kv_mode: KvMode,
    tiered: bool,
    free_after: usize,
) -> Result<(), EngError> {
    let mut extras = Vec::new();
    if modes.prefix == PrefixMemory::DeviceTip && step.pinned_prefix_enabled() {
        let tip_bytes = step.enable_device_tip()?;
        extras.push(Extra {
            name: "device-prefix-delta",
            fixed: tip_bytes,
            bytes_per_token: 0,
        });
    }
    let arena = arena_wanted(kv_mode, modes.chunk_off);
    if tiered {
        step.set_tiered_chunk(tiered_chunk_arm());
    }
    if arena {
        let device_free = free_after.saturating_sub(prefill_headroom(modes.fixed_admission));
        let budget = PrefillBudget {
            device_free,
            extras,
        };
        let verdict = step.admit_prefill(
            budget,
            modes.context_staging,
            modes.fixed_admission,
            modes.wide_stage,
        )?;
        let line = if kv_mode == KvMode::Int8G32 {
            kv8_prefill_start_line(&verdict)
        } else {
            prefill_start_line(&verdict)
        };
        eprintln!("{line}");
    } else {
        eprintln!("q36 cuda: prefill chunk off (Q36_CUDA_CHUNK_PREFILL=0): one token per step");
    }
    Ok(())
}

fn attach_tiered_banks(
    step: &mut QwenResidentStep<'_>,
    projector: &CudaProjector,
    gguf: &(GgufModel, PathBuf),
    dims: &StepDims,
    tiered: Option<TieredPlan>,
    card_short: Option<&CardShort>,
    (growth_reserve, ceiling_cells, prefix_reuse): (u64, usize, bool),
) -> Result<Option<usize>, EngError> {
    let Some(plan) = tiered else {
        return Ok(None);
    };
    // The banks come last: they take what the weights, the KV cache and the step state left.
    let slots = attach_tiered_parts(
        step,
        projector.context(),
        ((gguf.0.weights.header(), &gguf.1), dims),
        &plan,
        // The sessions the planner funded beside the banks; a config that named its tiered
        // member sized its banks itself and keeps them whole.
        (card_short.map_or(1, |s| s.sessions), growth_reserve),
    )?;
    if prefix_reuse {
        step.configure_tiered_prefix_store(ceiling_cells)?;
    }
    eprintln!(
        "q36 cuda: tiered, {} slots per layer, {} cpu threads, timeout {} ms",
        slots, plan.threads, plan.timeout_ms
    );
    if let Some(short) = card_short {
        step.set_sessions_funded(short.sessions);
        eprintln!("{}", short.line(slots, ceiling_cells));
        if prefix_reuse {
            eprintln!(
                "q36 cuda: prefix reuse follows the tiered engine's prefix store, which is off \
                 unless Q36_TIERED_PREFIX=1"
            );
        }
    }
    Ok(Some(slots))
}

/// Any reason this start cannot run the on-disk prefix tier, regardless of the config. A start
/// keeping only some experts on the card saves no prefixes by default. This covers the explicit
/// `tiered` option and the lower rung a card too small for the checkpoint takes. Thus a cache
/// directory would only hold entries nothing reads.
fn kv_disk_blocker(settings: &Q36Settings) -> Option<&'static str> {
    settings
        .tiered
        .is_some()
        .then_some("a tiered-experts start keeps no prefix entries to spill")
}

/// Starts the on-disk prefix tier as requested by the config, the environment, or the build
/// default, and says in one line whether it runs. A malformed override stops the start. A directory
/// that cannot be used leaves the tier off.
fn enable_kv_disk(step: &mut QwenResidentStep<'_>, settings: &Q36Settings) -> Result<(), EngError> {
    use crate::family::kv_disk as kv_cache;
    if let Some(reason) = kv_disk_blocker(settings) {
        eprintln!("q36 cuda: kv disk tier off: {reason}");
        return Ok(());
    }
    if let Some((resolved, origin)) =
        kv_cache::plan_tier(settings.kv_cache.as_ref(), KV_FAMILY, "q36 cuda")?
    {
        step.enable_disk_tier(&resolved, origin);
    }
    Ok(())
}

#[cfg(test)]
mod initial_cache_tests {
    use super::*;
    use crate::family::qwen::qwen36::settings::{Backend, Q36Env, Q36Options};

    fn settings(body: &str) -> Q36Settings {
        let options: Q36Options = serde_json::from_str(body).expect("a valid qwen36 object");
        Q36Settings::new(
            Path::new("/m"),
            Path::new("/t"),
            Some(&options),
            &Q36Env::default(),
            Backend::Cuda,
        )
        .expect("valid settings")
    }

    #[test]
    fn an_opted_in_pool_credits_only_bytes_not_needed_for_growth() {
        let inv = Inventory::for_spec(&QWEN3_6_35B_A3B).unwrap();
        let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, ROTARY_DIM).unwrap();
        let dims = StepDims::new(&shape, &inv).unwrap();
        let pooled = settings(r#"{"context_limit":32768}"#);
        let mode = serve_kv_mode(&pooled).unwrap();
        let full = kv_cache_bytes(32768, mode).unwrap();
        let flag = Some(std::ffi::OsStr::new("1"));
        let enabled = tiered_kv_on_demand(session_plan(&pooled, false), flag);
        let initial = initial_cache(&pooled, &dims, full, enabled)
            .unwrap()
            .unwrap();
        assert_eq!(initial.cells, 1024);
        assert_eq!(initial.bytes, kv_cache_bytes(1024, mode).unwrap());
        assert_eq!(
            initial.bytes + initial.growth_reserve + initial.bank_credit,
            full
        );
        assert!(initial.bank_credit > 0);
        let startup_part = session_part_bytes(&dims, &pooled, 1024).unwrap();
        let old_part = session_part_bytes(&dims, &pooled, 31744).unwrap();
        let new_part = session_part_bytes(&dims, &pooled, 32768).unwrap();
        assert!(
            startup_part + crate::family::mem::DEVICE.load_headroom + initial.growth_reserve
                >= old_part + new_part
        );

        assert!(!tiered_kv_on_demand(session_plan(&pooled, true), flag));
        assert!(!tiered_kv_on_demand(session_plan(&pooled, false), None));
        assert!(!tiered_kv_on_demand(
            session_plan(&pooled, false),
            Some(std::ffi::OsStr::new("0"))
        ));
        // Device-first without a host quota can yield a normal plan, but start uses the plain executor.
        let disabled = tiered_kv_on_demand(session_plan(&pooled, true), flag);
        assert!(
            initial_cache(&pooled, &dims, full, disabled)
                .unwrap()
                .is_none()
        );
        let long = settings(r#"{"context_limit":131072}"#);
        assert!(
            initial_cache(&long, &dims, kv_cache_bytes(131072, mode).unwrap(), true)
                .unwrap()
                .is_none()
        );
        let short = settings(r#"{"context_limit":512}"#);
        assert_eq!(initial_cells(short.context_limit), 512);
        assert_eq!(planned_sessions(&short), 1);
    }
}

#[cfg(test)]
mod after_load_floor_tests {
    use super::*;

    /// The measured start: Q4_K_M weights on a card with 21.6 GB free planned a 9,216-cell int8
    /// cache and the load then refused with 909,967,360 bytes free against the 1 GiB floor. The
    /// fit now sees that the weights alone leave less than the floor, at that level and one step
    /// below, and answers the lower rung before any upload.
    #[test]
    fn the_weights_alone_below_the_floor_leave_no_context() {
        let weights = 20_408_576_512u64;
        let floor = crate::family::mem::DEVICE.load_unplanned + (1 << 30);
        assert!(!weights_leave_the_floor(21_600_468_992, weights, floor));
        assert!(!weights_leave_the_floor(21_300_000_000, weights, floor));
        assert!(weights_leave_the_floor(weights + floor, weights, floor));
        assert!(!weights_leave_the_floor(
            weights + floor - 1,
            weights,
            floor
        ));
    }
}

#[cfg(test)]
mod chunk_prefill_flag_tests {
    use super::{
        ChunkVerdict, KvDtype, PrefixMemory, chunk_prefill_rows, chunk_prefill_wanted,
        context_staging_wanted, kv8_prefill_start_line,
    };
    use std::ffi::OsStr;

    #[test]
    fn p2p_kv_charge_matches_the_resident_state_at_128k() {
        use crate::family::decode_step::state_layout::StateLayout;

        let inventory = super::Inventory::for_spec(&super::QWEN3_6_35B_A3B).unwrap();
        let shape =
            super::HostShape::from_spec(&super::QWEN3_6_35B_A3B, super::ROTARY_DIM).unwrap();
        let dims = super::StepDims::new(&shape, &inventory).unwrap();
        for mode in [super::KvMode::Fp16, super::KvMode::Int8G32] {
            let options = super::step_options(131072, super::WeightLayout::Native, mode).unwrap();
            let state = StateLayout::new(&dims, &options).unwrap();
            assert_eq!(
                state.kv.total as u64,
                super::kv_cache_bytes(131072, mode).unwrap()
            );
        }
    }

    #[test]
    fn p2p_expert_budgets_default_off_and_validate_each_card() {
        let parse = super::p2p_host_expert_bytes;
        assert_eq!(parse("card0", None).unwrap(), 0);
        assert_eq!(parse("card1", None).unwrap(), 0);
        assert_eq!(
            parse("card0", Some(OsStr::new("2147483648"))).unwrap(),
            2 << 30
        );
        assert_eq!(
            parse("card1", Some(OsStr::new("4294967296"))).unwrap(),
            4 << 30
        );
        for invalid in ["", "-1", "two", "18446744073709551616"] {
            let error = parse("card0", Some(OsStr::new(invalid))).unwrap_err();
            assert!(format!("{error:?}").contains("card0"));
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            assert!(parse("card0", Some(OsStr::from_bytes(&[0xff]))).is_err());
        }
    }

    #[test]
    fn wide_stage_defaults_on_and_zero_rolls_it_back() {
        use super::wide_stage_wanted;
        // The flip: unset means ON; =0 is the documented rollback; the parse
        // rules match every prefill flag (only 0 or 1, else a typed refusal).
        assert!(wide_stage_wanted(None).unwrap());
        assert!(!wide_stage_wanted(Some(OsStr::new("0"))).unwrap());
        assert!(wide_stage_wanted(Some(OsStr::new("1"))).unwrap());
        assert!(wide_stage_wanted(Some(OsStr::new("x"))).is_err());
    }

    #[test]
    fn wide_stage_inert_reason_names_every_silent_mode() {
        use super::wide_stage_inert_reason as reason;
        // Fixed admission holds: the flag is live, no reason.
        assert_eq!(reason(true, KvDtype::Q8, true, true, false, false), None);
        // Each mode that drops fixed admission names itself, most specific first.
        assert_eq!(
            reason(false, KvDtype::Q8, true, true, false, true),
            Some("host KV offload")
        );
        assert_eq!(
            reason(false, KvDtype::Q8, true, true, true, false),
            Some("tiered mode")
        );
        assert_eq!(
            reason(false, KvDtype::F32, true, true, false, false),
            Some("non-Q8 KV dtype")
        );
        assert_eq!(
            reason(false, KvDtype::Q8, false, true, false, false),
            Some("chunked prefill off (Q36_CUDA_CHUNK_PREFILL=0)")
        );
        assert_eq!(
            reason(false, KvDtype::Q8, true, false, false, false),
            Some("context staging off (Q36_CUDA_KV8_STAGE_CONTEXT=0)")
        );
        assert_eq!(
            reason(false, KvDtype::Q8, true, true, false, false),
            Some("fixed admission off (Q36_CUDA_KV8_FIXED_ADMISSION=0)")
        );
    }

    #[test]
    fn prefix_memory_never_enables_prefix_reuse() {
        for pinned in [None, Some(OsStr::new("0")), Some(OsStr::new("1"))] {
            for device in [None, Some(OsStr::new("0")), Some(OsStr::new("1"))] {
                assert!(
                    PrefixMemory::from_flags(false, pinned, device, true) == PrefixMemory::Disabled
                );
            }
        }
    }

    #[test]
    fn prefix_memory_defaults_to_device_tip_when_reuse_is_on() {
        assert!(PrefixMemory::from_flags(true, None, None, true) == PrefixMemory::DeviceTip);
        assert!(
            PrefixMemory::from_flags(true, Some(OsStr::new("1")), None, true)
                == PrefixMemory::DeviceTip
        );
    }

    #[test]
    fn pinned_zero_restores_pageable_even_when_device_is_requested() {
        for device in [None, Some(OsStr::new("0")), Some(OsStr::new("1"))] {
            assert!(
                PrefixMemory::from_flags(true, Some(OsStr::new("0")), device, true)
                    == PrefixMemory::Disabled
            );
        }
    }

    #[test]
    fn state_only_zero_keeps_the_pinned_host_path() {
        assert!(
            PrefixMemory::from_flags(true, None, Some(OsStr::new("0")), true)
                == PrefixMemory::Pinned
        );
        assert!(
            PrefixMemory::from_flags(true, Some(OsStr::new("1")), Some(OsStr::new("0")), true)
                == PrefixMemory::Pinned
        );
    }

    #[test]
    fn invalid_prefix_flag_values_do_not_enable_the_memory_mode() {
        for value in ["", "true", "yes", "2", " 1"] {
            assert!(
                PrefixMemory::from_flags(true, Some(OsStr::new(value)), None, true)
                    == PrefixMemory::Disabled
            );
            assert!(
                PrefixMemory::from_flags(
                    true,
                    Some(OsStr::new("1")),
                    Some(OsStr::new(value)),
                    true
                ) == PrefixMemory::Pinned
            );
        }
    }

    #[test]
    fn unsupported_tiered_backend_ignores_implicit_prefix_memory() {
        assert!(PrefixMemory::from_flags(true, None, None, false) == PrefixMemory::Disabled);
        assert!(
            PrefixMemory::from_flags(true, None, Some(OsStr::new("0")), false)
                == PrefixMemory::Disabled
        );
    }

    #[test]
    fn explicit_unsupported_requests_still_reach_mode_validation() {
        assert!(
            PrefixMemory::from_flags(true, Some(OsStr::new("1")), None, false)
                == PrefixMemory::Pinned
        );
        assert!(
            PrefixMemory::from_flags(true, None, Some(OsStr::new("1")), false)
                == PrefixMemory::DeviceTip
        );
        assert!(
            PrefixMemory::from_flags(true, Some(OsStr::new("0")), Some(OsStr::new("1")), false)
                == PrefixMemory::Disabled
        );
    }

    #[cfg(unix)]
    #[test]
    fn invalid_unicode_cannot_enable_prefix_memory() {
        use std::os::unix::ffi::OsStrExt;
        let invalid = OsStr::from_bytes(&[0xff]);
        assert!(
            PrefixMemory::from_flags(true, Some(invalid), None, true) == PrefixMemory::Disabled
        );
        assert!(PrefixMemory::from_flags(true, None, Some(invalid), true) == PrefixMemory::Pinned);
    }

    #[test]
    fn context_staging_defaults_on_and_zero_restores_legacy() {
        assert!(context_staging_wanted(None).unwrap());
        assert!(!context_staging_wanted(Some(OsStr::new("0"))).unwrap());
        assert!(context_staging_wanted(Some(OsStr::new("1"))).unwrap());
    }

    #[test]
    fn fixed_admission_defaults_on_and_all_kill_switches_win() {
        assert!(
            !super::fixed_admission_wanted(KvDtype::Q8, true, true, Some(OsStr::new("0"))).unwrap()
        );
        for (kv, chunked, context, wanted) in [
            (KvDtype::Q8, true, true, true),
            (KvDtype::Q8, false, true, false),
            (KvDtype::Q8, true, false, false),
            (KvDtype::F32, true, true, false),
        ] {
            for flag in [None, Some(OsStr::new("1"))] {
                assert_eq!(
                    super::fixed_admission_wanted(kv, chunked, context, flag).unwrap(),
                    wanted
                );
            }
        }
        assert!(
            super::fixed_admission_wanted(KvDtype::Q8, false, false, Some(OsStr::new("invalid")),)
                .is_err()
        );
        assert_eq!(super::prefill_headroom(false), 1usize << 30);
        assert_eq!(super::prefill_headroom(true), 256usize << 20);
        assert_eq!(
            super::super::pinned::min_free_after_load_default(),
            1usize << 30
        );
    }

    #[test]
    fn q8_chunking_defaults_on_and_accepts_only_zero_or_one() {
        assert!(chunk_prefill_wanted(KvDtype::Q8, None).unwrap());
        assert!(!chunk_prefill_wanted(KvDtype::Q8, Some(OsStr::new("0"))).unwrap());
        assert!(chunk_prefill_wanted(KvDtype::Q8, Some(OsStr::new("1"))).unwrap());
        for kv in [KvDtype::F32, KvDtype::Q8] {
            for invalid in ["", "true", "yes", "2", " 1"] {
                assert!(chunk_prefill_wanted(kv, Some(OsStr::new(invalid))).is_err());
            }
        }
    }

    #[test]
    fn the_rollback_flag_reaches_the_arena_decision_at_fp16() {
        use super::{arena_wanted, chunk_rollback_requested};
        use crate::family::qwen::qwen36::cuda::dims::KvMode;
        assert!(!chunk_rollback_requested(None));
        assert!(!chunk_rollback_requested(Some(OsStr::new("1"))));
        assert!(chunk_rollback_requested(Some(OsStr::new("0"))));
        // FP16 chunks through the arena unless the flag is 0; Int8G32 consults the flag itself.
        assert!(arena_wanted(KvMode::Fp16, chunk_rollback_requested(None)));
        assert!(arena_wanted(
            KvMode::Fp16,
            chunk_rollback_requested(Some(OsStr::new("1")))
        ));
        assert!(!arena_wanted(
            KvMode::Fp16,
            chunk_rollback_requested(Some(OsStr::new("0")))
        ));
        assert!(arena_wanted(
            KvMode::Int8G32,
            chunk_rollback_requested(Some(OsStr::new("0")))
        ));
    }

    #[test]
    fn fp16_default_is_unchanged() {
        assert!(!chunk_prefill_wanted(KvDtype::F32, None).unwrap());
        assert!(!chunk_prefill_wanted(KvDtype::F32, Some(OsStr::new("0"))).unwrap());
        assert!(chunk_prefill_wanted(KvDtype::F32, Some(OsStr::new("1"))).unwrap());
    }

    #[test]
    fn kv8_start_line_names_actual_mode_and_kill_switch() {
        let on = kv8_prefill_start_line(&ChunkVerdict::Ready { m_sess: 1024 });
        assert!(on.contains("prefill chunk M_sess 1024 | KV8 mode=chunked"));
        assert!(on.contains("Q36_CUDA_CHUNK_PREFILL=0 disables chunking"));
        for verdict in [
            ChunkVerdict::Kv8,
            ChunkVerdict::NoArena,
            ChunkVerdict::Tiered,
        ] {
            let off = kv8_prefill_start_line(&verdict);
            assert!(off.contains("KV8 mode=per-token"));
            assert!(off.contains("Q36_CUDA_CHUNK_PREFILL=0 disables chunking"));
        }
    }

    #[test]
    fn requested_bulk_sizes_are_explicit_and_default_to_1024() {
        assert_eq!(chunk_prefill_rows(None).unwrap(), 1024);
        for rows in ["16", "128", "512", "1024", "2048"] {
            assert_eq!(
                chunk_prefill_rows(Some(OsStr::new(rows))).unwrap(),
                rows.parse::<u32>().unwrap()
            );
        }
        for bad in ["", "0", "1", "64", "1025", "4096", " 512"] {
            assert!(chunk_prefill_rows(Some(OsStr::new(bad))).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn invalid_unicode_cannot_silently_enable_chunking() {
        use std::os::unix::ffi::OsStrExt;
        for kv in [KvDtype::F32, KvDtype::Q8] {
            assert!(chunk_prefill_wanted(kv, Some(OsStr::from_bytes(&[0xff]))).is_err());
        }
    }

    include!("prefill_ttft_tests.rs");
}

#[cfg(test)]
mod paged_start_tests {
    use super::*;
    use crate::family::qwen::qwen36::settings::{Backend, Q36Env, Q36Options};

    /// The floor the admission reads in this process (the default, or `Q36_CUDA_MIN_FREE_MIB`),
    /// so the arithmetic tests hold under either.
    fn floor() -> usize {
        super::super::pinned::min_free_after_load().unwrap()
    }

    fn settings(body: &str) -> Q36Settings {
        let options: Q36Options = serde_json::from_str(body).unwrap();
        Q36Settings::new(
            Path::new("/not-opened"),
            Path::new("/not-opened"),
            Some(&options),
            &Q36Env::default(),
            Backend::Cuda,
        )
        .unwrap()
    }

    fn modes(chunked: bool) -> RuntimeModes {
        RuntimeModes {
            chunked,
            chunk_off: false,
            chunk_rows: 512,
            context_staging: false,
            fixed_admission: false,
            wide_stage: false,
            prefix: PrefixMemory::Disabled,
        }
    }

    #[test]
    fn a_tiered_start_leaves_the_disk_tier_off() {
        let tiered = settings(r#"{"capture":false,"tiered":{"slots":40}}"#);
        assert!(kv_disk_blocker(&tiered).is_some());
        assert!(kv_disk_blocker(&settings("{}")).is_none());
        let tiered_with_cache =
            settings(r#"{"capture":false,"tiered":{"slots":"auto"},"kv_cache":{"enabled":true}}"#);
        assert!(kv_disk_blocker(&tiered_with_cache).is_some());
    }

    #[test]
    fn absent_offload_preserves_the_resident_loader_reserve() {
        let settings = settings("{}");
        let plan = StartupPlan::new(&settings, false, false, modes(false)).unwrap();
        assert!(plan.paged.is_none());
        assert_eq!(
            plan.reserve,
            kv_cache_bytes(
                settings.context_limit as usize,
                serve_kv_mode(&settings).unwrap()
            )
            .unwrap(),
        );
    }

    #[test]
    fn paged_startup_retains_the_exact_physical_resource_plan() {
        let settings = settings(
            r#"{"kv_dtype":"q8","context_limit":131072,"kv_offload_host_bytes":2000000000,"capture":false}"#,
        );
        let plan = StartupPlan::new(&settings, false, false, modes(false)).unwrap();
        assert_eq!(
            plan.reserve,
            u64::try_from(plan.paged.as_ref().unwrap().device_bytes().unwrap()).unwrap()
        );
        assert!(plan.reserve < kv_cache_bytes(131072, KvMode::Int8G32).unwrap());
    }

    #[test]
    fn device_first_start_uses_the_complete_resident_reserve_without_host_payloads() {
        let configured = settings(
            r#"{"kv_dtype":"q8","context_limit":33280,"kv_offload_host_bytes":1,"capture":false}"#,
        );
        let plan = StartupPlan::new_device_first(&configured, false, false, modes(false)).unwrap();
        assert!(plan.paged.is_none());
        let inventory = Inventory::for_spec(&QWEN3_6_35B_A3B).unwrap();
        let shape = HostShape::from_spec(&QWEN3_6_35B_A3B, ROTARY_DIM).unwrap();
        let dims = StepDims::new(&shape, &inventory).unwrap();
        let options = step_options(33280, WeightLayout::Native, KvMode::Int8G32).unwrap();
        let state =
            crate::family::decode_step::state_layout::StateLayout::new(&dims, &options).unwrap();
        let scratch =
            super::super::step_plan::KernelScratch::for_dims(&dims, 1, KvMode::Int8G32).unwrap();
        let step = super::super::step_plan::StepPlan::new(&dims, 1, &options, &scratch).unwrap();
        let native = state.bytes().unwrap() + step.arena_bytes();
        assert!(
            plan.reserve < native as u64,
            "pre-load reserve must exclude the full KV pool"
        );
        let plan = plan.after_load(&configured, floor() + native).unwrap();
        assert!(plan.paged.is_none());
        assert_eq!(plan.reserve, native as u64);

        let absent = settings("{}");
        let plan = StartupPlan::new_device_first(&absent, false, false, modes(false)).unwrap();
        assert_eq!(
            plan.reserve,
            StartupPlan::new(&absent, false, false, modes(false))
                .unwrap()
                .reserve
        );
    }

    #[test]
    fn tiny_native_fit_is_not_rejected_by_rounded_page_reservation() {
        let configured = settings(
            r#"{"kv_dtype":"q8","context_limit":2,"kv_offload_host_bytes":1,"capture":false}"#,
        );
        let plan = StartupPlan::new_device_first(&configured, false, false, modes(false)).unwrap();
        let native = plan.device_first_native.unwrap();
        assert!(plan.reserve as usize <= native);
        let plan = plan.after_load(&configured, floor() + native).unwrap();
        assert!(plan.paged.is_none());
        assert_eq!(plan.reserve as usize, native);
    }

    #[test]
    fn device_first_selects_the_measured_cache_budget_after_loading_weights() {
        let configured = settings(
            r#"{"kv_dtype":"q8","context_limit":1280,"kv_offload_host_bytes":33554432,"capture":false}"#,
        );
        let dims = super::super::common_tests::dims();
        let paging = super::super::paging_plan::PagingPlan::new(&dims, 1280).unwrap();
        let group = paging.group.total * paging.full_layers;
        let plan = StartupPlan::new_device_first(&configured, false, false, modes(false)).unwrap();
        let fixed = plan.reserve as usize;
        let plan = plan
            .after_load(&configured, floor() + fixed + 2 * group)
            .unwrap();
        assert_eq!(
            plan.paged.as_ref().unwrap().cache_rows(),
            Some(2 * paging.group_cells)
        );
        assert_eq!(plan.reserve as usize, fixed + 2 * group);

        let plan = StartupPlan::new_device_first(&configured, false, false, modes(false)).unwrap();
        assert!(
            plan.after_load(&configured, floor() + fixed + group - 1)
                .is_err()
        );
        let mut insufficient_host = configured;
        insufficient_host.kv_offload_host_bytes = Some(1);
        let plan =
            StartupPlan::new_device_first(&insufficient_host, false, false, modes(false)).unwrap();
        assert!(
            plan.after_load(&insufficient_host, floor() + fixed + 2 * group)
                .is_err()
        );
    }

    #[test]
    fn device_first_flag_is_default_off_and_strict() {
        use std::ffi::OsStr;
        assert!(!device_first_wanted(None).unwrap());
        assert!(!device_first_wanted(Some(OsStr::new("0"))).unwrap());
        assert!(device_first_wanted(Some(OsStr::new("1"))).unwrap());
        for value in ["", "true", "yes", "2", " 1"] {
            assert!(device_first_wanted(Some(OsStr::new(value))).is_err());
        }
    }

    #[test]
    fn device_first_resident_admission_retains_the_complete_headroom() {
        assert!(require_device_first_room(floor() + 256, 256).is_ok());
        assert!(require_device_first_room(floor() + 255, 256).is_err());
        assert!(require_device_first_room(usize::MAX, u64::MAX).is_err());
    }

    #[test]
    fn device_first_retains_the_capacity_mode_refusals() {
        let base = settings(
            r#"{"kv_dtype":"q8","context_limit":320,"kv_offload_host_bytes":1,"capture":false}"#,
        );
        assert!(StartupPlan::new_device_first(&base, false, false, modes(true)).is_err());
        let mut bad = base.clone();
        bad.capture = true;
        assert!(StartupPlan::new_device_first(&bad, false, false, modes(false)).is_err());
        let mut bad = base.clone();
        bad.prefix_reuse = true;
        assert!(StartupPlan::new_device_first(&bad, false, false, modes(false)).is_err());
        let mut bad = base.clone();
        bad.kv_offload_host_bytes = Some(0);
        assert!(StartupPlan::new_device_first(&bad, false, false, modes(false)).is_err());
        let mut bad = base;
        bad.kv = KvDtype::F32;
        assert!(StartupPlan::new_device_first(&bad, false, false, modes(false)).is_err());
    }

    #[test]
    fn unsupported_paged_starts_fail_without_a_device_or_checkpoint() {
        let settings = settings(
            r#"{"kv_dtype":"q8","context_limit":320,"kv_offload_host_bytes":8388608,"capture":false}"#,
        );
        assert!(StartupPlan::new(&settings, false, false, modes(true)).is_err());
        let mut bad = settings.clone();
        bad.capture = true;
        assert!(StartupPlan::new(&bad, false, false, modes(false)).is_err());
        let mut bad = settings.clone();
        bad.prefix_reuse = true;
        assert!(StartupPlan::new(&bad, false, false, modes(false)).is_err());
        let mut bad = settings;
        bad.kv_offload_host_bytes = Some(1);
        assert!(StartupPlan::new(&bad, false, false, modes(false)).is_err());
    }
}

#[cfg(test)]
mod fused_inproj_tests {
    use super::check_fused_inproj;

    #[test]
    fn multi_device_serving_refuses_the_fused_input_projection() {
        check_fused_inproj(1, true).expect("one card keeps the fusion");
        check_fused_inproj(1, false).expect("one card without the fusion");
        check_fused_inproj(2, false).expect("multi-card without the fusion");
        let error = check_fused_inproj(2, true).expect_err("multi-card plus the fusion");
        assert!(
            format!("{error:?}").contains("GDN_FUSE_INPROJ"),
            "{error:?}"
        );
    }
}

#[cfg(test)]
mod check_choice_tests {
    use super::*;
    use crate::family::qwen::qwen36::settings::{Backend, Q36Env, Q36Options};

    /// The figures a 24 GiB card with the Q4_K_M checkpoint reads at start.
    const FREE: u64 = 24_188_420_096;
    const WEIGHTS: u64 = 20_408_576_512;
    const NSM: usize = 82;

    #[test]
    fn check_chooses_the_cache_form_and_context_the_start_chooses() {
        let settings = Q36Settings::new(
            Path::new("/m"),
            Path::new("/t"),
            Some(&Q36Options::default()),
            &Q36Env::default(),
            Backend::Cuda,
        )
        .expect("the CUDA settings");
        assert!(
            settings.kv_auto && settings.context_auto,
            "a config that names neither leaves both to the card"
        );
        let plan = startup_plan_of(&settings, false, false).expect("startup plan");
        let reading = DeviceReading {
            free: FREE,
            nsm: NSM,
        };
        // A checkpoint no receipt names, with no authoritative device facts, is planned
        // conservatively: the compact form is not eligible.
        let conservative = card_choice(reading, &settings, &plan, WEIGHTS, None, None)
            .expect("the card choice")
            .expect("a fit");
        assert_eq!(
            (conservative.variant.kv, conservative.variant.context_limit),
            (KvDtype::F32, 101_376),
            "an unqualified checkpoint is planned in F32"
        );
        // The receipted checkpoint on a device of the receipted class is eligible.
        let identity = crate::family::kv_format::policy::CheckpointIdentity {
            architecture: "qwen35moe".to_owned(),
            weight_file_type: 15,
        };
        let device = crate::family::kv_format::policy::ampere_device_ref();
        let served = card_choice(
            reading,
            &settings,
            &plan,
            WEIGHTS,
            Some(identity.clone()),
            Some(&device),
        )
        .expect("the card choice")
        .expect("a fit");
        let checked = planned_fit_from(
            reading,
            &settings,
            &plan,
            WEIGHTS,
            Some(identity),
            Some(&device),
        )
        .expect("the check's choice")
        .expect("a fit");
        assert_eq!(checked, (served.variant.kv, served.variant.context_limit));
        assert_eq!(checked, (KvDtype::Q8, 242_688));
    }

    #[test]
    fn fp16_auto_context_keeps_room_for_chunk_prefill() {
        let mut settings = Q36Settings::new(
            Path::new("/m"),
            Path::new("/t"),
            Some(&Q36Options::default()),
            &Q36Env::default(),
            Backend::Cuda,
        )
        .expect("the CUDA settings");
        settings.kv = KvDtype::F32;
        settings.kv_auto = false;
        // Prefix reuse pins a device tip at start, the admission's most expensive prefix mode:
        // a fit that holds it also holds the cheaper prefix modes the flag really serves.
        settings.prefix_reuse = true;
        let plan = startup_plan_of(&settings, false, false).expect("startup plan");
        assert!(matches!(plan.modes.prefix, PrefixMemory::DeviceTip));
        let free = 24_085_921_792;
        let choice = card_choice(
            DeviceReading { free, nsm: NSM },
            &settings,
            &plan,
            WEIGHTS,
            None,
            None,
        )
        .expect("the card choice")
        .expect("a context with a chunk arena fits");
        assert_eq!(choice.variant.kv, KvDtype::F32);
        let context = choice.variant.context_limit;
        assert!(context < 119_808, "the old fit left no arena");
        let admits = prefill_admits_of(NSM, &settings, &plan, (free, WEIGHTS)).expect("the gate");
        assert!(admits(KvDtype::F32, context).expect("check the fit"));
    }

    #[test]
    fn shared_step_defaults_on_for_eligible_configs_and_honors_override() {
        assert_eq!(route::wanted(&BACKENDS, None).expect("unset"), None);
        assert_eq!(
            route::wanted(&BACKENDS, Some("0")).expect("zero"),
            Some(false)
        );
        assert_eq!(
            route::wanted(&BACKENDS, Some("1")).expect("one"),
            Some(true)
        );
        let err = route::wanted(&BACKENDS, Some("yes")).expect_err("invalid spelling");
        assert!(format!("{err:?}").contains(SHARED_STEP_VAR), "{err:?}");

        let base = Q36Settings::new(
            Path::new("/m"),
            Path::new("/t"),
            Some(&Q36Options::default()),
            &Q36Env::default(),
            Backend::Cuda,
        )
        .expect("the CUDA settings");
        assert!(
            shared_step_supports(&base),
            "default CUDA settings eligible"
        );
        assert!(shared_step_selected(None, &base).expect("default on"));
        assert!(!shared_step_selected(Some("0"), &base).expect("opt out"));
        assert!(shared_step_selected(Some("1"), &base).expect("force on"));

        let mut multi_gpu = base.clone();
        multi_gpu.cuda_devices = vec![0, 1];
        assert!(!shared_step_supports(&multi_gpu));
        assert!(!shared_step_selected(None, &multi_gpu).expect("fallback"));
        assert!(!shared_step_selected(Some("0"), &multi_gpu).expect("explicit specialist"));
        let err = shared_step_selected(Some("1"), &multi_gpu)
            .expect_err("explicit shared_step=1 refuses unsupported multi-GPU");
        let msg = format!("{err:?}");
        assert!(msg.contains("multi-GPU"), "{msg}");
        assert!(msg.contains(SHARED_STEP_VAR), "{msg}");

        let mut host_offload = base.clone();
        host_offload.kv_offload_host_bytes = Some(1 << 30);
        assert!(!shared_step_supports(&host_offload));
        assert!(shared_step_selected(Some("1"), &host_offload).is_err());

        let mut explicit_f32 = base.clone();
        explicit_f32.kv_auto = false;
        explicit_f32.kv = KvDtype::F32;
        assert!(!shared_step_supports(&explicit_f32));
        let err = shared_step_selected(Some("1"), &explicit_f32)
            .expect_err("explicit non-Q8 kv_dtype refused");
        assert!(format!("{err:?}").contains("explicit non-Q8 kv_dtype"));

        let mut explicit_q8 = base.clone();
        explicit_q8.kv_auto = false;
        explicit_q8.kv = KvDtype::Q8;
        assert!(shared_step_supports(&explicit_q8));
        assert!(shared_step_selected(Some("1"), &explicit_q8).expect("explicit Q8 allowed"));

        let mut multi_seq = base.clone();
        multi_seq.max_seqs_set = true;
        multi_seq.max_seqs = 4;
        assert!(shared_step_supports(&multi_seq));
        assert!(shared_step_selected(Some("1"), &multi_seq).expect("pooled multi-seq allowed"));

        let mut pinned_sha = base.clone();
        pinned_sha.gguf_sha256 = Some("0".repeat(64));
        assert!(!shared_step_supports(&pinned_sha));
        assert!(shared_step_selected(Some("1"), &pinned_sha).is_err());

        assert!(
            !shared_step_selected_with_env(None, true, false, &disk_off(), &base)
                .expect("verify fallback")
        );
        let err = shared_step_selected_with_env(Some("1"), true, false, &disk_off(), &base)
            .expect_err("verify_sha256 refused when forced");
        assert!(format!("{err:?}").contains("GGUF SHA-256 verification"));

        assert!(
            !shared_step_selected_with_env(None, false, true, &disk_off(), &base)
                .expect("device_first fallback")
        );
        let err = shared_step_selected_with_env(Some("1"), false, true, &disk_off(), &base)
            .expect_err("device_first refused when forced");
        assert!(format!("{err:?}").contains("device-first paged KV"));
    }
}

/// Routing on the effective disk persistence (config, then environment, then build default),
/// never on the bare presence of a `kv_cache` key.
#[cfg(test)]
mod disk_routing_tests {
    use super::*;
    use crate::family::kv_disk::{KV_CACHE_DEFAULT_ON, KvEnv};
    use crate::family::qwen::qwen36::settings::{
        Backend, Q36Env, Q36Options, plain_prefix_limits_of, prefix_store_limits_of,
    };
    use crate::family::session::StoreLimits;
    use crate::family::step::route::Route;

    /// A reuse-on CUDA start from one `qwen36` object, as the factory builds it.
    fn reuse_on(body: &str) -> Q36Settings {
        let options: Q36Options = serde_json::from_str(body).expect("a valid qwen36 object");
        let mut settings = Q36Settings::new(
            Path::new("/m"),
            Path::new("/t"),
            Some(&options),
            &Q36Env::default(),
            Backend::Cuda,
        )
        .expect("the CUDA settings");
        settings.prefix_reuse = true;
        settings
    }

    fn env(switch: Option<&str>, dir: Option<&str>) -> KvEnv {
        KvEnv {
            dir: dir.map(str::to_owned),
            quota: None,
            host_bytes: None,
            switch: switch.map(str::to_owned),
            xdg_cache_home: None,
            home: Some("/home/test".into()),
            family_dir: KV_FAMILY,
        }
    }

    /// Plenty of free space, so the default quota never turns the tier off.
    fn roomy(_: &Path) -> Option<u64> {
        Some(1 << 40)
    }

    /// The prefix memory of `settings` with no `Q36_CUDA_*` prefix switches set.
    fn prefix_of(settings: &Q36Settings) -> PrefixMemory {
        PrefixMemory::from_flags(settings.prefix_reuse, None, None, settings.tiered.is_none())
    }

    /// The plan [`disk_plan`] resolves for `settings` and its prefix memory `prefix`, under `env`,
    /// the build default `default_on` and the free-space probe `free` in place of the process's.
    fn disk_plan_of(
        settings: &Q36Settings,
        prefix: PrefixMemory,
        env: &KvEnv,
        default_on: bool,
        free: impl Fn(&Path) -> Option<u64>,
    ) -> Result<crate::family::kv_disk::Plan, EngError> {
        crate::family::kv_disk::start_plan_with(
            settings.kv_cache.as_ref(),
            disk_blocker(settings, prefix),
            env,
            default_on,
            free,
        )
    }

    /// The [`DiskPersistence`] of the plan [`disk_plan_of`] resolves.
    fn disk_persistence_of(
        settings: &Q36Settings,
        prefix: PrefixMemory,
        env: &KvEnv,
        default_on: bool,
        free: impl Fn(&Path) -> Option<u64>,
    ) -> Result<DiskPersistence, EngError> {
        Ok(DiskPersistence::of(&disk_plan_of(
            settings, prefix, env, default_on, free,
        )?))
    }

    fn disk(settings: &Q36Settings, env: &KvEnv, default_on: bool) -> DiskPersistence {
        disk_persistence_of(settings, prefix_of(settings), env, default_on, roomy)
            .expect("a valid plan")
    }

    fn route(settings: &Q36Settings, disk: &DiskPersistence) -> Route {
        shared_step_route(None, false, false, disk, settings).expect("a route")
    }

    #[test]
    fn disk_on_by_default_takes_the_pooled_shared_step_and_its_disk_tier() {
        let settings = reuse_on("{}");
        // The build default itself: a default start keeps its disk tier.
        let disk = disk(&settings, &env(None, None), KV_CACHE_DEFAULT_ON);
        assert_eq!(disk, DiskPersistence::On("default"));
        assert!(shared_step_pools(&settings, false), "a default start pools");
        let got = route(&settings, &disk);
        assert!(got.shared, "{got:?}");
        assert_eq!(got.reason, "default for this configuration");
        let line = got.line(&disk);
        assert!(line.contains("shared LoopStep"), "{line}");
        assert!(
            line.contains("kv disk persistence on (from default)"),
            "{line}"
        );
    }

    #[test]
    fn disk_enabled_in_config_takes_the_shared_step() {
        let settings = reuse_on(r#"{"kv_cache":{"enabled":true}}"#);
        let disk = disk(&settings, &env(None, None), false);
        assert_eq!(disk, DiskPersistence::On("config"));
        let got = route(&settings, &disk);
        assert!(got.shared, "{got:?}");
        assert!(
            got.line(&disk)
                .contains("kv disk persistence on (from config)")
        );
    }

    #[test]
    fn disk_enabled_through_the_environment_takes_the_shared_step() {
        let settings = reuse_on("{}");
        for env in [env(Some("1"), None), env(None, Some("/var/cache/fifi"))] {
            let disk = disk(&settings, &env, false);
            assert_eq!(disk, DiskPersistence::On("environment"), "{env:?}");
            let got = route(&settings, &disk);
            assert!(got.shared, "{got:?}");
        }
    }

    #[test]
    fn a_disk_on_start_the_shared_step_keeps_no_tier_for_stays_on_the_specialist() {
        // One session takes the single-session card step, which keeps no disk tier: the start
        // goes to the specialist, which persists its prefixes, and the line says why.
        let mut single = reuse_on("{}");
        single.max_seqs_set = true;
        single.max_seqs = 1;
        let on = DiskPersistence::On("default");
        let got = route(&single, &on);
        assert!(!got.shared, "{got:?}");
        assert_eq!(
            got.reason,
            "shared LoopStep does not support: on-disk prefix cache with a single session"
        );
        // With the disk off the same start keeps the shared step.
        let off = DiskPersistence::Off("FIFI_KV_CACHE is off".into());
        assert!(route(&single, &off).shared);
    }

    #[test]
    fn disk_explicitly_disabled_keeps_the_shared_default() {
        let config_off = reuse_on(r#"{"kv_cache":{"enabled":false}}"#);
        let disk_config = disk(&config_off, &env(None, None), true);
        assert!(
            matches!(disk_config, DiskPersistence::Off(_)),
            "{disk_config:?}"
        );
        let got = route(&config_off, &disk_config);
        assert!(got.shared, "{got:?}");
        assert!(got.line(&disk_config).contains("shared LoopStep"));
        assert!(got.line(&disk_config).contains("kv disk persistence off"));

        let plain = reuse_on("{}");
        let disk_env = disk(&plain, &env(Some("0"), None), true);
        assert!(matches!(disk_env, DiskPersistence::Off(_)), "{disk_env:?}");
        assert!(route(&plain, &disk_env).shared);
    }

    #[test]
    fn prefix_reuse_off_with_disk_off_takes_the_shared_path_without_reuse() {
        let mut settings = reuse_on(r#"{"kv_cache":{"enabled":false}}"#);
        settings.prefix_reuse = false;
        let got = disk(&settings, &env(None, None), true);
        assert!(matches!(got, DiskPersistence::Off(_)));
        assert!(route(&settings, &got).shared);
        assert_eq!(plain_prefix_limits_of(false, None), None);
        assert_eq!(plain_prefix_limits_of(false, Some(9)), None);
        assert_eq!(prefix_store_limits_of(false, None), StoreLimits::default());
        // A start that keeps no prefixes has nothing to persist, whatever the default says.
        let default_disk = disk(&settings, &env(Some("1"), None), true);
        assert_eq!(
            default_disk,
            DiskPersistence::Off("prefix reuse is off".into())
        );
    }

    #[test]
    fn custom_entry_limit_with_disk_off_is_honored_on_both_shared_paths() {
        let settings = reuse_on(r#"{"prefix_store_entries":9,"kv_cache":{"enabled":false}}"#);
        let disk = disk(&settings, &env(None, None), true);
        assert!(route(&settings, &disk).shared);
        let plain = plain_prefix_limits_of(settings.prefix_reuse, settings.prefix_store_entries);
        assert_eq!(
            plain,
            Some(StoreLimits {
                roots: crate::family::executor::KEPT_LIMITS.roots,
                entries: 9
            })
        );
        let pooled = prefix_store_limits_of(settings.prefix_reuse, settings.prefix_store_entries);
        assert_eq!(pooled.entries, 9);
        assert_eq!(
            plain_prefix_limits_of(true, None),
            Some(crate::family::executor::KEPT_LIMITS)
        );
    }

    #[test]
    fn config_and_environment_conflicts_follow_the_plan_precedence() {
        let config_off = reuse_on(r#"{"kv_cache":{"enabled":false}}"#);
        let config_on = reuse_on(r#"{"kv_cache":{"enabled":true}}"#);
        // The environment switch wins over the config in both directions.
        assert_eq!(
            disk(&config_off, &env(Some("1"), None), false),
            DiskPersistence::On("environment")
        );
        assert!(matches!(
            disk(&config_on, &env(Some("0"), None), true),
            DiskPersistence::Off(_)
        ));
        // A directory named in the environment alone does not undo an explicit config off.
        assert!(matches!(
            disk(&config_off, &env(None, Some("/var/cache/fifi")), true),
            DiskPersistence::Off(_)
        ));
        assert_eq!(
            disk(&config_on, &env(None, Some("/var/cache/fifi")), false),
            DiskPersistence::On("environment")
        );
        // The build default applies only when neither the config nor the environment says.
        assert!(matches!(
            disk(&reuse_on("{}"), &env(None, None), false),
            DiskPersistence::Off(_)
        ));
        // A malformed switch stops the start instead of picking a backend.
        let err = disk_persistence_of(
            &config_on,
            prefix_of(&config_on),
            &env(Some("yes"), None),
            true,
            roomy,
        )
        .expect_err("a malformed switch is refused");
        assert!(format!("{err:?}").contains("FIFI_KV_CACHE"), "{err:?}");
    }

    #[test]
    fn starts_that_keep_no_pinned_prefixes_have_no_disk_persistence() {
        let settings = reuse_on("{}");
        let pinned_off =
            PrefixMemory::from_flags(true, Some(std::ffi::OsStr::new("0")), None, true);
        let got = disk_persistence_of(&settings, pinned_off, &env(None, None), true, roomy)
            .expect("a valid plan");
        assert_eq!(
            got,
            DiskPersistence::Off("the pinned prefix pool is off".into())
        );
        assert!(route(&settings, &got).shared);

        let mut host_paged = reuse_on("{}");
        host_paged.kv_offload_host_bytes = Some(1 << 30);
        let got = disk(&host_paged, &env(Some("1"), None), true);
        assert_eq!(
            got,
            DiskPersistence::Off("host-paged KV keeps no prefix entries".into())
        );
        // Host-paged KV is specialist-only on its own; the line says the disk tier is off.
        let routed = route(&host_paged, &got);
        assert!(!routed.shared);
        assert!(routed.line(&got).contains("kv disk persistence off"));

        // A tiered start keeps no pinned prefixes by default, and even with the pool forced on
        // it spills nothing.
        let tiered = reuse_on(r#"{"capture":false,"tiered":{"slots":40}}"#);
        let got = disk(&tiered, &env(Some("1"), None), true);
        assert!(matches!(got, DiskPersistence::Off(_)), "{got:?}");
        let pinned_on =
            PrefixMemory::from_flags(true, Some(std::ffi::OsStr::new("1")), None, false);
        assert!(pinned_on == PrefixMemory::Pinned);
        let got = disk_persistence_of(&tiered, pinned_on, &env(Some("1"), None), true, roomy)
            .expect("a valid plan");
        assert_eq!(
            got,
            DiskPersistence::Off(kv_disk_blocker(&tiered).expect("a tiered blocker").into())
        );

        let mut multi = reuse_on("{}");
        multi.cuda_devices = vec![0, 1];
        let got = disk(&multi, &env(Some("1"), None), true);
        assert_eq!(
            got,
            DiskPersistence::Off("a multi-GPU start opens no disk tier".into())
        );
        let routed = route(&multi, &got);
        assert!(!routed.shared);
        assert!(
            !routed.reason.contains("on-disk prefix cache"),
            "{routed:?}"
        );
        assert!(routed.line(&got).contains("kv disk persistence off"));
    }

    #[test]
    fn dflash2_and_a_single_session_never_pool() {
        use crate::family::step::loop_step::serve::pools_sessions;
        assert!(
            !pools_sessions(Some(8), true),
            "DFlash2 runs the single-session executor"
        );
        assert!(!pools_sessions(Some(1), false));
        assert!(!pools_sessions(None, false));
    }

    #[test]
    fn forced_shared_step_takes_its_disk_tier_on_the_pooled_path_only() {
        let settings = reuse_on("{}");
        let on = DiskPersistence::On("default");
        // A default start pools its sessions: the forced shared step serves it with its tier.
        let forced = shared_step_route(Some("1"), false, false, &on, &settings)
            .expect("the pooled shared step keeps prefixes on disk");
        assert!(forced.shared, "{forced:?}");
        assert_eq!(forced.reason, "FIFI_Q36_SHARED_STEP=1");
        assert!(
            forced
                .line(&on)
                .contains("kv disk persistence on (from default)"),
            "{forced:?}"
        );
        // Unset, the same start takes the shared step too.
        assert!(route(&settings, &on).shared);
        // One session takes the single-session card step, which keeps no disk tier.
        let mut single = reuse_on("{}");
        single.max_seqs_set = true;
        single.max_seqs = 1;
        let err = shared_step_route(Some("1"), false, false, &on, &single)
            .expect_err("the single-session shared step cannot persist prefixes to disk");
        let msg = format!("{err:?}");
        assert!(
            msg.contains("on-disk prefix cache with a single session"),
            "{msg}"
        );
        assert!(msg.contains("FIFI_KV_CACHE=0"), "{msg}");
        let off = DiskPersistence::Off("FIFI_KV_CACHE is off".into());
        assert!(
            shared_step_route(Some("1"), false, false, &off, &single)
                .expect("forced shared with disk off")
                .shared
        );
        let opted_out = shared_step_route(Some("0"), false, false, &off, &settings)
            .expect("explicit specialist");
        assert!(!opted_out.shared);
        assert!(opted_out.line(&off).contains("FIFI_Q36_SHARED_STEP=0"));
    }

    #[test]
    fn the_disk_plan_of_a_start_names_its_directory_and_what_asked_for_it() {
        use crate::family::kv_disk::Plan;
        let settings = reuse_on("{}");
        let planned = disk_plan_of(
            &settings,
            prefix_of(&settings),
            &env(None, Some("/var/cache/fifi")),
            false,
            roomy,
        )
        .expect("a valid plan");
        let Plan::On { resolved, origin } = planned else {
            panic!("the environment directory turns the tier on: {planned:?}");
        };
        assert_eq!(origin, "environment");
        assert!(resolved.dir.starts_with("/var/cache/fifi"), "{resolved:?}");
        let off = disk_plan_of(
            &reuse_on(r#"{"kv_cache":{"enabled":false}}"#),
            prefix_of(&settings),
            &env(None, None),
            true,
            roomy,
        )
        .expect("a valid plan");
        assert!(matches!(off, Plan::Off(_)), "{off:?}");
    }
}
