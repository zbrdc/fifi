//! Worker adapter. Shared DecodeSession owns EOS, sampling, cancellation and token publication.

use super::{
    factory::{PrefillPairPolicy, context_limit, prefill_pair_policy},
    mlx_forward::{PairPlan, PairStaging},
    mlx_model::{Model, expert_staging_bytes},
    mlx_state::{PrefixSnapshot, State},
};
use crate::{
    EngError,
    family::{
        executor::{ExecutorOps, GenerationState, PrefillPairOutcome, impl_serial_score},
        kv_disk::{AsyncDiskOwner, DiskOwner, HostStoreDisk, PumpPhase, SharedDiskBudget},
        mlx_budget::{self, DeviceBudget, RetentionAdmission},
        mlx_report::{MlxExecutionPlan, MlxPrefillMemory},
        sampler::Sampler,
        session::{
            DecodeSession, Limits, PrefixStore, SaveKind, StoreLimits, TokenStepper, check_prompt,
            sample_logits,
        },
    },
    sched::job::{PrefixHit, PrefixReport, PrefixTier},
    tokenizer::DecodeBatch,
};
use std::{
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
};

type Result<T> = std::result::Result<T, EngError>;

/// The store shape this executor pins: zero roots, one tip entry (the worker
/// plans exactly one tip save per job). A named constant so the store-shape
/// test pins what the EXECUTOR builds, not the default.
pub(super) const PREFIX_STORE_LIMITS: StoreLimits = StoreLimits {
    roots: 0,
    entries: 1,
};

pub(super) struct FlintExecutor {
    // Declared first so the STORE and DISK queue drop before the model and its kernels
    // (the Flash/Q36 field order).
    pub(super) prefix: PrefixStore<PrefixSnapshot, FlintPath>,
    pub(super) disk: Option<HostStoreDisk>,
    pub(super) disk_frame_rows: Option<usize>,
    pub(super) resource_ledger: Arc<crate::family::mem::resource_ledger::ResourceLedger>,
    prefix_tier: PrefixTier,
    pub(super) model: Model,
    pub(super) prefill_piece: usize,
    mlx_plan: MlxExecutionPlan,
    request_sized_kv: bool,
    request_prefill: bool,
    /// Whether the startup route is the float-flash prefill kernel, so a request-sized piece is
    /// priced by the route it will run.
    flash_prefill: bool,
    prefill_pair: PrefillPairPolicy,
    cancel_prefill_pair: bool,
    eos: Vec<u32>,
    pub(super) vocab: usize,
    pub(super) root: PathBuf,
    /// The pinned chat-template digest threaded from the factory: the
    /// park-identity `template` field.
    pub(super) template_sha: [u8; 32],
    /// The restore fact of the CURRENT job for `prefix_report` (cleared on
    /// reset so a job without a restore never reports the job before it).
    prefix_hit: PrefixHit,
    /// The last restore's uncached-shared observation: set by
    /// `restore_prefix`, cleared with `prefix_hit` in `reset`.
    prefix_uncached_shared: u32,
    /// Lifetime count of saves refused by the retention budget. The count rides `save_refusals` in
    /// the report.
    prefix_budget_refusals: u64,
    /// The retention cap this executor admits saves against: the explicit env value, or the derived
    /// one. Always finite - `open` refuses to start with neither value established.
    pub(super) prefix_retention_cap: u64,
    /// Capability-admitted context limit for this executor instance.
    pub(super) context_limit: u32,
    pub(super) max_seqs: usize,
    /// Lazily resolved pack fingerprint hex for `numerical_terms`. Remains empty on default startup.
    weights_sha: std::sync::OnceLock<Option<String>>,
}

pub(super) struct FlintSession {
    state: State,
    core: DecodeSession,
    request_prefill_piece: Option<NonZeroUsize>,
    prefill_pair: bool,
}

impl FlintSession {
    fn empty() -> Self {
        Self {
            state: State::new(),
            core: DecodeSession::default(),
            request_prefill_piece: None,
            prefill_pair: false,
        }
    }

    /// The boundary token a fed prompt left pending. Visible to the prefix
    /// tests because `core` is private to this module.
    #[cfg(test)]
    pub(super) fn pending_token(&self) -> Option<u32> {
        self.core.pending()
    }

    /// Takes a plane snapshot WITHOUT the prefix store. The save-then-continue variant gate drops
    /// it immediately, isolating the refcount effect of a stored snapshot from the capture itself.
    #[cfg(test)]
    pub(super) fn snapshot_prefix_now(&self) -> super::mlx_state::PrefixSnapshot {
        self.state.snapshot_prefix()
    }

    /// Current cached KV position of this session (test-only inspection for SWA wrap checks).
    #[cfg(test)]
    pub(super) fn pos(&self) -> u32 {
        self.state.pos
    }

    /// Constructs a fresh empty session for multi-session test harnesses without exposing fields.
    #[cfg(test)]
    pub(super) fn new_for_test() -> Self {
        Self::empty()
    }
}

pub(super) struct Step<'a> {
    model: &'a mut Model,
    state: &'a mut State,
}

impl<'a> Step<'a> {
    fn new(model: &'a mut Model, state: &'a mut State) -> Self {
        Self { model, state }
    }
}

impl TokenStepper for Step<'_> {
    const OPERATION: &'static str = "flint";

    fn feed(&mut self, token: u32) -> Result<()> {
        self.model.step(self.state, token, false).map(|_| ())
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<()> {
        self.model
            .prefill_rows(self.state, tokens, false)
            .map(|_| ())
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>> {
        self.model
            .step(self.state, token, true)?
            .ok_or_else(|| EngError::Backend {
                operation: Self::OPERATION,
                message: "the logits step returned no logits".into(),
            })
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32> {
        let head_vocab = super::mlx_route::VOCAB as usize;
        if sampler.can_take_device_greedy_vocab(sampler_vocab, head_vocab) {
            let visible = u32::try_from(sampler_vocab)
                .map_err(|_| EngError::BadRequest("Flint sampler vocabulary exceeds u32".into()))?;
            let id = self.model.step_greedy(self.state, token, visible)?;
            sampler.accept_device_greedy(id)?;
            return Ok(id);
        }
        let logits = self.logits(token)?;
        sample_logits(Self::OPERATION, &logits, sampler, sampler_vocab)
    }

    fn fed(&self) -> usize {
        self.state.pos as usize
    }

    fn reset(&mut self) -> Result<()> {
        self.state.reset();
        Ok(())
    }
}

impl FlintExecutor {
    fn limits(eos: &[u32], sampler_vocab: usize, limit: u32) -> Limits<'_> {
        Limits {
            eos,
            sampler_vocab,
            context_limit: limit as usize,
        }
    }

    pub(super) fn prefix_path(&self) -> FlintPath {
        FlintPath::of(
            &self.root,
            self.prefill_piece,
            self.context_limit,
            self.max_seqs > 1,
        )
    }

    /// Tests only: a stepper over this executor's model and one session's
    /// state, for identity gates that must feed rows and read logits back.
    #[cfg(test)]
    pub(super) fn stepper<'a>(&'a mut self, st: &'a mut FlintSession) -> Step<'a> {
        Step::new(&mut self.model, &mut st.state)
    }

    #[cfg(test)]
    pub(super) fn step_solo_logits(
        &mut self,
        st: &mut FlintSession,
        token: u32,
    ) -> Result<Vec<f32>> {
        self.model
            .step(&mut st.state, token, true)?
            .ok_or_else(|| EngError::Backend {
                operation: "flint diag",
                message: "solo step returned no logits".into(),
            })
    }

    #[cfg(test)]
    pub(super) fn step_batch_logits(
        &mut self,
        sessions: &mut [&mut FlintSession],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let mut states: Vec<_> = sessions.iter_mut().map(|s| &mut s.state).collect();
        self.model.decode_rows(&mut states, tokens)
    }

    pub(super) fn open(
        root: &Path,
        eos: Vec<u32>,
        vocab: usize,
        template_sha: [u8; 32],
        req: usize,
    ) -> Result<(Self, FlintSession)> {
        if vocab == 0
            || vocab > 150_144
            || eos.is_empty()
            || eos.iter().any(|&id| id as usize >= vocab)
        {
            return Err(EngError::Checkpoint(
                "Flint tokenizer vocabulary or EOS set is invalid".into(),
            ));
        }
        // Retention cap: computed ONLY when the reuse opt-in is armed - a
        // default-OFF engine must load unchanged (no sysctl probe, no env
        // validation, no new failure modes) - and before the model load so
        // a cap failure costs nothing. Opt-in OFF admits a cap of 0: every
        // save refused. The probes are CLOSURES so the opt-in gate is not
        // merely branched around but never executed when OFF.
        let retention_cap = crate::family::mlx_budget::retention_cap_for(
            "FIFI_FLINT_PREFIX_BUDGET_BYTES",
            super::prefix_reuse_opt_in(),
            std::env::var_os("FIFI_FLINT_PREFIX_BUDGET_BYTES").as_deref(),
            crate::family::mem::mac_memory,
            || crate::family::mem::safetensors_weights_charge(root),
        )
        .map_err(EngError::Checkpoint)?;
        if retention_cap > 0 {
            eprintln!("flint prefix retention cap {retention_cap} bytes");
        }
        let disk_backed = req == 1
            && super::prefix_reuse_opt_in()
            && crate::family::step::state_disk::mlx_canonical_snapshot_flagged()
            && crate::family::kv_disk::plan_explicit_origin(None, "flint")?.is_some();
        let (admitted_limit, reserve) = crate::family::mlx_budget::admit_unified_for_session(
            "Flint MLX",
            "FIFI_FLINT_MLX_CONTEXT_LIMIT",
            std::env::var_os("FIFI_FLINT_MLX_CONTEXT_LIMIT").as_deref(),
            32768,
            (super::mlx_state::WINDOW, super::mlx_state::CONTEXT_CEILING),
            root,
            crate::family::mem::DEVICE.flint_headroom,
            |ctx| Ok(device_session_charges(ctx, retention_cap, disk_backed)?.to_vec()),
        )?;
        super::factory::set_admitted_context_limit(admitted_limit);
        let mut model = Model::open_for_budget(root, reserve.as_ref().map(|(_, _, bytes)| *bytes))?;
        let max_rows = super::factory::prefill_chunk_rows(super::factory::os_setting(
            std::env::var_os("FIFI_FLINT_MLX_BATCH_PREFILL").as_deref(),
        ));
        let (prefill_piece, memory, flash_prefill, max_seqs) = match reserve {
            Some((d, c, _)) => device_prefill_piece(d, &model, max_rows, admitted_limit, &c, req)
                .map(|(p, m, f, n)| (p, Some(m), f, n))?,
            None => (max_rows, None, false, req.max(1)),
        };
        let row_inv = max_seqs > 1;
        model.kernels.set_row_invariant_products(row_inv)?;
        eprintln!("flint: MLX max_seqs={max_seqs} (requested {req}, row_invariant={row_inv})");
        let request_sized_kv = memory.is_some()
            && super::factory::request_sized_kv_enabled(
                std::env::var_os("FIFI_FLINT_MLX_REQUEST_KV").as_deref(),
            );
        let request_prefill = memory.is_some()
            && super::factory::request_prefill_enabled(
                std::env::var_os("FIFI_FLINT_MLX_REQUEST_PREFILL").as_deref(),
            );
        let prefill_pair = if request_prefill
            && model.streamed_expert_bytes != 0
            && super::mlx_model::expert_pipeline_flagged(model.staging)
        {
            prefill_pair_policy(std::env::var_os("FIFI_FLINT_MLX_PREFILL_PAIR").as_deref())
        } else {
            PrefillPairPolicy::Off
        };
        let mlx_plan = mlx_budget::build_resident_execution_plan(
            model.streamed_expert_bytes,
            max_rows,
            prefill_piece,
            memory,
        );
        let streaming = model.streamed_expert_bytes != 0;
        let resource_ledger =
            crate::family::mem::resource_ledger::ResourceLedger::from_current_mac_split(
                model.source.mlx_weight_bytes(streaming),
                model.source.mlx_weight_bytes(false),
                model.cached_expert_bytes,
                streaming,
            )?;
        let mut executor = Self {
            model,
            prefill_piece,
            mlx_plan,
            request_sized_kv,
            request_prefill,
            flash_prefill,
            prefill_pair,
            cancel_prefill_pair: std::env::var_os("FIFI_FLINT_MLX_CANCEL_PREFILL_PAIR")
                .is_some_and(|value| value == "1"),
            eos,
            vocab,
            root: root.to_path_buf(),
            template_sha,
            // The store: one tip entry, no roots.
            prefix: PrefixStore::with_limits(PREFIX_STORE_LIMITS),
            disk: None,
            disk_frame_rows: None,
            resource_ledger,
            prefix_tier: PrefixTier::default(),
            prefix_hit: PrefixHit::Miss,
            prefix_uncached_shared: 0,
            prefix_budget_refusals: 0,
            prefix_retention_cap: retention_cap,
            context_limit: admitted_limit,
            max_seqs,
            weights_sha: std::sync::OnceLock::new(),
        };
        executor.enable_canonical_disk_tier()?;
        Ok((executor, FlintSession::empty()))
    }
}

/// Ladder prefill widths for the device-budget path: the SHARED prefill::mlx::PREFILL_CANDIDATES
/// ladder (2048 down to 1) capped by the switch ceiling. Qwen3.6 and Flash-Next size their rows
/// from the same list, so the next rung change reaches all three with one edit. The [T, H] batch
/// forward serves ANY width (its only bound is that a chunk plus its position fits the context).
/// The FlintPath fingerprint records the value the planner picks. The 512/1024 list the env switch
/// recognizes is the QUALIFIED set for hand-rolled values, not a kernel constraint. The switch's
/// fail-safe (unrecognized -> 512) does not apply to planner results.
///
/// Flash prefill pricing, measured on one M3 Ultra host with 128 GB (medians of three fresh boots
/// per width, 2026-11-19). At a 3,601-token prompt the allocator peak over the resident base
/// grows a ~182 MB base plus ~260-264 KB per row. The growth is linear from 1 to 1,024 rows. At a
/// 28,842-token prompt the same widths grow 1,224 MB (512 rows) and 1,350 MB (1,024 rows).
/// But ~864 MB of that is the KV planes the prefill materializes, which the session charges price
/// (session_state_bytes), not this ladder. Net of the planes the flash terms grow only +44 MB
/// (512 rows) and +37 MB (1,024 rows) between the two depths. The flash terms are ~316/449 MB
/// shallow and ~360/486 MB deep. Thus the charge carries no context term. Both terms carry a 2x
/// margin: the measurement is one device and the margin covers kernel and driver variance across
/// widths and machines. Even at 2x the flash charge stays ~24x below the composite per-row charge
/// at 32K context.
///
/// Chunked prefill is not bit-identical across row widths. Greedy decoding is deterministic within
/// a width (three runs per width, identical). It is identical across widths for roughly the first
/// 69 tokens before the chunk-boundary numerics diverge. Thus a user's output can depend on the row
/// width the budget selects. No teacher-forced quality arm (NLL, top-1) across widths exists on
/// record yet. That comparison is a listed gap.
///
/// Infeasible case: below the base term (~384 MiB charged, ~182 MB measured) no multi-row piece
/// fits, and the ladder floors at one row. A one-row piece still materializes the base, so the
/// tightest budgets overshoot their remainder by ~176 MB at the minimum rung. The base belongs
/// in the resident plan. That move is deliberately not part of this commit. The query dtype of
/// the sink-bearing float-flash prefill route. The route is priced here with the head dim the
/// checkpoint load check pins (config::PREFILL_FLASH_HEAD_DIM), so the ladder buys the route the
/// forward dispatches.
pub(crate) const PREFILL_FLASH_DTYPE: crate::tensor::Dtype = crate::tensor::Dtype::Bf16;
pub(crate) const FLASH_PREFILL_BASE_BYTES: u64 = 384 * 1024 * 1024;
pub(crate) const FLASH_PREFILL_ROW_BYTES: u64 = 512 * 1024;

/// Pricing: two routes price the ladder. The kernel that runs for a multi-row chunk on a device
/// that can dispatch it is the sink-bearing float-flash prefill. The measured base-plus-per-row
/// terms above charge this prefill. The composite attention fallback materializes 3 x [rows*32,
/// context] F32 score+mask+softmax workspaces and keeps the 3*32*context*4 per-row charge.
/// The fallback is the explicit [T, S] additive mask tail in `shared_attention` for a device
/// that refuses the flash threadgroup staging. The fallback is also the small-block vendor
/// SDPA route that serves chunks the flash predicate skips. Without the sub-512 rungs the
/// composite charge cliffs to ONE row with under ~6.4 GiB remaining at 32K context (the slowest
/// path there is). That is why the ladder walks down to 4 instead.
fn fitting_prefill_piece(
    max_rows: usize,
    context: u32,
    remaining: u64,
    streamed_expert_bytes: u64,
    flash_prefill: bool,
) -> Result<usize> {
    let composite_bytes_per_row = 3 * 32 * u64::from(context) * 4;
    let charge = |rows: u32| {
        let kernel = if flash_prefill {
            FLASH_PREFILL_BASE_BYTES + FLASH_PREFILL_ROW_BYTES * u64::from(rows)
        } else {
            u64::from(rows) * composite_bytes_per_row
        };
        Ok(kernel + expert_staging_bytes(streamed_expert_bytes, rows))
    };
    let max_rows = u32::try_from(max_rows)
        .map_err(|_| EngError::BadRequest("Flint prefill ceiling exceeds u32".into()))?;
    let rows = crate::family::prefill::mlx::admitted_chunk(max_rows, remaining, charge)?;
    Ok(rows.unwrap_or(1) as usize)
}

/// The bytes of the prefill piece the ladder picks inside `remaining`, priced
/// by the flash route, so that memory reserved for other uses leaves it intact.
pub(super) fn planned_prefill_reserve(
    max_rows: usize,
    remaining: u64,
    streamed_expert_bytes: u64,
) -> u64 {
    let rows = fitting_prefill_piece(
        max_rows,
        context_limit(),
        remaining,
        streamed_expert_bytes,
        true,
    )
    .unwrap_or(1) as u32;
    FLASH_PREFILL_BASE_BYTES
        + FLASH_PREFILL_ROW_BYTES * u64::from(rows)
        + expert_staging_bytes(streamed_expert_bytes, rows)
}

fn pair_workspace(first: u32, second: u32, per_expert: u64, staging: PairStaging) -> u64 {
    let (first, second) = (u64::from(first), u64::from(second));
    let total = first + second;
    // Price both attention workspaces, one maximally populated stage, and
    // the hidden, projection and routed-pair buffers across both pieces.
    let scores = 3 * 32 * 4 * (first * first + second * total);
    let stage = 2 * per_expert * staging.slots() as u64;
    // Waves keep projected pairs while concatenating outputs and restoring rank order.
    let restore = match staging {
        PairStaging::Shared => 0,
        PairStaging::Waves64 => 12 * total * 2048 * 2 + (256 << 10),
    };
    scores + stage + 32 * total * 2048 * 2 + restore
}

fn admitted_pair_plan(
    prompt_rows: usize,
    first_piece: usize,
    remaining_bytes: u64,
    per_expert: u64,
    policy: PrefillPairPolicy,
) -> Option<PairPlan> {
    let second = prompt_rows.checked_sub(first_piece)?;
    if !(3..=1024).contains(&first_piece) || !(2..=first_piece).contains(&second) {
        return None;
    }
    let split = first_piece - 1;
    let candidates: &[PairStaging] = match policy {
        PrefillPairPolicy::Off => &[],
        PrefillPairPolicy::Shared => &[PairStaging::Shared],
        PrefillPairPolicy::Auto => &[PairStaging::Shared, PairStaging::Waves64],
        PrefillPairPolicy::Waves64 => &[PairStaging::Waves64],
    };
    candidates
        .iter()
        .copied()
        .find(|&staging| {
            pair_workspace(split as u32, second as u32, per_expert, staging) <= remaining_bytes
        })
        .map(|staging| PairPlan { split, staging })
}

#[test]
fn prefill_pair_admission_accounts_for_both_pieces_before_mutation() {
    let expert = 1_769_472;
    let shared = pair_workspace(1023, 1017, expert, PairStaging::Shared);
    let waves = pair_workspace(1023, 1017, expert, PairStaging::Waves64);
    let plan = |budget, policy| admitted_pair_plan(2041, 1024, budget, expert, policy);
    assert_eq!(
        plan(shared, PrefillPairPolicy::Auto),
        Some(PairPlan {
            split: 1023,
            staging: PairStaging::Shared
        }),
    );
    assert_eq!(
        plan(waves, PrefillPairPolicy::Auto),
        Some(PairPlan {
            split: 1023,
            staging: PairStaging::Waves64
        }),
    );
    assert_eq!(plan(waves - 1, PrefillPairPolicy::Auto), None);
    assert_eq!(plan(shared - 1, PrefillPairPolicy::Shared), None);
    assert_eq!(
        plan(u64::MAX, PrefillPairPolicy::Waves64).unwrap().staging,
        PairStaging::Waves64
    );
    assert_eq!(plan(u64::MAX, PrefillPairPolicy::Off), None);
    for first in [512, 1024] {
        let plan =
            |rows| admitted_pair_plan(rows, first, u64::MAX, expert, PrefillPairPolicy::Auto);
        for rows in [first - 1, first, first + 1, 2 * first + 1, 3 * first] {
            assert_eq!(plan(rows), None, "first piece {first}, prompt {rows}");
        }
        for rows in [first + 2, 2 * first] {
            assert_eq!(
                plan(rows),
                Some(PairPlan {
                    split: first - 1,
                    staging: PairStaging::Shared,
                }),
                "first piece {first}, prompt {rows}",
            );
        }
    }
}

fn device_session_charges(
    context: u32,
    retention_cap: u64,
    disk_backed: bool,
) -> Result<[(&'static str, u64); 5]> {
    use crate::family::{
        kv_format::{KvFormat, KvRowShape},
        mlx_budget::PRESSURE_MARGIN,
    };

    let full = super::config::FULL_LAYERS.len() as u64;
    let sliding = super::config::LAYERS as u64 - full;
    let row_bytes = KvFormat::Bf16.layer_position_bytes(KvRowShape {
        heads_kv: 4,
        head_dim: 128,
    })?;
    let full_plane_bytes = u64::from(context) * row_bytes;
    let state = full * full_plane_bytes + sliding * u64::from(super::mlx_state::WINDOW) * row_bytes;
    let retained =
        crate::family::mlx_budget::retained_charge_for(state, retention_cap, disk_backed);
    let cache = super::mlx_model::cache_limit_bytes();
    Ok([
        ("session_state_bytes", state),
        ("prefix_reserve_bytes", retained),
        ("mlx_cache_limit_bytes", cache),
        ("one_full_layer_growth_bytes", full_plane_bytes),
        ("pressure_margin_bytes", PRESSURE_MARGIN),
    ])
}

fn device_prefill_piece(
    device: DeviceBudget,
    model: &Model,
    max_rows: usize,
    context: u32,
    session: &[(&'static str, u64)],
    req_seqs: usize,
) -> Result<(usize, MlxPrefillMemory, bool, usize)> {
    // Model::open_for_budget has imported its resident arrays. The allocator
    // count includes those arrays; the prefill reserve separately prices the
    // whole session including the fixed-size rings.
    let weights = model.kernels.memory_stats()?.active;
    let per_expert = model.streamed_expert_bytes;
    let mut charges = session.to_vec();
    charges.push(("resident_active_bytes", weights));
    if model.cached_expert_bytes != 0 {
        charges.push(("resident_expert_cache_bytes", model.cached_expert_bytes));
    }
    charges.push((
        "decode_expert_staging_bytes",
        expert_staging_bytes(per_expert, 1),
    ));
    device.remaining("Flint MLX", &charges)?;
    // Each batched candidate charges the whole staging set for its own row count.
    charges.pop();
    let (admitted_max_seqs, remaining) = mlx_budget::admit_extra_sessions(
        device,
        &mut charges,
        "Flint MLX",
        req_seqs,
        FLASH_PREFILL_BASE_BYTES,
    )?;
    // Price by the route the chunk will take: the sink-bearing float-flash
    // kernel unless the live device refuses its threadgroup staging.
    let flash_prefill = model.kernels.float_flash_prefill_available(
        PREFILL_FLASH_DTYPE,
        super::config::PREFILL_FLASH_HEAD_DIM,
    )?;
    let rows = fitting_prefill_piece(max_rows, context, remaining, per_expert, flash_prefill)?;
    let terms = charges
        .iter()
        .map(|(name, bytes)| format!("{name}={bytes}"))
        .collect::<Vec<_>>()
        .join(" ");
    let staging = expert_staging_bytes(per_expert, rows as u32);
    eprintln!(
        "flint: MLX device budget selects {rows} prefill rows (ceiling {max_rows}); {device} {terms} expert_staging_bytes={} remaining_bytes={remaining}",
        staging,
    );
    Ok((
        rows,
        mlx_budget::build_prefill_memory(&device, charges, remaining, staging),
        flash_prefill,
        admitted_max_seqs,
    ))
}

#[cfg(test)]
#[test]
fn device_prefill_walks_the_ladder_and_respects_the_ceiling() {
    let context = 32768;
    let row = 3 * 32 * u64::from(context) * 4;
    // Composite pricing (flash unavailable): each rung is the largest whose
    // whole-row charge fits; the rung below takes over where the old
    // two-rung ladder cliffed to one row.
    assert_eq!(
        fitting_prefill_piece(1024, context, row * 512 - 1, 0, false).unwrap(),
        256
    );
    assert_eq!(
        fitting_prefill_piece(1024, context, row * 512, 0, false).unwrap(),
        512
    );
    assert_eq!(
        fitting_prefill_piece(1024, context, row * 1024, 0, false).unwrap(),
        1024
    );
    assert_eq!(
        fitting_prefill_piece(1024, context, row * 256 - 1, 0, false).unwrap(),
        128
    );
    assert_eq!(
        fitting_prefill_piece(1024, context, row * 4 - 1, 0, false).unwrap(),
        // Below four rows' worth of workspace no multi-row rung fits; the
        // ladder has no 2 rung, so the planner falls to one row.
        1
    );
    assert_eq!(
        fitting_prefill_piece(1024, context, row * 4, 0, false).unwrap(),
        4
    );
    assert_eq!(
        fitting_prefill_piece(1024, context, row - 1, 0, false).unwrap(),
        1
    );
    assert_eq!(
        fitting_prefill_piece(512, context, u64::MAX, 0, false).unwrap(),
        512
    );
    assert_eq!(
        fitting_prefill_piece(1, context, u64::MAX, 0, false).unwrap(),
        1
    );
    assert_eq!(
        fitting_prefill_piece(1024, context / 4, row * 512, 0, false).unwrap(),
        1024
    );
    // Streamed experts add a per-row staging charge to every candidate.
    let expert = 1 << 20;
    let staged = expert_staging_bytes(expert, 512);
    assert_eq!(
        fitting_prefill_piece(1024, context, row * 512 + staged - 1, expert, false).unwrap(),
        256
    );
    assert_eq!(
        fitting_prefill_piece(1024, context, row * 512 + staged, expert, false).unwrap(),
        512
    );
}

#[cfg(test)]
#[test]
fn device_prefill_flash_pricing_uses_the_measured_charge() {
    let context = 32768;
    let base = FLASH_PREFILL_BASE_BYTES;
    let row = FLASH_PREFILL_ROW_BYTES;
    // Flash pricing: the same ladder over the measured base+per-row charge;
    // the ~12 MiB composite row becomes ~0.5 MiB, so the same remaining
    // budget that bought 256 composite rows buys the ceiling.
    assert_eq!(
        fitting_prefill_piece(1024, context, base + row * 1024, 0, true).unwrap(),
        1024
    );
    assert_eq!(
        fitting_prefill_piece(1024, context, base + row * 1024 - 1, 0, true).unwrap(),
        512
    );
    assert_eq!(
        fitting_prefill_piece(1024, context, base + row * 4, 0, true).unwrap(),
        4
    );
    // Below the base term even one row does not fit; the planner still
    // returns one row (the floor), never zero.
    assert_eq!(
        fitting_prefill_piece(1024, context, base - 1, 0, true).unwrap(),
        1
    );
    // At a 30,064 MiB device ceiling the session and resident charges
    // leave ~8.86 GB; composite pricing bought 512 rows there, flash
    // pricing buys the 1024 ceiling.
    let remaining = 8_859_732_416_u64;
    assert_eq!(
        fitting_prefill_piece(1024, context, remaining, 0, true).unwrap(),
        1024
    );
    assert_eq!(
        fitting_prefill_piece(1024, context, remaining, 0, false).unwrap(),
        512
    );
}

#[cfg(test)]
#[test]
fn device_prefill_does_not_cliff_on_the_measured_working_set() {
    // The Mac Studio on-leg numbers from the S1 serve proof: a 28 GiB
    // FIFI_MLX_WORKING_SET_MIB cap left exactly 5,638,506,944 bytes after
    // resident weights, session state, reserves and the pressure margin.
    // The old two-rung ladder selected ONE row there (512 rows cost
    // 6,442,450,944); the walked ladder must not.
    let context = 32768;
    let remaining = 5_638_506_944_u64;
    let selected = fitting_prefill_piece(1024, context, remaining, 0, false).unwrap();
    assert!(selected > 1, "cliffed to one row: {selected}");
    assert_eq!(selected, 256);
    // Flash pricing on the same remaining budget selects the ceiling: the
    // measured charge (base + 512 KiB/row) fits 1,024 rows in 5.6 GB many
    // times over.
    let selected = fitting_prefill_piece(1024, context, remaining, 0, true).unwrap();
    assert_eq!(selected, 1024);
}

#[test]
fn request_span_admits_a_wider_piece_at_the_same_budget() {
    let expert = 1_769_472;
    let remaining = 5_453_957_568;
    assert_eq!(
        fitting_prefill_piece(1024, 32768, remaining, expert, false).unwrap(),
        256
    );
    assert_eq!(
        fitting_prefill_piece(1024, 2041, remaining, expert, false).unwrap(),
        1024
    );
    let just_fits = 3 * 32 * 4 * 2041 * 1024 + expert_staging_bytes(expert, 1024);
    assert_eq!(
        fitting_prefill_piece(1024, 2041, just_fits, expert, false).unwrap(),
        1024
    );
    assert_eq!(
        fitting_prefill_piece(1024, 2041, just_fits - 1, expert, false).unwrap(),
        512
    );
    // The flash route's workspace does not depend on the prompt span, so the request-sized
    // piece equals the startup piece on the same budget, and the piece changes at the edge of
    // the flash charge.
    assert_eq!(
        fitting_prefill_piece(1024, 2041, remaining, expert, true).unwrap(),
        fitting_prefill_piece(1024, 32768, remaining, expert, true).unwrap(),
        "flash workspace is independent of prompt span"
    );
    let flash_edge = FLASH_PREFILL_BASE_BYTES
        + FLASH_PREFILL_ROW_BYTES * 512
        + expert_staging_bytes(expert, 512);
    assert_eq!(
        fitting_prefill_piece(1024, 2041, flash_edge, expert, true).unwrap(),
        512
    );
}

impl ExecutorOps for FlintExecutor {
    type Session = FlintSession;

    fn max_seqs(&self) -> usize {
        self.max_seqs
    }

    fn new_session(&mut self) -> Result<Self::Session> {
        Ok(FlintSession::empty())
    }

    /// Apple MLX output-constraint qualification awaits verified Mac runtime coverage.
    fn enforces_output_constraints(&self) -> bool {
        false
    }

    fn check_prompt(&self, tokens: usize) -> Result<()> {
        check_prompt(tokens, self.context_limit as usize)
    }

    fn history<'s>(&self, st: &'s FlintSession) -> &'s [u32] {
        st.core.history()
    }

    fn reset(&mut self, st: &mut FlintSession) -> Result<()> {
        // The job-scoped restore fact dies with the job, so a job without
        // a restore never reports the job before it.
        self.prefix_hit = PrefixHit::Miss;
        self.prefix_uncached_shared = 0;
        self.prefix_tier = PrefixTier::default();
        st.request_prefill_piece = None;
        st.prefill_pair = false;
        st.core
            .reset(&mut Step::new(&mut self.model, &mut st.state))
    }

    fn reset_for_request(
        &mut self,
        st: &mut FlintSession,
        prompt_tokens: usize,
        completion_limit: Option<u32>,
        has_prefix_boundary: bool,
    ) -> Result<()> {
        self.reset(st)?;
        st.prefill_pair = self.prefill_pair != PrefillPairPolicy::Off && !has_prefix_boundary;
        if self.request_prefill {
            let mut rows = self.prefill_piece;
            // Prefix snapshots keep their established chunk tiling.
            if !has_prefix_boundary && let Some(memory) = &self.mlx_plan.memory {
                let prompt_rows = prompt_tokens.min(self.context_limit as usize);
                rows = rows.max(fitting_prefill_piece(
                    self.mlx_plan.configured_prefill_rows.min(prompt_rows),
                    prompt_rows as u32,
                    memory.remaining_bytes,
                    self.model.streamed_expert_bytes,
                    self.flash_prefill,
                )?);
            }
            st.request_prefill_piece = NonZeroUsize::new(rows);
        }
        // Prefix jobs keep geometric growth and its existing snapshot charges.
        if self.request_sized_kv && !has_prefix_boundary {
            st.state.full_capacity = super::mlx_state::initial_request_capacity(
                prompt_tokens,
                completion_limit,
                self.context_limit,
            );
        }
        Ok(())
    }

    impl_serial_score!(FlintSession, |this, st| (
        Step::new(&mut this.model, &mut st.state),
        this.vocab
    ));

    fn prefill(&mut self, st: &mut FlintSession, tokens: &[u32]) -> Result<()> {
        let before = st.state.pos as usize;
        let t0 = std::time::Instant::now();
        let outcome = st.core.prefill(
            &mut Step::new(&mut self.model, &mut st.state),
            tokens,
            self.context_limit as usize,
        );
        if outcome.is_ok() {
            let rows = (st.state.pos as usize).saturating_sub(before);
            self.record_prefill_sample_owner(rows, t0.elapsed().as_secs_f64() * 1000.0);
        }
        self.pump_disk_phase(PumpPhase::Prefill);
        outcome
    }

    fn try_prefill_pair(
        &mut self,
        st: &mut FlintSession,
        tokens: &[u32],
        first_piece: usize,
        cancel: &AtomicBool,
    ) -> Result<PrefillPairOutcome> {
        if !st.prefill_pair || !st.core.history().is_empty() || st.state.pos != 0 {
            return Ok(PrefillPairOutcome::Declined);
        }
        let (Some(piece), Some(memory)) = (st.request_prefill_piece, &self.mlx_plan.memory) else {
            return Ok(PrefillPairOutcome::Declined);
        };
        if first_piece != piece.get() {
            return Ok(PrefillPairOutcome::Declined);
        }
        let Some(plan) = admitted_pair_plan(
            tokens.len(),
            first_piece,
            memory.remaining_bytes,
            self.model.streamed_expert_bytes,
            self.prefill_pair,
        ) else {
            return Ok(PrefillPairOutcome::Declined);
        };
        // DecodeSession leaves the last token pending. The split preserves
        // the boundary just before the first piece's former pending token.
        let before = st.state.pos as usize;
        let t0 = std::time::Instant::now();
        let cancel = self.cancel_prefill_pair.then_some(cancel);
        let forward = st
            .core
            .prefill_with(tokens, self.context_limit as usize, |rows| {
                self.model.prefill_pair(&mut st.state, rows, plan, cancel)
            })?;
        if forward.is_break() {
            Ok(PrefillPairOutcome::Cancelled)
        } else {
            let rows = (st.state.pos as usize).saturating_sub(before);
            self.record_prefill_sample_owner(rows, t0.elapsed().as_secs_f64() * 1000.0);
            self.pump_disk_phase(PumpPhase::Prefill);
            Ok(PrefillPairOutcome::Completed)
        }
    }

    fn decode(
        &mut self,
        st: &mut FlintSession,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch> {
        let limits = Self::limits(&self.eos, self.vocab, self.context_limit);
        st.core.decode(
            &mut Step::new(&mut self.model, &mut st.state),
            generation,
            &limits,
        )
    }

    fn decode_window(
        &mut self,
        sessions: &mut [&mut FlintSession],
        generations: &mut [&mut GenerationState],
    ) -> Result<Vec<Result<DecodeBatch>>> {
        crate::family::window::decode_window(self, sessions, generations)
    }

    fn boundary(&mut self, _st: &mut FlintSession) {}

    fn prefill_piece(&self) -> Option<usize> {
        if self.request_prefill {
            Some(self.mlx_plan.configured_prefill_rows)
        } else {
            Some(self.prefill_piece)
        }
    }

    fn request_prefill_piece(&self, st: &FlintSession) -> Option<NonZeroUsize> {
        st.request_prefill_piece
    }

    fn mlx_execution_plan(&self) -> Option<&MlxExecutionPlan> {
        Some(&self.mlx_plan)
    }

    fn prefix_limits(&self) -> StoreLimits {
        // The store shape is zero roots, one tip entry, so the worker plans
        // exactly one tip save per job. Overridden so the worker's plan and
        // the store's limits agree by construction, not by both happening to
        // default to (0, 1).
        PREFIX_STORE_LIMITS
    }

    fn set_tenant_scope(&mut self, scope: Option<&str>) {
        crate::family::step::state_disk::bind_step_tenant_scope(
            &mut self.prefix,
            self.disk.as_mut(),
            None,
            scope,
        );
    }

    fn resource_ledger_arc(
        &self,
    ) -> Option<Arc<crate::family::mem::resource_ledger::ResourceLedger>> {
        Some(Arc::clone(&self.resource_ledger))
    }

    fn shared_disk_budget(&mut self) -> Option<Arc<SharedDiskBudget>> {
        self.disk.as_mut().map(HostStoreDisk::ensure_shared_budget)
    }

    fn save_prefix(&mut self, st: &FlintSession, key: &[u32], kind: SaveKind) -> Result<bool> {
        // Retention admission (enforced by default): the worst case a save
        // commits - the new entry, the transient overlap with the entry it
        // displaces, and the COW the continuing session needs on the
        // shared planes - must fit the cap BEFORE the store is touched.
        // The check runs before `core.save_prefix` so an over-cap save is
        // a planned Ok(false) at zero store work (the one accepted
        // tradeoff: a duplicate-use re-save under a tight cap counts as a
        // refusal); the release is the Rc drop when the store drops the
        // entry. The refusal is counted in save_refusals and logged once
        // per refused save (at most one per job).
        let charge = st.state.snapshot_prefix().charged_bytes();
        let cap = self.prefix_retention_cap;
        let (admission, retained) = if let Some(parts) = self.disk_parts(None) {
            HostStoreDisk::admit_zero_cow_parts(
                parts,
                charge,
                PrefixSnapshot::charged_bytes,
                cap,
                |snap| snap.has_only_owners(Some(&st.state)),
            )
        } else {
            mlx_budget::admit_ram_save(&mut self.prefix, charge, PrefixSnapshot::charged_bytes, cap)
        };
        if admission == RetentionAdmission::Refuse {
            self.prefix_budget_refusals += 1;
            eprintln!(
                "flint prefix save refused: charge {charge} + retained {retained} exceeds the retention cap {}",
                self.prefix_retention_cap
            );
            return Ok(false);
        }
        let path = self.prefix_path();
        let saved = st.core.save_prefix(
            &mut self.prefix,
            key,
            path,
            st.state.pos as usize,
            kind,
            || Ok(st.state.snapshot_prefix()),
        )?;
        if saved {
            self.spill_after_save_or_now(
                admission == RetentionAdmission::DiskBackedZeroCow,
                key,
                kind,
            );
        }
        Ok(saved)
    }

    fn restore_prefix(&mut self, st: &mut FlintSession, prompt: &[u32]) -> Result<usize> {
        let path = self.prefix_path();
        self.promote_from_disk((), prompt);
        let state = &mut st.state;
        let restored = st
            .core
            .restore_prefix(&mut self.prefix, prompt, path, |snapshot| {
                state.restore_prefix(snapshot);
                Ok(())
            });
        if let Ok(n) = restored {
            // The store holds only tips (one-tip limits), so a non-zero
            // restore is a Tip hit. The uncached-shared observation is
            // taken HERE, where the prompt is in hand, and rides the
            // report of this job only.
            self.prefix_hit = if n > 0 {
                PrefixHit::Tip
            } else {
                PrefixHit::Miss
            };
            self.prefix_uncached_shared = self.prefix.uncached_shared(prompt, n);
            self.prefix_tier = if self.disk.is_some() {
                self.restore_tier_of(n, None)
            } else {
                PrefixTier::default()
            };
            let restored_charge = st.state.snapshot_prefix().charged_bytes();
            let cap = self.prefix_retention_cap;
            if let Some(parts) = self.disk_parts(None) {
                HostStoreDisk::release_zero_cow_parts(parts, restored_charge, cap, |snap| {
                    snap.has_only_owners(Some(&st.state))
                });
            }
        }
        restored
    }

    fn after_emit(&mut self) -> Result<()> {
        self.pump_disk_phase(PumpPhase::Decode);
        Ok(())
    }

    fn background_pending(&self) -> bool {
        self.disk_pending()
    }

    fn background_step(&mut self) {
        self.pump_disk_phase(PumpPhase::Idle);
    }

    fn background_step_phase(&mut self, phase: crate::family::executor::BackgroundPhase) {
        self.background_step_disk_phase(phase);
    }

    fn background_drain(&mut self) {
        self.cancel_async_disk_promote_owner(None);
        self.drain_disk();
    }

    fn has_disk_tier(&self) -> bool {
        self.disk.is_some()
    }

    fn start_async_disk_promote(
        &mut self,
        prompt: &[u32],
        _tip: Option<usize>,
        cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> crate::family::executor::AsyncDiskPromoteStart {
        self.start_async_disk_promote_owner((), prompt, cancel)
    }

    fn poll_async_disk_promotes(&mut self) -> Vec<(u64, bool)> {
        self.poll_async_disk_promotes_owner(())
    }

    fn cancel_async_disk_promote_id(&mut self, id: u64) {
        self.cancel_async_disk_promote_owner(Some(id));
    }

    fn cancel_async_disk_promote(&mut self) {
        self.cancel_async_disk_promote_owner(None);
    }

    /// The prefix-store facts of one job: entries and their charged KV bytes after the job's save
    /// points. The facts also cover the job's own restore hit and its uncached-shared observation,
    /// taken at the restore that saw the prompt, not a stale 0.
    fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
        let weights_sha = self.weights_sha.get_or_init(|| {
            super::park_identity::pack_fingerprint(&self.root)
                .ok()
                .map(|digest| crate::weights::sha256_hex(&digest))
        });
        flint_numerical_terms(weights_sha.as_deref(), &self.prefix_path().env)
    }

    fn prefix_report(&self) -> Option<PrefixReport> {
        let stored = self.prefix.roots_len() + self.prefix.entries_len();
        let entries = u32::try_from(stored).unwrap_or(u32::MAX);
        let mut save_side = self.prefix.save_side_totals();
        // An executor-side retention-budget refusal is also a save that
        // returned without storing, so it rides the same counter instead
        // of a new report field.
        save_side.save_refusals = save_side
            .save_refusals
            .saturating_add(self.prefix_budget_refusals);
        Some(PrefixReport {
            entries,
            bytes: self
                .prefix
                .snapshots()
                .map(|snapshot| snapshot.charged_bytes())
                .sum(),
            hit: self.prefix_hit,
            uncached_shared: self.prefix_uncached_shared,
            shadow: None,
            restore_drops: self.prefix.restore_drop_count(),
            evictions: self.prefix.eviction_count(),
            save_side,
            tier: self.prefix_tier,
        })
    }
}

impl crate::family::window::WindowRows for FlintExecutor {
    type Stepper<'a> = Step<'a>;
    type Permit = ();
    const OPERATION: &'static str = "flint";

    fn split<'a>(
        &'a mut self,
        st: &'a mut FlintSession,
    ) -> (&'a mut DecodeSession, Step<'a>, Limits<'a>) {
        let l = Self::limits(&self.eos, self.vocab, self.context_limit);
        (&mut st.core, Step::new(&mut self.model, &mut st.state), l)
    }

    fn check_row(&self, st: &FlintSession, token: u32) -> Result<()> {
        super::mlx_forward::check_step_inputs(&st.state, &[token], self.context_limit, 1)
    }

    fn row_growth(&self, _st: &FlintSession) -> Result<u64> {
        Ok(0)
    }
    fn reserve_growth(&mut self, _bytes: u64) -> Result<()> {
        Ok(())
    }

    fn step_rows(
        &mut self,
        sessions: &mut [&mut FlintSession],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let mut states: Vec<_> = sessions.iter_mut().map(|s| &mut s.state).collect();
        self.model.decode_rows(&mut states, tokens)
    }
}

/// The environment flags a [`FlintPath`] binds as their FROZEN EFFECTIVE values, not the raw env
/// strings: the numerics depend only on the effective flag. Thus "1", "true", and "on" collapse to
/// one fingerprint, and unset and garbage that resolve to the same default are the same path. Every
/// flag that can move prefill or decode numerics is bound by its effective value. A future flag
/// whose raw string matters beyond its effective value must not be added here as a raw string.
/// `FIFI_FLINT_MLX_COMPILE_MOE` is deliberately NOT bound: nothing on the prefill/decode path reads
/// it. `FIFI_FLINT_MLX_ASYNC_CHAIN` and `FIFI_FLINT_MLX_COALESCE_RESIDUAL` ARE bound (the chain
/// flag gates the ring-view and prefill-chain routes, so it moves numerics). `compact_kv` binds
/// the KV storage policy and `row_invariant` binds runtime-admitted `max_seqs > 1`. Grouped so the
/// pure constructor stays at three arguments (clippy::too_many_arguments).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct FlintEnv {
    pub(super) batch_prefill: usize,
    pub(super) decode_attn: bool,
    pub(super) ring_view: bool,
    pub(super) prefill_chain: bool,
    pub(super) compile_layer: bool,
    pub(super) t1_flash: bool,
    pub(super) async_chain: bool,
    pub(super) coalesce_residual: bool,
    pub(super) compact_kv: bool,
    pub(super) row_invariant: bool,
}

/// Builds canonical numerical identity terms for Flint MLX from a precomputed weights digest and
/// the effective numeric environment flags. Returns `None` without a non-empty weights digest.
pub(super) fn flint_numerical_terms(
    weights_sha: Option<&str>,
    env: &FlintEnv,
) -> Option<crate::family::execution_identity::NumericalTerms> {
    let weights = weights_sha.filter(|sha| !sha.is_empty())?.to_owned();
    let shape = super::mlx_state::mlx_canonical_snapshot_shape().ok()?;
    let switches = vec![
        format!("async_chain={}", env.async_chain),
        format!("batch_prefill={}", env.batch_prefill),
        format!("coalesce_residual={}", env.coalesce_residual),
        format!("compact_kv={}", env.compact_kv),
        format!("compile_layer={}", env.compile_layer),
        format!("decode_attn={}", env.decode_attn),
        format!("prefill_chain={}", env.prefill_chain),
        format!("ring_view={}", env.ring_view),
        format!("row_invariant={}", env.row_invariant),
        format!("t1_flash={}", env.t1_flash),
    ];
    Some(shape.numerical_terms(
        weights,
        "flint-mlx".to_owned(),
        crate::family::step::snapshot::StepEncoding::Canonical,
        switches,
    ))
}

/// The numeric-path fingerprint a stored Flint prefix binds: the context
/// limit, the frozen EFFECTIVE env flag values above, plus the model root.
/// A restore under any other fingerprint is refused by the store's path
/// comparison, so a snapshot can never serve numerics it was not built
/// under.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct FlintPath {
    limit: u32,
    env: FlintEnv,
    root: PathBuf,
}

impl FlintPath {
    pub(super) fn of(root: &Path, prefill_piece: usize, limit: u32, row_invariant: bool) -> Self {
        Self::from_env_values(
            root,
            limit,
            FlintEnv {
                // The same resolvers the serving path uses, so the
                // fingerprint can never disagree with the route.
                batch_prefill: prefill_piece,
                decode_attn: crate::kernels::mlx::decode_attn_flagged(),
                ring_view: super::mlx_forward::ring_view_flagged(),
                prefill_chain: super::mlx_forward::prefill_chain_flagged(),
                compile_layer: crate::kernels::mlx::compile_layer_flagged(),
                t1_flash: crate::kernels::mlx::t1_flash_flagged(),
                async_chain: super::mlx_forward::async_chain_flagged(),
                coalesce_residual: super::mlx_forward::coalesce_residual_flagged(),
                compact_kv: super::mlx_state::compact_kv_flagged(),
                row_invariant,
            },
        )
    }

    /// The pure half of [`FlintPath::of`] - every fingerprint input is an explicit value. Thus the
    /// fingerprint contract is testable without mutating the process environment (real-env coverage
    /// stays with the per-arm test-bin processes of the qualification window).
    pub(super) fn from_env_values(root: &Path, limit: u32, env: FlintEnv) -> Self {
        Self {
            limit,
            env,
            root: root.to_path_buf(),
        }
    }
}
