//! GGUF attention with resident, per-visit K/V and reusable staging.
//!
//! Host K/V rows back prefix snapshots and speculative verifier undo.
//! A known device cursor is valid for the current continuation. Prefix restore
//! invalidates every cursor. Rejection repairs only overwritten visible rows.

use crate::family::inkling2::switches::Switch;
use crate::family::mem::phase_residency::ProgressiveKvRuntimePolicy;
use crate::kernels::cuda::set_pool::SetPool;
use std::{cell::RefCell, collections::VecDeque, sync::Arc};

use crate::{
    EngError,
    expert_tier::VRAM_HEADROOM_BYTES,
    family::inkling2::{
        Attention, LayerVisit, TextSpec, gguf_weights::GgufTextWeights,
        resident_history::upload_rows,
    },
    family::kv_format::KvTransformMeta,
    kernels::cuda::{
        CudaContext, DeviceBuffer, DeviceRange, DeviceStream, PinnedBuf,
        resident::{
            dense_gemv::{DenseDtype, DenseGemvCall, DenseGemvShape},
            relative_attention::{
                HEAD_DIM, KV_HADAMARD_ENV, RelativeAttentionCall, RelativeAttentionShape,
                RelativeKvFormat, admit_relative_kv_hadamard, decode_splits, inkling_kv_candidates,
                split_scratch_bytes,
            },
            step_params::POS_MAX,
        },
    },
};

#[cfg(test)]
use super::DEVICE_HEADROOM;
use super::{super::state_headroom, bad};

mod local;
pub(in crate::family::inkling2) mod prefill;
pub(in crate::family::inkling2) use local::{
    LocalPrep, LocalReadWeights, LocalResult, ResidentParts, ResidentStatus,
};

#[derive(Clone, Copy)]
pub(in crate::family::inkling2) struct Config {
    pub context: usize,
    pub relative_dims: usize,
    pub relative_extent: usize,
}

#[derive(Clone, Copy)]
struct Visit {
    shape: RelativeAttentionShape,
    kv_format: RelativeKvFormat,
    hadamard_sign_seed: Option<u64>,
    table_at: usize,
    table_bytes: usize,
    cache_at: usize,
    cache_bytes: usize,
}

impl Visit {
    fn rings<'a>(
        self,
        arena: &'a DeviceBuffer,
        kv_buf: &'a DeviceBuffer,
        split_span: Option<(usize, usize)>,
    ) -> Result<crate::family::step::attend::relative::Rings<'a>, EngError> {
        let splits = decode_splits(self.shape);
        let split = match (splits > 1, split_span) {
            (true, Some((at, bytes))) => Some((arena.range(at, bytes)?, splits)),
            _ => None,
        };
        Ok(crate::family::step::attend::relative::Rings {
            shape: self.shape,
            kv_format: self.kv_format,
            hadamard_sign_seed: self.hadamard_sign_seed,
            table: arena.range(self.table_at, self.table_bytes)?,
            k: kv_buf.range(self.cache_at, self.cache_bytes)?,
            v: kv_buf.range(self.cache_at + self.cache_bytes, self.cache_bytes)?,
            split,
        })
    }
}

/// The local visit geometry as the resident decode chain uses it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::family::inkling2) struct LocalShape {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub relative_dims: usize,
}

impl LocalShape {
    pub(in crate::family::inkling2) fn query_channels(self) -> usize {
        self.query_heads * HEAD_DIM
    }
    pub(in crate::family::inkling2) fn kv_channels(self) -> usize {
        self.kv_heads * HEAD_DIM
    }
    pub(in crate::family::inkling2) fn relative_words(self) -> usize {
        self.query_heads * self.relative_dims
    }
}

pub(in crate::family::inkling2) struct Plan {
    visits: Vec<Visit>,
    global_slots: Vec<bool>,
    logical_context: usize,
    kv_transform: KvTransformMeta,
    progressive: Option<ProgressiveKvRuntimePolicy>,
    tables: Vec<u8>,
    scratch_bytes: usize,
    split_bytes: usize,
    local_workspace: Option<(usize, usize)>,
    projected_rows: Option<usize>,
}

/// Dedicated per-visit device K/V ring storage for `Attention::Global` visits when opt-in
/// progressive physical KV allocation (`FIFI_PROGRESSIVE_KV=1`) is active.
///
/// Local sliding-window visits remain fixed inside `ResidentAttention.arena`. Global visits
/// start at `initial_context` (e.g. 16K) and grow visit-by-visit via bit-exact D2D copies
/// so temporary peak VRAM is bounded to one global visit's ring.
pub(super) struct ProgressiveGlobalKv {
    logical_context: usize,
    initial_context: usize,
    physical_context: usize,
    policy: ProgressiveKvRuntimePolicy,
    kv_format: RelativeKvFormat,
    buffers: Vec<Option<DeviceBuffer>>,
    visits: Vec<Visit>,
}

/// Telemetry receipt from a progressive global KV resize or contraction.
#[derive(Clone, Copy, Debug)]
pub(super) struct ProgressiveResizeReceipt {
    pub(super) old_context: usize,
    pub(super) new_context: usize,
    pub(super) old_bytes: u64,
    pub(super) new_bytes: u64,
    pub(super) global_visits: usize,
    pub(super) min_free_bytes: u64,
}

pub(in crate::family::inkling2) struct Row<'a> {
    pub query: &'a [f32],
    pub key: &'a [f32],
    pub value: &'a [f32],
    pub relative: &'a [f32],
    pub sinks: &'a [f32],
    pub gates: &'a [f32],
}

pub(in crate::family::inkling2) struct OutputProjection<'a> {
    pub(super) weight: DeviceRange<'a>,
    pub(super) dtype: DenseDtype,
    pub(super) rows: usize,
}

pub(in crate::family::inkling2) struct History<'a> {
    pub position: usize,
    pub keys: &'a VecDeque<Arc<Vec<f32>>>,
    pub values: &'a VecDeque<Arc<Vec<f32>>>,
}

pub(in crate::family::inkling2) struct ResidentAttention {
    visits: Vec<Visit>,
    kv_transform: KvTransformMeta,
    arena: DeviceBuffer,
    /// Present only when opt-in `FIFI_PROGRESSIVE_KV=1` is armed and `logical_context > init`.
    progressive: RefCell<Option<ProgressiveGlobalKv>>,
    scratch_at: usize,
    split: Option<(usize, usize)>,
    local_workspace: Option<(usize, usize)>,
    projected_rows: Option<usize>,
    align_projected_input: bool,
    projection_headroom: u64,
    reserve_credit: u64,
    stream: DeviceStream,
    query_tiles: bool,
    state: RefCell<Runtime>,
    prefill: RefCell<Option<prefill::Workspace>>,
    /// The device buffers of finished prompt convolutions, kept for the next visit's.
    conv_pool: SetPool<prefill::ConvBuffers>,
    local_aux: RefCell<Option<local::AuxStore>>,
    resident: RefCell<Option<local::ResidentWorkspace>>,
    /// The MMQ GEMM state of prompt output projections.
    tensor_core: RefCell<crate::kernels::cuda::prefill::dense_chunk_gemm::PlaneGemm>,
}

struct Runtime {
    transfer: PinnedBuf,
    encoded: Vec<u8>,
    next_position: Vec<Option<usize>>,
    chained_projection_used: bool,
}

impl Plan {
    pub(in crate::family::inkling2) fn new(
        weights: &GgufTextWeights,
        spec: &TextSpec,
        config: Config,
    ) -> Result<Option<Self>, EngError> {
        let table_words = config
            .relative_dims
            .checked_mul(config.relative_extent)
            .ok_or_else(|| bad("CUDA relative attention table overflows"))?;
        let table_bytes = f32_bytes(table_words)?;
        let mut tables = Vec::new();
        for layer in 0..spec.stored_layers() {
            let table = weights.vec(
                &format!("model.llm.layers.{layer}.attn.rel_logits_proj.proj"),
                table_words,
            )?;
            extend_words(&mut tables, &table);
        }

        let hidden = spec.hidden_size as usize;
        let projected_rows = (Switch::ChainAttentionOutput.on()).then_some(hidden);
        let local_enabled = (1..=4096).contains(&hidden) && Switch::ChainLocalDecode.on();
        let kv_transform =
            KvTransformMeta::parse_env_for_head_dim(KV_HADAMARD_ENV, HEAD_DIM as u64, false)?;
        let progressive_policy = ProgressiveKvRuntimePolicy::from_env()?;
        let mut local_workspace = None::<(usize, usize)>;
        let mut visits = Vec::new();
        let mut global_slots = Vec::new();
        let mut cache_at = tables.len();
        let mut scratch_bytes = 0;
        let mut split_bytes = 0;
        for (visit_idx, visit) in spec.visits().into_iter().enumerate() {
            let Some(shape) = shape(spec, config, visit) else {
                return Ok(None);
            };
            let Some(
                [
                    out,
                    cache_bytes,
                    _,
                    status,
                    q,
                    k,
                    v,
                    relative,
                    _,
                    sinks,
                    gates,
                    pos,
                ],
            ) = shape.region_bytes()
            else {
                return Ok(None);
            };
            let splits = decode_splits(shape);
            if splits > 1 {
                split_bytes = split_bytes.max(
                    split_scratch_bytes(shape.query_heads, splits)
                        .ok_or_else(|| bad("CUDA relative attention split scratch overflows"))?,
                );
            }
            scratch_bytes =
                scratch_bytes.max(q + k + v + relative + sinks + gates + pos + status + out);
            if local_enabled && visit.attention == Attention::Local {
                let (device, host) = local::workspace(shape, projected_rows, hidden);
                let (old_device, old_host) = local_workspace.unwrap_or_default();
                local_workspace = Some((device.max(old_device), host.max(old_host)));
            }
            global_slots.push(visit.attention == Attention::Global);
            visits.push(Visit {
                shape,
                kv_format: RelativeKvFormat::F32,
                hadamard_sign_seed: (!kv_transform.is_none())
                    .then(|| kv_transform.layer_seed(visit_idx)),
                table_at: visit.weight_layer * table_bytes,
                table_bytes,
                cache_at,
                cache_bytes,
            });
            cache_at = cache_at
                .checked_add(cache_bytes)
                .and_then(|at| at.checked_add(cache_bytes))
                .ok_or_else(|| bad("CUDA relative attention cache overflows"))?;
        }
        if let Some(rows) = projected_rows {
            scratch_bytes = scratch_bytes
                .checked_add(f32_bytes(rows)?)
                .ok_or_else(|| bad("CUDA relative attention projection scratch overflows"))?;
        }
        let has_global = global_slots.iter().any(|&g| g);
        let progressive = has_global.then_some(progressive_policy);
        Ok(Some(Self {
            visits,
            global_slots,
            logical_context: config.context,
            kv_transform,
            progressive,
            tables,
            scratch_bytes,
            split_bytes,
            local_workspace,
            projected_rows,
        }))
    }

    fn arena_bytes_for(
        &self,
        kv_format: RelativeKvFormat,
        align_projected_input: bool,
    ) -> Result<usize, EngError> {
        self.arena_bytes_for_layout(kv_format, align_projected_input, true)
    }

    fn arena_bytes_for_layout(
        &self,
        kv_format: RelativeKvFormat,
        align_projected_input: bool,
        include_global_rings: bool,
    ) -> Result<usize, EngError> {
        let mut cache_at = self.tables.len();
        for (visit, &is_global) in self.visits.iter().zip(&self.global_slots) {
            if is_global && !include_global_rings {
                continue;
            }
            let [_, cache_bytes, ..] = visit
                .shape
                .region_bytes_for(kv_format)
                .ok_or_else(|| bad("CUDA relative attention cache overflows"))?;
            cache_at = cache_at
                .checked_add(cache_bytes)
                .and_then(|at| at.checked_add(cache_bytes))
                .ok_or_else(|| bad("CUDA relative attention cache overflows"))?;
        }
        let end = cache_at
            .checked_add(self.scratch_bytes)
            .and_then(|n| n.checked_add(if align_projected_input { 12 } else { 0 }))
            .ok_or_else(|| bad("CUDA relative attention arena overflows"))?;
        if self.split_bytes == 0 {
            Ok(end)
        } else {
            end.checked_next_multiple_of(16)
                .and_then(|at| at.checked_add(self.split_bytes))
                .ok_or_else(|| bad("CUDA relative attention split scratch overflows"))
        }
    }

    fn global_rings_bytes_for(
        &self,
        kv_format: RelativeKvFormat,
        capacity: usize,
    ) -> Result<usize, EngError> {
        let mut total = 0usize;
        for (visit, &is_global) in self.visits.iter().zip(&self.global_slots) {
            if !is_global {
                continue;
            }
            let mut shape = visit.shape;
            shape.capacity = capacity;
            let [_, cache_bytes, ..] = shape
                .region_bytes_for(kv_format)
                .ok_or_else(|| bad("CUDA progressive KV cache overflows"))?;
            total = total
                .checked_add(cache_bytes)
                .and_then(|t| t.checked_add(cache_bytes))
                .ok_or_else(|| bad("CUDA progressive KV total overflows"))?;
        }
        Ok(total)
    }

    fn apply_kv_format(&mut self, kv_format: RelativeKvFormat) -> Result<usize, EngError> {
        self.apply_kv_format_layout(kv_format, true)
    }

    fn apply_kv_format_layout(
        &mut self,
        kv_format: RelativeKvFormat,
        include_global_rings: bool,
    ) -> Result<usize, EngError> {
        let mut cache_at = self.tables.len();
        for (visit, &is_global) in self.visits.iter_mut().zip(&self.global_slots) {
            visit.kv_format = kv_format;
            if is_global && !include_global_rings {
                visit.cache_at = 0;
                visit.cache_bytes = 0;
                continue;
            }
            let [_, cache_bytes, ..] = visit
                .shape
                .region_bytes_for(kv_format)
                .ok_or_else(|| bad("CUDA relative attention cache overflows"))?;
            visit.cache_at = cache_at;
            visit.cache_bytes = cache_bytes;
            cache_at = cache_at
                .checked_add(cache_bytes)
                .and_then(|at| at.checked_add(cache_bytes))
                .ok_or_else(|| bad("CUDA relative attention cache overflows"))?;
        }
        Ok(cache_at)
    }

    /// Minimum free device bytes required to admit the smallest eligible KV format of this plan
    /// (matching [`select_kv_format`] plus a small alignment margin).
    pub(super) fn min_required_free_bytes(&self, charge_reserve: bool) -> Result<u64, EngError> {
        let align_projected_input = self.projected_rows.is_some() && Switch::DecodeSplit.on();
        let candidates = inkling_kv_candidates(self.kv_transform)?;
        let mut smallest = u64::MAX;
        for &fmt in &candidates {
            let b = self.arena_bytes_for(fmt, align_projected_input)? as u64;
            smallest = smallest.min(b);
        }
        if smallest == u64::MAX {
            return Ok(0);
        }
        let primary_headroom = state_headroom(if charge_reserve { smallest } else { 0 });
        let primary = smallest
            .saturating_add(primary_headroom)
            .max(VRAM_HEADROOM_BYTES);
        let fallback = if !charge_reserve {
            let fb_headroom = state_headroom(smallest).max(LONG_CONTEXT_WORKSPACE_FLOOR);
            smallest
                .saturating_add(fb_headroom)
                .max(LONG_CONTEXT_WORKSPACE_FLOOR)
        } else {
            primary
        };
        Ok(primary.min(fallback).saturating_add(32 << 20))
    }

    #[cfg(test)]
    pub(super) fn load(
        self,
        context: &CudaContext,
        charge_reserve: bool,
    ) -> Result<Option<ResidentAttention>, EngError> {
        Ok(self.try_load(context, charge_reserve)?.ok())
    }

    /// Like [`Self::load`], returning `Err(self)` when VRAM is insufficient so callers with
    /// opt-in physical MoE eviction can reclaim cold expert layers and retry cleanly.
    pub(super) fn try_load(
        self,
        context: &CudaContext,
        charge_reserve: bool,
    ) -> Result<Result<ResidentAttention, Self>, EngError> {
        self.try_load_with_progressive_default(context, charge_reserve, false)
    }

    /// Like [`Self::try_load`], resolving progressive global KV activation via the tri-state rule
    /// `env_override.unwrap_or(qualified_progressive_default)`.
    pub(super) fn try_load_with_progressive_default(
        mut self,
        context: &CudaContext,
        charge_reserve: bool,
        qualified_progressive_default: bool,
    ) -> Result<Result<ResidentAttention, Self>, EngError> {
        if self.visits.is_empty() {
            return Err(bad("CUDA attention requires at least one visit"));
        }
        let active_progressive = self.progressive.and_then(|policy| {
            policy
                .initial_physical_for(self.logical_context, qualified_progressive_default)
                .map(|init| (init, policy))
        });
        let before = context.memory_info()?.free as u64;
        // Keep status and the returned projection contiguous. Only the internal
        // attention row, consumed by the single-row weight kernel, needs padding.
        let align_projected_input = self.projected_rows.is_some() && Switch::DecodeSplit.on();
        let candidates = inkling_kv_candidates(self.kv_transform)?;
        let sizes: Vec<(RelativeKvFormat, usize)> = candidates
            .iter()
            .map(|&fmt| Ok((fmt, self.arena_bytes_for(fmt, align_projected_input)?)))
            .collect::<Result<_, EngError>>()?;
        let selected = match select_kv_format(before, charge_reserve, &sizes) {
            Some(sel) => Some(sel),
            None => {
                if let Some((init_ctx, _)) = active_progressive {
                    // When progressive KV is armed and the full logical ceiling would not fit
                    // before partial expert placement, admit using the smallest eligible format
                    // at the initial physical rung so short/medium sessions still get GPU KV.
                    let fmt = *candidates.last().unwrap_or(&RelativeKvFormat::Int8);
                    let base = self.arena_bytes_for_layout(fmt, align_projected_input, false)?;
                    let glob = self.global_rings_bytes_for(fmt, init_ctx)?;
                    select_kv_format(before, charge_reserve, &[(fmt, base.saturating_add(glob))])
                } else {
                    None
                }
            }
        };
        let Some((chosen_format, logical_or_selected_bytes, credit_reserve, min_headroom)) =
            selected
        else {
            let smallest = sizes.last().map_or(0, |&(_, b)| b);
            let spare = before.saturating_sub(state_headroom(if charge_reserve {
                smallest as u64
            } else {
                0
            }));
            eprintln!(
                "Inkling CUDA relative attention not admitted: needs {smallest} bytes, {spare} available"
            );
            return Ok(Err(self));
        };
        admit_relative_kv_hadamard(self.kv_transform, chosen_format)?;
        let (scratch_at, arena_bytes, progressive_state, global_bytes) =
            if let Some((init_ctx, policy)) = active_progressive {
                let scratch_at = self.apply_kv_format_layout(chosen_format, false)?;
                let arena_bytes =
                    self.arena_bytes_for_layout(chosen_format, align_projected_input, false)?;
                let mut buffers = Vec::with_capacity(self.visits.len());
                let mut prog_visits = self.visits.clone();
                let mut global_bytes = 0usize;
                for (slot, &is_global) in self.global_slots.iter().enumerate() {
                    if !is_global {
                        buffers.push(None);
                        continue;
                    }
                    let mut v = prog_visits[slot];
                    v.shape.capacity = init_ctx;
                    v.kv_format = chosen_format;
                    let [_, cache_bytes, ..] = v
                        .shape
                        .region_bytes_for(chosen_format)
                        .ok_or_else(|| bad("CUDA progressive KV cache overflows"))?;
                    v.cache_at = 0;
                    v.cache_bytes = cache_bytes;
                    let ring_bytes = cache_bytes
                        .checked_mul(2)
                        .ok_or_else(|| bad("CUDA progressive KV ring overflows"))?;
                    buffers.push(Some(context.allocate(ring_bytes)?));
                    prog_visits[slot] = v;
                    global_bytes = global_bytes.saturating_add(ring_bytes);
                }
                let state = ProgressiveGlobalKv {
                    logical_context: self.logical_context,
                    initial_context: init_ctx,
                    physical_context: init_ctx,
                    policy,
                    kv_format: chosen_format,
                    buffers,
                    visits: prog_visits,
                };
                (scratch_at, arena_bytes, Some(state), global_bytes)
            } else {
                let scratch_at = self.apply_kv_format(chosen_format)?;
                (scratch_at, logical_or_selected_bytes, None, 0usize)
            };
        let bytes = arena_bytes.saturating_add(global_bytes);
        let proposed_credit = if credit_reserve { bytes as u64 } else { 0 };
        let arena = context.allocate(arena_bytes)?;
        let after = context.memory_info()?.free as u64;
        let device_bytes = before.saturating_sub(after);
        // Only this allocation's requested bytes count against the reserve.
        // CUDA padding still consumes the physical free-memory margin.
        let credit = device_bytes.min(proposed_credit);
        let projection_headroom = state_headroom(credit).max(min_headroom);
        if after < projection_headroom {
            eprintln!(
                "Inkling CUDA relative attention not admitted after device allocation rounding"
            );
            return Ok(Err(self));
        }
        let stream = context.stream()?;
        arena.write_at(&stream, 0, &self.tables)?;
        let transfer = context.pinned_buf(self.scratch_bytes)?;
        if credit_reserve {
            let free = context.memory_info()?.free as u64;
            if free < projection_headroom {
                eprintln!("Inkling CUDA relative attention not admitted after staging setup");
                return Ok(Err(self));
            }
            eprintln!(
                "Inkling CUDA relative attention reserve: before {before}, allocated {device_bytes}, credited {credit}, free {free}, projection floor {projection_headroom} bytes"
            );
        }
        let next_position = vec![None; self.visits.len()];
        eprintln!(
            "Inkling CUDA relative attention admitted {} visits, {} device bytes (kv={}, tx={})",
            self.visits.len(),
            bytes,
            chosen_format.name(),
            self.kv_transform.tag(),
        );
        if let Some(ref prog) = progressive_state {
            let fixed_bytes = self.arena_bytes_for(chosen_format, align_projected_input)?;
            let saved_bytes = fixed_bytes.saturating_sub(bytes);
            let global_visits = prog.buffers.iter().filter(|b| b.is_some()).count();
            let activation = if prog.policy.env_override.is_some() {
                "explicit-env"
            } else {
                "qualified-default"
            };
            eprintln!(
                "Inkling CUDA progressive KV {}",
                serde_json::json!({
                    "activation": activation,
                    "logical_context": prog.logical_context,
                    "physical_context": prog.physical_context,
                    "kv_format": chosen_format.name(),
                    "global_visits": global_visits,
                    "arena_bytes": arena_bytes,
                    "global_kv_bytes": global_bytes,
                    "total_kv_bytes": bytes,
                    "fixed_ceiling_bytes": fixed_bytes,
                    "saved_vs_fixed_bytes": saved_bytes,
                    "step_tokens": prog.policy.step_tokens,
                    "contract_on_reset": prog.policy.contract_on_reset,
                })
            );
        }
        let split = (self.split_bytes > 0).then(|| {
            let at = (scratch_at + self.scratch_bytes + if align_projected_input { 12 } else { 0 })
                .next_multiple_of(16);
            (at, self.split_bytes)
        });
        Ok(Ok(ResidentAttention {
            visits: self.visits,
            kv_transform: self.kv_transform,
            arena,
            progressive: RefCell::new(progressive_state),
            scratch_at,
            split,
            local_workspace: self.local_workspace,
            projected_rows: self.projected_rows,
            align_projected_input,
            projection_headroom,
            reserve_credit: credit,
            stream,
            query_tiles: self.projected_rows.is_some() && prefill::query_tiles_enabled(context),
            prefill: RefCell::default(),
            conv_pool: SetPool::new(prefill::CONV_POOL),
            local_aux: RefCell::default(),
            resident: RefCell::default(),
            tensor_core: RefCell::default(),
            state: RefCell::new(Runtime {
                transfer,
                encoded: Vec::with_capacity(self.scratch_bytes),
                next_position,
                chained_projection_used: false,
            }),
        }))
    }
}

fn shape(spec: &TextSpec, config: Config, visit: LayerVisit) -> Option<RelativeAttentionShape> {
    let (query_heads, kv_heads, width, capacity) = match visit.attention {
        Attention::Local => (
            spec.swa_num_attention_heads,
            spec.swa_num_key_value_heads,
            spec.swa_head_dim,
            config.context.min(spec.sliding_window_size as usize),
        ),
        Attention::Global => (
            spec.num_attention_heads,
            spec.num_key_value_heads,
            spec.head_dim,
            config.context,
        ),
    };
    (width == HEAD_DIM as u64).then_some(RelativeAttentionShape {
        query_heads: query_heads as usize,
        kv_heads: kv_heads as usize,
        relative_dims: config.relative_dims,
        relative_extent: config.relative_extent,
        capacity,
    })
}

impl ResidentAttention {
    pub(super) fn projection_headroom(&self) -> u64 {
        self.projection_headroom
    }

    pub(in crate::family::inkling2) fn reserve_credit(&self) -> u64 {
        self.reserve_credit
    }

    /// Resident KV bytes per global context position across all global visits, derived directly
    /// from the active [`RelativeKvFormat`] allocations.
    pub(super) fn kv_bytes_per_global_position(&self, spec: &TextSpec) -> u64 {
        let visit_spec = spec.visits();
        let prog = self.progressive.borrow();
        let visits: &[Visit] = prog.as_ref().map_or(&self.visits, |p| &p.visits);
        let sum = |global_only: bool| -> u64 {
            visits
                .iter()
                .zip(visit_spec.iter())
                .filter(|(_, meta)| !global_only || meta.attention == Attention::Global)
                .map(|(v, _)| {
                    let cap = (v.shape.capacity as u64).max(1);
                    (v.cache_bytes as u64).saturating_mul(2) / cap
                })
                .sum()
        };
        let global = sum(true);
        if global > 0 { global } else { sum(false) }
    }

    /// Returns the active [`Visit`] metadata for `slot`, reflecting the live physical capacity
    /// for global visits when progressive KV is armed.
    fn visit_at(&self, slot: usize) -> Visit {
        let prog = self.progressive.borrow();
        if let Some(ref p) = *prog
            && p.buffers.get(slot).is_some_and(Option::is_some)
        {
            return p.visits[slot];
        }
        self.visits[slot]
    }

    fn visit_and_kv_buf<'a>(
        &'a self,
        prog: &'a Option<ProgressiveGlobalKv>,
        slot: usize,
    ) -> Result<(Visit, &'a DeviceBuffer), EngError> {
        if let Some(p) = prog
            && let Some(Some(buf)) = p.buffers.get(slot)
        {
            return Ok((p.visits[slot], buf));
        }
        let visit = *self
            .visits
            .get(slot)
            .ok_or_else(|| bad("unknown visit slot"))?;
        Ok((visit, &self.arena))
    }

    /// Returns `(target_context, delta_bytes, max_single_visit_bytes)` if progressive global KV
    /// must grow to cover `needed_tokens`, or `None` when progressive KV is off or already large
    /// enough.
    pub(super) fn progressive_growth_plan(
        &self,
        needed_tokens: usize,
    ) -> Result<Option<(usize, u64, u64)>, EngError> {
        let prog = self.progressive.borrow();
        let Some(ref p) = *prog else {
            return Ok(None);
        };
        let Some(target) =
            p.policy
                .next_rung_for(p.physical_context, needed_tokens, p.logical_context)?
        else {
            return Ok(None);
        };
        let mut old_total = 0u64;
        let mut new_total = 0u64;
        let mut max_visit = 0u64;
        for (slot, buf) in p.buffers.iter().enumerate() {
            if buf.is_none() {
                continue;
            }
            old_total = old_total.saturating_add((p.visits[slot].cache_bytes as u64) * 2);
            let mut next_shape = p.visits[slot].shape;
            next_shape.capacity = target;
            let [_, new_cache_bytes, ..] = next_shape
                .region_bytes_for(p.kv_format)
                .ok_or_else(|| bad("CUDA progressive KV growth overflows"))?;
            let ring_bytes = (new_cache_bytes as u64).saturating_mul(2);
            new_total = new_total.saturating_add(ring_bytes);
            max_visit = max_visit.max(ring_bytes);
        }
        Ok(Some((
            target,
            new_total.saturating_sub(old_total),
            max_visit,
        )))
    }

    /// Whether progressive KV should contract back to its initial physical rung on empty reset.
    pub(super) fn should_contract_on_reset(&self) -> bool {
        let prog = self.progressive.borrow();
        prog.as_ref()
            .is_some_and(|p| p.policy.contract_on_reset && p.physical_context > p.initial_context)
    }

    /// Grows global KV rings visit-by-visit to `target_context` using bit-exact D2D copies of
    /// `[0..populated_tokens]`. Temporary peak VRAM is bounded to one global visit's ring.
    /// If any allocation or headroom floor fails, rolls back all upgraded visits to `old_context`.
    pub(super) fn resize_global_kv(
        &self,
        context: &CudaContext,
        target_context: usize,
        populated_tokens: usize,
        min_free_floor: u64,
    ) -> Result<ProgressiveResizeReceipt, EngError> {
        let mut prog_guard = self.progressive.borrow_mut();
        let Some(ref mut p) = *prog_guard else {
            return Err(bad("progressive KV resize requested while disabled"));
        };
        let old_context = p.physical_context;
        if target_context == old_context {
            let cur_bytes: u64 = p
                .buffers
                .iter()
                .enumerate()
                .filter(|(_, b)| b.is_some())
                .map(|(s, _)| (p.visits[s].cache_bytes as u64) * 2)
                .sum();
            let free = context.memory_info()?.free as u64;
            return Ok(ProgressiveResizeReceipt {
                old_context,
                new_context: target_context,
                old_bytes: cur_bytes,
                new_bytes: cur_bytes,
                global_visits: p.buffers.iter().filter(|b| b.is_some()).count(),
                min_free_bytes: free,
            });
        }
        if populated_tokens > target_context {
            return Err(bad(format!(
                "progressive KV resize populated_tokens {populated_tokens} exceeds target {target_context}"
            )));
        }
        self.stream.synchronize()?;
        let cursors: Vec<Option<usize>> = self.state.borrow().next_position.clone();
        let old_bytes: u64 = p
            .buffers
            .iter()
            .enumerate()
            .filter(|(_, b)| b.is_some())
            .map(|(s, _)| (p.visits[s].cache_bytes as u64) * 2)
            .sum();
        let global_slots: Vec<usize> = p
            .buffers
            .iter()
            .enumerate()
            .filter_map(|(s, b)| b.is_some().then_some(s))
            .collect();
        let mut min_free_bytes = context.memory_info()?.free as u64;
        let mut upgraded: Vec<(usize, usize)> = Vec::with_capacity(global_slots.len());
        let mut failure: Option<EngError> = None;

        for &slot in &global_slots {
            let live_rows = cursors
                .get(slot)
                .copied()
                .flatten()
                .map_or(0, |c| c.min(populated_tokens).min(old_context));
            let old_visit = p.visits[slot];
            let mut new_shape = old_visit.shape;
            new_shape.capacity = target_context;
            let [_, new_cache_bytes, ..] = new_shape
                .region_bytes_for(p.kv_format)
                .ok_or_else(|| bad("CUDA progressive KV target overflows"))?;
            let ring_bytes = new_cache_bytes
                .checked_mul(2)
                .ok_or_else(|| bad("CUDA progressive KV ring overflows"))?;
            let free_now = context.memory_info()?.free as u64;
            if free_now < (ring_bytes as u64).saturating_add(min_free_floor) {
                failure = Some(bad(format!(
                    "progressive KV grow {old_context}->{target_context} insufficient headroom at visit {slot}: need {:.1} MiB + floor {:.1} MiB, free {:.1} MiB",
                    ring_bytes as f64 / (1024.0 * 1024.0),
                    min_free_floor as f64 / (1024.0 * 1024.0),
                    free_now as f64 / (1024.0 * 1024.0),
                )));
                break;
            }
            let new_buf = match context.allocate(ring_bytes) {
                Ok(buf) => buf,
                Err(err) => {
                    failure = Some(err);
                    break;
                }
            };
            min_free_bytes = min_free_bytes.min(context.memory_info()?.free as u64);
            let old_buf = p.buffers[slot]
                .as_ref()
                .ok_or_else(|| bad("progressive KV missing global buffer"))?;
            let copy_res = (|| -> Result<(), EngError> {
                p.kv_format.copy_ring_plane_d2d(
                    context,
                    &self.stream,
                    old_buf,
                    0,
                    old_context,
                    &new_buf,
                    0,
                    target_context,
                    old_visit.shape.kv_heads,
                    live_rows,
                )?;
                p.kv_format.copy_ring_plane_d2d(
                    context,
                    &self.stream,
                    old_buf,
                    old_visit.cache_bytes,
                    old_context,
                    &new_buf,
                    new_cache_bytes,
                    target_context,
                    old_visit.shape.kv_heads,
                    live_rows,
                )?;
                self.stream.synchronize()
            })();
            if let Err(err) = copy_res {
                drop(new_buf);
                failure = Some(err);
                break;
            }
            // Swap in the new buffer and immediately drop the old ring so peak temporary VRAM
            // never exceeds one global visit's ring.
            p.buffers[slot] = Some(new_buf);
            p.visits[slot].shape = new_shape;
            p.visits[slot].cache_bytes = new_cache_bytes;
            upgraded.push((slot, live_rows));
        }

        if let Some(err) = failure {
            // Atomic rollback: restore already-upgraded visits back to `old_context`.
            for (slot, live_rows) in upgraded {
                let cur_visit = p.visits[slot];
                let mut old_shape = cur_visit.shape;
                old_shape.capacity = old_context;
                if let Some([_, old_cache_bytes, ..]) = old_shape.region_bytes_for(p.kv_format)
                    && let Ok(restored) = context.allocate(old_cache_bytes * 2)
                {
                    if let Some(cur_buf) = p.buffers[slot].as_ref() {
                        let _ = p.kv_format.copy_ring_plane_d2d(
                            context,
                            &self.stream,
                            cur_buf,
                            0,
                            target_context,
                            &restored,
                            0,
                            old_context,
                            old_shape.kv_heads,
                            live_rows,
                        );
                        let _ = p.kv_format.copy_ring_plane_d2d(
                            context,
                            &self.stream,
                            cur_buf,
                            cur_visit.cache_bytes,
                            target_context,
                            &restored,
                            old_cache_bytes,
                            old_context,
                            old_shape.kv_heads,
                            live_rows,
                        );
                        let _ = self.stream.synchronize();
                    }
                    p.buffers[slot] = Some(restored);
                    p.visits[slot].shape = old_shape;
                    p.visits[slot].cache_bytes = old_cache_bytes;
                }
            }
            return Err(err);
        }

        p.physical_context = target_context;
        let new_bytes: u64 = global_slots
            .iter()
            .map(|&s| (p.visits[s].cache_bytes as u64) * 2)
            .sum();
        Ok(ProgressiveResizeReceipt {
            old_context,
            new_context: target_context,
            old_bytes,
            new_bytes,
            global_visits: global_slots.len(),
            min_free_bytes,
        })
    }

    /// Contracts global KV rings back to `initial_context` on an empty sequence reset, dropping
    /// large buffers before allocating small ones so zero temporary VRAM spike occurs.
    pub(super) fn contract_global_kv_to_initial(
        &self,
        context: &CudaContext,
    ) -> Result<Option<ProgressiveResizeReceipt>, EngError> {
        let mut prog_guard = self.progressive.borrow_mut();
        let Some(ref mut p) = *prog_guard else {
            return Ok(None);
        };
        if !p.policy.contract_on_reset || p.physical_context <= p.initial_context {
            return Ok(None);
        }
        self.stream.synchronize()?;
        let old_context = p.physical_context;
        let target_context = p.initial_context;
        let global_slots: Vec<usize> = p
            .buffers
            .iter()
            .enumerate()
            .filter_map(|(s, b)| b.is_some().then_some(s))
            .collect();
        let old_bytes: u64 = global_slots
            .iter()
            .map(|&s| (p.visits[s].cache_bytes as u64) * 2)
            .sum();
        // Drop every large ring first so freed VRAM is immediately available.
        for &slot in &global_slots {
            p.buffers[slot] = None;
        }
        let mut new_bytes = 0u64;
        for &slot in &global_slots {
            let mut init_shape = p.visits[slot].shape;
            init_shape.capacity = target_context;
            let [_, init_cache_bytes, ..] = init_shape
                .region_bytes_for(p.kv_format)
                .ok_or_else(|| bad("CUDA progressive KV contraction overflows"))?;
            let ring_bytes = init_cache_bytes * 2;
            p.buffers[slot] = Some(context.allocate(ring_bytes)?);
            p.visits[slot].shape = init_shape;
            p.visits[slot].cache_bytes = init_cache_bytes;
            new_bytes = new_bytes.saturating_add(ring_bytes as u64);
        }
        p.physical_context = target_context;
        self.state.borrow_mut().next_position.fill(None);
        let free = context.memory_info()?.free as u64;
        Ok(Some(ProgressiveResizeReceipt {
            old_context,
            new_context: target_context,
            old_bytes,
            new_bytes,
            global_visits: global_slots.len(),
            min_free_bytes: free,
        }))
    }

    /// The geometry of a visit slot; `None` for an unknown slot.
    pub(super) fn local_shape(&self, slot: usize) -> Option<LocalShape> {
        let visit = self.visits.get(slot)?;
        Some(LocalShape {
            query_heads: visit.shape.query_heads,
            kv_heads: visit.shape.kv_heads,
            relative_dims: visit.shape.relative_dims,
        })
    }

    /// The taps of every local short convolution, fixed by the prep kernel.
    pub(super) fn local_taps(&self) -> usize {
        crate::kernels::cuda::resident::relative_prep::PrepShape::TAPS
    }

    pub(super) fn projected_rows(&self) -> Option<usize> {
        self.projected_rows
    }

    pub(in crate::family::inkling2) fn stream(&self) -> &DeviceStream {
        &self.stream
    }

    pub(in crate::family::inkling2) fn invalidate(&self) {
        self.state.borrow_mut().next_position.fill(None);
        if let Some(aux) = self.local_aux.borrow_mut().as_mut() {
            aux.invalidate();
        }
    }

    pub(in crate::family::inkling2) fn snapshot_kv_format(
        &self,
    ) -> (crate::family::kv_format::KvFormat, KvTransformMeta) {
        let fmt = self
            .visits
            .first()
            .map_or(crate::family::kv_format::KvFormat::F32, |v| {
                v.kv_format.kv_format()
            });
        (fmt, self.kv_transform)
    }

    pub(in crate::family::inkling2) fn read_ring_raw_range(
        &self,
        slot: usize,
        position: usize,
        first_pos: usize,
        count: usize,
        k_out: &mut [u8],
        v_out: &mut [u8],
    ) -> Result<(), EngError> {
        let prog = self.progressive.borrow();
        let (visit, kv_buf) = self.visit_and_kv_buf(&prog, slot)?;
        let cap = visit.shape.capacity;
        let h = visit.shape.kv_heads;
        visit.kv_format.download_ring_raw_range(
            &self.stream,
            kv_buf,
            visit.cache_at,
            cap,
            h,
            position,
            first_pos,
            count,
            k_out,
        )?;
        visit.kv_format.download_ring_raw_range(
            &self.stream,
            kv_buf,
            visit.cache_at + visit.cache_bytes,
            cap,
            h,
            position,
            first_pos,
            count,
            v_out,
        )
    }

    pub(in crate::family::inkling2) fn write_ring_raw_slice(
        &self,
        slot: usize,
        first_pos: usize,
        count: usize,
        is_value: bool,
        src: &[u8],
    ) -> Result<(), EngError> {
        let prog = self.progressive.borrow();
        let (visit, kv_buf) = self.visit_and_kv_buf(&prog, slot)?;
        let base = if is_value {
            visit.cache_at + visit.cache_bytes
        } else {
            visit.cache_at
        };
        visit.kv_format.upload_ring_raw_slice(
            &self.stream,
            kv_buf,
            base,
            visit.shape.capacity,
            visit.shape.kv_heads,
            first_pos,
            count,
            src,
        )
    }

    pub(in crate::family::inkling2) fn set_restored_cursors(&self, position: usize) {
        self.invalidate();
        self.state
            .borrow_mut()
            .next_position
            .fill((position > 0).then_some(position));
    }

    pub(in crate::family::inkling2) fn all_cursors_at(&self, pos: usize) -> bool {
        let st = self.state.borrow();
        !st.next_position.is_empty() && st.next_position.iter().all(|c| *c == Some(pos))
    }

    pub(in crate::family::inkling2) fn with_device_ring_visits<T>(
        &self,
        visit_specs: &[LayerVisit],
        f: impl FnOnce(
            &[crate::family::session_park::DeviceRingVisit<'_>],
            &'static str,
        ) -> Result<T, EngError>,
    ) -> Result<T, EngError> {
        use crate::family::session_park::{AttentionVisitKind, DeviceRingVisit};
        let prog = self.progressive.borrow();
        let mut ring_visits = Vec::with_capacity(visit_specs.len());
        let mut fmt_tag = "f16";
        for (slot, spec) in visit_specs.iter().enumerate() {
            let (visit, kv_buf) = self.visit_and_kv_buf(&prog, slot)?;
            fmt_tag = visit.kv_format.name();
            let kind = match spec.attention {
                Attention::Global => AttentionVisitKind::Global,
                Attention::Local => AttentionVisitKind::LocalWindow {
                    window_rows: visit.shape.capacity,
                },
            };
            ring_visits.push(DeviceRingVisit {
                kind,
                buf: kv_buf,
                k_base: visit.cache_at,
                v_base: visit.cache_at + visit.cache_bytes,
                capacity: visit.shape.capacity,
                layout: visit.kv_format.park_plane_layout(visit.shape.kv_heads),
            });
        }
        f(&ring_visits, fmt_tag)
    }

    /// [`Self::download_ring`] behind this attention's own stream, which appends the rows of a
    /// device prompt visit.
    #[allow(clippy::type_complexity)]
    pub(in crate::family::inkling2) fn download_prompt_ring(
        &self,
        slot: usize,
        position: usize,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), EngError> {
        self.download_ring(&self.stream, slot, position)
    }

    /// The K and V rows of one visit's ring at `position`, oldest last, read behind the work
    /// queued on `stream`, which must be the stream that appended the rows. Only explicit host
    /// events call it; a chain token keeps these rows on the device.
    #[allow(clippy::type_complexity)]
    pub(in crate::family::inkling2) fn download_ring(
        &self,
        stream: &DeviceStream,
        slot: usize,
        position: usize,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), EngError> {
        let prog = self.progressive.borrow();
        let (visit, kv_buf) = self.visit_and_kv_buf(&prog, slot)?;
        let capacity = visit.shape.capacity;
        let first = position.saturating_sub(capacity);
        let rows = position - first;
        let splits = ring_splits(first % capacity, rows, capacity);
        let mut planes = Vec::with_capacity(2);
        for plane in 0..2 {
            let base = visit.cache_at + plane * visit.cache_bytes;
            planes.push(visit.kv_format.download_ring_plane_transformed(
                stream,
                kv_buf,
                base,
                capacity,
                visit.shape.kv_heads,
                splits,
                rows,
                visit.hadamard_sign_seed,
            )?);
            debug_assert_eq!(planes[plane].len(), rows);
        }
        let [keys, values]: [Vec<Vec<f32>>; 2] = planes.try_into().unwrap();
        Ok((keys, values))
    }

    pub(in crate::family::inkling2) fn step(
        &self,
        context: &CudaContext,
        state_slot: usize,
        row: Row<'_>,
        history: History<'_>,
        projection: Option<OutputProjection<'_>>,
    ) -> Result<Vec<f32>, EngError> {
        let position = i32::try_from(history.position)
            .ok()
            .filter(|&position| position <= POS_MAX)
            .ok_or_else(|| bad("CUDA relative attention position overflows"))?;
        let prog = self.progressive.borrow();
        let (visit, kv_buf) = self.visit_and_kv_buf(&prog, state_slot)?;
        self.invalidate_local_aux(state_slot);
        let mut state = self.state.borrow_mut();
        // The kernel can publish a cache row even when its output or a
        // later transfer fails. Leave this cursor unknown until completion.
        let device_cursor = state.next_position[state_slot].take();
        self.restore_rows_into(visit, kv_buf, &history, device_cursor, &mut state.encoded)?;

        let ordered = row.encode(visit.shape, position, &mut state.encoded)?;
        let input_bytes = state.encoded.len();
        let attention_bytes = f32_bytes(row.query.len())?;
        let output_rows = projection.as_ref().map_or(row.query.len(), |p| p.rows);
        let output_bytes = f32_bytes(output_rows)?;
        let Runtime {
            transfer, encoded, ..
        } = &mut *state;
        transfer.write(0, encoded)?;
        let [q, k, v, relative, sinks, gates, pos, status] =
            ordered.map(|offset| offset + self.scratch_at);
        let out = self.scratch_at + input_bytes;
        // Put the final result immediately after the status word for one readback.
        let chained = projection.is_some();
        let attention_at = out + if chained { output_bytes } else { 0 };
        let attention_at = if chained && self.align_projected_input {
            attention_at.next_multiple_of(16)
        } else {
            attention_at
        };
        let attention_out = self.arena.range(attention_at, attention_bytes)?;
        let call = RelativeAttentionCall {
            shape: visit.shape,
            kv_format: visit.kv_format,
            hadamard_sign_seed: visit.hadamard_sign_seed,
            q: self.arena.range(q, k - q)?,
            k: self.arena.range(k, v - k)?,
            v: self.arena.range(v, relative - v)?,
            relative: self.arena.range(relative, sinks - relative)?,
            table: self.arena.range(visit.table_at, visit.table_bytes)?,
            sinks: self.arena.range(sinks, gates - sinks)?,
            gates: self.arena.range(gates, pos - gates)?,
            pos: self.arena.range(pos, size_of::<u32>())?,
            status: self.arena.range(status, size_of::<u32>())?,
            out: attention_out,
            k_cache: kv_buf.range(visit.cache_at, visit.cache_bytes)?,
            v_cache: kv_buf.range(visit.cache_at + visit.cache_bytes, visit.cache_bytes)?,
        };
        let queued = (|| {
            context.copy_from_pinned(
                &self.stream,
                transfer,
                0,
                self.arena.range(self.scratch_at, input_bytes)?,
            )?;
            let splits = decode_splits(visit.shape);
            match (splits > 1, self.split) {
                (true, Some((at, bytes))) => context.relative_attention_split(
                    &self.stream,
                    call,
                    self.arena.range(at, bytes)?,
                    splits,
                )?,
                _ => context.relative_attention(&self.stream, call)?,
            }
            if let Some(projection) = projection {
                context.dense_gemv(
                    &self.stream,
                    DenseGemvCall {
                        shape: DenseGemvShape::packed(1, projection.rows, row.query.len()),
                        dtype: projection.dtype,
                        w: projection.weight,
                        x: attention_out,
                        y: self.arena.range(out, output_bytes)?,
                    },
                )?;
            }
            context.copy_to_pinned(
                &self.stream,
                self.arena.range(status, size_of::<u32>() + output_bytes)?,
                transfer,
                0,
            )
        })();
        // Finish any accepted transfer before shared staging can be used again.
        let complete = transfer.synchronize(&self.stream);
        queued?;
        complete?;
        let mut health = [0; size_of::<u32>()];
        transfer.read(0, &mut health)?;
        if u32::from_ne_bytes(health) != 0 {
            return Err(bad("invalid CUDA relative attention state"));
        }
        let mut result = vec![0.0; output_rows];
        transfer.read_f32(size_of::<u32>(), &mut result)?;
        if !result.iter().all(|v| v.is_finite()) {
            return Err(bad(
                "non-finite CUDA relative attention or projection output",
            ));
        }
        state.next_position[state_slot] = Some(history.position + 1);
        if chained {
            state.mark_chained_projection();
        }
        Ok(result)
    }

    fn restore_rows(
        &self,
        slot: usize,
        history: &History<'_>,
        device_cursor: Option<usize>,
        bytes: &mut Vec<u8>,
    ) -> Result<(), EngError> {
        let prog = self.progressive.borrow();
        let (visit, kv_buf) = self.visit_and_kv_buf(&prog, slot)?;
        self.restore_rows_into(visit, kv_buf, history, device_cursor, bytes)
    }

    fn restore_rows_into(
        &self,
        visit: Visit,
        kv_buf: &DeviceBuffer,
        history: &History<'_>,
        device_cursor: Option<usize>,
        bytes: &mut Vec<u8>,
    ) -> Result<(), EngError> {
        let capacity = visit.shape.capacity;
        let upload = upload_rows(history.position, device_cursor, capacity);
        if upload.is_empty() {
            return Ok(());
        }
        let splits = ring_splits(upload.start % capacity, upload.len(), capacity);
        let skip = history.position - upload.end;
        let rewind = device_cursor.is_some_and(|cursor| cursor > history.position);
        for (plane, values) in [history.keys, history.values].into_iter().enumerate() {
            if values.len() < skip + upload.len() {
                return Err(bad("missing host rows for CUDA relative attention restore"));
            }
            let base = visit.cache_at + plane * visit.cache_bytes;
            visit.kv_format.upload_ring_plane_transformed(
                &self.stream,
                kv_buf,
                base,
                capacity,
                visit.shape.kv_heads,
                splits,
                values
                    .iter()
                    .skip(skip)
                    .take(upload.len())
                    .rev()
                    .map(|row| row.as_slice()),
                rewind,
                bytes,
                visit.hadamard_sign_seed,
            )?;
        }
        Ok(())
    }
}

impl Runtime {
    fn mark_chained_projection(&mut self) {
        if !self.chained_projection_used {
            eprintln!("Inkling CUDA used chained relative attention output projection");
            self.chained_projection_used = true;
        }
    }
}

impl Row<'_> {
    fn encode(
        &self,
        shape: RelativeAttentionShape,
        position: i32,
        bytes: &mut Vec<u8>,
    ) -> Result<[usize; 8], EngError> {
        bytes.clear();
        let offsets = self.append_inputs(shape, position, bytes, ([false; 6], false))?;
        bytes.extend_from_slice(&0_u32.to_ne_bytes());
        Ok(offsets)
    }

    /// The bytes of the row's six input slots: none for a slot marked `resident`. With
    /// `device_kv` an empty K or V row is a zero slot the device's K/V preparation fills.
    fn input_sizes(
        &self,
        shape: RelativeAttentionShape,
        (resident, device_kv): ([bool; 6], bool),
    ) -> Result<InputSlots<'_>, EngError> {
        let slices = [
            self.query,
            self.key,
            self.value,
            self.relative,
            self.sinks,
            self.gates,
        ];
        let q = shape.query_heads * HEAD_DIM;
        let kv = shape.kv_heads * HEAD_DIM;
        let mut sizes = [
            q,
            kv,
            kv,
            shape.query_heads * shape.relative_dims,
            shape.query_heads,
            q,
        ];
        for (size, resident) in sizes.iter_mut().zip(resident) {
            if resident {
                *size = 0;
            }
        }
        let filled =
            std::array::from_fn(|i| device_kv && (i == 1 || i == 2) && slices[i].is_empty());
        if (0..6).any(|i| slices[i].len() != sizes[i] && !filled[i]) {
            return Err(bad("incorrect CUDA relative attention input shape"));
        }
        Ok((slices, sizes.map(|words| words * size_of::<f32>()), filled))
    }

    /// Appends the row's host inputs (see [`Self::input_sizes`]) and its position.
    fn append_inputs(
        &self,
        shape: RelativeAttentionShape,
        position: i32,
        bytes: &mut Vec<u8>,
        slots: ([bool; 6], bool),
    ) -> Result<[usize; 8], EngError> {
        let (slices, sizes, filled) = self.input_sizes(shape, slots)?;
        let mut offsets = [0; 8];
        for i in 0..6 {
            offsets[i] = bytes.len();
            if filled[i] {
                bytes.resize(bytes.len() + sizes[i], 0);
            } else {
                extend_words(bytes, slices[i]);
            }
        }
        offsets[6] = bytes.len();
        bytes.extend_from_slice(&position.to_ne_bytes());
        offsets[7] = bytes.len();
        Ok(offsets)
    }

    /// The offsets [`Self::append_inputs`] would give a row at byte `at`, for a row the
    /// device fills whole: every slot is resident or a K/V slot its preparation writes, and the
    /// preparation writes the position too. `None` when the row has host bytes.
    fn device_offsets(
        &self,
        shape: RelativeAttentionShape,
        at: usize,
        resident: [bool; 6],
    ) -> Result<Option<[usize; 8]>, EngError> {
        let (_, sizes, filled) = self.input_sizes(shape, (resident, true))?;
        if (0..6).any(|i| sizes[i] != 0 && !filled[i]) {
            return Ok(None);
        }
        let mut offsets = [0; 8];
        let mut end = at;
        for (offset, size) in offsets.iter_mut().zip(sizes) {
            *offset = end;
            end += size;
        }
        offsets[6] = end;
        offsets[7] = end + size_of::<i32>();
        Ok(Some(offsets))
    }
}

/// A row's six input slots ([`Row::input_sizes`]): the host values, the bytes each takes in the
/// upload, and whether the device's K/V preparation fills it.
type InputSlots<'a> = ([&'a [f32]; 6], [usize; 6], [bool; 6]);

/// Minimum free VRAM kept after crediting the 3 GiB state reserve for a long-context ring,
/// leaving room for 512-row prefill workspaces (~450 MiB).
const LONG_CONTEXT_WORKSPACE_FLOOR: u64 = 768 * 1024 * 1024;

#[cfg(test)]
pub(in crate::family::inkling2) use crate::kernels::cuda::resident::relative_attention::with_kv_dtype_for_test;
/// Picks the first `(format, bytes)` that fits in `before` free VRAM. Pass 1 honors the requested
/// reserve policy (`VRAM_HEADROOM_BYTES` unless `charge_reserve` is set). If nothing fits and
/// `charge_reserve` was off, Pass 2 credits the state reserve while keeping at least
/// [`LONG_CONTEXT_WORKSPACE_FLOOR`] free for prefill workspaces.
fn select_kv_format(
    before: u64,
    charge_reserve: bool,
    candidates: &[(RelativeKvFormat, usize)],
) -> Option<(RelativeKvFormat, usize, bool, u64)> {
    if before >= VRAM_HEADROOM_BYTES {
        for &(fmt, bytes) in candidates {
            let headroom = state_headroom(if charge_reserve { bytes as u64 } else { 0 });
            if (bytes as u64) <= before.saturating_sub(headroom) {
                return Some((fmt, bytes, charge_reserve, 0));
            }
        }
    }
    if !charge_reserve && before >= LONG_CONTEXT_WORKSPACE_FLOOR {
        for &(fmt, bytes) in candidates {
            let headroom = state_headroom(bytes as u64).max(LONG_CONTEXT_WORKSPACE_FLOOR);
            if (bytes as u64) <= before.saturating_sub(headroom) {
                return Some((fmt, bytes, true, LONG_CONTEXT_WORKSPACE_FLOOR));
            }
        }
    }
    None
}

fn ring_splits(first_slot: usize, rows: usize, capacity: usize) -> [(usize, usize); 2] {
    let until_wrap = rows.min(capacity - first_slot);
    [(first_slot, until_wrap), (0, rows - until_wrap)]
}

fn extend_words(bytes: &mut Vec<u8>, words: &[f32]) {
    bytes.extend(words.iter().flat_map(|word| word.to_ne_bytes()));
}

fn f32_bytes(words: usize) -> Result<usize, EngError> {
    words
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| bad("CUDA relative attention byte count overflows"))
}

#[cfg(test)]
impl ResidentAttention {
    pub(in crate::family::inkling2) fn progressive_context_for_test(
        &self,
    ) -> Option<(usize, usize, usize)> {
        self.progressive
            .borrow()
            .as_ref()
            .map(|p| (p.initial_context, p.physical_context, p.logical_context))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_credit_preserves_workspace_headroom() {
        assert_eq!(state_headroom(0), VRAM_HEADROOM_BYTES);
        assert_eq!(state_headroom(32 << 20), VRAM_HEADROOM_BYTES - (32 << 20));
        assert_eq!(state_headroom(VRAM_HEADROOM_BYTES), DEVICE_HEADROOM);
    }

    #[test]
    fn auto_selects_narrower_kv_ring_when_free_vram_tightens() {
        assert_eq!(RelativeKvFormat::parse_override("auto"), Some(None));
        assert_eq!(
            RelativeKvFormat::parse_override("f32"),
            Some(Some(RelativeKvFormat::F32))
        );
        assert_eq!(
            RelativeKvFormat::parse_override("f16"),
            Some(Some(RelativeKvFormat::F16))
        );
        assert_eq!(
            RelativeKvFormat::parse_override("q8"),
            Some(Some(RelativeKvFormat::Int8))
        );
        assert_eq!(RelativeKvFormat::parse_override("bogus"), None);

        let gib = 1usize << 30;
        let sizes_256k = [
            (RelativeKvFormat::F32, 16 * gib),
            (RelativeKvFormat::F16, 8 * gib),
            (RelativeKvFormat::Int8, 4 * gib + (gib / 4)),
        ];
        // 14.7 GiB free (IQ1_M at 256K): F16 fits while keeping the full 3 GiB reserve.
        let picked = select_kv_format(14 * gib as u64 + 700 * (1 << 20), false, &sizes_256k);
        assert_eq!(picked, Some((RelativeKvFormat::F16, 8 * gib, false, 0)));
        // 5.2 GiB free (17 GiB quant at 256K): Int8 fits by crediting the state reserve.
        let picked = select_kv_format(5 * gib as u64 + 200 * (1 << 20), false, &sizes_256k);
        assert_eq!(
            picked,
            Some((
                RelativeKvFormat::Int8,
                4 * gib + (gib / 4),
                true,
                LONG_CONTEXT_WORKSPACE_FLOOR
            ))
        );
    }

    #[test]
    fn restore_remaps_visible_rows_across_the_ring_boundary() {
        assert_eq!(ring_splits(0, 2, 4), [(0, 2), (0, 0)]);
        assert_eq!(ring_splits(3, 4, 4), [(3, 1), (0, 3)]);
        assert_eq!(ring_splits(2, 3, 4), [(2, 2), (0, 1)]);
    }

    #[test]
    fn restored_attention_replaces_a_divergent_ring_at_the_same_position() {
        if !crate::kernels::cuda::device_present("Inkling CUDA restored relative attention") {
            return;
        }
        let ctx = CudaContext::new().unwrap();
        let shape = RelativeAttentionShape {
            query_heads: 1,
            kv_heads: 1,
            relative_dims: 1,
            relative_extent: 1,
            capacity: 3,
        };
        let [
            out,
            cache_bytes,
            _,
            status,
            q,
            k,
            v,
            relative,
            table_bytes,
            sinks,
            gates,
            pos,
        ] = shape.region_bytes().unwrap();
        let attention = Plan {
            visits: vec![Visit {
                shape,
                kv_format: RelativeKvFormat::F32,
                hadamard_sign_seed: None,
                table_at: 0,
                table_bytes,
                cache_at: table_bytes,
                cache_bytes,
            }],
            global_slots: vec![false],
            logical_context: shape.capacity,
            kv_transform: KvTransformMeta::NONE,
            progressive: None,
            tables: vec![0; table_bytes],
            split_bytes: 0,
            scratch_bytes: q
                + k
                + v
                + relative
                + sinks
                + gates
                + pos
                + status
                + out
                + f32_bytes(2).unwrap(),
            local_workspace: None,
            projected_rows: Some(2),
        }
        .load(&ctx, false)
        .unwrap()
        .unwrap();
        let zero = [0.0; HEAD_DIM];
        let stream = ctx.stream().unwrap();
        let weight = ctx.allocate(f32_bytes(2 * HEAD_DIM).unwrap()).unwrap();
        let mut weights = [0.0; 2 * HEAD_DIM];
        weights[0] = 2.0;
        weights[HEAD_DIM] = -1.0;
        let mut encoded = Vec::new();
        extend_words(&mut encoded, &weights);
        weight.write_at(&stream, 0, &encoded).unwrap();
        let run = |position, value, history: &[f32], project: bool| {
            let keys = history.iter().map(|_| Arc::new(zero.to_vec())).collect();
            let values = history
                .iter()
                .map(|&v| Arc::new(vec![v; HEAD_DIM]))
                .collect();
            attention.step(
                &ctx,
                0,
                Row {
                    query: &zero,
                    key: &zero,
                    value: &[value; HEAD_DIM],
                    relative: &[0.0],
                    sinks: &[0.0],
                    gates: &zero,
                },
                History {
                    position,
                    keys: &keys,
                    values: &values,
                },
                project.then(|| OutputProjection {
                    weight: weight.range(0, weight.bytes()).unwrap(),
                    dtype: DenseDtype::F32,
                    rows: 2,
                }),
            )
        };
        assert_eq!(run(0, 2.0, &[], false).unwrap(), [0.5; HEAD_DIM]);
        assert_eq!(run(1, 4.0, &[2.0], true).unwrap(), [2.0, -1.0]);
        attention.invalidate();
        assert_eq!(run(2, 2.0, &[40.0, 20.0], true).unwrap(), [15.5, -7.75]);
        assert_eq!(
            run(3, 6.0, &[2.0, 40.0, 20.0], false).unwrap(),
            [6.0; HEAD_DIM]
        );

        // Abandon two speculative rows after they overwrite a visible value.
        run(4, 100.0, &[6.0, 2.0, 40.0], true).unwrap();
        run(5, 200.0, &[100.0, 6.0, 2.0], false).unwrap();
        assert_eq!(run(4, 8.0, &[6.0, 2.0, 40.0], true).unwrap(), [4.0, -2.0]);
        let base = [6.0, 2.0, 40.0];
        let mut expected = Vec::new();
        let mut serial_history = base.to_vec();
        for (position, value) in (4..).zip([8.0, 9.0, 10.0, 11.0]) {
            expected.push(run(position, value, &serial_history, true).unwrap());
            serial_history.insert(0, value);
            serial_history.truncate(3);
        }
        *attention.prefill.borrow_mut() = prefill::Workspace::allocate(&ctx).unwrap();
        let values = [8.0, 9.0, 10.0, 11.0].map(|value| [value; HEAD_DIM]);
        let rows = values.each_ref().map(|value| Row {
            query: &zero,
            key: &zero,
            value,
            relative: &[0.0],
            sinks: &[0.0],
            gates: &zero,
        });
        let keys = base.iter().map(|_| Arc::new(zero.to_vec())).collect();
        let values = base.iter().map(|&v| Arc::new(vec![v; HEAD_DIM])).collect();
        let projection = OutputProjection {
            weight: weight.range(0, weight.bytes()).unwrap(),
            dtype: DenseDtype::F32,
            rows: 2,
        };
        let actual = attention
            .step_prefill(
                &ctx,
                0,
                (&rows, None),
                History {
                    position: 4,
                    keys: &keys,
                    values: &values,
                },
                Some(&projection),
            )
            .unwrap();
        assert_eq!(actual, expected);

        let side_bytes = 4 * (HEAD_DIM + 1) * size_of::<f32>();
        let side = ctx.allocate(side_bytes).unwrap();
        let side_in = side.range(0, side_bytes).unwrap();
        let side_rows: [[f32; HEAD_DIM + 1]; 4] = std::array::from_fn(|r| {
            std::array::from_fn(|i| (i * (r + 1) % 11) as f32 * 0.125 - 0.5)
        });
        let host_rows = std::array::from_fn::<_, 4, _>(|i| Row {
            sinks: &side_rows[i][..1],
            gates: &side_rows[i][1..],
            ..rows[i]
        });
        let device_rows = rows.map(|row| Row {
            sinks: &[],
            gates: &[],
            ..row
        });
        let cursor = || attention.state.borrow().next_position[0];
        let batch = |position,
                     rows: &[Row<'_>],
                     side: Option<prefill::Sidecar<'_>>,
                     values: &VecDeque<_>,
                     tiled| {
            attention.step_prefill_dispatch(
                &ctx,
                0,
                (rows, side),
                History {
                    position,
                    keys: &keys,
                    values,
                },
                Some(&projection),
                tiled,
            )
        };
        let mut staged = Vec::new();
        extend_words(&mut staged, side_rows.as_flattened());
        side.write_at(&stream, 0, &staged).unwrap();
        let device_side = Some(prefill::Sidecar {
            range: side_in,
            query: None,
            kv: None,
        });
        let ring = || {
            let mut bytes = vec![0; 2 * cache_bytes];
            attention
                .arena
                .read_at(&attention.stream, table_bytes, &mut bytes)
                .unwrap();
            bytes
        };
        let bits = |outputs: Vec<Vec<f32>>| {
            outputs
                .into_iter()
                .flatten()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        };
        let tail_values = [11.0, 10.0, 9.0]
            .map(|v| Arc::new(vec![v; HEAD_DIM]))
            .into();
        let evaluate = |tiled, side: Option<prefill::Sidecar<'_>>| {
            // Manufacture an equal cursor from a different lineage before entering
            // each arm. Invalidate first, as prefix restore does in production.
            run(3, 100.0, &[200.0, 300.0, 400.0], true).unwrap();
            assert_eq!(cursor(), Some(4));
            attention.invalidate();
            let rows = if side.is_some() {
                &device_rows
            } else {
                &host_rows
            };
            let outputs = batch(4, rows, side, &values, tiled).unwrap();
            assert_eq!(cursor(), Some(8));
            let committed = ring();
            let tail = batch(8, &host_rows[..1], None, &tail_values, tiled).unwrap();
            assert_eq!(cursor(), Some(9));
            (bits(outputs), committed, bits(tail), ring())
        };
        let reference = evaluate(false, None);
        assert_eq!(evaluate(false, device_side), reference);
        assert_eq!(evaluate(true, None), reference);
        assert_eq!(evaluate(true, device_side), reference);
        assert!(batch(4, &device_rows[..3], device_side, &values, true).is_err());
        assert_eq!(cursor(), Some(9)); // rejected extent is pre-mutation

        let resident_bytes = host_rows.len() * projection.rows * size_of::<f32>();
        let resident = ctx.allocate(resident_bytes).unwrap();
        let publish = |len, convolution| {
            attention.step_prefill_to(
                &ctx,
                0,
                (&host_rows, None),
                History {
                    position: 4,
                    keys: &keys,
                    values: &values,
                },
                Some(&projection),
                (
                    true,
                    Some(prefill::ResidentOutput {
                        raw: resident.range(0, len).unwrap(),
                        convolution,
                    }),
                ),
            )
        };
        assert!(publish(resident_bytes - 4, None).is_err());
        assert_eq!(cursor(), Some(9));
        assert!(publish(resident_bytes, None).unwrap().is_empty());
        assert_eq!(cursor(), Some(8));
        let mut resident_output = vec![0; resident_bytes];
        resident.read_at(&stream, 0, &mut resident_output).unwrap();
        assert_eq!(
            resident_output,
            reference
                .0
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>()
        );
        assert_eq!(ring(), reference.1);

        let past = [4.0, 5.0, 3.0, -2.5, 2.0, -0.0];
        let taps = [0.5, -0.25, 0.125, 2.0, -1.0, 0.25, -0.75, 0.0];
        let upload = |input: &[f32]| {
            let mut bytes = Vec::new();
            extend_words(&mut bytes, input);
            let buf = ctx.allocate(bytes.len()).unwrap();
            buf.write_at(&stream, 0, &bytes).unwrap();
            buf
        };
        let history = upload(&past);
        let filters = upload(&taps);
        let convolved = ctx.allocate(resident_bytes).unwrap();
        let conv = prefill::OutputConvolution {
            history: 3,
            planes: [&history, &filters, &convolved].map(|b| b.range(0, b.bytes()).unwrap()),
            read_convolved: false,
        };
        assert!(publish(resident_bytes, Some(conv)).unwrap().is_empty());
        assert_eq!(cursor(), Some(8));
        assert_eq!(ring(), reference.1);
        let raw: Vec<_> = reference.0.iter().copied().map(f32::from_bits).collect();
        let mut expected = Vec::new();
        for at in 0..raw.len() {
            let mut sum = 0.0;
            for lag in 0..4 {
                let source = if at / 2 >= lag {
                    raw[at - 2 * lag]
                } else {
                    past[2 * (3 + at / 2 - lag) + at % 2]
                };
                sum += taps[4 * (at % 2) + 3 - lag] * source;
            }
            expected.push((sum + raw[at]) * 5.0f32.sqrt().recip());
        }
        let mut expected_bytes = Vec::new();
        extend_words(&mut expected_bytes, &expected);
        let mut got = vec![0; resident_bytes];
        convolved.read_at(&stream, 0, &mut got).unwrap();
        assert_eq!(got, expected_bytes);
        resident.read_at(&stream, 0, &mut got).unwrap();
        assert_eq!(got, resident_output); // next decode consumes raw, not convolved, history

        // A singleton first tile forces the second tile to combine uploaded
        // history with the previous device tile without copying either.
        let run_convolution = |read_convolved| {
            attention.invalidate();
            let prior = past
                .as_chunks::<2>()
                .0
                .iter()
                .rev()
                .map(|pair| pair.as_slice().to_vec())
                .collect();
            let mut visit_conv = attention
                .admit_prefill_conv(&ctx, [4, 2], &prior, &taps)
                .unwrap()
                .unwrap();
            let mut outputs = Vec::new();
            for (span, position) in [(0..1, 4), (1..4, 5)] {
                assert!(visit_conv.convolved_plane().is_err());
                outputs.extend(
                    attention
                        .step_prefill_conv(
                            &ctx,
                            0,
                            (&host_rows[span], None),
                            History {
                                position,
                                keys: &keys,
                                values: &values,
                            },
                            &projection,
                            (&mut visit_conv, read_convolved),
                        )
                        .unwrap(),
                );
            }
            if read_convolved {
                assert_eq!(
                    bits(outputs),
                    expected
                        .iter()
                        .copied()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>()
                );
            } else {
                assert!(outputs.is_empty());
            }
            let tail = attention.prefill_conv_tail(visit_conv).unwrap();
            assert_eq!(
                bits(tail.into()),
                reference
                    .0
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .rev()
                    .take(3)
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>()
            );
            assert_eq!(ring(), reference.1);
        };
        run_convolution(true);
        run_convolution(false);

        filters
            .write_at(&stream, 0, &f32::NAN.to_ne_bytes())
            .unwrap();
        assert_eq!(
            publish(resident_bytes, Some(conv)),
            Err(bad("invalid CUDA relative attention batch state"))
        );
        assert_eq!(cursor(), None);

        // Both rewind and host-ahead cursor gaps must repair before reading.
        assert_eq!(
            bits(batch(4, &host_rows, None, &values, true).unwrap()),
            reference.0
        );
        attention.invalidate();
        run(2, 100.0, &[200.0, 300.0], true).unwrap();
        assert_eq!(cursor(), Some(3));
        assert_eq!(
            batch(4, &host_rows, None, &VecDeque::new(), true),
            Err(bad("missing host rows for CUDA relative attention restore"))
        );
        assert_eq!(cursor(), None);

        side.write_at(&stream, size_of::<f32>(), &f32::INFINITY.to_ne_bytes())
            .unwrap();
        run(3, 6.0, &[2.0, 40.0, 20.0], true).unwrap();
        let snapshot = ring();
        assert_eq!(
            batch(4, &device_rows, device_side, &values, true),
            Err(bad("invalid CUDA relative attention batch state"))
        );
        assert_eq!(cursor(), None);
        assert_eq!(ring(), snapshot); // attention status prevents physical commit

        weight
            .write_at(&stream, 0, &f32::NAN.to_ne_bytes())
            .unwrap();
        assert_eq!(
            batch(4, &host_rows, None, &values, true),
            Err(bad("non-finite CUDA relative attention batch output"))
        );
        assert_eq!(cursor(), None); // projection failed after physical commit
        assert_eq!(ring(), reference.1);
        weight.write_at(&stream, 0, &encoded).unwrap();
        assert_eq!(
            bits(batch(4, &host_rows, None, &values, true).unwrap()),
            reference.0
        );

        let q_scale = std::array::from_fn::<_, HEAD_DIM, _>(|i| (i % 4 + 1) as f32 * 0.25);
        let rel_scale = [0.75];
        let query = prefill::QueryClip {
            scales: [&q_scale, &rel_scale],
            limits: [1.25, 0.5],
            log: None,
        };
        let raw_q = std::array::from_fn::<_, 4, _>(|r| {
            std::array::from_fn::<_, HEAD_DIM, _>(|i| {
                ((i * 17 + r * 13) % 29) as f32 * 0.125 - 1.75
            })
        });
        let raw_rel = [[0.25], [2.5], [-1.0], [1.25]];
        let mut host_q = raw_q;
        let mut host_rel = raw_rel;
        for (q, rel) in host_q.iter_mut().zip(&mut host_rel) {
            for (q, s) in q.iter_mut().zip(q_scale) {
                *q *= s;
            }
            rel[0] *= rel_scale[0];
            crate::family::inkling2::cpu_attention::clip_rows(q, HEAD_DIM, query.limits[0]);
            crate::family::inkling2::cpu_attention::clip_rows(rel, 1, query.limits[1]);
        }
        let mut packed = Vec::new();
        let mut want = Vec::new();
        for i in 0..4 {
            extend_words(&mut packed, &raw_q[i]);
            extend_words(&mut packed, &raw_rel[i]);
            extend_words(&mut packed, &side_rows[i]);
            extend_words(&mut want, &host_q[i]);
            extend_words(&mut want, &host_rel[i]);
            extend_words(&mut want, &side_rows[i]);
        }
        // Exercise a borrowed sub-tile that starts at a nonzero byte offset.
        let start = packed.len() / 4;
        let resident = ctx.allocate(start + packed.len()).unwrap();
        resident.write_at(&stream, start, &packed).unwrap();
        let resident_side = || {
            Some(prefill::Sidecar {
                range: resident.range(start, packed.len()).unwrap(),
                query: Some(query),
                kv: None,
            })
        };
        let host_rows = std::array::from_fn::<_, 4, _>(|i| Row {
            query: &host_q[i],
            key: &side_rows[i][1..],
            relative: &host_rel[i],
            ..host_rows[i]
        });
        let device_rows = std::array::from_fn::<_, 4, _>(|i| Row {
            query: &[],
            relative: &[],
            key: host_rows[i].key,
            ..device_rows[i]
        });
        // A tiled prompt scores its queries on tensor cores and a row-by-row one in f32, so each
        // path compares the resident side with host rows on that same path.
        for tiled in [false, true] {
            attention.invalidate();
            let expected = bits(batch(4, &host_rows, None, &values, tiled).unwrap());
            let committed = ring();
            attention.invalidate();
            resident.write_at(&stream, start, &packed).unwrap();
            assert_eq!(
                bits(batch(4, &device_rows, resident_side(), &values, tiled).unwrap()),
                expected
            );
            assert_eq!(ring(), committed);
            assert_eq!(cursor(), Some(8));
            let mut got = vec![0; want.len()];
            resident.read_at(&stream, start, &mut got).unwrap();
            assert_eq!(
                got, want,
                "prepared query side is not bitwise equal to host clip"
            );
        }
        // Reject the resident subrange before touching the certified cursor.
        assert!(batch(4, &device_rows[..3], resident_side(), &values, true).is_err());
        assert_eq!(cursor(), Some(8));
        // Raw inf/NaN must be rejected even if clipping or sigmoid masks it.
        for (word, value) in [
            (0, f32::INFINITY),
            (HEAD_DIM, f32::NAN),
            (HEAD_DIM + 1, f32::INFINITY),
            (HEAD_DIM + 2, f32::NEG_INFINITY),
        ] {
            for tiled in [false, true] {
                run(3, 6.0, &[2.0, 40.0, 20.0], true).unwrap();
                let snapshot = ring();
                resident.write_at(&stream, start, &packed).unwrap();
                resident
                    .write_at(
                        &stream,
                        start + word * size_of::<f32>(),
                        &value.to_ne_bytes(),
                    )
                    .unwrap();
                assert_eq!(
                    batch(4, &device_rows, resident_side(), &values, tiled),
                    Err(bad("invalid CUDA relative attention batch state"))
                );
                assert_eq!(cursor(), None);
                if tiled {
                    assert_eq!(ring(), snapshot); // prep/health status prevents commit
                }
            }
        }
        assert!(run(5, f32::NAN, &[8.0, 6.0, 2.0], true).is_err());
        assert_eq!(
            run(POS_MAX as usize + 1, 1.0, &[], true),
            Err(bad("CUDA relative attention position overflows"))
        );
    }

    #[test]
    fn int8_split_plane_ring_downloads_and_restores_across_wrap() {
        if !crate::kernels::cuda::device_present("Inkling CUDA Int8 split-plane ring round-trip") {
            return;
        }
        let ctx = CudaContext::new().unwrap();
        let shape = RelativeAttentionShape {
            query_heads: 6,
            kv_heads: 2,
            relative_dims: 4,
            relative_extent: 4,
            capacity: 4,
        };
        let [
            out,
            cache_bytes,
            _,
            status,
            q,
            k,
            v,
            relative,
            table_bytes,
            sinks,
            gates,
            pos,
        ] = shape.region_bytes_for(RelativeKvFormat::Int8).unwrap();
        let mut plan = Plan {
            visits: vec![Visit {
                shape,
                kv_format: RelativeKvFormat::Int8,
                hadamard_sign_seed: None,
                table_at: 0,
                table_bytes,
                cache_at: table_bytes,
                cache_bytes,
            }],
            global_slots: vec![false],
            logical_context: shape.capacity,
            kv_transform: KvTransformMeta::NONE,
            progressive: None,
            tables: vec![0; table_bytes],
            split_bytes: 0,
            scratch_bytes: q + k + v + relative + sinks + gates + pos + status + out,
            local_workspace: None,
            projected_rows: None,
        };
        let scratch_at = plan.apply_kv_format(RelativeKvFormat::Int8).unwrap();
        let bytes = scratch_at + plan.scratch_bytes;
        let arena = ctx.allocate(bytes).unwrap();
        let stream = ctx.stream().unwrap();
        arena.write_at(&stream, 0, &plan.tables).unwrap();
        let transfer = ctx.pinned_buf(plan.scratch_bytes).unwrap();
        let attention = ResidentAttention {
            visits: plan.visits,
            kv_transform: KvTransformMeta::NONE,
            arena,
            progressive: RefCell::new(None),
            scratch_at,
            split: None,
            local_workspace: None,
            projected_rows: None,
            align_projected_input: false,
            projection_headroom: 0,
            reserve_credit: 0,
            stream,
            query_tiles: false,
            prefill: RefCell::default(),
            conv_pool: SetPool::new(prefill::CONV_POOL),
            local_aux: RefCell::default(),
            resident: RefCell::default(),
            tensor_core: RefCell::default(),
            state: RefCell::new(Runtime {
                transfer,
                encoded: Vec::with_capacity(plan.scratch_bytes),
                next_position: vec![None],
                chained_projection_used: false,
            }),
        };
        let kv_words = shape.kv_heads * HEAD_DIM;
        let q_zero = vec![0.0f32; shape.query_heads * HEAD_DIM];
        let rel_zero = vec![0.0f32; shape.query_heads * shape.relative_dims];
        let sinks_zero = vec![0.0f32; shape.query_heads];
        let make_row = |seed: usize| -> Vec<f32> {
            (0..kv_words)
                .map(|i| (((i * 19 + seed * 37) % 101) as f32 - 50.0) * 0.04)
                .collect()
        };
        // Run 6 steps (wraps capacity = 4 twice: slots hold positions 2, 3, 4, 5).
        let mut keys_hist = VecDeque::new();
        let mut vals_hist = VecDeque::new();
        let mut all_keys = Vec::new();
        let mut all_vals = Vec::new();
        for p in 0..6usize {
            let kr = make_row(p * 2 + 1);
            let vr = make_row(p * 2 + 2);
            attention
                .step(
                    &ctx,
                    0,
                    Row {
                        query: &q_zero,
                        key: &kr,
                        value: &vr,
                        relative: &rel_zero,
                        sinks: &sinks_zero,
                        gates: &q_zero,
                    },
                    History {
                        position: p,
                        keys: &keys_hist,
                        values: &vals_hist,
                    },
                    None,
                )
                .unwrap();
            keys_hist.push_front(Arc::new(kr.clone()));
            vals_hist.push_front(Arc::new(vr.clone()));
            keys_hist.truncate(shape.capacity);
            vals_hist.truncate(shape.capacity);
            all_keys.push(kr);
            all_vals.push(vr);
        }
        // Download wrapped ring (positions 2, 3, 4, 5 in ring order) and verify against host Int8 decode.
        let (dl_k, dl_v) = attention.download_prompt_ring(0, 6).unwrap();
        assert_eq!(dl_k.len(), shape.capacity);
        assert_eq!(dl_v.len(), shape.capacity);
        for (idx, p) in (2..6usize).enumerate() {
            let (mut ck, mut sk) = (Vec::new(), Vec::new());
            let (mut cv, mut sv) = (Vec::new(), Vec::new());
            RelativeKvFormat::encode_int8_row_split(&all_keys[p], &mut ck, &mut sk);
            RelativeKvFormat::encode_int8_row_split(&all_vals[p], &mut cv, &mut sv);
            assert_eq!(
                dl_k[idx],
                RelativeKvFormat::decode_int8_row_split(&ck, &sk),
                "download K pos {p}"
            );
            assert_eq!(
                dl_v[idx],
                RelativeKvFormat::decode_int8_row_split(&cv, &sv),
                "download V pos {p}"
            );
        }
        // Invalidate, wipe device ring, restore via step at position 6, and verify download matches.
        attention.invalidate();
        let visit = attention.visits[0];
        let zeros = vec![0u8; 2 * visit.cache_bytes];
        attention
            .arena
            .write_at(&attention.stream, visit.cache_at, &zeros)
            .unwrap();
        let kr6 = make_row(13);
        let vr6 = make_row(14);
        attention
            .step(
                &ctx,
                0,
                Row {
                    query: &q_zero,
                    key: &kr6,
                    value: &vr6,
                    relative: &rel_zero,
                    sinks: &sinks_zero,
                    gates: &q_zero,
                },
                History {
                    position: 6,
                    keys: &keys_hist,
                    values: &vals_hist,
                },
                None,
            )
            .unwrap();
        all_keys.push(kr6);
        all_vals.push(vr6);
        let (dl_k2, dl_v2) = attention.download_prompt_ring(0, 7).unwrap();
        for (idx, p) in (3..7usize).enumerate() {
            let (mut ck, mut sk) = (Vec::new(), Vec::new());
            let (mut cv, mut sv) = (Vec::new(), Vec::new());
            RelativeKvFormat::encode_int8_row_split(&all_keys[p], &mut ck, &mut sk);
            RelativeKvFormat::encode_int8_row_split(&all_vals[p], &mut cv, &mut sv);
            assert_eq!(
                dl_k2[idx],
                RelativeKvFormat::decode_int8_row_split(&ck, &sk),
                "restored K pos {p}"
            );
            assert_eq!(
                dl_v2[idx],
                RelativeKvFormat::decode_int8_row_split(&cv, &sv),
                "restored V pos {p}"
            );
        }
    }

    #[test]
    fn progressive_global_kv_growth_rollback_and_contraction() {
        if !crate::kernels::cuda::device_present("Inkling CUDA progressive global KV growth") {
            return;
        }
        let ctx = CudaContext::new().unwrap();
        let init_cap = 8usize;
        let logical_cap = 32usize;
        let kv_heads = 2usize;
        let query_heads = 2usize;
        let rel_dims = 2usize;
        let rel_extent = 4usize;
        let logical_shape = RelativeAttentionShape {
            query_heads,
            kv_heads,
            relative_dims: rel_dims,
            relative_extent: rel_extent,
            capacity: logical_cap,
        };
        let init_shape = RelativeAttentionShape {
            capacity: init_cap,
            ..logical_shape
        };
        let [
            out,
            init_cache_bytes,
            _,
            status,
            q,
            k,
            v,
            relative,
            table_bytes,
            sinks,
            gates,
            pos,
        ] = init_shape.region_bytes_for(RelativeKvFormat::Int8).unwrap();
        let scratch_bytes = q + k + v + relative + sinks + gates + pos + status + out;
        let tables = vec![0u8; table_bytes];
        let arena = ctx.allocate(table_bytes + scratch_bytes).unwrap();
        let stream = ctx.stream().unwrap();
        arena.write_at(&stream, 0, &tables).unwrap();
        let transfer = ctx.pinned_buf(scratch_bytes).unwrap();
        let global_buf = ctx.allocate(init_cache_bytes * 2).unwrap();
        let init_visit = Visit {
            shape: init_shape,
            kv_format: RelativeKvFormat::Int8,
            hadamard_sign_seed: None,
            table_at: 0,
            table_bytes,
            cache_at: 0,
            cache_bytes: init_cache_bytes,
        };
        let policy = ProgressiveKvRuntimePolicy {
            env_override: Some(true),
            initial_tokens: init_cap,
            step_tokens: None,
            block_tokens: 4,
            contract_on_reset: true,
        };
        let attention = ResidentAttention {
            visits: vec![Visit {
                shape: logical_shape,
                kv_format: RelativeKvFormat::Int8,
                hadamard_sign_seed: None,
                table_at: 0,
                table_bytes,
                cache_at: 0,
                cache_bytes: 0,
            }],
            kv_transform: KvTransformMeta::NONE,
            arena,
            progressive: RefCell::new(Some(ProgressiveGlobalKv {
                logical_context: logical_cap,
                initial_context: init_cap,
                physical_context: init_cap,
                policy,
                kv_format: RelativeKvFormat::Int8,
                buffers: vec![Some(global_buf)],
                visits: vec![init_visit],
            })),
            scratch_at: table_bytes,
            split: None,
            local_workspace: None,
            projected_rows: None,
            align_projected_input: false,
            projection_headroom: 0,
            reserve_credit: 0,
            stream,
            query_tiles: false,
            prefill: RefCell::default(),
            conv_pool: SetPool::new(prefill::CONV_POOL),
            local_aux: RefCell::default(),
            resident: RefCell::default(),
            tensor_core: RefCell::default(),
            state: RefCell::new(Runtime {
                transfer,
                encoded: Vec::with_capacity(scratch_bytes),
                next_position: vec![None],
                chained_projection_used: false,
            }),
        };

        let kv_len = kv_heads * HEAD_DIM;
        let q_zero = vec![0.0f32; query_heads * HEAD_DIM];
        let rel_zero = vec![0.0f32; query_heads * rel_dims];
        let sinks_zero = vec![0.0f32; query_heads];
        let mut keys_hist: VecDeque<Arc<Vec<f32>>> = VecDeque::new();
        let mut vals_hist: VecDeque<Arc<Vec<f32>>> = VecDeque::new();
        let make_row = |p: usize, bias: f32| -> Vec<f32> {
            (0..kv_len)
                .map(|j| ((p * 37 + j * 13) % 97) as f32 * 0.03 - 1.4 + bias)
                .collect()
        };

        // Populate 6 tokens inside the initial 8-token physical ring.
        for p in 0..6usize {
            let kr = make_row(p, 0.0);
            let vr = make_row(p, 0.5);
            attention
                .step(
                    &ctx,
                    0,
                    Row {
                        query: &q_zero,
                        key: &kr,
                        value: &vr,
                        relative: &rel_zero,
                        sinks: &sinks_zero,
                        gates: &q_zero,
                    },
                    History {
                        position: p,
                        keys: &keys_hist,
                        values: &vals_hist,
                    },
                    None,
                )
                .unwrap();
            keys_hist.push_front(Arc::new(kr));
            vals_hist.push_front(Arc::new(vr));
        }
        let (dl_k_before, dl_v_before) = attention.download_prompt_ring(0, 6).unwrap();

        // 1. Insufficient-capacity refusal must leave capacity at 8 and all 6 rows bit-identical.
        let oom = attention.resize_global_kv(&ctx, 16, 6, u64::MAX / 2);
        assert!(oom.is_err(), "expected headroom refusal");
        assert_eq!(attention.visit_at(0).shape.capacity, 8);
        let (dl_k_oom, dl_v_oom) = attention.download_prompt_ring(0, 6).unwrap();
        assert_eq!(dl_k_oom, dl_k_before);
        assert_eq!(dl_v_oom, dl_v_before);

        // 2. Live D2D growth 8 -> 16 must preserve all 6 Int8 rows bit-for-bit without host bounce.
        let grown = attention.resize_global_kv(&ctx, 16, 6, 0).unwrap();
        assert_eq!(grown.old_context, 8);
        assert_eq!(grown.new_context, 16);
        assert_eq!(attention.visit_at(0).shape.capacity, 16);
        let (dl_k_after, dl_v_after) = attention.download_prompt_ring(0, 6).unwrap();
        assert_eq!(dl_k_after, dl_k_before);
        assert_eq!(dl_v_after, dl_v_before);

        // 3. Continue appending tokens 6..12 past the old 8-token boundary and verify all 12 rows.
        for p in 6..12usize {
            let kr = make_row(p, 0.0);
            let vr = make_row(p, 0.5);
            attention
                .step(
                    &ctx,
                    0,
                    Row {
                        query: &q_zero,
                        key: &kr,
                        value: &vr,
                        relative: &rel_zero,
                        sinks: &sinks_zero,
                        gates: &q_zero,
                    },
                    History {
                        position: p,
                        keys: &keys_hist,
                        values: &vals_hist,
                    },
                    None,
                )
                .unwrap();
            keys_hist.push_front(Arc::new(kr));
            vals_hist.push_front(Arc::new(vr));
        }
        let (dl_k_12, dl_v_12) = attention.download_prompt_ring(0, 12).unwrap();
        assert_eq!(dl_k_12.len(), 12);
        assert_eq!(&dl_k_12[..6], &dl_k_before[..]);
        assert_eq!(&dl_v_12[..6], &dl_v_before[..]);

        // 4. Contraction on empty reset returns capacity 16 -> 8 and releases device bytes.
        assert!(attention.should_contract_on_reset());
        let contracted = attention
            .contract_global_kv_to_initial(&ctx)
            .unwrap()
            .expect("should contract 16 -> 8");
        assert_eq!(contracted.old_context, 16);
        assert_eq!(contracted.new_context, 8);
        assert!(contracted.new_bytes < contracted.old_bytes);
        assert_eq!(attention.visit_at(0).shape.capacity, 8);
    }

    #[test]
    fn progressive_global_kv_full_128k_ladder_zero_drift() {
        if !crate::kernels::cuda::device_present("Inkling CUDA progressive 128K ladder") {
            return;
        }
        let ctx = CudaContext::new().unwrap();
        // Skip only if a tiny GPU lacks ~2.6 GiB free VRAM for the 8-visit 128K Int8 ladder.
        if (ctx.memory_info().unwrap().free as u64) < (2600u64 << 20) {
            return;
        }
        let init_cap = 16_384usize;
        let logical_cap = 131_072usize;
        let n_global = 8usize;
        let kv_heads = 8usize;
        let query_heads = 16usize;
        let rel_dims = 4usize;
        let rel_extent = 16usize;
        let logical_shape = RelativeAttentionShape {
            query_heads,
            kv_heads,
            relative_dims: rel_dims,
            relative_extent: rel_extent,
            capacity: logical_cap,
        };
        let init_shape = RelativeAttentionShape {
            capacity: init_cap,
            ..logical_shape
        };
        let [
            out,
            init_cache_bytes,
            _,
            status,
            q,
            k,
            v,
            relative,
            table_bytes,
            sinks,
            gates,
            pos,
        ] = init_shape.region_bytes_for(RelativeKvFormat::Int8).unwrap();
        let scratch_bytes = q + k + v + relative + sinks + gates + pos + status + out;
        let arena = ctx.allocate(table_bytes + scratch_bytes).unwrap();
        let stream = ctx.stream().unwrap();
        let transfer = ctx.pinned_buf(scratch_bytes).unwrap();
        let mut buffers = Vec::with_capacity(n_global);
        let mut prog_visits = Vec::with_capacity(n_global);
        let mut base_visits = Vec::with_capacity(n_global);
        for _ in 0..n_global {
            buffers.push(Some(ctx.allocate(init_cache_bytes * 2).unwrap()));
            prog_visits.push(Visit {
                shape: init_shape,
                kv_format: RelativeKvFormat::Int8,
                hadamard_sign_seed: None,
                table_at: 0,
                table_bytes,
                cache_at: 0,
                cache_bytes: init_cache_bytes,
            });
            base_visits.push(Visit {
                shape: logical_shape,
                kv_format: RelativeKvFormat::Int8,
                hadamard_sign_seed: None,
                table_at: 0,
                table_bytes,
                cache_at: 0,
                cache_bytes: 0,
            });
        }
        let attention = ResidentAttention {
            visits: base_visits,
            kv_transform: KvTransformMeta::NONE,
            arena,
            progressive: RefCell::new(Some(ProgressiveGlobalKv {
                logical_context: logical_cap,
                initial_context: init_cap,
                physical_context: init_cap,
                policy: ProgressiveKvRuntimePolicy {
                    env_override: Some(true),
                    initial_tokens: init_cap,
                    step_tokens: None,
                    block_tokens: 128,
                    contract_on_reset: true,
                },
                kv_format: RelativeKvFormat::Int8,
                buffers,
                visits: prog_visits,
            })),
            scratch_at: table_bytes,
            split: None,
            local_workspace: None,
            projected_rows: None,
            align_projected_input: false,
            projection_headroom: 0,
            reserve_credit: 0,
            stream,
            query_tiles: false,
            prefill: RefCell::default(),
            conv_pool: SetPool::new(prefill::CONV_POOL),
            local_aux: RefCell::default(),
            resident: RefCell::default(),
            tensor_core: RefCell::default(),
            state: RefCell::new(Runtime {
                transfer,
                encoded: Vec::with_capacity(scratch_bytes),
                next_position: vec![Some(1024); n_global],
                chained_projection_used: false,
            }),
        };

        // An integrated GPU shares system RAM, so free memory there moves with the host heap,
        // the page cache and other processes and cannot show a leak (kernels/cuda/context.rs:82).
        let integrated =
            crate::kernels::cuda::device_is_integrated().expect("query the integrated attribute");
        let drift_metric = |ctx: &CudaContext| {
            if integrated {
                crate::kernels::cuda::live_device_bytes() as u64
            } else {
                ctx.memory_info().unwrap().free as u64
            }
        };
        let baseline = drift_metric(&ctx);
        for cycle in 0..3 {
            // Reset live cursors to simulate active 1024-token prefix carried across rungs.
            attention.state.borrow_mut().next_position.fill(Some(1024));
            for &(from_ctx, to_ctx) in &[(16_384, 32_768), (32_768, 65_536), (65_536, 131_072)] {
                let r = attention
                    .resize_global_kv(&ctx, to_ctx, 1024, 128 << 20)
                    .unwrap_or_else(|e| panic!("cycle {cycle} grow {from_ctx}->{to_ctx}: {e:?}"));
                assert_eq!(r.old_context, from_ctx);
                assert_eq!(r.new_context, to_ctx);
                assert_eq!(r.global_visits, n_global);
                assert!(r.min_free_bytes >= (128 << 20));
            }
            let c = attention
                .contract_global_kv_to_initial(&ctx)
                .unwrap()
                .expect("contract 128K -> 16K");
            assert_eq!(c.old_context, 131_072);
            assert_eq!(c.new_context, 16_384);
            let after = drift_metric(&ctx);
            let drift = baseline.abs_diff(after);
            let metric = if integrated {
                "live device bytes"
            } else {
                "free VRAM"
            };
            let line = format!(
                "cycle {cycle}: {metric} drift {drift} bytes (baseline={baseline}, after={after})"
            );
            eprintln!("{line}");
            assert!(drift <= (4 << 20), "{line}");
        }
    }

    #[test]
    fn progressive_global_kv_hadamard_growth_rollback_and_contraction() {
        if !crate::kernels::cuda::device_present("Inkling CUDA Hadamard progressive KV") {
            return;
        }
        let ctx = CudaContext::new().unwrap();
        let tx = KvTransformMeta::FWHT_Q8_D128;
        let seed = tx.layer_seed(0);
        let init_cap = 8usize;
        let logical_cap = 32usize;
        let kv_heads = 2usize;
        let query_heads = 4usize;
        let rel_dims = 4usize;
        let rel_extent = 8usize;
        let logical_shape = RelativeAttentionShape {
            query_heads,
            kv_heads,
            relative_dims: rel_dims,
            relative_extent: rel_extent,
            capacity: logical_cap,
        };
        let init_shape = RelativeAttentionShape {
            capacity: init_cap,
            ..logical_shape
        };
        let [
            out,
            _,
            _,
            status,
            q,
            k,
            v,
            rel,
            table_bytes,
            sinks,
            gates,
            pos,
        ] = init_shape.region_bytes_for(RelativeKvFormat::Int8).unwrap();
        let scratch_bytes = q + k + v + rel + sinks + gates + pos + status + out;
        let make_attn = |progressive: bool| {
            let cap_shape = if progressive {
                init_shape
            } else {
                logical_shape
            };
            let cache_bytes = cap_shape.region_bytes_for(RelativeKvFormat::Int8).unwrap()[1];
            let scratch_at = table_bytes + if progressive { 0 } else { cache_bytes * 2 };
            let arena = ctx.allocate(scratch_at + scratch_bytes).unwrap();
            let stream = ctx.stream().unwrap();
            arena.write_at(&stream, 0, &vec![0u8; table_bytes]).unwrap();
            let transfer = ctx.pinned_buf(scratch_bytes).unwrap();
            let global_buf = progressive.then(|| ctx.allocate(cache_bytes * 2).unwrap());
            let visit = Visit {
                shape: cap_shape,
                kv_format: RelativeKvFormat::Int8,
                hadamard_sign_seed: Some(seed),
                table_at: 0,
                table_bytes,
                cache_at: if progressive { 0 } else { table_bytes },
                cache_bytes,
            };
            let prog = global_buf.map(|buf| ProgressiveGlobalKv {
                logical_context: logical_cap,
                initial_context: init_cap,
                physical_context: init_cap,
                policy: ProgressiveKvRuntimePolicy {
                    env_override: Some(true),
                    initial_tokens: init_cap,
                    step_tokens: None,
                    block_tokens: 4,
                    contract_on_reset: true,
                },
                kv_format: RelativeKvFormat::Int8,
                buffers: vec![Some(buf)],
                visits: vec![visit],
            });
            ResidentAttention {
                visits: vec![Visit {
                    shape: logical_shape,
                    ..visit
                }],
                kv_transform: tx,
                arena,
                progressive: RefCell::new(prog),
                scratch_at,
                split: None,
                local_workspace: None,
                projected_rows: None,
                align_projected_input: false,
                projection_headroom: 0,
                reserve_credit: 0,
                stream,
                query_tiles: false,
                prefill: RefCell::default(),
                conv_pool: SetPool::new(prefill::CONV_POOL),
                local_aux: RefCell::default(),
                resident: RefCell::default(),
                tensor_core: RefCell::default(),
                state: RefCell::new(Runtime {
                    transfer,
                    encoded: Vec::with_capacity(scratch_bytes),
                    next_position: vec![None],
                    chained_projection_used: false,
                }),
            }
        };

        let prog_attn = make_attn(true);
        let ref_attn = make_attn(false);
        let q_words = query_heads * HEAD_DIM;
        let kv_words = kv_heads * HEAD_DIM;
        let rel_words = query_heads * rel_dims;
        let mut hkeys: VecDeque<Arc<Vec<f32>>> = VecDeque::new();
        let mut hvals: VecDeque<Arc<Vec<f32>>> = VecDeque::new();
        let make_row = |n: usize, t: usize, bias: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 23 + t * 41) % 97) as f32 - 48.0) * 0.03 + bias)
                .collect()
        };
        let mut verify_step = |t: usize, label: &str| {
            let query = make_row(q_words, t, 0.1);
            let key = make_row(kv_words, t, -0.05);
            let value = make_row(kv_words, t, 0.07);
            let relative = vec![0.02f32; rel_words];
            let sinks = vec![0.1f32; query_heads];
            let gates = vec![0.5f32; q_words];
            let make_row_arg = || Row {
                query: &query,
                key: &key,
                value: &value,
                relative: &relative,
                sinks: &sinks,
                gates: &gates,
            };
            let out_p = prog_attn
                .step(
                    &ctx,
                    0,
                    make_row_arg(),
                    History {
                        position: t,
                        keys: &hkeys,
                        values: &hvals,
                    },
                    None,
                )
                .unwrap();
            let out_r = ref_attn
                .step(
                    &ctx,
                    0,
                    make_row_arg(),
                    History {
                        position: t,
                        keys: &hkeys,
                        values: &hvals,
                    },
                    None,
                )
                .unwrap();
            let diff = out_p
                .iter()
                .zip(&out_r)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(diff < 1e-6, "{label} step {t} diff {diff}");
            hkeys.push_front(Arc::new(key));
            hvals.push_front(Arc::new(value));
        };
        for t in 0..8usize {
            verify_step(t, "pre-grow");
        }

        // Snapshot raw transformed Int8 codes+scales before grow and verify exact preservation across
        // atomic headroom rollback AND 8 -> 16 growth AND 4 repeated park/restore cycles.
        let row_bytes = RelativeKvFormat::Int8.row_bytes(kv_heads);
        let (mut k_raw0, mut v_raw0) = (vec![0u8; 8 * row_bytes], vec![0u8; 8 * row_bytes]);
        prog_attn
            .read_ring_raw_range(0, 8, 0, 8, &mut k_raw0, &mut v_raw0)
            .unwrap();

        assert!(
            prog_attn
                .resize_global_kv(&ctx, 16, 8, u64::MAX / 2)
                .is_err()
        );
        let (mut k_rb, mut v_rb) = (vec![0u8; 8 * row_bytes], vec![0u8; 8 * row_bytes]);
        prog_attn
            .read_ring_raw_range(0, 8, 0, 8, &mut k_rb, &mut v_rb)
            .unwrap();
        assert_eq!(
            (&k_rb, &v_rb),
            (&k_raw0, &v_raw0),
            "rollback changed raw Hadamard Int8 state"
        );
        assert_eq!(
            prog_attn.progressive.borrow().as_ref().unwrap().visits[0].hadamard_sign_seed,
            Some(seed)
        );

        let grew = prog_attn.resize_global_kv(&ctx, 16, 8, 64 << 20).unwrap();
        assert_eq!((grew.old_context, grew.new_context), (8, 16));
        assert_eq!(
            prog_attn.progressive.borrow().as_ref().unwrap().visits[0].hadamard_sign_seed,
            Some(seed)
        );
        let (mut k_gr, mut v_gr) = (vec![0u8; 8 * row_bytes], vec![0u8; 8 * row_bytes]);
        prog_attn
            .read_ring_raw_range(0, 8, 0, 8, &mut k_gr, &mut v_gr)
            .unwrap();
        assert_eq!(
            (&k_gr, &v_gr),
            (&k_raw0, &v_raw0),
            "grow altered raw Hadamard Int8 codes/scales"
        );

        for cycle in 0..4usize {
            prog_attn
                .write_ring_raw_slice(0, 0, 8, false, &vec![0x7f; 8 * row_bytes])
                .unwrap();
            prog_attn.invalidate();
            prog_attn
                .write_ring_raw_slice(0, 0, 8, false, &k_raw0)
                .unwrap();
            prog_attn
                .write_ring_raw_slice(0, 0, 8, true, &v_raw0)
                .unwrap();
            prog_attn.set_restored_cursors(8);
            let (mut kc, mut vc) = (vec![0u8; 8 * row_bytes], vec![0u8; 8 * row_bytes]);
            prog_attn
                .read_ring_raw_range(0, 8, 0, 8, &mut kc, &mut vc)
                .unwrap();
            assert_eq!(
                (&kc, &vc),
                (&k_raw0, &v_raw0),
                "park/restore cycle {cycle} drifted"
            );
        }

        for t in 8..10usize {
            verify_step(t, "post-grow+restore");
        }

        let con = prog_attn
            .contract_global_kv_to_initial(&ctx)
            .unwrap()
            .unwrap();
        assert_eq!((con.old_context, con.new_context), (16, 8));
        assert_eq!(
            prog_attn.progressive.borrow().as_ref().unwrap().visits[0].hadamard_sign_seed,
            Some(seed)
        );
        prog_attn.invalidate();
        for t in 0..2usize {
            verify_step(t, "post-contract");
        }
    }
}
