//! The load path of the tiered step. It covers which tensors a tiered load uploads. It also covers
//! what bank sizes are checked against and the host side built over the mapped GGUF.
//!
//! WHAT: [`names_without_experts`] drops the routed expert stacks from the device tensor list,
//! because the banks hold the hot experts instead. [`plan_tiered_demand_summary`] solves hot banks
//! and cold staging jointly through `family::tier_budget`. [`build_tiered`] allocates the banks
//! and builds the [`TieredHost`] over a read-only mapping of the checkpoint.
//! WHY: the 20 GB checkpoint cannot be resident in 6 GiB. Everything but the experts is still
//! resident.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use super::super::settings::SlotRequest;
use super::super::tiered::cpu_pool::{CpuPool, ExpertKernel, MappedRegion, PoolError};
use super::super::tiered::guess::{GuessError, LayerRouter, RouterGuess};
use super::super::tiered::host::TieredHost;
use super::super::tiered::locator::{ExpertLocator, ExpertTensorNames};
use super::super::tiered::{PolicyMode, TieredConfig};
use super::dims::{StepDims, TieredPlan};
use super::step::QwenResidentStep;
use super::tiered_step::{ColdSet, ColdStaging};
use crate::EngError;
#[cfg(test)]
use crate::family::device_budget::KvPlan;
use crate::family::expert_bank::pinned_region::PinnedRegion;
use crate::family::mapped_file::MappedFile;
use crate::family::mem::HostFacts;
use crate::family::tier_budget::TieredDemandSummary;
#[cfg(test)]
use crate::family::tier_budget::{ExpertSize, VramBudget, plan_vram};
use crate::kernels::cuda::{CudaContext, ExpertBank, ExpertBankGeometry};
use crate::kernels::expert_cpu::ExpertShape;
use crate::kernels::expert_cpu_q8k::DotBackend;
use crate::weights::{GgufExpertIndex, GgufHeader, GgufType, LocatorError};

/// The expert kernel of the tier's CPU pool: the per-32 group grid of the device path, not
/// llama.cpp's Q8_K. Gate (b) failed with Q8_K at 80 percent CPU-served picks (p95 0.686 against
/// the bound 0.651) and passed with this grid (0.478). The quantization policy mirrors CUDA's
/// active `block_q8_1` writer (`FIFI_CUDA_Q8_1_ROUNDED`: fp16-rounded scale + ties-to-even by
/// default, legacy f32-scale on rollback). The pure test below pins the choice. On the device, the
/// rule-C bounds pin it. The load and those tests share it through [`tier_pool`].
fn tier_kernel() -> ExpertKernel {
    ExpertKernel::Q8g(
        DotBackend::detect(),
        crate::kernels::cuda::q8_quant_policy(),
    )
}

/// The CPU pool of the tier: `threads` workers running [`tier_kernel`] over experts of `shape`. The load and
/// the device rule-C tests both build their pool here, and a source pin keeps `build_tiered` on this call.
pub(super) fn tier_pool(threads: usize, shape: ExpertShape) -> Result<CpuPool, PoolError> {
    CpuPool::with_kernel(threads, shape, tier_kernel())
}

/// The three routed expert stacks of a layer, by the suffix of their GGUF names.
const EXPERT_SUFFIXES: [&str; 3] = [
    ".ffn_gate_exps.weight",
    ".ffn_up_exps.weight",
    ".ffn_down_exps.weight",
];

/// The device tensor names of a tiered load: every name but the routed expert stacks.
pub(super) fn names_without_experts<'n>(names: &[&'n str]) -> Vec<&'n str> {
    names
        .iter()
        .copied()
        .filter(|name| !EXPERT_SUFFIXES.iter().any(|suffix| name.ends_with(suffix)))
        .collect()
}

/// The bank geometry of one layer whose stacks the file stores in `quant`.
pub(super) fn geometry_of(dims: &StepDims, quant: [GgufType; 3]) -> ExpertBankGeometry {
    ExpertBankGeometry {
        hidden: dims.shape.hidden,
        inter: dims.shape.moe.inter,
        top_k: dims.shape.moe.top_k,
        quant,
    }
}

/// The record types of the gate, up, and down stacks of every layer. The function reads them from
/// the header through the shared expert index. It refuses a type without a native kernel and names
/// the tensor.
pub(super) fn expert_quant(
    header: &GgufHeader,
    dims: &StepDims,
) -> Result<Vec<[GgufType; 3]>, EngError> {
    let (layers, moe) = (dims.shape.kinds.len(), &dims.shape.moe);
    let shape = (dims.shape.hidden, moe.inter);
    let refuse = |error: LocatorError| EngError::Checkpoint(format!("tiered: {error:?}"));
    let index = GgufExpertIndex::new(
        header,
        &[header.file_len()],
        &ExpertTensorNames::standard(),
        layers,
        moe.experts,
        shape,
        None,
    )
    .map_err(refuse)?;
    index
        .require_native_rows(shape.0, shape.1)
        .map_err(refuse)?;
    (0..layers)
        .map(|layer| index.three_types(layer).map_err(refuse))
        .collect()
}

/// The geometry that sizes the plan is the layer whose three records are largest. Thus the bank
/// and staging budgets hold for every layer of a file that mixes types.
pub(super) fn planning_geometry(
    dims: &StepDims,
    quants: &[[GgufType; 3]],
) -> Result<ExpertBankGeometry, EngError> {
    ExpertBankGeometry::widest(geometry_of(dims, [GgufType::Q4K; 3]), quants)
}

/// The device bytes of one expert record in each layer: a file that mixes record types has a
/// different size per layer.
pub(super) fn layer_slot_bytes(
    dims: &StepDims,
    quants: &[[GgufType; 3]],
) -> Result<Vec<u64>, EngError> {
    quants
        .iter()
        .map(|quant| {
            let geometry = geometry_of(dims, *quant);
            Ok(ExpertBank::bytes_for(geometry, geometry.top_k)? / geometry.top_k as u64)
        })
        .collect()
}

/// The device bytes of one expert slot in one layer's bank.
pub(super) fn bank_slot_bytes(geometry: ExpertBankGeometry) -> Result<u64, EngError> {
    let minimum_bank = ExpertBank::bytes_for(geometry, geometry.top_k)?;
    Ok(minimum_bank / geometry.top_k as u64)
}

/// Refuses a plan whose banks do not fit `free` device bytes. This legacy standalone helper stays
/// for unit tests. Runtime loads use [`plan_tiered_demand_summary`].
#[cfg(test)]
pub(super) fn admit_banks(
    free: u64,
    geometry: ExpertBankGeometry,
    layers: usize,
    request: SlotRequest,
    experts: usize,
    reserve: u64,
    cold_bytes: u64,
) -> Result<usize, EngError> {
    let minimum = match request {
        SlotRequest::Fit => geometry.top_k,
        SlotRequest::Exactly(count) => count,
    };
    if minimum < geometry.top_k || minimum > experts {
        return Err(EngError::MemoryPlan(format!(
            "tiered: {minimum} slots per layer is outside the model range {}..={experts}",
            geometry.top_k
        )));
    }
    let bytes_per_slot = bank_slot_bytes(geometry)?;
    let budget = VramBudget {
        usable: free,
        non_expert: cold_bytes,
        state: 0,
        arena: 0,
        desktop_reserve: reserve,
    };
    let kv = KvPlan {
        positions: 0,
        bytes_per_position: 1,
    };
    let expert = ExpertSize {
        bytes: bytes_per_slot,
        layers,
    };
    let capacity = plan_vram(&budget, &kv, &expert, minimum, 0).map_err(|error| {
        EngError::MemoryPlan(format!(
            "tiered: {minimum} slots per layer of {layers} layers do not fit {free} free device bytes with {reserve} reserved: {error:?}"
        ))
    })?;
    Ok(match request {
        SlotRequest::Fit => capacity.bank_slots_per_layer.min(experts),
        SlotRequest::Exactly(count) => count,
    })
}

/// Legacy standalone cold-cap helper kept for unit tests.
#[cfg(test)]
pub(super) fn cold_cap_for(
    request: &SlotRequest,
    chunk_arm: bool,
    free: u64,
    geometry: ExpertBankGeometry,
    (layers, stagings): (usize, usize),
    slots_per_layer: usize,
    reserve: u64,
) -> usize {
    if !funds_cold_staging(request, chunk_arm) {
        return 0;
    }
    const COLD_TARGET: usize = super::prefill::COLD_CHANNELS_MAX;
    let per_expert = ExpertBank::bytes_for(geometry, geometry.top_k).unwrap_or(u64::MAX)
        / u64::try_from(geometry.top_k).unwrap_or(1);
    let banks = ExpertBank::bytes_for(geometry, slots_per_layer)
        .unwrap_or(u64::MAX)
        .saturating_mul(u64::try_from(layers).unwrap_or(u64::MAX));
    let spare = free.saturating_sub(reserve).saturating_sub(banks);
    let per_depth = per_expert.saturating_mul(u64::try_from(stagings.max(1)).unwrap_or(1));
    COLD_TARGET.min(usize::try_from(spare / per_depth.max(1)).unwrap_or(0))
}

/// Whether the tiered session takes the chunked prefill arm. It always does, except
/// with `Q36_TIERED_CHUNK=0`.
pub(super) fn tiered_chunk_arm() -> bool {
    super::super::tiered::tiered_chunk_arm()
}

/// Legacy helper kept for unit tests.
#[cfg(test)]
fn funds_cold_staging(request: &SlotRequest, chunk_arm: bool) -> bool {
    chunk_arm || *request != SlotRequest::Fit
}

/// Shared joint tiered planning entry point usable by both CUDA attach and pre-spawn admission.
pub(crate) fn plan_tiered_demand_summary(
    header: &GgufHeader,
    dims: &StepDims,
    request: SlotRequest,
    free_bytes: Option<u64>,
    reserves: (u64, u64),
) -> Result<TieredDemandSummary, EngError> {
    let slot_req = match request {
        SlotRequest::Fit => None,
        SlotRequest::Exactly(count) => Some(count),
    };
    super::super::tiered::plan_tiered_demand_from_header(
        header,
        &dims.shape,
        slot_req,
        free_bytes,
        reserves,
    )
}

pub(super) fn build_tiered(
    ctx: &CudaContext,
    (header, gguf): (&GgufHeader, &Path),
    dims: &StepDims,
    plan: &TieredPlan,
    slots: usize,
    cold_cap: usize,
) -> Result<(Vec<ExpertBank>, TieredHost, ColdSet), EngError> {
    let moe = &dims.shape.moe;
    let layers = dims.shape.kinds.len();
    let shape = ExpertShape {
        hidden: dims.shape.hidden,
        inter: moe.inter,
    };
    let checkpoint = |what: String| EngError::Checkpoint(format!("tiered: {what}"));
    let locator = ExpertLocator::new(
        header,
        &ExpertTensorNames::standard(),
        layers,
        moe.experts,
        shape,
    )
    .map_err(|error| checkpoint(format!("{error:?}")))?;
    let mapped = MappedFile::open(gguf, header.file_len())
        .map_err(|error| checkpoint(format!("mapping {}: {error}", gguf.display())))?;
    let mapped_len = u64::try_from(mapped.as_ref().len()).unwrap_or(u64::MAX);
    let (region, host_pinned_bytes): (Arc<dyn MappedRegion>, u64) = match pinned_copy(&mapped) {
        Some(pinned) => (Arc::new(pinned), mapped_len),
        None => (Arc::new(mapped), 0),
    };
    let pool = tier_pool(plan.threads, shape)
        .map_err(|error| checkpoint(format!("cpu pool: {error:?}")))?;
    let config = TieredConfig {
        layers,
        experts: moe.experts,
        top_k: moe.top_k,
        bank_slots_per_layer: slots,
        mode: PolicyMode::Adaptive,
        swaps_per_token: f64::from(plan.swaps_milli) / 1000.0,
        decay: f64::from(plan.decay_milli) / 1000.0,
    };
    let timeout = Duration::from_millis(u64::from(plan.timeout_ms));
    // The guess reads the same mapping the host will own, so build it first. Its advice only
    // decides which experts the banks prefetch, so a checkpoint whose routers it cannot read
    // (anything but plain F32) serves without it.
    let guess = match build_router_guess(header, &region, dims) {
        Ok(guess) => Some(guess),
        Err(error) => {
            eprintln!("q36 cuda: router-guess prefetch off: {error:?}");
            None
        }
    };
    let mut host = TieredHost::new(config, locator, region, pool, timeout)
        .map_err(|error| checkpoint(error.to_string()))?;
    host.host_pinned_bytes = host_pinned_bytes;
    if let Some(guess) = guess {
        host.set_guess(guess, moe.top_k);
    }
    let quants = expert_quant(header, dims)?;
    let geometry = planning_geometry(dims, &quants)?;
    let banks = quants
        .iter()
        .map(|quant| ExpertBank::new(ctx, geometry_of(dims, *quant), slots))
        .collect::<Result<Vec<_>, _>>()?;
    // The staging banks follow the banks: same free pool, one per distinct record-type triple (a
    // staging bank is typed like the stacks it serves). A cap below top_k cannot even build a
    // bank geometry, so it builds none.
    let cold = if cold_cap >= geometry.top_k {
        let mut stagings = Vec::new();
        let mut seen: Vec<[GgufType; 3]> = Vec::new();
        let mut of_layer = Vec::with_capacity(quants.len());
        for quant in &quants {
            let index = match seen.iter().position(|known| known == quant) {
                Some(index) => index,
                None => {
                    stagings.push(ColdStaging::new(ctx, geometry_of(dims, *quant), cold_cap)?);
                    seen.push(*quant);
                    stagings.len() - 1
                }
            };
            of_layer.push(Some(index));
        }
        ColdSet::new(stagings, of_layer)
    } else {
        ColdSet::none()
    };
    Ok((banks, host, cold))
}

/// Admits the banks against free device memory while the weights, KV cache, and step state are
/// resident. It builds the banks and the host and attaches them to `step`. This is the one tail
/// shared by the serve start and the gate. `source` is the checkpoint header and its path.
pub(super) fn attach_tiered_parts(
    step: &mut QwenResidentStep<'_>,
    ctx: &CudaContext,
    (source, dims): ((&GgufHeader, &Path), &StepDims),
    plan: &TieredPlan,
    (sessions, growth_reserve): (usize, u64),
) -> Result<usize, EngError> {
    let free = u64::try_from(ctx.memory_info()?.free).unwrap_or(u64::MAX);
    // The banks leave the loader's headroom and the parts of the sessions beside them, by the
    // same rule the card-short planner used to size the slots.
    let sessions_reserve = crate::family::mem::card_short::tiered_session_reserve(
        step.seq_bytes_at(
            step.seq_cells()
                .min(crate::family::cell_pool::INITIAL_CELLS),
        ),
        sessions,
    )
    .ok_or_else(|| EngError::MemoryPlan("tiered: the sessions' reserve overflows".into()))?;
    let summary = plan_tiered_demand_summary(
        source.0,
        dims,
        plan.slots,
        Some(free),
        (
            ADMISSION_RESERVE,
            sessions_reserve.saturating_add(growth_reserve),
        ),
    )?;
    eprintln!(
        "q36 cuda: tiered joint fit {}",
        summary.fit_plan.format_receipt(free, summary.mode)
    );
    let slots = summary.hot_slots_per_layer;
    let cold_cap = summary.cold_slots;
    let (banks, host, cold) = build_tiered(ctx, source, dims, plan, slots, cold_cap)?;
    step.attach_tiered(banks, host, cold)?;
    if plan.preload {
        step.preload_tiered()?;
    }
    Ok(slots)
}

/// A page-locked copy of the checkpoint for the CPU pool and bank fills to read, subject to host
/// budget admission. `None` keeps them on the mapping. The line says which source serves.
fn pinned_copy(mapped: &MappedFile) -> Option<PinnedRegion> {
    let label = "q36 cuda: tiered expert store";
    let facts = match HostFacts::read(label, label) {
        Ok(facts) => facts,
        Err(error) => {
            eprintln!(
                "{label}: the host memory is unreadable ({error:?}); experts stay in the page cache"
            );
            return None;
        }
    };
    match PinnedRegion::copy_of(mapped.as_ref(), &facts, label) {
        Ok(pinned) => {
            eprintln!(
                "{label}: {} bytes held in page-locked memory",
                mapped.as_ref().len()
            );
            Some(pinned)
        }
        Err(error) => {
            eprintln!("{label}: experts stay in the page cache ({error:?})");
            None
        }
    }
}

/// The device bytes kept free beside the banks: the loader's headroom (1 GiB).
const ADMISSION_RESERVE: u64 = crate::family::mem::DEVICE.load_headroom;

/// Builds the [`RouterGuess`] of the whole model straight from the checkpoint mapping. Every
/// layer's `ffn_gate_inp` router matrix and `post_attention_layernorm` weight are plain F32 in this
/// family's files. Thus no dequantization is involved. `Err` names the first tensor that is missing
/// or not the expected F32 `[experts, hidden]` shape.
fn build_router_guess(
    header: &GgufHeader,
    region: &Arc<dyn MappedRegion>,
    dims: &StepDims,
) -> Result<RouterGuess, GuessError> {
    let (hidden, experts) = (dims.shape.hidden, dims.shape.moe.experts);
    let eps = crate::family::spec::QWEN3_6_35B_A3B.rms_norm_eps;
    let bytes = region.bytes();
    let read_f32 = |tensor: &crate::weights::GgufTensor, len: usize, what: &str| {
        let range = tensor.abs_range();
        let start = usize::try_from(range.start).map_err(|_| {
            GuessError::BadInput(format!(
                "tiered guess: {what} offset {} overflows usize",
                range.start
            ))
        })?;
        let end = start
            .checked_add(tensor.byte_len() as usize)
            .ok_or_else(|| {
                GuessError::BadInput(format!("tiered guess: {what} length overflows usize"))
            })?;
        let slice = bytes.get(start..end).ok_or_else(|| {
            GuessError::BadInput(format!(
                "tiered guess: {what} range {start}..{end} is outside the file"
            ))
        })?;
        if tensor.ggml_type() != crate::weights::GgufType::F32
            || tensor.element_count() != len as u64
        {
            return Err(GuessError::BadInput(format!(
                "tiered guess: {what} is not F32 of {len} values"
            )));
        }
        let (words, _) = slice.as_chunks::<4>();
        Ok(words
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect::<Vec<f32>>()
            .into())
    };
    let mut routers = Vec::with_capacity(dims.shape.kinds.len());
    for layer in 0..dims.shape.kinds.len() {
        let router = header
            .tensor(&format!("blk.{layer}.ffn_gate_inp.weight"))
            .ok_or_else(|| {
                GuessError::BadInput(format!(
                    "tiered guess: blk.{layer}.ffn_gate_inp.weight is missing"
                ))
            })?;
        let norm = header
            .tensor(&format!("blk.{layer}.post_attention_norm.weight"))
            .ok_or_else(|| {
                GuessError::BadInput(format!(
                    "tiered guess: blk.{layer}.post_attention_norm.weight is missing"
                ))
            })?;
        routers.push(LayerRouter {
            router: read_f32(router, experts * hidden, "the router matrix")?,
            norm_weight: read_f32(norm, hidden, "the post-attention norm weight")?,
        });
    }
    RouterGuess::new(routers, hidden, experts, eps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::qwen::qwen36::cuda::common_tests::dims;

    #[test]
    fn the_tier_kernel_is_the_per_32_group_grid_never_q8_k() {
        let want_policy = crate::kernels::cuda::q8_quant_policy();
        assert!(
            matches!(tier_kernel(), ExpertKernel::Q8g(_, policy) if policy == want_policy),
            "{:?}",
            tier_kernel()
        );
        let shape = ExpertShape {
            hidden: 256,
            inter: 256,
        };
        let pool = tier_pool(2, shape).expect("a pool");
        assert!(
            matches!(pool.kernel(), ExpertKernel::Q8g(_, policy) if policy == want_policy),
            "{:?}",
            pool.kernel()
        );
        assert_eq!(pool.threads(), 2);
    }

    #[test]
    fn a_tiered_load_drops_exactly_the_routed_expert_stacks() {
        let names = [
            "token_embd.weight",
            "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
            "blk.0.ffn_gate_shexp.weight",
            "blk.39.ffn_down_exps.weight",
            "output.weight",
        ];
        assert_eq!(
            names_without_experts(&names),
            [
                "token_embd.weight",
                "blk.0.ffn_gate_inp.weight",
                "blk.0.ffn_gate_shexp.weight",
                "output.weight"
            ]
        );
    }

    #[test]
    fn the_bank_geometry_comes_from_the_step_dims() {
        let dims = dims();
        let geometry = geometry_of(&dims, [GgufType::Q4K; 3]);
        assert_eq!(geometry.hidden, dims.shape.hidden);
        assert_eq!(geometry.inter, dims.shape.moe.inter);
        assert_eq!(geometry.top_k, dims.shape.moe.top_k);
    }

    #[test]
    fn a_fit_plan_funds_no_cold_staging_on_the_one_token_arm() {
        assert!(funds_cold_staging(&SlotRequest::Fit, true));
        assert!(!funds_cold_staging(&SlotRequest::Fit, false));
        assert!(funds_cold_staging(&SlotRequest::Exactly(8), false));
        // The plan itself: with room for the whole target, every plan but a `Fit` one on
        // the one-token arm funds it.
        let dims = dims();
        let geometry = geometry_of(&dims, [GgufType::Q4K; 3]);
        let stagings = (dims.shape.kinds.len(), 1);
        let funded = |request: &SlotRequest, chunk_arm: bool| {
            cold_cap_for(
                request,
                chunk_arm,
                u64::MAX,
                geometry,
                stagings,
                geometry.top_k,
                0,
            )
        };
        assert!(funded(&SlotRequest::Fit, true) > 0);
        assert_eq!(funded(&SlotRequest::Fit, false), 0);
        assert!(funded(&SlotRequest::Exactly(8), false) > 0);
    }

    #[test]
    fn auto_slots_fit_whole_layer_sets_above_the_reserve_up_to_the_model_limit() {
        for geometry in [
            ExpertBankGeometry::q4k(2048, 512, 8),
            ExpertBankGeometry::q4k(1024, 256, 4),
        ] {
            for layers in [12, 40] {
                let minimum = geometry.top_k;
                let experts = 32;
                let reserve = 1 << 30;
                let slot_set = ExpertBank::bytes_for(geometry, minimum).unwrap() / minimum as u64
                    * layers as u64;
                let fit = |free| {
                    admit_banks(
                        free,
                        geometry,
                        layers,
                        SlotRequest::Fit,
                        experts,
                        reserve,
                        0,
                    )
                };
                assert!(fit(reserve + slot_set * minimum as u64 - 1).is_err());
                for (sets, extra, want) in [
                    (minimum, 0, minimum),
                    (18, slot_set - 1, 18),
                    (19, 0, 19),
                    (64, 0, experts),
                ] {
                    let free = reserve + slot_set * sets as u64 + extra;
                    assert_eq!(fit(free).unwrap(), want);
                    assert!(
                        ExpertBank::bytes_for(geometry, want).unwrap() * layers as u64
                            <= free - reserve
                    );
                }
                assert_eq!(
                    admit_banks(
                        reserve + 28 * slot_set,
                        geometry,
                        layers,
                        SlotRequest::Exactly(16),
                        experts,
                        reserve,
                        0
                    )
                    .unwrap(),
                    16
                );
                assert!(
                    admit_banks(
                        u64::MAX,
                        geometry,
                        layers,
                        SlotRequest::Exactly(experts + 1),
                        experts,
                        reserve,
                        0
                    )
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn a_plan_that_does_not_fit_is_refused_naming_the_budget() {
        let geometry = geometry_of(&dims(), [GgufType::Q4K; 3]);
        let top_k = geometry.top_k as u64;
        let slot_set = ExpertBank::bytes_for(geometry, geometry.top_k).unwrap() / top_k * 40;
        let plan = SlotRequest::Exactly;
        let reserve = 1 << 30;
        // 40 slots per layer need 40 sets; a card with room for 39 plus the reserve refuses.
        let free = reserve + 39 * slot_set;
        let refusal = admit_banks(free, geometry, 40, plan(40), 256, reserve, 0);
        match refusal {
            Err(EngError::MemoryPlan(message)) => {
                assert!(message.contains("40 slots per layer"), "{message}");
                assert!(message.contains(&free.to_string()), "{message}");
                assert!(message.contains("minimum expert bank"), "{message}");
            }
            other => panic!("39 slots of room must refuse 40: {other:?}"),
        }
        assert!(admit_banks(free, geometry, 40, plan(39), 256, reserve, 0).is_ok());
        assert!(
            admit_banks(
                reserve + 40 * slot_set,
                geometry,
                40,
                plan(40),
                256,
                reserve,
                0
            )
            .is_ok()
        );
    }

    #[test]
    fn slot_bytes_of_expert_index_match_expert_bank_bytes_for() {
        let dims = dims();
        for quant in [
            [GgufType::Q4K; 3],
            [GgufType::Q5K, GgufType::Q6K, GgufType::Q4K],
            [GgufType::Q80; 3],
        ] {
            let geom = geometry_of(&dims, quant);
            let bank_per_slot = bank_slot_bytes(geom).unwrap();
            let block_per_slot = quant
                .iter()
                .zip([
                    (dims.shape.moe.inter, dims.shape.hidden),
                    (dims.shape.moe.inter, dims.shape.hidden),
                    (dims.shape.hidden, dims.shape.moe.inter),
                ])
                .map(|(ty, (rows, cols))| {
                    (rows as u64) * ((cols as u64) / ty.block_elems()) * ty.block_bytes()
                })
                .sum::<u64>();
            assert_eq!(bank_per_slot, block_per_slot);
        }
    }
}
