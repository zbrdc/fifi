//! Raon-1 CUDA startup builder over shared [`LoopStep`] and [`CardDevice`].
//!
//! Shared `family::step` modules execute all chunk walks, decode steps, graph replay, KV state,
//! pooled sessions, snapshots, progressive KV, MoE eviction, and compact scoring.
//! This module retains Raon-1 GGUF selection, MLA factor upload, and joined convolution tap upload.
//! It also keeps the admission demand summary and a `#[cfg(test)]` [`Raon1Device`] wrapper over
//! [`CardDevice`] (`LoopStep` owns `Rc<CudaWeights>` directly and frees it on drop).

use std::path::Path;
use std::rc::Rc;

use super::recipe::{CONV, CONVS, build_loop_layers};
use super::reference::{Hyper, hyper};
use super::{LOOP_CORE, Raon1Model, Raon1Spec, TableDemand, open_raon1, planned_loop_passes};
use crate::EngError;
use crate::family::kv_disk::RecurrenceDescriptor;
use crate::family::mem::DEVICE;
use crate::family::mem::moe_evict::{
    MoeActivationKind, MoeEvictConfig, MoeEvictQualificationEnvelope, MoeEvictStructuralProfile,
};
use crate::family::project::cuda::{
    BorrowedLoader, CudaWeight, CudaWeights, LoadOptions, Reserve, WeightLayout, served_admission,
};
use crate::family::step::attend::latent;
use crate::family::step::card_device::{CardDevice, embed_table_keep_free};
use crate::family::step::dormant_exec::{StepPlanSpec, plan_device_kv_tier_for_store};
use crate::family::step::expert_store::CompactedExpertStore;
use crate::family::step::layout::PositionEncoding;
use crate::family::step::loop_shape::LoopShape;
use crate::family::step::loop_step::step::{
    LoopStep, MixedSiteConfig, Routing, StepExtensions, StepSpec,
};
use crate::family::step::progressive_kv as prog_kv;
use crate::family::step::recipe::{Layer, Mixer};
use crate::family::step::scratch::{ChannelDeltaScratchSpec, LoopStepScratchSpec};
use crate::family::step::tail::f32_bytes;
use crate::family::step::{delta, ffn, moe};
use crate::kernels::cuda::{CudaContext, DeviceBuffer};
use crate::weights::{GgufHeader, GgufType};

/// Token rows per chunk for the shared `LoopArena` scratch.
pub(crate) const CHUNK: usize = 1024;

fn check_cuda_geometry(spec: &Raon1Spec) -> Result<(), EngError> {
    let rope = spec.kv_a_width.saturating_sub(spec.kv_latent);
    if spec.head_dim == 128
        && spec.v_head == 128
        && spec.kv_latent == 512
        && rope == 64
        && spec.k_head == 128
        && spec.streams == 4
        && spec.heads.is_multiple_of(8)
    {
        return Ok(());
    }
    Err(EngError::Checkpoint(format!(
        "raon1 cuda: unsupported kernel geometry (head_dim={}, v_head={}, kv_latent={}, rope={rope}, k_head={}, streams={}, heads={})",
        spec.head_dim, spec.v_head, spec.kv_latent, spec.k_head, spec.streams, spec.heads
    )))
}

fn spec_moe_dims(spec: &Raon1Spec) -> moe::Dims {
    moe::Dims {
        hidden: spec.hidden as usize,
        inner: spec.moe_inter as usize,
        experts: spec.experts as usize,
        used: spec.experts_used as usize,
        gated_shared: false,
    }
}

const MIN_CONTEXT: usize = 2048;
const MAX_CONTEXT: usize = 262_144;
const EXTENDED_MAX_CONTEXT: usize = 524_288;

/// Session-pooling load mode requested by the Raon-1 serving entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RaonLoadMode {
    ForceSerial,
    ForcePooled,
    Auto,
}

/// Loaded Raon-1 serving bundle backed by shared [`CardDevice`] and [`LoopStep`].
pub(crate) struct OpenedRaon1Card {
    pub(crate) card: CardDevice,
    pub(crate) header: GgufHeader,
    pub(crate) pos_enc: PositionEncoding,
    pub(crate) pooled: bool,
    pub(crate) ceiling: usize,
    pub(crate) trained_ceiling: usize,
    pub(crate) device_load_ms: f64,
}

fn kv_bytes_per_position(spec: &Raon1Spec, layers: &[Layer]) -> u64 {
    layers
        .iter()
        .filter(|layer| matches!(layer.mixer, Mixer::Attend { .. }))
        .count() as u64
        * spec.kv_a_width
        * 2
}

fn parse_max_context(raw: &str) -> Result<usize, EngError> {
    let val = raw.trim().parse::<usize>().map_err(|_| {
        EngError::BadRequest(format!(
            "FIFI_RAON_MAX_CONTEXT={raw:?} is not a valid integer"
        ))
    })?;
    if !(MIN_CONTEXT..=EXTENDED_MAX_CONTEXT).contains(&val) || !val.is_multiple_of(256) {
        return Err(EngError::BadRequest(format!(
            "FIFI_RAON_MAX_CONTEXT={val} must be a multiple of 256 in {MIN_CONTEXT}..={EXTENDED_MAX_CONTEXT}"
        )));
    }
    Ok(val)
}

fn planned_max_context() -> Result<usize, EngError> {
    let Some(raw) = std::env::var_os("FIFI_RAON_MAX_CONTEXT") else {
        return Ok(MAX_CONTEXT);
    };
    let text = raw
        .to_str()
        .ok_or_else(|| EngError::BadRequest("FIFI_RAON_MAX_CONTEXT must be UTF-8".into()))?;
    parse_max_context(text)
}

fn raon_position_encoding(hy: &Hyper) -> PositionEncoding {
    PositionEncoding::rotary(hy.rope_dim, 10_000.0, 1.0, 0, [0, 0, 0], None)
}

fn raon_plan_spec(
    spec: &Raon1Spec,
    layers: &[Layer],
    hy: &Hyper,
) -> Result<StepPlanSpec, EngError> {
    let (heads, head_dim) = (spec.heads as usize, spec.head_dim as usize);
    let width = heads * head_dim;
    let conv_taps = (spec.conv_kernel as usize).saturating_sub(1);
    let delta_slots = layers
        .iter()
        .filter(|l| matches!(l.mixer, Mixer::Delta { .. }))
        .count();
    let attend_slots = layers
        .iter()
        .filter(|l| matches!(l.mixer, Mixer::Attend { .. }))
        .count();
    StepPlanSpec::from_parts(
        "raon1",
        [
            delta_slots,
            3 * conv_taps * width,
            heads * head_dim * head_dim,
            attend_slots,
        ],
        [heads, 1, spec.kv_a_width as usize],
        false,
        (hy.rope_dim, [0, 0, 0, 0], 10_000.0, 1.0, 0),
    )
    .with_single_plane_kv()
    .with_layers_of(layers)
}

fn raon_scratch_spec(spec: &Raon1Spec, fixup_bytes: usize) -> LoopStepScratchSpec {
    let heads = spec.heads as usize;
    let width = (spec.heads * spec.head_dim) as usize;
    let rope = (spec.kv_a_width - spec.kv_latent) as usize;
    LoopStepScratchSpec {
        rows: CHUNK,
        hidden: spec.hidden as usize,
        streams: spec.streams as usize,
        ff: (spec.dense_inter as usize).max(spec.moe_inter as usize),
        // Match `LoopStep`'s `open_rows_and_moe` formula (`qkvz_row(shape) + 2 * value_heads`).
        proj_width: 4 * width + 2 * heads,
        conv_width: 3 * width,
        value_width: width,
        q_width: 0,
        kv_width: spec.kv_a_width as usize,
        vocab: spec.vocab as usize,
        fixup: fixup_bytes,
        q8_kv: false,
        mixed_site: true,
        channel_delta: Some(ChannelDeltaScratchSpec {
            time_step_rank: spec.time_step_rank as usize,
            heads,
            width,
        }),
        latent: Some(crate::family::step::scratch::LatentScratchSpec {
            heads,
            head_dim: spec.v_head as usize,
            key_dim: spec.k_head as usize,
            rank: spec.kv_latent as usize,
            rot_dims: rope,
            query_rank: spec.q_lora as usize,
        }),
        indexer: None,
        dsa: None,
        moe: Some(spec_moe_dims(spec)),
        gated: None,
        ngram: None,
        ungated_moe: None,
    }
}

fn carried_state_bytes(spec: &Raon1Spec, layers: &[Layer], hy: &Hyper) -> Result<u64, EngError> {
    let layout = raon_plan_spec(spec, layers, hy)?.state_layout(0, false)?;
    let plan = crate::family::step::scratch::Count::default();
    crate::family::step::state::State::from_layout(&plan, &layout)?;
    let delta_layers = spec.layers - spec.mla_layers.len();
    let taps =
        delta_layers * 3 * (spec.heads * spec.head_dim) as usize * spec.conv_kernel as usize * 4;
    Ok(plan.total() + taps as u64)
}

/// The fixed demand of a card load beside its weights. It holds the work bytes, the headroom and
/// the bytes of the device embedding table. `CardDevice::new_for_shape` uploads that table after
/// the weight load.
fn step_fixed_demand(work_base: u64, embed_table_bytes: u64) -> u64 {
    work_base
        .saturating_add(DEVICE.raon_headroom)
        .saturating_add(embed_table_bytes)
}

/// Computes `(passes, layers, mla_of_slot, [kv_per_position, work_base, scratch_bytes])` for
/// startup and server admission using the shared `LoopStep` scratch and state layout formulas.
#[allow(clippy::type_complexity)]
pub(crate) fn plan_demand_summary(
    spec: &Raon1Spec,
    hy: &Hyper,
    fixup_bytes: usize,
) -> Result<(usize, Vec<Layer>, Vec<usize>, [u64; 3]), EngError> {
    check_cuda_geometry(spec)?;
    let passes = planned_loop_passes()?;
    let (layers, mla_of_slot) = build_loop_layers(spec, hy, passes)?;
    let kv = kv_bytes_per_position(spec, &layers);
    let mla =
        (spec.mla_layers.len() * 2 * (spec.heads * spec.kv_latent * spec.head_dim) as usize * 4)
            as u64;
    let scratch_bytes = crate::family::step::scratch::plan_loop_step_scratch_bytes(
        &raon_scratch_spec(spec, fixup_bytes),
    )?;
    let work = mla + scratch_bytes + carried_state_bytes(spec, &layers, hy)?;
    Ok((passes, layers, mla_of_slot, [kv, work, scratch_bytes]))
}

struct PreparedRaon1Load {
    ctx: Rc<CudaContext>,
    model: Raon1Model,
    hy: Hyper,
    layers: Vec<Layer>,
    recurrence: RecurrenceDescriptor,
    factors: Vec<latent::LatentFactors>,
    mla_of_slot: Vec<usize>,
    derived: CudaWeights,
    weights: CudaWeights,
    expert_store: Option<CompactedExpertStore>,
    ceiling: usize,
    trained_ceiling: usize,
    initial_cells: usize,
    kv_per_position: u64,
    pooled: bool,
    auto_park_qualified: bool,
    t_start: std::time::Instant,
    profile_on: bool,
    timings_ms: [f64; 4],
}

fn upload_mla_and_conv(
    ctx: &CudaContext,
    model: &Raon1Model,
    spec: &Raon1Spec,
) -> Result<(Vec<latent::LatentFactors>, CudaWeights), EngError> {
    let mut factors = Vec::with_capacity(spec.mla_layers.len());
    for &layer in &spec.mla_layers {
        let upload = |name: &str| -> Result<DeviceBuffer, EngError> {
            ctx.upload_weight(&f32_bytes(&model.read_f32(&format!("blk.{layer}.{name}"))?))
        };
        factors.push(latent::LatentFactors {
            wk_b: upload("attn_k_b.weight")?,
            wv_b: upload("attn_v_b.weight")?,
        });
    }
    crate::family::mem::alloc_sampler::sample("raon1_mla_factors");
    let mut conv = Vec::new();
    let width = (spec.heads * spec.head_dim) as usize;
    for layer in (0..spec.layers).filter(|layer| !spec.mla_layers.contains(layer)) {
        let mut taps = Vec::with_capacity(3 * width * spec.conv_kernel as usize);
        for name in CONVS {
            taps.extend(model.read_f32(&format!("blk.{layer}.{name}.weight"))?);
        }
        conv.push(CudaWeight::Raw {
            name: format!("blk.{layer}.{CONV}"),
            ty: GgufType::F32,
            buffer: ctx.upload_weight(&f32_bytes(&taps))?,
        });
    }
    Ok((factors, CudaWeights::from_weights(conv)?))
}

/// Loads the weights and plans the context ceiling of one Raon-1 card. `table` says whether the
/// fixed demand carries the device embedding table's bytes ([`TableDemand::Carry`]) or leaves
/// them out ([`TableDemand::Omit`]).
fn load_raon1_parts(
    path: &Path,
    context_limit: Option<usize>,
    mode: RaonLoadMode,
    table: TableDemand,
    announce: &mut dyn FnMut(usize),
) -> Result<PreparedRaon1Load, EngError> {
    crate::family::mem::alloc_sampler::phase("load");
    let profile_on = std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1");
    let t_start = std::time::Instant::now();
    let t_open = std::time::Instant::now();
    let model = open_raon1(path, None)?;
    let spec = model.spec();
    check_cuda_geometry(spec)?;
    let hy = hyper(&model, spec)?;
    if !hy.weights_norm {
        return Err(EngError::Checkpoint(
            "raon1: the shared router normalizes the selected weights; expert_weights_norm is false in this file"
                .into(),
        ));
    }
    let gguf_open_ms = t_open.elapsed().as_secs_f64() * 1e3;
    let t_ctx = std::time::Instant::now();
    let ctx = Rc::new(CudaContext::with_admission(&served_admission())?);
    let _binding = crate::family::mem::alloc_sampler::bind_context(&ctx);
    crate::family::mem::alloc_sampler::sample("raon1_context");
    let cuda_ctx_ms = t_ctx.elapsed().as_secs_f64() * 1e3;
    let fixup = ctx.gemm_q_fixup_bytes()?;
    let (passes, layers, mla_of_slot, [kv_per_position, work_base, scratch_bytes]) =
        plan_demand_summary(spec, &hy, fixup)?;
    // The headroom already covers the keep-free base, the larger of `DEVICE.runtime_overhead_floor`
    // and `DEVICE.embedding_table_reserve`, so only the table's own bytes are added: with
    // `TableDemand::Carry` the fixed demand, the context ceiling and the loader reserve all carry
    // them. With `TableDemand::Omit` they leave the table out, and `CardDevice::new_for_shape`
    // uploads it only where it fits beside `DEVICE.embedding_table_reserve`.
    let table_bytes = match table {
        TableDemand::Carry => embed_table_keep_free(model.weights(), true).1,
        TableDemand::Omit => 0,
    };
    let state_and_margin = step_fixed_demand(work_base, table_bytes);
    let recurrence = RecurrenceDescriptor {
        passes,
        core: LOOP_CORE,
        adapter: String::new(),
    };
    let names: Vec<String> = spec
        .inventory_with_effort(model.effort_layers())
        .into_iter()
        .map(|e| e.name)
        .filter(|n| {
            n != "token_embd.weight"
                && !n.ends_with("attn_k_b.weight")
                && !n.ends_with("attn_v_b.weight")
                && !CONVS.iter().any(|c| n.ends_with(&format!("{c}.weight")))
        })
        .collect();
    let dense = crate::family::step::recipe::dense_tensors(&layers, Some("output.weight"));
    let dense_refs: Vec<&str> = dense.iter().map(String::as_str).collect();
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let tensors = crate::family::project::cuda::native_load_bytes_with_dense(
        model.weights(),
        &name_refs,
        &dense_refs,
    )?;
    let evict_cfg = MoeEvictConfig::from_env()?;
    let target_kv = context_limit.unwrap_or(MIN_CONTEXT).max(MIN_CONTEXT) as u64;
    let free_boot = u64::try_from(ctx.memory_info()?.free).unwrap_or(0);
    let fits_boot = tensors
        .saturating_add(state_and_margin)
        .saturating_add(target_kv.saturating_mul(kv_per_position))
        <= free_boot;
    let evict_cfg = evict_cfg.resolve_for_cuda_path(
        &ctx,
        MoeEvictStructuralProfile::routed_step(
            spec.layers.saturating_sub(spec.leading_dense),
            spec.experts as usize,
            spec.experts_used as usize,
            MoeActivationKind::Situ,
            false,
            mode != RaonLoadMode::ForceSerial,
        ),
        MoeEvictQualificationEnvelope::Unqualified,
        fits_boot,
        false,
    )?;
    let (load_names, fixed, routed_bytes, host_expert_bytes) =
        crate::family::step::expert_store::plan_or_filter_routed_load(
            "raon1",
            &ctx,
            model.weights(),
            &layers,
            &name_refs,
            &dense_refs,
            &[],
            evict_cfg.enabled,
            tensors,
            state_and_margin,
            kv_per_position,
            target_kv,
            &["FIFI_HOST_EXPERT_BYTES"],
        )?;
    let free = u64::try_from(ctx.memory_info()?.free).unwrap_or(u64::MAX);
    let max_context = planned_max_context()?;
    let logical_max = context_limit.map_or(max_context, |req| req.min(max_context));
    let (prog_active, prog_trained, prog_req) =
        prog_kv::initial_budget_for_progressive_kv(context_limit, max_context)?;
    let (plan_trained, plan_requested) = if mode != RaonLoadMode::ForceSerial {
        (prog_trained, prog_req)
    } else {
        (max_context, context_limit)
    };
    // The budgeted store charges its staging reserve against what stays free after the step
    // floor. A ceiling that leaves exactly the routed bytes compacts the store by that reserve,
    // and a compacted store without the mailbox loses CUDA-graph replay. The ceiling therefore
    // reserves the store's overhead first when the card has room for it, which leaves room for
    // every expert. A card without room plans the compacting ceiling, where the store sheds slots
    // to fund the step. The overhead is the staging reserve plus one KV block of 256 rows, a
    // cushion for the dense loader's alignment drift.
    let store_overhead = if evict_cfg.enabled {
        evict_cfg
            .staging_reserve_bytes
            .saturating_add(256_u64.saturating_mul(kv_per_position))
    } else {
        0
    };
    let ceiling = crate::family::engine_announce::plan_context_with_reserve(
        "raon1",
        crate::family::engine_announce::ContextBudget {
            free,
            fixed,
            per_position: kv_per_position,
            trained: plan_trained,
            requested: plan_requested,
            floor: MIN_CONTEXT,
            align: 256,
        },
        store_overhead,
    )?;
    announce(ceiling);
    let t_weights = std::time::Instant::now();
    // Both loads reserve the same step floor: the context ceiling, the work bytes with the
    // table's bytes (zero under `TableDemand::Omit`), and the headroom.
    let step_reserve = Reserve {
        kv_cache: ceiling as u64 * kv_per_position,
        work: work_base.saturating_add(table_bytes),
        headroom: DEVICE.raon_headroom,
    };
    let (weights, expert_store) = if evict_cfg.enabled {
        // The budgeted startup loads the non-routed weights itself and sizes the store against
        // what stays free for the step. The dense load therefore reserves the step floor alone;
        // the routed experts are the store's, and it plans its own slots.
        let step_floor_bytes = step_reserve
            .kv_cache
            .saturating_add(step_reserve.work)
            .saturating_add(step_reserve.headroom);
        let situ_join = ffn::Join::Situ {
            beta: hy.situ_beta,
            linear_beta: hy.situ_linear_beta,
        };
        let (weights, store) =
            crate::family::step::expert_store::open_evict_store_without_routed_budgeted(
                &ctx,
                &model.weights_arc(),
                Some(path),
                &layers,
                spec_moe_dims(spec),
                situ_join,
                CHUNK,
                kv_per_position,
                evict_cfg,
                step_floor_bytes,
                |load_ctx: &Rc<CudaContext>| {
                    let weights = BorrowedLoader::new(load_ctx)?.load_sliced_dense(
                        model.weights(),
                        &load_names,
                        &dense_refs,
                        &[],
                        LoadOptions {
                            reserve: step_reserve,
                            drop_page_cache: None,
                            layout: WeightLayout::Native,
                        },
                        &[],
                        host_expert_bytes,
                    )?;
                    crate::family::mem::alloc_sampler::sample("raon1_weights");
                    Ok(weights)
                },
                // Raon-1's planner (`plan_device_kv_tier_for_store`) measures free VRAM with no
                // planning probe alive, so no probe footprint adds to the step floor.
                |_weights: &CudaWeights| Ok(0),
            )?;
        crate::family::mem::alloc_sampler::sample("raon1_expert_store");
        evict_cfg.log_armed("raon1", store.routed_layer_count());
        (weights, Some(store))
    } else {
        // The dense load keeps the routed experts on the device: its work bytes add them.
        let reserve = Reserve {
            work: step_reserve.work.saturating_add(routed_bytes),
            ..step_reserve
        };
        let loader = BorrowedLoader::new(&ctx)?;
        let weights = loader.load_sliced_dense(
            model.weights(),
            &load_names,
            &dense_refs,
            &[],
            LoadOptions {
                reserve,
                drop_page_cache: None,
                layout: WeightLayout::Native,
            },
            &[],
            host_expert_bytes,
        )?;
        crate::family::mem::alloc_sampler::sample("raon1_weights");
        (weights, None)
    };
    let weights_upload_ms = t_weights.elapsed().as_secs_f64() * 1e3;
    let t_mla = std::time::Instant::now();
    let (factors, derived) = upload_mla_and_conv(&ctx, &model, spec)?;
    let mla_conv_ms = t_mla.elapsed().as_secs_f64() * 1e3;
    let auto_park_qualified = crate::family::session_park::eval_cuda_scoped_auto_pool(
        &ctx,
        "raon1",
        ceiling,
        carried_state_bytes(spec, &layers, &hy)?,
        kv_per_position,
        crate::kernels::cuda::resident::step_params::STEP_PARAMS_BYTES as u64,
        DEVICE.raon_headroom.saturating_add(scratch_bytes),
        mode == RaonLoadMode::Auto,
    )?;
    let pooled = match mode {
        RaonLoadMode::ForceSerial => false,
        RaonLoadMode::ForcePooled => true,
        RaonLoadMode::Auto => auto_park_qualified,
    };
    let initial_cells = if pooled {
        crate::family::cell_pool::INITIAL_CELLS.min(ceiling)
    } else {
        ceiling
    };
    let trained_ceiling = if expert_store.is_some() || (prog_active && pooled) {
        logical_max.max(ceiling)
    } else {
        ceiling
    };
    drop(_binding);
    Ok(PreparedRaon1Load {
        ctx,
        model,
        hy,
        layers,
        recurrence,
        factors,
        mla_of_slot,
        derived,
        weights,
        expert_store,
        ceiling,
        trained_ceiling,
        initial_cells,
        kv_per_position,
        pooled,
        auto_park_qualified,
        t_start,
        profile_on,
        timings_ms: [gguf_open_ms, cuda_ctx_ms, weights_upload_ms, mla_conv_ms],
    })
}

fn build_raon1_card(
    parts: PreparedRaon1Load,
) -> Result<(CardDevice, Raon1Model, PositionEncoding, bool, bool, f64), EngError> {
    let t_step = std::time::Instant::now();
    let ctx_for_binding = Rc::clone(&parts.ctx);
    let _binding = crate::family::mem::alloc_sampler::bind_context(&ctx_for_binding);
    let spec = parts.model.spec();
    let (hidden, heads, head_dim) = (
        spec.hidden as usize,
        spec.heads as usize,
        spec.head_dim as usize,
    );
    let (width, rope) = (
        heads * head_dim,
        (spec.kv_a_width - spec.kv_latent) as usize,
    );
    let (kv_a_width, moe_inter, vocab) = (
        spec.kv_a_width as usize,
        spec.moe_inter as usize,
        spec.vocab as usize,
    );
    let plan_spec = raon_plan_spec(spec, &parts.layers, &parts.hy)?;
    let tier_plan = plan_device_kv_tier_for_store(
        &parts.ctx,
        "raon1",
        parts.initial_cells,
        parts.kv_per_position,
        DEVICE.raon_headroom,
        parts.expert_store.as_ref(),
    )?;
    let latent_dims = latent::Dims {
        heads,
        head_dim: spec.v_head as usize,
        key_dim: spec.k_head as usize,
        rank: spec.kv_latent as usize,
        rot_dims: rope,
        query_rank: spec.q_lora as usize,
        scale: 1.0 / ((spec.k_head as usize + rope) as f32).sqrt(),
        eps: parts.hy.latent_eps,
    };
    let shape = LoopShape {
        hidden,
        feed_forward: moe_inter,
        heads_q: heads,
        heads_kv: 1,
        head_dim: kv_a_width,
        delta_key_heads: heads,
        delta_key_dim: head_dim,
        delta_value_heads: heads,
        delta_value_dim: head_dim,
        conv_kernel: spec.conv_kernel as usize,
        vocab,
        context: parts.trained_ceiling,
        eps: parts.hy.norm_eps,
    };
    let desc = StepSpec {
        family: "raon1",
        shape,
        routing: Routing::PLAIN,
        layers: parts.layers,
        experts: Some((spec.experts as usize, spec.experts_used as usize)),
        gated_shared: false,
        dense_ff: spec.dense_inter as usize,
        shared_ff: moe_inter,
        has_gate: false,
        delta_dims: delta::Dims {
            key_heads: heads,
            key_dim: head_dim,
            value_heads: heads,
            value_dim: head_dim,
            conv_kernel: spec.conv_kernel as usize,
            conv_dim: 3 * width,
        },
        attn_dims: crate::family::step::attend::Dims {
            heads,
            kv_heads: 1,
            head_dim: kv_a_width,
            scale: latent_dims.scale,
            eps: parts.hy.latent_eps,
            rot_dims: rope,
            freq_base: 10_000.0,
            row_splits: 1,
        },
        attn_slot_dims: Vec::new(),
        attn_slot_window: Vec::new(),
        inv_freq: Vec::new(),
        softcap: None,
        embed_norm_eps: None,
        mamba_dims: None,
        ungated_moe_rule: None,
        extensions: StepExtensions {
            streams: spec.streams as usize,
            mixed_site: Some(MixedSiteConfig {
                eps: parts.hy.hc_eps,
                magnitude: parts.hy.hc_magnitude,
            }),
            ffn_join: ffn::Join::Situ {
                beta: parts.hy.situ_beta,
                linear_beta: parts.hy.situ_linear_beta,
            },
            forward_steer: crate::family::raon::raon1::forward_steer_for_passes(
                parts.model.effort(),
                spec,
                parts.recurrence.passes,
            )?,
            channel_delta: Some(ChannelDeltaScratchSpec {
                time_step_rank: spec.time_step_rank as usize,
                heads,
                width,
            }),
            latent: Some(latent::LatentExtension {
                dims: latent_dims,
                factors: parts.factors,
                slot_to_factor: parts.mla_of_slot,
            }),
            derived_weights: Some(parts.derived),
            recurrence: Some((parts.recurrence, spec.layers)),
            ..StepExtensions::default()
        },
        plan_spec,
    };
    let mut expert_store = parts.expert_store;
    let has_expert_store = expert_store.is_some();
    let mut step = LoopStep::open_spec_with_dormant_plan(
        parts.ctx,
        Rc::new(parts.weights),
        desc,
        parts.initial_cells,
        false,
        None,
        (None, Some(tier_plan)),
        &mut expert_store,
        has_expert_store,
        parts.trained_ceiling,
        CHUNK,
        None,
        (1, DEVICE.raon_headroom),
    )?;
    step.configure_pooled_admission(
        parts.ceiling,
        parts.trained_ceiling,
        parts.auto_park_qualified,
        DEVICE.raon_headroom,
    );
    let card = CardDevice::new_for_shape(step, &parts.model.weights_arc(), vocab, hidden, 0)?;
    let total_ms = parts.t_start.elapsed().as_secs_f64() * 1e3;
    if parts.profile_on {
        let r = |v: f64| (v * 10.0).round() / 10.0;
        let [gguf_open_ms, cuda_ctx_ms, weights_upload_ms, mla_conv_ms] = parts.timings_ms;
        eprintln!(
            "fifi: load_profile {}",
            serde_json::json!({
                "family": "raon1",
                "phase": "device_load",
                "gguf_open_ms": r(gguf_open_ms),
                "cuda_ctx_ms": r(cuda_ctx_ms),
                "weights_upload_ms": r(weights_upload_ms),
                "mla_conv_ms": r(mla_conv_ms),
                "step_state_embed_ms": r(t_step.elapsed().as_secs_f64() * 1e3),
                "total_ms": r(total_ms),
            })
        );
    }
    let pos_enc = raon_position_encoding(&parts.hy);
    Ok((
        card,
        parts.model,
        pos_enc,
        parts.pooled,
        parts.auto_park_qualified,
        total_ms,
    ))
}

/// Opens Raon-1 once onto shared [`CardDevice`] + [`LoopStep<'static>`].
/// `LoopStep` owns `Rc<CudaWeights>` directly and releases device memory on drop. `table` says
/// whether the fixed demand carries the device embedding table's bytes.
pub(crate) fn open_raon1_card(
    path: &Path,
    context_limit: Option<usize>,
    mode: RaonLoadMode,
    table: TableDemand,
    announce: &mut dyn FnMut(usize),
) -> Result<OpenedRaon1Card, EngError> {
    let parts = load_raon1_parts(path, context_limit, mode, table, announce)?;
    let (ceiling, trained_ceiling) = (parts.ceiling, parts.trained_ceiling);
    let (card, model, pos_enc, pooled, _auto_park, device_load_ms) = build_raon1_card(parts)?;
    Ok(OpenedRaon1Card {
        card,
        header: model.weights().header().clone(),
        pos_enc,
        pooled,
        ceiling,
        trained_ceiling,
        device_load_ms,
    })
}

#[cfg(test)]
pub(crate) use test_harness::{
    HeadRows, Raon1Device, Raon1Part, Stage, state_layout, visit_layers,
};

#[cfg(test)]
mod test_harness {
    use super::*;
    use crate::family::mem::moe_evict::{MoeEvictReport, ReclaimDisposition};
    use crate::family::mem::moe_heat::MoeHeatReport;
    use crate::family::mem::resource_ledger::{
        PooledKvBackingSummary, ResourceLedger, VmmAdmission,
    };
    use crate::family::sampler::Sampler;
    use crate::family::session::Kept;
    use crate::family::session_park::{OpenedSessionPark, SessionParkMode};
    use crate::family::step::expert_store::CompactedExpertStore;
    use crate::family::step::layout::StepStateLayout;
    use crate::family::step::loop_step::step::{LoopPart, LoopPrefixPath};
    use crate::family::step::pooled_host::PooledDeviceStep;
    use crate::family::step::progressive_kv::{
        ExpertResidencyOp, ExpertResidencyOpResult, StepProgressiveKvCoordinator,
    };
    use crate::family::step::recipe::{looped_visits, number_slots};
    use crate::family::step::snapshot::{SnapshotShape, StateSnapshot};
    use crate::family::step::state::{AsyncSnapshotImport, State};
    use crate::family::step::stepper::{DeviceStep, ShortlistIo, WholeStackExpertResidency};
    use crate::kernels::cuda::DeviceStream;
    use crate::tokenizer::TokenizerIdentity;
    use std::sync::Arc;

    pub(crate) use crate::family::step::walk::HeadRows;
    pub(crate) type Raon1Part = LoopPart;
    pub(crate) type Stage = (String, Vec<f32>);

    pub(crate) fn visit_layers(passes: usize) -> Vec<Layer> {
        let spec = super::super::raon_1_mini_preview();
        let hy = Hyper::default();
        let mut layers: Vec<Layer> = looped_visits(spec.layers, LOOP_CORE.0..=LOOP_CORE.1, passes)
            .expect("visits")
            .into_iter()
            .map(|visit| super::super::recipe::layer_recipe(&spec, &hy, visit.layer))
            .collect();
        number_slots(&mut layers);
        layers
    }

    pub(crate) fn state_layout(
        layers: &[Layer],
        cells: usize,
    ) -> Result<StepStateLayout, EngError> {
        let spec = super::super::raon_1_mini_preview();
        raon_plan_spec(&spec, layers, &Hyper::default())?.state_layout(cells, false)
    }

    /// Test-only owning wrapper over [`CardDevice`] (`LoopStep` owns `Rc<CudaWeights>` directly).
    pub(crate) struct Raon1Device {
        card: Option<CardDevice>,
        model: Raon1Model,
        pos_enc: PositionEncoding,
    }

    impl Drop for Raon1Device {
        fn drop(&mut self) {
            drop(self.card.take());
        }
    }

    impl Raon1Device {
        fn card(&self) -> &CardDevice {
            self.card.as_ref().expect("Raon1Device card alive")
        }

        fn card_mut(&mut self) -> &mut CardDevice {
            self.card.as_mut().expect("Raon1Device card alive")
        }

        pub(crate) fn load(
            path: &Path,
            context_limit: Option<usize>,
            announce: &mut dyn FnMut(usize),
        ) -> Result<Self, EngError> {
            Self::load_with_mode(path, context_limit, RaonLoadMode::ForceSerial, announce)
        }

        pub(crate) fn load_pooled(
            path: &Path,
            context_limit: Option<usize>,
            announce: &mut dyn FnMut(usize),
        ) -> Result<Self, EngError> {
            Self::load_with_mode(path, context_limit, RaonLoadMode::ForcePooled, announce)
        }

        pub(crate) fn load_with_mode(
            path: &Path,
            context_limit: Option<usize>,
            mode: RaonLoadMode,
            announce: &mut dyn FnMut(usize),
        ) -> Result<Self, EngError> {
            Self::load_with_table(path, context_limit, mode, TableDemand::Carry, announce)
        }

        /// Loads with the given table demand, for the tests that compare the two card loads.
        pub(crate) fn load_with_table(
            path: &Path,
            context_limit: Option<usize>,
            mode: RaonLoadMode,
            table: TableDemand,
            announce: &mut dyn FnMut(usize),
        ) -> Result<Self, EngError> {
            let parts = load_raon1_parts(path, context_limit, mode, table, announce)?;
            let (card, model, pos_enc, _pooled, _auto_park_qualified, _ms) =
                build_raon1_card(parts)?;
            Ok(Self {
                card: Some(card),
                model,
                pos_enc,
            })
        }

        pub(crate) fn planned_tier_plan(
            &self,
        ) -> Option<crate::family::step::dormant_exec::StepKvTierPlan> {
            self.card().step.planned_tier_plan()
        }
        pub(crate) fn cells(&self) -> usize {
            self.card().step.cache_rows()
        }
        pub(crate) fn ceiling_cells(&self) -> usize {
            self.card().step.ceiling_cells()
        }
        pub(crate) fn vocab(&self) -> usize {
            self.card().step.vocab()
        }
        pub(crate) fn weights_header(&self) -> &GgufHeader {
            self.model.weights().header()
        }
        pub(crate) fn position_encoding(&self) -> PositionEncoding {
            self.pos_enc.clone()
        }
        pub(crate) fn step_state(&self) -> (&State, &DeviceStream) {
            self.card()
                .step_state()
                .expect("Raon-1 single-plane state is hot")
        }
        pub(crate) fn clear_cursor(&mut self) {
            self.card_mut().after_state_import();
        }
        pub(crate) fn shortlist_io(&self) -> ShortlistIo<'_> {
            self.card().step.shortlist_io()
        }
        pub(crate) fn snapshot_shape(&self) -> SnapshotShape {
            self.card().step.snapshot_shape()
        }
        pub(crate) fn snapshot_bytes(&self, fed: usize) -> Result<usize, EngError> {
            self.card().step.snapshot_bytes(fed)
        }
        pub(crate) fn export_snapshot(&self, fed: usize) -> Result<StateSnapshot, EngError> {
            self.card().step.export_snapshot(fed)
        }
        pub(crate) fn import_snapshot(&mut self, snap: &StateSnapshot) -> Result<(), EngError> {
            self.card_mut().step.import_snapshot(snap, None)
        }
        pub(crate) fn grow_cells(&mut self, new_cells: usize, fed: usize) -> Result<(), EngError> {
            self.card_mut().step.grow_cells(new_cells, fed)
        }
        pub(crate) fn fill_cache(&self, from: usize, word: [u8; 2]) -> Result<(), EngError> {
            self.card().step.fill_latent_cache(from, word)
        }
        pub(crate) fn last_logits_bytes(&self) -> Result<Vec<u8>, EngError> {
            let mut bytes = vec![0u8; self.vocab() * 4];
            self.card()
                .step
                .logits_row()
                .read_at(self.card().step.stream(), 0, &mut bytes)?;
            Ok(bytes)
        }
        pub(crate) fn chunk_last_logits_bytes(&self, row: usize) -> Result<Vec<u8>, EngError> {
            self.card().step.chunk_last_logits_bytes(row)
        }
        pub(crate) fn trace_next_feed(&self) {
            self.card().step.trace_next_feed();
        }
        pub(crate) fn take_trace(&self) -> Vec<Stage> {
            self.card().step.take_trace()
        }
        pub(crate) fn set_exact(&mut self, on: bool) {
            self.card_mut().step.set_exact(on);
        }
        pub(crate) fn time_scores(
            &self,
            n: usize,
            p0: usize,
            rounds: usize,
        ) -> Result<f64, EngError> {
            self.card().step.time_latent_scores(n, p0, rounds)
        }
        pub(crate) fn loop_account(&self) -> Option<serde_json::Value> {
            self.card().step.loop_account()
        }
        pub(crate) fn delta_slots(&self) -> Vec<(usize, usize)> {
            self.card().step.delta_slots()
        }
        pub(crate) fn decode_replayed(&self) -> bool {
            self.card().step.replayed()
        }
        pub(crate) fn token_step_replayed(&self) -> bool {
            self.card().step.token_step_replayed()
        }
        pub(crate) fn step_decode(&mut self, token: u32, pos: usize) -> Result<(), EngError> {
            self.card_mut().decode_to_logits(token, pos)
        }
        pub(crate) fn takes_tokens(&self) -> bool {
            <Self as DeviceStep>::takes_tokens(self)
        }
        pub(crate) fn decode_token(
            &mut self,
            token: u32,
            pos: usize,
            sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            <Self as DeviceStep>::decode_token(self, token, pos, sampler_vocab)
        }
        pub(crate) fn reset(&mut self) -> Result<(), EngError> {
            <Self as DeviceStep>::reset(self)
        }
        pub(crate) fn reset_running(&mut self) -> Result<(), EngError> {
            <Self as DeviceStep>::reset_running(self)
        }
        pub(crate) fn kept_bytes(&self) -> u64 {
            <Self as DeviceStep>::kept_bytes(self)
        }
        pub(crate) fn keep(&self, rows: usize) -> Result<Kept, EngError> {
            <Self as DeviceStep>::keep(self, rows)
        }
        pub(crate) fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
            <Self as DeviceStep>::put_back(self, kept)
        }
        pub(crate) fn part_bytes_at(&self, cells: usize) -> u64 {
            <Self as PooledDeviceStep>::part_bytes_at(self, cells)
        }
        pub(crate) fn feed(
            &mut self,
            tokens: &[u32],
            pos0: usize,
            head: HeadRows,
        ) -> Result<Vec<Vec<f32>>, EngError> {
            if tokens.is_empty() {
                return Ok(Vec::new());
            }
            match head {
                HeadRows::None => {
                    self.card_mut().feed_rows(tokens, pos0)?;
                    Ok(Vec::new())
                }
                HeadRows::Last => {
                    if tokens.len() == 1 {
                        self.step_decode(tokens[0], pos0)?;
                    } else {
                        self.card_mut().feed_rows(tokens, pos0)?;
                    }
                    let row = crate::family::step::tail::read_logits_row(
                        self.card().step.stream(),
                        self.card().step.logits_row(),
                        self.vocab(),
                    )?;
                    self.after_decode_sync()?;
                    Ok(vec![row])
                }
                HeadRows::All => {
                    let mut out = Vec::with_capacity(tokens.len());
                    let mut cursor = pos0;
                    for chunk in tokens.chunks(CHUNK) {
                        out.extend(self.card_mut().window_rows(chunk, cursor)?);
                        cursor += chunk.len();
                    }
                    Ok(out)
                }
            }
        }
    }

    impl DeviceStep for Raon1Device {
        const OPERATION: &'static str = "raon1";
        fn accounting_slot(&self) -> Option<crate::family::mem::accounting_report::AccountingSlot> {
            self.card().accounting_slot()
        }
        fn publish_accounting(&self) -> bool {
            self.card().publish_accounting()
        }
        fn prefill_rows(&self) -> Option<usize> {
            self.card().prefill_rows()
        }
        fn resolve_forward_steer_effort(
            &self,
            effort: Option<crate::tokenizer::ReasoningEffort>,
        ) -> Result<Option<(f32, bool)>, EngError> {
            <CardDevice as DeviceStep>::resolve_forward_steer_effort(self.card(), effort)
        }
        fn set_forward_steer_effort(
            &mut self,
            effort: Option<crate::tokenizer::ReasoningEffort>,
        ) -> Result<(), EngError> {
            <CardDevice as DeviceStep>::set_forward_steer_effort(self.card_mut(), effort)
        }
        fn layer_visit_report(&self) -> Option<crate::sched::job::LayerVisitReport> {
            self.card().layer_visit_report()
        }
        fn compacted_expert_store(&self) -> Option<&CompactedExpertStore> {
            self.card().compacted_expert_store()
        }
        fn apply_cassette_op(
            &mut self,
            op: &crate::family::step::cassette::CassetteSelectOp,
        ) -> crate::family::step::cassette::CassetteApplyOutcome {
            self.card_mut().apply_cassette_op(op)
        }
        fn whole_stack_host_mapped_experts(&self) -> Option<WholeStackExpertResidency> {
            self.card().whole_stack_host_mapped_experts()
        }
        fn existing_resource_ledger(&self) -> Option<VmmAdmission> {
            self.card().existing_resource_ledger()
        }
        fn adopt_initial_ledger(&self, ledger: &Arc<ResourceLedger>) {
            self.card().adopt_initial_ledger(ledger)
        }
        fn bind_accounting_ledger(&self, ledger: &Arc<ResourceLedger>) {
            self.card().bind_accounting_ledger(ledger)
        }
        fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
            self.card_mut().feed_rows(tokens, pos)
        }
        fn decode_to_logits(&mut self, token: u32, pos: usize) -> Result<(), EngError> {
            self.card_mut().decode_to_logits(token, pos)
        }
        fn compact_batch_size(&self) -> usize {
            self.card().compact_batch_size()
        }
        fn compact_rows_batch(
            &mut self,
            inputs: &[u32],
            selected: &[u32],
            pos: usize,
            sampler_vocab: usize,
        ) -> Result<Option<Vec<crate::family::scoring::CompactRow>>, EngError> {
            self.card_mut()
                .compact_rows_batch(inputs, selected, pos, sampler_vocab)
        }
        fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
            self.card().shortlist_io()
        }
        fn takes_tokens(&self) -> bool {
            self.card().takes_tokens()
        }
        fn decode_token(
            &mut self,
            token: u32,
            pos: usize,
            sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            if !self.card().takes_tokens() || self.card().step.is_exact_or_traced() {
                return Err(EngError::BadRequest(
                    "raon1: token decode requires a resident embedding table without exact or trace"
                        .into(),
                ));
            }
            self.card_mut().decode_token(token, pos, sampler_vocab)
        }
        fn reset(&mut self) -> Result<(), EngError> {
            self.card_mut().reset()
        }
        fn reset_running(&mut self) -> Result<(), EngError> {
            self.card_mut().reset_running()
        }
        fn kept_bytes(&self) -> u64 {
            self.card().kept_bytes()
        }
        fn keep(&self, rows: usize) -> Result<Kept, EngError> {
            self.card().keep(rows)
        }
        fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
            self.card_mut().put_back(kept)
        }
        fn step_state(&self) -> Option<(&State, &DeviceStream)> {
            self.card().step_state()
        }
        fn after_state_import(&mut self) {
            self.card_mut().after_state_import();
        }
        fn export_snapshot(&self, rows: usize) -> Result<Option<StateSnapshot>, EngError> {
            self.card().export_snapshot(rows)
        }
        fn import_snapshot(&mut self, snap: &StateSnapshot) -> Result<(), EngError> {
            self.card_mut().import_snapshot(snap)
        }
        fn moe_heat_report(&self) -> Option<MoeHeatReport> {
            self.card().moe_heat_report()
        }
        fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
            self.card().moe_heat_counts()
        }
        fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
            self.card().numerical_terms()
        }
        fn moe_evict_report(&self) -> Option<MoeEvictReport> {
            self.card().moe_evict_report()
        }
        fn kv_dtype_label(&self) -> Option<String> {
            self.card().kv_dtype_label()
        }
        fn after_decode_sync(&self) -> Result<(), EngError> {
            self.card().after_decode_sync()
        }
    }

    impl PooledDeviceStep for Raon1Device {
        type Part = LoopPart;
        type PrefixPath = LoopPrefixPath;
        const LABEL: &'static str = "raon1";

        fn prefix_path(&self) -> LoopPrefixPath {
            self.card().prefix_path()
        }
        fn check_sessions(&self) -> Result<(), EngError> {
            self.card().check_sessions()
        }
        fn funded_sessions(&self) -> Option<usize> {
            self.card().funded_sessions()
        }
        fn context_cells(&self) -> usize {
            self.card().context_cells()
        }
        fn ceiling_cells(&self) -> usize {
            self.card().ceiling_cells()
        }
        fn trained_ceiling_cells(&self) -> usize {
            self.card().trained_ceiling_cells()
        }
        fn default_session_park_mode(&self) -> SessionParkMode {
            self.card().default_session_park_mode()
        }
        fn open_session_park(
            &self,
            kv_cache: Option<&crate::family::kv_disk::Resolved>,
            header: &GgufHeader,
            text_identity: &TokenizerIdentity,
            position_encoding: &PositionEncoding,
        ) -> Result<OpenedSessionPark, EngError> {
            self.card()
                .open_session_park(kv_cache, header, text_identity, position_encoding)
        }
        fn invalidate_part_graphs(part: &mut LoopPart) {
            CardDevice::invalidate_part_graphs(part);
        }
        fn assess_reclaim_for_demand(
            &self,
            deficit_bytes: u64,
            protected_commitments: u64,
            prefill_active: bool,
        ) -> ReclaimDisposition {
            self.card().assess_reclaim_for_demand(
                deficit_bytes,
                protected_commitments,
                prefill_active,
            )
        }
        fn would_restore_on_slack(&self, slack_bytes: u64, prefill_active: bool) -> bool {
            self.card()
                .would_restore_on_slack(slack_bytes, prefill_active)
        }
        fn open_progressive_kv_from_env(
            &self,
        ) -> Result<Option<StepProgressiveKvCoordinator>, EngError> {
            self.card().open_progressive_kv_from_env()
        }
        fn set_progressive_kv_ceiling(&mut self, target_tokens: usize) -> Result<(), EngError> {
            self.card_mut().set_progressive_kv_ceiling(target_tokens)
        }
        fn vocab_rows(&self) -> usize {
            self.card().vocab_rows()
        }
        fn new_part(&mut self, cells: usize) -> Result<LoopPart, EngError> {
            self.card_mut().new_part(cells)
        }
        fn swap_part(&mut self, part: &mut LoopPart) {
            self.card_mut().swap_part(part);
        }
        fn check_dormant_latch(&self) -> Result<(), EngError> {
            self.card().check_dormant_latch()
        }
        fn swap_part_checked(&mut self, part: &mut LoopPart) -> Result<(), EngError> {
            self.card_mut().swap_part_checked(part)
        }
        fn grow_part(&mut self, part: &mut LoopPart, cells: usize) -> Result<(), EngError> {
            self.card_mut().grow_part(part, cells)
        }
        fn shrink_part(&mut self, part: &mut LoopPart, cells: usize) -> Result<u64, EngError> {
            self.card_mut().shrink_part(part, cells)
        }
        fn shrink_resident_kv(&mut self, cells: usize, populated: usize) -> Result<u64, EngError> {
            self.card_mut().shrink_resident_kv(cells, populated)
        }
        fn part_cells(part: &LoopPart) -> usize {
            CardDevice::part_cells(part)
        }
        fn part_fed(part: &LoopPart) -> usize {
            CardDevice::part_fed(part)
        }
        fn part_cursor_mut(part: &mut LoopPart) -> (&mut usize, &mut bool) {
            CardDevice::part_cursor_mut(part)
        }
        fn part_bytes_at(&self, cells: usize) -> u64 {
            self.card().part_bytes_at(cells)
        }
        fn part_category_backed_bytes(part: &LoopPart) -> Option<(u64, u64, u64)> {
            CardDevice::part_category_backed_bytes(part)
        }
        fn part_category_occupied_bytes(
            part: &LoopPart,
            materialized_rows: usize,
        ) -> Option<(u64, u64)> {
            CardDevice::part_category_occupied_bytes(part, materialized_rows)
        }
        fn resident_category_backed_bytes(&self) -> Option<(u64, u64, u64)> {
            self.card().resident_category_backed_bytes()
        }
        fn resident_category_occupied_bytes(&self, materialized_rows: usize) -> Option<(u64, u64)> {
            self.card()
                .resident_category_occupied_bytes(materialized_rows)
        }
        fn free_device_bytes(&self) -> Option<u64> {
            self.card().free_device_bytes()
        }
        fn total_device_bytes(&self) -> Option<u64> {
            self.card().total_device_bytes()
        }
        fn kv_backing_summary(&self) -> Option<PooledKvBackingSummary> {
            self.card().kv_backing_summary()
        }
        fn expert_residency_vram(&self) -> (u64, u64, usize) {
            self.card().expert_residency_vram()
        }
        fn run_expert_residency_op(
            &mut self,
            op: ExpertResidencyOp<'_>,
        ) -> Result<ExpertResidencyOpResult, (Vec<u32>, EngError)> {
            self.card_mut().run_expert_residency_op(op)
        }
        fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
            self.card_mut().sync_for_reclaim()
        }
        fn snapshot_shape(&self) -> SnapshotShape {
            self.card().snapshot_shape()
        }
        fn snapshot_bytes(&self, fed: usize) -> Result<usize, EngError> {
            self.card().snapshot_bytes(fed)
        }
        fn ensure_async_h2d_ready(&self) -> Result<bool, EngError> {
            self.card().ensure_async_h2d_ready()
        }
        fn begin_part_h2d_restore(
            &self,
            part: &LoopPart,
            snap: &StateSnapshot,
        ) -> Result<AsyncSnapshotImport, EngError> {
            self.card().begin_part_h2d_restore(part, snap)
        }
        fn step_part_h2d_restore(
            &self,
            part: &mut LoopPart,
            imp: &mut AsyncSnapshotImport,
            max_chunks: usize,
            blocking: bool,
        ) -> Result<bool, EngError> {
            self.card()
                .step_part_h2d_restore(part, imp, max_chunks, blocking)
        }
        fn abort_part_h2d_restore(&self, part: &mut LoopPart, imp: &mut AsyncSnapshotImport) {
            self.card().abort_part_h2d_restore(part, imp);
        }
        fn batched(&self) -> bool {
            self.card().batched()
        }
        fn step_parts_drawn(
            &mut self,
            parts: &mut [&mut LoopPart],
            tokens: &[u32],
            samplers: &[&Sampler],
            sampler_vocab: usize,
        ) -> Result<Vec<u32>, EngError> {
            self.card_mut()
                .step_parts_drawn(parts, tokens, samplers, sampler_vocab)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::kv_format::{KvFormat, KvRowShape};
    use crate::family::step::attend::Scoring;
    use crate::family::step::layout::{AttentionSpec, RecurrentKind, StepStateLayout};
    use crate::family::step::moe_heat_gpu::routed_visit_map_and_expert_bytes;
    use crate::family::step::recipe::layer_visit_report;

    fn pass_state_layout(
        spec: &Raon1Spec,
        layers: &[Layer],
        cells: usize,
    ) -> Result<StepStateLayout, EngError> {
        let mla = AttentionSpec::single_plane(
            KvFormat::F16,
            KvRowShape {
                heads_kv: 1,
                head_dim: spec.kv_a_width,
            },
            None,
        );
        StepStateLayout::from_step_slice(
            cells,
            layers,
            Some((
                RecurrentKind::DeltaNet,
                3 * (spec.conv_kernel as usize).saturating_sub(1)
                    * (spec.heads * spec.head_dim) as usize,
                (spec.heads * spec.head_dim * spec.head_dim) as usize,
            )),
            |_, _: &Scoring| Ok(mla),
        )
    }

    fn carried_bytes(layout: StepStateLayout) -> Result<u64, EngError> {
        let plan = crate::family::step::scratch::Count::default();
        crate::family::step::state::State::from_layout(&plan, &layout)?;
        Ok(plan.total())
    }

    #[test]
    fn parse_max_context_pins_bounds() {
        assert_eq!(parse_max_context("2048").unwrap(), 2048);
        assert_eq!(parse_max_context("262144").unwrap(), 262_144);
        assert_eq!(parse_max_context(" 524288 ").unwrap(), 524_288);
        assert!(parse_max_context("1024").is_err());
        assert!(parse_max_context("2049").is_err());
        assert!(parse_max_context("524544").is_err());
        assert!(parse_max_context("abc").is_err());
    }

    #[test]
    fn check_cuda_geometry_rejects_unsupported_shapes() {
        let ok = super::super::raon_1_mini_preview();
        assert!(check_cuda_geometry(&ok).is_ok());

        let mut bad_head = ok.clone();
        bad_head.head_dim = 64;
        assert!(matches!(
            check_cuda_geometry(&bad_head),
            Err(EngError::Checkpoint(_))
        ));
        let mut bad_v_head = ok.clone();
        bad_v_head.v_head = 64;
        assert!(matches!(
            check_cuda_geometry(&bad_v_head),
            Err(EngError::Checkpoint(_))
        ));
        let mut bad_latent = ok.clone();
        bad_latent.kv_latent = 256;
        assert!(matches!(
            check_cuda_geometry(&bad_latent),
            Err(EngError::Checkpoint(_))
        ));
        let mut bad_rope = ok.clone();
        bad_rope.kv_a_width = 544;
        assert!(matches!(
            check_cuda_geometry(&bad_rope),
            Err(EngError::Checkpoint(_))
        ));
        let mut bad_k = ok.clone();
        bad_k.k_head = 64;
        assert!(matches!(
            check_cuda_geometry(&bad_k),
            Err(EngError::Checkpoint(_))
        ));
        let mut bad_streams = ok.clone();
        bad_streams.streams = 2;
        assert!(matches!(
            check_cuda_geometry(&bad_streams),
            Err(EngError::Checkpoint(_))
        ));
        let mut bad_heads = ok;
        bad_heads.heads = 30;
        assert!(matches!(
            check_cuda_geometry(&bad_heads),
            Err(EngError::Checkpoint(_))
        ));
    }

    #[test]
    fn context_budget_refuses_6gb_card_cleanly_and_admits_24gb_card() {
        use crate::family::engine_announce::{ContextBudget, plan_context};

        let spec = super::super::raon_1_mini_preview();
        let fixed_q4_km = (20_300u64) << 20;
        let budget = |free: u64, requested: Option<usize>| ContextBudget {
            free,
            fixed: fixed_q4_km,
            per_position: kv_bytes_per_position(&spec, &visit_layers(1)),
            trained: MAX_CONTEXT,
            requested,
            floor: MIN_CONTEXT,
            align: 256,
        };
        let err = plan_context("raon1", budget(6 << 30, None)).unwrap_err();
        assert!(matches!(err, EngError::MemoryPlan(_)), "got {err:?}");

        let full = plan_context("raon1", budget(24_200 << 20, None)).unwrap();
        assert_eq!(full, MAX_CONTEXT);

        let tight_free = fixed_q4_km + (6_000 * kv_bytes_per_position(&spec, &visit_layers(1)));
        let scaled = plan_context("raon1", budget(tight_free, None)).unwrap();
        assert_eq!(scaled, 5_888);
    }

    #[test]
    fn step_fixed_demand_carries_the_embedding_table() {
        let work = 1 << 20;
        let without = work + DEVICE.raon_headroom;
        assert_eq!(step_fixed_demand(work, 0), without);
        assert_eq!(step_fixed_demand(work, 1 << 30), without + (1 << 30));
        assert_eq!(step_fixed_demand(u64::MAX, 1), u64::MAX);
    }

    #[test]
    fn loop_passes_serve_one_and_two_only() {
        use super::super::parse_loop_passes;
        assert_eq!(parse_loop_passes("1").unwrap(), 1);
        assert_eq!(parse_loop_passes(" 2").unwrap(), 2);
        for refused in ["", "0", "3", "two"] {
            assert!(parse_loop_passes(refused).is_err(), "{refused:?}");
        }
    }

    #[test]
    fn looped_passes_share_one_expert_entry_per_layer() {
        use crate::family::step::expert_store::routed_visit_entries;
        let (stock, stock_entries) = routed_visit_entries(&visit_layers(1));
        let (looped, looped_entries) = routed_visit_entries(&visit_layers(2));
        assert_eq!(stock.len(), 25);
        assert_eq!(looped.len(), 36);
        assert_eq!(looped_entries, stock_entries);
        assert_eq!(stock_entries.len(), 24);
        assert_eq!(looped[12], looped[23]);
        assert_ne!(looped[12], looped[13]);
        assert_eq!(looped[35], stock[24]);
        let spec = super::super::raon_1_mini_preview();
        let (map, routed, _) =
            routed_visit_map_and_expert_bytes(&visit_layers(2), spec.experts as usize, |_| Ok(1))
                .unwrap();
        assert_eq!(routed, stock_entries.len());
        assert_eq!(map, looped);
    }

    #[test]
    fn shared_expert_planner_models_raon1_tight_card_and_uma() {
        use crate::family::step::expert_placement::{
            DevicePlacementBudget, HostPlacementBudget, PlacementTopology, RoutedWeightRole,
            RoutedWeightSummary, plan_routed_host_spill,
        };
        const GIB: u64 = 1 << 30;
        let summary = RoutedWeightSummary::from_entries([
            (RoutedWeightRole::NonRouted, 4 * GIB),
            (RoutedWeightRole::RoutedSpillable, 5 * GIB),
            (RoutedWeightRole::RoutedSpillable, 5 * GIB),
            (RoutedWeightRole::RoutedSpillable, 5 * GIB),
        ])
        .unwrap();
        let tight = plan_routed_host_spill(
            "raon1",
            &summary,
            DevicePlacementBudget {
                free_device_bytes: 16 * GIB,
                device_reserve_bytes: 2 * GIB,
                outstanding_reservations_bytes: 0,
                temporary_staging_bytes: 0,
                topology: PlacementTopology::Discrete,
            },
            HostPlacementBudget::with_headroom(32 * GIB, GIB),
            None,
        )
        .unwrap();
        assert_eq!(tight.planned_host_bytes, 5 * GIB);
        assert_eq!(tight.resident_device_bytes, 14 * GIB);
    }

    #[test]
    fn stock_walk_layout_equals_the_physical_layer_layout() {
        let spec = super::super::raon_1_mini_preview();
        let mla = AttentionSpec::single_plane(
            KvFormat::F16,
            KvRowShape {
                heads_kv: 1,
                head_dim: spec.kv_a_width,
            },
            None,
        );
        let former = {
            let mut b = StepStateLayout::builder(64).recurrent(
                spec.layers - spec.mla_layers.len(),
                3 * (spec.conv_kernel as usize).saturating_sub(1)
                    * (spec.heads * spec.head_dim) as usize,
                (spec.heads * spec.head_dim * spec.head_dim) as usize,
            );
            for _ in 0..spec.mla_layers.len() {
                b = b.push_attention(mla);
            }
            b.finalize().unwrap()
        };
        assert_eq!(state_layout(&visit_layers(1), 64).unwrap(), former);
        assert_eq!(
            kv_bytes_per_position(&spec, &visit_layers(1)),
            spec.mla_layers.len() as u64 * spec.kv_a_width * 2
        );
    }

    #[test]
    fn two_passes_carry_one_state_slot_per_visit_over_shared_layers() {
        let spec = super::super::raon_1_mini_preview();
        let core = LOOP_CORE.1 - LOOP_CORE.0 + 1;
        let core_mla = spec
            .mla_layers
            .iter()
            .filter(|layer| (LOOP_CORE.0..=LOOP_CORE.1).contains(*layer))
            .count();
        let stock = state_layout(&visit_layers(1), 64).unwrap();
        let looped = state_layout(&visit_layers(2), 64).unwrap();
        assert_eq!(visit_layers(2).len(), spec.layers + core);
        assert_eq!(looped.attention().len(), stock.attention().len() + core_mla);
        assert_eq!(
            looped.recurrent().slots,
            stock.recurrent().slots + core - core_mla
        );
        assert_eq!(
            kv_bytes_per_position(&spec, &visit_layers(2)),
            kv_bytes_per_position(&spec, &visit_layers(1)) + core_mla as u64 * spec.kv_a_width * 2
        );
        let per_slot = stock.recurrent().record_slot_bytes + stock.recurrent().ring_slot_bytes;
        assert_eq!(per_slot, 2_621_440 + 184_320);
        let grown = carried_state_bytes(&spec, &visit_layers(2), &Hyper::default()).unwrap()
            - carried_state_bytes(&spec, &visit_layers(1), &Hyper::default()).unwrap();
        assert_eq!(grown, 9 * per_slot as u64);
        let slots: Vec<_> = visit_layers(2)
            .iter()
            .filter_map(|layer| match &layer.mixer {
                Mixer::Delta { slot, .. } => Some((0u8, *slot)),
                Mixer::Attend { slot, .. } => Some((1u8, *slot)),
                Mixer::Mamba { slot, .. } => Some((2u8, *slot)),
                Mixer::None => None,
            })
            .collect();
        let mut unique = slots.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), slots.len());
    }

    #[test]
    fn the_loop_account_measures_each_pass_of_the_numbered_walk() {
        let spec = super::super::raon_1_mini_preview();
        let layers = visit_layers(2);
        let recurrence = RecurrenceDescriptor {
            passes: 2,
            core: LOOP_CORE,
            adapter: String::new(),
        };
        let core = LOOP_CORE.1 - LOOP_CORE.0 + 1;
        let core_mla = spec
            .mla_layers
            .iter()
            .filter(|layer| (LOOP_CORE.0..=LOOP_CORE.1).contains(*layer))
            .count();
        let cells = 4096;
        let account = |layers: &[Layer], recurrence: &RecurrenceDescriptor| {
            layer_visit_report(
                layers,
                recurrence,
                spec.layers,
                cells,
                spec.kv_a_width * 2,
                |visits| {
                    pass_state_layout(&spec, visits, 0)
                        .and_then(carried_bytes)
                        .ok()
                },
            )
        };
        let report = account(&layers, &recurrence).expect("the looped walk reports its account");
        assert_eq!(report.replay_visits as usize, core);
        assert_eq!(report.logical_visits as usize, layers.len());
        let stock = state_layout(&visit_layers(1), 0).unwrap();
        let per_slot = stock.recurrent().record_slot_bytes + stock.recurrent().ring_slot_bytes;
        assert_eq!(
            report.replay_state_bytes,
            (core - core_mla) as u64 * per_slot as u64
                + core_mla as u64 * cells as u64 * spec.kv_a_width * 2
        );
        assert!(account(&visit_layers(1), &RecurrenceDescriptor::stock()).is_none());
    }
}
