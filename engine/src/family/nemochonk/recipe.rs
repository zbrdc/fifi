//! Shared `LoopStep` recipe builder and serving adapter for NemoChonk GGUF checkpoints.
//!
//! Maps NemoChonk 1/1.5 block topology onto shared `family::step::recipe` descriptors, shares
//! hyper-connection derived-weight and `UngatedExpertStore` initialization with `cuda_step`, and
//! serves through `CardDevice` + `CardStep` behind opt-in `FIFI_NEMOCHONK_LOOP_STEP=1`.

use std::rc::Rc;
use std::sync::Arc;

use super::weights::{ACTIVATION_CLAMP, CONV_KERNEL, Geometry, HOUSEHOLDERS, Weights};
use super::{FAMILY, FfnKind, MixerKind};
use crate::EngError;
use crate::family::kv_format::{KvFormat, KvPlanePair, KvTransformMeta};
use crate::family::mem::resource_ledger::ResourceLedger;
use crate::family::mem::{DEVICE, require_discrete_cuda_host};
use crate::family::project::cuda::{BorrowedLoader, CudaWeight, CudaWeights, served_admission};
use crate::family::sampler::Sampler;
use crate::family::scoring::CompactRow;
use crate::family::session::{Kept, TokenStepper};
use crate::family::step::attend::{self, dsa};
use crate::family::step::card_device::{CardDevice, CardStep};
use crate::family::step::delta::{self, DeltaNames, RuleNames};
use crate::family::step::dormant_exec::StepPlanSpec;
use crate::family::step::expert_store_ungated::{
    UngatedExpertStore, UngatedLayerNames, UngatedStoreConfig, plan_resident_layers_with_stage,
};
use crate::family::step::layout::RecurrentKind;
use crate::family::step::loop_shape::LoopShape;
use crate::family::step::loop_step::step::{LoopStep, Routing, StepExtensions, StepSpec};
use crate::family::step::moe_ungated::LatentUngatedConfig;
use crate::family::step::recipe::{Forward, LatentUngatedNames, Layer, Mixer, Scoring, Site};
use crate::family::step::site::StaticHyperSpec;
use crate::kernels::cuda::prefill::gemm_q::{K_ACT_GRID, K_MAX};
use crate::kernels::cuda::{CudaContext, DeviceStream};
use crate::weights::{GgufType, GgufWeights};

const F32: usize = size_of::<f32>();
pub(super) const MAX_PIECE: usize = 16;
pub(super) const STAGE_SLOTS: usize = 32;

/// Tuple returned by [`build_layers_and_names`].
pub(crate) struct RecipeInventory {
    pub(crate) layers: Vec<Layer>,
    pub(crate) names: Vec<String>,
    pub(crate) dense: Vec<String>,
    pub(crate) moe_names: Vec<UngatedLayerNames>,
    pub(crate) gdp_count: usize,
    pub(crate) sp_count: usize,
}

fn broadcast_f32(vals: &[f32], rows: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * rows * F32);
    for _ in 0..rows {
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn transpose_mix(mix: &[f32], hyper: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; hyper * hyper];
    for dst in 0..hyper {
        for src in 0..hyper {
            out[src * hyper + dst] = mix[dst * hyper + src];
        }
    }
    out
}

fn upload_raw(
    ctx: &CudaContext,
    stream: &DeviceStream,
    name: String,
    bytes: &[u8],
) -> Result<CudaWeight, EngError> {
    let buf = ctx.allocate_weight(bytes.len())?;
    buf.write_at(stream, 0, bytes)?;
    Ok(CudaWeight::Raw {
        name,
        ty: GgufType::F32,
        buffer: buf,
    })
}

/// Checks NemoChonk CUDA geometry bounds and context limits before device allocation. Every
/// width that carries a Q8_1 activation buffer must sit on the `gemm_q` K grid.
pub(super) fn validate_cuda_geometry(g: &Geometry, limit: usize) -> Result<(), EngError> {
    if limit == 0 || limit > g.context || limit > 1_048_576 || limit < g.dsa_topk {
        return Err(EngError::BadRequest(format!(
            "nemochonk cuda: invalid context limit {limit} (dsa_topk={}, context={})",
            g.dsa_topk, g.context
        )));
    }
    let q_w_chk = g
        .heads
        .checked_mul(g.head_dim)
        .ok_or_else(|| EngError::BadRequest("nemochonk cuda: q_width overflows".into()))?;
    // These six widths carry the Q8_1 activation buffers of `CudaStep` (`alloc_q8`), and `gemm_q`
    // consumes them under its K rule. `alloc_q8` sizes a buffer without that rule, so a width
    // off the grid fails only after the dense weights are on the device without this check.
    let widths = [g.dim, g.dense_ff, g.expert_ff, g.inner(), q_w_chk, g.latent];
    if widths
        .into_iter()
        .any(|k| !(K_ACT_GRID..=K_MAX).contains(&k) || !k.is_multiple_of(K_ACT_GRID))
        || !(1..=512).contains(&g.experts)
        || !(1..=32).contains(&g.top_k)
    {
        return Err(EngError::BadRequest(format!(
            "nemochonk cuda: unsupported geometry: K widths [dim, dense_ff, expert_ff, inner, q_w, latent] = {widths:?}, experts={}, top_k={}. gemm_q needs every K width as a multiple of {K_ACT_GRID} in {K_ACT_GRID}..={K_MAX}. Experts must lie in 1..=512 and top_k in 1..=32.",
            g.experts, g.top_k
        )));
    }
    Ok(())
}

/// Estimates static device scratch and MoE stage-pool bytes for NemoChonk CUDA residency planning.
pub(super) fn estimate_scratch_bytes(
    g: &Geometry,
    limit: usize,
    max_up_slice: u64,
    max_down_slice: u64,
) -> (u64, u64) {
    let kv_w = g.kv_heads.saturating_mul(g.head_dim);
    let sp_blocks = g
        .blocks
        .iter()
        .filter(|b| b.mixer == MixerKind::SparseAttention)
        .count();
    let gdp_blocks = g
        .blocks
        .iter()
        .filter(|b| b.mixer == MixerKind::Gdp)
        .count();
    let kv_bytes = (sp_blocks as u64)
        .saturating_mul(limit as u64)
        .saturating_mul((kv_w.saturating_mul(2).saturating_add(g.dsa_head_dim)) as u64)
        .saturating_mul(F32 as u64);
    let gdp_bytes = (gdp_blocks as u64)
        .saturating_mul(
            (g.conv_dim()
                .saturating_mul(CONV_KERNEL - 1)
                .saturating_add(g.inner().saturating_mul(g.qk_head_dim))) as u64,
        )
        .saturating_mul(F32 as u64);
    let stage_slots = STAGE_SLOTS.min(g.experts).max(g.top_k) as u64;
    let stage_bytes = max_up_slice
        .saturating_add(max_down_slice)
        .saturating_mul(2)
        .saturating_mul(stage_slots);
    let work = (MAX_PIECE as u64)
        .saturating_mul(
            (g.dense_ff
                .max(g.expert_ff)
                .saturating_mul(8)
                .saturating_add(g.vocab)) as u64,
        )
        .saturating_mul(F32 as u64);
    (
        kv_bytes
            .saturating_add(gdp_bytes)
            .saturating_add(work)
            .saturating_add(64 << 20),
        stage_bytes,
    )
}

/// Uploads transposed mix matrices and broadcast write weights for each active hyper-connection half.
pub(super) fn upload_derived_connections(
    ctx: &CudaContext,
    stream: &DeviceStream,
    weights_host: &Weights,
    piece_rows: usize,
) -> Result<CudaWeights, EngError> {
    let g = weights_host.geometry();
    let mut items = Vec::with_capacity(g.blocks.len() * 4);
    for (b, plan) in g.blocks.iter().enumerate() {
        let p = |s: &str| format!("blk.{b}.{s}");
        let layer_h = &weights_host.layers()[b];
        items.push(upload_raw(
            ctx,
            stream,
            p("hc_attn_mix_t.derived"),
            &broadcast_f32(
                &transpose_mix(&layer_h.attn_connection.mix, g.hyper),
                piece_rows,
            ),
        )?);
        items.push(upload_raw(
            ctx,
            stream,
            p("hc_attn_write_bcast.derived"),
            &broadcast_f32(&layer_h.attn_connection.write, piece_rows),
        )?);
        if matches!(plan.ffn, FfnKind::Dense | FfnKind::Moe) {
            let conn = layer_h.ffn_connection.as_ref().ok_or_else(|| {
                EngError::Checkpoint(format!("nemochonk cuda: block {b} missing ffn conn"))
            })?;
            items.push(upload_raw(
                ctx,
                stream,
                p("hc_ffn_mix_t.derived"),
                &broadcast_f32(&transpose_mix(&conn.mix, g.hyper), piece_rows),
            )?);
            items.push(upload_raw(
                ctx,
                stream,
                p("hc_ffn_write_bcast.derived"),
                &broadcast_f32(&conn.write, piece_rows),
            )?);
        }
    }
    CudaWeights::from_weights(items)
}

/// Opens the shared `UngatedExpertStore` and its authoritative `ResourceLedger`.
pub(super) fn open_ungated_store_and_ledger(
    ctx: &CudaContext,
    gguf: &Arc<GgufWeights>,
    g: &Geometry,
    moe_names: &[UngatedLayerNames],
    limit: usize,
    label: &'static str,
) -> Result<(UngatedExpertStore, Arc<ResourceLedger>), EngError> {
    let info = ctx.memory_info()?;
    let bound = ctx.backing_ledger()?;
    let adopt = bound.is_none();
    let ledger = bound.map_or_else(
        || ResourceLedger::cuda_device_snapshot(ctx.physical_device_key(), info),
        Ok,
    )?;
    let (mut max_up, mut max_dn) = (0u64, 0u64);
    let layer_bytes: Vec<u64> = moe_names
        .iter()
        .map(|n| {
            let up = gguf.header().tensor(&n.up).map_or(0, |t| t.byte_len());
            let down = gguf.header().tensor(&n.down).map_or(0, |t| t.byte_len());
            let e = (g.experts.max(1)) as u64;
            max_up = max_up.max(up.div_ceil(e));
            max_dn = max_dn.max(down.div_ceil(e));
            up.saturating_add(down)
        })
        .collect();
    let free = u64::try_from(info.free).unwrap_or(0);
    let (base_work, stage_res) = estimate_scratch_bytes(g, limit, max_up, max_dn);
    let base_res = base_work.saturating_add(DEVICE.expert_tier_headroom);
    let resident_layers = plan_resident_layers_with_stage(&layer_bytes, free, base_res, stage_res);
    let host_budget_bytes = UngatedExpertStore::read_host_budget("nemochonk", label);
    let stage_slots = STAGE_SLOTS.min(g.experts).max(g.top_k);
    let cfg = UngatedStoreConfig {
        hidden: g.latent,
        inter: g.expert_ff,
        experts: g.experts,
        top_k: g.top_k,
        stage_slots,
        resident_layers,
        host_budget_bytes,
        host_mapped: UngatedExpertStore::host_mapped_enabled(),
        clamp: ACTIVATION_CLAMP,
    };
    let mut experts = UngatedExpertStore::from_gguf(ctx, Arc::clone(gguf), moe_names, cfg)?;
    experts.bind_resource_ledger(&ledger, adopt);
    let summary = format!(
        "nemochonk {label}: {} host_budget_bytes={host_budget_bytes}",
        experts.residency_summary()
    );
    tracing::info!(operation = "nemochonk_cuda_open", "{summary}");
    eprintln!("{summary}");
    Ok((experts, ledger))
}

fn push_unique(names: &mut Vec<String>, dense: &mut Vec<String>, list: &[String], q8: bool) {
    names.extend(list.iter().cloned());
    if q8 {
        dense.extend(list.iter().cloned());
    }
}

/// Maps NemoChonk block geometry onto shared `recipe::Layer` entries and load-time tensor lists.
pub(crate) fn build_layers_and_names(g: &Geometry) -> RecipeInventory {
    let mut names = vec![
        "output.weight".to_owned(),
        "output_norm.weight".to_owned(),
        "hc_head_read.weight".to_owned(),
    ];
    let mut dense = vec!["output.weight".to_owned()];
    let mut layers = Vec::with_capacity(g.blocks.len());
    let mut moe_names = Vec::new();
    let mut gdp_count = 0usize;
    let mut sp_count = 0usize;

    for (b, plan) in g.blocks.iter().enumerate() {
        let p = |s: &str| format!("blk.{b}.{s}");
        let attn_half = [
            p("hc_attn_read.weight"),
            p("attn_norm.weight"),
            p("hc_attn_mix_t.derived"),
            p("hc_attn_write_bcast.derived"),
        ];
        names.extend([attn_half[0].clone(), attn_half[1].clone()]);
        let mixer = match plan.mixer {
            MixerKind::Gdp => {
                let inputs = [
                    p("attn_q.weight"),
                    p("attn_k.weight"),
                    p("attn_v.weight"),
                    p("attn_gate.weight"),
                    p("ssm_alpha.weight"),
                    p("ssm_beta.weight"),
                ];
                let out = p("attn_output.weight");
                let raws = [
                    p("ssm_conv1d.weight"),
                    p("ssm_a.weight"),
                    p("ssm_dt.bias"),
                    p("ssm_norm.weight"),
                ];
                push_unique(&mut names, &mut dense, &inputs, true);
                push_unique(&mut names, &mut dense, std::slice::from_ref(&out), true);
                push_unique(&mut names, &mut dense, &raws, false);
                let slot = gdp_count;
                gdp_count += 1;
                Mixer::Delta {
                    slot,
                    names: Box::new(DeltaNames {
                        rule: RuleNames::Householder {
                            inputs,
                            householders: HOUSEHOLDERS,
                            eps: g.eps,
                            decay_min: g.decay_min,
                        },
                        out,
                        conv: raws[0].clone(),
                        a: raws[1].clone(),
                        dt_bias: raws[2].clone(),
                        norm: raws[3].clone(),
                    }),
                }
            }
            MixerKind::SparseAttention => {
                let dsa_names = dsa::Names {
                    q: p("attn_q.weight"),
                    k: p("attn_k.weight"),
                    v: p("attn_v.weight"),
                    out: p("attn_output.weight"),
                    idx_k: p("indexer.attn_k.weight"),
                    idx_q_b: p("indexer.attn_q_b.weight"),
                    idx_proj: p("indexer.proj.weight"),
                    idx_q_norm_w: p("indexer.q_norm.weight"),
                    idx_q_norm_b: p("indexer.q_norm.bias"),
                    idx_k_norm_w: p("indexer.k_norm.weight"),
                    idx_k_norm_b: p("indexer.k_norm.bias"),
                };
                for n in dsa_names.dense_tensors() {
                    names.push(n.to_owned());
                    dense.push(n.to_owned());
                }
                for n in dsa_names.norm_tensors() {
                    names.push(n.to_owned());
                }
                let slot = sp_count;
                sp_count += 1;
                Mixer::Attend {
                    slot,
                    scoring: Scoring::Dsa(Box::new(dsa_names)),
                }
            }
        };
        let (ffn_half, forward) = match plan.ffn {
            FfnKind::None => (None, Forward::None),
            FfnKind::Dense => {
                let half = [
                    p("hc_ffn_read.weight"),
                    p("ffn_norm.weight"),
                    p("hc_ffn_mix_t.derived"),
                    p("hc_ffn_write_bcast.derived"),
                ];
                let up = p("ffn_up.weight");
                let down = p("ffn_down.weight");
                names.extend([half[0].clone(), half[1].clone()]);
                push_unique(&mut names, &mut dense, &[up.clone(), down.clone()], true);
                (
                    Some(half),
                    Forward::DenseUngated {
                        up,
                        down,
                        clamp: ACTIVATION_CLAMP,
                    },
                )
            }
            FfnKind::Moe => {
                let half = [
                    p("hc_ffn_read.weight"),
                    p("ffn_norm.weight"),
                    p("hc_ffn_mix_t.derived"),
                    p("hc_ffn_write_bcast.derived"),
                ];
                let sc = [p("hc_moe_read.weight"), p("ffn_pre_exp_norm.weight")];
                let router = p("ffn_gate_inp.weight");
                let bias = p("exp_probs_b.bias");
                let latent_down = p("ffn_latent_down.weight");
                let routed_norm = p("ffn_routed_norm.weight");
                let latent_up = p("ffn_latent_up.weight");
                let shared = [p("ffn_up_shexp.weight"), p("ffn_down_shexp.weight")];
                let store_slot = moe_names.len();
                moe_names.push(UngatedLayerNames {
                    up: p("ffn_up_exps.weight"),
                    down: p("ffn_down_exps.weight"),
                });
                names.extend([
                    half[0].clone(),
                    half[1].clone(),
                    sc[0].clone(),
                    sc[1].clone(),
                    router.clone(),
                    bias.clone(),
                    routed_norm.clone(),
                ]);
                push_unique(
                    &mut names,
                    &mut dense,
                    &[
                        latent_down.clone(),
                        latent_up.clone(),
                        shared[0].clone(),
                        shared[1].clone(),
                    ],
                    true,
                );
                (
                    Some(half),
                    Forward::RoutedUngatedLatent(Box::new(LatentUngatedNames {
                        shortcut: Some(sc),
                        router,
                        bias,
                        latent_down,
                        routed_norm,
                        latent_up,
                        stacks: [p("ffn_up_exps.weight"), p("ffn_down_exps.weight")],
                        shared: Some(shared),
                        store_slot,
                    })),
                )
            }
        };
        layers.push(Layer {
            norms: [None, None],
            site: Site::StaticHyper {
                halves: [Some(attn_half), ffn_half],
            },
            mixer,
            forward,
        });
    }
    names.sort();
    names.dedup();
    dense.sort();
    dense.dedup();
    RecipeInventory {
        layers,
        names,
        dense,
        moe_names,
        gdp_count,
        sp_count,
    }
}

fn validate_router_dtypes(gguf: &GgufWeights, layers: &[Layer]) -> Result<(), EngError> {
    for layer in layers {
        if let Forward::RoutedUngatedLatent(names) = &layer.forward {
            let gate_ty = gguf.header().tensor(&names.router).map(|t| t.ggml_type());
            if gate_ty != Some(GgufType::F32) {
                return Err(EngError::Checkpoint(format!(
                    "nemochonk loop_step: router {} must be F32, got {gate_ty:?}",
                    names.router
                )));
            }
        }
    }
    Ok(())
}

/// Builds the shared `StepSpec` describing a NemoChonk checkpoint on `LoopStep`.
pub(crate) fn build_step_spec(
    g: &Geometry,
    limit: usize,
    gdp_count: usize,
    sp_count: usize,
    layers: Vec<Layer>,
    derived: CudaWeights,
    experts: UngatedExpertStore,
) -> Result<StepSpec, EngError> {
    let shape = LoopShape {
        hidden: g.dim,
        feed_forward: g.expert_ff,
        heads_q: g.heads,
        heads_kv: g.kv_heads,
        head_dim: g.head_dim,
        delta_key_heads: g.qk_heads,
        delta_key_dim: g.qk_head_dim,
        delta_value_heads: g.v_heads,
        delta_value_dim: g.v_head_dim,
        conv_kernel: CONV_KERNEL,
        vocab: g.vocab,
        context: g.context,
        eps: g.eps,
    };
    let delta_dims = delta::Dims {
        key_heads: g.qk_heads,
        key_dim: g.qk_head_dim,
        value_heads: g.v_heads,
        value_dim: g.v_head_dim,
        conv_kernel: CONV_KERNEL,
        conv_dim: g.conv_dim(),
    };
    let attn_dims = attend::Dims {
        heads: g.heads,
        kv_heads: g.kv_heads,
        head_dim: g.head_dim,
        scale: 1.0 / (g.head_dim as f32).sqrt(),
        eps: g.eps,
        rot_dims: 0,
        freq_base: 10_000.0,
        row_splits: 1,
    };
    let dsa_dims = dsa::Dims {
        hidden: g.dim,
        heads: g.heads,
        kv_heads: g.kv_heads,
        head_dim: g.head_dim,
        dsa_heads: g.dsa_heads,
        dsa_head_dim: g.dsa_head_dim,
        dsa_topk: g.dsa_topk,
        dsa_eps: g.dsa_eps,
        max_ctx: limit,
    };
    let mut plan_spec = StepPlanSpec::from_parts(
        FAMILY,
        [
            gdp_count,
            g.conv_dim() * (CONV_KERNEL - 1),
            g.inner() * g.qk_head_dim,
            sp_count,
        ],
        [g.heads, g.kv_heads, g.head_dim],
        false,
        (0, [0; 4], 10_000.0, 1.0, g.context),
    )
    .with_kv_pair(KvPlanePair::uniform(KvFormat::F32, KvTransformMeta::NONE))
    .with_indexer(dsa_dims.indexer_spec()?)
    .with_layers_of(&layers)?;
    plan_spec.recurrent_kind = RecurrentKind::DeltaProduct;
    plan_spec.kv_transform = KvTransformMeta::NONE;
    let stage_slots = STAGE_SLOTS.min(g.experts).max(g.top_k);
    let extensions = StepExtensions {
        streams: g.hyper,
        static_hyper: Some(StaticHyperSpec {
            branches: g.hyper,
            head_read: "hc_head_read.weight".to_owned(),
        }),
        latent_ungated: Some(LatentUngatedConfig {
            latent: g.latent,
            experts: g.experts,
            top_k: g.top_k,
            shared_ff: g.expert_ff,
            clamp: ACTIVATION_CLAMP,
            eps: g.eps,
            router_bias_on_logits: g.router_bias_on_logits,
            routed_scale: g.routed_scale,
            stage_slots,
            expert_inter: g.expert_ff,
        }),
        ungated_expert_store: Some(experts),
        dsa_dims: Some(dsa_dims),
        derived_weights: Some(derived),
        ..StepExtensions::default()
    };
    Ok(StepSpec {
        family: FAMILY,
        shape,
        routing: Routing::PLAIN,
        layers,
        experts: None,
        gated_shared: false,
        dense_ff: g.dense_ff,
        shared_ff: g.expert_ff,
        has_gate: false,
        delta_dims,
        attn_dims,
        attn_slot_dims: Vec::new(),
        attn_slot_window: Vec::new(),
        inv_freq: vec![1.0],
        softcap: None,
        embed_norm_eps: None,
        mamba_dims: None,
        ungated_moe_rule: None,
        extensions,
        plan_spec,
    })
}

/// Opens a `LoopStep` directly against borrowed weights without double-calling move-only specs.
pub(crate) fn open_owned_loop_step(
    ctx: Rc<CudaContext>,
    weights: Rc<CudaWeights>,
    ledger: &Arc<ResourceLedger>,
    spec: StepSpec,
    trained_ceiling: usize,
    limit: usize,
) -> Result<LoopStep<'static>, EngError> {
    let mut none_store = None;
    let step = LoopStep::open_spec_with(
        ctx,
        weights,
        spec,
        limit,
        false,
        None,
        &mut none_store,
        false,
        trained_ceiling,
        MAX_PIECE,
        None,
        (0, 0),
    )?;
    step.bind_accounting_ledger(ledger);
    Ok(step)
}

/// Shared `LoopStep` + `CardStep` serving adapter behind `FIFI_NEMOCHONK_LOOP_STEP=1`.
pub(crate) struct LoopServeStep {
    stepper: CardStep,
    geometry: Geometry,
    _ledger: Arc<ResourceLedger>,
}

impl LoopServeStep {
    /// Opens a NemoChonk GGUF checkpoint through `LoopStep` and `CardDevice`.
    pub(crate) fn open(weights_host: Weights, limit: usize) -> Result<Self, EngError> {
        require_discrete_cuda_host(crate::family::mem::is_integrated_uma_host())?;
        let gguf = Arc::clone(weights_host.gguf().ok_or_else(|| {
            EngError::Checkpoint("nemochonk loop_step: checkpoint backend has no CUDA path".into())
        })?);
        let g = weights_host.geometry().clone();
        validate_cuda_geometry(&g, limit)?;
        let inv = build_layers_and_names(&g);
        validate_router_dtypes(&gguf, &inv.layers)?;
        let ctx = Rc::new(CudaContext::with_admission(&served_admission())?);
        let stream = ctx.stream()?;
        let loaded = BorrowedLoader::load_native_dense(&ctx, &gguf, &inv.names, &inv.dense, &[])?;
        let derived = upload_derived_connections(&ctx, &stream, &weights_host, MAX_PIECE)?;
        let (experts, ledger) =
            open_ungated_store_and_ledger(&ctx, &gguf, &g, &inv.moe_names, limit, "LoopStep")?;
        let spec = build_step_spec(
            &g,
            limit,
            inv.gdp_count,
            inv.sp_count,
            inv.layers,
            derived,
            experts,
        )?;
        let step = open_owned_loop_step(ctx, Rc::new(loaded), &ledger, spec, g.context, limit)?;
        let device = CardDevice::new_for_shape(step, &gguf, g.vocab, g.dim, 0)?;
        let stepper = CardStep::over(device)?;
        Ok(Self {
            stepper,
            geometry: g,
            _ledger: ledger,
        })
    }

    /// Returns the loaded checkpoint geometry.
    pub(crate) fn geometry(&self) -> &Geometry {
        &self.geometry
    }
}

impl TokenStepper for LoopServeStep {
    const OPERATION: &'static str = "nemochonk_logits";

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.stepper.feed(token)
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        self.stepper.feed_rows(tokens)
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        self.stepper.logits(token)
    }

    fn supports_compact_scoring(&self) -> bool {
        self.stepper.supports_compact_scoring()
    }

    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<CompactRow>, EngError> {
        self.stepper.compact_row(token, selected, sampler_vocab)
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        self.stepper.next_token(token, sampler, sampler_vocab)
    }

    fn fed(&self) -> usize {
        self.stepper.fed()
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.stepper.reset()
    }

    fn kept_bytes(&self) -> Option<u64> {
        self.stepper.kept_bytes()
    }

    fn keeps_full_state_in_ram(&self) -> bool {
        self.stepper.keeps_full_state_in_ram()
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        self.stepper.keep()
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        self.stepper.put_back(kept)
    }

    fn kept_generation(&self) -> u64 {
        self.stepper.kept_generation()
    }

    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        self.stepper.moe_heat_counts()
    }

    fn apply_cassette_op(
        &mut self,
        op: &crate::family::step::cassette::CassetteSelectOp,
    ) -> crate::family::step::cassette::CassetteApplyOutcome {
        self.stepper.apply_cassette_op(op)
    }
}

#[cfg(test)]
mod tests {
    use super::super::preview_blocks;
    use super::super::weights::BlockPlan;
    use super::*;

    fn preview_geometry() -> Geometry {
        let blocks: Vec<BlockPlan> = preview_blocks()
            .expect("preview blocks")
            .into_iter()
            .map(|spec| BlockPlan {
                mixer: spec.mixer,
                ffn: spec.ffn,
            })
            .collect();
        Geometry {
            dim: 3072,
            dense_ff: 12288,
            expert_ff: 4096,
            latent: 768,
            vocab: 262144,
            context: 1048576,
            heads: 16,
            head_dim: 256,
            kv_heads: 1,
            experts: 512,
            top_k: 10,
            routed_scale: 3.16,
            eps: 1e-5,
            dsa_eps: 1e-6,
            dsa_heads: 4,
            dsa_head_dim: 128,
            dsa_topk: 2048,
            qk_heads: 24,
            qk_head_dim: 128,
            v_heads: 24,
            v_head_dim: 64,
            hyper: 3,
            router_bias_on_logits: false,
            decay_min: None,
            blocks,
        }
    }

    /// `preview_geometry` with one field changed.
    fn edited_geometry(edit: impl FnOnce(&mut Geometry)) -> Geometry {
        let mut g = preview_geometry();
        edit(&mut g);
        g
    }

    /// The width list as `validate_cuda_geometry` prints it.
    fn listed_widths(g: &Geometry) -> String {
        let widths = [
            g.dim,
            g.dense_ff,
            g.expert_ff,
            g.inner(),
            g.heads * g.head_dim,
            g.latent,
        ];
        format!("K widths [dim, dense_ff, expert_ff, inner, q_w, latent] = {widths:?}")
    }

    #[test]
    fn cuda_geometry_passes_the_preview_shape_and_the_gemm_q_minimum() {
        assert!(validate_cuda_geometry(&preview_geometry(), 4096).is_ok());
        let smallest = edited_geometry(|g| g.latent = K_ACT_GRID);
        assert!(validate_cuda_geometry(&smallest, 4096).is_ok());
    }

    /// One case of the grid rule: its label and the edit applied to the preview shape.
    type GeometryCase = (&'static str, fn(&mut Geometry));

    #[test]
    fn cuda_geometry_refuses_each_gemm_q_width_off_the_k_grid() {
        // Every case passes the earlier rule (a multiple of 32) and fails the kernel's rule.
        let cases: [GeometryCase; 6] = [
            ("dim=96", |g| g.dim = 96),
            ("dense_ff=96", |g| g.dense_ff = 96),
            ("expert_ff=96", |g| g.expert_ff = 96),
            ("latent=96", |g| g.latent = 96),
            ("inner=96", |g| {
                g.v_heads = 3;
                g.v_head_dim = 32;
            }),
            ("q_w=96", |g| {
                g.heads = 3;
                g.head_dim = 32;
            }),
        ];
        let rule = "gemm_q needs every K width as a multiple of 64 in 64..=32768";
        for (name, edit) in cases {
            let g = edited_geometry(edit);
            let listed = listed_widths(&g);
            let err = validate_cuda_geometry(&g, 4096).unwrap_err();
            assert!(
                matches!(
                    &err,
                    EngError::BadRequest(message)
                        if message.contains(&listed) && message.contains(rule)
                ),
                "{name}: {err:?}"
            );
        }
    }

    #[test]
    fn cuda_geometry_refuses_a_gemm_q_width_over_k_max() {
        let too_wide = edited_geometry(|g| g.latent = K_MAX + K_ACT_GRID);
        let listed = listed_widths(&too_wide);
        let err = validate_cuda_geometry(&too_wide, 4096).unwrap_err();
        assert!(
            matches!(&err, EngError::BadRequest(message) if message.contains(&listed)),
            "{err:?}"
        );
        assert!(
            listed.ends_with(&format!("{}]", K_MAX + K_ACT_GRID)),
            "{listed}"
        );
        let routing = edited_geometry(|g| g.top_k = 33);
        let err = validate_cuda_geometry(&routing, 4096).unwrap_err();
        assert!(
            matches!(
                &err,
                EngError::BadRequest(message)
                    if message.contains("top_k=33") && message.contains("top_k in 1..=32")
            ),
            "{err:?}"
        );
    }

    #[test]
    fn preview_recipe_maps_40_blocks_with_optional_static_hyper_halves() {
        let g = preview_geometry();
        let inv = build_layers_and_names(&g);
        assert_eq!(inv.layers.len(), 40);
        assert_eq!(inv.gdp_count, 32);
        assert_eq!(inv.sp_count, 8);
        assert_eq!(inv.moe_names.len(), 28);
        let dense_count = inv
            .layers
            .iter()
            .filter(|l| matches!(l.forward, Forward::DenseUngated { .. }))
            .count();
        let none_count = inv
            .layers
            .iter()
            .filter(|l| matches!(l.forward, Forward::None))
            .count();
        assert_eq!(dense_count, 4);
        assert_eq!(none_count, 8);
        for layer in &inv.layers {
            let Site::StaticHyper { halves } = &layer.site else {
                panic!("expected StaticHyper");
            };
            assert!(halves[0].is_some());
            assert_eq!(halves[1].is_none(), matches!(layer.forward, Forward::None));
        }
        assert!(inv.names.contains(&"output.weight".to_owned()));
        assert!(inv.names.contains(&"output_norm.weight".to_owned()));
        assert!(inv.names.contains(&"hc_head_read.weight".to_owned()));
        assert!(!inv.names.contains(&"token_embd.weight".to_owned()));
    }
}
