//! Unified GPU-first CUDA 13.0 execution path for NemoChonk GGUF checkpoints.
//!
//! Composes existing shared `fifi` GPU subsystems with zero new CUDA kernels:
//! `CudaWeights` (via `BorrowedLoader::load_native_dense`), `UngatedExpertStore` (2-stack
//! `ExpertBank::new_ungated`, `read_tensor_runs`, `ResourceLedger`), `StaticHyper`,
//! `delta::mix_householder`, `attend::dsa::mix`, `ffn::ungated`, `embed_native`,
//! `router_logits_rows`, and `BlockOp::{sigmoid_bias_route_rows, rms_plain_rows, vec_add}`.

use std::rc::Rc;
use std::sync::Arc;

use super::weights::{ACTIVATION_CLAMP, CONV_KERNEL, Geometry, HOUSEHOLDERS, Weights};
use super::{FAMILY, FfnKind, MixerKind};
use crate::EngError;
use crate::family::decode_step::draw::{LazyMaskedDraw, try_draw_masked};
use crate::family::mem::resource_ledger::ResourceLedger;
use crate::family::mem::{DEVICE, require_discrete_cuda_host};
use crate::family::project::cuda::{BorrowedLoader, CudaWeight, CudaWeights, served_admission};
use crate::family::sampler::Sampler;
use crate::family::scoring::{CompactRow, check_compact_row_token};
use crate::family::session::{Kept, TokenStepper, sample_logits};
use crate::family::step::attend::dsa;
use crate::family::step::delta::{self, DeltaNames, DeltaRows, DeltaState, RuleNames};
use crate::family::step::expert_store_ungated::{
    UngatedExpertStore, UngatedLayerNames, UngatedScratch, UngatedStoreConfig,
    execute_ungated_cuda_cassette_op, plan_resident_layers_with_stage,
};
use crate::family::step::ffn;
use crate::family::step::moe_heat_gpu::{StepMoeHeat, moe_heat_counts_from_map};
use crate::family::step::rows::{Out, Rows, StepIo};
use crate::family::step::site::StaticHyper;
use crate::family::step::stepper::compact_row_from_device_range;
use crate::family::step::tail::{can_shortlist_sample, read_logits_range};
use crate::kernels::cuda::prefill::gemm_q::gemm_q_act_bytes;
use crate::kernels::cuda::resident::block_ops::BlockOp;
use crate::kernels::cuda::resident::embed::EmbedNativeCall;
use crate::kernels::cuda::resident::quantize_q8_1::{QuantizeCall, q8_1_bytes};
use crate::kernels::cuda::resident::router::{RouterLogitsCall, RouterShape};
use crate::kernels::cuda::resident::step_params::{
    ARGMAX_PART_BYTES, ArgmaxCall, MAX_LOGITS, RESULT_PAIR_BYTES, ResultPair, STEP_PARAMS_BYTES,
};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceStream};
use crate::weights::GgufType;

const F32: usize = size_of::<f32>();
const I32: usize = size_of::<i32>();
const MAX_PIECE: usize = 16;
const STAGE_SLOTS: usize = 32;

struct SparseCache {
    keys: DeviceBuffer,
    values: DeviceBuffer,
    idx_keys: DeviceBuffer,
}

struct DerivedNames {
    attn_mix_t: String,
    attn_write: String,
    ffn_mix_t: Option<String>,
    ffn_write: Option<String>,
}

struct BlockPlanExt {
    mixer: MixerPlan,
    ffn: FfnPlan,
    attn_read: String,
    attn_norm: String,
    derived: DerivedNames,
}

enum MixerPlan {
    Gdp { names: DeltaNames, slot: usize },
    Sparse { names: dsa::Names, slot: usize },
}

enum FfnPlan {
    None,
    Dense {
        norm: String,
        read: String,
        up: String,
        down: String,
    },
    Moe {
        norm: String,
        read: String,
        shortcut_read: String,
        shortcut_norm: String,
        gate: String,
        exp_bias: String,
        latent_down: String,
        latent_up: String,
        routed_norm: String,
        shared_up: String,
        shared_down: String,
        slot: usize,
    },
}

struct Scratch {
    emb_ids: DeviceBuffer,
    emb_status: DeviceBuffer,
    emb_out: DeviceBuffer,
    resid: [DeviceBuffer; 2],
    normed: DeviceBuffer,
    normed_q8: DeviceBuffer,
    shortcut: DeviceBuffer,
    shortcut_q8: DeviceBuffer,
    branch: DeviceBuffer,
    delta_proj: DeviceBuffer,
    delta_conv: DeviceBuffer,
    delta_read: DeviceBuffer,
    delta_read_q8: DeviceBuffer,
    dsa_q: DeviceBuffer,
    dsa_k: DeviceBuffer,
    dsa_v: DeviceBuffer,
    dsa_q_in: DeviceBuffer,
    dsa_q_in_q8: DeviceBuffer,
    dsa_q_idx: DeviceBuffer,
    dsa_w_idx: DeviceBuffer,
    dsa_k_raw: DeviceBuffer,
    dsa_k_idx: DeviceBuffer,
    dsa_att: DeviceBuffer,
    dsa_att_q8: DeviceBuffer,
    dsa_scores: DeviceBuffer,
    dsa_selected: DeviceBuffer,
    dense_up: DeviceBuffer,
    dense_act: DeviceBuffer,
    dense_act_q8: DeviceBuffer,
    router_logits: DeviceBuffer,
    router_ids: DeviceBuffer,
    router_weights: DeviceBuffer,
    latent: DeviceBuffer,
    latent_q8: DeviceBuffer,
    routed_out: DeviceBuffer,
    routed_normed: DeviceBuffer,
    routed_normed_q8: DeviceBuffer,
    routed_up: DeviceBuffer,
    shared_up: DeviceBuffer,
    shared_act: DeviceBuffer,
    shared_act_q8: DeviceBuffer,
    shared_out: DeviceBuffer,
    exp_up_out: DeviceBuffer,
    exp_act: DeviceBuffer,
    exp_down_q8: DeviceBuffer,
    exp_slot_out: DeviceBuffer,
    exp_row_out: DeviceBuffer,
    exp_row_acc: DeviceBuffer,
    exp_mapped_ids: DeviceBuffer,
    exp_mapped_weights: DeviceBuffer,
    product_q8: DeviceBuffer,
    fixup: DeviceBuffer,
    logits: DeviceBuffer,
    argmax_params: DeviceBuffer,
    argmax_part: DeviceBuffer,
    argmax_result: DeviceBuffer,
    masked_draw: LazyMaskedDraw,
}

pub(crate) struct CudaStep {
    geometry: Geometry,
    limit: usize,
    pos: usize,
    generation: u64,
    blocks: Vec<BlockPlanExt>,
    gdp_rings: Vec<DeviceBuffer>,
    gdp_records: Vec<DeviceBuffer>,
    sparse_caches: Vec<SparseCache>,
    sc: Scratch,
    experts: UngatedExpertStore,
    moe_heat: Option<StepMoeHeat>,
    weights: CudaWeights,
    derived: CudaWeights,
    _ledger: Arc<ResourceLedger>,
    stream: DeviceStream,
    ctx: Rc<CudaContext>,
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
    let buf = ctx.allocate(bytes.len())?;
    buf.write_at(stream, 0, bytes)?;
    Ok(CudaWeight::Raw {
        name,
        ty: GgufType::F32,
        buffer: buf,
    })
}

fn alloc_f32(ctx: &CudaContext, label: &str, a: usize, b: usize) -> Result<DeviceBuffer, EngError> {
    let bytes = a
        .checked_mul(b)
        .and_then(|v| v.checked_mul(F32))
        .ok_or_else(|| EngError::MemoryPlan(format!("nemochonk cuda: {label} overflows")))?;
    ctx.allocate(bytes)
}

fn alloc_i32(ctx: &CudaContext, label: &str, a: usize, b: usize) -> Result<DeviceBuffer, EngError> {
    let bytes = a
        .checked_mul(b)
        .and_then(|v| v.checked_mul(I32))
        .ok_or_else(|| EngError::MemoryPlan(format!("nemochonk cuda: {label} overflows")))?;
    ctx.allocate(bytes)
}

fn alloc_q8(ctx: &CudaContext, label: &str, k: usize, n: usize) -> Result<DeviceBuffer, EngError> {
    let bytes = q8_1_bytes(k, n)
        .ok_or_else(|| EngError::MemoryPlan(format!("nemochonk cuda: {label} q8_1 overflows")))?;
    ctx.allocate(bytes)
}

fn estimate_scratch_bytes(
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

impl CudaStep {
    pub(crate) fn open(weights_host: Weights, limit: usize) -> Result<Self, EngError> {
        require_discrete_cuda_host(crate::family::mem::is_integrated_uma_host())?;
        let gguf = Arc::clone(weights_host.gguf().ok_or_else(|| {
            EngError::Checkpoint("nemochonk cuda: checkpoint backend has no CUDA path".into())
        })?);
        let g = weights_host.geometry().clone();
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
        if !g.dim.is_multiple_of(32)
            || !g.dense_ff.is_multiple_of(32)
            || !g.inner().is_multiple_of(32)
            || !q_w_chk.is_multiple_of(32)
            || !(1..=512).contains(&g.experts)
            || !(1..=32).contains(&g.top_k)
        {
            return Err(EngError::BadRequest(format!(
                "nemochonk cuda: unsupported geometry (dim={}, dense_ff={}, inner={}, q_w={q_w_chk}, experts={}, top_k={})",
                g.dim,
                g.dense_ff,
                g.inner(),
                g.experts,
                g.top_k
            )));
        }
        let ctx = Rc::new(CudaContext::with_admission(&served_admission())?);
        let stream = ctx.stream()?;

        let mut names = vec![
            "token_embd.weight".to_owned(),
            "output.weight".to_owned(),
            "output_norm.weight".to_owned(),
            "hc_head_read.weight".to_owned(),
        ];
        let mut dense = vec!["token_embd.weight".to_owned(), "output.weight".to_owned()];
        let mut blocks = Vec::with_capacity(g.blocks.len());
        let mut moe_names = Vec::new();
        let mut gdp_count = 0usize;
        let mut sp_count = 0usize;
        let mut derived_items = Vec::new();

        for (b, plan) in g.blocks.iter().enumerate() {
            let p = |s: &str| format!("blk.{b}.{s}");
            let attn_norm = p("attn_norm.weight");
            let attn_read = p("hc_attn_read.weight");
            names.push(attn_norm.clone());
            names.push(attn_read.clone());

            let layer_h = &weights_host.layers()[b];
            let attn_mix_t = p("hc_attn_mix_t.derived");
            let attn_write = p("hc_attn_write_bcast.derived");
            derived_items.push(upload_raw(
                &ctx,
                &stream,
                attn_mix_t.clone(),
                &broadcast_f32(
                    &transpose_mix(&layer_h.attn_connection.mix, g.hyper),
                    MAX_PIECE,
                ),
            )?);
            derived_items.push(upload_raw(
                &ctx,
                &stream,
                attn_write.clone(),
                &broadcast_f32(&layer_h.attn_connection.write, MAX_PIECE),
            )?);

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
                    let conv = p("ssm_conv1d.weight");
                    let a = p("ssm_a.weight");
                    let dt_bias = p("ssm_dt.bias");
                    let norm = p("ssm_norm.weight");
                    for n in &inputs {
                        names.push(n.clone());
                        dense.push(n.clone());
                    }
                    names.push(out.clone());
                    dense.push(out.clone());
                    names.extend([conv.clone(), a.clone(), dt_bias.clone(), norm.clone()]);
                    let slot = gdp_count;
                    gdp_count += 1;
                    MixerPlan::Gdp {
                        names: DeltaNames {
                            rule: RuleNames::Householder {
                                inputs,
                                householders: HOUSEHOLDERS,
                                eps: g.eps,
                                decay_min: g.decay_min,
                            },
                            out,
                            conv,
                            a,
                            dt_bias,
                            norm,
                        },
                        slot,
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
                    for n in [
                        &dsa_names.idx_q_norm_w,
                        &dsa_names.idx_q_norm_b,
                        &dsa_names.idx_k_norm_w,
                        &dsa_names.idx_k_norm_b,
                    ] {
                        names.push(n.clone());
                    }
                    let slot = sp_count;
                    sp_count += 1;
                    MixerPlan::Sparse {
                        names: dsa_names,
                        slot,
                    }
                }
            };

            let (ffn_mix_t, ffn_write, ffn) = match plan.ffn {
                FfnKind::None => (None, None, FfnPlan::None),
                FfnKind::Dense => {
                    let conn = layer_h.ffn_connection.as_ref().ok_or_else(|| {
                        EngError::Checkpoint(format!("nemochonk cuda: block {b} missing ffn conn"))
                    })?;
                    let mt = p("hc_ffn_mix_t.derived");
                    let wt = p("hc_ffn_write_bcast.derived");
                    derived_items.push(upload_raw(
                        &ctx,
                        &stream,
                        mt.clone(),
                        &broadcast_f32(&transpose_mix(&conn.mix, g.hyper), MAX_PIECE),
                    )?);
                    derived_items.push(upload_raw(
                        &ctx,
                        &stream,
                        wt.clone(),
                        &broadcast_f32(&conn.write, MAX_PIECE),
                    )?);
                    let norm = p("ffn_norm.weight");
                    let read = p("hc_ffn_read.weight");
                    let up = p("ffn_up.weight");
                    let down = p("ffn_down.weight");
                    names.extend([norm.clone(), read.clone(), up.clone(), down.clone()]);
                    dense.extend([up.clone(), down.clone()]);
                    (
                        Some(mt),
                        Some(wt),
                        FfnPlan::Dense {
                            norm,
                            read,
                            up,
                            down,
                        },
                    )
                }
                FfnKind::Moe => {
                    let conn = layer_h.ffn_connection.as_ref().ok_or_else(|| {
                        EngError::Checkpoint(format!("nemochonk cuda: block {b} missing moe conn"))
                    })?;
                    let mt = p("hc_ffn_mix_t.derived");
                    let wt = p("hc_ffn_write_bcast.derived");
                    derived_items.push(upload_raw(
                        &ctx,
                        &stream,
                        mt.clone(),
                        &broadcast_f32(&transpose_mix(&conn.mix, g.hyper), MAX_PIECE),
                    )?);
                    derived_items.push(upload_raw(
                        &ctx,
                        &stream,
                        wt.clone(),
                        &broadcast_f32(&conn.write, MAX_PIECE),
                    )?);
                    let norm = p("ffn_norm.weight");
                    let read = p("hc_ffn_read.weight");
                    let shortcut_read = p("hc_moe_read.weight");
                    let shortcut_norm = p("ffn_pre_exp_norm.weight");
                    let gate = p("ffn_gate_inp.weight");
                    let gate_ty = gguf.header().tensor(&gate).map(|t| t.ggml_type());
                    if gate_ty != Some(GgufType::F32) {
                        return Err(EngError::Checkpoint(format!(
                            "nemochonk cuda: router {gate} must be F32, got {gate_ty:?}"
                        )));
                    }
                    let exp_bias = p("exp_probs_b.bias");
                    let latent_down = p("ffn_latent_down.weight");
                    let latent_up = p("ffn_latent_up.weight");
                    let routed_norm = p("ffn_routed_norm.weight");
                    let shared_up = p("ffn_up_shexp.weight");
                    let shared_down = p("ffn_down_shexp.weight");
                    names.extend([
                        norm.clone(),
                        read.clone(),
                        shortcut_read.clone(),
                        shortcut_norm.clone(),
                        gate.clone(),
                        exp_bias.clone(),
                        latent_down.clone(),
                        latent_up.clone(),
                        routed_norm.clone(),
                        shared_up.clone(),
                        shared_down.clone(),
                    ]);
                    dense.extend([
                        latent_down.clone(),
                        latent_up.clone(),
                        shared_up.clone(),
                        shared_down.clone(),
                    ]);
                    let slot = moe_names.len();
                    moe_names.push(UngatedLayerNames {
                        up: p("ffn_up_exps.weight"),
                        down: p("ffn_down_exps.weight"),
                    });
                    (
                        Some(mt),
                        Some(wt),
                        FfnPlan::Moe {
                            norm,
                            read,
                            shortcut_read,
                            shortcut_norm,
                            gate,
                            exp_bias,
                            latent_down,
                            latent_up,
                            routed_norm,
                            shared_up,
                            shared_down,
                            slot,
                        },
                    )
                }
            };
            blocks.push(BlockPlanExt {
                mixer,
                ffn,
                attn_read,
                attn_norm,
                derived: DerivedNames {
                    attn_mix_t,
                    attn_write,
                    ffn_mix_t,
                    ffn_write,
                },
            });
        }

        names.sort();
        names.dedup();
        dense.sort();
        dense.dedup();
        let weights = BorrowedLoader::load_native_dense(&ctx, &gguf, &names, &dense, &[])?;
        let derived = CudaWeights::from_weights(derived_items)?;

        let info = ctx.memory_info()?;
        let ledger = Arc::new(ResourceLedger::try_from_current_host_with_device_key(
            u64::try_from(info.total).unwrap_or(0),
            u64::try_from(info.free).unwrap_or(0),
            DEVICE.runtime_overhead_floor,
            Some(ctx.physical_device_key()),
        )?);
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
        let (base_work, stage_res) = estimate_scratch_bytes(&g, limit, max_up, max_dn);
        let base_res = base_work.saturating_add(DEVICE.expert_tier_headroom);
        let resident_layers =
            plan_resident_layers_with_stage(&layer_bytes, free, base_res, stage_res);
        let host_budget_bytes = UngatedExpertStore::read_host_budget("nemochonk", "CudaStep");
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
        let mut experts = UngatedExpertStore::from_gguf(&ctx, Arc::clone(&gguf), &moe_names, cfg)?;
        experts.bind_resource_ledger(&ledger, true);
        let summary = format!(
            "nemochonk cuda: {} host_budget_bytes={host_budget_bytes}",
            experts.residency_summary()
        );
        tracing::info!(operation = "nemochonk_cuda_open", "{summary}");
        eprintln!("{summary}");

        let q_w = g.heads * g.head_dim;
        let kv_w = g.kv_heads * g.head_dim;
        let kv_bytes_per_cell = (sp_count as u64)
            .saturating_mul((kv_w.saturating_mul(2).saturating_add(g.dsa_head_dim)) as u64)
            .saturating_mul(F32 as u64);
        let moe_heat = experts.open_moe_heat(&ctx, FAMILY, kv_bytes_per_cell)?;
        let idx_q_w = g.dsa_heads * g.dsa_head_dim;
        let inner = g.inner();
        let conv_dim = g.conv_dim();
        let delta_ld = conv_dim + inner + g.qk_heads + g.v_heads * HOUSEHOLDERS;
        let max_k = g
            .dim
            .max(g.dense_ff)
            .max(g.expert_ff)
            .max(inner)
            .max(q_w)
            .max(g.latent);

        let sc = Scratch {
            emb_ids: alloc_i32(&ctx, "emb_ids", 1, MAX_PIECE)?,
            emb_status: ctx.allocate(F32)?,
            emb_out: alloc_f32(&ctx, "emb_out", MAX_PIECE, g.dim)?,
            resid: [
                alloc_f32(&ctx, "resid0", MAX_PIECE, g.hyper * g.dim)?,
                alloc_f32(&ctx, "resid1", MAX_PIECE, g.hyper * g.dim)?,
            ],
            normed: alloc_f32(&ctx, "normed", MAX_PIECE, g.dim)?,
            normed_q8: alloc_q8(&ctx, "normed", g.dim, MAX_PIECE)?,
            shortcut: alloc_f32(&ctx, "shortcut", MAX_PIECE, g.dim)?,
            shortcut_q8: alloc_q8(&ctx, "shortcut", g.dim, MAX_PIECE)?,
            branch: alloc_f32(&ctx, "branch", MAX_PIECE, g.dim)?,
            delta_proj: alloc_f32(&ctx, "delta_proj", MAX_PIECE, delta_ld)?,
            delta_conv: alloc_f32(&ctx, "delta_conv", MAX_PIECE, conv_dim)?,
            delta_read: alloc_f32(&ctx, "delta_read", MAX_PIECE, inner)?,
            delta_read_q8: alloc_q8(&ctx, "delta_read", inner, MAX_PIECE)?,
            dsa_q: alloc_f32(&ctx, "dsa_q", MAX_PIECE, q_w)?,
            dsa_k: alloc_f32(&ctx, "dsa_k", MAX_PIECE, kv_w)?,
            dsa_v: alloc_f32(&ctx, "dsa_v", MAX_PIECE, kv_w)?,
            dsa_q_in: alloc_f32(&ctx, "dsa_q_in", MAX_PIECE, g.dim)?,
            dsa_q_in_q8: alloc_q8(&ctx, "dsa_q_in", g.dim, MAX_PIECE)?,
            dsa_q_idx: alloc_f32(&ctx, "dsa_q_idx", MAX_PIECE, idx_q_w)?,
            dsa_w_idx: alloc_f32(&ctx, "dsa_w_idx", MAX_PIECE, g.dsa_heads)?,
            dsa_k_raw: alloc_f32(&ctx, "dsa_k_raw", MAX_PIECE, g.dsa_head_dim)?,
            dsa_k_idx: alloc_f32(&ctx, "dsa_k_idx", MAX_PIECE, g.dsa_head_dim)?,
            dsa_att: alloc_f32(&ctx, "dsa_att", MAX_PIECE, q_w)?,
            dsa_att_q8: alloc_q8(&ctx, "dsa_att", q_w, MAX_PIECE)?,
            dsa_scores: alloc_f32(&ctx, "dsa_scores", 1, limit)?,
            dsa_selected: alloc_i32(&ctx, "dsa_selected", 1, g.dsa_topk)?,
            dense_up: alloc_f32(&ctx, "dense_up", MAX_PIECE, g.dense_ff)?,
            dense_act: alloc_f32(&ctx, "dense_act", MAX_PIECE, g.dense_ff)?,
            dense_act_q8: alloc_q8(&ctx, "dense_act", g.dense_ff, MAX_PIECE)?,
            router_logits: alloc_f32(&ctx, "router_logits", MAX_PIECE, g.experts)?,
            router_ids: alloc_i32(&ctx, "router_ids", MAX_PIECE, g.top_k)?,
            router_weights: alloc_f32(&ctx, "router_weights", MAX_PIECE, g.top_k)?,
            latent: alloc_f32(&ctx, "latent", MAX_PIECE, g.latent)?,
            latent_q8: alloc_q8(&ctx, "latent", g.latent, MAX_PIECE)?,
            routed_out: alloc_f32(&ctx, "routed_out", MAX_PIECE, g.latent)?,
            routed_normed: alloc_f32(&ctx, "routed_normed", MAX_PIECE, g.latent)?,
            routed_normed_q8: alloc_q8(&ctx, "routed_normed", g.latent, MAX_PIECE)?,
            routed_up: alloc_f32(&ctx, "routed_up", MAX_PIECE, g.dim)?,
            shared_up: alloc_f32(&ctx, "shared_up", MAX_PIECE, g.expert_ff)?,
            shared_act: alloc_f32(&ctx, "shared_act", MAX_PIECE, g.expert_ff)?,
            shared_act_q8: alloc_q8(&ctx, "shared_act", g.expert_ff, MAX_PIECE)?,
            shared_out: alloc_f32(&ctx, "shared_out", MAX_PIECE, g.dim)?,
            exp_up_out: alloc_f32(&ctx, "exp_up_out", g.top_k, g.expert_ff)?,
            exp_act: alloc_f32(&ctx, "exp_act", g.top_k, g.expert_ff)?,
            exp_down_q8: alloc_q8(&ctx, "exp_down", g.expert_ff, g.top_k)?,
            exp_slot_out: alloc_f32(&ctx, "exp_slot_out", g.top_k, g.latent)?,
            exp_row_out: alloc_f32(&ctx, "exp_row_out", 1, g.latent)?,
            exp_row_acc: alloc_f32(&ctx, "exp_row_acc", 1, g.latent)?,
            exp_mapped_ids: alloc_i32(&ctx, "exp_mapped_ids", 1, g.top_k)?,
            exp_mapped_weights: alloc_f32(&ctx, "exp_mapped_weights", 1, g.top_k)?,
            product_q8: ctx.allocate(gemm_q_act_bytes(max_k, MAX_PIECE)?)?,
            fixup: ctx.allocate(ctx.gemm_q_fixup_bytes()?)?,
            logits: alloc_f32(&ctx, "logits", 1, g.vocab)?,
            argmax_params: ctx.allocate(STEP_PARAMS_BYTES)?,
            argmax_part: ctx.allocate(ARGMAX_PART_BYTES)?,
            argmax_result: ctx.allocate(RESULT_PAIR_BYTES)?,
            masked_draw: LazyMaskedDraw::default(),
        };

        let mut gdp_rings = Vec::with_capacity(gdp_count);
        let mut gdp_records = Vec::with_capacity(gdp_count);
        for _ in 0..gdp_count {
            let ring = alloc_f32(&ctx, "gdp_ring", conv_dim, CONV_KERNEL - 1)?;
            ring.zero_at(&stream, 0, ring.bytes())?;
            let rec = alloc_f32(&ctx, "gdp_rec", inner, g.qk_head_dim)?;
            rec.zero_at(&stream, 0, rec.bytes())?;
            gdp_rings.push(ring);
            gdp_records.push(rec);
        }
        let mut sparse_caches = Vec::with_capacity(sp_count);
        for _ in 0..sp_count {
            sparse_caches.push(SparseCache {
                keys: alloc_f32(&ctx, "dsa_keys", limit, kv_w)?,
                values: alloc_f32(&ctx, "dsa_values", limit, kv_w)?,
                idx_keys: alloc_f32(&ctx, "dsa_idx_keys", limit, g.dsa_head_dim)?,
            });
        }
        stream.synchronize()?;

        Ok(Self {
            geometry: g,
            limit,
            pos: 0,
            generation: 1,
            ctx,
            stream,
            weights,
            derived,
            experts,
            moe_heat,
            _ledger: ledger,
            blocks,
            gdp_rings,
            gdp_records,
            sparse_caches,
            sc,
        })
    }

    pub(crate) fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    fn run_piece(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngError> {
        self.run_piece_to_logits(tokens, want_logits)?;
        want_logits.then(|| self.read_logits_checked()).transpose()
    }

    fn read_logits_checked(&self) -> Result<Vec<f32>, EngError> {
        let logits = read_logits_range(
            &self.stream,
            self.sc.logits.range(0, self.geometry.vocab * F32)?,
            self.geometry.vocab,
        )?;
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(EngError::Checkpoint(
                "nemochonk cuda: forward pass produced non-finite logits".into(),
            ));
        }
        Ok(logits)
    }

    fn pick_device_greedy(
        &self,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        self.sc
            .argmax_params
            .zero_at(&self.stream, 0, STEP_PARAMS_BYTES)?;
        self.ctx.argmax(
            &self.stream,
            ArgmaxCall {
                n: sampler_vocab,
                logits: self.sc.logits.range(0, sampler_vocab * F32)?,
                part: self.sc.argmax_part.range(0, ARGMAX_PART_BYTES)?,
                params: self.sc.argmax_params.range(0, STEP_PARAMS_BYTES)?,
                result: Some(self.sc.argmax_result.range(0, RESULT_PAIR_BYTES)?),
            },
        )?;
        let mut pair = [0u8; RESULT_PAIR_BYTES];
        self.sc.argmax_result.read_at(&self.stream, 0, &mut pair)?;
        let picked = ResultPair::from_bytes(pair).into_token()?;
        let id = u32::try_from(picked).map_err(|_| EngError::Backend {
            operation: "token_pick",
            message: format!("nemochonk cuda: device picked invalid token {picked}"),
        })?;
        sampler.accept_device_greedy(id)?;
        Ok(id)
    }

    fn run_piece_to_logits(&mut self, tokens: &[u32], want_logits: bool) -> Result<(), EngError> {
        let n = tokens.len();
        if n == 0 || n > MAX_PIECE {
            return Err(EngError::BadRequest(format!(
                "nemochonk cuda: piece size {n} outside 1..={MAX_PIECE}"
            )));
        }
        let end_pos = self.pos.checked_add(n).ok_or_else(|| {
            EngError::BadRequest("nemochonk cuda: position overflows context".into())
        })?;
        if end_pos > self.limit {
            return Err(EngError::BadRequest(format!(
                "nemochonk cuda: position {} exceeds limit {}",
                end_pos - 1,
                self.limit
            )));
        }
        let g = &self.geometry;
        for &tok in tokens {
            if tok as usize >= g.vocab {
                return Err(EngError::BadRequest(format!(
                    "nemochonk cuda: token {tok} outside vocab {}",
                    g.vocab
                )));
            }
        }
        let p0 = self.pos;
        let io: StepIo<'_, crate::family::step::rows::Cuda> = StepIo {
            family: FAMILY,
            ctx: self.ctx.as_ref(),
            stream: &self.stream,
            weights: &self.weights,
            derived: Some(&self.derived),
            product_q8: &self.sc.product_q8,
            fixup: &self.sc.fixup,
            exact: false,
        };

        let mut id_bytes = Vec::with_capacity(n * I32);
        for &tok in tokens {
            id_bytes.extend_from_slice(&(tok as i32).to_le_bytes());
        }
        self.sc
            .emb_ids
            .write_at_enqueue(&self.stream, 0, &id_bytes)?;
        self.sc.emb_status.zero_at(&self.stream, 0, I32)?;
        io.ctx.embed_native(
            &self.stream,
            EmbedNativeCall {
                weight: io.native("token_embd.weight")?,
                ids: self.sc.emb_ids.range(0, n * I32)?,
                x: self.sc.emb_out.range(0, n * g.dim * F32)?,
                status: self.sc.emb_status.range(0, I32)?,
                m: n,
            },
        )?;
        let mut cur = 0usize;
        let row_bytes = g.dim * F32;
        for r in 0..n {
            let src = self.sc.emb_out.range(r * row_bytes, row_bytes)?;
            for s in 0..g.hyper {
                let dst = self.sc.resid[cur].range((r * g.hyper + s) * row_bytes, row_bytes)?;
                io.ctx.copy_device_nonoverlapping(&self.stream, src, dst)?;
            }
        }

        let sh_normed = StaticHyper {
            branches: g.hyper,
            hidden: g.dim,
            eps: g.eps,
            input: &self.sc.normed,
        };
        let sh_shortcut = StaticHyper {
            branches: g.hyper,
            hidden: g.dim,
            eps: g.eps,
            input: &self.sc.shortcut,
        };
        let normed_rows = Rows::both(&self.sc.normed_q8, &self.sc.normed);
        let shortcut_rows = Rows::both(&self.sc.shortcut_q8, &self.sc.shortcut);
        let delta_dims = delta::Dims {
            key_heads: g.qk_heads,
            key_dim: g.qk_head_dim,
            value_heads: g.v_heads,
            value_dim: g.v_head_dim,
            conv_kernel: CONV_KERNEL,
            conv_dim: g.conv_dim(),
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
            max_ctx: self.limit,
        };
        let ungated_sc = UngatedScratch {
            up_out: &self.sc.exp_up_out,
            act: &self.sc.exp_act,
            down_q8: &self.sc.exp_down_q8,
            slot_out: &self.sc.exp_slot_out,
            row_out: &self.sc.exp_row_out,
            row_acc: &self.sc.exp_row_acc,
            mapped_ids: &self.sc.exp_mapped_ids,
            mapped_weights: &self.sc.exp_mapped_weights,
        };

        for block in &self.blocks {
            sh_normed.read(
                &io,
                io.raw(&block.attn_read)?,
                Some(io.raw(&block.attn_norm)?),
                &self.sc.resid[cur],
                n,
            )?;
            let normed_q8_bytes = q8_1_bytes(g.dim, n)
                .ok_or_else(|| EngError::BadRequest("nemochonk cuda: normed q8 overflow".into()))?;
            io.ctx.quantize_q8_1_rows(
                &self.stream,
                QuantizeCall {
                    x: self.sc.normed.range(0, n * row_bytes)?,
                    y: self.sc.normed_q8.range(0, normed_q8_bytes)?,
                    k: g.dim,
                    ncols: n,
                },
            )?;
            if let FfnPlan::Moe {
                shortcut_read,
                shortcut_norm,
                ..
            } = &block.ffn
            {
                // Shortcut reads pre-attention residual streams.
                sh_shortcut.read(
                    &io,
                    io.raw(shortcut_read)?,
                    Some(io.raw(shortcut_norm)?),
                    &self.sc.resid[cur],
                    n,
                )?;
            }

            match &block.mixer {
                MixerPlan::Gdp { names, slot } => {
                    let layer = names.resolve_on(&io.map(), delta_dims)?;
                    let rows = DeltaRows {
                        input: normed_rows,
                        proj: &self.sc.delta_proj,
                        conv_out: &self.sc.delta_conv,
                        read: Rows::both(&self.sc.delta_read_q8, &self.sc.delta_read),
                        out: &self.sc.branch,
                        channel: None,
                    };
                    let state = DeltaState {
                        ring: self.gdp_rings[*slot].range(0, self.gdp_rings[*slot].bytes())?,
                        record: self.gdp_records[*slot]
                            .range(0, self.gdp_records[*slot].bytes())?,
                        context: self.limit,
                    };
                    delta::mix(&io, &layer, &rows, state, n, p0)?;
                }
                MixerPlan::Sparse { names, slot } => {
                    let c = &self.sparse_caches[*slot];
                    let cache = dsa::Cache {
                        keys: &c.keys,
                        values: &c.values,
                        idx_keys: &c.idx_keys,
                    };
                    let ds = dsa::Scratch {
                        q: &self.sc.dsa_q,
                        k: &self.sc.dsa_k,
                        v: &self.sc.dsa_v,
                        q_in_norm: &self.sc.dsa_q_in,
                        q_in_norm_q8: &self.sc.dsa_q_in_q8,
                        q_idx: &self.sc.dsa_q_idx,
                        w_idx: &self.sc.dsa_w_idx,
                        k_raw: &self.sc.dsa_k_raw,
                        k_idx: &self.sc.dsa_k_idx,
                        attended: &self.sc.dsa_att,
                        attended_q8: &self.sc.dsa_att_q8,
                        scores: &self.sc.dsa_scores,
                        selected: &self.sc.dsa_selected,
                    };
                    dsa::mix(
                        &io,
                        names,
                        dsa_dims,
                        normed_rows,
                        cache,
                        &ds,
                        n,
                        p0,
                        &self.sc.branch,
                    )?;
                }
            }
            let next = cur ^ 1;
            sh_normed.apply(
                &io,
                io.raw(&block.derived.attn_mix_t)?,
                io.raw(&block.derived.attn_write)?,
                &self.sc.resid[cur],
                &self.sc.resid[next],
                &self.sc.branch,
                n,
            )?;
            cur = next;

            match &block.ffn {
                FfnPlan::None => {}
                FfnPlan::Dense {
                    norm,
                    read,
                    up,
                    down,
                } => {
                    sh_normed.read(
                        &io,
                        io.raw(read)?,
                        Some(io.raw(norm)?),
                        &self.sc.resid[cur],
                        n,
                    )?;
                    io.ctx.quantize_q8_1_rows(
                        &self.stream,
                        QuantizeCall {
                            x: self.sc.normed.range(0, n * row_bytes)?,
                            y: self.sc.normed_q8.range(0, normed_q8_bytes)?,
                            k: g.dim,
                            ncols: n,
                        },
                    )?;
                    ffn::ungated(
                        &io,
                        io.native(up)?,
                        io.native(down)?,
                        normed_rows,
                        n,
                        ACTIVATION_CLAMP,
                        &self.sc.dense_up,
                        Rows::both(&self.sc.dense_act_q8, &self.sc.dense_act),
                        &self.sc.branch,
                    )?;
                    let next = cur ^ 1;
                    sh_normed.apply(
                        &io,
                        io.raw(block.derived.ffn_mix_t.as_deref().expect("ffn mix_t"))?,
                        io.raw(block.derived.ffn_write.as_deref().expect("ffn write"))?,
                        &self.sc.resid[cur],
                        &self.sc.resid[next],
                        &self.sc.branch,
                        n,
                    )?;
                    cur = next;
                }
                FfnPlan::Moe {
                    norm,
                    read,
                    gate,
                    exp_bias,
                    latent_down,
                    latent_up,
                    routed_norm,
                    shared_up,
                    shared_down,
                    slot,
                    ..
                } => {
                    sh_normed.read(
                        &io,
                        io.raw(read)?,
                        Some(io.raw(norm)?),
                        &self.sc.resid[cur],
                        n,
                    )?;
                    io.ctx.quantize_q8_1_rows(
                        &self.stream,
                        QuantizeCall {
                            x: self.sc.normed.range(0, n * row_bytes)?,
                            y: self.sc.normed_q8.range(0, normed_q8_bytes)?,
                            k: g.dim,
                            ncols: n,
                        },
                    )?;
                    io.ctx.router_logits_rows(
                        &self.stream,
                        RouterLogitsCall {
                            shape: RouterShape {
                                m: n,
                                hidden: g.dim,
                                n_expert: g.experts,
                                top_k: g.top_k,
                            },
                            x: self.sc.shortcut.range(0, n * row_bytes)?,
                            w: io.raw(gate)?.slice(0, g.experts * row_bytes)?,
                            logits: self.sc.router_logits.range(0, n * g.experts * F32)?,
                        },
                    )?;
                    let bias_r = io.raw(exp_bias)?.slice(0, g.experts * F32)?;
                    io.run(BlockOp::sigmoid_bias_route_rows(
                        n,
                        g.experts,
                        g.top_k,
                        g.router_bias_on_logits,
                        g.routed_scale,
                        self.sc.router_logits.range(0, n * g.experts * F32)?,
                        bias_r,
                        self.sc.router_ids.range(0, n * g.top_k * I32)?,
                        self.sc.router_weights.range(0, n * g.top_k * F32)?,
                    )?)?;
                    if let Some(heat) = &self.moe_heat {
                        heat.observe_ids(
                            &self.ctx,
                            &self.stream,
                            *slot,
                            !want_logits,
                            n,
                            g.top_k,
                            &self.sc.router_ids,
                        )?;
                    }
                    io.ctx.quantize_q8_1_rows(
                        &self.stream,
                        QuantizeCall {
                            x: self.sc.shortcut.range(0, n * row_bytes)?,
                            y: self.sc.shortcut_q8.range(0, normed_q8_bytes)?,
                            k: g.dim,
                            ncols: n,
                        },
                    )?;
                    io.project_into(
                        io.native(latent_down)?,
                        shortcut_rows,
                        n,
                        Out::packed(&self.sc.latent, n, g.latent)?,
                    )?;
                    let lat_q8_bytes = q8_1_bytes(g.latent, n).ok_or_else(|| {
                        EngError::BadRequest("nemochonk cuda: latent q8 overflow".into())
                    })?;
                    io.ctx.quantize_q8_1_rows(
                        &self.stream,
                        QuantizeCall {
                            x: self.sc.latent.range(0, n * g.latent * F32)?,
                            y: self.sc.latent_q8.range(0, lat_q8_bytes)?,
                            k: g.latent,
                            ncols: n,
                        },
                    )?;
                    self.experts.forward_layer(
                        &io,
                        *slot,
                        Rows::both(&self.sc.latent_q8, &self.sc.latent),
                        n,
                        &self.sc.router_ids,
                        &self.sc.router_weights,
                        &ungated_sc,
                        &self.sc.routed_out,
                    )?;
                    let rn_w = io.raw(routed_norm)?.slice(0, g.latent * F32)?;
                    io.run(BlockOp::rms_plain_rows(
                        n,
                        g.latent,
                        g.eps,
                        self.sc.routed_out.range(0, n * g.latent * F32)?,
                        rn_w,
                        self.sc.routed_normed.range(0, n * g.latent * F32)?,
                    )?)?;
                    io.ctx.quantize_q8_1_rows(
                        &self.stream,
                        QuantizeCall {
                            x: self.sc.routed_normed.range(0, n * g.latent * F32)?,
                            y: self.sc.routed_normed_q8.range(0, lat_q8_bytes)?,
                            k: g.latent,
                            ncols: n,
                        },
                    )?;
                    io.project_into(
                        io.native(latent_up)?,
                        Rows::both(&self.sc.routed_normed_q8, &self.sc.routed_normed),
                        n,
                        Out::packed(&self.sc.routed_up, n, g.dim)?,
                    )?;
                    ffn::ungated(
                        &io,
                        io.native(shared_up)?,
                        io.native(shared_down)?,
                        normed_rows,
                        n,
                        ACTIVATION_CLAMP,
                        &self.sc.shared_up,
                        Rows::both(&self.sc.shared_act_q8, &self.sc.shared_act),
                        &self.sc.shared_out,
                    )?;
                    io.run(BlockOp::vec_add(
                        n * g.dim,
                        self.sc.shared_out.range(0, n * row_bytes)?,
                        self.sc.routed_up.range(0, n * row_bytes)?,
                        self.sc.branch.range(0, n * row_bytes)?,
                    )?)?;
                    let next = cur ^ 1;
                    sh_normed.apply(
                        &io,
                        io.raw(block.derived.ffn_mix_t.as_deref().expect("moe mix_t"))?,
                        io.raw(block.derived.ffn_write.as_deref().expect("moe write"))?,
                        &self.sc.resid[cur],
                        &self.sc.resid[next],
                        &self.sc.branch,
                        n,
                    )?;
                    cur = next;
                }
            }
        }

        if let Some(heat) = &self.moe_heat {
            heat.on_step_end(&self.ctx, &self.stream, !want_logits)?;
        }
        self.pos = end_pos;
        if !want_logits {
            return Ok(());
        }
        sh_normed.read(
            &io,
            io.raw("hc_head_read.weight")?,
            Some(io.raw("output_norm.weight")?),
            &self.sc.resid[cur],
            1,
        )?;
        let one_q8_bytes = q8_1_bytes(g.dim, 1)
            .ok_or_else(|| EngError::BadRequest("nemochonk cuda: head q8 overflow".into()))?;
        io.ctx.quantize_q8_1_rows(
            &self.stream,
            QuantizeCall {
                x: self.sc.normed.range(0, row_bytes)?,
                y: self.sc.normed_q8.range(0, one_q8_bytes)?,
                k: g.dim,
                ncols: 1,
            },
        )?;
        io.project(io.native("output.weight")?, normed_rows, &self.sc.logits, 1)
    }
}

impl TokenStepper for CudaStep {
    const OPERATION: &'static str = "nemochonk_logits";

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.run_piece(&[token], false).map(drop)
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        for chunk in tokens.chunks(MAX_PIECE) {
            self.run_piece(chunk, false)?;
        }
        Ok(())
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        self.run_piece(&[token], true)?
            .ok_or_else(|| EngError::Backend {
                operation: "nemochonk_logits",
                message: "missing logits output".into(),
            })
    }

    fn supports_compact_scoring(&self) -> bool {
        true
    }

    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<CompactRow>, EngError> {
        let vocab = self.geometry.vocab;
        check_compact_row_token(vocab, sampler_vocab, selected)?;
        if token as usize >= vocab {
            return Err(EngError::BadRequest(format!(
                "nemochonk cuda: token {token} outside vocab {vocab}"
            )));
        }
        self.run_piece_to_logits(&[token], true)?;
        compact_row_from_device_range(
            &self.ctx,
            &self.stream,
            self.sc.logits.range(0, vocab * F32)?,
            vocab,
            sampler_vocab,
            selected,
        )
        .map(Some)
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        let vocab = self.geometry.vocab;
        self.run_piece_to_logits(&[token], true)?;
        if (1..=vocab).contains(&sampler_vocab) {
            if sampler.can_take_device_greedy_vocab(sampler_vocab, vocab)
                && sampler_vocab <= MAX_LOGITS
            {
                return self.pick_device_greedy(sampler, sampler_vocab);
            }
            let logits = self.sc.logits.range(0, vocab * F32)?;
            if !sampler.is_grammar_mask_active()
                && !sampler.has_logits_modifiers()
                && !sampler.wants_logprobs()
                && can_shortlist_sample(sampler)
            {
                let picked = self.sc.masked_draw.draw_shortlist_range(
                    &self.ctx,
                    &self.stream,
                    logits,
                    sampler,
                    sampler_vocab,
                )?;
                if sampler.is_constrained() {
                    sampler.observe_external_token(picked)?;
                }
                return Ok(picked);
            }
            if let Some(picked) = try_draw_masked(sampler, sampler_vocab, |mask, s| {
                self.sc.masked_draw.draw_range(
                    &self.ctx,
                    &self.stream,
                    logits,
                    mask,
                    s,
                    sampler_vocab,
                )
            })? {
                return Ok(picked);
            }
        }
        let logits = self.read_logits_checked()?;
        sample_logits(Self::OPERATION, &logits, sampler, sampler_vocab)
    }

    fn fed(&self) -> usize {
        self.pos
    }

    fn reset(&mut self) -> Result<(), EngError> {
        for ring in &self.gdp_rings {
            ring.zero_at(&self.stream, 0, ring.bytes())?;
        }
        for rec in &self.gdp_records {
            rec.zero_at(&self.stream, 0, rec.bytes())?;
        }
        self.pos = 0;
        Ok(())
    }

    fn kept_bytes(&self) -> Option<u64> {
        Some(super::step::state_bytes_at(&self.geometry, self.pos))
    }

    fn keeps_full_state_in_ram(&self) -> bool {
        true
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        let total = usize::try_from(super::step::state_bytes_at(&self.geometry, self.pos))
            .map_err(|_| {
                EngError::MemoryPlan("nemochonk cuda: kept state size overflows".into())
            })?;
        let mut part = crate::alloc_zeroed_bytes("nemochonk cuda kept state", total)?;
        let mut cursor = 0usize;
        let mut read_buf = |buf: &DeviceBuffer, bytes: usize| -> Result<(), EngError> {
            if bytes == 0 {
                return Ok(());
            }
            let end = cursor
                .checked_add(bytes)
                .filter(|&end| end <= part.len())
                .ok_or_else(|| {
                    EngError::MemoryPlan("nemochonk cuda: kept state plane exceeds total".into())
                })?;
            buf.read_at(&self.stream, 0, &mut part[cursor..end])?;
            cursor = end;
            Ok(())
        };
        for ring in &self.gdp_rings {
            read_buf(ring, ring.bytes())?;
        }
        for rec in &self.gdp_records {
            read_buf(rec, rec.bytes())?;
        }
        let kv_row = self.geometry.kv_heads * self.geometry.head_dim * F32;
        let idx_row = self.geometry.dsa_head_dim * F32;
        for c in &self.sparse_caches {
            read_buf(&c.keys, self.pos * kv_row)?;
            read_buf(&c.values, self.pos * kv_row)?;
            read_buf(&c.idx_keys, self.pos * idx_row)?;
        }
        if cursor != total {
            return Err(EngError::Checkpoint(format!(
                "nemochonk cuda: kept state wrote {cursor} bytes, expected {total}"
            )));
        }
        Ok(Kept {
            rows: self.pos,
            parts: vec![part],
        })
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        if kept.rows > self.limit {
            return Err(EngError::Checkpoint(format!(
                "nemochonk cuda: kept position {} exceeds limit {}",
                kept.rows, self.limit
            )));
        }
        let want = usize::try_from(super::step::state_bytes_at(&self.geometry, kept.rows))
            .map_err(|_| {
                EngError::Checkpoint("nemochonk cuda: kept state size overflows".into())
            })?;
        let flat = kept.contiguous_bytes("nemochonk cuda", want)?;
        let mut off = 0usize;
        let mut write_buf = |buf: &DeviceBuffer, bytes: usize| -> Result<(), EngError> {
            if bytes == 0 {
                return Ok(());
            }
            buf.write_at(&self.stream, 0, &flat[off..off + bytes])?;
            off += bytes;
            Ok(())
        };
        for ring in &self.gdp_rings {
            write_buf(ring, ring.bytes())?;
        }
        for rec in &self.gdp_records {
            write_buf(rec, rec.bytes())?;
        }
        let kv_row = self.geometry.kv_heads * self.geometry.head_dim * F32;
        let idx_row = self.geometry.dsa_head_dim * F32;
        for c in &self.sparse_caches {
            write_buf(&c.keys, kept.rows * kv_row)?;
            write_buf(&c.values, kept.rows * kv_row)?;
            write_buf(&c.idx_keys, kept.rows * idx_row)?;
        }
        self.pos = kept.rows;
        Ok(())
    }

    fn kept_generation(&self) -> u64 {
        self.generation
    }

    fn moe_heat_counts(&self) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        moe_heat_counts_from_map(
            self.moe_heat.as_ref(),
            &self.ctx,
            &self.stream,
            &self.experts.layer_map(),
        )
    }

    fn apply_cassette_op(
        &mut self,
        op: &crate::family::step::cassette::CassetteSelectOp,
    ) -> crate::family::step::cassette::CassetteApplyOutcome {
        let outcome = execute_ungated_cuda_cassette_op(
            &self.ctx,
            &self.stream,
            &self.weights,
            &mut self.experts,
            op,
        );
        if outcome.invalidated {
            self.generation = self.generation.wrapping_add(1).max(1);
        }
        outcome
    }
}

impl Drop for CudaStep {
    fn drop(&mut self) {
        // Drain queued `feed`/`feed_rows` launches before buffers, experts, and weights drop.
        let _ = self.stream.synchronize();
    }
}
