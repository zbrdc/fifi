//! GPU-resident multi-row prefill pipeline for Inkling 2 Mini on Apple Metal (Slice 4).
//!
//! Keeps depth streams (`stream_a`, `stream_b`, `prelude`), cross-pass message banks, attention
//! projections/prep, causal 4-tap convolutions, relative KV rings, and router selection entirely
//! GPU-resident across all 48 visits of a chunk (`m <= 64`).
//!
//! Eliminates all intermediate CPU depth-attention, cross-pass bank, RMSNorm, short-conv,
//! relative-prep, and activation host<->GPU copy stages. For `m >= 2`, each visit encodes stages
//! `[ctrl .. router_select]` into one `MetalFrame`, drains once to read compact router picks
//! (~3 KiB), plans expert tiles via the shared zero-alloc `ExpertGroupPlan`, uploads ~4 KiB of
//! tile metadata, and pipelines `[fp_quant_moe_grouped, mlp_sconv]` directly into the next visit's
//! `MetalFrame` (49 syncs/chunk vs 288 previously). For `m == 1`, all 48 visits execute in a
//! single `MetalFrame` (1 sync) using device-routed `fp_quant_moe_routed`.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::EngError;
use crate::family::expert_group_plan::{GroupPlanConfig, INACTIVE_COL, ResidencyTier, TileOrder};
use crate::family::inkling::inkling2::{Attention, LayerVisit};
use crate::kernels::metal::{
    DepthControlNormCall, DepthMixStatesCall, DepthMixStatesShape, DepthNormCatCall, DepthSealCall,
    DepthStates, DepthStreamShape, DeviceBuffer, DeviceRange, FP_QUANT_MAX_MOE_EXPERTS,
    FP_QUANT_MOE_GROUP_TILE_M, FP_QUANT_MOE_INACTIVE_PAIR, FpQuantMoeGroup, FpQuantMoeGroupedCall,
    FpQuantMoeRoutedCall, FpQuantMoeTokenSlot, Frame, MetalContext, RELATIVE_HEAD_DIM,
    RelativeAttentionBatchCall, RelativeLogScale, RelativePrepCall, RelativePrepMath,
    RelativePrepShape, RouterShape, RouterSigmoidBias, RouterSigmoidCall, ShortConvBatchCall,
    relative_position_scale,
};
use crate::weights::safetensors_shards::SafetensorsShardReader;

use super::metal::{
    MetalSafetensorsProjection, MoeStackMeta, RelativeRing, encode_bf16_tiled, grouped_moe_stats,
};
use super::metal_decode::{
    InklingDecodeConfig, InklingResidentDecode, MIX_EPS, ROUTE_NORMALIZATION_FLOOR, SCONV_PAST,
    SCONV_TAPS, VisitConvTails,
};

pub(crate) const MAX_RESIDENT_PREFILL_M: usize = 64;

/// Default-on switch for GPU-resident multi-row Inkling prefill. Qualified on M4 Max (live
/// `fifisrv` 1111 vs 111 vs 00, full-vocab KLD, cancellation/restore, zero allocation drift,
/// flat 4x lifecycle `phys_footprint`). Set `FIFI_METAL_INKLING_RESIDENT_PREFILL=0` (or any
/// non-true / malformed value) to roll back to the legacy grouped prefill path.
pub(crate) fn resident_prefill_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::env_switch::env_allows_default_on("FIFI_METAL_INKLING_RESIDENT_PREFILL")
    })
}

/// Independent phase/sync/traffic attribution counters for GPU-resident prefill
/// (`FIFI_INKLING_PREFILL_STAGE_PROFILE=1`).
pub(crate) mod resident_prefill_profile {
    use super::{Mutex, OnceLock};

    #[derive(Clone, Copy, Default, Debug)]
    pub(crate) struct ResidentPrefillMetrics {
        pub(crate) embed_upload_us: u64,
        pub(crate) encode_us: u64,
        pub(crate) drain_wall_us: u64,
        pub(crate) drain_gpu_us: u64,
        pub(crate) host_route_plan_us: u64,
        pub(crate) host_bytes_rd: u64,
        pub(crate) host_bytes_wr: u64,
        pub(crate) drains: u64,
        pub(crate) chunks: u64,
    }

    static ACC: OnceLock<Mutex<ResidentPrefillMetrics>> = OnceLock::new();

    pub(super) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("FIFI_INKLING_PREFILL_STAGE_PROFILE").is_some_and(|v| v == "1")
        })
    }

    #[cfg(test)]
    pub(crate) fn reset() {
        if let Ok(mut g) = ACC
            .get_or_init(|| Mutex::new(ResidentPrefillMetrics::default()))
            .lock()
        {
            *g = ResidentPrefillMetrics::default();
        }
    }

    #[cfg(test)]
    pub(crate) fn snapshot() -> ResidentPrefillMetrics {
        ACC.get_or_init(|| Mutex::new(ResidentPrefillMetrics::default()))
            .lock()
            .map(|g| *g)
            .unwrap_or_default()
    }

    pub(super) fn record(m: ResidentPrefillMetrics) {
        if let Ok(mut g) = ACC
            .get_or_init(|| Mutex::new(ResidentPrefillMetrics::default()))
            .lock()
        {
            g.embed_upload_us += m.embed_upload_us;
            g.encode_us += m.encode_us;
            g.drain_wall_us += m.drain_wall_us;
            g.drain_gpu_us += m.drain_gpu_us;
            g.host_route_plan_us += m.host_route_plan_us;
            g.host_bytes_rd += m.host_bytes_rd;
            g.host_bytes_wr += m.host_bytes_wr;
            g.drains += m.drains;
            g.chunks += m.chunks;
        }
    }
}

/// Fixed-lifetime reusable GPU scratch workspace for multi-row Inkling prefill (`m <= 64`).
/// Allocated lazily once on first resident prefill call; zero per-visit or per-chunk allocations.
pub(super) struct InklingResidentPrefill {
    max_m: usize,
    stream_stride: usize,
    hidden: usize,
    q_ch: usize,
    kv_ch: usize,
    rel_len: usize,
    n_pairs: usize,
    top_k: usize,
    workspace_bytes: usize,
    // Depth streams: m states, each `stream_stride` rows of `hidden` f32s
    stream_a: DeviceBuffer,
    stream_b: DeviceBuffer,
    prelude: DeviceBuffer,
    // Per-role attention inputs (`m * hidden`)
    raw_in: [DeviceBuffer; 3],
    norm_in: [DeviceBuffer; 3],
    // Reusable single-role controller scratch (reused sequentially across Q/K/V and MLP)
    ctrl_msg: DeviceBuffer,
    ctrl_gate: DeviceBuffer,
    ctrl_mid: DeviceBuffer,
    ctrl_gain: DeviceBuffer,
    ctrl_forget: DeviceBuffer,
    // Attention projections, prep, and output
    q_buf: DeviceBuffer,
    raw_k_buf: DeviceBuffer,
    raw_v_buf: DeviceBuffer,
    k_buf: DeviceBuffer,
    v_buf: DeviceBuffer,
    rel_buf: DeviceBuffer,
    sinks_buf: DeviceBuffer,
    gates_buf: DeviceBuffer,
    k_taps_buf: DeviceBuffer,
    v_taps_buf: DeviceBuffer,
    pos_scales_buf: DeviceBuffer,
    attn_out_buf: DeviceBuffer,
    wo_out_buf: DeviceBuffer,
    sconv_out_buf: DeviceBuffer,
    // Router & grouped MoE scratch
    router_logits_buf: DeviceBuffer,
    router_ids_buf: DeviceBuffer,
    router_weights_buf: DeviceBuffer,
    moe_group_buf: DeviceBuffer,
    moe_slot_buf: DeviceBuffer,
    moe_mid_buf: DeviceBuffer,
    moe_yslots_buf: DeviceBuffer,
    moe_out_buf: DeviceBuffer,
}

fn compute_stream_stride(cfg: &InklingDecodeConfig<'_>) -> usize {
    let width = cfg.core_end - cfg.core_start;
    let suffix = cfg.core_start + cfg.num_passes * width;
    let count_seals = |slice: &[LayerVisit]| -> usize {
        slice
            .iter()
            .filter(|v| {
                v.weight_layer
                    .is_multiple_of(cfg.n_layers_per_attn_res_block)
            })
            .count()
    };
    let prelude_seals = count_seals(&cfg.visits[..cfg.core_start]);
    let pass_seals = if cfg.num_passes > 0 {
        count_seals(&cfg.visits[cfg.core_start..cfg.core_start + width])
    } else {
        0
    };
    let suffix_seals = count_seals(&cfg.visits[suffix..]);
    // Stream holds 1 current row + max sealed rows + 1 headroom row during seal.
    prelude_seals + pass_seals + suffix_seals + 2
}

impl InklingResidentPrefill {
    fn new(
        ctx: &MetalContext,
        cfg: &InklingDecodeConfig<'_>,
        n_pairs: usize,
    ) -> Result<Self, EngError> {
        let max_m = MAX_RESIDENT_PREFILL_M;
        let h = cfg.hidden;
        let q_ch = cfg.q_heads * RELATIVE_HEAD_DIM;
        let kv_ch = cfg.kv_heads * RELATIVE_HEAD_DIM;
        let rel_len = cfg.q_heads * cfg.d_rel;
        let top_k = cfg.top_k;
        let stream_stride = compute_stream_stride(cfg);

        let before_bytes = ctx.live_bytes();
        let stream_bytes = max_m * stream_stride * h * 4;
        let max_pairs = max_m * top_k;
        let max_groups = cfg.n_routed_experts.max(FP_QUANT_MAX_MOE_EXPERTS) + max_pairs;
        let group_bytes = (max_groups * std::mem::size_of::<FpQuantMoeGroup>())
            .next_multiple_of(64)
            + max_pairs * 4;
        let slot_bytes = max_pairs * std::mem::size_of::<FpQuantMoeTokenSlot>();

        let stream_a = ctx.allocate(stream_bytes)?;
        let stream_b = ctx.allocate(stream_bytes)?;
        let prelude = ctx.allocate(stream_bytes)?;
        let raw_in = [
            ctx.allocate(max_m * h * 4)?,
            ctx.allocate(max_m * h * 4)?,
            ctx.allocate(max_m * h * 4)?,
        ];
        let norm_in = [
            ctx.allocate(max_m * h * 4)?,
            ctx.allocate(max_m * h * 4)?,
            ctx.allocate(max_m * h * 4)?,
        ];
        let ctrl_msg = ctx.allocate(max_m * h * 4)?;
        let ctrl_gate = ctx.allocate(max_m * 2 * h * 4)?;
        let ctrl_mid = ctx.allocate(max_m * cfg.gate_rank * 4)?;
        let ctrl_gain = ctx.allocate(max_m * h * 4)?;
        let ctrl_forget = ctx.allocate(max_m * h * 4)?;
        let q_buf = ctx.allocate(max_m * q_ch * 4)?;
        let raw_k_buf = ctx.allocate(max_m * kv_ch * 4)?;
        let raw_v_buf = ctx.allocate(max_m * kv_ch * 4)?;
        let k_buf = ctx.allocate(max_m * kv_ch * 4)?;
        let v_buf = ctx.allocate(max_m * kv_ch * 4)?;
        let rel_buf = ctx.allocate(max_m * rel_len * 4)?;
        let sinks_buf = ctx.allocate(max_m * cfg.q_heads * 4)?;
        let gates_buf = ctx.allocate(max_m * q_ch * 4)?;
        let k_taps_buf = ctx.allocate(max_m * cfg.kv_heads * SCONV_TAPS * 4)?;
        let v_taps_buf = ctx.allocate(max_m * cfg.kv_heads * SCONV_TAPS * 4)?;
        let pos_scales_buf = ctx.allocate(max_m * 4)?;
        let attn_out_buf = ctx.allocate(max_m * q_ch * 4)?;
        let wo_out_buf = ctx.allocate(max_m * h * 4)?;
        let sconv_out_buf = ctx.allocate(max_m * h * 4)?;
        let router_logits_buf = ctx.allocate(max_m * cfg.n_routed_experts * 4)?;
        let router_ids_buf = ctx.allocate(max_m * top_k * 4)?;
        let router_weights_buf = ctx.allocate(max_m * top_k * 4)?;
        let moe_group_buf = ctx.allocate(group_bytes)?;
        let moe_slot_buf = ctx.allocate(slot_bytes)?;
        let moe_mid_buf = ctx.allocate(max_pairs * n_pairs * 4)?;
        let moe_yslots_buf = ctx.allocate(max_pairs * h * 4)?;
        let moe_out_buf = ctx.allocate(max_m * h * 4)?;
        let workspace_bytes = ctx.live_bytes().saturating_sub(before_bytes);

        Ok(Self {
            max_m,
            stream_stride,
            hidden: h,
            q_ch,
            kv_ch,
            rel_len,
            n_pairs,
            top_k,
            workspace_bytes,
            stream_a,
            stream_b,
            prelude,
            raw_in,
            norm_in,
            ctrl_msg,
            ctrl_gate,
            ctrl_mid,
            ctrl_gain,
            ctrl_forget,
            q_buf,
            raw_k_buf,
            raw_v_buf,
            k_buf,
            v_buf,
            rel_buf,
            sinks_buf,
            gates_buf,
            k_taps_buf,
            v_taps_buf,
            pos_scales_buf,
            attn_out_buf,
            wo_out_buf,
            sconv_out_buf,
            router_logits_buf,
            router_ids_buf,
            router_weights_buf,
            moe_group_buf,
            moe_slot_buf,
            moe_mid_buf,
            moe_yslots_buf,
            moe_out_buf,
        })
    }
}

struct PrefillVisitCtx<'a, 'c> {
    proj: &'a MetalSafetensorsProjection,
    cfg: &'a InklingDecodeConfig<'c>,
    rd: &'a InklingResidentDecode,
    rp: &'a InklingResidentPrefill,
    rings: &'a [RelativeRing],
    tables: &'a HashMap<String, DeviceBuffer>,
    copies: &'a HashMap<(usize, usize), DeviceBuffer>,
    bf16_cache: &'a HashMap<(String, usize, usize), Option<usize>>,
    moe_cache: &'a HashMap<String, MoeStackMeta>,
    attn_status_buf: &'a DeviceBuffer,
    m: usize,
    first_pos_i32: i32,
    initial_hist: usize,
    prof: bool,
}

impl PrefillVisitCtx<'_, '_> {
    fn bf16_range(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<DeviceRange<'_>, EngError> {
        let abs = self
            .bf16_cache
            .get(&(name.to_owned(), rows, cols))
            .and_then(|v| *v)
            .expect("cached BF16 offset");
        let w_bytes = rows * cols * 2;
        if abs.is_multiple_of(4) && abs + w_bytes <= self.proj.pages.bytes() {
            self.proj.pages.range(abs, w_bytes)
        } else {
            self.copies
                .get(&(abs, w_bytes))
                .expect("cached BF16 copy")
                .range(0, w_bytes)
        }
    }

    fn f32_range(&self, key: &str) -> Result<DeviceRange<'_>, EngError> {
        let b = self.rd.f32_vecs.get(key).expect("cached f32 vec");
        b.range(0, b.bytes())
    }

    fn f32_buf<'b>(
        &self,
        buf: &'b DeviceBuffer,
        elems: usize,
    ) -> Result<DeviceRange<'b>, EngError> {
        buf.range(0, elems * 4)
    }

    fn states_bytes(&self, used: usize) -> usize {
        ((self.m - 1) * self.rp.stream_stride + used) * self.rp.hidden * 4
    }

    fn streams(&self, cur_is_a: bool) -> (&DeviceBuffer, &DeviceBuffer) {
        let rp = self.rp;
        if cur_is_a {
            (&rp.stream_a, &rp.stream_b)
        } else {
            (&rp.stream_b, &rp.stream_a)
        }
    }

    fn bf16_mm(
        &self,
        frame: &mut Frame,
        name: &str,
        (rows, cols): (usize, usize),
        src: &DeviceBuffer,
        dst: &DeviceBuffer,
    ) -> Result<(), EngError> {
        let w = self.bf16_range(name, rows, cols)?;
        encode_bf16_tiled(frame, w, src, 0, dst, 0, self.m, rows, cols)
    }

    fn encode_sconv(
        &self,
        frame: &mut Frame,
        kernel: &str,
        history: &DeviceBuffer,
        input: &DeviceBuffer,
        state: Option<(DeviceRange<'_>, usize)>,
        rows: usize,
    ) -> Result<(), EngError> {
        let (h, rp) = (self.rp.hidden, self.rp);
        frame.short_conv_batch(ShortConvBatchCall {
            input: self.f32_buf(input, rows * h)?,
            kernel: self.f32_range(kernel)?,
            history: history.range(0, history.bytes())?,
            out: self.f32_buf(&rp.sconv_out_buf, rows * h)?,
            state,
            health: self.rd.health_buf.range(0, 4)?,
            width: h,
            taps: SCONV_TAPS,
            rows,
        })
    }

    fn encode_depth_mix(
        &self,
        frame: &mut Frame,
        state: &DeviceBuffer,
        (first_block, blocks): (usize, usize),
        (query, gamma): (Option<DeviceRange<'_>>, Option<DeviceRange<'_>>),
        out: &DeviceBuffer,
    ) -> Result<(), EngError> {
        let (h, m, stride) = (self.rp.hidden, self.m, self.rp.stream_stride);
        frame.depth_attention_mix_states(
            DepthMixStatesCall {
                state: state.range(0, self.states_bytes(blocks + 1))?,
                query,
                gamma,
                out: self.f32_buf(out, m * h)?,
                health: self.rd.health_buf.range(0, 4)?,
            },
            DepthMixStatesShape {
                first_block,
                blocks,
                width: h,
                out_stride: h,
                mix_eps: MIX_EPS,
                norm_eps: self.cfg.rms_norm_eps,
            },
            DepthStates { rows: m, stride },
        )
    }

    fn encode_cross_pass_control(
        &self,
        frame: &mut Frame,
        bank_stream: &DeviceBuffer,
        (bank_blocks, bank_first_block): (usize, usize),
        (cq_key, ctrl_prefix, gamma_key): (&str, &str, &str),
        (raw_src, out): (&DeviceBuffer, &DeviceBuffer),
    ) -> Result<(), EngError> {
        let (rp, h, m, gr) = (self.rp, self.rp.hidden, self.m, self.cfg.gate_rank);
        let health = self.rd.health_buf.range(0, 4)?;
        let cq = Some(self.f32_range(cq_key)?);
        self.encode_depth_mix(
            frame,
            bank_stream,
            (bank_first_block, bank_blocks),
            (cq, None),
            &rp.ctrl_msg,
        )?;
        frame.depth_attention_norm_cat(
            DepthNormCatCall {
                src_a: self.f32_buf(raw_src, m * h)?,
                src_b: self.f32_buf(&rp.ctrl_msg, m * h)?,
                dst: self.f32_buf(&rp.ctrl_gate, m * 2 * h)?,
                health,
            },
            h,
            MIX_EPS,
            m,
        )?;
        for (sfx, dims, src, dst) in [
            ("down_weight", (gr, 2 * h), &rp.ctrl_gate, &rp.ctrl_mid),
            ("gain_weight", (h, gr), &rp.ctrl_mid, &rp.ctrl_gain),
            ("forget_weight", (h, gr), &rp.ctrl_mid, &rp.ctrl_forget),
        ] {
            self.bf16_mm(frame, &format!("{ctrl_prefix}.{sfx}"), dims, src, dst)?;
        }
        frame.depth_attention_control_norm_rows(
            DepthControlNormCall {
                x: self.f32_buf(raw_src, m * h)?,
                msg: self.f32_buf(&rp.ctrl_msg, m * h)?,
                gain: self.f32_buf(&rp.ctrl_gain, m * h)?,
                forget: self.f32_buf(&rp.ctrl_forget, m * h)?,
                gamma: self.f32_range(gamma_key)?,
                out: self.f32_buf(out, m * h)?,
                health,
            },
            h,
            self.cfg.rms_norm_eps,
            m,
        )
    }

    fn encode_attention_inputs_and_projs(
        &self,
        frame: &mut Frame,
        visit: LayerVisit,
        cur_is_a: bool,
        n_sealed: usize,
        bank_info: Option<(usize, usize)>,
    ) -> Result<(), EngError> {
        let (rp, cfg, p, local) = (
            self.rp,
            self.cfg,
            visit.weight_layer,
            visit.attention == Attention::Local,
        );
        let (cur_stream, bank_stream) = self.streams(cur_is_a);
        let layer = format!("model.llm.layers.{p}");
        let attn = format!("{layer}.attn");
        let norm_key = |i: usize| {
            if local {
                format!("{layer}.attn_norm.weight")
            } else {
                format!(
                    "{layer}.{}.weight",
                    ["q_input_norm", "k_input_norm", "v_input_norm"][i]
                )
            }
        };
        let query = |i: usize| -> Result<Option<DeviceRange<'_>>, EngError> {
            let Some(q) = p.checked_sub(1) else {
                return Ok(None);
            };
            Ok(Some(self.f32_range(&format!(
                "model.llm.attn_res.attn_queries.{q}#{}",
                if local { 0 } else { i }
            ))?))
        };
        let n_roles = if local { 1 } else { 3 };
        if let Some(bi) = bank_info {
            for i in 0..n_roles {
                self.encode_depth_mix(
                    frame,
                    cur_stream,
                    (0, n_sealed),
                    (query(i)?, None),
                    &rp.raw_in[i],
                )?;
            }
            let base = 2 * (p - cfg.core_start);
            for (i, (tag, qk, qo)) in [
                ("attn", "cross_pass_queries", 0),
                ("k", "cross_pass_kv_queries", 0),
                ("v", "cross_pass_kv_queries", 1),
            ]
            .into_iter()
            .enumerate()
            {
                let raw = if local { &rp.raw_in[0] } else { &rp.raw_in[i] };
                let (cq, cp, gk) = (
                    format!("model.llm.middle_cycle_{qk}#{}", base + qo),
                    format!("{layer}.controllers.{tag}"),
                    norm_key(i),
                );
                self.encode_cross_pass_control(
                    frame,
                    bank_stream,
                    bi,
                    (&cq, &cp, &gk),
                    (raw, &rp.norm_in[i]),
                )?;
            }
        } else {
            for i in 0..n_roles {
                let g = Some(self.f32_range(&norm_key(i))?);
                self.encode_depth_mix(
                    frame,
                    cur_stream,
                    (0, n_sealed),
                    (query(i)?, g),
                    &rp.norm_in[i],
                )?;
            }
        }
        let (h, q_ch, kv_ch, rel_len) = (rp.hidden, rp.q_ch, rp.kv_ch, rp.rel_len);
        let (ki, vi) = if local && bank_info.is_none() {
            (0, 0)
        } else {
            (1, 2)
        };
        for (sfx, r, src, dst) in [
            ("wq_du.weight", q_ch, &rp.norm_in[0], &rp.q_buf),
            ("wk_dv.weight", kv_ch, &rp.norm_in[ki], &rp.raw_k_buf),
            ("wv_dv.weight", kv_ch, &rp.norm_in[vi], &rp.raw_v_buf),
            ("wr_du.weight", rel_len, &rp.norm_in[0], &rp.rel_buf),
            (
                "attn_sink_proj.weight",
                cfg.q_heads,
                &rp.norm_in[0],
                &rp.sinks_buf,
            ),
            ("gate_attn.weight", q_ch, &rp.norm_in[0], &rp.gates_buf),
        ] {
            self.bf16_mm(frame, &format!("{attn}.{sfx}"), (r, h), src, dst)?;
        }
        if !local {
            let tn = cfg.kv_heads * SCONV_TAPS;
            for (sfx, src, dst) in [
                ("k_sconv.weight_proj", &rp.norm_in[ki], &rp.k_taps_buf),
                ("v_sconv.weight_proj", &rp.norm_in[vi], &rp.v_taps_buf),
            ] {
                self.bf16_mm(frame, &format!("{attn}.{sfx}"), (tn, h), src, dst)?;
            }
        }
        Ok(())
    }

    fn encode_attention_prep_and_body(
        &self,
        frame: &mut Frame,
        visit: LayerVisit,
        cur_is_a: bool,
        n_sealed: &mut usize,
    ) -> Result<(), EngError> {
        let (rp, rd, cfg, m) = (self.rp, self.rd, self.cfg, self.m);
        let (cur_stream, _) = self.streams(cur_is_a);
        let (p, slot, local) = (
            visit.weight_layer,
            visit.state_slot,
            visit.attention == Attention::Local,
        );
        let (layer, attn) = (
            format!("model.llm.layers.{p}"),
            format!("model.llm.layers.{p}.attn"),
        );
        let (h, q_ch, kv_ch, rel_len) = (rp.hidden, rp.q_ch, rp.kv_ch, rp.rel_len);
        let vconv = &rd.visit_convs[slot];
        let tap = if local { "weight" } else { "static_w" };
        let prep_call = RelativePrepCall {
            q: self.f32_buf(&rp.q_buf, m * q_ch)?,
            relative: self.f32_buf(&rp.rel_buf, m * rel_len)?,
            raw_k: self.f32_buf(&rp.raw_k_buf, m * kv_ch)?,
            raw_v: self.f32_buf(&rp.raw_v_buf, m * kv_ch)?,
            k: self.f32_buf(&rp.k_buf, m * kv_ch)?,
            v: self.f32_buf(&rp.v_buf, m * kv_ch)?,
            sinks: self.f32_buf(&rp.sinks_buf, m * cfg.q_heads)?,
            gates: self.f32_buf(&rp.gates_buf, m * q_ch)?,
            query_scale: self.f32_range(&format!("{attn}.q_l2_clip.scale"))?,
            relative_scale: self.f32_range(&format!("{attn}.rel_l2_clip.scale"))?,
            key_taps: self.f32_range(&format!("{attn}.k_sconv.{tap}"))?,
            value_taps: self.f32_range(&format!("{attn}.v_sconv.{tap}"))?,
            key_history: vconv.k_hist.range(0, vconv.k_hist.bytes())?,
            value_history: vconv.v_hist.range(0, vconv.v_hist.bytes())?,
            status: rd.prep_status_buf.range(0, rd.prep_status_buf.bytes())?,
            position: (!local).then_some(self.first_pos_i32),
            shape: RelativePrepShape {
                queries: cfg.q_heads,
                kv: cfg.kv_heads,
                dims: cfg.d_rel,
            },
            history: self.initial_hist,
            math: RelativePrepMath {
                qk_limit: cfg.qk_l2_clip,
                rel_limit: cfg.rel_l2_clip,
                eps: cfg.rms_norm_eps,
                log: (!local).then_some(RelativeLogScale {
                    floor: cfg.log_floor,
                    alpha: cfg.log_alpha,
                }),
            },
        };
        let dyn_taps = if local {
            None
        } else {
            let tn = m * cfg.kv_heads * SCONV_TAPS;
            Some((
                self.f32_buf(&rp.k_taps_buf, tn)?,
                self.f32_buf(&rp.v_taps_buf, tn)?,
            ))
        };
        frame.relative_prep_batch(prep_call, m, self.f32_buf(&rp.pos_scales_buf, m)?, dyn_taps)?;
        let ring = &self.rings[slot];
        let tbl = self
            .tables
            .get(&format!("{attn}.rel_logits_proj.proj"))
            .expect("cached rel table");
        frame.relative_attention_batch(RelativeAttentionBatchCall {
            shape: ring.shape,
            n_tokens: m,
            first_pos: self.first_pos_i32,
            out: self.f32_buf(&rp.attn_out_buf, m * q_ch)?,
            k_cache: ring.k_cache.range(0, ring.k_cache.bytes())?,
            v_cache: ring.v_cache.range(0, ring.v_cache.bytes())?,
            status: self.attn_status_buf.range(0, 4)?,
            q: self.f32_buf(&rp.q_buf, m * q_ch)?,
            k: self.f32_buf(&rp.k_buf, m * kv_ch)?,
            v: self.f32_buf(&rp.v_buf, m * kv_ch)?,
            relative: self.f32_buf(&rp.rel_buf, m * rel_len)?,
            table: tbl.range(0, tbl.bytes())?,
            sinks: self.f32_buf(&rp.sinks_buf, m * cfg.q_heads)?,
            gates: self.f32_buf(&rp.gates_buf, m * q_ch)?,
        })?;
        self.bf16_mm(
            frame,
            &format!("{attn}.wo_ud.weight"),
            (h, q_ch),
            &rp.attn_out_buf,
            &rp.wo_out_buf,
        )?;
        let seal = p.is_multiple_of(cfg.n_layers_per_attn_res_block);
        let state = (!seal)
            .then(|| {
                cur_stream
                    .range(0, self.states_bytes(1))
                    .map(|r| (r, rp.stream_stride))
            })
            .transpose()?;
        self.encode_sconv(
            frame,
            &format!("{layer}.attn_sconv.weight"),
            &vconv.attn_hist,
            &rp.wo_out_buf,
            state,
            m,
        )?;
        if seal {
            frame.depth_attention_seal_states(
                DepthSealCall {
                    state: cur_stream.range(0, self.states_bytes(*n_sealed + 2))?,
                    next: self.f32_buf(&rp.sconv_out_buf, m * h)?,
                    health: rd.health_buf.range(0, 4)?,
                },
                DepthStreamShape {
                    blocks: *n_sealed,
                    width: h,
                    eps: MIX_EPS,
                },
                DepthStates {
                    rows: m,
                    stride: rp.stream_stride,
                },
            )?;
            *n_sealed += 1;
        }
        Ok(())
    }

    fn encode_mlp_and_router(
        &self,
        frame: &mut Frame,
        visit: LayerVisit,
        cur_is_a: bool,
        n_sealed: usize,
        bank_info: Option<(usize, usize)>,
    ) -> Result<(), EngError> {
        let (rp, cfg, p, m, h) = (
            self.rp,
            self.cfg,
            visit.weight_layer,
            self.m,
            self.rp.hidden,
        );
        let (cur_stream, bank_stream) = self.streams(cur_is_a);
        let layer = format!("model.llm.layers.{p}");
        let mq = Some(self.f32_range(&format!("model.llm.attn_res.mlp_queries.{p}"))?);
        let mn = format!("{layer}.mlp_norm.weight");
        if let Some(bi) = bank_info {
            self.encode_depth_mix(frame, cur_stream, (0, n_sealed), (mq, None), &rp.raw_in[0])?;
            let cq = format!(
                "model.llm.middle_cycle_cross_pass_queries#{}",
                2 * (p - cfg.core_start) + 1
            );
            self.encode_cross_pass_control(
                frame,
                bank_stream,
                bi,
                (&cq, &format!("{layer}.controllers.mlp"), &mn),
                (&rp.raw_in[0], &rp.norm_in[0]),
            )?;
        } else {
            self.encode_depth_mix(
                frame,
                cur_stream,
                (0, n_sealed),
                (mq, Some(self.f32_range(&mn)?)),
                &rp.norm_in[0],
            )?;
        }
        self.bf16_mm(
            frame,
            &format!("{layer}.mlp.gate.weight"),
            (cfg.n_routed_experts, h),
            &rp.norm_in[0],
            &rp.router_logits_buf,
        )?;
        frame.router_sigmoid_select_rows(RouterSigmoidCall {
            shape: RouterShape {
                m,
                hidden: h,
                n_expert: cfg.n_routed_experts,
                top_k: cfg.top_k,
            },
            bias: Some(RouterSigmoidBias::HostRounded {
                values: self.f32_range(&format!("{layer}.mlp.gate.bias"))?,
                floor: ROUTE_NORMALIZATION_FLOOR,
                scale: cfg.route_scale,
            }),
            logits: self.f32_buf(&rp.router_logits_buf, m * cfg.n_routed_experts)?,
            ids: self.f32_buf(&rp.router_ids_buf, m * cfg.top_k)?,
            weights: self.f32_buf(&rp.router_weights_buf, m * cfg.top_k)?,
            status: self.rd.router_status_buf.range(0, 4)?,
        })
    }

    fn plan_and_upload_moe_groups(
        &self,
        w13: &MoeStackMeta,
        w2: &MoeStackMeta,
        pm: &mut resident_prefill_profile::ResidentPrefillMetrics,
    ) -> Result<(usize, usize, usize, usize, usize), EngError> {
        let t_plan = self.prof.then(Instant::now);
        let (m, top_k, n_experts, rp) = (self.m, self.cfg.top_k, w13.n_experts, self.rp);
        let n_pairs_total = m * top_k;
        let ids_raw = rp.router_ids_buf.read(0, n_pairs_total * 4)?;
        let wts_raw = rp.router_weights_buf.read(0, n_pairs_total * 4)?;
        pm.host_bytes_rd += (n_pairs_total * 8) as u64;

        let mut active = self.proj.moe_active_scratch.borrow_mut();
        active.clear();
        let mut weights_f32 = [0.0f32; MAX_RESIDENT_PREFILL_M * 16];
        for pair in 0..n_pairs_total {
            let id =
                i32::from_le_bytes(ids_raw[pair * 4..pair * 4 + 4].try_into().expect("4 bytes"));
            let wt =
                f32::from_le_bytes(wts_raw[pair * 4..pair * 4 + 4].try_into().expect("4 bytes"));
            if id < 0 || (id as usize) >= n_experts || !wt.is_finite() {
                return Err(EngError::Backend {
                    operation: "inkling_metal_resident_prefill",
                    message: format!(
                        "invalid router selection id={id} weight={wt} (n_experts={n_experts})"
                    ),
                });
            }
            weights_f32[pair] = wt;
            if wt != 0.0 {
                active.push(((pair / top_k) as u32, (pair % top_k) as u32, id as u32));
            }
        }
        let (mut plan_scratch, mut plan) = (
            self.proj.moe_group_scratch.borrow_mut(),
            self.proj.moe_group_plan.borrow_mut(),
        );
        plan.build_filtered(
            &mut plan_scratch,
            m,
            top_k,
            n_experts,
            &active,
            GroupPlanConfig {
                tile_m: Some(FP_QUANT_MOE_GROUP_TILE_M as u32),
                order: TileOrder::LptDesc,
                keep_tiers_contiguous: false,
            },
            |_| ResidencyTier::Card,
        )?;
        let (total_pairs, n_groups) = (plan.total_active, plan.tiles.len());
        grouped_moe_stats::record(total_pairs, plan.unique_experts, n_groups);
        let groups_padded = (n_groups * std::mem::size_of::<FpQuantMoeGroup>())
            .next_multiple_of(64)
            .max(64);
        let tok_bytes = (total_pairs * 4).max(4);
        let slot_bytes = n_pairs_total * std::mem::size_of::<FpQuantMoeTokenSlot>();
        {
            let mut st = self.proj.scratch_bytes.borrow_mut();
            if n_groups > 0 {
                st.clear();
                st.reserve(groups_padded + tok_bytes);
                for tile in &plan.tiles {
                    let eid = tile.expert_id as usize;
                    FpQuantMoeGroup {
                        expert_id: tile.expert_id,
                        count: tile.count,
                        pair_base: tile.col_base,
                        _pad0: 0,
                        w13_outer: w13.outer_scales[eid],
                        w2_outer: w2.outer_scales[eid],
                        _pad1: 0,
                        _pad2: 0,
                    }
                    .write_le_bytes(&mut st);
                }
                st.resize(groups_padded, 0);
                for &t in &plan.tok_of_col {
                    st.extend_from_slice(&t.to_le_bytes());
                }
                rp.moe_group_buf.write(0, &st)?;
                pm.host_bytes_wr += st.len() as u64;
            }
            st.clear();
            st.reserve(slot_bytes);
            for (pair, &col) in plan.col_of_pair[..n_pairs_total].iter().enumerate() {
                let (pair_idx, route_weight) = if col == INACTIVE_COL {
                    (FP_QUANT_MOE_INACTIVE_PAIR, 0.0)
                } else {
                    (col, weights_f32[pair])
                };
                FpQuantMoeTokenSlot {
                    pair_idx,
                    route_weight,
                }
                .write_le_bytes(&mut st);
            }
            rp.moe_slot_buf.write(0, &st)?;
            pm.host_bytes_wr += st.len() as u64;
        }
        drop(plan);
        drop(plan_scratch);
        drop(active);
        if let Some(t0) = t_plan {
            pm.host_route_plan_us += t0.elapsed().as_micros() as u64;
        }
        Ok((n_groups, total_pairs, groups_padded, tok_bytes, slot_bytes))
    }

    fn finish_moe_visit(
        &self,
        frame: &mut Frame,
        visit: LayerVisit,
        cur_is_a: bool,
        pm: &mut resident_prefill_profile::ResidentPrefillMetrics,
        t_enc: Option<Instant>,
    ) -> Result<(), EngError> {
        let (rp, rd, cfg, m) = (self.rp, self.rd, self.cfg, self.m);
        let (h, top_k) = (rp.hidden, cfg.top_k);
        let (cur_stream, _) = self.streams(cur_is_a);
        let layer = format!("model.llm.layers.{}", visit.weight_layer);
        let vconv = &rd.visit_convs[visit.state_slot];
        let sconv_state = Some((cur_stream.range(0, self.states_bytes(1))?, rp.stream_stride));
        let mlp_sconv = format!("{layer}.mlp_sconv.weight");
        let (w13_name, w2_name) = (
            format!("{layer}.mlp.experts.w13_weight"),
            format!("{layer}.mlp.experts.w2_weight"),
        );
        let (w13, w2) = (
            self.moe_cache.get(&w13_name).expect("cached w13"),
            self.moe_cache.get(&w2_name).expect("cached w2"),
        );
        let moe_r = |abs, len| rd.moe_range(&self.proj.pages, abs, len);
        let (w13_codes, w13_codes_off) = moe_r(w13.codes_abs, w13.code_bytes_total)?;
        let (w13_scales, w13_scales_off) = moe_r(w13.scales_abs, w13.scale_bytes_total)?;
        let (w2_codes, w2_codes_off) = moe_r(w2.codes_abs, w2.code_bytes_total)?;
        let (w2_scales, w2_scales_off) = moe_r(w2.scales_abs, w2.scale_bytes_total)?;

        if m == 1 {
            // Single-token chunk: stay 100% GPU-resident with zero mid-visit sync.
            frame.fp_quant_moe_routed(FpQuantMoeRoutedCall {
                w13_mode: w13.mode,
                w13_codes,
                w13_codes_off,
                w13_scales,
                w13_scales_off,
                w2_mode: w2.mode,
                w2_codes,
                w2_codes_off,
                w2_scales,
                w2_scales_off,
                n_experts: w13.n_experts,
                n_used: top_k,
                n_pairs: w2.cols,
                hidden: h,
                caps: cfg.mlp_caps,
                ids: self.f32_buf(&rp.router_ids_buf, top_k)?,
                weights: self.f32_buf(&rp.router_weights_buf, top_k)?,
                w13_outer: self.f32_range(&format!("{w13_name}#outer"))?,
                w2_outer: self.f32_range(&format!("{w2_name}#outer"))?,
                x: self.f32_buf(&rp.norm_in[0], h)?,
                mid: self.f32_buf(&rp.moe_mid_buf, top_k * w2.cols)?,
                y_slots: self.f32_buf(&rp.moe_yslots_buf, top_k * h)?,
                out: self.f32_buf(&rp.moe_out_buf, h)?,
            })?;
            self.encode_sconv(
                frame,
                &mlp_sconv,
                &vconv.mlp_hist,
                &rp.moe_out_buf,
                sconv_state,
                1,
            )?;
            if let Some(t0) = t_enc {
                pm.encode_us += t0.elapsed().as_micros() as u64;
            }
            return Ok(());
        }
        if let Some(t0) = t_enc {
            pm.encode_us += t0.elapsed().as_micros() as u64;
        }
        let t_drain = self.prof.then(Instant::now);
        let mut old_frame = std::mem::replace(frame, self.proj.ctx.frame());
        let gpu_ns = old_frame.drain()?;
        if let Some(t0) = t_drain {
            pm.drain_wall_us += t0.elapsed().as_micros() as u64;
        }
        pm.drain_gpu_us += gpu_ns / 1_000;
        pm.drains += 1;

        let (n_groups, total_pairs, groups_padded, tok_bytes, slot_bytes) =
            self.plan_and_upload_moe_groups(w13, w2, pm)?;
        let t_enc2 = self.prof.then(Instant::now);
        let pairs_nz = total_pairs.max(1);
        frame.fp_quant_moe_grouped(FpQuantMoeGroupedCall {
            w13_mode: w13.mode,
            w13_codes,
            w13_codes_off,
            w13_scales,
            w13_scales_off,
            w2_mode: w2.mode,
            w2_codes,
            w2_codes_off,
            w2_scales,
            w2_scales_off,
            n_experts: w13.n_experts,
            n_tokens: m,
            max_used: top_k,
            n_pairs: w2.cols,
            hidden: h,
            n_groups,
            total_pairs,
            caps: cfg.mlp_caps,
            x: self.f32_buf(&rp.norm_in[0], m * h)?,
            groups: rp.moe_group_buf.range(0, groups_padded)?,
            tile_toks: rp.moe_group_buf.range(groups_padded, tok_bytes)?,
            token_slots: rp.moe_slot_buf.range(0, slot_bytes)?,
            mid: self.f32_buf(&rp.moe_mid_buf, pairs_nz * w2.cols)?,
            y_slots: self.f32_buf(&rp.moe_yslots_buf, pairs_nz * h)?,
            out: self.f32_buf(&rp.moe_out_buf, m * h)?,
        })?;
        self.encode_sconv(
            frame,
            &mlp_sconv,
            &vconv.mlp_hist,
            &rp.moe_out_buf,
            sconv_state,
            m,
        )?;
        if let Some(t0) = t_enc2 {
            pm.encode_us += t0.elapsed().as_micros() as u64;
        }
        Ok(())
    }

    fn run_all_visits(
        &self,
        frame: &mut Frame,
        pm: &mut resident_prefill_profile::ResidentPrefillMetrics,
    ) -> Result<(), EngError> {
        let run_one = |frame: &mut Frame,
                       pm: &mut resident_prefill_profile::ResidentPrefillMetrics,
                       visit: LayerVisit,
                       cur_is_a: bool,
                       n_sealed: &mut usize,
                       bank_info: Option<(usize, usize)>|
         -> Result<(), EngError> {
            let t_enc = self.prof.then(Instant::now);
            self.encode_attention_inputs_and_projs(frame, visit, cur_is_a, *n_sealed, bank_info)?;
            self.encode_attention_prep_and_body(frame, visit, cur_is_a, n_sealed)?;
            self.encode_mlp_and_router(frame, visit, cur_is_a, *n_sealed, bank_info)?;
            self.finish_moe_visit(frame, visit, cur_is_a, pm, t_enc)
        };
        let (mut cur_is_a, mut n_sealed, width) =
            (true, 0usize, self.cfg.core_end - self.cfg.core_start);
        let suffix = self.cfg.core_start + self.cfg.num_passes * width;
        for &visit in &self.cfg.visits[..self.cfg.core_start] {
            run_one(frame, pm, visit, cur_is_a, &mut n_sealed, None)?;
        }
        let prelude_blocks = n_sealed;
        let prelude_bytes = self.states_bytes(prelude_blocks + 1);
        let t_enc = self.prof.then(Instant::now);
        frame.copy_device(
            self.streams(cur_is_a).0.range(0, prelude_bytes)?,
            self.rp.prelude.range(0, prelude_bytes)?,
        )?;
        if let Some(t0) = t_enc {
            pm.encode_us += t0.elapsed().as_micros() as u64;
        }
        let mut bank_info: Option<(usize, usize)> = None;
        for pass in 0..self.cfg.num_passes {
            let start = self.cfg.core_start + pass * width;
            if pass > 0 {
                bank_info = Some((n_sealed, prelude_blocks + 1));
                cur_is_a = !cur_is_a;
                n_sealed = prelude_blocks;
                let t_enc = self.prof.then(Instant::now);
                frame.copy_device(
                    self.rp.prelude.range(0, prelude_bytes)?,
                    self.streams(cur_is_a).0.range(0, prelude_bytes)?,
                )?;
                if let Some(t0) = t_enc {
                    pm.encode_us += t0.elapsed().as_micros() as u64;
                }
            }
            for &visit in &self.cfg.visits[start..start + width] {
                run_one(frame, pm, visit, cur_is_a, &mut n_sealed, bank_info)?;
            }
        }
        for &visit in &self.cfg.visits[suffix..] {
            run_one(frame, pm, visit, cur_is_a, &mut n_sealed, None)?;
        }
        Ok(())
    }
}

impl MetalSafetensorsProjection {
    /// Returns the total Metal allocation bytes of the reusable resident prefill workspace (0 if
    /// never initialized).
    pub(crate) fn resident_prefill_workspace_bytes(&self) -> usize {
        self.resident_prefill
            .borrow()
            .as_ref()
            .map_or(0, |rp| rp.workspace_bytes)
    }

    fn upload_prefill_chunk(
        &self,
        cfg: &InklingDecodeConfig<'_>,
        first_pos: usize,
        embed_rows: &[Vec<f32>],
        rd: &InklingResidentDecode,
        rp: &InklingResidentPrefill,
        pm: &mut resident_prefill_profile::ResidentPrefillMetrics,
    ) -> Result<(), EngError> {
        let (m, h, stride) = (embed_rows.len(), cfg.hidden, rp.stream_stride);
        let mut st = self.scratch_bytes.borrow_mut();
        st.clear();
        st.reserve(h * 4);
        for (t, row) in embed_rows.iter().enumerate() {
            st.clear();
            for &v in row {
                st.extend_from_slice(&v.to_le_bytes());
            }
            rp.stream_a.write(t * stride * h * 4, &st)?;
            pm.host_bytes_wr += (h * 4) as u64;
        }
        st.clear();
        let log_scale = RelativeLogScale {
            floor: cfg.log_floor,
            alpha: cfg.log_alpha,
        };
        for t in 0..m {
            let p = i32::try_from(first_pos + t)
                .map_err(|_| EngError::BadRequest("position overflows i32".to_owned()))?;
            st.extend_from_slice(&relative_position_scale(p, log_scale).to_le_bytes());
        }
        rp.pos_scales_buf.write(0, &st)?;
        pm.host_bytes_wr += (m * 4) as u64;
        drop(st);
        self.attn_status_buf
            .borrow()
            .write(0, &0i32.to_le_bytes())?;
        rd.health_buf.write(0, &0.0f32.to_le_bytes())?;
        rd.router_status_buf.write(0, &0i32.to_le_bytes())?;
        pm.host_bytes_wr += 12;
        Ok(())
    }

    fn verify_prefill_latches(
        attn_status_buf: &DeviceBuffer,
        rd: &InklingResidentDecode,
        pm: &mut resident_prefill_profile::ResidentPrefillMetrics,
    ) -> Result<(), EngError> {
        let attn_st = i32::from_le_bytes(attn_status_buf.read(0, 4)?.try_into().expect("4 bytes"));
        let r_st = i32::from_le_bytes(
            rd.router_status_buf
                .read(0, 4)?
                .try_into()
                .expect("4 bytes"),
        );
        let health_val = f32::from_le_bytes(rd.health_buf.read(0, 4)?.try_into().expect("4 bytes"));
        pm.host_bytes_rd += 12;
        if attn_st != 0 || r_st != 0 || !health_val.is_finite() {
            return Err(EngError::Backend {
                operation: "inkling_metal_resident_prefill",
                message: format!(
                    "non-finite or invalid resident prefill state (attn_status={attn_st:#x}, router_status={r_st:#x}, health={health_val})"
                ),
            });
        }
        Ok(())
    }

    /// Runs ONE full multi-row Inkling 2 Mini prefill chunk (`1 <= m <= 64`, `embed_rows` -> all
    /// 48 visits updating GPU KV rings and GPU 4-tap conv histories) completely GPU-resident.
    ///
    /// Returns `Ok(true)` when executed on the resident path, or `Ok(false)` to fall back to the
    /// legacy grouped path if a required BF16 weight is unavailable or `m > MAX_RESIDENT_PREFILL_M`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_chunk_resident(
        &self,
        metadata: &SafetensorsShardReader,
        file_bytes: &[u8],
        cfg: &InklingDecodeConfig<'_>,
        first_pos: usize,
        embed_rows: &[Vec<f32>],
        conv_tails: &[VisitConvTails<'_>],
        load_vec: impl FnMut(&str, usize) -> Result<Vec<f32>, EngError>,
        load_row: impl FnMut(&str, usize, usize) -> Result<Vec<f32>, EngError>,
    ) -> Result<bool, EngError> {
        let m = embed_rows.len();
        if m == 0 || m > MAX_RESIDENT_PREFILL_M || !self.has_relative_rings() {
            return Ok(false);
        }
        if embed_rows.iter().any(|r| r.len() != cfg.hidden) {
            return Err(EngError::BadRequest(
                "resident prefill embed row length mismatches hidden width".to_owned(),
            ));
        }
        let prof = resident_prefill_profile::enabled();
        let mut pm = resident_prefill_profile::ResidentPrefillMetrics {
            chunks: 1,
            ..Default::default()
        };
        let Some(n_pairs) = self.ensure_resident_ready(
            metadata, file_bytes, cfg, conv_tails, None, load_vec, load_row,
        )?
        else {
            return Ok(false);
        };
        if self.resident_prefill.borrow().is_none() {
            *self.resident_prefill.borrow_mut() =
                Some(InklingResidentPrefill::new(&self.ctx, cfg, n_pairs)?);
        }
        let t_up = prof.then(Instant::now);
        let (rd_borrow, rp_borrow) = (
            self.resident_decode.borrow(),
            self.resident_prefill.borrow(),
        );
        let (rd, rp) = (
            rd_borrow.as_ref().expect("resident decode ready"),
            rp_borrow.as_ref().expect("resident prefill ready"),
        );
        if m > rp.max_m || rp.hidden != cfg.hidden || rp.n_pairs != n_pairs || rp.top_k != cfg.top_k
        {
            return Err(EngError::BadRequest(
                "resident prefill workspace geometry mismatch".to_owned(),
            ));
        }
        self.upload_prefill_chunk(cfg, first_pos, embed_rows, rd, rp, &mut pm)?;
        if let Some(t0) = t_up {
            pm.embed_upload_us += t0.elapsed().as_micros() as u64;
        }

        let first_pos_i32 = i32::try_from(first_pos)
            .map_err(|_| EngError::BadRequest("first_pos overflows i32".to_owned()))?;
        let (rings, tables, copies) = (
            self.rel_rings.borrow(),
            self.rel_tables.borrow(),
            self.copies.borrow(),
        );
        let (bf16_cache, moe_cache, attn_status_buf) = (
            self.bf16_cache.borrow(),
            self.moe_cache.borrow(),
            self.attn_status_buf.borrow(),
        );
        let vctx = PrefillVisitCtx {
            proj: self,
            cfg,
            rd,
            rp,
            rings: &rings,
            tables: &tables,
            copies: &copies,
            bf16_cache: &bf16_cache,
            moe_cache: &moe_cache,
            attn_status_buf: &attn_status_buf,
            m,
            first_pos_i32,
            initial_hist: first_pos.min(SCONV_PAST),
            prof,
        };
        let mut frame = self.ctx.frame();
        vctx.run_all_visits(&mut frame, &mut pm)?;
        let t_drain = prof.then(Instant::now);
        let gpu_ns = frame.drain()?;
        if let Some(t0) = t_drain {
            pm.drain_wall_us += t0.elapsed().as_micros() as u64;
        }
        pm.drain_gpu_us += gpu_ns / 1_000;
        pm.drains += 1;
        Self::verify_prefill_latches(&attn_status_buf, rd, &mut pm)?;
        if prof {
            resident_prefill_profile::record(pm);
        }
        let _ = self.resident_prefill_workspace_bytes();
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::resident_prefill_enabled;

    #[test]
    fn resident_prefill_env_switch_follows_fail_safe_default_on_policy() {
        const CHILD: &str = "family::inkling::metal_prefill::tests::resident_prefill_env_switch_follows_fail_safe_default_on_policy";
        if std::env::var_os("INKLING_SLICE4_SWITCH_CHILD").is_some() {
            println!("resident_prefill={}", resident_prefill_enabled());
            return;
        }
        let exe = std::env::current_exe().expect("test binary");
        let cases: &[(Option<&str>, bool)] = &[
            (None, true),
            (Some("1"), true),
            (Some("true"), true),
            (Some(" ON "), true),
            (Some("yes"), false),
            (Some("0"), false),
            (Some("false"), false),
            (Some("off"), false),
            (Some(""), false),
            (Some("maybe"), false),
            (Some("0\r"), false),
            (Some("flase"), false),
        ];
        for &(val, want) in cases {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", CHILD, "--test-threads", "1", "--nocapture"])
                .env("INKLING_SLICE4_SWITCH_CHILD", "1")
                .env_remove("FIFI_METAL_INKLING_RESIDENT_PREFILL");
            if let Some(v) = val {
                cmd.env("FIFI_METAL_INKLING_RESIDENT_PREFILL", v);
            }
            let out = cmd.output().expect("spawn slice4 switch child");
            let stdout = String::from_utf8_lossy(&out.stdout);
            let needle = format!("resident_prefill={want}");
            assert!(
                out.status.success() && stdout.contains(&needle),
                "case ({val:?}) expected {needle:?}, got status={} stdout:\n{stdout}",
                out.status
            );
        }
        // Non-UTF-8 rollback value must fail safe to disabled.
        {
            use std::os::unix::ffi::OsStrExt;
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", CHILD, "--test-threads", "1", "--nocapture"])
                .env("INKLING_SLICE4_SWITCH_CHILD", "1")
                .env(
                    "FIFI_METAL_INKLING_RESIDENT_PREFILL",
                    std::ffi::OsStr::from_bytes(b"\xff"),
                );
            let out = cmd.output().expect("spawn non-utf8 slice4 switch child");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && stdout.contains("resident_prefill=false"),
                "non-UTF-8 rollback failed:\n{stdout}"
            );
        }
    }
}
