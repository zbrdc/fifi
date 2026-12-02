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

use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::EngError;
use crate::family::expert_group_plan::{GroupPlanConfig, INACTIVE_COL, ResidencyTier, TileOrder};
use crate::family::inkling2::{Attention, LayerVisit};
use crate::kernels::metal::{
    DepthControlNormCall, DepthMixStatesCall, DepthMixStatesShape, DepthNormCatCall, DepthSealCall,
    DepthStates, DepthStreamShape, DeviceBuffer, DeviceRange, FP_QUANT_MAX_MOE_EXPERTS,
    FP_QUANT_MOE_GROUP_TILE_M, FP_QUANT_MOE_INACTIVE_PAIR, FpQuantMoeGroup, FpQuantMoeGroupedCall,
    FpQuantMoeRoutedCall, FpQuantMoeTokenSlot, Frame, MetalContext, RELATIVE_HEAD_DIM,
    RelativeAttentionBatchCall, RelativeLogScale, RelativePrepCall, RelativePrepMath,
    RelativePrepShape, RouterShape, RouterSigmoidBias, RouterSigmoidCall, ShortConvBatchCall,
    relative_position_scale,
};
use crate::weights::nemotron_shards::NemotronShardReader;

use super::inkling_metal::{MetalSafetensorsProjection, encode_bf16_tiled, grouped_moe_stats};
use super::inkling_metal_decode::{
    InklingDecodeConfig, MIX_EPS, ROUTE_NORMALIZATION_FLOOR, SCONV_PAST, SCONV_TAPS, VisitConvTails,
};

pub(crate) const MAX_RESIDENT_PREFILL_M: usize = 64;

/// Default-on switch for GPU-resident multi-row Inkling prefill. Qualified on M4 Max (live
/// `enginesrv` 1111 vs 111 vs 00, full-vocab KLD, cancellation/restore, zero allocation drift,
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

impl MetalSafetensorsProjection {
    /// Returns the total Metal allocation bytes of the reusable resident prefill workspace (0 if
    /// never initialized).
    pub(crate) fn resident_prefill_workspace_bytes(&self) -> usize {
        self.resident_prefill
            .borrow()
            .as_ref()
            .map_or(0, |rp| rp.workspace_bytes)
    }

    /// Runs ONE full multi-row Inkling 2 Mini prefill chunk (`1 <= m <= 64`, `embed_rows` -> all
    /// 48 visits updating GPU KV rings and GPU 4-tap conv histories) completely GPU-resident.
    ///
    /// Returns `Ok(true)` when executed on the resident path, or `Ok(false)` to fall back to the
    /// legacy grouped path if a required BF16 weight is unavailable or `m > MAX_RESIDENT_PREFILL_M`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_chunk_resident(
        &self,
        metadata: &NemotronShardReader,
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
        let h = cfg.hidden;
        if embed_rows.iter().any(|r| r.len() != h) {
            return Err(EngError::BadRequest(
                "resident prefill embed row length mismatches hidden width".to_owned(),
            ));
        }

        let prof = resident_prefill_profile::enabled();
        let mut pm = resident_prefill_profile::ResidentPrefillMetrics {
            chunks: 1,
            ..Default::default()
        };

        // Phase 1: Ensure shared decode weight/conv caches and reusable prefill workspace exist.
        let Some(n_pairs) = self.ensure_resident_ready(
            metadata, file_bytes, cfg, conv_tails, None, load_vec, load_row,
        )?
        else {
            return Ok(false);
        };
        if self.resident_prefill.borrow().is_none() {
            let rp = InklingResidentPrefill::new(&self.ctx, cfg, n_pairs)?;
            *self.resident_prefill.borrow_mut() = Some(rp);
        }

        // Phase 2: Upload initial embed rows into `stream_a`, upload `pos_scales`, reset statuses.
        let t_up = prof.then(Instant::now);
        let rd_borrow = self.resident_decode.borrow();
        let rd = rd_borrow.as_ref().expect("resident decode ready");
        let rp_borrow = self.resident_prefill.borrow();
        let rp = rp_borrow.as_ref().expect("resident prefill ready");
        if m > rp.max_m || rp.hidden != h || rp.n_pairs != n_pairs || rp.top_k != cfg.top_k {
            return Err(EngError::BadRequest(
                "resident prefill workspace geometry mismatch".to_owned(),
            ));
        }
        let stride = rp.stream_stride;
        {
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
            // Precompute exact f64 log position scales for global visits once per chunk.
            st.clear();
            let log_scale = RelativeLogScale {
                floor: cfg.log_floor,
                alpha: cfg.log_alpha,
            };
            for t in 0..m {
                let p = i32::try_from(first_pos + t)
                    .map_err(|_| EngError::BadRequest("position overflows i32".to_owned()))?;
                let s = relative_position_scale(p, log_scale);
                st.extend_from_slice(&s.to_le_bytes());
            }
            rp.pos_scales_buf.write(0, &st)?;
            pm.host_bytes_wr += (m * 4) as u64;
        }
        self.attn_status_buf
            .borrow()
            .write(0, &0i32.to_le_bytes())?;
        rd.health_buf.write(0, &0.0f32.to_le_bytes())?;
        rd.router_status_buf.write(0, &0i32.to_le_bytes())?;
        pm.host_bytes_wr += 12;
        if let Some(t0) = t_up {
            pm.embed_upload_us += t0.elapsed().as_micros() as u64;
        }

        let first_pos_i32 = i32::try_from(first_pos)
            .map_err(|_| EngError::BadRequest("first_pos overflows i32".to_owned()))?;
        let initial_hist = first_pos.min(SCONV_PAST);
        let q_ch = rp.q_ch;
        let kv_ch = rp.kv_ch;
        let rel_len = rp.rel_len;

        let rings = self.rel_rings.borrow();
        let tables = self.rel_tables.borrow();
        let copies = self.copies.borrow();
        let bf16_cache = self.bf16_cache.borrow();
        let moe_cache = self.moe_cache.borrow();
        let attn_status_buf = self.attn_status_buf.borrow();

        let bf16_range =
            |name: &str, rows: usize, cols: usize| -> Result<DeviceRange<'_>, EngError> {
                let abs = bf16_cache
                    .get(&(name.to_owned(), rows, cols))
                    .and_then(|v| *v)
                    .expect("cached BF16 offset");
                let w_bytes = rows * cols * 2;
                if abs.is_multiple_of(4) && abs + w_bytes <= self.pages.bytes() {
                    self.pages.range(abs, w_bytes)
                } else {
                    copies
                        .get(&(abs, w_bytes))
                        .expect("cached BF16 copy")
                        .range(0, w_bytes)
                }
            };
        let f32_range = |key: &str| -> Result<DeviceRange<'_>, EngError> {
            let b = rd.f32_vecs.get(key).expect("cached f32 vec");
            b.range(0, b.bytes())
        };
        let states_bytes = |used: usize| -> usize { ((m - 1) * stride + used) * h * 4 };

        // Phase 3: Walk all 48 visits (prelude -> core passes -> suffix), pipelining MoE + finish
        // directly into the next visit's MetalFrame.
        let mut frame = self.ctx.frame();
        let mut cur_is_a = true;
        let mut n_sealed = 0usize;
        let width = cfg.core_end - cfg.core_start;
        let suffix = cfg.core_start + cfg.num_passes * width;

        let run_visit = |frame: &mut Frame,
                         visit: LayerVisit,
                         cur_is_a: bool,
                         n_sealed: &mut usize,
                         bank_info: Option<(usize, usize)>,
                         pm: &mut resident_prefill_profile::ResidentPrefillMetrics|
         -> Result<(), EngError> {
            let t_enc = prof.then(Instant::now);
            let cur_stream = if cur_is_a { &rp.stream_a } else { &rp.stream_b };
            let bank_stream = if cur_is_a { &rp.stream_b } else { &rp.stream_a };
            let p = visit.weight_layer;
            let slot = visit.state_slot;
            let local = visit.attention == Attention::Local;
            let layer = format!("model.llm.layers.{p}");
            let attn = format!("{layer}.attn");
            let health = rd.health_buf.range(0, 4)?;
            let cur_bytes = states_bytes(*n_sealed + 1);
            let cur_states = DepthStates { rows: m, stride };

            // 1. Attention depth-mix (+ optional cross-pass controllers) + norm -> rp.norm_in[0..3]
            let attn_norm_key = |role_idx: usize| -> String {
                if local {
                    format!("{layer}.attn_norm.weight")
                } else {
                    let nm = ["q_input_norm", "k_input_norm", "v_input_norm"][role_idx];
                    format!("{layer}.{nm}.weight")
                }
            };
            let attn_query_range = |role_idx: usize| -> Result<Option<DeviceRange<'_>>, EngError> {
                let Some(qidx) = p.checked_sub(1) else {
                    return Ok(None);
                };
                let row = if local { 0 } else { role_idx };
                let key = format!("model.llm.attn_res.attn_queries.{qidx}#{row}");
                Ok(Some(f32_range(&key)?))
            };

            if let Some((bank_blocks, bank_first_block)) = bank_info {
                let n_raw = if local { 1 } else { 3 };
                for i in 0..n_raw {
                    frame.depth_attention_mix_states(
                        DepthMixStatesCall {
                            state: cur_stream.range(0, cur_bytes)?,
                            query: attn_query_range(i)?,
                            gamma: None,
                            out: rp.raw_in[i].range(0, m * h * 4)?,
                            health,
                        },
                        DepthMixStatesShape {
                            first_block: 0,
                            blocks: *n_sealed,
                            width: h,
                            out_stride: h,
                            mix_eps: MIX_EPS,
                            norm_eps: cfg.rms_norm_eps,
                        },
                        cur_states,
                    )?;
                }
                let base_row = 2 * (p - cfg.core_start);
                let ctrl_specs = [
                    ("attn", "cross_pass_queries", 0usize),
                    ("k", "cross_pass_kv_queries", 0usize),
                    ("v", "cross_pass_kv_queries", 1usize),
                ];
                let bank_bytes = states_bytes(bank_blocks + 1);
                for (i, (tag, qkind, qoff)) in ctrl_specs.into_iter().enumerate() {
                    let raw_src = if local { &rp.raw_in[0] } else { &rp.raw_in[i] };
                    let cq_key = format!("model.llm.middle_cycle_{qkind}#{}", base_row + qoff);
                    frame.depth_attention_mix_states(
                        DepthMixStatesCall {
                            state: bank_stream.range(0, bank_bytes)?,
                            query: Some(f32_range(&cq_key)?),
                            gamma: None,
                            out: rp.ctrl_msg.range(0, m * h * 4)?,
                            health,
                        },
                        DepthMixStatesShape {
                            first_block: bank_first_block,
                            blocks: bank_blocks,
                            width: h,
                            out_stride: h,
                            mix_eps: MIX_EPS,
                            norm_eps: cfg.rms_norm_eps,
                        },
                        cur_states,
                    )?;
                    frame.depth_attention_norm_cat(
                        DepthNormCatCall {
                            src_a: raw_src.range(0, m * h * 4)?,
                            src_b: rp.ctrl_msg.range(0, m * h * 4)?,
                            dst: rp.ctrl_gate.range(0, m * 2 * h * 4)?,
                            health,
                        },
                        h,
                        MIX_EPS,
                        m,
                    )?;
                    let ctrl = format!("{layer}.controllers.{tag}");
                    encode_bf16_tiled(
                        frame,
                        bf16_range(&format!("{ctrl}.down_weight"), cfg.gate_rank, 2 * h)?,
                        &rp.ctrl_gate,
                        0,
                        &rp.ctrl_mid,
                        0,
                        m,
                        cfg.gate_rank,
                        2 * h,
                    )?;
                    encode_bf16_tiled(
                        frame,
                        bf16_range(&format!("{ctrl}.gain_weight"), h, cfg.gate_rank)?,
                        &rp.ctrl_mid,
                        0,
                        &rp.ctrl_gain,
                        0,
                        m,
                        h,
                        cfg.gate_rank,
                    )?;
                    encode_bf16_tiled(
                        frame,
                        bf16_range(&format!("{ctrl}.forget_weight"), h, cfg.gate_rank)?,
                        &rp.ctrl_mid,
                        0,
                        &rp.ctrl_forget,
                        0,
                        m,
                        h,
                        cfg.gate_rank,
                    )?;
                    frame.depth_attention_control_norm_rows(
                        DepthControlNormCall {
                            x: raw_src.range(0, m * h * 4)?,
                            msg: rp.ctrl_msg.range(0, m * h * 4)?,
                            gain: rp.ctrl_gain.range(0, m * h * 4)?,
                            forget: rp.ctrl_forget.range(0, m * h * 4)?,
                            gamma: f32_range(&attn_norm_key(i))?,
                            out: rp.norm_in[i].range(0, m * h * 4)?,
                            health,
                        },
                        h,
                        cfg.rms_norm_eps,
                        m,
                    )?;
                }
            } else {
                let n_norm = if local { 1 } else { 3 };
                for i in 0..n_norm {
                    frame.depth_attention_mix_states(
                        DepthMixStatesCall {
                            state: cur_stream.range(0, cur_bytes)?,
                            query: attn_query_range(i)?,
                            gamma: Some(f32_range(&attn_norm_key(i))?),
                            out: rp.norm_in[i].range(0, m * h * 4)?,
                            health,
                        },
                        DepthMixStatesShape {
                            first_block: 0,
                            blocks: *n_sealed,
                            width: h,
                            out_stride: h,
                            mix_eps: MIX_EPS,
                            norm_eps: cfg.rms_norm_eps,
                        },
                        cur_states,
                    )?;
                }
            }

            // 2. Multi-row BF16 attention projections (Q/K/V/rel/sink/gate/[k_taps, v_taps])
            let k_idx = if local && bank_info.is_none() { 0 } else { 1 };
            let v_idx = if local && bank_info.is_none() { 0 } else { 2 };
            encode_bf16_tiled(
                frame,
                bf16_range(&format!("{attn}.wq_du.weight"), q_ch, h)?,
                &rp.norm_in[0],
                0,
                &rp.q_buf,
                0,
                m,
                q_ch,
                h,
            )?;
            encode_bf16_tiled(
                frame,
                bf16_range(&format!("{attn}.wk_dv.weight"), kv_ch, h)?,
                &rp.norm_in[k_idx],
                0,
                &rp.raw_k_buf,
                0,
                m,
                kv_ch,
                h,
            )?;
            encode_bf16_tiled(
                frame,
                bf16_range(&format!("{attn}.wv_dv.weight"), kv_ch, h)?,
                &rp.norm_in[v_idx],
                0,
                &rp.raw_v_buf,
                0,
                m,
                kv_ch,
                h,
            )?;
            encode_bf16_tiled(
                frame,
                bf16_range(&format!("{attn}.wr_du.weight"), rel_len, h)?,
                &rp.norm_in[0],
                0,
                &rp.rel_buf,
                0,
                m,
                rel_len,
                h,
            )?;
            encode_bf16_tiled(
                frame,
                bf16_range(&format!("{attn}.attn_sink_proj.weight"), cfg.q_heads, h)?,
                &rp.norm_in[0],
                0,
                &rp.sinks_buf,
                0,
                m,
                cfg.q_heads,
                h,
            )?;
            encode_bf16_tiled(
                frame,
                bf16_range(&format!("{attn}.gate_attn.weight"), q_ch, h)?,
                &rp.norm_in[0],
                0,
                &rp.gates_buf,
                0,
                m,
                q_ch,
                h,
            )?;
            if !local {
                let taps_n = cfg.kv_heads * SCONV_TAPS;
                encode_bf16_tiled(
                    frame,
                    bf16_range(&format!("{attn}.k_sconv.weight_proj"), taps_n, h)?,
                    &rp.norm_in[k_idx],
                    0,
                    &rp.k_taps_buf,
                    0,
                    m,
                    taps_n,
                    h,
                )?;
                encode_bf16_tiled(
                    frame,
                    bf16_range(&format!("{attn}.v_sconv.weight_proj"), taps_n, h)?,
                    &rp.norm_in[v_idx],
                    0,
                    &rp.v_taps_buf,
                    0,
                    m,
                    taps_n,
                    h,
                )?;
            }

            // 3. Causal multi-row relative prep (1 dispatch for all m tokens)
            let vconv = &rd.visit_convs[slot];
            let ks_name = if local {
                format!("{attn}.k_sconv.weight")
            } else {
                format!("{attn}.k_sconv.static_w")
            };
            let vs_name = if local {
                format!("{attn}.v_sconv.weight")
            } else {
                format!("{attn}.v_sconv.static_w")
            };
            let prep_call = RelativePrepCall {
                q: rp.q_buf.range(0, m * q_ch * 4)?,
                relative: rp.rel_buf.range(0, m * rel_len * 4)?,
                raw_k: rp.raw_k_buf.range(0, m * kv_ch * 4)?,
                raw_v: rp.raw_v_buf.range(0, m * kv_ch * 4)?,
                k: rp.k_buf.range(0, m * kv_ch * 4)?,
                v: rp.v_buf.range(0, m * kv_ch * 4)?,
                sinks: rp.sinks_buf.range(0, m * cfg.q_heads * 4)?,
                gates: rp.gates_buf.range(0, m * q_ch * 4)?,
                query_scale: f32_range(&format!("{attn}.q_l2_clip.scale"))?,
                relative_scale: f32_range(&format!("{attn}.rel_l2_clip.scale"))?,
                key_taps: f32_range(&ks_name)?,
                value_taps: f32_range(&vs_name)?,
                key_history: vconv.k_hist.range(0, vconv.k_hist.bytes())?,
                value_history: vconv.v_hist.range(0, vconv.v_hist.bytes())?,
                status: rd.prep_status_buf.range(0, rd.prep_status_buf.bytes())?,
                position: (!local).then_some(first_pos_i32),
                shape: RelativePrepShape {
                    queries: cfg.q_heads,
                    kv: cfg.kv_heads,
                    dims: cfg.d_rel,
                },
                history: initial_hist,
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
                let taps_b = m * cfg.kv_heads * SCONV_TAPS * 4;
                Some((
                    rp.k_taps_buf.range(0, taps_b)?,
                    rp.v_taps_buf.range(0, taps_b)?,
                ))
            };
            frame.relative_prep_batch(
                prep_call,
                m,
                rp.pos_scales_buf.range(0, m * 4)?,
                dyn_taps,
            )?;

            // 4. Q-tiled causal relative attention + wo_ud + attn_sconv_batch + stream seal/add
            let ring = &rings[slot];
            let table_buf = tables
                .get(&format!("{attn}.rel_logits_proj.proj"))
                .expect("cached rel table");
            frame.relative_attention_batch(RelativeAttentionBatchCall {
                shape: ring.shape,
                n_tokens: m,
                first_pos: first_pos_i32,
                out: rp.attn_out_buf.range(0, m * q_ch * 4)?,
                k_cache: ring.k_cache.range(0, ring.k_cache.bytes())?,
                v_cache: ring.v_cache.range(0, ring.v_cache.bytes())?,
                status: attn_status_buf.range(0, 4)?,
                q: rp.q_buf.range(0, m * q_ch * 4)?,
                k: rp.k_buf.range(0, m * kv_ch * 4)?,
                v: rp.v_buf.range(0, m * kv_ch * 4)?,
                relative: rp.rel_buf.range(0, m * rel_len * 4)?,
                table: table_buf.range(0, table_buf.bytes())?,
                sinks: rp.sinks_buf.range(0, m * cfg.q_heads * 4)?,
                gates: rp.gates_buf.range(0, m * q_ch * 4)?,
            })?;
            encode_bf16_tiled(
                frame,
                bf16_range(&format!("{attn}.wo_ud.weight"), h, q_ch)?,
                &rp.attn_out_buf,
                0,
                &rp.wo_out_buf,
                0,
                m,
                h,
                q_ch,
            )?;
            let seal = p.is_multiple_of(cfg.n_layers_per_attn_res_block);
            let add_bytes = states_bytes(1);
            frame.short_conv_batch(ShortConvBatchCall {
                input: rp.wo_out_buf.range(0, m * h * 4)?,
                kernel: f32_range(&format!("{layer}.attn_sconv.weight"))?,
                history: vconv.attn_hist.range(0, vconv.attn_hist.bytes())?,
                out: rp.sconv_out_buf.range(0, m * h * 4)?,
                state: (!seal)
                    .then(|| cur_stream.range(0, add_bytes).map(|r| (r, stride)))
                    .transpose()?,
                health,
                width: h,
                taps: SCONV_TAPS,
                rows: m,
            })?;
            if seal {
                let seal_bytes = states_bytes(*n_sealed + 2);
                frame.depth_attention_seal_states(
                    DepthSealCall {
                        state: cur_stream.range(0, seal_bytes)?,
                        next: rp.sconv_out_buf.range(0, m * h * 4)?,
                        health,
                    },
                    DepthStreamShape {
                        blocks: *n_sealed,
                        width: h,
                        eps: MIX_EPS,
                    },
                    cur_states,
                )?;
                *n_sealed += 1;
            }

            // 5. MLP residual mix (+ optional cross-pass MLP controller) + mlp_norm -> rp.norm_in[0]
            let post_attn_bytes = states_bytes(*n_sealed + 1);
            let mq_key = format!("model.llm.attn_res.mlp_queries.{p}");
            let mn_key = format!("{layer}.mlp_norm.weight");
            if let Some((bank_blocks, bank_first_block)) = bank_info {
                frame.depth_attention_mix_states(
                    DepthMixStatesCall {
                        state: cur_stream.range(0, post_attn_bytes)?,
                        query: Some(f32_range(&mq_key)?),
                        gamma: None,
                        out: rp.raw_in[0].range(0, m * h * 4)?,
                        health,
                    },
                    DepthMixStatesShape {
                        first_block: 0,
                        blocks: *n_sealed,
                        width: h,
                        out_stride: h,
                        mix_eps: MIX_EPS,
                        norm_eps: cfg.rms_norm_eps,
                    },
                    cur_states,
                )?;
                let base_row = 2 * (p - cfg.core_start);
                let cq_key = format!("model.llm.middle_cycle_cross_pass_queries#{}", base_row + 1);
                let bank_bytes = states_bytes(bank_blocks + 1);
                frame.depth_attention_mix_states(
                    DepthMixStatesCall {
                        state: bank_stream.range(0, bank_bytes)?,
                        query: Some(f32_range(&cq_key)?),
                        gamma: None,
                        out: rp.ctrl_msg.range(0, m * h * 4)?,
                        health,
                    },
                    DepthMixStatesShape {
                        first_block: bank_first_block,
                        blocks: bank_blocks,
                        width: h,
                        out_stride: h,
                        mix_eps: MIX_EPS,
                        norm_eps: cfg.rms_norm_eps,
                    },
                    cur_states,
                )?;
                frame.depth_attention_norm_cat(
                    DepthNormCatCall {
                        src_a: rp.raw_in[0].range(0, m * h * 4)?,
                        src_b: rp.ctrl_msg.range(0, m * h * 4)?,
                        dst: rp.ctrl_gate.range(0, m * 2 * h * 4)?,
                        health,
                    },
                    h,
                    MIX_EPS,
                    m,
                )?;
                let ctrl = format!("{layer}.controllers.mlp");
                encode_bf16_tiled(
                    frame,
                    bf16_range(&format!("{ctrl}.down_weight"), cfg.gate_rank, 2 * h)?,
                    &rp.ctrl_gate,
                    0,
                    &rp.ctrl_mid,
                    0,
                    m,
                    cfg.gate_rank,
                    2 * h,
                )?;
                encode_bf16_tiled(
                    frame,
                    bf16_range(&format!("{ctrl}.gain_weight"), h, cfg.gate_rank)?,
                    &rp.ctrl_mid,
                    0,
                    &rp.ctrl_gain,
                    0,
                    m,
                    h,
                    cfg.gate_rank,
                )?;
                encode_bf16_tiled(
                    frame,
                    bf16_range(&format!("{ctrl}.forget_weight"), h, cfg.gate_rank)?,
                    &rp.ctrl_mid,
                    0,
                    &rp.ctrl_forget,
                    0,
                    m,
                    h,
                    cfg.gate_rank,
                )?;
                frame.depth_attention_control_norm_rows(
                    DepthControlNormCall {
                        x: rp.raw_in[0].range(0, m * h * 4)?,
                        msg: rp.ctrl_msg.range(0, m * h * 4)?,
                        gain: rp.ctrl_gain.range(0, m * h * 4)?,
                        forget: rp.ctrl_forget.range(0, m * h * 4)?,
                        gamma: f32_range(&mn_key)?,
                        out: rp.norm_in[0].range(0, m * h * 4)?,
                        health,
                    },
                    h,
                    cfg.rms_norm_eps,
                    m,
                )?;
            } else {
                frame.depth_attention_mix_states(
                    DepthMixStatesCall {
                        state: cur_stream.range(0, post_attn_bytes)?,
                        query: Some(f32_range(&mq_key)?),
                        gamma: Some(f32_range(&mn_key)?),
                        out: rp.norm_in[0].range(0, m * h * 4)?,
                        health,
                    },
                    DepthMixStatesShape {
                        first_block: 0,
                        blocks: *n_sealed,
                        width: h,
                        out_stride: h,
                        mix_eps: MIX_EPS,
                        norm_eps: cfg.rms_norm_eps,
                    },
                    cur_states,
                )?;
            }

            // 6. Router GEMM + GPU sigmoid top-k selection
            encode_bf16_tiled(
                frame,
                bf16_range(&format!("{layer}.mlp.gate.weight"), cfg.n_routed_experts, h)?,
                &rp.norm_in[0],
                0,
                &rp.router_logits_buf,
                0,
                m,
                cfg.n_routed_experts,
                h,
            )?;
            frame.router_sigmoid_select_rows(RouterSigmoidCall {
                shape: RouterShape {
                    m,
                    hidden: h,
                    n_expert: cfg.n_routed_experts,
                    top_k: cfg.top_k,
                },
                bias: Some(RouterSigmoidBias::HostRounded {
                    values: f32_range(&format!("{layer}.mlp.gate.bias"))?,
                    floor: ROUTE_NORMALIZATION_FLOOR,
                    scale: cfg.route_scale,
                }),
                logits: rp
                    .router_logits_buf
                    .range(0, m * cfg.n_routed_experts * 4)?,
                ids: rp.router_ids_buf.range(0, m * cfg.top_k * 4)?,
                weights: rp.router_weights_buf.range(0, m * cfg.top_k * 4)?,
                status: rd.router_status_buf.range(0, 4)?,
            })?;

            let w13_name = format!("{layer}.mlp.experts.w13_weight");
            let w2_name = format!("{layer}.mlp.experts.w2_weight");
            let w13 = moe_cache.get(&w13_name).expect("cached w13");
            let w2 = moe_cache.get(&w2_name).expect("cached w2");
            let (w13_codes, w13_codes_off) =
                rd.moe_range(&self.pages, w13.codes_abs, w13.code_bytes_total)?;
            let (w13_scales, w13_scales_off) =
                rd.moe_range(&self.pages, w13.scales_abs, w13.scale_bytes_total)?;
            let (w2_codes, w2_codes_off) =
                rd.moe_range(&self.pages, w2.codes_abs, w2.code_bytes_total)?;
            let (w2_scales, w2_scales_off) =
                rd.moe_range(&self.pages, w2.scales_abs, w2.scale_bytes_total)?;

            if m == 1 {
                // Single-token chunk: stay 100% GPU-resident with zero mid-visit sync!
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
                    n_used: cfg.top_k,
                    n_pairs: w2.cols,
                    hidden: h,
                    caps: cfg.mlp_caps,
                    ids: rp.router_ids_buf.range(0, cfg.top_k * 4)?,
                    weights: rp.router_weights_buf.range(0, cfg.top_k * 4)?,
                    w13_outer: f32_range(&format!("{w13_name}#outer"))?,
                    w2_outer: f32_range(&format!("{w2_name}#outer"))?,
                    x: rp.norm_in[0].range(0, h * 4)?,
                    mid: rp.moe_mid_buf.range(0, cfg.top_k * w2.cols * 4)?,
                    y_slots: rp.moe_yslots_buf.range(0, cfg.top_k * h * 4)?,
                    out: rp.moe_out_buf.range(0, h * 4)?,
                })?;
                frame.short_conv_batch(ShortConvBatchCall {
                    input: rp.moe_out_buf.range(0, h * 4)?,
                    kernel: f32_range(&format!("{layer}.mlp_sconv.weight"))?,
                    history: vconv.mlp_hist.range(0, vconv.mlp_hist.bytes())?,
                    out: rp.sconv_out_buf.range(0, h * 4)?,
                    state: Some((cur_stream.range(0, add_bytes)?, stride)),
                    health,
                    width: h,
                    taps: SCONV_TAPS,
                    rows: 1,
                })?;
                if let Some(t0) = t_enc {
                    pm.encode_us += t0.elapsed().as_micros() as u64;
                }
                return Ok(());
            }

            if let Some(t0) = t_enc {
                pm.encode_us += t0.elapsed().as_micros() as u64;
            }

            // 7. Single visit sync: drain [prev_moe + prev_finish + cur_ctrl .. cur_router],
            //    read compact router picks (~3 KiB), plan tiles via shared ExpertGroupPlan,
            //    upload tile metadata (~4 KiB), and open next frame for MoE + finish + next visit.
            let t_drain = prof.then(Instant::now);
            let mut old_frame = std::mem::replace(frame, self.ctx.frame());
            let gpu_ns = old_frame.drain()?;
            if let Some(t0) = t_drain {
                pm.drain_wall_us += t0.elapsed().as_micros() as u64;
            }
            pm.drain_gpu_us += gpu_ns / 1_000;
            pm.drains += 1;

            let t_plan = prof.then(Instant::now);
            let top_k = cfg.top_k;
            let n_pairs_total = m * top_k;
            let ids_bytes = n_pairs_total * 4;
            let ids_raw = rp.router_ids_buf.read(0, ids_bytes)?;
            let wts_raw = rp.router_weights_buf.read(0, ids_bytes)?;
            pm.host_bytes_rd += (ids_bytes * 2) as u64;

            let mut active = self.moe_active_scratch.borrow_mut();
            active.clear();
            let mut weights_f32 = [0.0f32; MAX_RESIDENT_PREFILL_M * 16];
            let n_experts = w13.n_experts;
            for pair in 0..n_pairs_total {
                let b_id = &ids_raw[pair * 4..pair * 4 + 4];
                let id = i32::from_le_bytes([b_id[0], b_id[1], b_id[2], b_id[3]]);
                let b_wt = &wts_raw[pair * 4..pair * 4 + 4];
                let wt = f32::from_le_bytes([b_wt[0], b_wt[1], b_wt[2], b_wt[3]]);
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

            let mut plan_scratch = self.moe_group_scratch.borrow_mut();
            let mut plan = self.moe_group_plan.borrow_mut();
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
            let total_pairs = plan.total_active;
            let n_groups = plan.tiles.len();
            grouped_moe_stats::record(total_pairs, plan.unique_experts, n_groups);

            let group_bytes = n_groups * std::mem::size_of::<FpQuantMoeGroup>();
            let groups_padded = group_bytes.next_multiple_of(64).max(64);
            let tok_bytes = (total_pairs * 4).max(4);
            let slot_bytes = n_pairs_total * std::mem::size_of::<FpQuantMoeTokenSlot>();
            {
                let mut st = self.scratch_bytes.borrow_mut();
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
                    let ts = if col == INACTIVE_COL {
                        FpQuantMoeTokenSlot {
                            pair_idx: FP_QUANT_MOE_INACTIVE_PAIR,
                            route_weight: 0.0,
                        }
                    } else {
                        FpQuantMoeTokenSlot {
                            pair_idx: col,
                            route_weight: weights_f32[pair],
                        }
                    };
                    ts.write_le_bytes(&mut st);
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

            // 8. Encode grouped MoE + causal MLP sconv + stream add into the new open frame
            //    (pipelined directly with the next visit's control/proj/attn/router stages!).
            let t_enc2 = prof.then(Instant::now);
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
                x: rp.norm_in[0].range(0, m * h * 4)?,
                groups: rp.moe_group_buf.range(0, groups_padded)?,
                tile_toks: rp.moe_group_buf.range(groups_padded, tok_bytes)?,
                token_slots: rp.moe_slot_buf.range(0, slot_bytes)?,
                mid: rp.moe_mid_buf.range(0, total_pairs.max(1) * w2.cols * 4)?,
                y_slots: rp.moe_yslots_buf.range(0, total_pairs.max(1) * h * 4)?,
                out: rp.moe_out_buf.range(0, m * h * 4)?,
            })?;
            frame.short_conv_batch(ShortConvBatchCall {
                input: rp.moe_out_buf.range(0, m * h * 4)?,
                kernel: f32_range(&format!("{layer}.mlp_sconv.weight"))?,
                history: vconv.mlp_hist.range(0, vconv.mlp_hist.bytes())?,
                out: rp.sconv_out_buf.range(0, m * h * 4)?,
                state: Some((cur_stream.range(0, add_bytes)?, stride)),
                health,
                width: h,
                taps: SCONV_TAPS,
                rows: m,
            })?;
            if let Some(t0) = t_enc2 {
                pm.encode_us += t0.elapsed().as_micros() as u64;
            }
            Ok(())
        };

        // Prelude visits
        for &visit in &cfg.visits[..cfg.core_start] {
            run_visit(&mut frame, visit, cur_is_a, &mut n_sealed, None, &mut pm)?;
        }
        // Snapshot prelude depth streams on GPU
        let prelude_blocks = n_sealed;
        let prelude_bytes = states_bytes(prelude_blocks + 1);
        {
            let t_enc = prof.then(Instant::now);
            let cur_stream = if cur_is_a { &rp.stream_a } else { &rp.stream_b };
            frame.copy_device(
                cur_stream.range(0, prelude_bytes)?,
                rp.prelude.range(0, prelude_bytes)?,
            )?;
            if let Some(t0) = t_enc {
                pm.encode_us += t0.elapsed().as_micros() as u64;
            }
        }
        // Looped core passes
        let mut bank_info: Option<(usize, usize)> = None;
        for pass in 0..cfg.num_passes {
            let start = cfg.core_start + pass * width;
            if pass > 0 {
                bank_info = Some((n_sealed, prelude_blocks + 1));
                cur_is_a = !cur_is_a;
                n_sealed = prelude_blocks;
                let t_enc = prof.then(Instant::now);
                let cur_stream = if cur_is_a { &rp.stream_a } else { &rp.stream_b };
                frame.copy_device(
                    rp.prelude.range(0, prelude_bytes)?,
                    cur_stream.range(0, prelude_bytes)?,
                )?;
                if let Some(t0) = t_enc {
                    pm.encode_us += t0.elapsed().as_micros() as u64;
                }
            }
            for &visit in &cfg.visits[start..start + width] {
                run_visit(
                    &mut frame,
                    visit,
                    cur_is_a,
                    &mut n_sealed,
                    bank_info,
                    &mut pm,
                )?;
            }
        }
        // Suffix visits
        for &visit in &cfg.visits[suffix..] {
            run_visit(&mut frame, visit, cur_is_a, &mut n_sealed, None, &mut pm)?;
        }

        // Final drain for the trailing MoE + MLP finish (or all 48 visits when m == 1).
        let t_drain = prof.then(Instant::now);
        let gpu_ns = frame.drain()?;
        if let Some(t0) = t_drain {
            pm.drain_wall_us += t0.elapsed().as_micros() as u64;
        }
        pm.drain_gpu_us += gpu_ns / 1_000;
        pm.drains += 1;

        // Verify sticky device status/health latches across all 48 visits.
        let attn_st_raw = attn_status_buf.read(0, 4)?;
        let attn_st = i32::from_le_bytes([
            attn_st_raw[0],
            attn_st_raw[1],
            attn_st_raw[2],
            attn_st_raw[3],
        ]);
        let r_st_raw = rd.router_status_buf.read(0, 4)?;
        let r_st = i32::from_le_bytes([r_st_raw[0], r_st_raw[1], r_st_raw[2], r_st_raw[3]]);
        let h_raw = rd.health_buf.read(0, 4)?;
        let health_val = f32::from_le_bytes([h_raw[0], h_raw[1], h_raw[2], h_raw[3]]);
        pm.host_bytes_rd += 12;
        if attn_st != 0 || r_st != 0 || !health_val.is_finite() {
            return Err(EngError::Backend {
                operation: "inkling_metal_resident_prefill",
                message: format!(
                    "non-finite or invalid resident prefill state (attn_status={attn_st:#x}, router_status={r_st:#x}, health={health_val})"
                ),
            });
        }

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
        const CHILD: &str = "family::step::inkling_metal_prefill::tests::resident_prefill_env_switch_follows_fail_safe_default_on_policy";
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
