//! Single-frame resident Metal decode pipeline for Inkling 2 Mini.
//!
//! Encodes all 48 visits (prelude, 3 core passes with cross-pass controllers, suffix),
//! `final_hidden`, `lm_head`, and `softcap_in_place` into ONE `MetalFrame` (1 GPU sync per
//! decoded token instead of 241), reusing the shared `kernels/metal/resident/*` primitives.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::EngError;
use crate::family::inkling2::{Attention, LayerVisit};
use crate::kernels::metal::{
    DenseDtype, DenseGemvCall, DenseGemvShape, DepthControlNormCall, DepthMixCall, DepthMixShape,
    DepthMixStatesCall, DepthMixStatesShape, DepthNormCall, DepthSealCall, DepthStates,
    DepthStreamShape, DeviceBuffer, DeviceRange, FpQuantMoeRoutedCall, Frame, MetalContext,
    RELATIVE_HEAD_DIM, RELATIVE_PREP_TAPS, RelativeAttentionCall, RelativeLogScale,
    RelativePrepCall, RelativePrepMath, RelativePrepShape, RouterShape, RouterSigmoidBias,
    RouterSigmoidCall, ShortConvCall, SoftcapCall,
};
use crate::weights::nemotron_shards::NemotronShardReader;

use super::inkling_metal::{MetalSafetensorsProjection, MoeStackMeta};
use super::inkling_metal_bounds::{
    checked_aligned_span, checked_bf16_byte_len, checked_file_slice,
};

const MAX_STREAM_BLOCKS: usize = 32;
pub(super) const MIX_EPS: f32 = 1e-6;
pub(super) const ROUTE_NORMALIZATION_FLOOR: f32 = 1.0 / 16384.0;
pub(super) const SCONV_TAPS: usize = RELATIVE_PREP_TAPS; // 4
pub(super) const SCONV_PAST: usize = SCONV_TAPS - 1; // 3

/// Per-visit exported `[k, v, attn, mlp]` GPU convolution history tails.
pub(crate) type ExportedVisitConvs = Vec<[Vec<Vec<f32>>; 4]>;

pub(crate) fn resident_decode_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::env_switch::rollback_default_on("FIFI_METAL_INKLING_RESIDENT_DECODE")
    })
}

/// Model geometry and math constants passed from `CpuForward` into the resident Metal decode step.
#[derive(Clone, Copy)]
pub(crate) struct InklingDecodeConfig<'a> {
    pub(crate) visits: &'a [LayerVisit],
    pub(crate) core_start: usize,
    pub(crate) core_end: usize,
    pub(crate) num_passes: usize,
    pub(crate) n_layers_per_attn_res_block: usize,
    pub(crate) hidden: usize,
    pub(crate) gate_rank: usize,
    pub(crate) q_heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) d_rel: usize,
    pub(crate) rel_extent: usize,
    pub(crate) n_routed_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) vocab: usize,
    pub(crate) rms_norm_eps: f32,
    pub(crate) qk_l2_clip: f32,
    pub(crate) rel_l2_clip: f32,
    pub(crate) log_floor: u32,
    pub(crate) log_alpha: f32,
    pub(crate) mlp_caps: [f32; 2],
    pub(crate) route_scale: f32,
    pub(crate) final_logit_softcap: f32,
}

/// Host 4-convolution history tails for one visit slot (`k`, `v`, `attn`, `mlp`), newest row first.
pub(crate) struct VisitConvTails<'a> {
    pub(crate) k: &'a [Vec<f32>],
    pub(crate) v: &'a [Vec<f32>],
    pub(crate) attn: &'a [Vec<f32>],
    pub(crate) mlp: &'a [Vec<f32>],
}

/// Per-visit persistent Metal convolution history buffers (`taps - 1 = 3` rows each).
pub(super) struct VisitConvBufs {
    pub(super) k_hist: DeviceBuffer,
    pub(super) v_hist: DeviceBuffer,
    pub(super) attn_hist: DeviceBuffer,
    pub(super) mlp_hist: DeviceBuffer,
}

/// Persistent GPU scratch, cached 1D weights, and per-visit conv histories for single-frame decode.
pub(super) struct InklingResidentDecode {
    n_visits: usize,
    hidden: usize,
    kv_ch: usize,
    pub(super) n_pairs: usize,
    pub(super) weights_cached: bool,
    pub(super) conv_synced: bool,
    pub(super) visit_convs: Vec<VisitConvBufs>,
    /// Cached 1D F32 weights / sliced rows / expert outer scales on GPU (~8 MiB total).
    pub(super) f32_vecs: HashMap<String, DeviceBuffer>,
    /// Full aligned GPU copies for 3D MoE code/scale stacks cut by the final partial page (e.g.
    /// layer 9 `w2_weight`), so all 128 experts run device-routed without host fallback.
    pub(super) moe_copies: HashMap<(usize, usize), DeviceBuffer>,
    // Depth streams: [current | sealed[0..MAX_STREAM_BLOCKS]]
    stream_a: DeviceBuffer,
    stream_b: DeviceBuffer,
    prelude: DeviceBuffer,
    // Per-role scratch (distinct buffers so no two kernel inputs/outputs ever alias).
    raw_in: [DeviceBuffer; 3],
    norm_in: [DeviceBuffer; 3],
    ctrl_msg: [DeviceBuffer; 3],
    ctrl_gate: [DeviceBuffer; 3],
    ctrl_mid: [DeviceBuffer; 3],
    ctrl_gain: [DeviceBuffer; 3],
    ctrl_forget: [DeviceBuffer; 3],
    // Attention projections & prep buffers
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
    attn_out_buf: DeviceBuffer,
    wo_out_buf: DeviceBuffer,
    sconv_out_buf: DeviceBuffer,
    // Router & MoE buffers
    router_logits_buf: DeviceBuffer,
    router_ids_buf: DeviceBuffer,
    router_weights_buf: DeviceBuffer,
    moe_mid_buf: DeviceBuffer,
    moe_yslots_buf: DeviceBuffer,
    moe_out_buf: DeviceBuffer,
    // Head & status words
    logits_buf: DeviceBuffer,
    pub(super) health_buf: DeviceBuffer,
    pub(super) prep_status_buf: DeviceBuffer,
    pub(super) router_status_buf: DeviceBuffer,
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_conv_history(rows: &[Vec<f32>], width: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; SCONV_PAST * width * 4];
    for (r, row) in rows.iter().take(SCONV_PAST).enumerate() {
        let base = r * width * 4;
        for (i, &v) in row.iter().take(width).enumerate() {
            bytes[base + i * 4..base + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    bytes
}

impl InklingResidentDecode {
    fn new(
        ctx: &MetalContext,
        cfg: &InklingDecodeConfig<'_>,
        n_pairs: usize,
    ) -> Result<Self, EngError> {
        let h = cfg.hidden;
        let q_ch = cfg.q_heads * RELATIVE_HEAD_DIM;
        let kv_ch = cfg.kv_heads * RELATIVE_HEAD_DIM;
        let rel_len = cfg.q_heads * cfg.d_rel;
        let stream_bytes = (MAX_STREAM_BLOCKS + 1) * h * 4;
        let alloc_zero = |bytes: usize| -> Result<DeviceBuffer, EngError> {
            let zeros = vec![0u8; bytes];
            ctx.upload(&zeros)
        };
        let mut visit_convs = Vec::with_capacity(cfg.visits.len());
        for _ in 0..cfg.visits.len() {
            visit_convs.push(VisitConvBufs {
                k_hist: alloc_zero(SCONV_PAST * kv_ch * 4)?,
                v_hist: alloc_zero(SCONV_PAST * kv_ch * 4)?,
                attn_hist: alloc_zero(SCONV_PAST * h * 4)?,
                mlp_hist: alloc_zero(SCONV_PAST * h * 4)?,
            });
        }
        let prep_status_words = 1 + 2 * (cfg.q_heads + cfg.kv_heads);
        Ok(Self {
            n_visits: cfg.visits.len(),
            hidden: h,
            kv_ch,
            n_pairs,
            weights_cached: false,
            conv_synced: false,
            visit_convs,
            f32_vecs: HashMap::new(),
            moe_copies: HashMap::new(),
            stream_a: ctx.allocate(stream_bytes)?,
            stream_b: ctx.allocate(stream_bytes)?,
            prelude: ctx.allocate(stream_bytes)?,
            raw_in: [
                ctx.allocate(h * 4)?,
                ctx.allocate(h * 4)?,
                ctx.allocate(h * 4)?,
            ],
            norm_in: [
                ctx.allocate(h * 4)?,
                ctx.allocate(h * 4)?,
                ctx.allocate(h * 4)?,
            ],
            ctrl_msg: [
                ctx.allocate(h * 4)?,
                ctx.allocate(h * 4)?,
                ctx.allocate(h * 4)?,
            ],
            ctrl_gate: [
                ctx.allocate(2 * h * 4)?,
                ctx.allocate(2 * h * 4)?,
                ctx.allocate(2 * h * 4)?,
            ],
            ctrl_mid: [
                ctx.allocate(cfg.gate_rank * 4)?,
                ctx.allocate(cfg.gate_rank * 4)?,
                ctx.allocate(cfg.gate_rank * 4)?,
            ],
            ctrl_gain: [
                ctx.allocate(h * 4)?,
                ctx.allocate(h * 4)?,
                ctx.allocate(h * 4)?,
            ],
            ctrl_forget: [
                ctx.allocate(h * 4)?,
                ctx.allocate(h * 4)?,
                ctx.allocate(h * 4)?,
            ],
            q_buf: ctx.allocate(q_ch * 4)?,
            raw_k_buf: ctx.allocate(kv_ch * 4)?,
            raw_v_buf: ctx.allocate(kv_ch * 4)?,
            k_buf: ctx.allocate(kv_ch * 4)?,
            v_buf: ctx.allocate(kv_ch * 4)?,
            rel_buf: ctx.allocate(rel_len * 4)?,
            sinks_buf: ctx.allocate(cfg.q_heads * 4)?,
            gates_buf: ctx.allocate(q_ch * 4)?,
            k_taps_buf: ctx.allocate(cfg.kv_heads * SCONV_TAPS * 4)?,
            v_taps_buf: ctx.allocate(cfg.kv_heads * SCONV_TAPS * 4)?,
            attn_out_buf: ctx.allocate(q_ch * 4)?,
            wo_out_buf: ctx.allocate(h * 4)?,
            sconv_out_buf: ctx.allocate(h * 4)?,
            router_logits_buf: ctx.allocate(cfg.n_routed_experts * 4)?,
            router_ids_buf: ctx.allocate(cfg.top_k * 4)?,
            router_weights_buf: ctx.allocate(cfg.top_k * 4)?,
            moe_mid_buf: ctx.allocate(cfg.top_k * n_pairs * 4)?,
            moe_yslots_buf: ctx.allocate(cfg.top_k * h * 4)?,
            moe_out_buf: ctx.allocate(h * 4)?,
            logits_buf: ctx.allocate(cfg.vocab * 4)?,
            health_buf: ctx.upload(&0.0f32.to_le_bytes())?,
            prep_status_buf: alloc_zero(prep_status_words * 4)?,
            router_status_buf: ctx.upload(&0i32.to_le_bytes())?,
        })
    }

    fn ensure_vec(
        &mut self,
        ctx: &MetalContext,
        key: &str,
        load: impl FnOnce() -> Result<Vec<f32>, EngError>,
    ) -> Result<(), EngError> {
        if self.f32_vecs.contains_key(key) {
            return Ok(());
        }
        let vals = load()?;
        let buf = ctx.upload(&f32_to_le_bytes(&vals))?;
        self.f32_vecs.insert(key.to_owned(), buf);
        Ok(())
    }

    fn ensure_moe_stack_resident(
        &mut self,
        ctx: &MetalContext,
        pages: &DeviceBuffer,
        file_bytes: &[u8],
        meta: &MoeStackMeta,
    ) -> Result<(), EngError> {
        for (abs, len) in [
            (meta.codes_abs, meta.code_bytes_total),
            (meta.scales_abs, meta.scale_bytes_total),
        ] {
            let (base, _, span) = checked_aligned_span(abs, len, "MoE stack resident span")?;
            if base + span <= pages.bytes() {
                continue;
            }
            let key = (abs, len);
            if let std::collections::hash_map::Entry::Vacant(entry) = self.moe_copies.entry(key) {
                let mut copy = checked_file_slice(file_bytes, abs, len, "MoE stack")?.to_vec();
                copy.resize(copy.len().next_multiple_of(4), 0);
                let buf = ctx.upload(&copy)?;
                entry.insert(buf);
            }
        }
        Ok(())
    }

    pub(super) fn moe_range<'a>(
        &'a self,
        pages: &'a DeviceBuffer,
        abs: usize,
        len: usize,
    ) -> Result<(DeviceRange<'a>, usize), EngError> {
        let (base, off, span) = checked_aligned_span(abs, len, "MoE stack range")?;
        if base + span <= pages.bytes() {
            Ok((pages.range(base, span)?, off))
        } else {
            let buf = self
                .moe_copies
                .get(&(abs, len))
                .ok_or_else(|| EngError::BadRequest("missing cached MoE stack copy".to_owned()))?;
            Ok((buf.range(0, buf.bytes())?, 0))
        }
    }

    fn sync_convs_from_host(&mut self, tails: &[VisitConvTails<'_>]) -> Result<(), EngError> {
        if tails.len() != self.n_visits {
            return Err(EngError::BadRequest(
                "visit conv tail count mismatches resident decode".to_owned(),
            ));
        }
        for (bufs, t) in self.visit_convs.iter().zip(tails) {
            bufs.k_hist.write(0, &pack_conv_history(t.k, self.kv_ch))?;
            bufs.v_hist.write(0, &pack_conv_history(t.v, self.kv_ch))?;
            bufs.attn_hist
                .write(0, &pack_conv_history(t.attn, self.hidden))?;
            bufs.mlp_hist
                .write(0, &pack_conv_history(t.mlp, self.hidden))?;
        }
        self.conv_synced = true;
        Ok(())
    }
}

impl MetalSafetensorsProjection {
    /// Marks GPU convolution histories unsynced (called on sequence reset or after host prefill).
    pub(crate) fn invalidate_resident_decode_convs(&self) {
        if let Some(rd) = self.resident_decode.borrow_mut().as_mut() {
            rd.conv_synced = false;
        }
    }

    /// Returns whether GPU convolution histories are currently ahead of host `VisitState::conv`.
    pub(crate) fn resident_decode_convs_active(&self) -> bool {
        self.resident_decode
            .borrow()
            .as_ref()
            .is_some_and(|rd| rd.conv_synced)
    }

    /// Reads the `pos.min(3)` newest rows of all 4 GPU convolution histories back to host format
    /// (only needed if a host-side conv path runs after resident decode, e.g. mid-session prefill).
    pub(crate) fn export_resident_decode_convs(
        &self,
        pos: usize,
    ) -> Result<Option<ExportedVisitConvs>, EngError> {
        let borrow = self.resident_decode.borrow();
        let Some(rd) = borrow.as_ref().filter(|r| r.conv_synced) else {
            return Ok(None);
        };
        let keep = pos.min(SCONV_PAST);
        let read_rows = |buf: &DeviceBuffer, width: usize| -> Result<Vec<Vec<f32>>, EngError> {
            if keep == 0 {
                return Ok(Vec::new());
            }
            let raw = buf.read(0, keep * width * 4)?;
            let floats: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            Ok(floats.chunks_exact(width).map(|c| c.to_vec()).collect())
        };
        let mut out = Vec::with_capacity(rd.n_visits);
        for bufs in &rd.visit_convs {
            out.push([
                read_rows(&bufs.k_hist, rd.kv_ch)?,
                read_rows(&bufs.v_hist, rd.kv_ch)?,
                read_rows(&bufs.attn_hist, rd.hidden)?,
                read_rows(&bufs.mlp_hist, rd.hidden)?,
            ]);
        }
        Ok(Some(out))
    }

    /// Initializes shared GPU weight/conv caches (`resident_decode`) and syncs conv histories if
    /// needed. Returns `Ok(Some(n_pairs))` once all BF16 weights, 1D F32 weights, rel tables, and
    /// MoE stacks are resident on GPU, or `Ok(None)` if a required BF16 weight is unavailable.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ensure_resident_ready(
        &self,
        metadata: &NemotronShardReader,
        file_bytes: &[u8],
        cfg: &InklingDecodeConfig<'_>,
        conv_tails: &[VisitConvTails<'_>],
        output_head_name: Option<&str>,
        mut load_vec: impl FnMut(&str, usize) -> Result<Vec<f32>, EngError>,
        mut load_row: impl FnMut(&str, usize, usize) -> Result<Vec<f32>, EngError>,
    ) -> Result<Option<usize>, EngError> {
        let h = cfg.hidden;
        let q_ch = cfg.q_heads * RELATIVE_HEAD_DIM;
        let kv_ch = cfg.kv_heads * RELATIVE_HEAD_DIM;
        let rel_len = cfg.q_heads * cfg.d_rel;

        if self.resident_decode.borrow().is_none() {
            let w2_0 = self.cached_moe_stack(
                metadata,
                file_bytes,
                "model.llm.layers.0.mlp.experts.w2_weight",
            )?;
            let rd = InklingResidentDecode::new(&self.ctx, cfg, w2_0.cols)?;
            *self.resident_decode.borrow_mut() = Some(rd);
        }

        let mut visit_bf16_ready = true;
        let n_pairs;
        {
            let mut rd_opt = self.resident_decode.borrow_mut();
            let rd = rd_opt.as_mut().expect("resident decode initialized");
            n_pairs = rd.n_pairs;
            if !rd.conv_synced {
                rd.sync_convs_from_host(conv_tails)?;
            }

            let ensure_bf16 = |name: &str, rows: usize, cols: usize| -> Result<bool, EngError> {
                let Some(abs) = self.cached_bf16_start(metadata, name, rows, cols)? else {
                    return Ok(false);
                };
                let weight_bytes = checked_bf16_byte_len(rows, cols, "resident BF16 weight")?;
                self.ensure_bf16_copy(file_bytes, abs, weight_bytes)?;
                Ok(true)
            };

            if let Some(head_name) = output_head_name
                && !ensure_bf16(head_name, cfg.vocab, h)?
            {
                visit_bf16_ready = false;
            }
            if rd.weights_cached {
                return Ok(visit_bf16_ready.then_some(n_pairs));
            }

            // Final query + final norm
            rd.ensure_vec(&self.ctx, "model.llm.attn_res.output_query", || {
                load_vec("model.llm.attn_res.output_query", h)
            })?;
            rd.ensure_vec(&self.ctx, "model.llm.norm.weight", || {
                load_vec("model.llm.norm.weight", h)
            })?;

            // Visit-level & physical-layer weights
            let roles = [("attn", 0usize), ("k", 1usize), ("v", 2usize)];
            let attn_norm_names = ["q_input_norm", "k_input_norm", "v_input_norm"];
            let mut seen_phys = [false; 64];
            for &visit in cfg.visits {
                let p = visit.weight_layer;
                if seen_phys.get(p).copied().unwrap_or(false) {
                    continue;
                }
                if p < seen_phys.len() {
                    seen_phys[p] = true;
                }
                let layer = format!("model.llm.layers.{p}");
                let local = visit.attention == Attention::Local;
                let attn = format!("{layer}.attn");

                // Attn depth-res queries (for physical > 0)
                if let Some(qidx) = p.checked_sub(1) {
                    let qname = format!("model.llm.attn_res.attn_queries.{qidx}");
                    let n_rows = if local { 1 } else { 3 };
                    for r in 0..n_rows {
                        let key = format!("{qname}#{r}");
                        rd.ensure_vec(&self.ctx, &key, || load_row(&qname, r, h))?;
                    }
                }
                // Attention input norms
                if local {
                    let nn = format!("{layer}.attn_norm.weight");
                    rd.ensure_vec(&self.ctx, &nn, || load_vec(&nn, h))?;
                } else {
                    for an in attn_norm_names {
                        let nn = format!("{layer}.{an}.weight");
                        rd.ensure_vec(&self.ctx, &nn, || load_vec(&nn, h))?;
                    }
                }
                // Cross-pass controllers (core layers)
                if p >= cfg.core_start && p < cfg.core_end {
                    let base_row = 2 * (p - cfg.core_start);
                    for (kind, off, tag) in [
                        ("cross_pass_queries", 0usize, "attn"),
                        ("cross_pass_kv_queries", 0usize, "k"),
                        ("cross_pass_kv_queries", 1usize, "v"),
                        ("cross_pass_queries", 1usize, "mlp"),
                    ] {
                        let qname = format!("model.llm.middle_cycle_{kind}");
                        let key = format!("{qname}#{}", base_row + off);
                        rd.ensure_vec(&self.ctx, &key, || load_row(&qname, base_row + off, h))?;
                        let ctrl = format!("{layer}.controllers.{tag}");
                        for (part, r, c) in [
                            ("down", cfg.gate_rank, 2 * h),
                            ("gain", h, cfg.gate_rank),
                            ("forget", h, cfg.gate_rank),
                        ] {
                            if !ensure_bf16(&format!("{ctrl}.{part}_weight"), r, c)? {
                                visit_bf16_ready = false;
                            }
                        }
                    }
                }
                // Attention projections
                let mut proj_reqs: Vec<(String, usize, usize)> = vec![
                    (format!("{attn}.wq_du.weight"), q_ch, h),
                    (format!("{attn}.wk_dv.weight"), kv_ch, h),
                    (format!("{attn}.wv_dv.weight"), kv_ch, h),
                    (format!("{attn}.wr_du.weight"), rel_len, h),
                    (format!("{attn}.attn_sink_proj.weight"), cfg.q_heads, h),
                    (format!("{attn}.gate_attn.weight"), q_ch, h),
                    (format!("{attn}.wo_ud.weight"), h, q_ch),
                ];
                if !local {
                    proj_reqs.push((
                        format!("{attn}.k_sconv.weight_proj"),
                        cfg.kv_heads * SCONV_TAPS,
                        h,
                    ));
                    proj_reqs.push((
                        format!("{attn}.v_sconv.weight_proj"),
                        cfg.kv_heads * SCONV_TAPS,
                        h,
                    ));
                }
                for (nm, r, c) in proj_reqs {
                    if !ensure_bf16(&nm, r, c)? {
                        visit_bf16_ready = false;
                    }
                }
                // Relative prep scales & sconv kernels & rel table
                let qs = format!("{attn}.q_l2_clip.scale");
                rd.ensure_vec(&self.ctx, &qs, || load_vec(&qs, q_ch))?;
                let rs = format!("{attn}.rel_l2_clip.scale");
                rd.ensure_vec(&self.ctx, &rs, || load_vec(&rs, rel_len))?;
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
                rd.ensure_vec(&self.ctx, &ks_name, || {
                    load_vec(&ks_name, SCONV_TAPS * kv_ch)
                })?;
                rd.ensure_vec(&self.ctx, &vs_name, || {
                    load_vec(&vs_name, SCONV_TAPS * kv_ch)
                })?;
                let table_name = format!("{attn}.rel_logits_proj.proj");
                if !self.rel_tables.borrow().contains_key(&table_name) {
                    let tbl = load_vec(&table_name, cfg.d_rel * cfg.rel_extent)?;
                    self.ensure_rel_table(&table_name, &tbl)?;
                }
                // Output & MLP sconv kernels + MLP depth query + MLP norm + router + MoE
                let asconv = format!("{layer}.attn_sconv.weight");
                rd.ensure_vec(&self.ctx, &asconv, || load_vec(&asconv, SCONV_TAPS * h))?;
                let msconv = format!("{layer}.mlp_sconv.weight");
                rd.ensure_vec(&self.ctx, &msconv, || load_vec(&msconv, SCONV_TAPS * h))?;
                let mq = format!("model.llm.attn_res.mlp_queries.{p}");
                rd.ensure_vec(&self.ctx, &mq, || load_vec(&mq, h))?;
                let mn = format!("{layer}.mlp_norm.weight");
                rd.ensure_vec(&self.ctx, &mn, || load_vec(&mn, h))?;
                let r_gate = format!("{layer}.mlp.gate.weight");
                if !ensure_bf16(&r_gate, cfg.n_routed_experts, h)? {
                    visit_bf16_ready = false;
                }
                let r_bias = format!("{layer}.mlp.gate.bias");
                rd.ensure_vec(&self.ctx, &r_bias, || {
                    load_vec(&r_bias, cfg.n_routed_experts)
                })?;
                let w13_name = format!("{layer}.mlp.experts.w13_weight");
                let w2_name = format!("{layer}.mlp.experts.w2_weight");
                let w13 = self.cached_moe_stack(metadata, file_bytes, &w13_name)?;
                let w2 = self.cached_moe_stack(metadata, file_bytes, &w2_name)?;
                rd.ensure_moe_stack_resident(&self.ctx, &self.pages, file_bytes, &w13)?;
                rd.ensure_moe_stack_resident(&self.ctx, &self.pages, file_bytes, &w2)?;
                let w13_ok = format!("{w13_name}#outer");
                rd.ensure_vec(&self.ctx, &w13_ok, || Ok(w13.outer_scales.clone()))?;
                let w2_ok = format!("{w2_name}#outer");
                rd.ensure_vec(&self.ctx, &w2_ok, || Ok(w2.outer_scales.clone()))?;
                let _ = roles;
            }
            if visit_bf16_ready {
                rd.weights_cached = true;
            }
        }
        Ok(visit_bf16_ready.then_some(n_pairs))
    }

    /// Runs ONE full single-token Inkling 2 Mini decode step (`embed_row` -> all 48 visits ->
    /// `final_hidden` -> `lm_head` -> `softcap`) in ONE single `MetalFrame` (1 GPU sync/token).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_token_resident(
        &self,
        metadata: &NemotronShardReader,
        file_bytes: &[u8],
        cfg: &InklingDecodeConfig<'_>,
        pos: usize,
        embed_row: &[f32],
        conv_tails: &[VisitConvTails<'_>],
        output_head_name: &str,
        load_vec: impl FnMut(&str, usize) -> Result<Vec<f32>, EngError>,
        load_row: impl FnMut(&str, usize, usize) -> Result<Vec<f32>, EngError>,
    ) -> Result<Option<Vec<f32>>, EngError> {
        if !resident_decode_enabled() || !self.has_relative_rings() {
            return Ok(None);
        }
        let h = cfg.hidden;
        let q_ch = cfg.q_heads * RELATIVE_HEAD_DIM;
        let kv_ch = cfg.kv_heads * RELATIVE_HEAD_DIM;
        let rel_len = cfg.q_heads * cfg.d_rel;
        if embed_row.len() != h {
            return Err(EngError::BadRequest(
                "embed row length mismatches hidden width".to_owned(),
            ));
        }

        // Phase 1: Ensure every BF16 weight offset, 1D F32 weight buffer, rel table, and MoE stack
        // is cached on GPU before opening the single MetalFrame.
        if self
            .ensure_resident_ready(
                metadata,
                file_bytes,
                cfg,
                conv_tails,
                Some(output_head_name),
                load_vec,
                load_row,
            )?
            .is_none()
        {
            return Ok(None);
        }

        // Phase 2: Upload embed row (9 KB), position word (4 B), and reset status words.
        let rd_borrow = self.resident_decode.borrow();
        let rd = rd_borrow.as_ref().expect("resident decode ready");
        rd.stream_a.write(0, &f32_to_le_bytes(embed_row))?;
        let pos_i32 = i32::try_from(pos)
            .map_err(|_| EngError::BadRequest("position overflows i32".to_owned()))?;
        self.attn_pos_buf
            .borrow()
            .write(0, &pos_i32.to_le_bytes())?;
        self.attn_status_buf
            .borrow()
            .write(0, &0i32.to_le_bytes())?;
        rd.health_buf.write(0, &0.0f32.to_le_bytes())?;
        rd.router_status_buf.write(0, &0i32.to_le_bytes())?;

        // Phase 3: Encode ALL 48 visits + final_hidden + lm_head + softcap into ONE MetalFrame!
        let rings = self.rel_rings.borrow();
        let tables = self.rel_tables.borrow();
        let copies = self.copies.borrow();
        let bf16_cache = self.bf16_cache.borrow();
        let moe_cache = self.moe_cache.borrow();
        let pos_buf = self.attn_pos_buf.borrow();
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

        let mut frame = self.ctx.frame();
        let mut cur_is_a = true;
        let mut n_sealed = 0usize;

        let width = cfg.core_end - cfg.core_start;
        let suffix = cfg.core_start + cfg.num_passes * width;

        let encode_visit = |frame: &mut Frame,
                            visit: LayerVisit,
                            cur_is_a: bool,
                            n_sealed: &mut usize,
                            bank_info: Option<(usize, usize)>|
         -> Result<(), EngError> {
            let cur_stream = if cur_is_a { &rd.stream_a } else { &rd.stream_b };
            let bank_stream = if cur_is_a { &rd.stream_b } else { &rd.stream_a };
            let p = visit.weight_layer;
            let slot = visit.state_slot;
            let local = visit.attention == Attention::Local;
            let layer = format!("model.llm.layers.{p}");
            let attn = format!("{layer}.attn");
            let health = rd.health_buf.range(0, 4)?;
            let cur_state_bytes = (*n_sealed + 1) * h * 4;

            // 1. Attention inputs (+ optional cross-pass controllers) -> rd.norm_in[0..3]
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
                            state: cur_stream.range(0, cur_state_bytes)?,
                            query: attn_query_range(i)?,
                            gamma: None,
                            out: rd.raw_in[i].range(0, h * 4)?,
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
                        DepthStates::one(*n_sealed + 1),
                    )?;
                }
                let base_row = 2 * (p - cfg.core_start);
                let ctrl_specs = [
                    ("attn", "cross_pass_queries", 0usize),
                    ("k", "cross_pass_kv_queries", 0usize),
                    ("v", "cross_pass_kv_queries", 1usize),
                ];
                let bank_bytes = (bank_blocks + 1) * h * 4;
                for (i, (tag, qkind, qoff)) in ctrl_specs.into_iter().enumerate() {
                    let raw_src = if local { &rd.raw_in[0] } else { &rd.raw_in[i] };
                    let cq_key = format!("model.llm.middle_cycle_{qkind}#{}", base_row + qoff);
                    frame.depth_attention_mix(
                        DepthMixCall {
                            state: bank_stream.range(0, bank_bytes)?,
                            query: f32_range(&cq_key)?,
                            out: rd.ctrl_msg[i].range(0, h * 4)?,
                            health,
                        },
                        DepthMixShape {
                            first_block: bank_first_block,
                            blocks: bank_blocks,
                            width: h,
                            eps: MIX_EPS,
                        },
                    )?;
                    frame.depth_attention_norm_rows(
                        &[
                            DepthNormCall {
                                src: raw_src.range(0, h * 4)?,
                                dst: rd.ctrl_gate[i].range(0, h * 4)?,
                                health,
                            },
                            DepthNormCall {
                                src: rd.ctrl_msg[i].range(0, h * 4)?,
                                dst: rd.ctrl_gate[i].range(h * 4, h * 4)?,
                                health,
                            },
                        ],
                        (h, MIX_EPS),
                    )?;
                    let ctrl = format!("{layer}.controllers.{tag}");
                    frame.dense_gemv(DenseGemvCall {
                        shape: DenseGemvShape::packed(1, cfg.gate_rank, 2 * h),
                        dtype: DenseDtype::Bf16,
                        w: bf16_range(&format!("{ctrl}.down_weight"), cfg.gate_rank, 2 * h)?,
                        x: rd.ctrl_gate[i].range(0, 2 * h * 4)?,
                        y: rd.ctrl_mid[i].range(0, cfg.gate_rank * 4)?,
                    })?;
                    frame.dense_gemv(DenseGemvCall {
                        shape: DenseGemvShape::packed(1, h, cfg.gate_rank),
                        dtype: DenseDtype::Bf16,
                        w: bf16_range(&format!("{ctrl}.gain_weight"), h, cfg.gate_rank)?,
                        x: rd.ctrl_mid[i].range(0, cfg.gate_rank * 4)?,
                        y: rd.ctrl_gain[i].range(0, h * 4)?,
                    })?;
                    frame.dense_gemv(DenseGemvCall {
                        shape: DenseGemvShape::packed(1, h, cfg.gate_rank),
                        dtype: DenseDtype::Bf16,
                        w: bf16_range(&format!("{ctrl}.forget_weight"), h, cfg.gate_rank)?,
                        x: rd.ctrl_mid[i].range(0, cfg.gate_rank * 4)?,
                        y: rd.ctrl_forget[i].range(0, h * 4)?,
                    })?;
                    frame.depth_attention_control_norm(
                        DepthControlNormCall {
                            x: raw_src.range(0, h * 4)?,
                            msg: rd.ctrl_msg[i].range(0, h * 4)?,
                            gain: rd.ctrl_gain[i].range(0, h * 4)?,
                            forget: rd.ctrl_forget[i].range(0, h * 4)?,
                            gamma: f32_range(&attn_norm_key(i))?,
                            out: rd.norm_in[i].range(0, h * 4)?,
                            health,
                        },
                        h,
                        cfg.rms_norm_eps,
                    )?;
                }
            } else {
                let n_norm = if local { 1 } else { 3 };
                for i in 0..n_norm {
                    frame.depth_attention_mix_states(
                        DepthMixStatesCall {
                            state: cur_stream.range(0, cur_state_bytes)?,
                            query: attn_query_range(i)?,
                            gamma: Some(f32_range(&attn_norm_key(i))?),
                            out: rd.norm_in[i].range(0, h * 4)?,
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
                        DepthStates::one(*n_sealed + 1),
                    )?;
                }
            }

            // 2. Attention Q/K/V/rel/sink/gate/(sconv_taps) projections
            let k_idx = if local && bank_info.is_none() { 0 } else { 1 };
            let v_idx = if local && bank_info.is_none() { 0 } else { 2 };
            frame.dense_gemv(DenseGemvCall {
                shape: DenseGemvShape::packed(1, q_ch, h),
                dtype: DenseDtype::Bf16,
                w: bf16_range(&format!("{attn}.wq_du.weight"), q_ch, h)?,
                x: rd.norm_in[0].range(0, h * 4)?,
                y: rd.q_buf.range(0, q_ch * 4)?,
            })?;
            frame.dense_gemv(DenseGemvCall {
                shape: DenseGemvShape::packed(1, kv_ch, h),
                dtype: DenseDtype::Bf16,
                w: bf16_range(&format!("{attn}.wk_dv.weight"), kv_ch, h)?,
                x: rd.norm_in[k_idx].range(0, h * 4)?,
                y: rd.raw_k_buf.range(0, kv_ch * 4)?,
            })?;
            frame.dense_gemv(DenseGemvCall {
                shape: DenseGemvShape::packed(1, kv_ch, h),
                dtype: DenseDtype::Bf16,
                w: bf16_range(&format!("{attn}.wv_dv.weight"), kv_ch, h)?,
                x: rd.norm_in[v_idx].range(0, h * 4)?,
                y: rd.raw_v_buf.range(0, kv_ch * 4)?,
            })?;
            frame.dense_gemv(DenseGemvCall {
                shape: DenseGemvShape::packed(1, rel_len, h),
                dtype: DenseDtype::Bf16,
                w: bf16_range(&format!("{attn}.wr_du.weight"), rel_len, h)?,
                x: rd.norm_in[0].range(0, h * 4)?,
                y: rd.rel_buf.range(0, rel_len * 4)?,
            })?;
            frame.dense_gemv(DenseGemvCall {
                shape: DenseGemvShape::packed(1, cfg.q_heads, h),
                dtype: DenseDtype::Bf16,
                w: bf16_range(&format!("{attn}.attn_sink_proj.weight"), cfg.q_heads, h)?,
                x: rd.norm_in[0].range(0, h * 4)?,
                y: rd.sinks_buf.range(0, cfg.q_heads * 4)?,
            })?;
            frame.dense_gemv(DenseGemvCall {
                shape: DenseGemvShape::packed(1, q_ch, h),
                dtype: DenseDtype::Bf16,
                w: bf16_range(&format!("{attn}.gate_attn.weight"), q_ch, h)?,
                x: rd.norm_in[0].range(0, h * 4)?,
                y: rd.gates_buf.range(0, q_ch * 4)?,
            })?;
            if !local {
                let taps_n = cfg.kv_heads * SCONV_TAPS;
                frame.dense_gemv(DenseGemvCall {
                    shape: DenseGemvShape::packed(1, taps_n, h),
                    dtype: DenseDtype::Bf16,
                    w: bf16_range(&format!("{attn}.k_sconv.weight_proj"), taps_n, h)?,
                    x: rd.norm_in[k_idx].range(0, h * 4)?,
                    y: rd.k_taps_buf.range(0, taps_n * 4)?,
                })?;
                frame.dense_gemv(DenseGemvCall {
                    shape: DenseGemvShape::packed(1, taps_n, h),
                    dtype: DenseDtype::Bf16,
                    w: bf16_range(&format!("{attn}.v_sconv.weight_proj"), taps_n, h)?,
                    x: rd.norm_in[v_idx].range(0, h * 4)?,
                    y: rd.v_taps_buf.range(0, taps_n * 4)?,
                })?;
            }

            // 3. Relative prep (Q/rel scale+clip+log-scale, K/V sconv+clip/rmsnorm + hist shift)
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
                q: rd.q_buf.range(0, q_ch * 4)?,
                relative: rd.rel_buf.range(0, rel_len * 4)?,
                raw_k: rd.raw_k_buf.range(0, kv_ch * 4)?,
                raw_v: rd.raw_v_buf.range(0, kv_ch * 4)?,
                k: rd.k_buf.range(0, kv_ch * 4)?,
                v: rd.v_buf.range(0, kv_ch * 4)?,
                sinks: rd.sinks_buf.range(0, cfg.q_heads * 4)?,
                gates: rd.gates_buf.range(0, q_ch * 4)?,
                query_scale: f32_range(&format!("{attn}.q_l2_clip.scale"))?,
                relative_scale: f32_range(&format!("{attn}.rel_l2_clip.scale"))?,
                key_taps: f32_range(&ks_name)?,
                value_taps: f32_range(&vs_name)?,
                key_history: vconv.k_hist.range(0, vconv.k_hist.bytes())?,
                value_history: vconv.v_hist.range(0, vconv.v_hist.bytes())?,
                status: rd.prep_status_buf.range(0, rd.prep_status_buf.bytes())?,
                position: (!local).then_some(pos_i32),
                shape: RelativePrepShape {
                    queries: cfg.q_heads,
                    kv: cfg.kv_heads,
                    dims: cfg.d_rel,
                },
                history: pos.min(SCONV_PAST),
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
            if local {
                frame.relative_prep(prep_call)?;
            } else {
                let taps_b = cfg.kv_heads * SCONV_TAPS * 4;
                frame.relative_prep_dynamic(
                    prep_call,
                    rd.k_taps_buf.range(0, taps_b)?,
                    rd.v_taps_buf.range(0, taps_b)?,
                )?;
            }

            // 4. Resident relative attention + wo_ud + attn_sconv + stream seal/add
            let ring = &rings[slot];
            let table_buf = tables
                .get(&format!("{attn}.rel_logits_proj.proj"))
                .expect("cached rel table");
            frame.relative_attention(RelativeAttentionCall {
                shape: ring.shape,
                out: rd.attn_out_buf.range(0, q_ch * 4)?,
                k_cache: ring.k_cache.range(0, ring.k_cache.bytes())?,
                v_cache: ring.v_cache.range(0, ring.v_cache.bytes())?,
                status: attn_status_buf.range(0, 4)?,
                q: rd.q_buf.range(0, q_ch * 4)?,
                k: rd.k_buf.range(0, kv_ch * 4)?,
                v: rd.v_buf.range(0, kv_ch * 4)?,
                relative: rd.rel_buf.range(0, rel_len * 4)?,
                table: table_buf.range(0, table_buf.bytes())?,
                sinks: rd.sinks_buf.range(0, cfg.q_heads * 4)?,
                gates: rd.gates_buf.range(0, q_ch * 4)?,
                pos: pos_buf.range(0, 4)?,
            })?;
            frame.dense_gemv(DenseGemvCall {
                shape: DenseGemvShape::packed(1, h, q_ch),
                dtype: DenseDtype::Bf16,
                w: bf16_range(&format!("{attn}.wo_ud.weight"), h, q_ch)?,
                x: rd.attn_out_buf.range(0, q_ch * 4)?,
                y: rd.wo_out_buf.range(0, h * 4)?,
            })?;
            let seal = p.is_multiple_of(cfg.n_layers_per_attn_res_block);
            frame.short_conv(ShortConvCall {
                input: rd.wo_out_buf.range(0, h * 4)?,
                kernel: f32_range(&format!("{layer}.attn_sconv.weight"))?,
                history: vconv.attn_hist.range(0, vconv.attn_hist.bytes())?,
                out: rd.sconv_out_buf.range(0, h * 4)?,
                state: (!seal).then(|| cur_stream.range(0, h * 4)).transpose()?,
                health,
                width: h,
                taps: SCONV_TAPS,
            })?;
            if seal {
                let seal_bytes = (*n_sealed + 2) * h * 4;
                frame.depth_attention_seal(
                    DepthSealCall {
                        state: cur_stream.range(0, seal_bytes)?,
                        next: rd.sconv_out_buf.range(0, h * 4)?,
                        health,
                    },
                    DepthStreamShape {
                        blocks: *n_sealed,
                        width: h,
                        eps: MIX_EPS,
                    },
                )?;
                *n_sealed += 1;
            }

            // 5. MLP residual mix (+ optional cross-pass MLP controller) + mlp_norm -> norm_in[0]
            let post_attn_state_bytes = (*n_sealed + 1) * h * 4;
            let mq_key = format!("model.llm.attn_res.mlp_queries.{p}");
            let mn_key = format!("{layer}.mlp_norm.weight");
            if let Some((bank_blocks, bank_first_block)) = bank_info {
                frame.depth_attention_mix_states(
                    DepthMixStatesCall {
                        state: cur_stream.range(0, post_attn_state_bytes)?,
                        query: Some(f32_range(&mq_key)?),
                        gamma: None,
                        out: rd.raw_in[0].range(0, h * 4)?,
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
                    DepthStates::one(*n_sealed + 1),
                )?;
                let base_row = 2 * (p - cfg.core_start);
                let cq_key = format!("model.llm.middle_cycle_cross_pass_queries#{}", base_row + 1);
                let bank_bytes = (bank_blocks + 1) * h * 4;
                frame.depth_attention_mix(
                    DepthMixCall {
                        state: bank_stream.range(0, bank_bytes)?,
                        query: f32_range(&cq_key)?,
                        out: rd.ctrl_msg[0].range(0, h * 4)?,
                        health,
                    },
                    DepthMixShape {
                        first_block: bank_first_block,
                        blocks: bank_blocks,
                        width: h,
                        eps: MIX_EPS,
                    },
                )?;
                frame.depth_attention_norm_rows(
                    &[
                        DepthNormCall {
                            src: rd.raw_in[0].range(0, h * 4)?,
                            dst: rd.ctrl_gate[0].range(0, h * 4)?,
                            health,
                        },
                        DepthNormCall {
                            src: rd.ctrl_msg[0].range(0, h * 4)?,
                            dst: rd.ctrl_gate[0].range(h * 4, h * 4)?,
                            health,
                        },
                    ],
                    (h, MIX_EPS),
                )?;
                let ctrl = format!("{layer}.controllers.mlp");
                frame.dense_gemv(DenseGemvCall {
                    shape: DenseGemvShape::packed(1, cfg.gate_rank, 2 * h),
                    dtype: DenseDtype::Bf16,
                    w: bf16_range(&format!("{ctrl}.down_weight"), cfg.gate_rank, 2 * h)?,
                    x: rd.ctrl_gate[0].range(0, 2 * h * 4)?,
                    y: rd.ctrl_mid[0].range(0, cfg.gate_rank * 4)?,
                })?;
                frame.dense_gemv(DenseGemvCall {
                    shape: DenseGemvShape::packed(1, h, cfg.gate_rank),
                    dtype: DenseDtype::Bf16,
                    w: bf16_range(&format!("{ctrl}.gain_weight"), h, cfg.gate_rank)?,
                    x: rd.ctrl_mid[0].range(0, cfg.gate_rank * 4)?,
                    y: rd.ctrl_gain[0].range(0, h * 4)?,
                })?;
                frame.dense_gemv(DenseGemvCall {
                    shape: DenseGemvShape::packed(1, h, cfg.gate_rank),
                    dtype: DenseDtype::Bf16,
                    w: bf16_range(&format!("{ctrl}.forget_weight"), h, cfg.gate_rank)?,
                    x: rd.ctrl_mid[0].range(0, cfg.gate_rank * 4)?,
                    y: rd.ctrl_forget[0].range(0, h * 4)?,
                })?;
                frame.depth_attention_control_norm(
                    DepthControlNormCall {
                        x: rd.raw_in[0].range(0, h * 4)?,
                        msg: rd.ctrl_msg[0].range(0, h * 4)?,
                        gain: rd.ctrl_gain[0].range(0, h * 4)?,
                        forget: rd.ctrl_forget[0].range(0, h * 4)?,
                        gamma: f32_range(&mn_key)?,
                        out: rd.norm_in[0].range(0, h * 4)?,
                        health,
                    },
                    h,
                    cfg.rms_norm_eps,
                )?;
            } else {
                frame.depth_attention_mix_states(
                    DepthMixStatesCall {
                        state: cur_stream.range(0, post_attn_state_bytes)?,
                        query: Some(f32_range(&mq_key)?),
                        gamma: Some(f32_range(&mn_key)?),
                        out: rd.norm_in[0].range(0, h * 4)?,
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
                    DepthStates::one(*n_sealed + 1),
                )?;
            }

            // 6. Router GEMV -> sigmoid top-k -> device-routed fp_quant_moe -> mlp_sconv + add
            frame.dense_gemv(DenseGemvCall {
                shape: DenseGemvShape::packed(1, cfg.n_routed_experts, h),
                dtype: DenseDtype::Bf16,
                w: bf16_range(&format!("{layer}.mlp.gate.weight"), cfg.n_routed_experts, h)?,
                x: rd.norm_in[0].range(0, h * 4)?,
                y: rd.router_logits_buf.range(0, cfg.n_routed_experts * 4)?,
            })?;
            frame.router_sigmoid_select_rows(RouterSigmoidCall {
                shape: RouterShape {
                    m: 1,
                    hidden: h,
                    n_expert: cfg.n_routed_experts,
                    top_k: cfg.top_k,
                },
                bias: Some(RouterSigmoidBias::HostRounded {
                    values: f32_range(&format!("{layer}.mlp.gate.bias"))?,
                    floor: ROUTE_NORMALIZATION_FLOOR,
                    scale: cfg.route_scale,
                }),
                logits: rd.router_logits_buf.range(0, cfg.n_routed_experts * 4)?,
                ids: rd.router_ids_buf.range(0, cfg.top_k * 4)?,
                weights: rd.router_weights_buf.range(0, cfg.top_k * 4)?,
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
                ids: rd.router_ids_buf.range(0, cfg.top_k * 4)?,
                weights: rd.router_weights_buf.range(0, cfg.top_k * 4)?,
                w13_outer: f32_range(&format!("{w13_name}#outer"))?,
                w2_outer: f32_range(&format!("{w2_name}#outer"))?,
                x: rd.norm_in[0].range(0, h * 4)?,
                mid: rd.moe_mid_buf.range(0, cfg.top_k * w2.cols * 4)?,
                y_slots: rd.moe_yslots_buf.range(0, cfg.top_k * h * 4)?,
                out: rd.moe_out_buf.range(0, h * 4)?,
            })?;
            frame.short_conv(ShortConvCall {
                input: rd.moe_out_buf.range(0, h * 4)?,
                kernel: f32_range(&format!("{layer}.mlp_sconv.weight"))?,
                history: vconv.mlp_hist.range(0, vconv.mlp_hist.bytes())?,
                out: rd.sconv_out_buf.range(0, h * 4)?,
                state: Some(cur_stream.range(0, h * 4)?),
                health,
                width: h,
                taps: SCONV_TAPS,
            })?;
            Ok(())
        };

        // Prelude visits
        for &visit in &cfg.visits[..cfg.core_start] {
            encode_visit(&mut frame, visit, cur_is_a, &mut n_sealed, None)?;
        }
        // Snapshot prelude depth stream on GPU
        let prelude_blocks = n_sealed;
        let prelude_bytes = (prelude_blocks + 1) * h * 4;
        {
            let cur_stream = if cur_is_a { &rd.stream_a } else { &rd.stream_b };
            frame.copy_device(
                cur_stream.range(0, prelude_bytes)?,
                rd.prelude.range(0, prelude_bytes)?,
            )?;
        }
        // Looped core passes
        let mut bank_info: Option<(usize, usize)> = None;
        for pass in 0..cfg.num_passes {
            let start = cfg.core_start + pass * width;
            if pass > 0 {
                bank_info = Some((n_sealed, prelude_blocks + 1));
                cur_is_a = !cur_is_a;
                n_sealed = prelude_blocks;
                let cur_stream = if cur_is_a { &rd.stream_a } else { &rd.stream_b };
                frame.copy_device(
                    rd.prelude.range(0, prelude_bytes)?,
                    cur_stream.range(0, prelude_bytes)?,
                )?;
            }
            for &visit in &cfg.visits[start..start + width] {
                encode_visit(&mut frame, visit, cur_is_a, &mut n_sealed, bank_info)?;
            }
        }
        // Suffix visits
        for &visit in &cfg.visits[suffix..] {
            encode_visit(&mut frame, visit, cur_is_a, &mut n_sealed, None)?;
        }

        // Final hidden + output head + softcap in the SAME MetalFrame!
        let final_stream = if cur_is_a { &rd.stream_a } else { &rd.stream_b };
        let final_state_bytes = (n_sealed + 1) * h * 4;
        frame.depth_attention_mix_states(
            DepthMixStatesCall {
                state: final_stream.range(0, final_state_bytes)?,
                query: Some(f32_range("model.llm.attn_res.output_query")?),
                gamma: Some(f32_range("model.llm.norm.weight")?),
                out: rd.norm_in[0].range(0, h * 4)?,
                health: rd.health_buf.range(0, 4)?,
            },
            DepthMixStatesShape {
                first_block: 0,
                blocks: n_sealed,
                width: h,
                out_stride: h,
                mix_eps: MIX_EPS,
                norm_eps: cfg.rms_norm_eps,
            },
            DepthStates::one(n_sealed + 1),
        )?;
        frame.dense_gemv(DenseGemvCall {
            shape: DenseGemvShape::packed(1, cfg.vocab, h),
            dtype: DenseDtype::Bf16,
            w: bf16_range(output_head_name, cfg.vocab, h)?,
            x: rd.norm_in[0].range(0, h * 4)?,
            y: rd.logits_buf.range(0, cfg.vocab * 4)?,
        })?;
        frame.softcap_in_place(SoftcapCall {
            x: rd.logits_buf.range(0, cfg.vocab * 4)?,
            n: cfg.vocab,
            cap: cfg.final_logit_softcap,
        })?;

        // ONE SINGLE GPU SYNC FOR ALL 48 VISITS + LM HEAD + SOFTCAP!
        frame.drain()?;

        // Check device health/status words and read back final capped logits.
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
        if attn_st != 0 || r_st != 0 || !health_val.is_finite() {
            return Err(EngError::Backend {
                operation: "inkling_metal_resident_decode",
                message: format!(
                    "non-finite or invalid resident decode state (attn_status={attn_st:#x}, router_status={r_st:#x}, health={health_val})"
                ),
            });
        }

        let logits_raw = rd.logits_buf.read(0, cfg.vocab * 4)?;
        let logits: Vec<f32> = logits_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(EngError::Checkpoint(
                "non-finite Inkling resident Metal logits".to_owned(),
            ));
        }
        Ok(Some(logits))
    }
}
