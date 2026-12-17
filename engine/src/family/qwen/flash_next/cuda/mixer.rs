//! The two mixers of a Flash-Next layer on the device: Gated DeltaNet and QSA attention. Each
//! reads `Mixed(Attn)` (the hyper-connection's mixed row) and writes `BlockOut(Attn)`.
//!
//! The in-projections are EXL3 matrices written straight into columns of one projection row
//! (the plan's `DeltaProj` and `AttnProj`), so no copy kernel moves them. The DeltaNet `b` and
//! `a` gates are plain F32 matrices widened at upload; they take the router's strided dot (Qwen3.6's
//! path for the same gates) into the beta and alpha columns of the row.
//!
//! DeltaNet: `qkv | z | b | a` projections, `gdn_conv` over the ring, `gdn_scan_seq` in the
//! Flash-Next form (grouped key heads, `rsqrt(sum + eps)` L2, sigmoid gate) at one token, the
//! output projection.
//!
//! QSA: `q|gate`, `k`, `v` and the indexer projection, `attn_prep` (q and k norms, rope, the fp16
//! K/V append), the indexer (pooled keys, scores, selection of the best blocks), the gated sparse
//! attention over the selected blocks and the open tail, the output projection. Every QSA kernel
//! reads the position from the device word of the step parameters. The DeltaNet scan does not: it
//! takes its start position from the host launch, so only the QSA half of a layer is
//! position-independent.
#![cfg_attr(not(test), allow(dead_code, reason = "staged for the executor"))]

use super::{
    phases::Phases,
    state::StateSlot,
    step::{FlashStatePart, FlashStep, refuse},
    step_plan::{Site, Slot},
};
use crate::{
    EngError,
    family::{AttentionKind, hf_names::layer_name, project::cuda::CudaWeight},
    kernels::cuda::{
        DeviceRange,
        prefill::gdn_scan_seq::{GDN_SCAN_EPS, GdnScanSeqCall, ScanShape, ScanWeights, scan_bytes},
        resident::{
            attn_prep::{AttnPrepCall, AttnPrepRowsCall, AttnPrepShape, RopeParams, SlotMode},
            gdn_conv::{ConvCall, ConvShape, conv_bytes},
            head_tile::{HeadTileCall, HeadTileShape},
            qsa_attn::{QsaAttnCall, QsaAttnShape},
            qsa_index::{QsaIndexCall, QsaIndexer, QsaPosition, QsaScoreCall, QsaSelectCall},
            router::RouterShape,
            router_rows::RouterLogitsStridedCall,
        },
    },
};

/// The first `bytes` bytes of `range`.
fn head<'r>(range: &DeviceRange<'r>, bytes: usize) -> Result<DeviceRange<'r>, EngError> {
    range.buffer().range(range.offset(), bytes)
}

impl FlashStep<'_> {
    /// The mixer of `layer` for `m` rows at `pos`.
    pub(super) fn mixer(&self, layer: usize, pos: usize, m: usize) -> Result<(), EngError> {
        match self.geometry.layers.get(layer) {
            Some(AttentionKind::DeltaNet) => self.delta_mixer(layer, pos, m),
            Some(AttentionKind::Qsa) => self.qsa_mixer(layer, pos, m),
            other => Err(refuse(format!(
                "layer {layer} has the mixer kind {other:?}"
            ))),
        }
    }

    fn delta_mixer(&self, layer: usize, pos: usize, m: usize) -> Result<(), EngError> {
        self.mark(Phases::MixerGdn.index());
        let delta = self.geometry.delta;
        let hidden = self.geometry.hidden;
        let x = self.slot(Slot::Mixed(Site::Attn))?;
        let row = self.slot(Slot::DeltaProj)?;
        let at = |suffix: &str| layer_name(layer, suffix);
        let ld = delta.proj_ld();
        let z_off = delta.conv_dim;
        let beta_off = z_off + delta.value_width();
        let alpha_off = beta_off + delta.value_heads;

        // qkv (n = conv_dim) and z (n = value_width) differ in width, and the grouped launch
        // takes one width per group (exl3.cu group_args), so they stay two launches.
        self.project_cols(
            &at("linear_attn.in_proj_qkv"),
            x,
            row,
            0,
            delta.conv_dim,
            ld,
            m,
        )?;
        self.project_cols(
            &at("linear_attn.in_proj_z"),
            x,
            row,
            z_off,
            delta.value_width(),
            ld,
            m,
        )?;
        for (name, offset) in [
            ("linear_attn.in_proj_b.weight", beta_off),
            ("linear_attn.in_proj_a.weight", alpha_off),
        ] {
            self.ctx.router_logits_rows_strided(
                &self.stream,
                RouterLogitsStridedCall {
                    shape: RouterShape {
                        m,
                        hidden,
                        n_expert: delta.value_heads,
                        top_k: 1,
                    },
                    x,
                    w: self.float(&at(name))?,
                    // The strided writes land at float t * ld of the column start, so the
                    // range runs to the end of the row slot (the one-row call reads its head).
                    logits: row.buffer().range(
                        row.offset() + offset * size_of::<f32>(),
                        row.bytes() - offset * size_of::<f32>(),
                    )?,
                    logit_stride: ld,
                },
            )?;
        }

        let conv_shape = ConvShape {
            m,
            channels: delta.conv_dim,
            ld,
        };
        let conv_need = conv_bytes(conv_shape)?;
        let ring = self.state_slot(StateSlot::DeltaConv(layer))?;
        let conv_out = self.slot(Slot::DeltaConv)?;
        let conv_weights = self.float(&at("linear_attn.conv1d.weight"))?;
        self.mark(Phases::GdnCore.index());
        self.ctx.gdn_conv(
            &self.stream,
            ConvCall {
                shape: conv_shape,
                proj: row.buffer().range(row.offset(), conv_need.proj)?,
                weights: conv_weights
                    .buffer()
                    .range(conv_weights.offset(), conv_need.weights)?,
                state: ring.buffer().range(ring.offset(), conv_need.state)?,
                out: conv_out.buffer().range(conv_out.offset(), conv_need.out)?,
            },
        )?;

        let shape = ScanShape {
            m,
            p0: i64::try_from(pos).map_err(|_| refuse("position overflows".into()))?,
            ctx_tokens: self.state_plan.positions(),
            n_k_heads: delta.key_heads,
            n_v_heads: delta.value_heads,
            head_dim: delta.value_dim,
            conv_ld: delta.conv_dim,
            ld,
            z_off,
            beta_off,
            alpha_off,
        };
        let need = scan_bytes(shape)?;
        let rec = self.state_slot(StateSlot::DeltaRec(layer))?;
        let core = self.slot(Slot::DeltaCore)?;
        let (a, dt_bias, norm_w) = (
            self.float(&at("linear_attn.A_log"))?,
            self.float(&at("linear_attn.dt_bias"))?,
            self.float(&at("linear_attn.norm.weight"))?,
        );
        self.ctx.gdn_scan_seq_form(
            &self.stream,
            GdnScanSeqCall {
                shape,
                eps: GDN_SCAN_EPS,
                conv: head(&conv_out, need.conv)?,
                proj: head(&row, need.proj)?,
                weights: ScanWeights {
                    a: head(&a, need.a)?,
                    dt_bias: head(&dt_bias, need.dt_bias)?,
                    norm_w: head(&norm_w, need.norm_w)?,
                },
                state: head(&rec, need.state)?,
                o_out: head(&core, need.o_out)?,
                status: None,
            },
            self.gdn_form,
        )?;

        let out_name = at("linear_attn.out_proj");
        let projection_input = match self.weights.get(&out_name) {
            // A block wider than a value head goes through the tile slot, which only the staged
            // plan has; a plan without it projects the scan's output as it lies, in the order
            // the file stores the matrix in.
            Some(CudaWeight::Native { weight, .. })
                if !delta.value_dim.is_multiple_of(weight.quant().block_size())
                    && self.step_plan.index(Slot::GgufDeltaTile).is_some() =>
            {
                // The GGUF uploader leaves such blocks in tiled order: reordering their
                // heads as bytes would split a shared quantization scale.
                if m != 1 {
                    return Err(refuse(
                        "GGUF DeltaNet head tiling supports decode only".into(),
                    ));
                }
                let tiled = self.slot(Slot::GgufDeltaTile)?;
                self.ctx.head_tile(
                    &self.stream,
                    HeadTileCall {
                        src: head(&core, need.o_out)?,
                        dst: head(&tiled, need.o_out)?,
                        shape: HeadTileShape {
                            key_heads: delta.key_heads,
                            value_heads: delta.value_heads,
                            head_dim: delta.value_dim,
                        },
                    },
                )?;
                tiled
            }
            _ => core,
        };
        self.mark(Phases::GdnOut.index());
        self.project(
            &out_name,
            projection_input,
            self.slot(Slot::BlockOut(Site::Attn))?,
            m,
        )
    }

    fn qsa_mixer(&self, layer: usize, pos: usize, m: usize) -> Result<(), EngError> {
        self.mark(Phases::MixerQsa.index());
        let qsa = self.geometry.qsa;
        let dims = self.model.qsa.dims();
        let x = self.slot(Slot::Mixed(Site::Attn))?;
        let row = self.slot(Slot::AttnProj)?;
        let at = |suffix: &str| layer_name(layer, suffix);
        let (q_cols, kv_cols) = (2 * qsa.q_width(), qsa.kv_width());
        let k_off = q_cols;
        let v_off = k_off + kv_cols;
        let idx_off = v_off + kv_cols;
        let ld = qsa.proj_ld();
        if idx_off + qsa.idx_proj() != ld {
            return Err(refuse(format!(
                "the QSA projection row is {ld} wide, its columns end at {}",
                idx_off + qsa.idx_proj()
            )));
        }
        // q (2 * q_width) and index (idx_proj) have widths of their own; k and v share
        // kv_width, the one pair the grouped launch's single-width contract allows. One launch
        // instead of two also beats the 12-14 us small-call floor once, not twice.
        self.project_cols(&at("self_attn.q_proj"), x, row, 0, q_cols, ld, m)?;
        if m == 1 {
            self.project_group(
                &[
                    (&at("self_attn.k_proj"), k_off, kv_cols),
                    (&at("self_attn.v_proj"), v_off, kv_cols),
                ],
                x,
                &row,
                m,
            )?;
        } else {
            self.project_cols(&at("self_attn.k_proj"), x, row, k_off, kv_cols, ld, m)?;
            self.project_cols(&at("self_attn.v_proj"), x, row, v_off, kv_cols, ld, m)?;
        }
        self.project_cols(
            &at("self_attn.indexer.index_qk_proj"),
            x,
            row,
            idx_off,
            qsa.idx_proj(),
            ld,
            m,
        )?;

        let positions = self.state_plan.positions();
        // A context shorter than the selection budget completes fewer blocks than the budget, and
        // the selection kernel takes a budget of at most the cache's blocks: the same selection.
        let budget_blocks = qsa.budget_blocks().min(qsa.cap_blocks(positions));
        let k_cache = self.state_slot(StateSlot::QsaK(layer))?;
        let v_cache = self.state_slot(StateSlot::QsaV(layer))?;
        let q = self.slot(Slot::AttnQ)?;
        let shape = AttnPrepShape {
            m,
            n_head: qsa.heads_q,
            n_kv_head: qsa.heads_kv,
            head_dim: qsa.head_dim,
            n_rot: dims.rotary_dim as usize,
            has_gate: true,
            slot: SlotMode::Position,
            rows: positions,
            ld,
        };
        let rope = RopeParams {
            eps: dims.eps,
            rope_base: dims.theta,
        };
        let q_norm = self.float(&at("self_attn.q_norm.weight"))?;
        let k_norm = self.float(&at("self_attn.k_norm.weight"))?;
        self.mark(Phases::QsaCore.index());
        if self.qsa_cache_f32 {
            // The f32 rows entry writes its m rows from the start of the range it is given, so
            // each range is the plane from this step's position, in bytes. The slots live in one
            // arena: a buffer range counts from the arena, so each starts at its slot's offset.
            let plane_row = qsa.heads_kv * qsa.head_dim * std::mem::size_of::<f32>();
            let (start, len) = (pos * plane_row, m * plane_row);
            self.ctx.attn_prep_rows(
                &self.stream,
                AttnPrepRowsCall {
                    shape,
                    rope,
                    admit_pos: pos,
                    proj: row,
                    norms: Some((q_norm, k_norm)),
                    k_rows: k_cache.buffer().range(k_cache.offset() + start, len)?,
                    v_rows: v_cache.buffer().range(v_cache.offset() + start, len)?,
                    q,
                    pos: self.pos_word()?,
                    status: self.status_word()?,
                    inv_freq: crate::family::yarn_policy::inv_freq_range(self.inv_freq.as_ref())?,
                },
            )?;
        } else {
            self.ctx.attn_prep(
                &self.stream,
                AttnPrepCall {
                    shape,
                    rope,
                    admit_pos: pos,
                    proj: row,
                    norms: Some((q_norm, k_norm)),
                    k_cache,
                    v_cache,
                    q,
                    pos: self.pos_word()?,
                    status: self.status_word()?,
                    inv_freq: crate::family::yarn_policy::inv_freq_range(self.inv_freq.as_ref())?,
                },
            )?;
        }

        let indexer = QsaIndexer {
            heads: qsa.idx_heads,
            dim: qsa.idx_dim,
            rotary_dim: dims.rotary_dim as usize,
            theta: dims.theta,
            eps: dims.eps,
            ratio: qsa.ratio,
            cap_blocks: qsa.cap_blocks(positions),
        };
        let position = || -> Result<QsaPosition<'_>, EngError> {
            Ok(QsaPosition::Device {
                word: self.pos_word()?,
                admit: pos,
            })
        };
        let queries = self.slot(Slot::IndexQueries)?;
        let keys = self.state_slot(StateSlot::QsaIndexKeys(layer))?;
        let index_format = self.state_plan.qsa_index_format().kernel_format();
        self.ctx.qsa_index_in(
            &self.stream,
            QsaIndexCall {
                indexer,
                m,
                ld,
                col_off: idx_off,
                position: position()?,
                proj: row,
                q_norm: self.float(&at("self_attn.indexer.q_layernorm.weight"))?,
                k_norm: self.float(&at("self_attn.indexer.k_layernorm.weight"))?,
                queries,
                ring: self.state_slot(StateSlot::QsaRawRing(layer))?,
                keys,
                status: Some(self.status_word()?),
                inv_freq: crate::family::yarn_policy::inv_freq_range(self.inv_freq.as_ref())?,
            },
            index_format,
        )?;
        let scores = self.slot(Slot::Scores)?;
        self.ctx.qsa_score_in(
            &self.stream,
            QsaScoreCall {
                indexer,
                m,
                position: position()?,
                queries,
                keys,
                scores,
                status: Some(self.status_word()?),
            },
            index_format,
        )?;
        let chosen = self.slot(Slot::Chosen)?;
        self.ctx.qsa_select(
            &self.stream,
            QsaSelectCall {
                indexer,
                m,
                budget_blocks,
                position: position()?,
                scores,
                blocks: chosen,
                status: Some(self.status_word()?),
            },
        )?;
        #[cfg(test)]
        super::step_tests::qsa_int8g32_real_qual::maybe_tap(
            self,
            layer,
            pos,
            m,
            (pos + 1) / qsa.ratio,
            budget_blocks,
            scores,
            chosen,
        )?;
        let core = self.slot(Slot::AttnCore)?;
        let attend = QsaAttnCall {
            shape: QsaAttnShape {
                m,
                n_head: qsa.heads_q,
                n_kv_head: qsa.heads_kv,
                rows: positions,
                ratio: qsa.ratio,
                budget_blocks,
                max_splits: self.options.qsa_splits,
            },
            ld,
            scale: self.attn_scale,
            position: position()?,
            q,
            proj: row,
            k_cache,
            v_cache,
            chosen,
            part: self.slot(Slot::AttnPart)?,
            out: core,
            status: Some(self.status_word()?),
        };
        if self.qsa_cache_f32 {
            self.ctx.qsa_attn_exact(&self.stream, attend)
        } else {
            self.ctx.qsa_attn(&self.stream, attend)
        }?;
        self.mark(Phases::QsaOut.index());
        self.project(
            &at("self_attn.o_proj"),
            core,
            self.slot(Slot::BlockOut(Site::Attn))?,
            m,
        )
    }

    /// Mixer for a batched exact decode window: sequence-independent projections and strided
    /// gate dots run over all `m` rows; every stateful conv, scan, cache append, indexer,
    /// selection and sparse attention runs one row at a time with that row's state part swapped
    /// into the shared step, exactly as the solo path does. `positions[r]` is row `r`'s position.
    pub(super) fn mixer_rows(
        &mut self,
        layer: usize,
        positions: &[usize],
        parts: &mut [&mut FlashStatePart],
    ) -> Result<(), EngError> {
        let m = positions.len();
        if m == 0 || m != parts.len() {
            return Err(refuse(
                "a batched mixer needs one position and one state part per row".into(),
            ));
        }
        if self.is_poisoned() {
            return Err(refuse(
                "an earlier call failed; the step needs a reset".to_owned(),
            ));
        }
        self.check_rows(m)?;
        if parts.iter().any(|part| part.is_poisoned()) {
            return Err(refuse("a sequence state part is poisoned".into()));
        }
        match self.geometry.layers.get(layer) {
            Some(AttentionKind::DeltaNet) => self.delta_mixer_rows(layer, positions, parts),
            Some(AttentionKind::Qsa) => self.qsa_mixer_rows(layer, positions, parts),
            other => Err(refuse(format!(
                "layer {layer} has the mixer kind {other:?}"
            ))),
        }
    }

    fn delta_mixer_rows(
        &mut self,
        layer: usize,
        positions: &[usize],
        parts: &mut [&mut FlashStatePart],
    ) -> Result<(), EngError> {
        let m = positions.len();
        self.mark(Phases::MixerGdn.index());
        let delta = self.geometry.delta;
        let hidden = self.geometry.hidden;
        let x = self.slot(Slot::Mixed(Site::Attn))?;
        let row = self.slot(Slot::DeltaProj)?;
        let at = |suffix: &str| layer_name(layer, suffix);
        let ld = delta.proj_ld();
        let z_off = delta.conv_dim;
        let beta_off = z_off + delta.value_width();
        let alpha_off = beta_off + delta.value_heads;
        self.project_cols(
            &at("linear_attn.in_proj_qkv"),
            x,
            row,
            0,
            delta.conv_dim,
            ld,
            m,
        )?;
        self.project_cols(
            &at("linear_attn.in_proj_z"),
            x,
            row,
            z_off,
            delta.value_width(),
            ld,
            m,
        )?;
        for (name, offset) in [
            ("linear_attn.in_proj_b.weight", beta_off),
            ("linear_attn.in_proj_a.weight", alpha_off),
        ] {
            self.ctx.router_logits_rows_strided(
                &self.stream,
                RouterLogitsStridedCall {
                    shape: RouterShape {
                        m,
                        hidden,
                        n_expert: delta.value_heads,
                        top_k: 1,
                    },
                    x,
                    w: self.float(&at(name))?,
                    logits: row.buffer().range(
                        row.offset() + offset * size_of::<f32>(),
                        row.bytes() - offset * size_of::<f32>(),
                    )?,
                    logit_stride: ld,
                },
            )?;
        }
        let conv_shape = ConvShape {
            m: 1,
            channels: delta.conv_dim,
            ld,
        };
        let conv_need = conv_bytes(conv_shape)?;
        let scan_shape = ScanShape {
            m: 1,
            p0: 0,
            ctx_tokens: self.state_plan.positions(),
            n_k_heads: delta.key_heads,
            n_v_heads: delta.value_heads,
            head_dim: delta.value_dim,
            conv_ld: delta.conv_dim,
            ld,
            z_off,
            beta_off,
            alpha_off,
        };
        let scan_need = scan_bytes(scan_shape)?;
        // The step plan overlaps slots whose phases do not touch, so every row's conv runs
        // before any row's scan (phase-major), never interleaving the two phases per row.
        self.mark(Phases::GdnCore.index());
        for (r, _pos) in positions.iter().enumerate() {
            self.swap_state_part(parts[r]);
            let result = (|| -> Result<(), EngError> {
                let conv_weights = self.float(&at("linear_attn.conv1d.weight"))?;
                let proj_row = self.slot_row(Slot::DeltaProj, r, ld)?;
                let ring = self.state_slot(StateSlot::DeltaConv(layer))?;
                let conv_out_row = self.slot_row(Slot::DeltaConv, r, delta.conv_dim)?;
                self.ctx.gdn_conv(
                    &self.stream,
                    ConvCall {
                        shape: conv_shape,
                        proj: head(&proj_row, conv_need.proj)?,
                        weights: head(&conv_weights, conv_need.weights)?,
                        state: head(&ring, conv_need.state)?,
                        out: head(&conv_out_row, conv_need.out)?,
                    },
                )
            })();
            self.swap_state_part(parts[r]);
            result?;
        }
        for (r, &pos) in positions.iter().enumerate() {
            self.swap_state_part(parts[r]);
            let result = (|| -> Result<(), EngError> {
                let (a, dt_bias, norm_w) = (
                    self.float(&at("linear_attn.A_log"))?,
                    self.float(&at("linear_attn.dt_bias"))?,
                    self.float(&at("linear_attn.norm.weight"))?,
                );
                let proj_row = self.slot_row(Slot::DeltaProj, r, ld)?;
                let conv_out_row = self.slot_row(Slot::DeltaConv, r, delta.conv_dim)?;
                let shape = ScanShape {
                    p0: i64::try_from(pos).map_err(|_| refuse("position overflows".into()))?,
                    ..scan_shape
                };
                let rec = self.state_slot(StateSlot::DeltaRec(layer))?;
                let core_row = self.slot_row(Slot::DeltaCore, r, delta.value_width())?;
                let need = scan_need;
                self.ctx.gdn_scan_seq_form(
                    &self.stream,
                    GdnScanSeqCall {
                        shape,
                        eps: GDN_SCAN_EPS,
                        conv: head(&conv_out_row, need.conv)?,
                        proj: head(&proj_row, need.proj)?,
                        weights: ScanWeights {
                            a: head(&a, need.a)?,
                            dt_bias: head(&dt_bias, need.dt_bias)?,
                            norm_w: head(&norm_w, need.norm_w)?,
                        },
                        state: head(&rec, need.state)?,
                        o_out: head(&core_row, need.o_out)?,
                        status: None,
                    },
                    self.gdn_form,
                )
            })();
            self.swap_state_part(parts[r]);
            result?;
        }
        let out_name = at("linear_attn.out_proj");
        let tiled = match self.weights.get(&out_name) {
            Some(CudaWeight::Native { weight, .. })
                if !delta.value_dim.is_multiple_of(weight.quant().block_size())
                    && self.step_plan.index(Slot::GgufDeltaTile).is_some() =>
            {
                Some(())
            }
            _ => None,
        };
        self.mark(Phases::GdnOut.index());
        if tiled.is_some() {
            let tiled_slot = self.slot(Slot::GgufDeltaTile)?;
            let need = scan_need;
            for r in 0..m {
                let core_row = self.slot_row(Slot::DeltaCore, r, delta.value_width())?;
                let out_row = self.slot_row(Slot::BlockOut(Site::Attn), r, hidden)?;
                self.ctx.head_tile(
                    &self.stream,
                    HeadTileCall {
                        src: head(&core_row, need.o_out)?,
                        dst: head(&tiled_slot, need.o_out)?,
                        shape: HeadTileShape {
                            key_heads: delta.key_heads,
                            value_heads: delta.value_heads,
                            head_dim: delta.value_dim,
                        },
                    },
                )?;
                self.project(&out_name, head(&tiled_slot, need.o_out)?, out_row, 1)?;
            }
            Ok(())
        } else {
            self.project(
                &out_name,
                self.slot(Slot::DeltaCore)?,
                self.slot(Slot::BlockOut(Site::Attn))?,
                m,
            )
        }
    }

    fn qsa_mixer_rows(
        &mut self,
        layer: usize,
        positions: &[usize],
        parts: &mut [&mut FlashStatePart],
    ) -> Result<(), EngError> {
        let m = positions.len();
        self.mark(Phases::MixerQsa.index());
        let qsa = self.geometry.qsa;
        let dims = self.model.qsa.dims();
        let x = self.slot(Slot::Mixed(Site::Attn))?;
        let row = self.slot(Slot::AttnProj)?;
        let at = |suffix: &str| layer_name(layer, suffix);
        let (q_cols, kv_cols) = (2 * qsa.q_width(), qsa.kv_width());
        let k_off = q_cols;
        let v_off = k_off + kv_cols;
        let idx_off = v_off + kv_cols;
        let ld = qsa.proj_ld();
        if idx_off + qsa.idx_proj() != ld {
            return Err(refuse(format!(
                "the QSA projection row is {ld} wide, its columns end at {}",
                idx_off + qsa.idx_proj()
            )));
        }
        // A multi-row projection writes each row through the same check as the solo path; the
        // per-row state kernels below start once all rows' projections are queued.
        self.project_cols(&at("self_attn.q_proj"), x, row, 0, q_cols, ld, m)?;
        self.project_cols(&at("self_attn.k_proj"), x, row, k_off, kv_cols, ld, m)?;
        self.project_cols(&at("self_attn.v_proj"), x, row, v_off, kv_cols, ld, m)?;
        self.project_cols(
            &at("self_attn.indexer.index_qk_proj"),
            x,
            row,
            idx_off,
            qsa.idx_proj(),
            ld,
            m,
        )?;
        let positions_cap = self.state_plan.positions();
        let budget_blocks = qsa.budget_blocks().min(qsa.cap_blocks(positions_cap));
        let indexer = QsaIndexer {
            heads: qsa.idx_heads,
            dim: qsa.idx_dim,
            rotary_dim: dims.rotary_dim as usize,
            theta: dims.theta,
            eps: dims.eps,
            ratio: qsa.ratio,
            cap_blocks: qsa.cap_blocks(positions_cap),
        };
        let index_format = self.state_plan.qsa_index_format().kernel_format();
        let shape = AttnPrepShape {
            m: 1,
            n_head: qsa.heads_q,
            n_kv_head: qsa.heads_kv,
            head_dim: qsa.head_dim,
            n_rot: dims.rotary_dim as usize,
            has_gate: true,
            slot: SlotMode::Position,
            rows: positions_cap,
            ld,
        };
        let rope = RopeParams {
            eps: dims.eps,
            rope_base: dims.theta,
        };
        let row_w = crate::kernels::cuda::resident::attn_prep::row_width_for(
            qsa.heads_q,
            qsa.heads_kv,
            qsa.head_dim,
            true,
        );
        let part_bytes = QsaAttnShape {
            m: 1,
            n_head: qsa.heads_q,
            n_kv_head: qsa.heads_kv,
            rows: positions_cap,
            ratio: qsa.ratio,
            budget_blocks,
            max_splits: self.options.qsa_splits,
        }
        .part_bytes()?;
        self.mark(Phases::QsaCore.index());
        // Phase-major across rows: the plan's slot lifetimes assume AttnPrep, Index, Score,
        // Select and AttnCore each finish for every row before the next phase's slots are
        // written, so scratch that shares an address with a non-touching phase stays intact.
        for (r, &pos) in positions.iter().enumerate() {
            self.swap_state_part(parts[r]);
            let result = (|| -> Result<(), EngError> {
                let q_norm = self.float(&at("self_attn.q_norm.weight"))?;
                let k_norm = self.float(&at("self_attn.k_norm.weight"))?;
                let proj_row = self.slot_row(Slot::AttnProj, r, ld)?;
                let proj_attn = head(&proj_row, row_w * size_of::<f32>())?;
                let q_row = self.slot_row(Slot::AttnQ, r, qsa.q_width())?;
                let k_cache = self.state_slot(StateSlot::QsaK(layer))?;
                let v_cache = self.state_slot(StateSlot::QsaV(layer))?;
                if self.qsa_cache_f32 {
                    let plane_row = qsa.heads_kv * qsa.head_dim * size_of::<f32>();
                    let (start, len) = (pos * plane_row, plane_row);
                    self.ctx.attn_prep_rows(
                        &self.stream,
                        AttnPrepRowsCall {
                            shape,
                            rope,
                            admit_pos: pos,
                            proj: proj_attn,
                            norms: Some((q_norm, k_norm)),
                            k_rows: k_cache.buffer().range(k_cache.offset() + start, len)?,
                            v_rows: v_cache.buffer().range(v_cache.offset() + start, len)?,
                            q: q_row,
                            pos: self.pos_word()?,
                            status: self.status_word()?,
                            inv_freq: crate::family::yarn_policy::inv_freq_range(
                                self.inv_freq.as_ref(),
                            )?,
                        },
                    )
                } else {
                    self.ctx.attn_prep(
                        &self.stream,
                        AttnPrepCall {
                            shape,
                            rope,
                            admit_pos: pos,
                            proj: proj_attn,
                            norms: Some((q_norm, k_norm)),
                            k_cache,
                            v_cache,
                            q: q_row,
                            pos: self.pos_word()?,
                            status: self.status_word()?,
                            inv_freq: crate::family::yarn_policy::inv_freq_range(
                                self.inv_freq.as_ref(),
                            )?,
                        },
                    )
                }
            })();
            self.swap_state_part(parts[r]);
            result?;
        }
        for (r, &pos) in positions.iter().enumerate() {
            self.swap_state_part(parts[r]);
            let result = (|| -> Result<(), EngError> {
                let qn = self.float(&at("self_attn.indexer.q_layernorm.weight"))?;
                let kn = self.float(&at("self_attn.indexer.k_layernorm.weight"))?;
                let proj_row = self.slot_row(Slot::AttnProj, r, ld)?;
                let position = || -> Result<QsaPosition<'_>, EngError> {
                    Ok(QsaPosition::Device {
                        word: self.pos_word()?,
                        admit: pos,
                    })
                };
                let queries = self.slot_row(Slot::IndexQueries, r, qsa.idx_heads * qsa.idx_dim)?;
                let keys = self.state_slot(StateSlot::QsaIndexKeys(layer))?;
                self.ctx.qsa_index_in(
                    &self.stream,
                    QsaIndexCall {
                        indexer,
                        m: 1,
                        ld,
                        col_off: idx_off,
                        position: position()?,
                        proj: proj_row,
                        q_norm: qn,
                        k_norm: kn,
                        queries,
                        ring: self.state_slot(StateSlot::QsaRawRing(layer))?,
                        keys,
                        status: Some(self.status_word()?),
                        inv_freq: crate::family::yarn_policy::inv_freq_range(
                            self.inv_freq.as_ref(),
                        )?,
                    },
                    index_format,
                )
            })();
            self.swap_state_part(parts[r]);
            result?;
        }
        for (r, &pos) in positions.iter().enumerate() {
            self.swap_state_part(parts[r]);
            let result = (|| -> Result<(), EngError> {
                let position = || -> Result<QsaPosition<'_>, EngError> {
                    Ok(QsaPosition::Device {
                        word: self.pos_word()?,
                        admit: pos,
                    })
                };
                let queries = self.slot_row(Slot::IndexQueries, r, qsa.idx_heads * qsa.idx_dim)?;
                let keys = self.state_slot(StateSlot::QsaIndexKeys(layer))?;
                let scores = self.slot_row(Slot::Scores, r, indexer.cap_blocks)?;
                self.ctx.qsa_score_in(
                    &self.stream,
                    QsaScoreCall {
                        indexer,
                        m: 1,
                        position: position()?,
                        queries,
                        keys,
                        scores,
                        status: Some(self.status_word()?),
                    },
                    index_format,
                )
            })();
            self.swap_state_part(parts[r]);
            result?;
        }
        for (r, &pos) in positions.iter().enumerate() {
            self.swap_state_part(parts[r]);
            let result = (|| -> Result<(), EngError> {
                let position = || -> Result<QsaPosition<'_>, EngError> {
                    Ok(QsaPosition::Device {
                        word: self.pos_word()?,
                        admit: pos,
                    })
                };
                let scores = self.slot_row(Slot::Scores, r, indexer.cap_blocks)?;
                let chosen = self.slot_row(Slot::Chosen, r, budget_blocks)?;
                self.ctx.qsa_select(
                    &self.stream,
                    QsaSelectCall {
                        indexer,
                        m: 1,
                        budget_blocks,
                        position: position()?,
                        scores,
                        blocks: chosen,
                        status: Some(self.status_word()?),
                    },
                )
            })();
            self.swap_state_part(parts[r]);
            result?;
        }
        for (r, &pos) in positions.iter().enumerate() {
            self.swap_state_part(parts[r]);
            let result = (|| -> Result<(), EngError> {
                let position = || -> Result<QsaPosition<'_>, EngError> {
                    Ok(QsaPosition::Device {
                        word: self.pos_word()?,
                        admit: pos,
                    })
                };
                let q_row = self.slot_row(Slot::AttnQ, r, qsa.q_width())?;
                let proj_row = self.slot_row(Slot::AttnProj, r, ld)?;
                let k_cache = self.state_slot(StateSlot::QsaK(layer))?;
                let v_cache = self.state_slot(StateSlot::QsaV(layer))?;
                let chosen = self.slot_row(Slot::Chosen, r, budget_blocks)?;
                let core = self.slot_row(Slot::AttnCore, r, qsa.q_width())?;
                let part_slot = self.slot(Slot::AttnPart)?;
                let part_start = r
                    .checked_mul(part_bytes)
                    .ok_or_else(|| refuse("attention part offset overflows".into()))?;
                if part_start + part_bytes > part_slot.bytes() {
                    return Err(refuse("attention part row lies outside its slot".into()));
                }
                let part = part_slot
                    .buffer()
                    .range(part_slot.offset() + part_start, part_bytes)?;
                let attend = QsaAttnCall {
                    shape: QsaAttnShape {
                        m: 1,
                        n_head: qsa.heads_q,
                        n_kv_head: qsa.heads_kv,
                        rows: positions_cap,
                        ratio: qsa.ratio,
                        budget_blocks,
                        max_splits: self.options.qsa_splits,
                    },
                    ld,
                    scale: self.attn_scale,
                    position: position()?,
                    q: q_row,
                    proj: proj_row,
                    k_cache,
                    v_cache,
                    chosen,
                    part,
                    out: core,
                    status: Some(self.status_word()?),
                };
                if self.qsa_cache_f32 {
                    self.ctx.qsa_attn_exact(&self.stream, attend)
                } else {
                    self.ctx.qsa_attn(&self.stream, attend)
                }
            })();
            self.swap_state_part(parts[r]);
            result?;
        }
        self.mark(Phases::QsaOut.index());
        self.project(
            &at("self_attn.o_proj"),
            self.slot(Slot::AttnCore)?,
            self.slot(Slot::BlockOut(Site::Attn))?,
            m,
        )
    }
}
