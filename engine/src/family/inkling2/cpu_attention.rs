//! Per-visit state and streaming attention for the native Inkling CPU check.

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::family::inkling2::switches::Switch;
use std::{collections::VecDeque, sync::Arc};

use super::cpu_forward::{CpuForward, dot, rms_norm, sigmoid};
use super::cpu_weights::Projection;
use super::{Attention, LayerVisit, phase_profile::Work};
use crate::EngError;

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use super::{cpu_weights::Weights, cuda_projection::gguf::attention};
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::kernels::cuda::resident::relative_prep::PrepShape;

pub(super) type AttentionProjection = [Vec<f32>; 8];

#[derive(Clone, Default)]
#[cfg_attr(test, derive(Debug, PartialEq))]
struct CausalConv(VecDeque<Vec<f32>>);

impl CausalConv {
    fn apply(
        &mut self,
        input: Vec<f32>,
        kernel: &[f32],
        taps: usize,
        dynamic: Option<DynamicTaps>,
    ) -> Vec<f32> {
        let kernels = if dynamic.is_some() { 2 } else { 1 };
        let norm = ((kernels * taps + 1) as f32).sqrt().recip();
        let width = input.len();
        let mut output = vec![0.0; width];
        for (lag, row) in std::iter::once(&input).chain(&self.0).enumerate() {
            for (channel, (result, &x)) in output.iter_mut().zip(row).enumerate() {
                let w = if let Some(dynamic) = &dynamic {
                    kernel[lag * width + channel]
                        + dynamic.coefficients[(channel / dynamic.head_width) * taps + lag]
                } else {
                    kernel[channel * taps + taps - 1 - lag]
                };
                *result += w * x;
            }
        }
        for (result, x) in output.iter_mut().zip(&input) {
            *result = (*result + x) * norm;
        }
        self.remember(input, taps);
        output
    }

    /// Records a raw row as the newest of the at most `taps - 1` history rows.
    fn remember(&mut self, raw: Vec<f32>, taps: usize) {
        self.0.push_front(raw);
        self.0.truncate(taps - 1);
    }
}

struct DynamicTaps {
    coefficients: Vec<f32>,
    head_width: usize,
}

#[derive(Clone, Default)]
#[cfg_attr(test, derive(Debug, PartialEq))]
struct VisitConvs {
    k: CausalConv,
    v: CausalConv,
    attn: CausalConv,
    mlp: CausalConv,
}

#[derive(Clone, Default)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(crate) struct VisitState {
    // KV rows are immutable after append, so prefix snapshots share their storage.
    keys: VecDeque<Arc<Vec<f32>>>,
    values: VecDeque<Arc<Vec<f32>>>,
    /// The position of the visit's next row.
    position: usize,
    conv: VisitConvs,
    /// Set while the K/V rows and the four convolution histories of this visit exist only in
    /// the device ring and the resident token arenas, so the deques above are empty. Every
    /// host-orchestrated consumer calls `CpuForward::materialize_resident` first.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    resident: bool,
    /// Set while the K/V rows of this visit exist only in the device ring, so the deques above
    /// are empty, and the convolution histories are on the host: a device prompt visit leaves
    /// its state so. Host consumers of the rows call `CpuForward::materialize_resident`, or
    /// `CpuForward::materialize_ring` for one visit, first.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    ring_only: bool,
}

/// The parts of one visit overwritten by one forward row.
pub(super) struct VisitUndo {
    attention: AttentionUndo,
    mlp: CausalConv,
}

pub(super) struct AttentionUndo {
    evicted: Option<[Arc<Vec<f32>>; 2]>,
    k: CausalConv,
    v: CausalConv,
    attn: CausalConv,
}

impl AttentionUndo {
    pub(super) fn with_mlp(self, state: &VisitState) -> VisitUndo {
        VisitUndo {
            attention: self,
            mlp: state.conv.mlp.clone(),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Heads {
    pub(super) query: usize,
    pub(super) kv: usize,
    pub(super) width: usize,
}

impl Heads {
    fn q_channels(self) -> usize {
        self.query * self.width
    }
    fn kv_channels(self) -> usize {
        self.kv * self.width
    }
}

struct PreparedAttention {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    relative: Vec<f32>,
    sinks: Vec<f32>,
    gates: Vec<f32>,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl PreparedAttention {
    fn device_row(&self) -> attention::Row<'_> {
        attention::Row {
            query: &self.q,
            key: &self.k,
            value: &self.v,
            relative: &self.relative,
            sinks: &self.sinks,
            gates: &self.gates,
        }
    }
}

impl CpuForward {
    fn prepare_attention(
        &self,
        attn: &str,
        heads: Heads,
        state: &mut VisitState,
        projected: AttentionProjection,
        scale: f32,
    ) -> Result<PreparedAttention, EngError> {
        self.prepare_attention_row(attn, heads, state, projected, (false, scale))
    }

    /// The row's prepared Q, K, V and relative coefficients. `scale` is the row's
    /// [`TextMath::query_scale`], applied to the clipped query and relative coefficients
    /// unless the device clips them (`resident_query`).
    fn prepare_attention_row(
        &self,
        attn: &str,
        heads: Heads,
        state: &mut VisitState,
        projected: AttentionProjection,
        (resident_query, scale): (bool, f32),
    ) -> Result<PreparedAttention, EngError> {
        let [mut q, k, v, mut relative, sinks, gates, k_taps, v_taps] = projected;
        if !resident_query {
            self.scale_channels(&mut q, &format!("{attn}.q_l2_clip.scale"))?;
            clip_rows(&mut q, heads.width, self.math.qk_l2_clip_threshold);
            scale_rows(&mut q, scale);
        }
        let mut k = self.attention_plane(attn, "k", [k, k_taps], heads, &mut state.conv.k)?;
        let mut v = self.attention_plane(attn, "v", [v, v_taps], heads, &mut state.conv.v)?;
        clip_rows(&mut k, heads.width, self.math.qk_l2_clip_threshold);
        for head in v.chunks_exact_mut(heads.width) {
            rms_norm(head, self.math.rms_norm_eps);
        }
        if !resident_query {
            self.scale_channels(&mut relative, &format!("{attn}.rel_l2_clip.scale"))?;
            clip_rows(
                &mut relative,
                self.math.d_rel,
                self.math.rel_l2_clip_threshold,
            );
            scale_rows(&mut relative, scale);
        }
        Ok(PreparedAttention {
            q,
            k,
            v,
            relative,
            sinks,
            gates,
        })
    }

    /// [`Self::prepare_attention_row`] without K and V, which the device prepares: their rows
    /// stay empty until the device's rows replace them.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn prepare_attention_query(
        &self,
        attn: &str,
        heads: Heads,
        projected: AttentionProjection,
        (resident_query, scale): (bool, f32),
    ) -> Result<PreparedAttention, EngError> {
        let [mut q, _, _, mut relative, sinks, gates, _, _] = projected;
        if !resident_query {
            self.scale_channels(&mut q, &format!("{attn}.q_l2_clip.scale"))?;
            clip_rows(&mut q, heads.width, self.math.qk_l2_clip_threshold);
            scale_rows(&mut q, scale);
            self.scale_channels(&mut relative, &format!("{attn}.rel_l2_clip.scale"))?;
            clip_rows(
                &mut relative,
                self.math.d_rel,
                self.math.rel_l2_clip_threshold,
            );
            scale_rows(&mut relative, scale);
        }
        Ok(PreparedAttention {
            q,
            k: Vec::new(),
            v: Vec::new(),
            relative,
            sinks,
            gates,
        })
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn local_decode_prep<'a>(
        &self,
        state: &'a VisitState,
        read_weights: &'a attention::LocalReadWeights<'a>,
    ) -> attention::LocalPrep<'a> {
        use crate::kernels::cuda::resident::relative_prep::PrepMath;
        debug_assert_eq!(self.math.sconv_kernel_size, PrepShape::TAPS);
        attention::LocalPrep {
            math: PrepMath {
                qk_limit: self.math.qk_l2_clip_threshold,
                rel_limit: self.math.rel_l2_clip_threshold,
                eps: self.math.rms_norm_eps,
                // Only a local visit chains this decode.
                log: None,
            },
            read_weights,
            raw: [&state.conv.k.0, &state.conv.v.0],
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn finish_local_decode(
        &self,
        layer: &str,
        state: &mut VisitState,
        result: attention::LocalResult,
    ) -> Result<Vec<f32>, EngError> {
        let attention::LocalResult {
            output,
            projected,
            rows: [raw_k, raw_v, k, v],
        } = result;
        let past = self.math.sconv_kernel_size - 1;
        for (history, raw) in [(&mut state.conv.k.0, raw_k), (&mut state.conv.v.0, raw_v)] {
            history.push_front(raw);
            history.truncate(past);
        }
        state.push(k, v, self.kv_capacity(Attention::Local));
        self.finish_attention(
            layer,
            state,
            &format!("{layer}.attn.wo_ud.weight"),
            output,
            projected,
        )
    }

    pub(super) fn attention(
        &self,
        layer: &str,
        visit: LayerVisit,
        state: &mut VisitState,
        projected: AttentionProjection,
    ) -> Result<Vec<f32>, EngError> {
        let heads = self.heads(visit.attention);
        let attn = format!("{layer}.attn");
        let scale = self.math.query_scale(visit.attention, state.position());
        let prepared = self.prepare_attention(&attn, heads, state, projected, scale)?;
        let output_name = format!("{attn}.wo_ud.weight");
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        let device_output = if let Weights::Gguf(weights) = &self.weights
            && let Some((context, attention)) = weights.resident_attention()
        {
            let _span = self.phase_span(Work::DeviceAttention);
            let projection = weights
                .relative_attention_projection(&output_name, [self.hidden(), prepared.q.len()])?;
            let projected = projection.is_some();
            let output = attention.step(
                context,
                visit.state_slot,
                prepared.device_row(),
                attention::History {
                    position: state.position,
                    keys: &state.keys,
                    values: &state.values,
                },
                projection,
            )?;
            Some((output, projected))
        } else {
            None
        };
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        if let Some((metal, meta, bytes)) = self.weights.metal_ref()
            && metal.has_relative_rings()
        {
            let _span = self.phase_span(Work::DeviceAttention);
            let table_name = format!("{attn}.rel_logits_proj.proj");
            let table = self
                .weights
                .vec(&table_name, self.math.d_rel * self.math.rel_extent)?;
            if let Some(out) = metal.relative_attention_step(
                meta,
                bytes,
                visit.state_slot,
                state.position,
                &table_name,
                &table,
                &output_name,
                self.hidden(),
                crate::family::step::inkling_metal::RelativeAttnInput {
                    q: &prepared.q,
                    k: &prepared.k,
                    v: &prepared.v,
                    relative: &prepared.relative,
                    sinks: &prepared.sinks,
                    gates: &prepared.gates,
                },
            )? {
                state.advance_metal_position();
                return self.finish_attention(layer, state, &output_name, out, true);
            }
        }
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        let device_output = None;
        let PreparedAttention {
            q,
            k,
            v,
            relative,
            sinks,
            gates,
        } = prepared;
        state.push(k, v, self.kv_capacity(visit.attention));

        let (out, projected_output) = if let Some(out) = device_output {
            out
        } else {
            let _span = self.phase_span(Work::CpuAttention);
            let table = self.weights.vec(
                &format!("{attn}.rel_logits_proj.proj"),
                self.math.d_rel * self.math.rel_extent,
            )?;
            let mut out = self.attend(state, heads, &q, &relative, &table, &sinks);
            #[cfg(test)]
            super::attention_capture::note(super::attention_capture::Observed {
                visit,
                position: state.position(),
                heads,
                d_rel: self.math.d_rel,
                rel_extent: self.math.rel_extent,
                q: &q,
                relative: &relative,
                table: &table,
                sinks: &sinks,
                keys: &state.keys,
                values: &state.values,
                exact: &out,
            });
            for (out, gate) in out.iter_mut().zip(gates) {
                *out *= sigmoid(gate);
            }
            (out, false)
        };
        self.finish_attention(layer, state, &output_name, out, projected_output)
    }

    fn finish_attention(
        &self,
        layer: &str,
        state: &mut VisitState,
        output_name: &str,
        out: Vec<f32>,
        projected_output: bool,
    ) -> Result<Vec<f32>, EngError> {
        let raw = if projected_output {
            out
        } else {
            let _span = self.phase_span(Work::Projection);
            self.weights.project(output_name, &out, self.hidden())?
        };
        self.output_conv(
            raw,
            &format!("{layer}.attn_sconv.weight"),
            &mut state.conv.attn,
        )
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn attention_prefill_batch(
        &self,
        layer: &str,
        visit: LayerVisit,
        state: &mut VisitState,
        projections: Vec<AttentionProjection>,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        let Weights::Gguf(weights) = &self.weights else {
            return Err(super::bad("Inkling attention batch requires GGUF"));
        };
        let (context, device) = weights
            .resident_attention()
            .ok_or_else(|| super::bad("Inkling attention batch requires resident state"))?;
        let heads = self.heads(visit.attention);
        let prefix = format!("{layer}.attn");
        let output_name = format!("{prefix}.wo_ud.weight");
        let projection = weights
            .relative_attention_projection(&output_name, [self.hidden(), heads.q_channels()])?;
        let capacity = device.prefill_capacity(context, visit.state_slot, projection.as_ref())?;
        if capacity < 2 {
            return projections
                .into_iter()
                .map(|p| self.attention(layer, visit, state, p))
                .collect();
        }
        let mut outputs = Vec::with_capacity(projections.len());
        let mut projections = projections.into_iter();
        while projections.len() != 0 {
            let first = state.position();
            let tile = projections
                .by_ref()
                .take(capacity)
                .enumerate()
                .map(|(i, p)| {
                    let scale = self.math.query_scale(visit.attention, first + i);
                    self.prepare_attention(&prefix, heads, state, p, scale)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let rows: Vec<_> = tile.iter().map(PreparedAttention::device_row).collect();
            let values = {
                let _span = self.phase_span(Work::DeviceAttention);
                device.step_prefill(
                    context,
                    visit.state_slot,
                    (&rows, None),
                    attention::History {
                        position: state.position,
                        keys: &state.keys,
                        values: &state.values,
                    },
                    projection.as_ref(),
                )?
            };
            for (prepared, out) in tile.into_iter().zip(values) {
                state.push(prepared.k, prepared.v, self.kv_capacity(visit.attention));
                outputs.push(self.finish_attention(
                    layer,
                    state,
                    &output_name,
                    out,
                    projection.is_some(),
                )?);
            }
        }
        Ok(outputs)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn attention_prefill_bridge(
        &self,
        layer: &str,
        visit: LayerVisit,
        state: &mut VisitState,
        inputs: &[[Vec<f32>; 3]],
        mut resident: Option<&mut attention::prefill::PrefillConv>,
    ) -> Result<Option<Vec<Vec<f32>>>, EngError> {
        let resident_query = attention::prefill::resident_query_enabled();
        if (!resident_query && !attention::prefill::device_side_enabled()) || inputs.len() < 2 {
            return Ok(None);
        }
        let Weights::Gguf(weights) = &self.weights else {
            return Ok(None);
        };
        let widths = inputs[0].each_ref().map(Vec::len);
        let Some(projector) = self.attention_requests(layer, visit.attention, |calls| {
            weights.prefill_projection(widths, calls)
        })?
        else {
            return Ok(None);
        };
        let Some(bridge) = self.prefill_bridge(layer, visit, resident_query)? else {
            return Ok(None);
        };
        let keep = bridge.keep();
        let capacity = bridge
            .capacity
            .min(projector.capacity(inputs[0].each_ref().map(Vec::as_slice), keep)?);
        if capacity < 2 {
            return Ok(None);
        }
        // Without a caller's plane, the output convolution still runs on the device and the
        // convolved rows come back in place of the raw ones.
        let mut own = match resident {
            Some(_) => None,
            None => bridge.admit_conv(self, state, inputs.len())?,
        };
        let mut outputs = Vec::with_capacity(inputs.len());
        for tile in inputs.chunks(capacity) {
            let refs: Vec<_> = tile
                .iter()
                .map(|row| row.each_ref().map(Vec::as_slice))
                .collect();
            let (host, range) = projector.tile(&refs, keep)?;
            let conv = match (resident.as_deref_mut(), own.as_mut()) {
                (Some(conv), _) => Some((conv, false)),
                (None, Some(conv)) => Some((conv, true)),
                (None, None) => None,
            };
            outputs.extend(bridge.consume(self, state, host, range, conv)?);
        }
        if let Some(conv) = own {
            bridge.publish_conv_tail(state, conv)?;
        }
        if resident_query {
            note_resident_queries(false);
        } else {
            static USED: std::sync::Once = std::sync::Once::new();
            USED.call_once(|| {
                eprintln!("Inkling CUDA kept prefill attention sinks and gates resident")
            });
        }
        Ok(Some(outputs))
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn prefill_bridge(
        &self,
        layer: &str,
        visit: LayerVisit,
        resident_query: bool,
    ) -> Result<Option<PrefillBridge<'_>>, EngError> {
        self.prefill_bridge_inner(layer, visit, resident_query, resident_query)
    }

    /// Like [`Self::prefill_bridge`] with resident queries enabled, but skips reading host query
    /// scales because the caller supplies them from a pre-uploaded device constants slab.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn prefill_bridge_device(
        &self,
        layer: &str,
        visit: LayerVisit,
    ) -> Result<Option<PrefillBridge<'_>>, EngError> {
        self.prefill_bridge_inner(layer, visit, true, false)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn prefill_bridge_inner(
        &self,
        layer: &str,
        visit: LayerVisit,
        resident_query: bool,
        load_scales: bool,
    ) -> Result<Option<PrefillBridge<'_>>, EngError> {
        let Weights::Gguf(weights) = &self.weights else {
            return Ok(None);
        };
        let Some((context, device)) = weights.resident_attention() else {
            return Ok(None);
        };
        let heads = self.heads(visit.attention);
        let prefix = format!("{layer}.attn");
        let output_name = format!("{prefix}.wo_ud.weight");
        // The device convolves, clips and normalizes K and V of whole tiles.
        let kv = Switch::PrefillKvPrep.on()
            && self.math.sconv_kernel_size == PrepShape::TAPS
            && heads.width == PrepShape::WIDTH;
        // Without a resident output projection, host fallback can reuse the logits scratch.
        let Some(projection) = weights
            .relative_attention_projection(&output_name, [self.hidden(), heads.q_channels()])?
        else {
            return Ok(None);
        };
        let (capacity, stride) = device.prefill_tile(
            context,
            visit.state_slot,
            Some(&projection),
            attention::prefill::projection_side(resident_query, kv),
        )?;
        if capacity < 2 {
            return Ok(None);
        }
        let scales = load_scales
            .then(|| self.prefill_query_scales(&prefix, heads))
            .transpose()?;
        Ok(Some(PrefillBridge {
            context,
            device,
            heads,
            visit,
            prefix,
            layer: layer.to_owned(),
            output_name,
            projection,
            capacity,
            stride,
            scales,
            resident_query,
            kv,
        }))
    }

    /// Returns `(query_heads, kv_heads, head_dim)` for `attention`.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn attention_head_dims(&self, attention: Attention) -> (usize, usize, usize) {
        let h = self.heads(attention);
        (h.query, h.kv, h.width)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn prefill_query_scales(
        &self,
        prefix: &str,
        heads: Heads,
    ) -> Result<[std::borrow::Cow<'_, [f32]>; 2], EngError> {
        Ok([
            self.weights
                .vec(&format!("{prefix}.q_l2_clip.scale"), heads.q_channels())?,
            self.weights.vec(
                &format!("{prefix}.rel_l2_clip.scale"),
                heads.query * self.math.d_rel,
            )?,
        ])
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn prefill_query_clip<'a>(
        &self,
        scales: &'a [std::borrow::Cow<'_, [f32]>; 2],
        attention: Attention,
    ) -> attention::prefill::QueryClip<'a> {
        attention::prefill::QueryClip {
            scales: scales.each_ref().map(AsRef::as_ref),
            limits: [
                self.math.qk_l2_clip_threshold,
                self.math.rel_l2_clip_threshold,
            ],
            log: self.math.log_scale(attention),
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn invalidate_device_attention(&self) {
        if let Weights::Gguf(weights) = &self.weights
            && let Some((_, attention)) = weights.resident_attention()
        {
            attention.invalidate();
        }
    }

    pub(super) fn kv_capacity(&self, attention: Attention) -> usize {
        match attention {
            Attention::Local => self.spec.sliding_window_size as usize,
            Attention::Global => self.context,
        }
    }

    pub(super) fn project_attention(
        &self,
        layer: &str,
        attention: Attention,
        inputs: &[Vec<f32>; 3],
    ) -> Result<AttentionProjection, EngError> {
        self.attention_requests(layer, attention, |calls| {
            self.weights
                .attention_projections(inputs.each_ref().map(Vec::as_slice), calls)
        })
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn prefill_attention_projections(
        &self,
        weights: &super::gguf_weights::GgufTextWeights,
        layer: &str,
        attention: Attention,
        inputs: &[[Vec<f32>; 3]],
        allow_q8_row_reuse: bool,
    ) -> Result<Option<Vec<AttentionProjection>>, EngError> {
        let refs: Vec<_> = inputs
            .iter()
            .map(|input| input.each_ref().map(Vec::as_slice))
            .collect();
        self.attention_requests(layer, attention, |calls| {
            weights.attention_projections_rows(&refs, calls, allow_q8_row_reuse)
        })
    }

    pub(super) fn attention_requests<R>(
        &self,
        layer: &str,
        attention: Attention,
        run: impl FnOnce([Option<Projection<'_>>; 8]) -> R,
    ) -> R {
        let heads = self.heads(attention);
        let dynamic = attention == Attention::Global;
        let taps = self.math.sconv_kernel_size * heads.kv;
        let requests = [
            ("wq_du.weight", 0, heads.q_channels()),
            ("wk_dv.weight", 1, heads.kv_channels()),
            ("wv_dv.weight", 2, heads.kv_channels()),
            ("wr_du.weight", 0, heads.query * self.math.d_rel),
            ("attn_sink_proj.weight", 0, heads.query),
            ("gate_attn.weight", 0, heads.q_channels()),
            ("k_sconv.weight_proj", 1, taps),
            ("v_sconv.weight_proj", 2, taps),
        ];
        let names = requests.map(|(suffix, _, _)| format!("{layer}.attn.{suffix}"));
        let calls = std::array::from_fn(|i| {
            let (_, input, rows) = requests[i];
            (i < 6 || dynamic).then_some(Projection {
                name: &names[i],
                input,
                rows,
            })
        });
        let _span = self.phase_span(Work::Projection);
        run(calls)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn local_query_channels(&self) -> usize {
        self.heads(Attention::Local).q_channels()
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn prefill_metal_attention_projections(
        &self,
        layer: &str,
        attention: Attention,
        inputs: &[[Vec<f32>; 3]],
    ) -> Result<Option<Vec<AttentionProjection>>, EngError> {
        let Some((metal, meta, bytes)) = self.weights.metal_ref() else {
            return Ok(None);
        };
        let refs: Vec<[&[f32]; 3]> = inputs
            .iter()
            .map(|input| input.each_ref().map(Vec::as_slice))
            .collect();
        self.attention_requests(layer, attention, |calls| {
            let reqs = calls.map(|c| c.map(|p| (p.input, p.name, p.rows)));
            metal.attention_projections_multi(meta, bytes, &refs, reqs)
        })
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn attention_metal_batch(
        &self,
        layer: &str,
        visit: LayerVisit,
        state: &mut VisitState,
        projections: Vec<AttentionProjection>,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        let Some((metal, meta, bytes)) = self.weights.metal_ref() else {
            return projections
                .into_iter()
                .map(|p| self.attention(layer, visit, state, p))
                .collect();
        };
        if !metal.has_relative_rings() {
            return projections
                .into_iter()
                .map(|p| self.attention(layer, visit, state, p))
                .collect();
        }
        let heads = self.heads(visit.attention);
        let prefix = format!("{layer}.attn");
        let output_name = format!("{prefix}.wo_ud.weight");
        let table_name = format!("{prefix}.rel_logits_proj.proj");
        let table = self
            .weights
            .vec(&table_name, self.math.d_rel * self.math.rel_extent)?;
        let first_pos = state.position;
        let prepared: Vec<PreparedAttention> = projections
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                let scale = self.math.query_scale(visit.attention, first_pos + i);
                self.prepare_attention(&prefix, heads, state, p, scale)
            })
            .collect::<Result<_, _>>()?;
        let rows: Vec<crate::family::step::inkling_metal::RelativeAttnInput<'_>> = prepared
            .iter()
            .map(|p| crate::family::step::inkling_metal::RelativeAttnInput {
                q: &p.q,
                k: &p.k,
                v: &p.v,
                relative: &p.relative,
                sinks: &p.sinks,
                gates: &p.gates,
            })
            .collect();
        let Some(raw_outs) = metal.relative_attention_prefill_batch(
            meta,
            bytes,
            visit.state_slot,
            first_pos,
            &table_name,
            &table,
            &output_name,
            self.hidden(),
            &rows,
        )?
        else {
            return Err(super::bad("Metal relative attention batch unavailable"));
        };
        let mut outputs = Vec::with_capacity(raw_outs.len());
        for raw in raw_outs {
            state.advance_metal_position();
            outputs.push(self.finish_attention(layer, state, &output_name, raw, true)?);
        }
        Ok(outputs)
    }

    pub(super) fn heads(&self, attention: Attention) -> Heads {
        let spec = &self.spec;
        let (query, kv, width) = match attention {
            Attention::Local => (
                spec.swa_num_attention_heads,
                spec.swa_num_key_value_heads,
                spec.swa_head_dim,
            ),
            Attention::Global => (
                spec.num_attention_heads,
                spec.num_key_value_heads,
                spec.head_dim,
            ),
        };
        Heads {
            query: query as usize,
            kv: kv as usize,
            width: width as usize,
        }
    }

    fn scale_channels(&self, x: &mut [f32], tensor: &str) -> Result<(), EngError> {
        let weights = self.weights.vec(tensor, x.len())?;
        for (x, weight) in x.iter_mut().zip(weights.iter()) {
            *x *= weight;
        }
        Ok(())
    }

    fn attention_plane(
        &self,
        attn: &str,
        plane: &str,
        [raw, coefficients]: [Vec<f32>; 2],
        heads: Heads,
        conv: &mut CausalConv,
    ) -> Result<Vec<f32>, EngError> {
        let taps = self.math.sconv_kernel_size;
        let _span = self.phase_span(Work::Convolution);
        let channels = heads.kv_channels();
        let (name, dynamic) = if coefficients.is_empty() {
            ("weight", None)
        } else {
            (
                "static_w",
                Some(DynamicTaps {
                    coefficients,
                    head_width: heads.width,
                }),
            )
        };
        let kernel = self
            .weights
            .vec(&format!("{attn}.{plane}_sconv.{name}"), taps * channels)?;
        Ok(conv.apply(raw, &kernel, taps, dynamic))
    }

    fn attend(
        &self,
        state: &VisitState,
        heads: Heads,
        q: &[f32],
        relative: &[f32],
        table: &[f32],
        sinks: &[f32],
    ) -> Vec<f32> {
        let mut output = vec![0.0; heads.q_channels()];
        let mut scores = vec![0.0; state.keys.len()];
        let scale = (heads.width as f32).sqrt().recip();
        let dims = self.math.d_rel;
        let extent = self.math.rel_extent;
        for (head, dst) in output.chunks_exact_mut(heads.width).enumerate() {
            let query = &q[head * heads.width..][..heads.width];
            let rel = &relative[head * dims..][..dims];
            let kv_offset = head / (heads.query / heads.kv) * heads.width;
            for (distance, (k, score)) in state.keys.iter().zip(&mut scores).enumerate() {
                let bias = if distance < extent {
                    table
                        .chunks_exact(extent)
                        .zip(rel)
                        .map(|(table, coefficient)| table[distance] * coefficient)
                        .sum()
                } else {
                    0.0
                };
                *score = scale * dot(query, &k[kv_offset..][..heads.width]) + bias;
            }
            let peak = scores.iter().copied().fold(sinks[head], f32::max);
            let mut sum = (sinks[head] - peak).exp();
            for (value, score) in state.values.iter().zip(&scores) {
                let mass = (score - peak).exp();
                sum += mass;
                for (out, v) in dst.iter_mut().zip(&value[kv_offset..][..heads.width]) {
                    *out += mass * v;
                }
            }
            for out in dst {
                *out /= sum;
            }
        }
        output
    }

    fn output_conv(
        &self,
        input: Vec<f32>,
        name: &str,
        state: &mut CausalConv,
    ) -> Result<Vec<f32>, EngError> {
        let taps = self.math.sconv_kernel_size;
        let _span = self.phase_span(Work::Convolution);
        let kernel = self.weights.vec(name, input.len() * taps)?;
        Ok(state.apply(input, &kernel, taps, None))
    }

    pub(super) fn mlp_conv(
        &self,
        input: Vec<f32>,
        layer: &str,
        state: &mut VisitState,
    ) -> Result<Vec<f32>, EngError> {
        self.output_conv(
            input,
            &format!("{layer}.mlp_sconv.weight"),
            &mut state.conv.mlp,
        )
    }
}

impl VisitState {
    #[cfg(test)]
    pub(super) fn bitwise_eq(&self, other: &Self) -> Result<(), String> {
        let eq_slice = |label: &str, a: &[f32], b: &[f32]| -> Result<(), String> {
            if a.len() != b.len() {
                return Err(format!("{label}: len {} != {}", a.len(), b.len()));
            }
            if let Some((i, (x, y))) = a
                .iter()
                .zip(b)
                .enumerate()
                .find(|(_, (x, y))| x.to_bits() != y.to_bits())
            {
                return Err(format!(
                    "{label}[{i}]: {x} ({:#010x}) != {y} ({:#010x})",
                    x.to_bits(),
                    y.to_bits()
                ));
            }
            Ok(())
        };
        let eq_deque =
            |label: &str, a: &VecDeque<Vec<f32>>, b: &VecDeque<Vec<f32>>| -> Result<(), String> {
                if a.len() != b.len() {
                    return Err(format!("{label}: rows {} != {}", a.len(), b.len()));
                }
                for (r, (ra, rb)) in a.iter().zip(b).enumerate() {
                    eq_slice(&format!("{label}[{r}]"), ra, rb)?;
                }
                Ok(())
            };
        if self.position != other.position {
            return Err(format!("position {} != {}", self.position, other.position));
        }
        if self.keys.len() != other.keys.len() {
            return Err(format!(
                "keys len {} != {}",
                self.keys.len(),
                other.keys.len()
            ));
        }
        for (r, (ka, kb)) in self.keys.iter().zip(&other.keys).enumerate() {
            eq_slice(&format!("keys[{r}]"), ka, kb)?;
        }
        if self.values.len() != other.values.len() {
            return Err(format!(
                "values len {} != {}",
                self.values.len(),
                other.values.len()
            ));
        }
        for (r, (va, vb)) in self.values.iter().zip(&other.values).enumerate() {
            eq_slice(&format!("values[{r}]"), va, vb)?;
        }
        eq_deque("conv.k", &self.conv.k.0, &other.conv.k.0)?;
        eq_deque("conv.v", &self.conv.v.0, &other.conv.v.0)?;
        eq_deque("conv.attn", &self.conv.attn.0, &other.conv.attn.0)?;
        eq_deque("conv.mlp", &self.conv.mlp.0, &other.conv.mlp.0)?;
        Ok(())
    }

    pub(super) fn position(&self) -> usize {
        self.position
    }

    /// Appends this visit's four short causal convolution histories (`k`, `v`, `attn`, `mlp`) in
    /// newest-first lag order, zero-padded to `past` rows per plane.
    pub(super) fn append_convs_le(
        &self,
        past: usize,
        kv_width: usize,
        hidden: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), EngError> {
        // Convolution histories stay materialized on host even when K/V planes live only in
        // device rings (`ring_only`), whereas `append_kv_planes_le` also requires host K/V rows.
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if self.resident {
            return Err(super::bad(
                "Inkling snapshot pack requires materialized host visit state",
            ));
        }
        let expected_rows = self.position.min(past);
        for (label, rows, width) in [
            ("conv.k", &self.conv.k.0, kv_width),
            ("conv.v", &self.conv.v.0, kv_width),
            ("conv.attn", &self.conv.attn.0, hidden),
            ("conv.mlp", &self.conv.mlp.0, hidden),
        ] {
            if rows.len() != expected_rows {
                return Err(super::bad(format!(
                    "Inkling snapshot {label} row count {} != expected {expected_rows}",
                    rows.len()
                )));
            }
            for row in rows {
                if row.len() != width {
                    return Err(super::bad(format!(
                        "Inkling snapshot {label} width {} != expected {width}",
                        row.len()
                    )));
                }
                for &val in row {
                    out.extend_from_slice(&val.to_le_bytes());
                }
            }
            if past > expected_rows {
                out.resize(out.len() + (past - expected_rows) * width * 4, 0);
            }
        }
        Ok(())
    }

    /// Appends this visit's K plane then V plane in canonical logical position order (oldest
    /// first) as contiguous little-endian `f32` bytes.
    pub(super) fn append_kv_planes_le(
        &self,
        expected_rows: usize,
        kv_width: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), EngError> {
        // Convolution histories stay materialized on host even when K/V planes live only in
        // device rings (`ring_only`), whereas `append_kv_planes_le` also requires host K/V rows.
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if self.resident {
            return Err(super::bad(
                "Inkling snapshot pack requires materialized host visit state",
            ));
        }
        for (label, deque) in [("keys", &self.keys), ("values", &self.values)] {
            if deque.len() != expected_rows {
                return Err(super::bad(format!(
                    "Inkling snapshot {label} row count {} != expected {expected_rows}",
                    deque.len()
                )));
            }
            for row in deque.iter().rev() {
                if row.len() != kv_width {
                    return Err(super::bad(format!(
                        "Inkling snapshot {label} width {} != expected {kv_width}",
                        row.len()
                    )));
                }
                for &val in row.iter() {
                    out.extend_from_slice(&val.to_le_bytes());
                }
            }
        }
        Ok(())
    }

    /// Reconstructs a materialized host [`VisitState`] bit-identically from canonical snapshot
    /// slices (`conv_bytes` newest-first padded to `past`; `key_bytes`/`value_bytes` oldest-first).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_snapshot_parts(
        position: usize,
        past: usize,
        kv_width: usize,
        hidden: usize,
        expected_rows: usize,
        conv_bytes: &[u8],
        key_bytes: &[u8],
        value_bytes: &[u8],
    ) -> Result<Self, EngError> {
        fn decode_rows(
            bytes: &[u8],
            rows: usize,
            width: usize,
            label: &str,
        ) -> Result<Vec<Vec<f32>>, EngError> {
            let row_bytes = width
                .checked_mul(4)
                .ok_or_else(|| super::bad("Inkling snapshot row size overflow"))?;
            let need = rows
                .checked_mul(row_bytes)
                .ok_or_else(|| super::bad("Inkling snapshot plane size overflow"))?;
            if bytes.len() != need {
                return Err(super::bad(format!(
                    "Inkling snapshot {label} bytes {} != expected {need}",
                    bytes.len()
                )));
            }
            let mut out = Vec::with_capacity(rows);
            for chunk in bytes.chunks_exact(row_bytes) {
                let mut row = Vec::with_capacity(width);
                for &word in chunk.as_chunks::<4>().0 {
                    row.push(f32::from_le_bytes(word));
                }
                out.push(row);
            }
            Ok(out)
        }

        let conv_widths = [kv_width, kv_width, hidden, hidden];
        let conv_need: usize = conv_widths
            .iter()
            .try_fold(0usize, |acc, &w| {
                acc.checked_add(past.checked_mul(w)?.checked_mul(4)?)
            })
            .ok_or_else(|| super::bad("Inkling snapshot conv size overflow"))?;
        if conv_bytes.len() != conv_need {
            return Err(super::bad(format!(
                "Inkling snapshot conv bytes {} != expected {conv_need}",
                conv_bytes.len()
            )));
        }
        let active_conv = position.min(past);
        let mut cursor = 0usize;
        let mut conv_planes = [
            VecDeque::new(),
            VecDeque::new(),
            VecDeque::new(),
            VecDeque::new(),
        ];
        for (slot, &w) in conv_widths.iter().enumerate() {
            let span = past * w * 4;
            let active_span = active_conv * w * 4;
            let rows = decode_rows(
                &conv_bytes[cursor..cursor + active_span],
                active_conv,
                w,
                "conv",
            )?;
            conv_planes[slot] = rows.into_iter().collect();
            cursor += span;
        }
        let [k, v, attn, mlp] = conv_planes;
        let keys_oldest = decode_rows(key_bytes, expected_rows, kv_width, "keys")?;
        let values_oldest = decode_rows(value_bytes, expected_rows, kv_width, "values")?;
        Ok(Self {
            keys: keys_oldest.into_iter().rev().map(Arc::new).collect(),
            values: values_oldest.into_iter().rev().map(Arc::new).collect(),
            position,
            conv: VisitConvs {
                k: CausalConv(k),
                v: CausalConv(v),
                attn: CausalConv(attn),
                mlp: CausalConv(mlp),
            },
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            resident: false,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            ring_only: false,
        })
    }

    /// Reconstructs a host [`VisitState`] carrying only convolution tails and `position` (leaving
    /// host K/V empty when K/V planes live natively in Metal or CUDA device rings).
    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    pub(super) fn from_snapshot_convs_only(
        position: usize,
        past: usize,
        kv_width: usize,
        hidden: usize,
        conv_bytes: &[u8],
        ring_only: bool,
    ) -> Result<Self, EngError> {
        let mut state =
            Self::from_snapshot_parts(position, past, kv_width, hidden, 0, conv_bytes, &[], &[])?;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            state.ring_only = ring_only;
        }
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        let _ = ring_only;
        Ok(state)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn conv_histories_raw(&self) -> [&VecDeque<Vec<f32>>; 4] {
        [
            &self.conv.k.0,
            &self.conv.v.0,
            &self.conv.attn.0,
            &self.conv.mlp.0,
        ]
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn set_conv_histories(&mut self, [k, v, attn, mlp]: [VecDeque<Vec<f32>>; 4]) {
        self.conv.k.0 = k;
        self.conv.v.0 = v;
        self.conv.attn.0 = attn;
        self.conv.mlp.0 = mlp;
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn kv_history(&self, position: usize) -> attention::History<'_> {
        attention::History {
            position,
            keys: &self.keys,
            values: &self.values,
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn is_resident(&self) -> bool {
        self.resident
    }

    /// The device committed the row at `position`; the host keeps the cursor only.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn advance_resident(&mut self) {
        self.keys.clear();
        self.values.clear();
        self.conv = VisitConvs::default();
        self.position += 1;
        self.resident = true;
        self.ring_only = false;
    }

    /// Whether the K/V rows exist only in the device ring.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn is_ring_only(&self) -> bool {
        self.ring_only
    }

    /// The device ring committed the K/V rows of the next `rows` positions; the host keeps
    /// none of the visit's rows and its convolution histories as they are.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn advance_ring(&mut self, rows: usize) {
        self.keys.clear();
        self.values.clear();
        self.position += rows;
        self.ring_only = true;
    }

    /// Adopts the ring's K/V rows read back from the device, oldest last as the ring yields
    /// them; the deques run newest first.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn adopt_ring(
        &mut self,
        (keys, values): (Vec<Vec<f32>>, Vec<Vec<f32>>),
        capacity: usize,
    ) {
        debug_assert!(self.ring_only && self.keys.is_empty() && !self.resident);
        self.keys = keys.into_iter().rev().map(Arc::new).collect();
        self.values = values.into_iter().rev().map(Arc::new).collect();
        self.keys.truncate(capacity);
        self.values.truncate(capacity);
        self.ring_only = false;
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn assign_convs(&mut self, convs: [VecDeque<Vec<f32>>; 4], past: usize, ring_only: bool) {
        let [k, v, attn, mlp] = convs;
        for (dst, mut src) in [
            &mut self.conv.k.0,
            &mut self.conv.v.0,
            &mut self.conv.attn.0,
            &mut self.conv.mlp.0,
        ]
        .into_iter()
        .zip([k, v, attn, mlp])
        {
            src.truncate(past);
            *dst = src;
        }
        self.resident = false;
        self.ring_only = ring_only;
    }

    /// Adopts rows read back from the device. When `kv` is `None`, adopts only the four
    /// convolution histories and leaves KV rows in device rings (`ring_only = position > 0`),
    /// avoiding unnecessary KV download/dequantization during native persistence.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    #[allow(clippy::type_complexity)]
    pub(super) fn adopt_resident(
        &mut self,
        kv: Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>,
        convs: [Vec<Vec<f32>>; 4],
        (past, capacity): (usize, usize),
    ) {
        debug_assert!(self.resident && self.keys.is_empty() && self.conv.k.0.is_empty());
        let ring_only = if let Some((keys, values)) = kv {
            self.keys = keys.into_iter().rev().map(Arc::new).collect();
            self.values = values.into_iter().rev().map(Arc::new).collect();
            self.keys.truncate(capacity);
            self.values.truncate(capacity);
            false
        } else {
            self.position > 0
        };
        self.assign_convs(convs.map(VecDeque::from), past, ring_only);
    }

    /// Adopts only the four causal convolution histories read back from the device, leaving the
    /// K/V rows ring-only on the GPU (`resident = false, ring_only = true`).
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn adopt_resident_convs(&mut self, convs: [Vec<Vec<f32>>; 4], past: usize) {
        debug_assert!(self.resident && self.keys.is_empty() && self.conv.k.0.is_empty());
        self.assign_convs(convs.map(VecDeque::from), past, true);
    }

    /// Restores a visit directly into ring-only GPU state at `position` with host conv histories.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn restore_ring_only(
        &mut self,
        position: usize,
        convs: [VecDeque<Vec<f32>>; 4],
        past: usize,
    ) {
        self.keys.clear();
        self.values.clear();
        self.position = position;
        self.assign_convs(convs, past, true);
    }

    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(super) fn resident_history_identity(&self) -> Option<std::sync::Weak<Vec<f32>>> {
        self.keys.front().map(Arc::downgrade)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn resident_conv_histories(&self) -> [&VecDeque<Vec<f32>>; 4] {
        [
            &self.conv.k.0,
            &self.conv.v.0,
            &self.conv.attn.0,
            &self.conv.mlp.0,
        ]
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn publish_resident_visit(
        &mut self,
        [raw_k, raw_v, k, v, attn, mlp]: [Vec<f32>; 6],
        (past, capacity): (usize, usize),
    ) {
        for (history, input) in [
            (&mut self.conv.k.0, raw_k),
            (&mut self.conv.v.0, raw_v),
            (&mut self.conv.attn.0, attn),
            (&mut self.conv.mlp.0, mlp),
        ] {
            history.push_front(input);
            history.truncate(past);
        }
        self.push(k, v, capacity);
    }

    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(super) fn shadow_rows(&self) -> Vec<&[f32]> {
        self.keys
            .iter()
            .chain(&self.values)
            .map(|v| v.as_slice())
            .chain(
                self.resident_conv_histories()
                    .into_iter()
                    .flat_map(|rows| rows.iter().map(Vec::as_slice)),
            )
            .collect()
    }

    /// `shadow_rows` by plane: keys, values, then the four convolution histories.
    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(super) fn shadow_planes(&self) -> [Vec<&[f32]>; 6] {
        fn owned(rows: &VecDeque<Arc<Vec<f32>>>) -> Vec<&[f32]> {
            rows.iter().map(|row| row.as_slice()).collect()
        }
        fn conv(rows: &VecDeque<Vec<f32>>) -> Vec<&[f32]> {
            rows.iter().map(Vec::as_slice).collect()
        }
        [
            owned(&self.keys),
            owned(&self.values),
            conv(&self.conv.k.0),
            conv(&self.conv.v.0),
            conv(&self.conv.attn.0),
            conv(&self.conv.mlp.0),
        ]
    }

    #[cfg(test)]
    pub(super) fn parity_fingerprint(&self) -> u64 {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut hash = DefaultHasher::new();
        self.position.hash(&mut hash);
        fn plane<'a>(rows: impl ExactSizeIterator<Item = &'a Vec<f32>>, hash: &mut DefaultHasher) {
            rows.len().hash(hash);
            for row in rows {
                row.len().hash(hash);
                for &value in row {
                    value.to_bits().hash(hash);
                }
            }
        }
        plane(self.keys.iter().map(Arc::as_ref), &mut hash);
        plane(self.values.iter().map(Arc::as_ref), &mut hash);
        for conv in [&self.conv.k, &self.conv.v, &self.conv.attn, &self.conv.mlp] {
            plane(conv.0.iter(), &mut hash);
        }
        hash.finish()
    }

    /// Quantitative twin of [`Self::parity_fingerprint`] for the trace: the position of the
    /// oldest kept row and, per row oldest first, the L2 norm and the maximum magnitude of its
    /// K and V rows. A visit whose rows only the device ring holds reports no rows.
    #[cfg(test)]
    pub(super) fn parity_row_stats(&self) -> (usize, Vec<[f32; 4]>) {
        fn stats(row: &[f32]) -> [f32; 2] {
            let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt();
            let max = row.iter().fold(0.0f32, |max, value| max.max(value.abs()));
            [norm, max]
        }
        let first = self.position.saturating_sub(self.keys.len());
        let rows = self
            .keys
            .iter()
            .rev()
            .zip(self.values.iter().rev())
            .map(|(key, value)| {
                let [key_norm, key_max] = stats(key);
                let [value_norm, value_max] = stats(value);
                [key_norm, key_max, value_norm, value_max]
            })
            .collect();
        (first, rows)
    }

    pub(super) fn checkpoint(&self, capacity: usize) -> VisitUndo {
        self.checkpoint_attention(capacity).with_mlp(self)
    }

    pub(super) fn checkpoint_attention(&self, capacity: usize) -> AttentionUndo {
        let evicted = if self.keys.len() == capacity {
            self.keys
                .back()
                .zip(self.values.back())
                .map(|(key, value)| [Arc::clone(key), Arc::clone(value)])
        } else {
            None
        };
        AttentionUndo {
            evicted,
            k: self.conv.k.clone(),
            v: self.conv.v.clone(),
            attn: self.conv.attn.clone(),
        }
    }

    pub(super) fn rewind(&mut self, undo: VisitUndo) {
        let AttentionUndo {
            evicted,
            k,
            v,
            attn,
        } = undo.attention;
        self.keys.pop_front();
        self.values.pop_front();
        if let Some([key, value]) = evicted {
            self.keys.push_back(key);
            self.values.push_back(value);
        }
        self.position -= 1;
        // A resident state has no host rows to undo; its first host consumer materializes.
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        debug_assert!(!self.resident && !self.ring_only);
        self.conv = VisitConvs {
            k,
            v,
            attn,
            mlp: undo.mlp,
        };
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn advance_metal_position(&mut self) {
        self.position += 1;
    }

    #[cfg(all(
        test,
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    ))]
    pub(super) fn set_metal_position_for_bench(&mut self, pos: usize) {
        self.position = pos;
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn metal_conv_tails(&self) -> [Vec<Vec<f32>>; 4] {
        [
            self.conv.k.0.iter().cloned().collect(),
            self.conv.v.0.iter().cloned().collect(),
            self.conv.attn.0.iter().cloned().collect(),
            self.conv.mlp.0.iter().cloned().collect(),
        ]
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn set_metal_conv_tails(&mut self, [k, v, attn, mlp]: [Vec<Vec<f32>>; 4]) {
        self.conv.k.0 = k.into();
        self.conv.v.0 = v.into();
        self.conv.attn.0 = attn.into();
        self.conv.mlp.0 = mlp.into();
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn replace_metal_kv_newest_first(
        &mut self,
        keys: Vec<Vec<f32>>,
        values: Vec<Vec<f32>>,
    ) {
        self.keys = keys.into_iter().map(Arc::new).collect();
        self.values = values.into_iter().map(Arc::new).collect();
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    #[allow(clippy::type_complexity)]
    pub(super) fn metal_kv_newest_first(
        &self,
    ) -> (&VecDeque<Arc<Vec<f32>>>, &VecDeque<Arc<Vec<f32>>>) {
        (&self.keys, &self.values)
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn clear_host_kv(&mut self) {
        self.keys.clear();
        self.values.clear();
    }

    fn push(&mut self, key: Vec<f32>, value: Vec<f32>, length: usize) {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        debug_assert!(
            !self.ring_only,
            "a host row joined rows only the device ring holds"
        );
        self.keys.push_front(Arc::new(key));
        self.values.push_front(Arc::new(value));
        self.keys.truncate(length);
        self.values.truncate(length);
        self.position += 1;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            self.resident = false;
        }
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(super) struct PrefillBridge<'a> {
    context: &'a crate::kernels::cuda::CudaContext,
    device: &'a attention::ResidentAttention,
    heads: Heads,
    visit: LayerVisit,
    prefix: String,
    layer: String,
    output_name: String,
    projection: attention::OutputProjection<'a>,
    capacity: usize,
    stride: usize,
    scales: Option<[std::borrow::Cow<'a, [f32]>; 2]>,
    resident_query: bool,
    kv: bool,
}

/// The MLP output convolution of a prompt visit on the device: the experts write their raw rows
/// into the admitted plane, one launch convolves every row, and the raw tail becomes the visit's
/// history.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl CpuForward {
    pub(super) fn admit_prompt_mlp_conv(
        &self,
        state: &VisitState,
        layer: &str,
        rows: usize,
    ) -> Result<Option<attention::prefill::PrefillConv>, EngError> {
        self.admit_prompt_mlp_conv_inner(state, layer, rows, false)
    }

    pub(super) fn admit_prompt_mlp_conv_external(
        &self,
        state: &VisitState,
        layer: &str,
        rows: usize,
    ) -> Result<Option<attention::prefill::PrefillConv>, EngError> {
        self.admit_prompt_mlp_conv_inner(state, layer, rows, true)
    }

    fn admit_prompt_mlp_conv_inner(
        &self,
        state: &VisitState,
        layer: &str,
        rows: usize,
        external_out: bool,
    ) -> Result<Option<attention::prefill::PrefillConv>, EngError> {
        if !Switch::PrefillResidentExpertConv.on() || self.math.sconv_kernel_size != 4 || rows < 2 {
            return Ok(None);
        }
        let Weights::Gguf(weights) = &self.weights else {
            return Ok(None);
        };
        let Some((context, device)) = weights.resident_attention() else {
            return Ok(None);
        };
        let width = self.hidden();
        let filter = self
            .weights
            .vec(&format!("{layer}.mlp_sconv.weight"), width * 4)?;
        if external_out {
            device.admit_prefill_conv_external(context, [rows, width], &state.conv.mlp.0, &filter)
        } else {
            device.admit_prefill_conv(context, [rows, width], &state.conv.mlp.0, &filter)
        }
    }

    /// Convolves the fully written expert plane, publishes its tail and returns the convolved
    /// rows in order.
    pub(super) fn finish_prompt_mlp_conv(
        &self,
        state: &mut VisitState,
        mut conv: attention::prefill::PrefillConv,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        let _span = self.phase_span(Work::Convolution);
        let (context, device) = self.prompt_conv_device()?;
        let rows = device.finish_prefill_expert_conv_rows(context, &mut conv)?;
        state.conv.mlp.0 = device.prefill_conv_tail(conv)?;
        Ok(rows)
    }

    /// Drains the unified attention stream once and publishes both visits' raw convolution tails.
    pub(super) fn publish_visit_conv_tails_on_stream(
        &self,
        state: &mut VisitState,
        attn_conv: attention::prefill::PrefillConv,
        mlp_conv: attention::prefill::PrefillConv,
    ) -> Result<(), EngError> {
        let (context, device) = self.prompt_conv_device()?;
        let (attn_tail, mlp_tail) =
            device.finish_prefill_conv_tails_on_stream(context, attn_conv, mlp_conv)?;
        state.conv.attn.0 = attn_tail;
        state.conv.mlp.0 = mlp_tail;
        Ok(())
    }

    fn prompt_conv_device(
        &self,
    ) -> Result<
        (
            &crate::kernels::cuda::CudaContext,
            &attention::ResidentAttention,
        ),
        EngError,
    > {
        match &self.weights {
            Weights::Gguf(weights) => weights.resident_attention(),
            _ => None,
        }
        .ok_or_else(|| super::bad("Inkling prompt convolution lost its CUDA attention"))
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(super) struct DeferredTile<'a> {
    pub(super) tile_first: usize,
    pub(super) count: usize,
    pub(super) coeffs: Option<crate::kernels::cuda::DeviceRange<'a>>,
    pub(super) side: crate::kernels::cuda::DeviceRange<'a>,
    pub(super) query_scales: crate::kernels::cuda::DeviceRange<'a>,
    pub(super) kv_history: crate::kernels::cuda::DeviceRange<'a>,
    pub(super) kv_weights: crate::kernels::cuda::DeviceRange<'a>,
    pub(super) shift_scratch: crate::kernels::cuda::DeviceRange<'a>,
    pub(super) conv_weights: crate::kernels::cuda::DeviceRange<'a>,
    pub(super) external_out: &'a crate::kernels::cuda::DeviceBuffer,
    pub(super) sticky_status: crate::kernels::cuda::DeviceRange<'a>,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl PrefillBridge<'_> {
    /// The projection outputs this bridge keeps on the device.
    pub(super) fn keep(&self) -> &'static [usize] {
        attention::prefill::projection_side(self.resident_query, self.kv)
    }

    pub(super) fn kv_enabled(&self) -> bool {
        self.kv
    }

    /// Consumes a device-resident attention projection tile across attention sub-tiles with zero
    /// host readback and zero host synchronization. Does not mutate `state`; the caller commits
    /// `state` atomically at chunk end after verifying sticky chunk statuses.
    pub(super) fn consume_deferred_tile(
        &self,
        forward: &CpuForward,
        state: &VisitState,
        kv_hist_len: &mut usize,
        tile: DeferredTile<'_>,
        conv: &mut attention::prefill::PrefillConv,
    ) -> Result<(), EngError> {
        if !self.kv || !self.resident_query {
            return Err(super::bad(
                "deferred Inkling attention tile requires device K/V preparation and resident queries",
            ));
        }
        if tile.count.checked_mul(self.stride) != Some(tile.side.bytes()) {
            return Err(super::bad(
                "incorrect Inkling device prefill projection tile extent",
            ));
        }
        let dynamic = tile.coeffs.is_some();
        if dynamic != (self.visit.attention == Attention::Global) {
            return Err(super::bad(
                "Inkling K/V preparation taps disagree with the visit's attention",
            ));
        }
        let coeff_stride = 2 * PrepShape::TAPS * self.heads.kv * size_of::<f32>();
        let query = attention::prefill::DeviceQueryClip {
            scales: tile.query_scales,
            limits: [
                forward.math.qk_l2_clip_threshold,
                forward.math.rel_l2_clip_threshold,
            ],
            log: forward.math.log_scale(self.visit.attention),
        };
        let _span = forward.phase_span(Work::DeviceAttention);
        for sub_first in (0..tile.count).step_by(self.capacity) {
            let sub_count = (tile.count - sub_first).min(self.capacity);
            let sub_side = tile
                .side
                .slice(sub_first * self.stride, sub_count * self.stride)?;
            let sub_coeffs = tile
                .coeffs
                .map(|c| c.slice(sub_first * coeff_stride, sub_count * coeff_stride))
                .transpose()?;
            let row_idx = tile.tile_first + sub_first;
            let sub_status = tile.sticky_status.slice(row_idx * 4, sub_count * 4)?;
            let pos = state.position() + row_idx;
            self.device.step_prefill_conv_deferred(
                self.context,
                self.visit.state_slot,
                attention::prefill::DeferredAttnTile {
                    count: sub_count,
                    side: sub_side,
                    query,
                    kv: attention::prefill::DeviceKvPrep {
                        kv_heads: self.heads.kv,
                        history_len: *kv_hist_len,
                        history: tile.kv_history,
                        weights: tile.kv_weights,
                        coefficients: sub_coeffs,
                        shift_scratch: tile.shift_scratch,
                        limit: forward.math.qk_l2_clip_threshold,
                        eps: forward.math.rms_norm_eps,
                    },
                    history: state.kv_history(pos),
                    projection: &self.projection,
                    conv_weights: tile.conv_weights,
                    external_out: tile.external_out,
                    sticky_status: sub_status,
                },
                conv,
            )?;
            *kv_hist_len = (*kv_hist_len + sub_count).min(PrepShape::TAPS - 1);
        }
        Ok(())
    }

    /// The most rows one attention tile takes.
    pub(super) fn tile_capacity(&self) -> usize {
        self.capacity
    }

    pub(super) fn admit_conv(
        &self,
        forward: &CpuForward,
        state: &VisitState,
        rows: usize,
    ) -> Result<Option<attention::prefill::PrefillConv>, EngError> {
        self.admit_conv_inner(forward, state, rows, false)
    }

    pub(super) fn admit_conv_external(
        &self,
        forward: &CpuForward,
        state: &VisitState,
        rows: usize,
    ) -> Result<Option<attention::prefill::PrefillConv>, EngError> {
        self.admit_conv_inner(forward, state, rows, true)
    }

    fn admit_conv_inner(
        &self,
        forward: &CpuForward,
        state: &VisitState,
        rows: usize,
        external_out: bool,
    ) -> Result<Option<attention::prefill::PrefillConv>, EngError> {
        if !Switch::PrefillOutputConv.on() || forward.math.sconv_kernel_size != 4 {
            return Ok(None);
        }
        let width = forward.hidden();
        let filter = forward
            .weights
            .vec(&format!("{}.attn_sconv.weight", self.layer), width * 4)?;
        if external_out {
            self.device.admit_prefill_conv_external(
                self.context,
                [rows, width],
                &state.conv.attn.0,
                &filter,
            )
        } else {
            self.device
                .admit_prefill_conv(self.context, [rows, width], &state.conv.attn.0, &filter)
        }
    }

    /// The device K/V preparation of one sub-tile: the visit's raw history and weights, and the
    /// dynamic taps of each row when the visit has them.
    fn kv_prep<'s>(
        &'s self,
        forward: &'s CpuForward,
        state: &'s VisitState,
        coefficients: Vec<f32>,
        read_rows: bool,
    ) -> Result<attention::prefill::KvPrep<'s>, EngError> {
        let heads = self.heads;
        let channels = heads.kv_channels();
        let taps = forward.math.sconv_kernel_size;
        // The host convolution's rule: per-row taps were projected exactly when they are dynamic,
        // and only global visits project them.
        let dynamic = !coefficients.is_empty();
        if dynamic != (self.visit.attention == Attention::Global) {
            return Err(super::bad(
                "Inkling K/V preparation taps disagree with the visit's attention",
            ));
        }
        let name = if dynamic { "static_w" } else { "weight" };
        let [k, v] = ["k", "v"].map(|plane| {
            forward.weights.vec(
                &format!("{}.{plane}_sconv.{name}", self.prefix),
                taps * channels,
            )
        });
        let coefficients = dynamic.then_some(coefficients);
        Ok(attention::prefill::KvPrep {
            kv_heads: heads.kv,
            history: [&state.conv.k.0, &state.conv.v.0],
            weights: [k?, v?],
            coefficients,
            limit: forward.math.qk_l2_clip_threshold,
            eps: forward.math.rms_norm_eps,
            read_rows,
            prepared: std::cell::Cell::new(None),
        })
    }

    pub(super) fn publish_conv_tail(
        &self,
        state: &mut VisitState,
        conv: attention::prefill::PrefillConv,
    ) -> Result<(), EngError> {
        state.conv.attn.0 = self.device.prefill_conv_tail(conv)?;
        static USED: std::sync::Once = std::sync::Once::new();
        USED.call_once(|| {
            eprintln!("Inkling CUDA used prefill output convolution and published only raw tail")
        });
        Ok(())
    }

    pub(super) fn consume(
        &self,
        forward: &CpuForward,
        state: &mut VisitState,
        host: Vec<AttentionProjection>,
        range: crate::kernels::cuda::DeviceRange<'_>,
        conv: Option<(&mut attention::prefill::PrefillConv, bool)>,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        self.consume_inner(forward, state, host, range, conv, None)
    }

    /// Like [`Self::consume`], writing the convolved attention rows directly into `external_out`
    /// (e.g. `Core::mix_out`) with no host readback.
    pub(super) fn consume_into(
        &self,
        forward: &CpuForward,
        state: &mut VisitState,
        host: Vec<AttentionProjection>,
        range: crate::kernels::cuda::DeviceRange<'_>,
        conv: &mut attention::prefill::PrefillConv,
        external_out: &crate::kernels::cuda::DeviceBuffer,
    ) -> Result<(), EngError> {
        let out = self.consume_inner(
            forward,
            state,
            host,
            range,
            Some((conv, false)),
            Some(external_out),
        )?;
        if !out.is_empty() {
            return Err(super::bad("unexpected unified walk attention readback"));
        }
        Ok(())
    }

    fn consume_inner(
        &self,
        forward: &CpuForward,
        state: &mut VisitState,
        host: Vec<AttentionProjection>,
        range: crate::kernels::cuda::DeviceRange<'_>,
        mut conv: Option<(&mut attention::prefill::PrefillConv, bool)>,
        external_out: Option<&crate::kernels::cuda::DeviceBuffer>,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        let query = self
            .scales
            .as_ref()
            .map(|scales| forward.prefill_query_clip(scales, self.visit.attention));
        let stride = self.stride;
        let count = host.len();
        if count.checked_mul(stride) != Some(range.bytes()) {
            return Err(super::bad(
                "incorrect Inkling device prefill projection tile extent",
            ));
        }
        let mut host = host.into_iter();
        let mut output = Vec::with_capacity(count);
        // Keep the controller's original tile size. An attention sub-tile is
        // just a contiguous slice of the borrowed sidecar, with no new copy.
        for first in (0..count).step_by(self.capacity) {
            let count = (count - first).min(self.capacity);
            let sub = range
                .buffer()
                .range(range.offset() + first * stride, count * stride)?;
            output.extend(self.consume_rows(
                forward,
                state,
                host.by_ref().take(count),
                attention::prefill::Sidecar {
                    range: sub,
                    query,
                    kv: None,
                },
                conv.as_mut().map(|(conv, read)| (&mut **conv, *read)),
                external_out,
            )?);
        }
        Ok(output)
    }

    fn consume_rows(
        &self,
        forward: &CpuForward,
        state: &mut VisitState,
        host: impl Iterator<Item = AttentionProjection>,
        side: attention::prefill::Sidecar<'_>,
        conv: Option<(&mut attention::prefill::PrefillConv, bool)>,
        external_out: Option<&crate::kernels::cuda::DeviceBuffer>,
    ) -> Result<Vec<Vec<f32>>, EngError> {
        let resident_query = side.query.is_some();
        let status_only = matches!(conv, Some((_, false)));
        // A device prompt visit leaves the K/V it prepares in the ring alone; every other
        // consumer adopts them as host rows.
        let ring_only = status_only && self.kv;
        if state.is_ring_only() && !ring_only {
            return Err(super::bad(
                "Inkling host attention rows reached a visit whose K/V only the ring holds",
            ));
        }
        let mut prepared = Vec::new();
        let mut coefficients = Vec::new();
        let first = state.position();
        for (i, p) in host.enumerate() {
            let query = (
                resident_query,
                forward.math.query_scale(self.visit.attention, first + i),
            );
            prepared.push(if self.kv {
                coefficients.extend(p[6].iter().chain(&p[7]));
                forward.prepare_attention_query(&self.prefix, self.heads, p, query)?
            } else {
                forward.prepare_attention_row(&self.prefix, self.heads, state, p, query)?
            });
        }
        let kv = self
            .kv
            .then(|| self.kv_prep(forward, state, coefficients, !ring_only))
            .transpose()?;
        let side = attention::prefill::Sidecar {
            kv: kv.as_ref(),
            ..side
        };
        let rows: Vec<_> = prepared.iter().map(PreparedAttention::device_row).collect();
        let convolved = conv.is_some();
        let values = {
            let _span = forward.phase_span(Work::DeviceAttention);
            let history = attention::History {
                position: state.position,
                keys: &state.keys,
                values: &state.values,
            };
            // Finish consuming the sidecar before the next tile can overwrite it.
            if let Some((conv, read_convolved)) = conv {
                if let Some(external) = external_out {
                    self.device.step_prefill_conv_into(
                        self.context,
                        self.visit.state_slot,
                        (&rows, Some(side)),
                        history,
                        &self.projection,
                        (conv, external),
                    )?;
                    Vec::new()
                } else {
                    self.device.step_prefill_conv(
                        self.context,
                        self.visit.state_slot,
                        (&rows, Some(side)),
                        history,
                        &self.projection,
                        (conv, read_convolved),
                    )?
                }
            } else {
                self.device.step_prefill(
                    self.context,
                    self.visit.state_slot,
                    (&rows, Some(side)),
                    history,
                    Some(&self.projection),
                )?
            }
        };
        drop(rows);
        if let Some(kv) = kv {
            let device = kv
                .prepared
                .into_inner()
                .ok_or_else(|| super::bad("missing CUDA K/V preparation readback"))?;
            for (row, [k, v]) in prepared.iter_mut().zip(device.rows) {
                (row.k, row.v) = (k, v);
            }
            let taps = forward.math.sconv_kernel_size;
            for [k, v] in device.raw_tail {
                state.conv.k.remember(k, taps);
                state.conv.v.remember(v, taps);
            }
        }
        // Publish the cursor or the prepared host K/V after the device status and output have
        // passed validation.
        if ring_only {
            state.advance_ring(prepared.len());
            return Ok(values);
        }
        let capacity = forward.kv_capacity(self.visit.attention);
        if status_only {
            for row in prepared {
                state.push(row.k, row.v, capacity);
            }
            return Ok(values);
        }
        prepared
            .into_iter()
            .zip(values)
            .map(|(prepared, out)| {
                state.push(prepared.k, prepared.v, capacity);
                if convolved {
                    Ok(out)
                } else {
                    forward.finish_attention(&self.layer, state, &self.output_name, out, true)
                }
            })
            .collect()
    }
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(super) fn note_resident_queries(chained: bool) {
    static PLAIN: std::sync::Once = std::sync::Once::new();
    static CHAINED: std::sync::Once = std::sync::Once::new();
    let (receipt, path) = if chained {
        (&CHAINED, "chained")
    } else {
        (&PLAIN, "plain")
    };
    receipt.call_once(|| {
        eprintln!(
            "Inkling CUDA kept {path} prefill attention Q, relative, sinks and gates resident"
        )
    });
}

/// Multiplies every value by `scale`; a scale of exactly 1 leaves the rows alone.
fn scale_rows(rows: &mut [f32], scale: f32) {
    if scale != 1.0 {
        for value in rows {
            *value *= scale;
        }
    }
}

pub(super) fn clip_rows(rows: &mut [f32], width: usize, limit: f32) {
    for row in rows.chunks_exact_mut(width) {
        let scale = (limit / (dot(row, row).sqrt() + 1e-6)).min(1.0);
        for value in row {
            *value *= scale;
        }
    }
}

#[test]
fn causal_conv_uses_per_visit_history_and_native_tap_order() {
    let mut first = CausalConv::default();
    let mut second = CausalConv::default();
    let weights = [2.0, 3.0];
    let root = 3.0_f32.sqrt();
    assert!((first.apply(vec![4.0], &weights, 2, None)[0] - 16.0 / root).abs() < 1e-6);
    assert!((second.apply(vec![5.0], &weights, 2, None)[0] - 20.0 / root).abs() < 1e-6);
    assert!((first.apply(vec![5.0], &weights, 2, None)[0] - 28.0 / root).abs() < 1e-6);
    let dynamic = |coefficients| {
        Some(DynamicTaps {
            coefficients,
            head_width: 1,
        })
    };
    let mut full = CausalConv::default();
    full.apply(vec![4.0], &[3.0, 2.0], 2, dynamic(vec![1.0, 2.0]));
    let actual = full.apply(vec![5.0], &[3.0, 2.0], 2, dynamic(vec![1.0, 2.0]));
    assert!((actual[0] - 41.0 / 5.0_f32.sqrt()).abs() < 2e-6);
}

#[test]
fn sub_tiles_carry_the_history_one_tile_would_leave() {
    // The device returns each sub-tile's last raw rows, at most `taps - 1`, oldest first.
    let taps = 4;
    let rows: Vec<Vec<f32>> = (0..7).map(|i| vec![i as f32, -(i as f32)]).collect();
    for prior in 0..taps {
        let mut whole = CausalConv::default();
        for row in &rows[..prior] {
            whole.apply(row.clone(), &[0.5; 8], taps, None);
        }
        let start = whole.clone();
        for row in &rows[prior..] {
            whole.apply(row.clone(), &[0.5; 8], taps, None);
        }
        for split in [vec![7 - prior], vec![1, 6 - prior], vec![2, 1, 4 - prior]] {
            let mut carried = start.clone();
            let mut first = prior;
            for count in split {
                let tile = &rows[first..first + count];
                for raw in &tile[count - count.min(taps - 1)..] {
                    carried.remember(raw.clone(), taps);
                }
                first += count;
            }
            assert_eq!(carried, whole, "prior {prior}");
        }
    }
}

#[test]
fn rewind_restores_both_evicted_kv_planes_and_every_convolution() {
    fn advance(visit: &mut VisitState, value: f32, limit: usize) {
        let convs = &mut visit.conv;
        for (phase, conv) in [&mut convs.k, &mut convs.v, &mut convs.attn, &mut convs.mlp]
            .into_iter()
            .enumerate()
        {
            conv.apply(vec![value + phase as f32], &[0.1; 3], 3, None);
        }
        visit.push(vec![value], vec![-value], limit);
    }

    let mut visits = [VisitState::default(), VisitState::default()];
    let limits = [2, 5];
    for (index, (visit, limit)) in visits.iter_mut().zip(limits).enumerate() {
        for row in 0..3 {
            advance(visit, (index * 10 + row) as f32, limit);
        }
    }
    let committed = visits.clone();
    let mut journal = Vec::new();
    for row in 3..6 {
        let mut undo = Vec::new();
        for (index, (visit, limit)) in visits.iter_mut().zip(limits).enumerate() {
            undo.push(visit.checkpoint(limit));
            advance(visit, (index * 10 + row) as f32, limit);
        }
        journal.push(undo);
    }
    for undo in journal.into_iter().rev() {
        for (visit, undo) in visits.iter_mut().zip(undo) {
            visit.rewind(undo);
        }
    }
    assert_eq!(visits, committed);
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
#[test]
fn conv_pack_allows_ring_only_host_histories_and_rejects_resident_visits() {
    let past = 3usize;
    let kv_width = 2usize;
    let hidden = 4usize;
    let conv_len = past * (kv_width * 2 + hidden * 2) * 4;
    let conv_bytes: Vec<u8> = (0..(conv_len / 4))
        .flat_map(|i| ((i as f32) * 0.25 - 1.5).to_le_bytes())
        .collect();

    let mut visit =
        VisitState::from_snapshot_convs_only(5, past, kv_width, hidden, &conv_bytes, true)
            .expect("restore convs with ring_only=true");
    assert!(visit.is_ring_only());
    assert!(!visit.is_resident());

    let mut packed_convs = Vec::new();
    visit
        .append_convs_le(past, kv_width, hidden, &mut packed_convs)
        .expect("ring_only state must pack materialized host conv histories");
    assert_eq!(packed_convs, conv_bytes);

    let mut kv_only = Vec::new();
    assert!(
        visit
            .append_kv_planes_le(5, kv_width, &mut kv_only)
            .is_err(),
        "ring_only state without host KV rows must reject append_kv_planes_le"
    );

    visit.advance_resident();
    assert!(visit.is_resident());
    let mut resident_convs = Vec::new();
    assert!(
        visit
            .append_convs_le(past, kv_width, hidden, &mut resident_convs)
            .is_err(),
        "resident visit must fail closed before conv histories materialize"
    );

    let mk_plane = |width: usize, base: f32| -> Vec<Vec<f32>> {
        (0..past)
            .map(|r| {
                (0..width)
                    .map(|c| base + (r * 10 + c) as f32 * 0.1)
                    .collect()
            })
            .collect()
    };
    let k = mk_plane(kv_width, 1.0);
    let v = mk_plane(kv_width, 2.0);
    let attn = mk_plane(hidden, 3.0);
    let mlp = mk_plane(hidden, 4.0);
    visit.adopt_resident(
        None,
        [k.clone(), v.clone(), attn.clone(), mlp.clone()],
        (past, 8),
    );
    assert!(!visit.is_resident());
    assert!(visit.is_ring_only());

    let mut adopted_convs = Vec::new();
    visit
        .append_convs_le(past, kv_width, hidden, &mut adopted_convs)
        .expect("adopt_resident(None, ..) must pack materialized conv histories");
    let expected: Vec<u8> = k
        .iter()
        .chain(v.iter())
        .chain(attn.iter())
        .chain(mlp.iter())
        .flat_map(|row| row.iter().flat_map(|val| val.to_le_bytes()))
        .collect();
    assert_eq!(adopted_convs, expected);
}
