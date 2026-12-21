//! Single-sequence native text decoding for the released fixed-loop checkpoint.
use super::{
    CORE_START, EXPERTS, HIDDEN, InklingExpertSource, InklingRoutes, LayerVisit, MAX_CONTEXT,
    PREFILL_ROWS_ENV, TOP_K,
    attention::InklingAttentionState,
    dense::DenseWeights,
    gguf, gguf_mlx, is_local,
    mlx::{MlxExpertCache, MlxExpertCacheStats},
    requested_prefill_rows,
    sconv::{InklingConvState, InklingConvStream, InklingConvTaps},
    timing::{self, measure},
    visits,
};
use crate::{
    EngError,
    kernels::MlxKernels,
    tensor::{Dtype, Tensor},
};
use half::bf16;
use std::{ffi::OsStr, path::Path, sync::Arc};

const VOCAB: usize = 200_058;
type Row = Vec<f32>;

fn invalid() -> EngError {
    EngError::Checkpoint("Inkling text tensor geometry differs from the released checkpoint".into())
}

fn inv_rms(row: &[f32]) -> f32 {
    (row.iter().map(|x| x * x).sum::<f32>() / row.len() as f32 + 1e-6)
        .sqrt()
        .recip()
}

fn rounded(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn normalize(row: &[f32], weight: &[f32]) -> Result<Row, EngError> {
    if row.len() != HIDDEN || weight.len() != HIDDEN {
        return Err(invalid());
    }
    let scale = inv_rms(row);
    Ok(row
        .iter()
        .zip(weight)
        .map(|(v, w)| rounded(v * scale * w))
        .collect())
}

/// AttnRes scores and mixes normalized block values, separately for each learned query.
fn mix(blocks: &[Row], query: &[f32]) -> Result<Row, EngError> {
    if blocks.is_empty() || query.len() != HIDDEN || blocks.iter().any(|b| b.len() != HIDDEN) {
        return Err(invalid());
    }
    let scales: Vec<_> = blocks.iter().map(|b| inv_rms(b)).collect();
    let scores: Vec<_> = blocks
        .iter()
        .zip(&scales)
        .map(|(b, r)| {
            b.iter().zip(query).map(|(x, q)| x * q).sum::<f32>() * r / (HIDDEN as f32).sqrt()
        })
        .collect();
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
    let sum: f32 = weights.iter().sum();
    let mut out = vec![0.; HIDDEN];
    for ((block, scale), weight) in blocks.iter().zip(scales).zip(weights) {
        let coefficient = weight / sum * scale;
        for (dst, x) in out.iter_mut().zip(block) {
            *dst = coefficient.mul_add(*x, *dst);
        }
    }
    Ok(out)
}

fn blend(
    dense: &mut DenseWeights,
    prefix: &str,
    dest: &[f32],
    msg: &[f32],
    projection_ns: Option<&mut u128>,
) -> Result<Row, EngError> {
    let mut pair = Vec::with_capacity(2 * HIDDEN);
    for row in [dest, msg] {
        let inv = inv_rms(row);
        pair.extend(row.iter().map(|v| rounded(v * inv)));
    }
    let (gain, forget) = measure(projection_ns, || {
        let mut hidden = dense.matvec(&format!("{prefix}.down_weight"), &pair)?;
        hidden.iter_mut().for_each(|x| *x = rounded(*x));
        let gain = dense.matvec(&format!("{prefix}.gain_weight"), &hidden)?;
        let forget = dense.matvec(&format!("{prefix}.forget_weight"), &hidden)?;
        Ok::<_, EngError>((gain, forget))
    })?;
    if gain.len() != HIDDEN || forget.len() != HIDDEN {
        return Err(invalid());
    }
    Ok((0..HIDDEN)
        .map(|i| (1. - forget[i].tanh()) * dest[i] + gain[i].tanh() * msg[i])
        .collect())
}

fn conv(
    dense: &mut DenseWeights,
    state: &mut InklingConvState,
    prefix: &str,
    visit: usize,
    stream: InklingConvStream,
    row: &[bf16],
) -> Result<Row, EngError> {
    let taps = dense.bf16(&format!("{prefix}.weight"))?;
    let mut out = vec![bf16::ZERO; HIDDEN];
    state.step(visit, stream, row, InklingConvTaps::Static(&taps), &mut out)?;
    Ok(out.into_iter().map(bf16::to_f32).collect())
}

struct PrefillRow {
    blocks: Vec<Row>,
    prelude: Vec<Row>,
    bank: Vec<Row>,
}

enum Experts {
    Mlx {
        metal: Box<MlxKernels>,
        cache: Box<MlxExpertCache>,
    },
    GgufReference(Arc<gguf::Weights>),
    GgufMlx(Box<gguf_mlx::Experts>),
}

#[derive(Default, serde::Serialize)]
struct CpuTimings {
    embedding_ns: u128,
    attention_ns: u128,
    attention_projections_ns: u128,
    controller_projections_ns: u128,
    router_ns: u128,
    head_projection_ns: u128,
}

pub struct Decoder {
    dense: DenseWeights,
    experts: Experts,
    conv: InklingConvState,
    attention: InklingAttentionState,
    position: u32,
    context: u32,
    failed: bool,
    prefill_rows: usize,
    timing: Option<CpuTimings>,
}

impl Decoder {
    pub fn open(dir: &Path, context: u32) -> Result<Self, EngError> {
        let requested = std::env::var_os(PREFILL_ROWS_ENV);
        Self::open_with_prefill_rows(dir, context, requested.as_deref())
    }

    fn open_with_prefill_rows(
        dir: &Path,
        context: u32,
        requested: Option<&OsStr>,
    ) -> Result<Self, EngError> {
        if !(1..=MAX_CONTEXT).contains(&context) {
            return Err(EngError::BadRequest("Invalid Inkling context limit".into()));
        }
        let bytes = super::cache_budget(dir, context)?;
        let source = Arc::new(InklingExpertSource::open(dir)?);
        let metal = MlxKernels::try_new()?;
        let mut experts = MlxExpertCache::new(&metal, source, bytes);
        let requested = requested_prefill_rows(requested, context);
        let prefill_rows = experts.configure_prefill(requested)?;
        let cache_policy = if super::file_cache_only() {
            experts.disable_retention();
            "file_cache_only"
        } else {
            experts.enable_pressure_adaptation();
            "packed_host_lru"
        };
        eprintln!(
            "Inkling 2 Mini: prefill_rows={prefill_rows} requested_prefill_rows={requested} expert_cache_policy={cache_policy} expert_cache_capacity_bytes={}",
            experts.capacity_bytes()
        );
        Ok(Self {
            dense: DenseWeights::open(dir)?,
            experts: Experts::Mlx {
                metal: Box::new(metal),
                cache: Box::new(experts),
            },
            conv: Default::default(),
            attention: Default::default(),
            position: 0,
            context,
            failed: false,
            prefill_rows,
            timing: timing::enabled().then(CpuTimings::default),
        })
    }
    /// Opens the portable GGUF projections in the common text graph for parity checks.
    /// Uses bounded host reads and a single token row per visit.
    pub fn open_gguf_reference(path: &Path, context: u32) -> Result<Self, EngError> {
        Self::open_gguf(path, context, false)
    }

    /// Opens the experimental GGUF Metal expert path in the shared text graph.
    pub fn open_gguf_native(path: &Path, context: u32) -> Result<Self, EngError> {
        Self::open_gguf(path, context, true)
    }

    fn open_gguf(path: &Path, context: u32, native: bool) -> Result<Self, EngError> {
        let map_dense = gguf::dense_mapping_enabled(native);
        Self::open_gguf_with_dense_mapping(
            path,
            context,
            native,
            map_dense,
            super::dense::attention_cpu_workers(),
        )
    }

    fn open_gguf_with_dense_mapping(
        path: &Path,
        context: u32,
        native: bool,
        map_dense: bool,
        attention_workers: usize,
    ) -> Result<Self, EngError> {
        if !(1..=MAX_CONTEXT).contains(&context) {
            return Err(EngError::BadRequest("Invalid Inkling context limit".into()));
        }
        let state = super::state_plan(context)?;
        let scratch = if native {
            gguf::native_scratch_bytes(attention_workers)
        } else {
            gguf::projection_scratch_bytes(attention_workers)
        };
        let charges = super::base_charges(0, scratch, &state);
        let headroom = super::device_budget(true, super::GGUF_SMALL_WORKING_SET, &charges)?
            .map_or(Ok(0), |device| {
                super::working_set_remaining(device, &charges)
            })?;
        if attention_workers > 1 {
            eprintln!(
                "Inkling 2 Mini GGUF: attention_cpu_workers={attention_workers} planned_scratch_bytes={scratch}"
            );
        }
        let source = Arc::new(gguf::Weights::open(path)?);
        let mapping_budget = if map_dense { headroom } else { 0 };
        let (dense, mapped_bytes) = DenseWeights::from_gguf_with_mapping(
            Arc::clone(&source),
            mapping_budget,
            attention_workers,
        )?;
        let headroom = headroom - mapped_bytes;
        if map_dense {
            eprintln!(
                "Inkling 2 Mini GGUF: mapped_dense_budget_bytes={mapped_bytes} remaining_expert_budget_bytes={headroom}"
            );
        }
        let experts = if native {
            let headroom = usize::try_from(headroom).map_err(|_| super::staging_overflow())?;
            Experts::GgufMlx(Box::new(gguf_mlx::Experts::open(source, headroom)?))
        } else {
            Experts::GgufReference(source)
        };
        Ok(Self {
            dense,
            experts,
            conv: Default::default(),
            attention: Default::default(),
            position: 0,
            context,
            failed: false,
            prefill_rows: 1,
            timing: timing::enabled().then(CpuTimings::default),
        })
    }

    pub(super) fn dense_io_snapshot(&self) -> super::timing::DenseIoStats {
        self.dense.io_snapshot()
    }

    pub fn expert_cache_stats(&self) -> MlxExpertCacheStats {
        match &self.experts {
            Experts::Mlx { cache, .. } => cache.stats(),
            Experts::GgufReference(_) => MlxExpertCacheStats::default(),
            Experts::GgufMlx(cache) => cache.stats(),
        }
    }

    pub(super) fn gguf_metal_memory_stats(&self) -> Option<crate::kernels::MemoryStats> {
        match &self.experts {
            Experts::GgufMlx(cache) => cache.memory_stats(),
            _ => None,
        }
    }

    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn mlx_active_bytes(&self) -> u64 {
        match &self.experts {
            Experts::Mlx { metal, .. } => metal.memory_stats().ok().map_or(0, |s| s.active),
            Experts::GgufMlx(cache) => cache.memory_stats().map_or(0, |s| s.active),
            Experts::GgufReference(_) => 0,
        }
    }

    pub(super) fn report_component_timings(&mut self, phase: &str) {
        let Some(cpu) = &mut self.timing else {
            return;
        };
        let experts = match &mut self.experts {
            Experts::Mlx { cache, .. } => serde_json::json!(cache.take_component_timings()),
            Experts::GgufMlx(cache) => {
                cache.report_projections(phase);
                serde_json::json!(cache.take_component_timings())
            }
            Experts::GgufReference(_) => serde_json::Value::Null,
        };
        eprintln!(
            "inkling_components {}",
            serde_json::json!({
                "phase": phase,
                "cpu": std::mem::take(cpu),
                "experts": experts,
            })
        );
    }

    pub fn reset(&mut self) {
        if let Experts::Mlx { cache, .. } = &mut self.experts {
            cache.refresh_pressure();
        }
        self.conv = Default::default();
        self.attention = Default::default();
        self.position = 0;
        self.failed = false;
    }

    pub(crate) fn state_layout(
        context: u32,
    ) -> Result<crate::family::step::layout::StepStateLayout, EngError> {
        use crate::family::{
            kv_format::{KvFormat, KvRowShape},
            step::layout::{AttentionSpec, PositionEncoding, SlidingWindow, StepStateLayout},
        };
        let mut builder = StepStateLayout::builder(context as usize)
            .extra_fixed_bytes(InklingConvState::STATE_BYTES)
            .position_encoding(PositionEncoding::Relative);
        let row_shape = KvRowShape {
            heads_kv: super::KV_HEADS,
            head_dim: super::HEAD_DIM,
        };
        for visit in visits() {
            let sliding = is_local(visit.weight_layer)
                .then(|| SlidingWindow::new(super::WINDOW as usize, 0, super::WINDOW as usize))
                .transpose()?;
            builder =
                builder.push_attention(AttentionSpec::uniform(KvFormat::Bf16, row_shape, sliding));
        }
        builder.finalize()
    }

    pub(crate) fn export_state_snapshot(
        &self,
        shape: &crate::family::step::snapshot::SnapshotShape,
    ) -> Result<crate::family::step::snapshot::StateSnapshot, EngError> {
        if self.failed {
            return Err(EngError::BadRequest(
                "Inkling snapshot requires reset after a failed step".into(),
            ));
        }
        let fed = self.position as usize;
        let expected_bytes = shape.bytes(fed)?;
        let mut data = Vec::with_capacity(expected_bytes);
        self.conv.export_bytes(&mut data);
        self.attention.export_into(fed, &mut data)?;
        crate::family::step::snapshot::StateSnapshot::from_parts(shape.clone(), fed, data)
    }

    pub(crate) fn import_state_snapshot(
        &mut self,
        snap: &crate::family::step::snapshot::StateSnapshot,
        expected: &crate::family::step::snapshot::SnapshotShape,
    ) -> Result<(), EngError> {
        snap.check_shape(expected)?;
        let fed = snap.fed();
        if fed >= self.context as usize {
            return Err(EngError::ContextLimit(
                "Inkling snapshot position exceeds context limit".into(),
            ));
        }
        if snap.data.len() < InklingConvState::STATE_BYTES {
            return Err(EngError::BadRequest(
                "Inkling snapshot truncated before convolution state".into(),
            ));
        }
        let (conv_bytes, kv_bytes) = snap.data.split_at(InklingConvState::STATE_BYTES);
        let mut next_conv = InklingConvState::default();
        next_conv.import_bytes(conv_bytes)?;
        let mut next_attn = InklingAttentionState::default();
        next_attn.import_from(fed, kv_bytes)?;
        self.conv = next_conv;
        self.attention = next_attn;
        self.position = fed as u32;
        self.failed = false;
        Ok(())
    }
    pub fn advance(&mut self, token: u32) -> Result<(), EngError> {
        self.consume(token, false).map(|_| ())
    }
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        self.consume(token, true)
    }
    pub(super) fn prefill_rows(&self) -> usize {
        self.prefill_rows
    }

    pub fn position(&self) -> usize {
        self.position as usize
    }

    pub fn advance_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        self.check_tokens(tokens)?;
        if self.prefill_rows == 1 {
            return tokens.iter().try_for_each(|&token| self.advance(token));
        }
        for chunk in tokens.chunks(self.prefill_rows) {
            self.consume_rows(chunk, false)?;
        }
        Ok(())
    }

    fn check_tokens(&self, tokens: &[u32]) -> Result<(), EngError> {
        if self.failed
            || tokens.len() > (self.context - self.position) as usize
            || tokens.iter().any(|&token| token as usize >= VOCAB)
        {
            return Err(EngError::BadRequest(
                "Inkling sequence requires reset or token exceeds its limits".into(),
            ));
        }
        Ok(())
    }

    fn consume(&mut self, token: u32, logits: bool) -> Result<Row, EngError> {
        self.check_tokens(&[token])?;
        self.consume_rows(&[token], logits)
    }

    fn consume_rows(&mut self, tokens: &[u32], logits: bool) -> Result<Row, EngError> {
        // A failed visit may have appended to only a subset of the KV or convolution histories.
        self.failed = true;
        let result = self.feed_window(tokens, logits)?;
        self.failed = false;
        self.position += tokens.len() as u32;
        Ok(result)
    }

    fn moe(&mut self, layer: usize, prefix: &str, inputs: &[Row]) -> Result<Vec<bf16>, EngError> {
        let routes = measure(self.timing.as_mut().map(|t| &mut t.router_ns), || {
            let gate = format!("{prefix}.mlp.gate.weight");
            let mut logits = Vec::with_capacity(inputs.len());
            for input in inputs {
                let row: [f32; EXPERTS] = self
                    .dense
                    .matvec(&gate, input)?
                    .try_into()
                    .map_err(|_| invalid())?;
                logits.push(row);
            }
            let bias = self.dense.vector(&format!("{prefix}.mlp.gate.bias"))?;
            InklingRoutes::from_logits(&logits, bias.as_slice().try_into().map_err(|_| invalid())?)
        })?;
        let Experts::Mlx { metal, cache } = &mut self.experts else {
            let mut out = Vec::with_capacity(inputs.len() * HIDDEN);
            for ((input, experts), weights) in inputs
                .iter()
                .zip(routes.expert_ids().as_chunks::<TOP_K>().0)
                .zip(routes.weights().as_chunks::<TOP_K>().0)
            {
                out.extend(match &mut self.experts {
                    Experts::GgufReference(source) => {
                        source.moe_row(layer, input, experts, weights)?
                    }
                    Experts::GgufMlx(cache) => cache.row(layer, input, experts, weights)?,
                    Experts::Mlx { .. } => unreachable!(),
                });
            }
            return Ok(out);
        };
        let first = cache.routed_group_len(layer, &routes, 0)?;
        if first == routes.rows() {
            return Self::mlx_moe_group(cache, metal, layer, inputs, &routes);
        }
        let mut out = Vec::with_capacity(inputs.len() * HIDDEN);
        let mut start = 0;
        let mut count = first;
        loop {
            let end = start + count;
            let group = routes.select_rows(start..end);
            out.extend(Self::mlx_moe_group(
                cache,
                metal,
                layer,
                &inputs[start..end],
                &group,
            )?);
            if end == routes.rows() {
                return Ok(out);
            }
            start = end;
            count = cache.routed_group_len(layer, &routes, start)?;
        }
    }

    fn mlx_moe_group(
        cache: &mut MlxExpertCache,
        metal: &mut MlxKernels,
        layer: usize,
        inputs: &[Row],
        routes: &InklingRoutes,
    ) -> Result<Vec<bf16>, EngError> {
        let shape = vec![inputs.len() as u32, HIDDEN as u32];
        let host = Tensor::try_from_host(
            Dtype::F32,
            shape.clone(),
            inputs
                .iter()
                .flatten()
                .flat_map(|x| x.to_le_bytes())
                .collect(),
        )?;
        let host = cache.forward_quantized_readback(metal, layer, routes, &host)?;
        if host.dtype() != Dtype::F32 || host.shape() != shape.as_slice() {
            return Err(invalid());
        }
        Ok(host
            .host_bytes()
            .ok_or_else(invalid)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| bf16::from_f32(f32::from_le_bytes(*w)))
            .collect())
    }

    fn feed_window(&mut self, tokens: &[u32], logits: bool) -> Result<Row, EngError> {
        let embed_norm = self.dense.vector("model.llm.embed_norm.weight")?;
        let mut rows = Vec::with_capacity(tokens.len());
        for &token in tokens {
            let embedded = measure(self.timing.as_mut().map(|t| &mut t.embedding_ns), || {
                self.dense.row("model.llm.embed.weight", token as usize)
            })?;
            rows.push(PrefillRow {
                blocks: vec![normalize(&embedded, &embed_norm)?],
                prelude: Vec::new(),
                bank: Vec::new(),
            });
        }
        let mut inputs = Vec::with_capacity(rows.len());
        for visit in visits() {
            let layer = visit.weight_layer;
            let prefix = format!("model.llm.layers.{layer}");
            // Every attention and convolution history is visit-private. Run rows in
            // causal order within each visit and keep the loop residual state per row.
            for (offset, row) in rows.iter_mut().enumerate() {
                inputs.push(self.prepare_mlp(
                    visit,
                    &prefix,
                    self.position + offset as u32,
                    row,
                )?);
            }
            let outputs = self.moe(layer, &prefix, &inputs)?;
            inputs.clear();
            let sconv = format!("{prefix}.mlp_sconv");
            for (row, moe) in rows.iter_mut().zip(outputs.as_chunks::<HIDDEN>().0) {
                let m = conv(
                    &mut self.dense,
                    &mut self.conv,
                    &sconv,
                    visit.state_slot,
                    InklingConvStream::MlpOutput,
                    moe,
                )?;
                for (x, v) in row.blocks.last_mut().unwrap().iter_mut().zip(m) {
                    *x = rounded(*x + v);
                }
            }
        }
        if logits {
            self.output_logits(&rows.last().ok_or_else(invalid)?.blocks)
        } else {
            Ok(Vec::new())
        }
    }

    fn prepare_mlp(
        &mut self,
        visit: LayerVisit,
        prefix: &str,
        position: u32,
        row: &mut PrefillRow,
    ) -> Result<Row, EngError> {
        let i = visit.weight_layer;
        let looped = visit.pass.unwrap_or(0) > 0;
        let PrefillRow {
            blocks,
            prelude,
            bank,
        } = row;
        if i == CORE_START {
            if looped {
                *bank = blocks.split_off(prelude.len());
                blocks.clone_from(prelude);
            } else {
                prelude.clone_from(blocks);
            }
        }
        let query = if i > 0 {
            self.dense
                .vector(&format!("model.llm.attn_res.attn_queries.{}", i - 1))?
        } else {
            vec![]
        };
        let mut inputs = Vec::with_capacity(3);
        for (index, stream) in ["attn", "k", "v"].into_iter().enumerate() {
            if is_local(i) && !looped && index > 0 {
                break;
            }
            let dest = if i == 0 {
                blocks[0].clone()
            } else {
                let offset = if is_local(i) { 0 } else { index * HIDDEN };
                mix(
                    blocks,
                    query.get(offset..offset + HIDDEN).ok_or_else(invalid)?,
                )?
            };
            let blended = self.maybe_blend(prefix, i, looped, bank, stream, &dest)?;
            let norm = if is_local(i) {
                "attn_norm"
            } else {
                ["q_input_norm", "k_input_norm", "v_input_norm"][index]
            };
            inputs.push(
                normalize(
                    &blended,
                    &self.dense.vector(&format!("{prefix}.{norm}.weight"))?,
                )?
                .into_iter()
                .map(bf16::from_f32)
                .collect::<Vec<_>>(),
            );
        }
        let tau = 1. + 0.1 * (((position + 1) as f32 / 8192.).max(1.)).ln();
        let inputs = (
            inputs[0].as_slice(),
            inputs.get(1).unwrap_or(&inputs[0]).as_slice(),
            inputs.get(2).unwrap_or(&inputs[0]).as_slice(),
        );
        let attn = match &mut self.timing {
            Some(timing) => measure(Some(&mut timing.attention_ns), || {
                self.attention.step_timed(
                    &self.dense,
                    &mut self.conv,
                    visit.state_slot,
                    inputs,
                    tau,
                    Some(&mut timing.attention_projections_ns),
                )
            }),
            None => self
                .attention
                .step(&self.dense, &mut self.conv, visit.state_slot, inputs, tau),
        }?;
        let a = conv(
            &mut self.dense,
            &mut self.conv,
            &format!("{prefix}.attn_sconv"),
            visit.state_slot,
            InklingConvStream::AttentionOutput,
            &attn,
        )?;
        if i.is_multiple_of(6) {
            blocks.push(a);
        } else {
            for (x, v) in blocks.last_mut().unwrap().iter_mut().zip(a) {
                *x += v;
            }
        }
        let mixed = mix(
            blocks,
            &self
                .dense
                .vector(&format!("model.llm.attn_res.mlp_queries.{i}"))?,
        )?;
        let blended = self.maybe_blend(prefix, i, looped, bank, "mlp", &mixed)?;
        normalize(
            &blended,
            &self.dense.vector(&format!("{prefix}.mlp_norm.weight"))?,
        )
    }

    fn output_logits(&mut self, blocks: &[Row]) -> Result<Row, EngError> {
        let mixed = mix(
            blocks,
            &self.dense.vector("model.llm.attn_res.output_query")?,
        )?;
        let result = normalize(&mixed, &self.dense.vector("model.llm.norm.weight")?)?;
        let mut scores = measure(
            self.timing.as_mut().map(|t| &mut t.head_projection_ns),
            || {
                self.dense
                    .matvec_rows("model.llm.unembed.weight", &result, 0..VOCAB)
            },
        )?;
        scores.iter_mut().for_each(|v| *v = 30. * (*v / 30.).tanh());
        if scores.len() != VOCAB || !scores.iter().all(|v| v.is_finite()) {
            return Err(invalid());
        }
        Ok(scores)
    }
    fn maybe_blend(
        &mut self,
        prefix: &str,
        layer: usize,
        looped: bool,
        bank: &[Row],
        stream: &str,
        dest: &[f32],
    ) -> Result<Row, EngError> {
        if !looped {
            return Ok(dest.to_vec());
        }
        let stream_index = match stream {
            "attn" => 0,
            "k" => 1,
            "v" => 2,
            "mlp" => 3,
            _ => return Err(invalid()),
        };
        let q = self.dense.loop_query(layer, stream_index)?;
        blend(
            &mut self.dense,
            &format!("{prefix}.controllers.{stream}"),
            dest,
            &mix(bank, &q)?,
            self.timing
                .as_mut()
                .map(|t| &mut t.controller_projections_ns),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a complete Inkling GGUF at INKLING_GGUF_REFERENCE and Apple Metal"]
    fn gguf_attention_workers_preserve_logits() {
        let file = std::env::var_os("INKLING_GGUF_REFERENCE").expect("INKLING_GGUF_REFERENCE");
        let _lock = crate::native_test_lock();
        let run = |workers| {
            let mut decoder =
                Decoder::open_gguf_with_dense_mapping(Path::new(&file), 128, true, false, workers)
                    .unwrap();
            decoder
                .advance_rows(&[371, 151451, 149879, 151194])
                .unwrap();
            decoder.step(149884).unwrap()
        };
        let serial = run(1);
        let parallel = run(4);
        assert_eq!(serial.len(), parallel.len());
        let mismatch = serial
            .iter()
            .zip(&parallel)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(mismatch, None, "parallel GGUF attention changed a logit");
    }

    #[test]
    #[ignore = "requires complete Unsloth GGUF weights at INKLING_GGUF_REFERENCE and a Metal budget"]
    fn fork_gguf_mapped_dense_matches_reference_logits() {
        let file = std::env::var_os("INKLING_GGUF_REFERENCE").expect("INKLING_GGUF_REFERENCE");
        let _lock = crate::native_test_lock();
        let run = |mapped| {
            let mut decoder =
                Decoder::open_gguf_with_dense_mapping(Path::new(&file), 128, false, mapped, 1)
                    .unwrap();
            assert_eq!(decoder.dense.has_mapped_gguf_projection(), mapped);
            decoder
                .advance_rows(&[371, 151451, 149879, 151194])
                .unwrap();
            decoder.step(149884).unwrap()
        };
        let reference = run(false);
        let candidate = run(true);
        assert_eq!(candidate.len(), reference.len());
        let mismatch = candidate
            .iter()
            .zip(reference)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(
            mismatch, None,
            "mapped GGUF dense projection changed a logit"
        );
    }

    #[test]
    #[ignore = "requires a complete Unsloth IQ2_XXS GGUF at INKLING_GGUF_REFERENCE"]
    fn fork_gguf_reference_first_token_matches_oracle() {
        let file = std::env::var_os("INKLING_GGUF_REFERENCE").expect("INKLING_GGUF_REFERENCE");
        let mut decoder = Decoder::open_gguf_reference(Path::new(&file), 128).unwrap();
        assert_capital_probe(&mut decoder);
    }

    #[test]
    #[ignore = "requires complete Unsloth GGUF weights at INKLING_GGUF_REFERENCE and Apple Metal"]
    fn gguf_native_first_token_matches_oracle() {
        let file = std::env::var_os("INKLING_GGUF_REFERENCE").expect("INKLING_GGUF_REFERENCE");
        let mut decoder = Decoder::open_gguf_native(Path::new(&file), 128).unwrap();
        assert_capital_probe(&mut decoder);
        decoder.report_component_timings("five_token_probe");
        assert!(decoder.expert_cache_stats().read_ranges > 0);
    }

    fn assert_capital_probe(decoder: &mut Decoder) {
        let start = std::time::Instant::now();
        decoder
            .advance_rows(&[371, 151451, 149879, 151194])
            .unwrap();
        let scores = decoder.step(149884).unwrap();
        if let Some(path) = std::env::var_os("INKLING_GGUF_LOGITS_REFERENCE") {
            check_reference_logits(&scores, Path::new(&path));
        }
        let top = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        eprintln!(
            "Inkling GGUF reference first token={top:?} elapsed={:?}",
            start.elapsed()
        );
        assert_eq!(
            top.0, 152717,
            "first greedy token for The capital of France is"
        );
    }

    fn check_reference_logits(scores: &[f32], path: &Path) {
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(bytes.len(), scores.len() * 4);
        let reference: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&word| f32::from_le_bytes(word))
            .collect();
        assert!(reference.iter().all(|x| x.is_finite()));
        let top = |values: &[f32]| {
            let mut order: Vec<_> = (0..values.len()).collect();
            order.select_nth_unstable_by(10, |&a, &b| {
                values[b].total_cmp(&values[a]).then(a.cmp(&b))
            });
            order.truncate(10);
            order.sort_unstable_by(|&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
            order
        };
        assert!(scores.iter().all(|x| x.is_finite()));
        let ranked_scores = top(scores);
        let ranked_reference = top(&reference);
        let [mut dot, mut a2, mut b2, mut delta2, mut max_abs] = [0.0_f64; 5];
        for (&a, &b) in scores.iter().zip(&reference) {
            let (a, b) = (f64::from(a), f64::from(b));
            let error = (a - b).abs();
            dot += a * b;
            a2 += a * a;
            b2 += b * b;
            delta2 += error * error;
            max_abs = max_abs.max(error);
        }
        let overlap = ranked_scores
            .iter()
            .filter(|id| ranked_reference.contains(id))
            .count();
        let cosine = dot / (a2 * b2).sqrt();
        let rmse = (delta2 / scores.len() as f64).sqrt();
        eprintln!(
            "Inkling GGUF reference logits top10={ranked_scores:?} oracle_top10={ranked_reference:?} overlap={overlap} cosine={cosine} rmse={rmse} max_abs={max_abs}"
        );
        assert_eq!(ranked_scores[0], ranked_reference[0]);
        assert!(overlap >= 9, "top-ten logit overlap {overlap}");
        assert!(
            cosine >= 0.999,
            "full-vector logit cosine similarity {cosine}"
        );
    }

    #[test]
    fn prefill_window_is_explicit_and_bounded() {
        let rows =
            |setting: &str, context| requested_prefill_rows(Some(OsStr::new(setting)), context);
        assert_eq!(requested_prefill_rows(None, 4096), 1);
        assert_eq!(rows("0", 4096), 1);
        assert_eq!(rows("invalid", 4096), 1);
        assert_eq!(rows("4", 4096), 4);
        assert_eq!(rows("4", 2), 2);
        assert_eq!(rows("100", 4096), super::super::MAX_PREFILL_ROWS);
    }

    #[test]
    #[ignore = "requires the full released Inkling 2 Mini checkpoint and native Metal"]
    fn checkpoint_prefill_matches_serial_logits_and_followup() {
        let path = std::env::var_os("FIFI_TEST_INKLING_CHECKPOINT")
            .expect("set FIFI_TEST_INKLING_CHECKPOINT to the native checkpoint directory");
        let _lock = crate::native_test_lock();
        let width = std::env::var("FIFI_INKLING_PREFILL_ROWS").unwrap_or_else(|_| "2".into());
        let requested: usize = width.parse().unwrap();
        assert!((2..=16).contains(&requested));
        let mut decoder =
            Decoder::open_with_prefill_rows(Path::new(&path), 32, Some(OsStr::new(&width)))
                .unwrap();
        assert_eq!(
            decoder.prefill_rows(),
            requested,
            "requested test width must fit"
        );
        let tokens: Vec<_> = [42, 1147, 2034, 11, 150, 2582, 27]
            .into_iter()
            .cycle()
            .take((requested + 3).max(7))
            .collect();
        // Include a full window, an uneven tail and one follow-up decode. Each
        // prefix ends in a solo logits step just as it does in serving.
        let before = decoder.expert_cache_stats().visits;
        let reference: Vec<_> = tokens
            .iter()
            .map(|&token| decoder.step(token).unwrap())
            .collect();
        let visits_per_window = super::super::VISITS as u64;
        assert_eq!(
            decoder.expert_cache_stats().visits - before,
            tokens.len() as u64 * visits_per_window,
        );

        let mut batched = false;
        for (index, expected) in reference.iter().enumerate() {
            decoder.reset();
            let before = decoder.expert_cache_stats().visits;
            // Odd prefix lengths exercise a short final window after full windows.
            decoder.advance_rows(&tokens[..index]).unwrap();
            assert_eq!(decoder.position(), index);
            let actual = decoder.step(tokens[index]).unwrap();
            assert_eq!(actual.len(), VOCAB);
            let mismatch = actual
                .iter()
                .zip(expected)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!(
                mismatch, None,
                "logit differed at sequence position {index}"
            );
            assert_eq!(decoder.position(), index + 1);
            let observed = decoder.expert_cache_stats().visits - before;
            let min_visits =
                (index.div_ceil(decoder.prefill_rows()) + 1) as u64 * visits_per_window;
            let max_visits = (index + 1) as u64 * visits_per_window;
            assert!((min_visits..=max_visits).contains(&observed));
            batched |= observed < max_visits;
        }
        assert!(
            batched,
            "checkpoint parity must exercise a multi-row expert visit"
        );
    }

    #[test]
    #[ignore = "requires the full released Inkling 2 Mini checkpoint and native Metal"]
    fn checkpoint_host_snapshot_disk_roundtrip_matches_serial_logits() {
        use crate::family::{
            kv_disk::KvCacheOptions,
            session::{DecodeSession, POOLED_PREFIX_LIMITS, SaveKind},
            step::{snapshot::SnapshotShape, state_disk::HostSnapshotReuse},
        };
        let path = std::env::var_os("FIFI_TEST_INKLING_CHECKPOINT")
            .expect("set FIFI_TEST_INKLING_CHECKPOINT to the native checkpoint directory");
        let model_dir = Path::new(&path);
        let _lock = crate::native_test_lock();
        let context = 32u32;
        let tokens = [42u32, 1147, 2034, 11, 150, 2582];
        let split = 4usize;

        let mut decoder =
            Decoder::open_with_prefill_rows(model_dir, context, Some(OsStr::new("1"))).unwrap();
        let t_prefill = std::time::Instant::now();
        let reference: Vec<_> = tokens.iter().map(|&t| decoder.step(t).unwrap()).collect();
        let full_serial_ms = t_prefill.elapsed().as_secs_f64() * 1e3;

        let layout = Decoder::state_layout(context).unwrap();
        let shape = SnapshotShape::from_layout(&layout, 0).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let kv_cfg = KvCacheOptions {
            // Leave `kv` uncreated so `HostStoreDisk` creates it owner-only (0700).
            dir: Some(dir.path().join("kv")),
            quota_bytes: Some(1 << 30),
            enabled: Some(true),
        }
        .checked()
        .unwrap();
        let weights_hex = crate::weights::sha256_hex(
            &crate::weights::pack_digest(model_dir, crate::weights::Hidden::Skipped).unwrap(),
        );
        let text_id = crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [1u8; 32],
            tokenizer_config_json: [3u8; 32],
            chat_template_jinja: [2u8; 32],
            generation_config_json: [4u8; 32],
        };
        let open_reuse = |scope: &str| {
            let mut r = HostSnapshotReuse::open_explicit(
                "inkling2_mini mlx test",
                super::super::FAMILY,
                "inkling2_mini.mlx",
                "mlx.safetensors",
                Some(&kv_cfg),
                true,
                weights_hex.clone(),
                &text_id,
                &layout,
                "inkling2_mini-mlx-safetensors-v1".into(),
                POOLED_PREFIX_LIMITS,
            )
            .unwrap();
            assert!(r.has_disk_tier(), "expected HostStoreDisk to open");
            r.set_tenant_scope(Some(scope));
            r
        };

        // Save prefix[..split] on decoder, spill to disk, drop `reuse` to simulate process restart.
        decoder.reset();
        let mut session = DecodeSession::default();
        struct StepWrap<'a> {
            decoder: &'a mut Decoder,
            fed: usize,
        }
        impl crate::family::session::TokenStepper for StepWrap<'_> {
            const OPERATION: &'static str = "inkling test";
            fn feed(&mut self, token: u32) -> Result<(), EngError> {
                self.decoder.advance(token)?;
                self.fed += 1;
                Ok(())
            }
            fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
                let l = self.decoder.step(token)?;
                self.fed += 1;
                Ok(l)
            }
            fn fed(&self) -> usize {
                self.fed
            }
            fn reset(&mut self) -> Result<(), EngError> {
                self.decoder.reset();
                self.fed = 0;
                Ok(())
            }
        }
        let mut wrap = StepWrap {
            decoder: &mut decoder,
            fed: 0,
        };
        session
            .prefill(&mut wrap, &tokens[..split], context as usize)
            .unwrap();
        let mut reuse = open_reuse("tenant-a");
        assert!(
            reuse
                .save(
                    &session,
                    wrap.fed,
                    &tokens[..split],
                    SaveKind::Tip,
                    "inkling2_mini",
                    || wrap.decoder.export_state_snapshot(&shape),
                )
                .unwrap()
        );

        // In-RAM tenant isolation on the live `18G` checkpoint: tenant-b sees zero tokens.
        reuse.set_tenant_scope(Some("tenant-b"));
        let mut sess_b = DecodeSession::default();
        assert_eq!(
            reuse
                .restore(&mut sess_b, &tokens, |snap| {
                    decoder.import_state_snapshot(snap, &shape)
                })
                .unwrap(),
            0
        );

        // Live `18G` checkpoint restore under tenant-a: bit-exact logits match across pending + tail.
        decoder.reset();
        reuse.set_tenant_scope(Some("tenant-a"));
        let mut sess_a = DecodeSession::default();
        let t_restore = std::time::Instant::now();
        let covered = reuse
            .restore(&mut sess_a, &tokens, |snap| {
                decoder.import_state_snapshot(snap, &shape)
            })
            .unwrap();
        let ram_restore_ms = t_restore.elapsed().as_secs_f64() * 1e3;
        assert_eq!(covered, split);
        assert_eq!(decoder.position(), split - 1);
        let t_tail = std::time::Instant::now();
        for (i, expected) in reference.iter().enumerate().skip(decoder.position()) {
            let actual = decoder.step(tokens[i]).unwrap();
            assert_eq!(actual.len(), VOCAB);
            let mismatch = actual
                .iter()
                .zip(expected)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!(mismatch, None, "restored logit mismatch at pos {i}");
        }
        let tail_ms = t_tail.elapsed().as_secs_f64() * 1e3;
        let ram_report = reuse.prefix_report().unwrap();
        assert!(ram_report.entries >= 1);
        assert!(reuse.has_disk_tier());
        drop(reuse);

        // Real disk spill/restart/isolation at `fed = MIN_POSITIONS + 1` (crossing `WINDOW = 1024`).
        let fed_long = crate::family::kv_disk::MIN_POSITIONS + 1;
        let long_ctx = (fed_long + 4) as u32;
        let long_layout = Decoder::state_layout(long_ctx).unwrap();
        let long_shape = SnapshotShape::from_layout(&long_layout, 0).unwrap();
        let long_bytes = long_shape.bytes(fed_long).unwrap();
        let raw_long: Vec<u8> = (0..long_bytes)
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        let long_key: Vec<u32> = (0..(fed_long + 1) as u32).map(|i| (i % 1000) + 1).collect();
        let mut long_prompt = long_key.clone();
        long_prompt.push(42);
        struct NoopStepper(usize);
        impl crate::family::session::TokenStepper for NoopStepper {
            const OPERATION: &'static str = "inkling noop";
            fn feed(&mut self, _token: u32) -> Result<(), EngError> {
                self.0 += 1;
                Ok(())
            }
            fn logits(&mut self, _token: u32) -> Result<Vec<f32>, EngError> {
                self.0 += 1;
                Ok(Vec::new())
            }
            fn fed(&self) -> usize {
                self.0
            }
            fn reset(&mut self) -> Result<(), EngError> {
                self.0 = 0;
                Ok(())
            }
        }
        let mut long_sess = DecodeSession::default();
        let mut noop = NoopStepper(0);
        long_sess
            .prefill(&mut noop, &long_key, long_ctx as usize)
            .unwrap();
        let open_long = |scope: &str| {
            let mut r = HostSnapshotReuse::open_explicit(
                "inkling2_mini mlx disk test",
                super::super::FAMILY,
                "inkling2_mini.mlx",
                "mlx.safetensors",
                Some(&kv_cfg),
                true,
                weights_hex.clone(),
                &text_id,
                &long_layout,
                "inkling2_mini-mlx-safetensors-v1".into(),
                POOLED_PREFIX_LIMITS,
            )
            .unwrap();
            assert!(r.has_disk_tier(), "expected HostStoreDisk to open");
            r.set_tenant_scope(Some(scope));
            r
        };
        let t_spill = std::time::Instant::now();
        {
            let mut r1 = open_long("tenant-a");
            assert!(
                r1.save(
                    &long_sess,
                    fed_long,
                    &long_key,
                    SaveKind::Tip,
                    "inkling2_mini",
                    || {
                        crate::family::step::snapshot::StateSnapshot::from_parts(
                            long_shape.clone(),
                            fed_long,
                            raw_long.clone(),
                        )
                    },
                )
                .unwrap()
            );
            r1.spill_entry_now(&long_key, SaveKind::Tip);
            r1.background_drain();
        }
        let disk_spill_ms = t_spill.elapsed().as_secs_f64() * 1e3;

        // Reopen as tenant-b: zero restored tokens.
        let mut r_b = open_long("tenant-b");
        let mut sess_lb = DecodeSession::default();
        assert_eq!(
            r_b.restore(&mut sess_lb, &long_prompt, |_| {
                panic!("tenant-b must not restore tenant-a disk entry")
            })
            .unwrap(),
            0
        );
        drop(r_b);

        // Reopen as tenant-a: exact byte-for-byte restart restore across `WINDOW = 1024`.
        let mut r_a = open_long("tenant-a");
        let mut sess_la = DecodeSession::default();
        let mut got_bytes = Vec::new();
        let t_drestore = std::time::Instant::now();
        let long_covered = r_a
            .restore(&mut sess_la, &long_prompt, |snap| {
                got_bytes = snap.data.as_ref().clone();
                let (conv_b, kv_b) = snap.data.split_at(InklingConvState::STATE_BYTES);
                let mut conv = InklingConvState::default();
                conv.import_bytes(conv_b)?;
                let mut attn = InklingAttentionState::default();
                attn.import_from(snap.fed(), kv_b)
            })
            .unwrap();
        let disk_restore_ms = t_drestore.elapsed().as_secs_f64() * 1e3;
        assert_eq!(long_covered, long_key.len());
        assert_eq!(got_bytes, raw_long);
        let disk_report = r_a.prefix_report().unwrap();
        eprintln!(
            "INKLING2_MINI_MLX_DISK_SMOKE full_serial_ms={full_serial_ms:.3} ram_restore_ms={ram_restore_ms:.3} tail_ms={tail_ms:.3} disk_bytes={long_bytes} disk_spill_ms={disk_spill_ms:.3} disk_restore_ms={disk_restore_ms:.3} ram_entries={} disk_entries={} disk_tier={:?}",
            ram_report.entries, disk_report.entries, disk_report.tier
        );
    }

    #[test]
    fn block_attention_scores_normalized_values_and_scales_the_checkpoint_query() {
        let mut query = vec![0.; HIDDEN];
        query[0] = (HIDDEN as f32).sqrt();
        let first = vec![1.; HIDDEN];
        let second = vec![-2.; HIDDEN];
        let actual = mix(&[first, second], &query).unwrap();
        let expected = 1.0_f32.tanh();
        assert!(actual.iter().all(|x| (x - expected).abs() < 2e-6));
        assert!(mix(&[vec![1.]], &query).is_err());
    }
}
