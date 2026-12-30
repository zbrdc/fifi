//! Borrow both matrices of each routed expert directly from the original GGUF.
use super::{GgufTextWeights, Tensor, bad};
use crate::kernels::cuda::DeviceRange;
use crate::{
    EngError,
    expert_tier::{ExpertId, ExpertPayload, ExpertPayloadSource, ExpertPayloadView},
    family::inkling::inkling2::cuda_projection::gguf::{
        DeviceRoute, DeviceRouted, ExpertPrefillRows,
        streaming::{ExpertGroup, ExpertRows, PrefillRoute, ResidentRoute, RoutedExperts},
    },
    kernels::cuda::resident::dense_gemv::{DenseDtype, GgufMoePick},
};

struct Source<'a> {
    layer: u32,
    parts: [(&'a Tensor, &'a [u8]); 2],
    scales: [Option<&'a [u8]>; 2],
    overrides: &'a std::collections::BTreeMap<(u32, usize, usize), Vec<u8>>,
}

impl Source<'_> {
    fn view(&self, id: ExpertId, index: usize) -> Result<ExpertPayloadView<'_>, EngError> {
        let &(tensor, raw) = self
            .parts
            .get(index)
            .ok_or_else(|| bad("unknown GGUF expert part"))?;
        let expert = id.expert as usize;
        if id.layer != self.layer || expert >= tensor.planes {
            return Err(bad("GGUF stream requested an expert outside its layer"));
        }
        let stride = raw.len() / tensor.planes;
        let tensor_scale = super::expert_scale(self.scales[index], expert)?;
        let data = self
            .overrides
            .get(&(id.layer, index, expert))
            .map(Vec::as_slice)
            .unwrap_or(&raw[expert * stride..][..stride]);
        Ok(ExpertPayloadView {
            data,
            scales: &[],
            tensor_scale,
            shape: [tensor.rows as u32, tensor.columns as u32],
        })
    }
}

impl ExpertPayloadSource for Source<'_> {
    fn parts(&self) -> usize {
        2
    }
    fn payload(&mut self, id: ExpertId, index: usize) -> Result<ExpertPayload, EngError> {
        let v = self.view(id, index)?;
        Ok(ExpertPayload {
            data: v.data.to_vec(),
            scales: Vec::new(),
            tensor_scale: v.tensor_scale,
            shape: v.shape,
        })
    }
    fn with_payload<R>(
        &mut self,
        id: ExpertId,
        index: usize,
        consume: impl FnOnce(ExpertPayloadView<'_>) -> Result<R, EngError>,
    ) -> Result<R, EngError> {
        consume(self.view(id, index)?)
    }
    fn release_layer(&mut self, _: u32) -> Result<(), EngError> {
        Err(bad("cold GGUF transport cannot release a whole layer"))
    }
    fn release_experts(&mut self, _: &[ExpertId]) -> Result<(), EngError> {
        // No owned host copy survives staging. Repeated visits can reuse the OS page cache.
        Ok(())
    }
}

impl GgufTextWeights {
    fn stream_source(
        &self,
        names: [&str; 2],
        layer: u32,
    ) -> Result<Option<(Source<'_>, [DenseDtype; 2])>, EngError> {
        let parts = [self.tensor(names[0])?, self.tensor(names[1])?];
        let dtype = |(tensor, _): (&Tensor, &[u8])| self.cuda.as_ref()?.expert_dtype(tensor.kind);
        let [Some(gate), Some(down)] = parts.map(dtype) else {
            return Ok(None);
        };
        let source = Source {
            layer,
            parts,
            scales: [self.scale_bytes(names[0])?, self.scale_bytes(names[1])?],
            overrides: &self.cassette_overrides,
        };
        Ok(Some((source, [gate, down])))
    }

    pub(in crate::family::inkling::inkling2) fn plan_prompt_chunk(
        &self,
        spec: &super::TextSpec,
        context: usize,
        rows: usize,
        auto: Option<crate::family::engine_announce::AutoPrefillRequest<'_>>,
    ) -> Result<usize, EngError> {
        let Some(cuda) = &self.cuda else {
            return Ok(rows);
        };
        let embed_bytes = if auto.is_some()
            && crate::family::inkling::inkling2::switches::Switch::ResidentToken.on()
        {
            self.resident_embedding_bytes(spec.hidden_size as usize, spec.vocab_size as usize)?
                .unwrap_or(0) as u64
        } else {
            0
        };
        cuda.plan_prompt_chunk(spec, context, rows, embed_bytes, auto)
    }

    pub(in crate::family::inkling::inkling2) fn supports_grouped_prefill(&self) -> bool {
        self.cuda
            .as_ref()
            .is_some_and(|cuda| cuda.supports_grouped_prefill())
    }

    pub(in crate::family::inkling::inkling2) fn supports_grouped_verify(
        &self,
        layers: usize,
    ) -> bool {
        self.cuda
            .as_ref()
            .is_some_and(|cuda| cuda.supports_grouped_verify(layers))
    }

    pub(in crate::family::inkling::inkling2) fn batch_prefill_router(
        &self,
        layer: u32,
        name: &str,
    ) -> bool {
        self.cuda
            .as_ref()
            .is_some_and(|cuda| cuda.batch_prefill_router(layer, name))
    }

    pub(in crate::family::inkling::inkling2) fn prefill_router_logits(
        &self,
        name: &str,
        inputs: &[&[f32]],
        layer: u32,
        prompt: bool,
    ) -> Result<(Vec<f32>, Option<DeviceRange<'_>>), EngError> {
        self.cuda
            .as_ref()
            .ok_or_else(|| bad("prefill router requires a CUDA backend"))?
            .prefill_router_logits(name, inputs, layer, prompt)
    }

    pub(in crate::family::inkling::inkling2) fn resident_prefill_router_shape(
        &self,
        layer: u32,
        name: &str,
        rows: usize,
    ) -> Option<[usize; 2]> {
        self.cuda
            .as_ref()?
            .resident_prefill_router_shape(layer, name, rows)
    }

    pub(in crate::family::inkling::inkling2) fn resident_prefill_router_logits(
        &self,
        name: &str,
        rows: DeviceRange<'_>,
    ) -> Result<Vec<f32>, EngError> {
        self.cuda
            .as_ref()
            .ok_or_else(|| bad("prefill router requires a CUDA backend"))?
            .resident_prefill_router_logits(name, rows)
    }

    pub(in crate::family::inkling::inkling2) fn admit_resident_prefill_experts(
        &self,
        names: [&str; 2],
        layer: u32,
        dims: [usize; 4],
        caps: [f32; 2],
    ) -> Result<bool, EngError> {
        let Some(cuda) = self.cuda.as_ref() else {
            return Ok(false);
        };
        let Some((mut source, dtypes)) = self.stream_source(names, layer)? else {
            return Ok(false);
        };
        if source
            .parts
            .iter()
            .any(|(tensor, _)| tensor.planes != dims[3])
        {
            return Ok(false);
        }
        cuda.admit_device_prefill(&mut source, layer, dims, dtypes, caps)
    }

    pub(in crate::family::inkling::inkling2) fn observes_experts(&self) -> bool {
        self.ram.is_some()
    }

    pub(in crate::family::inkling::inkling2) fn observe_experts(
        &self,
        layer: usize,
        selected: &[usize],
    ) {
        if let Some(ram) = &self.ram {
            ram.observe(layer, selected);
        }
    }

    pub(in crate::family::inkling::inkling2) fn prefill_experts(
        &self,
        names: [&str; 2],
        layer: u32,
        routes: &[PrefillRoute<'_>],
        activate: impl Fn(f32, f32) -> f32,
    ) -> Result<Option<ExpertRows>, EngError> {
        let Some(cuda) = self.cuda.as_ref() else {
            return Ok(None);
        };
        let resident = cuda.prefills_resident_layer(layer);
        if !resident && !cuda.streams_layer(layer) {
            return Ok(None);
        }
        let Some((mut source, dtypes)) = self.stream_source(names, layer)? else {
            return Ok(None);
        };
        if resident {
            cuda.prefill_resident_experts(&mut source, layer, routes, dtypes, activate)
        } else {
            cuda.prefill_experts(&mut source, layer, routes, dtypes, activate)
        }
    }

    pub(in crate::family::inkling::inkling2) fn prefill_device_experts(
        &self,
        names: [&str; 2],
        layer: u32,
        operands: (ExpertPrefillRows<'_>, Option<DeviceRange<'_>>),
        caps: [f32; 2],
        route_weight: impl Fn(usize, usize) -> f32,
    ) -> Result<Option<Vec<Vec<f32>>>, EngError> {
        let Some(cuda) = self
            .cuda
            .as_ref()
            .filter(|cuda| cuda.prefills_device_layer(layer))
        else {
            return Ok(None);
        };
        let Some((mut source, dtypes)) = self.stream_source(names, layer)? else {
            return Ok(None);
        };
        cuda.prefill_device_experts(&mut source, layer, operands, dtypes, caps, route_weight)
    }

    /// Routes prompt rows on the device and runs their experts. Returns `None` for a layer that the
    /// device does not route, before any device work.
    pub(in crate::family::inkling::inkling2) fn route_device_experts(
        &self,
        names: [&str; 2],
        layer: u32,
        operands: (DeviceRoute<'_>, Option<DeviceRange<'_>>),
        caps: [f32; 2],
    ) -> Result<Option<DeviceRouted>, EngError> {
        let Some(cuda) = self
            .cuda
            .as_ref()
            .filter(|cuda| cuda.prefills_device_layer(layer))
        else {
            return Ok(None);
        };
        let Some((mut source, dtypes)) = self.stream_source(names, layer)? else {
            return Ok(None);
        };
        cuda.route_device_experts(&mut source, layer, operands, dtypes, caps)
    }

    pub(in crate::family::inkling::inkling2) fn prefill_bank_report(
        &self,
    ) -> Option<crate::sched::job::PrefillBankReport> {
        self.cuda.as_ref()?.prefill_bank_report()
    }

    fn expert_part_slices(&self, layer: u32, expert: u32) -> Result<[&[u8]; 2], EngError> {
        let prefix = format!("model.llm.layers.{layer}.mlp.experts");
        let (gate_t, gate_raw) = self.tensor(&format!("{prefix}.w13_weight"))?;
        let (down_t, down_raw) = self.tensor(&format!("{prefix}.w2_weight"))?;
        let e = expert as usize;
        if gate_t.planes == 0 || down_t.planes == 0 || e >= gate_t.planes || e >= down_t.planes {
            return Err(bad("GGUF compacted swap requested an out-of-range expert"));
        }
        if gate_raw.len() % gate_t.planes != 0 || down_raw.len() % down_t.planes != 0 {
            return Err(bad("GGUF expert stack bytes not divisible by expert count"));
        }
        let s0 = gate_raw.len() / gate_t.planes;
        let s1 = down_raw.len() / down_t.planes;
        let g_slice = self
            .cassette_overrides
            .get(&(layer, 0, e))
            .map(Vec::as_slice)
            .unwrap_or(&gate_raw[e * s0..][..s0]);
        let d_slice = self
            .cassette_overrides
            .get(&(layer, 1, e))
            .map(Vec::as_slice)
            .unwrap_or(&down_raw[e * s1..][..s1]);
        Ok([g_slice, d_slice])
    }

    fn maybe_rebalance_compacted(&self, is_prefill: bool) -> Result<(), EngError> {
        let Some(cuda) = self.cuda.as_ref() else {
            return Ok(());
        };
        let Some(plan) = cuda.plan_compacted_rebalance(is_prefill, self.cold_nvme_backing) else {
            return Ok(());
        };
        let _ = cuda.apply_compacted_rebalance(plan, |layer, expert| {
            self.expert_part_slices(layer, expert)
        })?;
        Ok(())
    }

    pub(in crate::family::inkling::inkling2) fn on_moe_heat_step_end(
        &self,
        stream: &crate::kernels::cuda::DeviceStream,
        is_prefill: bool,
    ) -> Result<(), EngError> {
        if let Some(cuda) = self.cuda.as_ref() {
            cuda.on_moe_heat_step_end(stream, is_prefill)?;
        }
        self.maybe_rebalance_compacted(is_prefill)?;
        Ok(())
    }

    pub(in crate::family::inkling::inkling2) fn on_host_moe_heat_step_end(
        &self,
        is_prefill: bool,
    ) -> Result<(), EngError> {
        if let Some(cuda) = self.cuda.as_ref() {
            cuda.on_host_moe_heat_step_end(is_prefill)?;
        }
        self.maybe_rebalance_compacted(is_prefill)?;
        Ok(())
    }

    #[cfg(test)]
    pub(in crate::family::inkling::inkling2) fn evict_whole_layer_for_test(
        &self,
        layer: u32,
    ) -> u64 {
        self.cuda
            .as_ref()
            .map_or(0, |cuda| cuda.evict_whole_layer_for_test(layer))
    }

    #[cfg(test)]
    pub(in crate::family::inkling::inkling2) fn cold_layers_for_test(&self) -> Vec<u32> {
        self.cuda
            .as_ref()
            .map_or_else(Vec::new, |cuda| cuda.cold_layers_for_test())
    }

    #[cfg(test)]
    pub(in crate::family::inkling::inkling2) fn set_forced_host_route_layers_for_test(
        &self,
        layers: &[u32],
    ) {
        if let Some(cuda) = self.cuda.as_ref() {
            cuda.set_forced_host_route_layers_for_test(layers);
        }
    }

    #[cfg(test)]
    pub(in crate::family::inkling::inkling2) fn batch_streamed_for_test(&self) -> bool {
        self.cuda
            .as_ref()
            .is_some_and(|cuda| cuda.batch_streamed_for_test())
    }

    pub(in crate::family::inkling::inkling2) fn fence_moe_heat_stream(
        &self,
        stream: &crate::kernels::cuda::DeviceStream,
    ) -> Result<(), EngError> {
        if let Some(cuda) = self.cuda.as_ref() {
            cuda.fence_moe_heat_stream(stream)?;
        }
        Ok(())
    }

    pub(in crate::family::inkling::inkling2) fn moe_heat_report(
        &self,
    ) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
        self.cuda.as_ref()?.moe_heat_report()
    }

    pub(in crate::family::inkling::inkling2) fn moe_heat_counts(
        &self,
    ) -> Option<crate::family::mem::moe_heat::MoeHeatCountsSnapshot> {
        self.cuda.as_ref()?.moe_heat_counts()
    }

    pub(in crate::family::inkling::inkling2) fn moe_evict_report(
        &self,
    ) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
        self.cuda.as_ref()?.moe_evict_report()
    }

    pub(in crate::family::inkling::inkling2) fn runtime_per_expert_evict_armed(&self) -> bool {
        self.cuda
            .as_ref()
            .is_some_and(|cuda| cuda.runtime_per_expert_evict_armed())
    }

    pub(in crate::family::inkling::inkling2) fn has_evicted_experts(&self) -> bool {
        self.cuda
            .as_ref()
            .is_some_and(|cuda| cuda.has_evicted_experts())
    }

    pub(in crate::family::inkling::inkling2) fn free_vram_bytes(&self) -> Option<u64> {
        self.cuda.as_ref()?.free_vram_bytes()
    }

    pub(in crate::family::inkling::inkling2) fn reclaim_experts_for_demand(
        &self,
        spec: &super::TextSpec,
        deficit_bytes: u64,
        prefill_active: bool,
    ) -> Result<(usize, u64), EngError> {
        if !self.cassette_overrides.is_empty() {
            return Ok((0, 0));
        }
        let Some(cuda) = self.cuda.as_ref() else {
            return Ok((0, 0));
        };
        let layers = self.expert_layers(spec, u64::MAX, false, true)?;
        cuda.reclaim_experts_for_demand(&layers, &self.mapping, deficit_bytes, prefill_active)
    }

    pub(in crate::family::inkling::inkling2) fn restore_experts_on_slack(
        &self,
        spec: &super::TextSpec,
        slack_bytes: u64,
        prefill_active: bool,
    ) -> Result<(usize, u64), EngError> {
        if !self.cassette_overrides.is_empty() {
            return Ok((0, 0));
        }
        let Some(cuda) = self.cuda.as_ref() else {
            return Ok((0, 0));
        };
        let layers = self.expert_layers(spec, u64::MAX, false, true)?;
        cuda.restore_experts_on_slack(&layers, &self.mapping, slack_bytes, prefill_active)
    }

    pub(in crate::family::inkling::inkling2) fn prepare_prefill_residency(
        &self,
        spec: &super::TextSpec,
        populated_tokens: usize,
        needed_tokens: usize,
        total_fresh_prefill_tokens: usize,
    ) -> Result<bool, EngError> {
        if !self.cassette_overrides.is_empty() {
            return Ok(false);
        }
        let Some(cuda) = self.cuda.as_ref() else {
            return Ok(false);
        };
        let layers = self.expert_layers(spec, u64::MAX, false, true)?;
        cuda.prepare_prefill_residency(
            &layers,
            &self.mapping,
            populated_tokens,
            needed_tokens,
            total_fresh_prefill_tokens,
        )
    }

    pub(in crate::family::inkling::inkling2) fn prepare_decode_residency(
        &self,
        spec: &super::TextSpec,
        expected_decode_tokens: usize,
    ) -> Result<bool, EngError> {
        if !self.cassette_overrides.is_empty() {
            return Ok(false);
        }
        let Some(cuda) = self.cuda.as_ref() else {
            return Ok(false);
        };
        let layers = self.expert_layers(spec, u64::MAX, false, true)?;
        cuda.prepare_decode_residency(&layers, expected_decode_tokens)
    }

    pub(in crate::family::inkling::inkling2) fn reset_phase_residency(
        &self,
    ) -> Result<bool, EngError> {
        let Some(cuda) = self.cuda.as_ref() else {
            return Ok(false);
        };
        cuda.reset_phase_residency()
    }

    pub(in crate::family::inkling::inkling2) fn observe_phase_throughput(
        &self,
        is_prefill: bool,
        tokens: usize,
        elapsed_ms: f64,
    ) {
        if let Some(cuda) = self.cuda.as_ref() {
            cuda.observe_phase_throughput(is_prefill, tokens, elapsed_ms);
        }
    }

    pub(in crate::family::inkling::inkling2) fn batched_experts(
        &self,
        names: [&str; 2],
        route: ResidentRoute<'_>,
        weight: impl Fn(usize) -> f32,
    ) -> Result<Option<Vec<f32>>, EngError> {
        let Some(cuda) = self.cuda.as_ref() else {
            return Ok(None);
        };
        let Some((mut source, dtypes)) = self.stream_source(names, route.layer)? else {
            return Ok(None);
        };
        if !dtypes.into_iter().all(DenseDtype::is_packed_gguf)
            || !cuda.batches_expert_layer(route.layer, dtypes)
        {
            return Ok(None);
        }
        let picks = route
            .ids
            .iter()
            .map(|&id| {
                Ok(GgufMoePick {
                    expert: u32::try_from(id).map_err(|_| bad("Inkling expert id overflows"))?,
                    gate_scale: super::expert_scale(source.scales[0], id)?,
                    down_scale: super::expert_scale(source.scales[1], id)?,
                    weight: weight(id),
                })
            })
            .collect::<Result<Vec<_>, EngError>>()?;
        // The single-expert path handles zero scales without reading that weight matrix.
        if picks.is_empty()
            || picks
                .iter()
                .any(|pick| pick.gate_scale == 0.0 || pick.down_scale == 0.0)
        {
            return Ok(None);
        }
        cuda.expert_group(
            &mut source,
            ExpertGroup {
                route,
                dtypes,
                picks: &picks,
            },
        )
        .map(Some)
    }

    pub(in crate::family::inkling::inkling2) fn stream_experts(
        &self,
        names: [&str; 2],
        layer: u32,
        selected: &[usize],
        input: &[f32],
        activate: impl Fn(f32, f32) -> f32,
        combine: impl FnMut(usize, &[f32]),
    ) -> Result<bool, EngError> {
        let Some(cuda) = self.cuda.as_ref().filter(|cuda| cuda.streams_layer(layer)) else {
            return Ok(false);
        };
        let Some((mut source, dtypes)) = self.stream_source(names, layer)? else {
            return Ok(false);
        };
        // The binder limits routed expert count to 128, and route indices come from that layer.
        let ids: Vec<_> = selected
            .iter()
            .map(|&id| ExpertId {
                layer,
                expert: id as u32,
            })
            .collect();
        cuda.stream_experts(
            &mut source,
            RoutedExperts {
                ids: &ids,
                dtypes,
                input,
            },
            activate,
            combine,
        )
    }
}

#[test]
#[ignore = "requires a leased CUDA device and the resident Inkling GGUF"]
fn resident_prefill_scatter_matches_single_rows_across_tiles() {
    use crate::family::inkling::inkling2::{
        cpu_forward::{CpuForward, sigmoid},
        cpu_weights::Weights,
    };
    use std::{env, path::Path};

    let checkpoint = env::var_os("FIFI_INKLING_MODEL_DIR").expect("set the Inkling GGUF");
    let mut model = CpuForward::open(Path::new(&checkpoint), 128).unwrap();
    model.enable_cuda(0).unwrap();
    let Weights::Gguf(weights) = &model.weights else {
        panic!("resident prefill fixture requires GGUF weights");
    };
    let names = [
        "model.llm.layers.0.mlp.experts.w13_weight",
        "model.llm.layers.0.mlp.experts.w2_weight",
    ];
    let hidden = model.spec.hidden_size as usize;
    let inputs = (0..96)
        .map(|row| {
            (0..hidden)
                .map(|col| ((row * 17 + col * 13) % 61) as f32 / 31.0 - 1.0)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let picks = [[0, 16], [17, 16], [16, 0], [17, 0]];
    let routes = inputs
        .iter()
        .enumerate()
        .map(|(row, input)| PrefillRoute {
            ids: &picks[row % picks.len()],
            input,
        })
        .collect::<Vec<_>>();
    let activate = |gate: f32, up: f32| gate * sigmoid(gate) * up;

    let batch = weights
        .prefill_experts(names, 0, &routes, activate)
        .unwrap()
        .expect("enable resident packed prefill");
    assert_eq!(batch.len(), routes.len());
    for (row, (route, contributions)) in routes.iter().zip(batch).enumerate() {
        assert_eq!(contributions.len(), route.ids.len());
        for (&expert, actual) in route.ids.iter().zip(contributions) {
            let id = ExpertId {
                layer: 0,
                expert: expert as u32,
            };
            let gates = weights.expert(names[0], id, route.input).unwrap();
            let mid = gates
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[gate, up]| activate(gate, up))
                .collect::<Vec<_>>();
            let expected = weights.expert(names[1], id, &mid).unwrap();
            assert_eq!(actual.len(), expected.len());
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(&a, b)| a.to_bits() == b.to_bits()),
                "resident tile differed at row {row}, expert {expert}"
            );
        }
    }
}
