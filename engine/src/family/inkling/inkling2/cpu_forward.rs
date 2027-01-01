//! Text execution for Inkling 2 Mini, including CUDA-backed projections.

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
use crate::family::inkling::inkling2::switches::Switch;
use std::{borrow::Cow, fs, path::Path, sync::Arc};

use serde::Deserialize;

use super::{
    Attention, LayerVisit, TextSpec, bad,
    cpu_attention::VisitState,
    cpu_weights::{NativeWeights, Weights},
    gguf_weights::{GgufPlan, Metadata, gguf_path},
    phase_profile::{PhaseProfile, Span, Work},
};
use crate::family::kv_format::{KvFormat, KvTransformMeta};
use crate::{EngError, expert_tier::ExpertId};

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod controller_batch;
mod depth_mix;
#[cfg(test)]
mod numerical_trace;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod prefill;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod quality_run;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
mod resident_visit;
mod window;

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) use super::cuda_projection::gguf::attention::AttentionKvPart;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) use resident_visit::TokenGraphState;

use depth_mix::Stream;

pub(super) const MIX_EPS: f32 = 1e-6;
/// How a prompt's independent per-row host work is split over threads.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(super) const PROMPT_ROW_SPLIT: crate::family::host_rows::RowSplit =
    crate::family::host_rows::RowSplit {
        max_threads: 8,
        min_rows: 16,
    };
pub(super) const ROUTE_NORMALIZATION_FLOOR: f32 = 1.0 / 16384.0;

/// The route of one row's router logits, without recording it.
fn route_scores(mut scores: Vec<f32>, bias: &[f32], top_k: usize) -> Result<MoeRoute, EngError> {
    for score in &mut scores {
        *score = sigmoid(*score);
    }
    let selected = route(&scores, bias, top_k)?;
    let total = selected
        .iter()
        .map(|&id| scores[id])
        .sum::<f32>()
        .max(ROUTE_NORMALIZATION_FLOOR);
    Ok(MoeRoute {
        selected,
        scores,
        total,
    })
}

/// One recorded routing of a tapped run: visit, position, selected experts, selection margin.
#[cfg(test)]
type Routed = (usize, usize, Vec<usize>, f32);

// Test tooling of the numerical trace: the experts every visit routed for every row, as
// `(visit, position, selected, margin)` in routing order. A tapped run records; `routed_take`
// drains.
#[cfg(test)]
thread_local! {
    static ROUTED: std::cell::RefCell<Vec<Routed>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub(super) fn routed_take() -> Vec<Routed> {
    ROUTED.with_borrow_mut(std::mem::take)
}

#[cfg(test)]
fn record_routed(layer: usize, position: usize, selected: &[usize], margin: f32) {
    ROUTED.with_borrow_mut(|log| log.push((layer, position, selected.to_vec(), margin)));
}

// The f64 routing decision of the same router inputs (`FIFI_NUMERICAL_TRACE_ROUTER_F64`): the
// operands both sides use, each product exact in f64, so the decision carries the order alone.
#[cfg(test)]
thread_local! {
    static ROUTED_F64: std::cell::RefCell<Vec<Routed>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub(super) fn routed_f64_take() -> Vec<Routed> {
    ROUTED_F64.with_borrow_mut(std::mem::take)
}

// Test tooling of the numerical trace: the device decisions whose selected set differs from the
// host rule's on the same logits, as `(visit, position, rule, device)`.
#[cfg(test)]
type DeviceRuleDiffers = (usize, usize, Vec<usize>, Vec<usize>);

#[cfg(test)]
thread_local! {
    static DEVICE_RULE_DIFFERS: std::cell::RefCell<Vec<DeviceRuleDiffers>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub(super) fn device_rule_differs_take() -> Vec<DeviceRuleDiffers> {
    DEVICE_RULE_DIFFERS.with_borrow_mut(std::mem::take)
}

#[cfg(test)]
fn router_f64_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FIFI_NUMERICAL_TRACE_ROUTER_F64").is_ok_and(|v| v == "1"))
}

// Test tooling of the numerical trace, the second host pass: the residual that enters a visit
// of the next row in place of the computed one, by state slot. `inject_arm` loads the slots of
// one row and a visit consumes its slot; `inject_clear` reports the slots no visit consumed.
#[cfg(test)]
thread_local! {
    static INJECTED_RESIDUAL: std::cell::RefCell<std::collections::BTreeMap<usize, Vec<f32>>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

#[cfg(test)]
pub(super) fn inject_arm(residuals: std::collections::BTreeMap<usize, Vec<f32>>) {
    INJECTED_RESIDUAL.with_borrow_mut(|armed| *armed = residuals);
}

#[cfg(test)]
fn injected_residual(slot: usize) -> Option<Vec<f32>> {
    INJECTED_RESIDUAL.with_borrow_mut(|armed| armed.remove(&slot))
}

#[cfg(test)]
pub(super) fn inject_clear() -> Vec<usize> {
    INJECTED_RESIDUAL
        .with_borrow_mut(std::mem::take)
        .into_keys()
        .collect()
}

/// Stores the f64 routing decision of the keys `sigmoid(logit) + bias` of f64 logits.
#[cfg(test)]
fn record_route_f64(
    layer: usize,
    position: usize,
    logits: impl ExactSizeIterator<Item = f64>,
    bias: &[f32],
    count: usize,
) {
    let keys = logits
        .zip(bias)
        .map(|(logit, bias)| (1.0 + (-logit).exp()).recip() + f64::from(*bias))
        .collect();
    let (selected, margin) = route_f64(keys, count);
    ROUTED_F64.with_borrow_mut(|log| log.push((layer, position, selected, margin as f32)));
}

/// The route of keys in f64: by key descending, ties by the lower expert, as `route`. Returns the
/// selected experts and the gap between the last selected key and the first unselected one.
#[cfg(test)]
fn route_f64(keys: Vec<f64>, count: usize) -> (Vec<usize>, f64) {
    let mut order: Vec<(usize, f64)> = keys.into_iter().enumerate().collect();
    order.sort_unstable_by(|(left_id, left), (right_id, right)| {
        right.total_cmp(left).then_with(|| left_id.cmp(right_id))
    });
    let margin = order
        .get(count.wrapping_sub(1))
        .zip(order.get(count))
        .map_or(f64::INFINITY, |(kept, next)| kept.1 - next.1);
    (
        order.into_iter().take(count).map(|(id, _)| id).collect(),
        margin,
    )
}

/// The gap between the last selected key and the first unselected one. A key perturbation exceeding
/// that gap changes the routing.
#[cfg(test)]
fn routing_margin(scores: &[f32], bias: &[f32], count: usize) -> f32 {
    let mut keys: Vec<f32> = scores
        .iter()
        .zip(bias)
        .map(|(score, bias)| score + bias)
        .collect();
    keys.sort_by(|left, right| right.total_cmp(left));
    keys.get(count.wrapping_sub(1))
        .zip(keys.get(count))
        .map_or(f32::INFINITY, |(kept, next)| kept - next)
}

#[derive(Deserialize)]
struct CpuConfig {
    eos_token_id: u32,
    text_config: TextMath,
}

#[derive(Deserialize)]
pub(super) struct TextMath {
    pub(super) d_rel: usize,
    pub(super) rel_extent: usize,
    pub(super) sconv_kernel_size: usize,
    pub(super) rms_norm_eps: f32,
    pub(super) qk_l2_clip_threshold: f32,
    pub(super) rel_l2_clip_threshold: f32,
    log_scaling_n_floor: usize,
    log_scaling_alpha: f32,
    final_logit_softcapping: f32,
    mlp_gate_softcap: f32,
    mlp_up_softcap: f32,
    route_scale: f32,
    q_bias: bool,
    o_bias: bool,
    attn_res_normalize_values: bool,
    use_value_norm_no_gamma: bool,
    use_gate_bias: bool,
}

impl TextMath {
    fn expert_activation(&self, gate: f32, up: f32) -> f32 {
        softcap(gate, self.mlp_gate_softcap) * sigmoid(gate) * softcap(up, self.mlp_up_softcap)
    }

    /// The factor of the clipped query and relative coefficients of a visit at `position`. It is
    /// `1 + alpha * ln((position + 1) / floor)` on a global visit past the floor. It is exactly
    /// 1 on a local visit and through the floor.
    pub(super) fn query_scale(&self, attention: Attention, position: usize) -> f32 {
        let rows = position + 1;
        if attention == Attention::Local || rows <= self.log_scaling_n_floor {
            return 1.0;
        }
        // The log runs in double and is rounded once, as on the device.
        let ratio = rows as f32 / self.log_scaling_n_floor as f32;
        1.0 + self.log_scaling_alpha * f64::from(ratio).ln() as f32
    }

    /// [`Self::query_scale`] as the device applies it, for a visit of `attention`.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn log_scale(
        &self,
        attention: Attention,
    ) -> Option<crate::kernels::cuda::resident::relative_attention::LogScale> {
        (attention == Attention::Global).then_some(
            crate::kernels::cuda::resident::relative_attention::LogScale {
                floor: self.log_scaling_n_floor as u32,
                alpha: self.log_scaling_alpha,
            },
        )
    }
}

/// Formats Inkling-2's persisted KV numeric-path identity, including the admitted prefill chunk
/// geometry (`prefill_rows`). Thus cross-geometry snapshots that differ in GEMM accumulation order
/// stay isolated in separate namespaces.
pub(super) fn format_disk_numeric_path(
    backend: super::TextBackend,
    prefill_rows: usize,
    math: &TextMath,
    dspark: &str,
) -> String {
    format!(
        "inkling2 backend={} prefill_rows={prefill_rows} kv=f32 sconv={} log=({},0x{:08x}) clip=(0x{:08x},0x{:08x}) rel=({},{}) eps=0x{:08x} dspark={dspark}",
        backend.name(),
        math.sconv_kernel_size,
        math.log_scaling_n_floor,
        math.log_scaling_alpha.to_bits(),
        math.qk_l2_clip_threshold.to_bits(),
        math.rel_l2_clip_threshold.to_bits(),
        math.d_rel,
        math.rel_extent,
        math.rms_norm_eps.to_bits(),
    )
}

pub(crate) struct CpuForward {
    pub(super) spec: TextSpec,
    pub(super) math: TextMath,
    // Drop resident_token (and its captured CUDA graphs), park staging, prefill_pool, and shared_embed before weights frees device buffers.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) resident_token: Option<resident_visit::TokenWorkspace>,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) park: Option<crate::family::session_park::SessionParkStore>,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    prefill_pool: std::cell::RefCell<prefill::PrefillPool>,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    shared_embed:
        std::cell::RefCell<Option<std::rc::Rc<crate::kernels::cuda::resident::embed::EmbedTable>>>,
    pub(super) weights: Weights,
    pub(crate) context: usize,
    pub(super) phase_profile: Option<Box<PhaseProfile>>,
    pub(super) serve: Option<ServeState>,
    pub(super) numerical_terms: Option<crate::family::execution_identity::NumericalTerms>,
    request_prompt_tokens: Option<usize>,
    request_decode_limit: Option<u32>,
    pub(crate) visits: Vec<LayerVisit>,
    pub(crate) state: Vec<VisitState>,
    pub(crate) position: usize,
    pub(crate) failed: bool,
    eos_token_id: u32,
    taps: Vec<usize>,
    features: Vec<Arc<[f32]>>,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    draft_lineage: Arc<()>,
    window: Option<window::PendingWindow>,
    window_limit: usize,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    grouped_verify: bool,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    grouped_draft_prefill: bool,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    resident_visit: std::cell::RefCell<Option<resident_visit::Workspace>>,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    decode_pressure_probe_tick: u32,
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    last_idle_restore_probe: Option<std::time::Instant>,
    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    resident_pair: [std::cell::RefCell<Option<resident_visit::Pair>>; 2],
    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    device_streaming_restore: Option<DeviceStreamingRestore>,
}

#[cfg(any(
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
    all(feature = "native-cuda", target_os = "linux")
))]
type DeviceStreamingRestore = crate::family::step::state_disk::RowStreamingReassembler;

pub(super) struct PrefixState {
    position: usize,
    visits: Vec<VisitState>,
    features: Vec<Arc<[f32]>>,
}

pub(super) struct ServeState {
    pub(super) snapshot_shape: crate::family::step::snapshot::SnapshotShape,
    pub(super) prefill_rows: usize,
    pub(super) generation: u64,
}

/// Geometry required to pack and unpack [`PrefixState`] into the shared versioned
/// [`crate::family::step::snapshot::StateSnapshot`] format (`step-state-v2`).
pub(super) struct InklingSnapshotSpec {
    visits: Vec<LayerVisit>,
    context: usize,
    past: usize,
    hidden: usize,
    swa_kv_heads: u64,
    swa_head_dim: u64,
    global_kv_heads: u64,
    global_head_dim: u64,
    window: usize,
    taps: Vec<usize>,
    local_kv_format: crate::family::kv_format::KvFormat,
    global_kv_format: crate::family::kv_format::KvFormat,
    kv_transform: crate::family::kv_format::KvTransformMeta,
}

impl InklingSnapshotSpec {
    #[cfg(test)]
    pub(super) fn from_text_spec_for_test(
        spec: &TextSpec,
        context: usize,
        sconv_kernel_size: usize,
    ) -> Self {
        Self {
            visits: spec.visits(),
            context,
            past: sconv_kernel_size.saturating_sub(1),
            hidden: spec.hidden_size as usize,
            swa_kv_heads: spec.swa_num_key_value_heads,
            swa_head_dim: spec.swa_head_dim,
            global_kv_heads: spec.num_key_value_heads,
            global_head_dim: spec.head_dim,
            window: spec.sliding_window_size as usize,
            taps: Vec::new(),
            local_kv_format: crate::family::kv_format::KvFormat::F32,
            global_kv_format: crate::family::kv_format::KvFormat::F32,
            kv_transform: crate::family::kv_format::KvTransformMeta::NONE,
        }
    }

    fn visit_dims(&self, attention: Attention) -> (u64, u64, usize) {
        match attention {
            Attention::Local => (
                self.swa_kv_heads,
                self.swa_head_dim,
                (self.swa_kv_heads * self.swa_head_dim) as usize,
            ),
            Attention::Global => (
                self.global_kv_heads,
                self.global_head_dim,
                (self.global_kv_heads * self.global_head_dim) as usize,
            ),
        }
    }

    fn visit_conv_bytes(&self, attention: Attention) -> Result<usize, EngError> {
        let (_, _, kv_width) = self.visit_dims(attention);
        let row_floats = kv_width
            .checked_mul(2)
            .and_then(|v| v.checked_add(self.hidden.checked_mul(2)?))
            .ok_or_else(|| bad("Inkling snapshot conv width overflow"))?;
        self.past
            .checked_mul(row_floats)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("Inkling snapshot conv size overflow"))
    }

    pub(super) fn shape(&self) -> Result<crate::family::step::snapshot::SnapshotShape, EngError> {
        use crate::family::kv_format::{KvFormat, KvRowShape};
        use crate::family::step::layout::{
            AttentionSpec, RecurrentKind, SlidingWindow, StepStateLayout,
        };
        use crate::family::step::snapshot::SnapshotShape;

        let mut total_conv_bytes = 0usize;
        for v in &self.visits {
            let visit_bytes = self.visit_conv_bytes(v.attention)?;
            total_conv_bytes = total_conv_bytes
                .checked_add(visit_bytes)
                .ok_or_else(|| bad("Inkling snapshot conv slab overflow"))?;
        }
        let mut builder = StepStateLayout::builder(self.context);
        if total_conv_bytes > 0 {
            builder = builder.recurrent_with_kind(RecurrentKind::Conv, 1, total_conv_bytes / 4, 0);
        }
        let sliding = SlidingWindow::new(self.window, 0, self.window)?;
        for visit in &self.visits {
            let (heads_kv, head_dim, _) = self.visit_dims(visit.attention);
            let window = (visit.attention == Attention::Local).then_some(sliding);
            let format = match visit.attention {
                Attention::Local => self.local_kv_format,
                Attention::Global => self.global_kv_format,
            };
            builder = builder.push_attention(
                AttentionSpec::uniform(format, KvRowShape { heads_kv, head_dim }, window)
                    .with_transform(self.kv_transform),
            );
        }
        if !self.taps.is_empty() {
            builder = builder.push_attention(AttentionSpec::single_plane(
                KvFormat::F32,
                KvRowShape {
                    heads_kv: self.taps.len() as u64,
                    head_dim: self.hidden as u64,
                },
                None,
            ));
        }
        let layout = builder.finalize()?;
        SnapshotShape::from_layout(&layout, 0)
    }

    /// Packs a materialized [`PrefixState`] into a canonical [`StateSnapshot`]. For a true
    /// `admit_host`, checks host memory room before allocating the staging buffer.
    #[cfg(test)]
    pub(super) fn pack(
        &self,
        state: &PrefixState,
        admit_host: bool,
    ) -> Result<crate::family::step::snapshot::StateSnapshot, EngError> {
        let shape = self.shape()?;
        self.pack_with_shape(&shape, state, admit_host)
    }

    pub(super) fn pack_with_shape(
        &self,
        shape: &crate::family::step::snapshot::SnapshotShape,
        state: &PrefixState,
        admit_host: bool,
    ) -> Result<crate::family::step::snapshot::StateSnapshot, EngError> {
        use crate::family::step::snapshot::StateSnapshot;

        if state.visits.len() != self.visits.len() {
            return Err(bad(format!(
                "Inkling snapshot visit count {} != expected {}",
                state.visits.len(),
                self.visits.len()
            )));
        }
        let expected_features = if self.taps.is_empty() {
            0
        } else {
            state.position
        };
        if state.features.len() != expected_features {
            return Err(bad(format!(
                "Inkling snapshot DSpark feature count {} != expected {expected_features}",
                state.features.len()
            )));
        }
        let total = shape.bytes(state.position)?;
        if admit_host
            && let Some(room) = crate::family::mem::entry_room_bytes("inkling2")
            && (total as u64) > room
        {
            return Err(EngError::MemoryPlan(format!(
                "inkling2: snapshot staging ({total} B) exceeds host room ({room} B)"
            )));
        }
        let mut buf = Vec::with_capacity(total);
        // 1. Fixed convolution ring across all visits.
        for (visit_spec, visit_state) in self.visits.iter().zip(&state.visits) {
            if visit_state.position() != state.position {
                return Err(bad(format!(
                    "Inkling snapshot visit {} position {} != state position {}",
                    visit_spec.state_slot,
                    visit_state.position(),
                    state.position
                )));
            }
            let (_, _, kv_width) = self.visit_dims(visit_spec.attention);
            visit_state.append_convs_le(self.past, kv_width, self.hidden, &mut buf)?;
        }
        // 2. Per-visit K then V planes in canonical logical order (oldest first).
        for (visit_spec, visit_state) in self.visits.iter().zip(&state.visits) {
            let (_, _, kv_width) = self.visit_dims(visit_spec.attention);
            let rows = match visit_spec.attention {
                Attention::Local => state.position.min(self.window),
                Attention::Global => state.position,
            };
            visit_state.append_kv_planes_le(rows, kv_width, &mut buf)?;
        }
        // 3. Optional DSpark conditioning features (single plane, oldest first).
        if !self.taps.is_empty() {
            let feat_width = self.taps.len() * self.hidden;
            for (pos, row) in state.features.iter().enumerate() {
                if row.len() != feat_width {
                    return Err(bad(format!(
                        "Inkling snapshot feature[{pos}] width {} != expected {feat_width}",
                        row.len()
                    )));
                }
                for &val in row.iter() {
                    buf.extend_from_slice(&val.to_le_bytes());
                }
            }
        }
        if buf.len() != total {
            return Err(bad(format!(
                "Inkling snapshot packed {} B != shape {} B",
                buf.len(),
                total
            )));
        }
        StateSnapshot::from_parts(shape.clone(), state.position, buf)
    }

    /// Unpacks a checked [`StateSnapshot`] into a materialized host [`PrefixState`], failing closed
    /// on any shape, length, or DSpark-conditioning mismatch.
    pub(super) fn unpack(
        &self,
        snap: &crate::family::step::snapshot::StateSnapshot,
    ) -> Result<PrefixState, EngError> {
        let expected_shape = self.shape()?;
        if snap.shape() != &expected_shape {
            return Err(bad("Inkling snapshot shape does not match active load"));
        }
        self.unpack_bytes(&expected_shape, snap.fed(), snap.buffer())
    }

    pub(super) fn unpack_bytes(
        &self,
        expected_shape: &crate::family::step::snapshot::SnapshotShape,
        fed: usize,
        data: &[u8],
    ) -> Result<PrefixState, EngError> {
        let expected_bytes = expected_shape.bytes(fed)?;
        if data.len() != expected_bytes {
            return Err(bad(format!(
                "Inkling snapshot buffer {} B != expected {expected_bytes} B",
                data.len()
            )));
        }

        let mut conv_spans = Vec::with_capacity(self.visits.len());
        let mut cursor = 0usize;
        for visit_spec in &self.visits {
            let len = self.visit_conv_bytes(visit_spec.attention)?;
            conv_spans.push((cursor, cursor + len));
            cursor += len;
        }

        let mut visits = Vec::with_capacity(self.visits.len());
        for (visit_spec, (conv_start, conv_end)) in self.visits.iter().zip(conv_spans) {
            let (_, _, kv_width) = self.visit_dims(visit_spec.attention);
            let rows = match visit_spec.attention {
                Attention::Local => fed.min(self.window),
                Attention::Global => fed,
            };
            let plane_bytes = rows * kv_width * 4;
            let k_slice = &data[cursor..cursor + plane_bytes];
            cursor += plane_bytes;
            let v_slice = &data[cursor..cursor + plane_bytes];
            cursor += plane_bytes;
            visits.push(VisitState::from_snapshot_parts(
                fed,
                self.past,
                kv_width,
                self.hidden,
                rows,
                &data[conv_start..conv_end],
                k_slice,
                v_slice,
            )?);
        }

        let mut features = Vec::new();
        if !self.taps.is_empty() {
            let feat_width = self.taps.len() * self.hidden;
            let row_bytes = feat_width * 4;
            let feat_bytes = fed * row_bytes;
            let feat_slice = &data[cursor..cursor + feat_bytes];
            cursor += feat_bytes;
            features.reserve(fed);
            for chunk in feat_slice.chunks_exact(row_bytes) {
                let mut row = Vec::with_capacity(feat_width);
                for &word in chunk.as_chunks::<4>().0 {
                    row.push(f32::from_le_bytes(word));
                }
                features.push(Arc::from(row));
            }
        }
        if cursor != data.len() {
            return Err(bad(format!(
                "Inkling snapshot trailing bytes: consumed {cursor} of {}",
                data.len()
            )));
        }
        Ok(PrefixState {
            position: fed,
            visits,
            features,
        })
    }
}

struct ForwardRow {
    head_input: Option<Vec<f32>>,
    features: Option<Arc<[f32]>>,
}

/// Capture the residual entering each selected execution visit, followed by the normalized head
/// input for a selected final position.
struct TapRow<'a> {
    pending: &'a [usize],
    values: Vec<f32>,
}

impl<'a> TapRow<'a> {
    fn new(pending: &'a [usize], width: usize) -> Self {
        Self {
            pending,
            values: Vec::with_capacity(pending.len() * width),
        }
    }

    fn wants(&self, visit: usize) -> bool {
        self.pending.first() == Some(&visit)
    }

    fn capture(&mut self, visit: usize, hidden: &[f32]) {
        if self.wants(visit) {
            self.values.extend_from_slice(hidden);
            self.pending = &self.pending[1..];
        }
    }

    fn finish(self) -> Option<Arc<[f32]>> {
        debug_assert!(self.pending.is_empty());
        (!self.values.is_empty()).then(|| self.values.into())
    }
}

struct MessageBank {
    first_block: usize,
    stream: Stream,
}

#[derive(Clone, Copy)]
enum Role {
    Query,
    Key,
    Value,
    Mlp,
}

const ATTENTION_ROLES: [(Role, &str); 3] = [
    (Role::Query, "q_input_norm"),
    (Role::Key, "k_input_norm"),
    (Role::Value, "v_input_norm"),
];

struct ControlInput {
    gate: Vec<f32>,
    message: Vec<f32>,
}

impl Role {
    fn name(self) -> &'static str {
        match self {
            Self::Query => "attn",
            Self::Key => "k",
            Self::Value => "v",
            Self::Mlp => "mlp",
        }
    }
}

#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) mod metal_prefill_stage_profile {
    use std::sync::{Mutex, OnceLock};

    #[derive(Clone, Copy, Default, Debug)]
    pub(crate) struct StageUs {
        pub(crate) attn_ctrl_us: u64,
        pub(crate) attn_proj_us: u64,
        pub(crate) rel_attn_wo_us: u64,
        pub(crate) mlp_ctrl_us: u64,
        pub(crate) router_us: u64,
        pub(crate) experts_us: u64,
        pub(crate) finish_us: u64,
        pub(crate) visits: u64,
    }

    static ACC: OnceLock<Mutex<StageUs>> = OnceLock::new();

    pub(crate) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("FIFI_INKLING_PREFILL_STAGE_PROFILE").is_some_and(|v| v == "1")
        })
    }

    #[cfg(test)]
    pub(crate) fn reset() {
        if let Ok(mut g) = ACC.get_or_init(|| Mutex::new(StageUs::default())).lock() {
            *g = StageUs::default();
        }
    }

    #[cfg(test)]
    pub(crate) fn snapshot() -> StageUs {
        ACC.get_or_init(|| Mutex::new(StageUs::default()))
            .lock()
            .map(|g| *g)
            .unwrap_or_default()
    }

    pub(super) fn record(s: StageUs) {
        if let Ok(mut g) = ACC.get_or_init(|| Mutex::new(StageUs::default())).lock() {
            g.attn_ctrl_us += s.attn_ctrl_us;
            g.attn_proj_us += s.attn_proj_us;
            g.rel_attn_wo_us += s.rel_attn_wo_us;
            g.mlp_ctrl_us += s.mlp_ctrl_us;
            g.router_us += s.router_us;
            g.experts_us += s.experts_us;
            g.finish_us += s.finish_us;
            g.visits += 1;
        }
    }
}

impl CpuForward {
    /// Reads the model specification (and any GGUF file length) without allocating KV.
    pub(super) fn inspect_spec(directory: &Path) -> Result<(TextSpec, u64), EngError> {
        if let Some(path) = gguf_path(directory)? {
            let file_bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            return Ok((GgufPlan::open(&path)?.spec, file_bytes));
        }
        let bytes = fs::read(directory.join("config.json"))
            .map_err(|error| bad(format!("read text configuration: {error}")))?;
        Ok((TextSpec::from_config(&bytes)?, 0))
    }

    pub(crate) fn open(directory: &Path, context: usize) -> Result<Self, EngError> {
        let (spec, config, weights) = if let Some(path) = gguf_path(directory)? {
            let plan = GgufPlan::open(&path)?;
            let config = CpuConfig::from_gguf(&plan, context)?;
            let (spec, weights) = plan.map(&path)?;
            (spec, config, Weights::Gguf(Box::new(weights)))
        } else {
            let bytes = fs::read(directory.join("config.json"))
                .map_err(|error| bad(format!("read text configuration: {error}")))?;
            let spec = TextSpec::from_config(&bytes)?;
            let config = CpuConfig::parse(&bytes, &spec, context)?;
            let weights = NativeWeights::open(directory, &spec)?;
            (spec, config, Weights::Native(Box::new(weights)))
        };
        Ok(Self::from_parts(spec, config, weights, context))
    }

    #[cfg(all(
        test,
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    ))]
    pub(crate) fn open_synthetic(directory: &Path, context: usize) -> Result<Self, EngError> {
        let bytes = fs::read(directory.join("config.json"))
            .map_err(|error| bad(format!("read text configuration: {error}")))?;
        let spec = TextSpec::from_config(&bytes)?;
        let config: CpuConfig = serde_json::from_slice(&bytes)
            .map_err(|error| bad(format!("read text forward parameters: {error}")))?;
        config.text_config.validate_common(context, &spec)?;
        let weights = NativeWeights::open(directory, &spec)?;
        Ok(Self::from_parts(
            spec,
            config,
            Weights::Native(Box::new(weights)),
            context,
        ))
    }

    fn from_parts(spec: TextSpec, config: CpuConfig, weights: Weights, context: usize) -> Self {
        let gguf = matches!(&weights, Weights::Gguf(_));
        let profile = (gguf
            && std::env::var("FIFI_INKLING_GGUF_PHASE_PROFILE").as_deref() == Ok("1"))
            || std::env::var("FIFI_INKLING_METAL_PHASE_PROFILE").as_deref() == Ok("1");
        let visits = spec.visits();
        let state = (0..visits.len()).map(|_| VisitState::default()).collect();
        Self {
            spec,
            math: config.text_config,
            weights,
            context,
            phase_profile: profile.then(Box::default),
            serve: None,
            numerical_terms: None,
            visits,
            state,
            position: 0,
            failed: false,
            eos_token_id: config.eos_token_id,
            taps: Vec::new(),
            features: Vec::new(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            draft_lineage: Arc::new(()),
            window: None,
            window_limit: 0,
            request_prompt_tokens: None,
            request_decode_limit: None,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            grouped_verify: false,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            grouped_draft_prefill: false,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            resident_visit: Default::default(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            resident_token: None,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            park: None,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            prefill_pool: Default::default(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            shared_embed: Default::default(),
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            decode_pressure_probe_tick: 0,
            #[cfg(all(feature = "native-cuda", target_os = "linux"))]
            last_idle_restore_probe: None,
            #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
            resident_pair: Default::default(),
            #[cfg(any(
                all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
                all(feature = "native-cuda", target_os = "linux")
            ))]
            device_streaming_restore: None,
        }
    }

    pub(super) fn phase_span(&self, work: Work) -> Option<Span<'_>> {
        self.phase_profile.as_ref()?.span(work)
    }

    pub(super) fn hidden(&self) -> usize {
        self.spec.hidden_size as usize
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn has_shared_embedding(&self) -> bool {
        self.shared_embed.borrow().is_some()
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn release_unshared_embedding(&self) {
        let mut slot = self.shared_embed.borrow_mut();
        if slot
            .as_ref()
            .is_some_and(|table| std::rc::Rc::strong_count(table) == 1)
        {
            *slot = None;
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn shared_embedding(
        &self,
        ctx: &crate::kernels::cuda::CudaContext,
    ) -> Result<Option<std::rc::Rc<crate::kernels::cuda::resident::embed::EmbedTable>>, EngError>
    {
        if let Some(table) = self.shared_embed.borrow().as_ref() {
            return Ok(Some(std::rc::Rc::clone(table)));
        }
        let Weights::Gguf(weights) = &self.weights else {
            return Ok(None);
        };
        let Some(table) = weights.resident_embedding(ctx)? else {
            return Ok(None);
        };
        let shared = std::rc::Rc::new(table);
        *self.shared_embed.borrow_mut() = Some(std::rc::Rc::clone(&shared));
        Ok(Some(shared))
    }

    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(super) fn enable_cuda(&mut self, host_reserve: u64) -> Result<(), EngError> {
        self.enable_cuda_with_pooled(host_reserve, None)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn enable_cuda_with_pooled(
        &mut self,
        host_reserve: u64,
        pooled_initial_cells: Option<usize>,
    ) -> Result<(), EngError> {
        let attention = super::cuda_projection::gguf::attention::Config {
            context: self.context,
            relative_dims: self.math.d_rel,
            relative_extent: self.math.rel_extent,
            pooled_initial_cells,
        };
        let config = super::gguf_weights::CudaConfig {
            attention,
            draft_target: self.draft_window_enabled(),
        };
        self.weights
            .enable_cuda(&self.spec, self.math.rms_norm_eps, host_reserve, config)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn draft_cuda_context(&self) -> Option<&crate::kernels::cuda::CudaContext> {
        match &self.weights {
            Weights::Gguf(weights) => weights.cuda_context(),
            Weights::Native(_) => None,
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn draft_target_reserve_credit(&self) -> u64 {
        self.cuda_resident_ref()
            .and_then(|c| c.resident_attention())
            .map_or(0, |(_, attention)| attention.reserve_credit())
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn enable_cuda_draft_head(&mut self, cap: f32) -> Result<(), EngError> {
        let Weights::Gguf(weights) = &mut self.weights else {
            return Err(bad("CUDA draft head requires an Inkling GGUF target"));
        };
        weights.enable_cuda_draft_head(cap)
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    #[allow(
        dead_code,
        reason = "staged Metal path for Inkling 2 Mini qualification"
    )]
    pub(crate) fn enable_metal(&mut self) -> Result<(), EngError> {
        self.enable_metal_with_global_kv_format(crate::kernels::metal::RelativeKvFormat::F16)
    }

    /// Enables native Metal execution with FP16 rings for local sliding-window visits and
    /// `global_format` (`F16` or `Int8`) rings for full-context global visits.
    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn enable_metal_with_global_kv_format(
        &mut self,
        global_format: crate::kernels::metal::RelativeKvFormat,
    ) -> Result<(), EngError> {
        let all_hd128 = self
            .visits
            .iter()
            .all(|v| self.heads(v.attention).width == crate::kernels::metal::RELATIVE_HEAD_DIM);
        let shapes: Vec<_> = if all_hd128 {
            self.visits
                .iter()
                .map(|v| {
                    let heads = self.heads(v.attention);
                    let format = match v.attention {
                        Attention::Local => crate::kernels::metal::RelativeKvFormat::F16,
                        Attention::Global => global_format,
                    };
                    crate::kernels::metal::RelativeAttentionShape {
                        query_heads: heads.query,
                        kv_heads: heads.kv,
                        relative_dims: self.math.d_rel,
                        relative_extent: self.math.rel_extent,
                        capacity: self.kv_capacity(v.attention),
                        format,
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        self.weights.enable_metal_with_rings(&shapes)
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn has_metal(&self) -> bool {
        self.weights.has_metal()
    }

    /// Visit-major grouped Metal prefill that processes prompt tokens in chunks of up to 64 rows.
    /// One `MetalFrame` per stage per visit holds the batched BF16 projections (`dense_gemm`),
    /// causal resident Metal relative attention + `wo_ud`, and cross-pass controllers. The same
    /// per-stage frame holds the router and MoE experts (`fp_quant_moe`).
    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn prefill_metal_grouped(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        const CHUNK: usize = 64;
        if tokens.is_empty() {
            return Ok(());
        }
        if self.failed {
            return Err(bad(
                "a previous CPU forward failed and invalidated the sequence state",
            ));
        }
        if self.position.saturating_add(tokens.len()) > self.context
            || tokens
                .iter()
                .any(|&id| u64::from(id) >= self.spec.unpadded_vocab_size)
        {
            return Err(bad("token or sequence is outside the Inkling text limits"));
        }
        if !self.taps.is_empty() {
            return tokens
                .iter()
                .try_for_each(|&t| self.token(t, false).map(|_| ()));
        }

        if self.try_metal_resident_prefill(tokens)? {
            return Ok(());
        }

        self.sync_metal_resident_convs_to_host()?;

        self.window = None;
        self.failed = true;
        let mut state = std::mem::take(&mut self.state);
        let core_start = self.spec.core.core_start;
        let core_end = self.spec.core.core_end;
        let num_passes = self.spec.core.num_passes;
        let width = core_end - core_start;
        let suffix = core_start + num_passes * width;

        for chunk in tokens.chunks(CHUNK) {
            let mut streams: Vec<Stream> = chunk
                .iter()
                .map(|&id| self.embed(id))
                .collect::<Result<_, _>>()?;
            for &visit in &self.visits[..core_start] {
                self.metal_visit_grouped(visit, &mut state[visit.state_slot], &mut streams, None)?;
            }
            let preludes: Vec<Stream> = streams.clone();
            let mut banks: Option<Vec<MessageBank>> = None;
            for pass in 0..num_passes {
                let start = core_start + pass * width;
                if pass > 0 {
                    let next_banks: Vec<MessageBank> = streams
                        .iter_mut()
                        .zip(&preludes)
                        .map(|(stream, prelude)| MessageBank {
                            first_block: prelude.block_count() + 1,
                            stream: std::mem::replace(stream, prelude.clone()),
                        })
                        .collect();
                    banks = Some(next_banks);
                }
                for &visit in &self.visits[start..start + width] {
                    self.metal_visit_grouped(
                        visit,
                        &mut state[visit.state_slot],
                        &mut streams,
                        banks.as_deref(),
                    )?;
                }
            }
            for &visit in &self.visits[suffix..] {
                self.metal_visit_grouped(visit, &mut state[visit.state_slot], &mut streams, None)?;
            }
            self.position += chunk.len();
        }

        self.state = state;
        self.failed = false;
        if let Some((metal, _, _)) = self.weights.metal_ref() {
            metal.invalidate_resident_decode_convs();
        }
        Ok(())
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    fn sync_metal_resident_convs_to_host(&mut self) -> Result<(), EngError> {
        let Some((metal, _, _)) = self.weights.metal_ref() else {
            return Ok(());
        };
        if !metal.resident_decode_convs_active() {
            return Ok(());
        }
        if let Some(exported) = metal.export_resident_decode_convs(self.position)? {
            for (slot, tails) in self.state.iter_mut().zip(exported) {
                slot.set_metal_conv_tails(tails);
            }
        }
        metal.invalidate_resident_decode_convs();
        Ok(())
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    fn build_inkling_decode_config<'a>(
        visits: &'a [LayerVisit],
        spec: &TextSpec,
        math: &TextMath,
        hidden: usize,
        heads: super::cpu_attention::Heads,
    ) -> crate::family::inkling::metal_decode::InklingDecodeConfig<'a> {
        crate::family::inkling::metal_decode::InklingDecodeConfig {
            visits,
            core_start: spec.core.core_start,
            core_end: spec.core.core_end,
            num_passes: spec.core.num_passes,
            n_layers_per_attn_res_block: spec.n_layers_per_attn_res_block,
            hidden,
            gate_rank: spec.core.gate_rank as usize,
            q_heads: heads.query,
            kv_heads: heads.kv,
            d_rel: math.d_rel,
            rel_extent: math.rel_extent,
            n_routed_experts: spec.n_routed_experts as usize,
            top_k: spec.num_experts_per_tok as usize,
            vocab: spec.unpadded_vocab_size as usize,
            rms_norm_eps: math.rms_norm_eps,
            qk_l2_clip: math.qk_l2_clip_threshold,
            rel_l2_clip: math.rel_l2_clip_threshold,
            log_floor: math.log_scaling_n_floor as u32,
            log_alpha: math.log_scaling_alpha,
            mlp_caps: [math.mlp_gate_softcap, math.mlp_up_softcap],
            route_scale: math.route_scale,
            final_logit_softcap: math.final_logit_softcapping,
        }
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn metal_batched_decode_ready(&self) -> bool {
        crate::family::inkling::metal_decode::resident_decode_enabled()
            && self.taps.is_empty()
            && self.has_metal_relative_rings()
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn advance_metal_states(state: &mut [VisitState]) {
        for slot in state {
            slot.advance_metal_position();
        }
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn decode_metal_parts_resident(
        &self,
        parts: &mut [&mut crate::family::inkling::metal::MetalRelativePart],
        states: &[&[VisitState]],
        positions: &[usize],
        tokens: &[u32],
    ) -> Result<Option<Vec<Vec<f32>>>, EngError> {
        use crate::family::inkling::metal_decode::{
            ExportedVisitConvs, VisitConvTails, resident_decode_enabled,
        };
        if !resident_decode_enabled() || !self.taps.is_empty() {
            return Ok(None);
        }
        let Some((metal, meta, bytes)) = self.weights.metal_ref() else {
            return Ok(None);
        };
        if !metal.has_relative_rings() {
            return Ok(None);
        }
        if states.len() != parts.len()
            || positions.len() != parts.len()
            || tokens.len() != parts.len()
        {
            return Err(bad("Inkling Metal batched decode length mismatch"));
        }
        let embed_rows: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&id| self.embed(id).map(Stream::into_current))
            .collect::<Result<_, _>>()?;
        let owned_tails: Vec<Option<ExportedVisitConvs>> = parts
            .iter()
            .zip(states.iter())
            .map(|(part, st)| {
                (!part.conv_synced).then(|| st.iter().map(VisitState::metal_conv_tails).collect())
            })
            .collect();
        let tail_refs: Vec<Option<Vec<VisitConvTails<'_>>>> = owned_tails
            .iter()
            .map(|opt| {
                opt.as_ref().map(|rows| {
                    rows.iter()
                        .map(|t| VisitConvTails {
                            k: &t[0],
                            v: &t[1],
                            attn: &t[2],
                            mlp: &t[3],
                        })
                        .collect()
                })
            })
            .collect();
        let heads = self.heads(Attention::Global);
        let cfg = Self::build_inkling_decode_config(
            &self.visits,
            &self.spec,
            &self.math,
            self.hidden(),
            heads,
        );
        let weights = &self.weights;
        metal.decode_parts_resident(
            meta,
            bytes,
            &cfg,
            parts,
            positions,
            &embed_rows,
            &tail_refs,
            super::OUTPUT_HEAD,
            |name, len| Ok(weights.vec(name, len)?.into_owned()),
            |name, row, width| Ok(weights.row(name, row, width)?.into_owned()),
        )
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    fn try_metal_resident_token(&mut self, id: u32) -> Result<Option<Vec<f32>>, EngError> {
        use crate::family::inkling::metal_decode::{VisitConvTails, resident_decode_enabled};
        if !resident_decode_enabled() || !self.taps.is_empty() {
            return Ok(None);
        }
        let Some((metal, meta, bytes)) = self.weights.metal_ref() else {
            return Ok(None);
        };
        if !metal.has_relative_rings() {
            return Ok(None);
        }
        let embed_stream = self.embed(id)?;
        let embed_row = embed_stream.into_current();
        let owned_tails: Vec<[Vec<Vec<f32>>; 4]> = if metal.resident_decode_convs_active() {
            Vec::new()
        } else {
            self.state.iter().map(|s| s.metal_conv_tails()).collect()
        };
        let tail_refs: Vec<VisitConvTails<'_>> = owned_tails
            .iter()
            .map(|t| VisitConvTails {
                k: &t[0],
                v: &t[1],
                attn: &t[2],
                mlp: &t[3],
            })
            .collect();
        let heads = self.heads(Attention::Global);
        let cfg = Self::build_inkling_decode_config(
            &self.visits,
            &self.spec,
            &self.math,
            self.hidden(),
            heads,
        );
        let weights = &self.weights;
        let Some(logits) = metal.decode_token_resident(
            meta,
            bytes,
            &cfg,
            self.position,
            &embed_row,
            &tail_refs,
            super::OUTPUT_HEAD,
            |name, len| Ok(weights.vec(name, len)?.into_owned()),
            |name, row, width| Ok(weights.row(name, row, width)?.into_owned()),
        )?
        else {
            return Ok(None);
        };
        for slot in &mut self.state {
            slot.advance_metal_position();
        }
        self.position += 1;
        Ok(Some(logits))
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    fn try_metal_resident_prefill(&mut self, tokens: &[u32]) -> Result<bool, EngError> {
        use crate::family::inkling::metal_decode::VisitConvTails;
        use crate::family::inkling::metal_prefill::{
            MAX_RESIDENT_PREFILL_M, resident_prefill_enabled,
        };
        if !resident_prefill_enabled() || !self.taps.is_empty() {
            return Ok(false);
        }
        let Some((metal, meta, bytes)) = self.weights.metal_ref() else {
            return Ok(false);
        };
        if !metal.has_relative_rings() {
            return Ok(false);
        }
        let owned_tails: Vec<[Vec<Vec<f32>>; 4]> = if metal.resident_decode_convs_active() {
            Vec::new()
        } else {
            self.state.iter().map(|s| s.metal_conv_tails()).collect()
        };
        let tail_refs: Vec<VisitConvTails<'_>> = owned_tails
            .iter()
            .map(|t| VisitConvTails {
                k: &t[0],
                v: &t[1],
                attn: &t[2],
                mlp: &t[3],
            })
            .collect();
        let heads = self.heads(Attention::Global);
        let cfg = Self::build_inkling_decode_config(
            &self.visits,
            &self.spec,
            &self.math,
            self.hidden(),
            heads,
        );
        self.window = None;
        self.failed = true;
        let weights = &self.weights;
        for (chunk_idx, chunk) in tokens.chunks(MAX_RESIDENT_PREFILL_M).enumerate() {
            let embed_rows: Vec<Vec<f32>> = chunk
                .iter()
                .map(|&id| self.embed(id).map(Stream::into_current))
                .collect::<Result<_, _>>()?;
            let tails_slice: &[VisitConvTails<'_>] = if chunk_idx == 0 { &tail_refs } else { &[] };
            let ran = metal.prefill_chunk_resident(
                meta,
                bytes,
                &cfg,
                self.position,
                &embed_rows,
                tails_slice,
                |name, len| Ok(weights.vec(name, len)?.into_owned()),
                |name, row, width| Ok(weights.row(name, row, width)?.into_owned()),
            )?;
            if !ran {
                if chunk_idx > 0 {
                    return Err(bad(
                        "resident Metal prefill fell back mid-sequence after advancing GPU state",
                    ));
                }
                self.failed = false;
                return Ok(false);
            }
            for slot in &mut self.state {
                for _ in 0..chunk.len() {
                    slot.advance_metal_position();
                }
            }
            self.position += chunk.len();
        }
        self.failed = false;
        Ok(true)
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    fn metal_visit_grouped(
        &self,
        visit: LayerVisit,
        state: &mut VisitState,
        streams: &mut [Stream],
        banks: Option<&[MessageBank]>,
    ) -> Result<(), EngError> {
        let stage_prof = metal_prefill_stage_profile::enabled();
        let mut st = metal_prefill_stage_profile::StageUs::default();
        let mut t_stage = stage_prof.then(std::time::Instant::now);
        let mark = |t: &mut Option<std::time::Instant>| -> u64 {
            match t {
                Some(prev) => {
                    let us = prev.elapsed().as_micros() as u64;
                    *prev = std::time::Instant::now();
                    us
                }
                None => 0,
            }
        };
        let m = streams.len();
        let physical = visit.weight_layer;
        let layer = format!("model.llm.layers.{physical}");
        let local = visit.attention == Attention::Local;
        let Some((metal, meta, bytes)) = self
            .weights
            .metal_ref()
            .filter(|_| crate::family::inkling::metal::batch_enabled())
        else {
            for (t, stream) in streams.iter_mut().enumerate() {
                self.layer(visit, state, stream, banks.map(|b| &b[t]), false)?;
            }
            return Ok(());
        };

        // 1. Attention inputs + cross-pass controllers (multi-row BF16 GEMM in 1 MetalFrame).
        let mut attn_inputs: Vec<[Vec<f32>; 3]> = Vec::with_capacity(m);
        if let Some(banks) = banks {
            let mut raw_in: Vec<[Vec<f32>; 3]> = Vec::with_capacity(m);
            let mut ctrls: Vec<[ControlInput; 3]> = Vec::with_capacity(m);
            for (stream, bank) in streams.iter().zip(banks) {
                let row_in: [Vec<f32>; 3] = [
                    self.attention_input(visit, stream, 0)?,
                    self.attention_input(visit, stream, 1)?,
                    self.attention_input(visit, stream, 2)?,
                ];
                let row_ctrl: [ControlInput; 3] = [
                    self.control_input(&row_in[0], bank, physical, Role::Query)?,
                    self.control_input(&row_in[1], bank, physical, Role::Key)?,
                    self.control_input(&row_in[2], bank, physical, Role::Value)?,
                ];
                raw_in.push(row_in);
                ctrls.push(row_ctrl);
            }
            let names = ATTENTION_ROLES.map(|(role, _)| control_names(&layer, role));
            let refs = names.each_ref().map(|t| t.each_ref().map(String::as_str));
            let gate_refs: Vec<[&[f32]; 3]> = ctrls
                .iter()
                .map(|c| {
                    [
                        c[0].gate.as_slice(),
                        c[1].gate.as_slice(),
                        c[2].gate.as_slice(),
                    ]
                })
                .collect();
            let shape = [self.spec.core.gate_rank as usize, self.hidden()];
            let projs = metal
                .controllers_batch_multi(meta, bytes, refs, &gate_refs, shape)?
                .ok_or_else(|| bad("Metal grouped attention controllers unavailable"))?;
            for ((mut inp, ctrl), proj) in raw_in.into_iter().zip(ctrls).zip(projs) {
                for (i, (c, p)) in ctrl.into_iter().zip(proj).enumerate() {
                    apply_control(&mut inp[i], c.message, p);
                    self.norm_attention_input(&mut inp[i], &layer, local, i)?;
                }
                attn_inputs.push(inp);
            }
        } else {
            for stream in streams.iter() {
                let mut row_in = [Vec::new(), Vec::new(), Vec::new()];
                for i in 0..3 {
                    if local && i > 0 {
                        row_in[i] = row_in[0].clone();
                        continue;
                    }
                    let mut x = self.attention_input(visit, stream, i)?;
                    self.norm_attention_input(&mut x, &layer, local, i)?;
                    row_in[i] = x;
                }
                attn_inputs.push(row_in);
            }
        }
        st.attn_ctrl_us = mark(&mut t_stage);

        // 2. Attention Q/K/V/rel/sink/gate/sconv projections (multi-row BF16 GEMM in 1 MetalFrame).
        let projs = self
            .prefill_metal_attention_projections(&layer, visit.attention, &attn_inputs)?
            .ok_or_else(|| bad("Metal grouped attention projections unavailable"))?;
        st.attn_proj_us = mark(&mut t_stage);

        // 3. Causal resident Metal relative attention + multi-row wo_ud + output sconv.
        let attn_outs = self.attention_metal_batch(&layer, visit, state, projs)?;
        st.rel_attn_wo_us = mark(&mut t_stage);

        // 4. Attention residual -> MLP inputs + cross-pass MLP controller (multi-row).
        let mlp_query = self.weights.vec(
            &format!("model.llm.attn_res.mlp_queries.{physical}"),
            self.hidden(),
        )?;
        let mut mlp_inputs: Vec<Vec<f32>> = streams
            .iter_mut()
            .zip(attn_outs)
            .map(|(stream, attn)| {
                self.mlp_residual_after_attention(physical, stream, &mlp_query, attn)
            })
            .collect();
        if let Some(banks) = banks {
            let ctrls: Vec<ControlInput> = mlp_inputs
                .iter()
                .zip(banks)
                .map(|(inp, bank)| self.control_input(inp, bank, physical, Role::Mlp))
                .collect::<Result<_, _>>()?;
            let names = control_names(&layer, Role::Mlp);
            let refs = names.each_ref().map(String::as_str);
            let gate_refs: Vec<&[f32]> = ctrls.iter().map(|c| c.gate.as_slice()).collect();
            let shape = [self.spec.core.gate_rank as usize, self.hidden()];
            let projs = metal
                .controller_multi(meta, bytes, refs, &gate_refs, shape)?
                .ok_or_else(|| bad("Metal grouped MLP controller unavailable"))?;
            for ((inp, c), p) in mlp_inputs.iter_mut().zip(ctrls).zip(projs) {
                apply_control(inp, c.message, p);
            }
        }
        let mlp_norm_name = format!("{layer}.mlp_norm.weight");
        for inp in &mut mlp_inputs {
            self.norm(inp, &mlp_norm_name)?;
        }
        st.mlp_ctrl_us = mark(&mut t_stage);

        // 5. Router (multi-row BF16 GEMM) + MoE experts (all m tokens in 1 MetalFrame).
        let prefix = format!("{layer}.mlp");
        let experts = self.spec.n_routed_experts as usize;
        let mlp_refs: Vec<&[f32]> = mlp_inputs.iter().map(Vec::as_slice).collect();
        let router_logits = metal
            .project_bf16_multi(
                meta,
                bytes,
                &format!("{prefix}.gate.weight"),
                experts,
                &mlp_refs,
            )?
            .ok_or_else(|| bad("Metal grouped router projection unavailable"))?;
        let bias = self.weights.vec(&format!("{prefix}.gate.bias"), experts)?;
        let routes: Vec<MoeRoute> = router_logits
            .into_iter()
            .map(|scores| self.moe_route_from_logits(physical, scores, &bias))
            .collect::<Result<_, _>>()?;
        st.router_us = mark(&mut t_stage);
        let selected_refs: Vec<&[usize]> = routes.iter().map(|r| r.selected.as_slice()).collect();
        let gate_up = format!("{prefix}.experts.w13_weight");
        let down = format!("{prefix}.experts.w2_weight");
        let mlp_outs = match metal.batched_experts_multi(
            meta,
            bytes,
            [&gate_up, &down],
            &mlp_refs,
            &selected_refs,
            self.hidden(),
            [self.math.mlp_gate_softcap, self.math.mlp_up_softcap],
            |t, id| routes[t].weight(id, self.math.route_scale),
        )? {
            Some(outs) => outs,
            None => mlp_inputs
                .iter()
                .zip(&routes)
                .map(|(inp, route)| self.moe_with_route(physical, &prefix, inp, route))
                .collect::<Result<Vec<_>, _>>()?,
        };
        st.experts_us = mark(&mut t_stage);

        // 6. Causal MLP sconv + stream update in token order.
        for (stream, mlp) in streams.iter_mut().zip(mlp_outs) {
            self.finish_layer(&layer, state, stream, mlp)?;
        }
        st.finish_us = mark(&mut t_stage);
        if stage_prof {
            metal_prefill_stage_profile::record(st);
        }
        Ok(())
    }

    #[cfg(all(
        test,
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    ))]
    pub(crate) fn seed_metal_context_for_bench(
        &mut self,
        retained_pos: usize,
    ) -> Result<(), EngError> {
        self.reset();
        if retained_pos == 0 {
            return Ok(());
        }
        let kv_width = self.heads(Attention::Global).kv * self.spec.head_dim as usize;
        let swa_window = self.spec.sliding_window_size as usize;
        if let Some((metal, _, _)) = self.weights.metal_ref()
            && metal.has_relative_rings()
        {
            let local_rows = retained_pos.min(swa_window);
            let global_rows = retained_pos.min(self.context);
            let row = std::sync::Arc::new(vec![0.01f32; kv_width]);
            let local_kv: std::collections::VecDeque<std::sync::Arc<Vec<f32>>> = (0..local_rows)
                .map(|_| std::sync::Arc::clone(&row))
                .collect();
            let global_kv: std::collections::VecDeque<std::sync::Arc<Vec<f32>>> = (0..global_rows)
                .map(|_| std::sync::Arc::clone(&row))
                .collect();
            for (slot, visit) in self.visits.iter().enumerate() {
                if visit.attention == Attention::Local {
                    metal.write_relative_ring_rows(slot, retained_pos, &local_kv, &local_kv)?;
                } else {
                    metal.write_relative_ring_rows(slot, retained_pos, &global_kv, &global_kv)?;
                }
            }
            metal.invalidate_resident_decode_convs();
        }
        for slot in &mut self.state {
            slot.set_metal_position_for_bench(retained_pos);
        }
        self.position = retained_pos;
        Ok(())
    }

    #[cfg(all(
        test,
        feature = "native-metal",
        target_os = "macos",
        target_arch = "aarch64"
    ))]
    pub(crate) fn bench_resident_token(&mut self, id: u32) -> Result<(), EngError> {
        let _ = self.try_metal_resident_token(id)?;
        Ok(())
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    #[allow(
        dead_code,
        reason = "staged Metal telemetry for Inkling 2 Mini qualification"
    )]
    pub(crate) fn metal_stats(&self) -> (usize, usize) {
        self.weights.metal_stats()
    }

    pub(crate) fn vocab_size(&self) -> u32 {
        self.spec.unpadded_vocab_size as u32
    }

    pub(crate) fn validate_tokenizer(&self, vocab: u32, eos: &[u32]) -> Result<(), EngError> {
        validate_tokenizer(self.vocab_size(), self.eos_token_id, vocab, eos)
    }

    pub(super) fn has_resident_attention(&self) -> bool {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            matches!(&self.weights, Weights::Gguf(weights) if weights.resident_attention().is_some())
        }
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        {
            false
        }
    }

    /// Conservative RAM accounting for F32 KV, row ownership, and four causal convolutions. On a
    /// CUDA-resident run with `device_only_kv` enabled and no prefix snapshots, the host F32 KV
    /// mirror is never materialized. It is omitted from host RAM budgeting. The caller checks
    /// that CUDA resident attention initialized before serving.
    pub(super) fn host_state_bytes(&self, device_only_kv: bool) -> Result<u64, EngError> {
        let payload = if device_only_kv {
            0
        } else {
            self.spec.kv_plan(self.context as u32)?.windowed_bytes * 2
        };
        let row_overhead = payload / 64;
        let convolution_and_deques = self.visits.len() as u64 * 256 * 1024;
        let feature_bytes = self
            .feature_bytes_per_row()
            .checked_mul(self.context as u64)
            .ok_or_else(|| {
                EngError::MemoryPlan("Inkling target feature cache size overflows".into())
            })?;
        (payload + row_overhead + convolution_and_deques)
            .checked_add(feature_bytes)
            .ok_or_else(|| EngError::MemoryPlan("Inkling host state size overflows".into()))
    }

    pub(super) fn snapshot(&mut self) -> Result<PrefixState, EngError> {
        // The method exists only in CUDA builds; without the feature no row is ever device-only.
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        self.materialize_resident()?;
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        if self.has_metal() {
            return self.snapshot_metal();
        }
        Ok(PrefixState {
            position: self.position,
            visits: self.state.clone(),
            features: self.features.clone(),
        })
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    fn snapshot_metal(&mut self) -> Result<PrefixState, EngError> {
        self.sync_metal_resident_convs_to_host()?;
        let mut visits = self.state.clone();
        if let Some((metal, _, _)) = self.weights.metal_ref()
            && metal.has_relative_rings()
        {
            for (slot, visit_state) in visits.iter_mut().enumerate() {
                if let Some((keys, values)) =
                    metal.read_relative_ring_rows(slot, visit_state.position())?
                {
                    visit_state.replace_metal_kv_newest_first(keys, values);
                }
            }
        }
        Ok(PrefixState {
            position: self.position,
            visits,
            features: self.features.clone(),
        })
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn arm_metal_prefix_reuse(&mut self, prefill_rows: usize) -> Result<u64, EngError> {
        let snapshot_shape = self.snapshot_spec().shape()?;
        let max_bytes = snapshot_shape.bytes(self.context)? as u64;
        self.serve = Some(ServeState {
            snapshot_shape,
            prefill_rows,
            generation: 0,
        });
        Ok(max_bytes)
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn armed_snapshot_shape(
        &self,
    ) -> Option<&crate::family::step::snapshot::SnapshotShape> {
        self.serve.as_ref().map(|s| &s.snapshot_shape)
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn metal_relative_part_bytes(&self) -> Result<u64, EngError> {
        self.metal_relative_ref()?
            .relative_part_bytes(self.spec.hidden_size as usize)
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn allocate_metal_relative_part(
        &self,
    ) -> Result<crate::family::inkling::metal::MetalRelativePart, EngError> {
        self.metal_relative_ref()?
            .allocate_matching_relative_part(self.spec.hidden_size as usize)
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn swap_metal_relative_part(
        &self,
        part: &mut crate::family::inkling::metal::MetalRelativePart,
    ) -> Result<(), EngError> {
        self.metal_relative_ref()?.swap_relative_part(part)
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn clear_device_streaming_restore(&mut self) {
        self.device_streaming_restore = None;
    }

    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    pub(super) fn has_native_relative_rings(&self) -> bool {
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        if self.has_metal_relative_rings() {
            return true;
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if self.cuda_relative_attention().is_ok() {
            return true;
        }
        false
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn has_metal_relative_rings(&self) -> bool {
        self.metal_relative_ref().is_ok()
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn cuda_relative_attention(
        &self,
    ) -> Result<
        &crate::family::inkling::inkling2::cuda_projection::gguf::attention::ResidentAttention,
        EngError,
    > {
        if !self.taps.is_empty() {
            return Err(bad(
                "Inkling CUDA native persistence requires taps to be empty",
            ));
        }
        let Weights::Gguf(weights) = &self.weights else {
            return Err(bad("Inkling CUDA native persistence requires GGUF weights"));
        };
        weights
            .resident_attention()
            .map(|(_, attn)| attn)
            .ok_or_else(|| {
                bad("Inkling CUDA native persistence requires active resident attention")
            })
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    fn metal_relative_ref(
        &self,
    ) -> Result<&crate::family::inkling::metal::MetalSafetensorsProjection, EngError> {
        self.weights
            .metal_ref()
            .filter(|(metal, _, _)| metal.has_relative_rings())
            .map(|(metal, _, _)| metal)
            .ok_or_else(|| bad("Inkling Metal native persistence requires active Metal rings"))
    }

    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    fn pack_device_conv_ring(
        &mut self,
        positions: usize,
        fixed_cap: usize,
    ) -> Result<Vec<u8>, EngError> {
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        if self.has_metal_relative_rings() {
            self.sync_metal_resident_convs_to_host()?;
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if self.cuda_relative_attention().is_ok() {
            self.materialize_token_rows_with_kv(false)?;
        }
        let spec = self.snapshot_spec();
        let mut buf = Vec::with_capacity(fixed_cap);
        for (visit_spec, visit_state) in self.visits.iter().zip(&self.state) {
            if visit_state.position() != positions {
                return Err(bad(format!(
                    "Inkling device visit {} position {} != state position {positions}",
                    visit_spec.state_slot,
                    visit_state.position(),
                )));
            }
            let (_, _, kv_width) = spec.visit_dims(visit_spec.attention);
            visit_state.append_convs_le(spec.past, kv_width, spec.hidden, &mut buf)?;
        }
        Ok(buf)
    }

    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    fn commit_device_restore(
        &mut self,
        positions: usize,
        conv_buf: &[u8],
        ring_only: bool,
    ) -> Result<(), EngError> {
        let spec = self.snapshot_spec();
        let mut cursor = 0usize;
        let mut visits = Vec::with_capacity(self.visits.len());
        for visit_spec in &self.visits {
            let conv_len = spec.visit_conv_bytes(visit_spec.attention)?;
            let (_, _, kv_width) = spec.visit_dims(visit_spec.attention);
            visits.push(VisitState::from_snapshot_convs_only(
                positions,
                spec.past,
                kv_width,
                spec.hidden,
                &conv_buf[cursor..cursor + conv_len],
                ring_only,
            )?);
            cursor += conv_len;
        }
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        {
            if let Some((metal, _, _)) = self.weights.metal_ref() {
                metal.invalidate_resident_decode_convs();
            }
        }
        #[cfg(any(
            all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
            all(feature = "native-cuda", target_os = "linux")
        ))]
        {
            self.device_streaming_restore = None;
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            if let Ok(attn) = self.cuda_relative_attention() {
                attn.set_restored_cursors(positions);
            }
            if let Some(token) = self.resident_token.as_mut() {
                token.clear_warm();
            }
        }
        self.window = None;
        self.features.clear();
        self.state = visits;
        self.position = positions;
        self.failed = false;
        Ok(())
    }

    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    fn read_device_ring_raw_range(
        &self,
        slot: usize,
        positions: usize,
        start: usize,
        rows: usize,
        k_dst: &mut [u8],
        v_opt: Option<&mut [u8]>,
    ) -> Result<(), EngError> {
        let v_dst = v_opt.ok_or_else(|| bad("Inkling native visit requires V plane"))?;
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        if let Ok(metal) = self.metal_relative_ref() {
            return metal.read_relative_ring_raw_range(slot, positions, start, rows, k_dst, v_dst);
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Ok(attn) = self.cuda_relative_attention() {
            return attn.read_ring_raw_range(slot, positions, start, rows, k_dst, v_dst);
        }
        Err(bad(
            "Inkling native persistence requires active device rings",
        ))
    }

    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    fn write_device_ring_raw_slice(
        &self,
        slot: usize,
        first_pos: usize,
        count: usize,
        is_value: bool,
        raw: &[u8],
    ) -> Result<(), EngError> {
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        if let Ok(metal) = self.metal_relative_ref() {
            return metal.write_relative_ring_raw_slice(slot, first_pos, count, is_value, raw);
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Ok(attn) = self.cuda_relative_attention() {
            return attn.write_ring_raw_slice(slot, first_pos, count, is_value, raw);
        }
        Err(bad("Inkling native restore requires active device rings"))
    }

    /// Packs the active Metal or CUDA state (fixed conv ring + native F16/Int8/transformed K
    /// and V ring bytes) directly into one compact
    /// [`crate::family::step::snapshot::StateSnapshot`] via shared
    /// [`crate::family::step::state_disk::pack_snapshot_planes`].
    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    pub(crate) fn pack_device_native(
        &mut self,
        shape: &crate::family::step::snapshot::SnapshotShape,
    ) -> Result<crate::family::step::snapshot::StateSnapshot, EngError> {
        let positions = self.position;
        let conv_buf = self.pack_device_conv_ring(positions, shape.ring.unwrap_or(0))?;
        let this = &*self;
        crate::family::step::state_disk::pack_snapshot_planes(
            shape,
            positions,
            conv_buf,
            |slot, start, rows, k_dst, v_opt| {
                this.read_device_ring_raw_range(slot, positions, start, rows, k_dst, v_opt)
            },
        )
    }

    /// Restores a compact native [`crate::family::step::snapshot::StateSnapshot`] buffer
    /// directly into Metal/CUDA device rings and host conv tails via shared
    /// [`crate::family::step::state_disk::unpack_snapshot_planes`].
    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    pub(crate) fn restore_device_native(
        &mut self,
        shape: &crate::family::step::snapshot::SnapshotShape,
        fed: usize,
        data: &[u8],
    ) -> Result<(), EngError> {
        if fed > self.context {
            return Err(bad(format!(
                "Inkling native restore fed {fed} > context {}",
                self.context
            )));
        }
        let (expected_bytes, _, _) =
            crate::family::step::state_disk::plan_snapshot_slab(shape, fed)?;
        if data.len() != expected_bytes {
            return Err(EngError::Checkpoint(format!(
                "snapshot restore buffer {} B != expected {expected_bytes} B",
                data.len()
            )));
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        let cuda_ring_only = if self.cuda_relative_attention().is_ok() {
            self.cuda_relative_attention()?.invalidate();
            self.ensure_progressive_kv_capacity(fed)?;
            fed > 0
        } else {
            false
        };
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        let cuda_ring_only = false;
        let conv_bytes = {
            let this = &*self;
            crate::family::step::state_disk::unpack_snapshot_planes(
                shape,
                fed,
                data,
                |slot, first_pos, count, is_value, raw| {
                    this.write_device_ring_raw_slice(slot, first_pos, count, is_value, raw)
                },
            )?
        };
        self.commit_device_restore(fed, conv_bytes, cuda_ring_only)
    }

    /// Exports a sparse [`crate::family::kv_disk::SparseCanonicalSlot`] carrying fixed conv state,
    /// all 40 local SWA windows (`160 MiB`), and ONLY the dirty global rows
    /// `skip_prefix_rows..self.position` across the 8 global visits via shared
    /// [`crate::family::step::state_disk::export_sparse_snapshot_slot`].
    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    pub(super) fn export_device_sparse_slot(
        &mut self,
        skip_prefix_rows: usize,
    ) -> Result<Option<crate::family::step::state_disk::SparseSlotParts>, EngError> {
        let Some(shape) = self.serve.as_ref().map(|s| s.snapshot_shape.clone()) else {
            return Ok(None);
        };
        if !self.has_native_relative_rings() {
            return Ok(None);
        }
        let positions = self.position;
        let conv_buf = self.pack_device_conv_ring(positions, shape.ring.unwrap_or(0))?;
        let this = &*self;
        crate::family::step::state_disk::export_sparse_snapshot_slot(
            &shape,
            positions,
            skip_prefix_rows,
            conv_buf,
            |slot, read_start, read_rows, k_seg, v_opt| {
                this.read_device_ring_raw_range(
                    slot, positions, read_start, read_rows, k_seg, v_opt,
                )
            },
        )
        .map(Some)
    }

    /// Initializes bounded-RAM streaming NVMe restoration directly into Metal or CUDA rings via
    /// [`crate::family::step::state_disk::RowStreamingReassembler`].
    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    pub(super) fn begin_device_streaming_restore(
        &mut self,
        positions: usize,
    ) -> Result<(), EngError> {
        let shape = self
            .serve
            .as_ref()
            .ok_or_else(|| bad("streaming restore requires an armed Inkling serve state"))?
            .snapshot_shape
            .clone();
        if !self.has_native_relative_rings() {
            return Err(bad("streaming restore requires active native rings"));
        }
        if positions > self.context {
            return Err(bad(format!(
                "streaming restore positions {positions} > context {}",
                self.context
            )));
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if self.cuda_relative_attention().is_ok() {
            self.cuda_relative_attention()?.invalidate();
            self.ensure_progressive_kv_capacity(positions)?;
        }
        self.device_streaming_restore = Some(
            crate::family::step::state_disk::RowStreamingReassembler::from_snapshot_shape(
                &shape, positions,
            )?,
        );
        Ok(())
    }

    /// Places one checked chunk directly into Metal or CUDA rings or fixed conv staging.
    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    pub(super) fn place_device_streaming_chunk(
        &mut self,
        slab_offset: usize,
        bytes: &[u8],
    ) -> Result<(), EngError> {
        if !self.has_native_relative_rings() {
            return Err(bad("streaming restore requires active native rings"));
        }
        let mut reassembler = self
            .device_streaming_restore
            .take()
            .ok_or_else(|| bad("streaming restore chunk arrived before begin"))?;
        let res = {
            let this = &*self;
            reassembler.place_chunk(
                slab_offset,
                bytes,
                |visit_slot, first_pos, count, is_value, raw| {
                    this.write_device_ring_raw_slice(visit_slot, first_pos, count, is_value, raw)
                },
            )
        };
        self.device_streaming_restore = Some(reassembler);
        res
    }

    /// Commits a completed streaming restore into `self` after a full-slab check.
    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    pub(super) fn finish_device_streaming_restore(
        &mut self,
        positions: usize,
    ) -> Result<(), EngError> {
        let Some(reassembler) = self.device_streaming_restore.take() else {
            return Err(bad(
                "streaming restore finish called without active session",
            ));
        };
        let conv_buf = reassembler.finish(positions)?;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        let ring_only = self.cuda_relative_attention().is_ok() && positions > 0;
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        let ring_only = false;
        self.commit_device_restore(positions, &conv_buf, ring_only)
    }

    /// Aborts a failed or corrupt streaming restore and resets sequence state cleanly.
    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    pub(super) fn abort_device_streaming_restore(&mut self) {
        self.device_streaming_restore = None;
        self.reset();
    }

    /// Reads a checked disk checkpoint directly into Metal relative-attention rings via
    /// disjoint `(slab_offset, &mut [u8])` slices, bypassing `RowStreamingReassembler`
    /// and `DeviceBuffer::write` copies. Returns `Ok(false)` on non-Metal backends
    /// or fallback shapes.
    #[cfg(any(
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"),
        all(feature = "native-cuda", target_os = "linux")
    ))]
    pub(super) fn try_direct_device_streaming_restore(
        &mut self,
        positions: usize,
        read: &mut dyn FnMut(
            &mut [crate::family::kv_disk::SlabTarget<'_>],
        ) -> std::result::Result<(), bool>,
    ) -> std::result::Result<bool, bool> {
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        {
            let Some(shape) = self.serve.as_ref().map(|s| s.snapshot_shape.clone()) else {
                return Ok(false);
            };
            if self.device_streaming_restore.is_some() || positions > self.context {
                return Ok(false);
            }
            let Ok(metal) = self.metal_relative_ref() else {
                return Ok(false);
            };
            match metal.try_direct_streaming_restore_relative_rings(&shape, positions, read) {
                Ok(Some(conv_buf)) => {
                    if self
                        .commit_device_restore(positions, &conv_buf, false)
                        .is_err()
                    {
                        self.abort_device_streaming_restore();
                        return Err(false);
                    }
                    Ok(true)
                }
                Ok(None) => Ok(false),
                Err(removed) => {
                    self.abort_device_streaming_restore();
                    Err(removed)
                }
            }
        }
        #[cfg(not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = (positions, read);
            Ok(false)
        }
    }

    #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn restore_metal(&mut self, saved: &PrefixState) -> Result<(), EngError> {
        self.restore(saved);
        if let Some((metal, _, _)) = self.weights.metal_ref() {
            if metal.has_relative_rings() {
                for (slot, visit_state) in saved.visits.iter().enumerate() {
                    let (keys, values) = visit_state.metal_kv_newest_first();
                    metal.write_relative_ring_rows(slot, visit_state.position(), keys, values)?;
                }
                for visit_state in &mut self.state {
                    visit_state.clear_host_kv();
                }
            }
            metal.invalidate_resident_decode_convs();
        }
        Ok(())
    }

    pub(super) fn restore(&mut self, saved: &PrefixState) {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            self.invalidate_device_attention();
            if let Some(token) = self.resident_token.as_mut() {
                token.clear_warm();
            }
        }
        // The saved host rows replace the sequence wholesale; device-only rows are dropped with
        // their cursors, so no visit stays resident.
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        debug_assert!(saved.visits.iter().all(|state| !state.is_resident()));
        self.window = None;
        self.features.clone_from(&saved.features);
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if !self.taps.is_empty() {
            self.draft_lineage = Arc::new(());
        }
        self.state.clone_from(&saved.visits);
        self.position = saved.position;
        self.failed = false;
    }

    pub(super) fn position(&self) -> usize {
        self.position
    }

    pub(crate) fn is_failed(&self) -> bool {
        self.failed
    }

    pub(super) fn device_kv_formats_and_transform(&self) -> (KvFormat, KvFormat, KvTransformMeta) {
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        if let Ok(metal) = self.metal_relative_ref() {
            let find_fmt = |kind: Attention| {
                self.visits
                    .iter()
                    .position(|v| v.attention == kind)
                    .and_then(|i| metal.relative_ring_format(i))
                    .map_or(
                        KvFormat::F16,
                        crate::family::inkling::metal::map_relative_kv_format,
                    )
            };
            return (
                find_fmt(Attention::Local),
                find_fmt(Attention::Global),
                KvTransformMeta::NONE,
            );
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Ok(attn) = self.cuda_relative_attention() {
            let (fmt, tx) = attn.snapshot_kv_format();
            return (fmt, fmt, tx);
        }
        (KvFormat::F32, KvFormat::F32, KvTransformMeta::NONE)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn cuda_resident_ref(&self) -> Option<&super::cuda_projection::gguf::GgufCuda> {
        match &self.weights {
            Weights::Gguf(w) => w.cuda(),
            Weights::Native(_) => None,
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn bind_resource_ledger(
        &self,
        ledger: &std::sync::Arc<crate::family::mem::ResourceLedger>,
        adopt_preallocated: bool,
    ) {
        if let Some(cuda) = self.cuda_resident_ref() {
            cuda.bind_resource_ledger(ledger, adopt_preallocated);
        }
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn ensure_cuda_progressive_kv(
        &self,
        slot: usize,
        target: usize,
    ) -> Result<Option<bool>, EngError> {
        self.cuda_resident_ref()
            .map(|cuda| cuda.ensure_progressive_kv(slot, target))
            .transpose()
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn conv_past_len(&self) -> usize {
        self.math.sconv_kernel_size.saturating_sub(1)
    }

    #[cfg(any(
        all(feature = "native-cuda", target_os = "linux"),
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    ))]
    pub(crate) fn clear_transient_decode(&mut self) {
        self.window = None;
        self.features.clear();
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn arm_honeycomb_park(
        &mut self,
        weights_hex: &str,
        text_identity: &crate::tokenizer::TokenizerIdentity,
        numeric_path: &str,
        default_mode: crate::family::session_park::SessionParkMode,
        kv_cache_opts: Option<&crate::family::kv_disk::KvCacheSettings>,
        override_cfg: Option<crate::family::session_park::SessionParkConfig>,
    ) -> Result<bool, EngError> {
        crate::family::inkling::pooled::arm_honeycomb_park(
            self,
            weights_hex,
            text_identity,
            numeric_path,
            default_mode,
            kv_cache_opts,
            override_cfg,
        )
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn direct_park_save_impl(
        &mut self,
        key: &[u32],
        kind: crate::family::session::SaveKind,
    ) -> Result<bool, EngError> {
        let Some(mut park) = self.park.take() else {
            return Ok(false);
        };
        let anchor_kind = crate::family::session_park::AnchorKind::for_save_kind(
            kind,
            park.semantic_anchors_armed(),
        );
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let res = crate::family::inkling::pooled::save_mixed_anchor(
            self,
            &mut park,
            key,
            anchor_kind,
            &cancel,
        );
        self.park = Some(park);
        res
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn direct_park_restore_impl(
        &mut self,
        prompt: &[u32],
        tip: usize,
    ) -> Result<Option<usize>, EngError> {
        let Some(mut park) = self.park.take() else {
            return Ok(None);
        };
        let res =
            crate::family::inkling::pooled::restore_mixed_anchor(self, &mut park, prompt, tip);
        self.park = Some(park);
        res
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn cuda_attention(
        &self,
    ) -> Option<(
        &crate::kernels::cuda::CudaContext,
        &super::cuda_projection::gguf::attention::ResidentAttention,
    )> {
        self.cuda_resident_ref()?.resident_attention()
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn is_pooled_kv(&self) -> bool {
        self.cuda_attention().is_some_and(|(_, a)| a.is_pooled_kv())
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn pooled_snapshot_shape(
        &self,
    ) -> Result<crate::family::step::snapshot::SnapshotShape, EngError> {
        self.snapshot_spec().shape()
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn pooled_greedy_token(
        &mut self,
        token: u32,
        sampler_vocab: usize,
    ) -> Result<Option<u32>, EngError> {
        self.maybe_probe_decode_vram_pressure()?;
        self.greedy_resident_token(token, sampler_vocab)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn pooled_custom_token(
        &mut self,
        token: u32,
        sampler_vocab: usize,
        sampler: &mut crate::family::sampler::Sampler,
    ) -> Result<Option<u32>, EngError> {
        let masked = sampler.can_shortlist_sample_masked(true);
        let shortlist = !masked
            && !sampler.is_constrained()
            && crate::family::step::tail::can_shortlist_sample(sampler);
        if !masked && !shortlist {
            return Ok(None);
        }
        self.maybe_probe_decode_vram_pressure()?;
        if masked {
            return self.masked_resident_token(token, sampler_vocab, sampler);
        }
        self.shortlist_resident_token(token, sampler_vocab, sampler)
    }

    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(super) fn conv_histories_for_test(&self) -> Vec<[std::collections::VecDeque<Vec<f32>>; 4]> {
        self.state
            .iter()
            .map(|st| st.conv_histories_raw().map(|q| (*q).clone()))
            .collect()
    }

    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(super) fn all_attention_cursors_at_for_test(&self, pos: usize) -> bool {
        let Weights::Gguf(w) = &self.weights else {
            return false;
        };
        w.cuda()
            .and_then(|c| c.resident_attention())
            .is_some_and(|(_, attn)| attn.all_cursors_at(pos))
    }

    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(super) fn request_budget_for_test(&self) -> (Option<usize>, Option<u32>) {
        (self.request_prompt_tokens, self.request_decode_limit)
    }

    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(super) fn attach_shared_disk_budget_for_test(
        &mut self,
        budget: std::sync::Arc<crate::family::kv_disk::SharedDiskBudget>,
    ) {
        if let Some(park) = self.park.as_mut() {
            park.attach_shared_disk_budget(budget);
        }
    }

    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    pub(super) fn clear_park_for_test(&mut self) {
        self.park = None;
    }

    pub(super) fn snapshot_spec(&self) -> InklingSnapshotSpec {
        let (local_kv_format, global_kv_format, kv_transform) =
            self.device_kv_formats_and_transform();
        self.snapshot_spec_with_kv(local_kv_format, global_kv_format, kv_transform)
    }

    pub(super) fn snapshot_spec_with_kv(
        &self,
        local_kv_format: KvFormat,
        global_kv_format: KvFormat,
        kv_transform: KvTransformMeta,
    ) -> InklingSnapshotSpec {
        InklingSnapshotSpec {
            visits: self.visits.clone(),
            context: self.context,
            past: self.math.sconv_kernel_size.saturating_sub(1),
            hidden: self.hidden(),
            swa_kv_heads: self.spec.swa_num_key_value_heads,
            swa_head_dim: self.spec.swa_head_dim,
            global_kv_heads: self.spec.num_key_value_heads,
            global_head_dim: self.spec.head_dim,
            window: self.spec.sliding_window_size as usize,
            taps: self.taps.clone(),
            local_kv_format,
            global_kv_format,
            kv_transform,
        }
    }

    /// Candidate `(min_bytes, max_bytes)` packed byte sizes of one legacy `PrefixStore` entry.
    /// Applies to CUDA native relative rings packed directly from device KV
    /// (`pack_device_native`) without materializing a host F32 KV mirror. Resolves the candidate
    /// KV formats through the same shared `inkling_kv_candidates` / `KvTransformMeta` policy used
    /// by `ResidentAttention::try_load`.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn planned_cuda_prefix_entry_bounds(&self) -> Result<(u64, u64), EngError> {
        use crate::kernels::cuda::resident::relative_attention::inkling_kv_candidates;
        let tx =
            KvTransformMeta::parse_env_for_head_dim("FIFI_KV_HADAMARD", self.spec.head_dim, false)?;
        let candidates = inkling_kv_candidates(tx)?;
        let mut min_bytes = u64::MAX;
        let mut max_bytes = 0u64;
        for cand in candidates {
            let fmt = cand.kv_format();
            let shape = self.snapshot_spec_with_kv(fmt, fmt, tx).shape()?;
            let bytes = u64::try_from(shape.bytes(self.context)?).map_err(|_| {
                EngError::MemoryPlan("Inkling native prefix snapshot size overflows u64".into())
            })?;
            min_bytes = min_bytes.min(bytes);
            max_bytes = max_bytes.max(bytes);
        }
        if min_bytes == u64::MAX {
            let fallback = self.host_state_bytes(false)?;
            return Ok((fallback, fallback));
        }
        Ok((min_bytes, max_bytes))
    }

    #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
    pub(super) fn planned_cuda_prefix_entry_bounds(&self) -> Result<(u64, u64), EngError> {
        let bytes = self.host_state_bytes(false)?;
        Ok((bytes, bytes))
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn actual_prefix_entry_bytes(&self) -> Result<u64, EngError> {
        let shape = self.snapshot_spec().shape()?;
        u64::try_from(shape.bytes(self.context)?).map_err(|_| {
            EngError::MemoryPlan("Inkling native prefix snapshot size overflows u64".into())
        })
    }

    pub(super) fn disk_numeric_path(
        &self,
        backend: super::TextBackend,
        prefill_rows: usize,
        draft_digest: Option<&str>,
    ) -> String {
        let dspark = match draft_digest {
            Some(digest) if !self.taps.is_empty() => {
                format!("taps:{:?};draft:{digest}", self.taps)
            }
            _ => "off".to_owned(),
        };
        let mut path = format_disk_numeric_path(backend, prefill_rows, &self.math, &dspark);
        let (_, _, active_tx) = self.device_kv_formats_and_transform();
        let tx = if !active_tx.is_none() {
            active_tx
        } else if matches!(backend, super::TextBackend::Cuda) {
            crate::family::kv_format::KvTransformMeta::parse_env_for_head_dim(
                "FIFI_KV_HADAMARD",
                self.snapshot_spec().global_head_dim,
                false,
            )
            .unwrap_or(crate::family::kv_format::KvTransformMeta::NONE)
        } else {
            crate::family::kv_format::KvTransformMeta::NONE
        };
        crate::family::kv_format::KvTransformMeta::append_disk_tag(tx, &mut path);
        path
    }

    /// Computes a stable cryptographic identity digest for the loaded Inkling-2 checkpoint.
    /// For GGUF files, it uses the GGUF header and payload identity. For native safetensors
    /// directories, it uses the config, safetensors index, and shard lengths.
    pub(crate) fn weights_identity_digest(model_dir: &Path) -> Result<String, EngError> {
        if let Some(gguf_path) = super::gguf_weights::gguf_path(model_dir)? {
            let file = fs::File::open(&gguf_path)
                .map_err(|error| bad(format!("open Inkling GGUF for identity: {error}")))?;
            let len = file
                .metadata()
                .map_err(|error| bad(format!("stat Inkling GGUF: {error}")))?
                .len();
            let header = crate::weights::GgufHeader::parse(
                &mut std::io::BufReader::new(file),
                len,
                128 << 20,
            )?;
            let digest = crate::weights::gguf_identity_digest(&header, &gguf_path, None)
                .map_err(|error| bad(format!("Inkling GGUF identity: {error}")))?;
            return Ok(crate::weights::sha256_hex(&digest));
        }
        let mut material = Vec::new();
        for name in ["config.json", "model.safetensors.index.json"] {
            let bytes = fs::read(model_dir.join(name))
                .map_err(|error| bad(format!("read {name} for identity: {error}")))?;
            material.extend_from_slice(name.as_bytes());
            material.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            material.extend_from_slice(&bytes);
        }
        let mut shards: Vec<(String, u64)> = fs::read_dir(model_dir)
            .map_err(|error| bad(format!("scan model directory for identity: {error}")))?
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let name = entry.file_name().to_string_lossy().into_owned();
                name.ends_with(".safetensors")
                    .then(|| entry.metadata().ok().map(|m| (name, m.len())))
                    .flatten()
            })
            .collect();
        shards.sort();
        for (name, len) in shards {
            material.extend_from_slice(name.as_bytes());
            material.extend_from_slice(&len.to_le_bytes());
        }
        let (digest, _) = crate::weights::sha256_stream(&mut std::io::Cursor::new(&material))?;
        Ok(crate::weights::sha256_hex(&digest))
    }

    pub(super) fn set_request_budget(
        &mut self,
        prompt_tokens: usize,
        completion_limit: Option<u32>,
    ) {
        self.request_prompt_tokens = Some(prompt_tokens);
        self.request_decode_limit = completion_limit;
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn ensure_progressive_kv_capacity(
        &mut self,
        needed_tokens: usize,
    ) -> Result<(), EngError> {
        let resized = if let Weights::Gguf(w) = &self.weights
            && let Some(cuda) = w.cuda()
        {
            cuda.ensure_progressive_kv(self.position, needed_tokens)?
        } else {
            false
        };
        if resized && let Some(token) = self.resident_token.as_mut() {
            token.invalidate_graphs();
        }
        Ok(())
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn prepare_prefill_residency(
        &mut self,
        chunk_tokens: usize,
    ) -> Result<(), EngError> {
        let needed_tokens = self
            .request_prompt_tokens
            .unwrap_or(self.position + chunk_tokens)
            .max(self.position + chunk_tokens)
            .min(self.context);
        let fresh_tokens = self
            .request_prompt_tokens
            .map_or(chunk_tokens, |total| total.saturating_sub(self.position))
            .max(chunk_tokens);
        let switched = if let Weights::Gguf(w) = &self.weights {
            w.prepare_prefill_residency(&self.spec, self.position, needed_tokens, fresh_tokens)?
        } else {
            false
        };
        if switched && let Some(token) = self.resident_token.as_mut() {
            token.invalidate_graphs();
        }
        Ok(())
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(super) fn prepare_decode_residency(&mut self) -> Result<(), EngError> {
        let expected_decode = self.request_decode_limit.unwrap_or(128) as usize;
        let switched = if let Weights::Gguf(w) = &self.weights {
            w.prepare_decode_residency(&self.spec, expected_decode)?
        } else {
            false
        };
        if switched && let Some(token) = self.resident_token.as_mut() {
            token.invalidate_graphs();
        }
        Ok(())
    }

    pub(super) fn reset(&mut self) {
        self.request_prompt_tokens = None;
        self.request_decode_limit = None;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if self.is_pooled_kv() {
            self.invalidate_device_attention();
            if let Some(token) = self.resident_token.as_mut() {
                token.clear_warm();
            }
        } else {
            self.invalidate_device_attention();
            // Experiment of the decode-slowdown-65 lane: the transients the reset returns after
            // the refill (the decode graphs and the retained prefill workspaces) precede it here.
            let release_first =
                std::env::var_os("FIFI_INKLING_RESET_RELEASE_FIRST").is_some_and(|v| v != "0");
            if release_first {
                if let Some(token) = self.resident_token.as_mut() {
                    token.invalidate_graphs();
                }
                self.release_prefill_pool();
            }
            let profile = Switch::Profile.on();
            let mut steps = Vec::new();
            if profile {
                steps.push(residency_step("enter", &self.weights));
            }
            let phase_reset = if let Weights::Gguf(w) = &self.weights {
                w.reset_phase_residency().unwrap_or(false)
            } else {
                false
            };
            if profile {
                steps.push(residency_step("after demote", &self.weights));
            }
            let contracted = if let Weights::Gguf(w) = &self.weights
                && let Some(cuda) = w.cuda()
            {
                let c = cuda.contract_progressive_kv_on_reset().unwrap_or(false);
                if phase_reset && !c {
                    let _ = cuda.refill_cache();
                }
                c
            } else {
                false
            };
            if profile {
                steps.push(residency_step("after contract and refill", &self.weights));
            }
            if let Some(token) = self.resident_token.as_mut() {
                if contracted || phase_reset {
                    token.invalidate_graphs();
                } else {
                    token.clear_warm();
                }
            }
            if profile {
                steps.push(residency_step("after graphs", &self.weights));
            }
            self.release_prefill_pool_if_tight(true);
            if profile {
                // The reset demotes without a receipt; this line and the refill's line record it.
                steps.push(residency_step("after pool", &self.weights));
                eprintln!(
                    "Inkling reset {}",
                    serde_json::json!({ "phase_reset": phase_reset, "contracted": contracted, "release_first": release_first, "steps": steps })
                );
            }
        }
        self.window = None;
        self.features.clear();
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if !self.taps.is_empty() {
            self.draft_lineage = Arc::new(());
        }
        for slot in &mut self.state {
            *slot = VisitState::default();
        }
        // A failed forward moved the invalidated state out of the sequence.
        self.state
            .resize_with(self.visits.len(), VisitState::default);
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        if let Some((metal, _, _)) = self.weights.metal_ref() {
            metal.invalidate_resident_decode_convs();
        }
        self.position = 0;
        self.failed = false;
    }

    /// Serving prompt-tail feed: stays device-resident without materializing host KV mirrors and
    /// skips `prepare_decode_residency` so single-token tails never trigger Mode I <-> Mode H thrash.
    pub(super) fn feed_serving_token(&mut self, id: u32) -> Result<(), EngError> {
        self.token_inner(id, false, true).map(|_| ())
    }

    pub(super) fn token(
        &mut self,
        id: u32,
        collect_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngError> {
        self.token_inner(id, collect_logits, false)
    }

    fn token_inner(
        &mut self,
        id: u32,
        collect_logits: bool,
        serving_feed: bool,
    ) -> Result<Option<Vec<f32>>, EngError> {
        if self.failed {
            return Err(bad(
                "a previous CPU forward failed and invalidated the sequence state",
            ));
        }
        if self.position >= self.context || u64::from(id) >= self.spec.unpadded_vocab_size {
            return Err(bad("token or sequence is outside the Inkling text limits"));
        }

        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            if collect_logits {
                self.prepare_decode_residency()?;
            }
            self.ensure_progressive_kv_capacity(self.position + 1)?;
        }
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        let _ = serving_feed;

        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if (collect_logits || serving_feed) && self.admit_resident_token()? {
            if collect_logits {
                return self.commit_resident_token(id).map(Some);
            }
            return self.commit_resident_feed(id).map(|()| None);
        }
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        if collect_logits {
            self.window = None;
            self.failed = true;
            if let Some(logits) = self.try_metal_resident_token(id)? {
                self.failed = false;
                return Ok(Some(logits));
            }
            self.failed = false;
        }
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        self.sync_metal_resident_convs_to_host()?;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        self.release_prefill_pool_if_tight(false);
        // The host-orchestrated path below reads host rows; a chain token left them on the device.
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        self.materialize_resident()?;
        self.window = None;
        self.failed = true;
        let mut state = std::mem::take(&mut self.state);
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        let profile = self
            .weights
            .cuda_projection()
            .and_then(|cuda| cuda.begin_token().map(|start| (cuda, start)));
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        let decode_t0 = collect_logits.then(std::time::Instant::now);
        let row = self.forward_row(&mut state, id, collect_logits)?;
        let logits = row
            .head_input
            .as_deref()
            .map(|input| self.logits_for_head(input))
            .transpose()?;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Some(t0) = decode_t0
            && let Weights::Gguf(w) = &self.weights
        {
            w.observe_phase_throughput(false, 1, t0.elapsed().as_secs_f64() * 1e3);
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Some((cuda, start)) = profile {
            cuda.end_token(start, self.position, collect_logits);
        }
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Weights::Gguf(w) = &self.weights {
            w.on_host_moe_heat_step_end(!collect_logits)?;
        }
        self.position += 1;
        self.state = state;
        self.features.extend(row.features);
        self.failed = false;
        Ok(logits)
    }

    fn forward_row(
        &self,
        state: &mut [VisitState],
        id: u32,
        collect_head_input: bool,
    ) -> Result<ForwardRow, EngError> {
        let mut taps = TapRow::new(&self.taps, self.hidden());
        let stream = self.forward(state, id, &mut taps, collect_head_input)?;
        self.finish_row(&stream, taps, collect_head_input)
    }

    fn finish_row(
        &self,
        stream: &Stream,
        mut taps: TapRow<'_>,
        collect_head_input: bool,
    ) -> Result<ForwardRow, EngError> {
        let end = self.visits.len();
        let head_input = if collect_head_input || taps.wants(end) {
            let hidden = self.final_hidden(stream)?;
            taps.capture(end, &hidden);
            collect_head_input.then_some(hidden)
        } else {
            None
        };
        Ok(ForwardRow {
            head_input,
            features: taps.finish(),
        })
    }

    fn embed(&self, id: u32) -> Result<Stream, EngError> {
        let mut input = self
            .weights
            .row("model.llm.embed.weight", id as usize, self.hidden())?
            .into_owned();
        self.norm(&mut input, "model.llm.embed_norm.weight")?;
        Ok(Stream::new(input))
    }

    fn forward(
        &self,
        state: &mut [VisitState],
        id: u32,
        taps: &mut TapRow<'_>,
        decode: bool,
    ) -> Result<Stream, EngError> {
        let mut stream = self.embed(id)?;
        let core = &self.spec.core;
        let width = core.core_end - core.core_start;

        self.run_visits(
            &self.visits[..core.core_start],
            state,
            &mut stream,
            None,
            taps,
            decode,
        )?;
        let prelude = stream.clone();
        let mut bank = None;
        for pass in 0..core.num_passes {
            let start = core.core_start + pass * width;
            if pass > 0 {
                bank = Some(MessageBank {
                    first_block: prelude.block_count() + 1,
                    stream: std::mem::replace(&mut stream, prelude.clone()),
                });
            }
            self.run_visits(
                &self.visits[start..start + width],
                state,
                &mut stream,
                bank.as_ref(),
                taps,
                decode,
            )?;
        }
        let suffix = core.core_start + core.num_passes * width;
        self.run_visits(
            &self.visits[suffix..],
            state,
            &mut stream,
            None,
            taps,
            decode,
        )?;
        Ok(stream)
    }

    fn final_hidden(&self, stream: &Stream) -> Result<Vec<f32>, EngError> {
        let query = self
            .weights
            .vec("model.llm.attn_res.output_query", self.hidden())?;
        let mut last = stream.mix(0, &query);
        self.norm(&mut last, "model.llm.norm.weight")?;
        Ok(last)
    }

    fn project_logits(&self, hidden: &[f32]) -> Result<Vec<f32>, EngError> {
        self.weights.project(
            super::OUTPUT_HEAD,
            hidden,
            self.spec.unpadded_vocab_size as usize,
        )
    }

    fn logits_for_head(&self, hidden: &[f32]) -> Result<Vec<f32>, EngError> {
        let _span = self.phase_span(Work::TargetVocab);
        let cap = self.math.final_logit_softcapping;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if !self.draft_window_enabled()
            && let Weights::Gguf(weights) = &self.weights
            && let Some(cuda) = weights.cuda()
            && vocab_softcap_enabled()
            && let Some(logits) =
                cuda.capped_head(hidden, self.spec.unpadded_vocab_size as usize, cap)?
        {
            return Ok(logits);
        }
        let mut logits = self.project_logits(hidden)?;
        for value in &mut logits {
            *value = softcap(*value, cap);
        }
        if logits.iter().any(|value| !value.is_finite()) {
            return Err(bad("non-finite native CPU logits"));
        }
        Ok(logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_visits(
        &self,
        visits: &[LayerVisit],
        state: &mut [VisitState],
        stream: &mut Stream,
        bank: Option<&MessageBank>,
        taps: &mut TapRow<'_>,
        decode: bool,
    ) -> Result<(), EngError> {
        for &visit in visits {
            // The residual a test armed for this visit replaces the computed one before anything
            // reads it, the taps included.
            #[cfg(test)]
            if let Some(row) = injected_residual(visit.state_slot) {
                stream.replace_current(row);
            }
            taps.capture(visit.state_slot, stream.current());
            self.layer(visit, &mut state[visit.state_slot], stream, bank, decode)?;
        }
        Ok(())
    }

    fn layer(
        &self,
        visit: LayerVisit,
        state: &mut VisitState,
        stream: &mut Stream,
        bank: Option<&MessageBank>,
        decode: bool,
    ) -> Result<(), EngError> {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if decode
            && let Some(bank) = bank
            && self.try_resident_visit(visit, state, stream, bank)?
        {
            return Ok(());
        }
        let physical = visit.weight_layer;
        let layer = format!("model.llm.layers.{physical}");
        let residual = self.mlp_residual(
            visit,
            &layer,
            state,
            stream,
            bank,
            AttentionInput::Token { decode },
        )?;
        let prefix = format!("{layer}.mlp");
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if decode
            && !self.draft_window_enabled()
            && let Some(bank) = bank
            && let Some(mlp) =
                self.chained_mlp_experts(physical, &layer, &prefix, &residual, bank)?
        {
            return self.finish_layer(&layer, state, stream, mlp);
        }
        let input = self.finish_mlp_input(residual, bank, physical, &layer)?;
        let mlp = self.moe(physical, &prefix, &input, decode)?;
        self.finish_layer(&layer, state, stream, mlp)
    }

    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    fn chained_mlp_experts(
        &self,
        physical: usize,
        layer: &str,
        prefix: &str,
        input: &[f32],
        bank: &MessageBank,
    ) -> Result<Option<Vec<f32>>, EngError> {
        use super::cuda_projection::gguf::{
            ControlledAttentionInput,
            router::{MlpController, RouteInput},
        };
        if !Switch::ChainMlpExperts.on() {
            return Ok(None);
        }
        let Weights::Gguf(weights) = &self.weights else {
            return Ok(None);
        };
        if !weights
            .cuda()
            .is_some_and(|cuda| cuda.has_resident_route(physical as u32))
        {
            return Ok(None);
        }
        let (control, gamma) = {
            let _span = self.phase_span(Work::Controller);
            (
                self.control_input(input, bank, physical, Role::Mlp)?,
                self.weights
                    .vec(&format!("{layer}.mlp_norm.weight"), self.hidden())?,
            )
        };
        let names = control_names(layer, Role::Mlp);
        let out = weights.device_routed_experts(
            prefix,
            RouteInput {
                layer: physical as u32,
                decode: true,
                input,
                caps: [self.math.mlp_gate_softcap, self.math.mlp_up_softcap],
                scale: self.math.route_scale,
            },
            self.phase_profile.as_deref(),
            Some(MlpController {
                names: names.each_ref().map(String::as_str),
                rank: self.spec.core.gate_rank as usize,
                eps: self.math.rms_norm_eps,
                input: ControlledAttentionInput {
                    gate: &control.gate,
                    input,
                    message: &control.message,
                    gamma: &gamma,
                },
            }),
        )?;
        #[cfg(test)]
        if out.is_some() {
            self.record_device_route(physical, prefix)?;
        }
        Ok(out)
    }

    fn mlp_residual(
        &self,
        visit: LayerVisit,
        layer: &str,
        state: &mut VisitState,
        stream: &mut Stream,
        bank: Option<&MessageBank>,
        attention: AttentionInput,
    ) -> Result<Vec<f32>, EngError> {
        let physical = visit.weight_layer;
        let query = self.weights.vec(
            &format!("model.llm.attn_res.mlp_queries.{physical}"),
            self.hidden(),
        )?;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Weights::Gguf(weights) = &self.weights {
            weights.predict_experts(physical, || stream.mix(0, &query));
        }
        let attn = self.layer_attention(visit, layer, state, stream, bank, attention)?;
        Ok(self.mlp_residual_after_attention(physical, stream, &query, attn))
    }

    fn mlp_residual_after_attention(
        &self,
        physical: usize,
        stream: &mut Stream,
        query: &[f32],
        attn: Vec<f32>,
    ) -> Vec<f32> {
        let seal = physical.is_multiple_of(self.spec.n_layers_per_attn_res_block);
        attention_residual(stream, seal, query, attn)
    }

    fn finish_mlp_input(
        &self,
        mut input: Vec<f32>,
        bank: Option<&MessageBank>,
        physical: usize,
        layer: &str,
    ) -> Result<Vec<f32>, EngError> {
        self.control(&mut input, bank, physical, layer, Role::Mlp)?;
        self.norm(&mut input, &format!("{layer}.mlp_norm.weight"))?;
        Ok(input)
    }

    fn finish_layer(
        &self,
        layer: &str,
        state: &mut VisitState,
        stream: &mut Stream,
        mlp: Vec<f32>,
    ) -> Result<(), EngError> {
        stream.add_current(&self.mlp_conv(mlp, layer, state)?);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_attention(
        &self,
        visit: LayerVisit,
        layer: &str,
        state: &mut VisitState,
        stream: &Stream,
        bank: Option<&MessageBank>,
        attention: AttentionInput,
    ) -> Result<Vec<f32>, EngError> {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        {
            if let AttentionInput::Grouped(Some(projected)) = attention {
                return self.attention(layer, visit, state, projected);
            }
            if let AttentionInput::Token { decode } = attention {
                if decode
                    && let Some(output) =
                        self.chained_local_decode(visit, layer, state, stream, bank)?
                {
                    return Ok(output);
                }
                if let Some(bank) = bank
                    && !self.draft_window_enabled()
                    && let Some(projected) =
                        self.chained_attention_inputs(visit, layer, stream, bank)?
                {
                    return self.attention(layer, visit, state, projected);
                }
            }
        }
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        let AttentionInput::Token { decode: _decode } = attention;
        let inputs = self.attention_inputs(visit, layer, stream, bank)?;
        let projected = self.project_attention(layer, visit.attention, &inputs)?;
        self.attention(layer, visit, state, projected)
    }

    fn attention_inputs(
        &self,
        visit: LayerVisit,
        layer: &str,
        stream: &Stream,
        bank: Option<&MessageBank>,
    ) -> Result<[Vec<f32>; 3], EngError> {
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Some(mut rows) =
            self.grouped_attention_inputs(visit, layer, std::iter::once((stream, bank)))?
        {
            return Ok(rows.pop().expect("one attention input row was requested"));
        }
        self.attention_inputs_scalar(visit, layer, stream, bank)
    }

    fn attention_inputs_scalar(
        &self,
        visit: LayerVisit,
        layer: &str,
        stream: &Stream,
        bank: Option<&MessageBank>,
    ) -> Result<[Vec<f32>; 3], EngError> {
        let local = visit.attention == Attention::Local;
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        if let (Some(bank), Some((metal, meta, bytes))) = (bank, self.weights.metal_ref()) {
            let _span = self.phase_span(Work::Controller);
            let mut inputs: Vec<Vec<f32>> = (0..3)
                .map(|i| self.attention_input(visit, stream, i))
                .collect::<Result<_, _>>()?;
            let ctrls: Vec<_> = ATTENTION_ROLES
                .iter()
                .enumerate()
                .map(|(i, &(r, _))| self.control_input(&inputs[i], bank, visit.weight_layer, r))
                .collect::<Result<_, _>>()?;
            let names = ATTENTION_ROLES.map(|(role, _)| control_names(layer, role));
            let refs = names.each_ref().map(|t| t.each_ref().map(String::as_str));
            let gates = [ctrls[0].gate.as_slice(), &ctrls[1].gate, &ctrls[2].gate];
            let shape = [self.spec.core.gate_rank as usize, self.hidden()];
            if let Some(projs) = metal.controllers_batch(meta, bytes, refs, gates, shape)? {
                for (i, (c, p)) in ctrls.into_iter().zip(projs).enumerate() {
                    apply_control(&mut inputs[i], c.message, p);
                    self.norm_attention_input(&mut inputs[i], layer, local, i)?;
                }
                return Ok(inputs.try_into().expect("3 attention inputs"));
            }
        }
        let mut inputs = [Vec::new(), Vec::new(), Vec::new()];
        for (i, (role, _)) in ATTENTION_ROLES.into_iter().enumerate() {
            if local && i > 0 && bank.is_none() {
                inputs[i] = inputs[0].clone();
                continue;
            }
            let mut input = self.attention_input(visit, stream, i)?;
            self.control(&mut input, bank, visit.weight_layer, layer, role)?;
            self.norm_attention_input(&mut input, layer, local, i)?;
            inputs[i] = input;
        }
        Ok(inputs)
    }

    fn attention_input(
        &self,
        visit: LayerVisit,
        stream: &Stream,
        role_index: usize,
    ) -> Result<Vec<f32>, EngError> {
        let Some(query_index) = visit.weight_layer.checked_sub(1) else {
            return Ok(stream.current().to_vec());
        };
        let row = if visit.attention == Attention::Local {
            0
        } else {
            role_index
        };
        let query = self.weights.row(
            &format!("model.llm.attn_res.attn_queries.{query_index}"),
            row,
            self.hidden(),
        )?;
        Ok(stream.mix(0, &query))
    }

    fn norm_attention_input(
        &self,
        input: &mut [f32],
        layer: &str,
        local: bool,
        role_index: usize,
    ) -> Result<(), EngError> {
        self.norm(input, &attention_norm_name(layer, local, role_index))
    }

    fn norm(&self, values: &mut [f32], weight: &str) -> Result<(), EngError> {
        let weights = self.weights.vec(weight, values.len())?;
        rms_norm(values, self.math.rms_norm_eps);
        for (value, weight) in values.iter_mut().zip(weights.iter()) {
            *value *= weight;
        }
        Ok(())
    }

    fn control(
        &self,
        input: &mut [f32],
        bank: Option<&MessageBank>,
        physical: usize,
        layer: &str,
        role: Role,
    ) -> Result<(), EngError> {
        let Some(bank) = bank else {
            return Ok(());
        };
        let _span = self.phase_span(Work::Controller);
        let ControlInput { gate, message } = self.control_input(input, bank, physical, role)?;
        let names = control_names(layer, role);
        let projection = self.weights.controller(
            names.each_ref().map(String::as_str),
            &gate,
            [self.spec.core.gate_rank as usize, self.hidden()],
        )?;
        apply_control(input, message, projection);
        Ok(())
    }

    fn control_input(
        &self,
        input: &[f32],
        bank: &MessageBank,
        physical: usize,
        role: Role,
    ) -> Result<ControlInput, EngError> {
        self.control_input_with_scales(input, bank, physical, role)
            .map(|(control, _)| control)
    }

    fn control_input_with_scales(
        &self,
        input: &[f32],
        bank: &MessageBank,
        physical: usize,
        role: Role,
    ) -> Result<(ControlInput, [f32; 2]), EngError> {
        let query = self.control_query(physical, role)?;
        Ok(control_input_from(input, bank, &query))
    }

    fn control_query(&self, physical: usize, role: Role) -> Result<Cow<'_, [f32]>, EngError> {
        let (kind, offset) = match role {
            Role::Query => ("cross_pass_queries", 0),
            Role::Key => ("cross_pass_kv_queries", 0),
            Role::Value => ("cross_pass_kv_queries", 1),
            Role::Mlp => ("cross_pass_queries", 1),
        };
        let row = 2 * (physical - self.spec.core.core_start) + offset;
        self.weights.row(
            &format!("model.llm.middle_cycle_{kind}"),
            row,
            self.hidden(),
        )
    }

    fn moe_route(&self, layer: usize, prefix: &str, input: &[f32]) -> Result<MoeRoute, EngError> {
        let _span = self.phase_span(Work::Router);
        let experts = self.spec.n_routed_experts as usize;
        let logits = self
            .weights
            .project(&format!("{prefix}.gate.weight"), input, experts)?;
        let bias = self.weights.vec(&format!("{prefix}.gate.bias"), experts)?;
        let route = self.moe_route_from_logits(layer, logits, &bias)?;
        #[cfg(test)]
        self.record_router_f64(layer, prefix, input, &bias)?;
        Ok(route)
    }

    /// Records the f64 routing decision of the same router inputs beside the f32 one.
    #[cfg(test)]
    fn record_router_f64(
        &self,
        layer: usize,
        prefix: &str,
        input: &[f32],
        bias: &[f32],
    ) -> Result<(), EngError> {
        if self.taps.is_empty() || !router_f64_on() {
            return Ok(());
        }
        let experts = self.spec.n_routed_experts as usize;
        let logits = self
            .weights
            .project_f64(&format!("{prefix}.gate.weight"), input, experts)?;
        record_route_f64(
            layer,
            self.position,
            logits.into_iter(),
            bias,
            self.spec.num_experts_per_tok as usize,
        );
        Ok(())
    }

    /// Records the router decision of a routed layer the device ran. Stores its experts
    /// as read back and the margin of the host rule on the same device logits. With
    /// `FIFI_NUMERICAL_TRACE_ROUTER_F64` on, it also stores that rule's f64 decision.
    /// Without `FIFI_NUMERICAL_TRACE_DEVICE_ROUTES`, the device reads nothing back and this
    /// writes no record.
    #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
    fn record_device_route(&self, layer: usize, prefix: &str) -> Result<(), EngError> {
        if self.taps.is_empty() {
            return Ok(());
        }
        let Some((device_layer, logits, ids)) =
            super::cuda_projection::gguf::router::take_device_route()
        else {
            return Ok(());
        };
        if device_layer != layer as u32 {
            return Err(bad("CUDA route read-back belongs to another layer"));
        }
        let count = self.spec.num_experts_per_tok as usize;
        let bias = self.weights.vec(
            &format!("{prefix}.gate.bias"),
            self.spec.n_routed_experts as usize,
        )?;
        let selected: Vec<usize> = ids.iter().map(|&id| id as usize).collect();
        let route = route_scores(logits.clone(), &bias, count)?;
        let margin = routing_margin(&route.scores, &bias, count);
        let mut rule = route.selected.clone();
        rule.sort_unstable();
        let mut device = selected.clone();
        device.sort_unstable();
        if rule != device {
            DEVICE_RULE_DIFFERS.with_borrow_mut(|log| {
                log.push((
                    layer,
                    self.position,
                    route.selected.clone(),
                    selected.clone(),
                ))
            });
        }
        record_routed(layer, self.position, &selected, margin);
        if router_f64_on() {
            record_route_f64(
                layer,
                self.position,
                logits.into_iter().map(f64::from),
                &bias,
                count,
            );
        }
        Ok(())
    }

    fn moe_route_from_logits(
        &self,
        layer: usize,
        scores: Vec<f32>,
        bias: &[f32],
    ) -> Result<MoeRoute, EngError> {
        let route = route_scores(scores, bias, self.spec.num_experts_per_tok as usize)?;
        self.observe_route(layer, &route.selected);
        #[cfg(test)]
        if !self.taps.is_empty() {
            let margin = routing_margin(&route.scores, bias, route.selected.len());
            record_routed(layer, self.position, &route.selected, margin);
        }
        Ok(route)
    }

    /// Records a route's experts for the streamed expert cache.
    fn observe_route(&self, layer: usize, selected: &[usize]) {
        #[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
        quality_run::record_route(layer, selected);
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Weights::Gguf(weights) = &self.weights {
            weights.observe_experts(layer, selected);
        }
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        let _ = (layer, selected);
    }

    fn moe(
        &self,
        layer: usize,
        prefix: &str,
        input: &[f32],
        decode: bool,
    ) -> Result<Vec<f32>, EngError> {
        #[cfg(not(all(feature = "native-cuda", target_os = "linux")))]
        let _ = decode;
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if !self.draft_window_enabled()
            && let Weights::Gguf(weights) = &self.weights
            && let Some(out) = weights.device_routed_experts(
                prefix,
                super::cuda_projection::gguf::router::RouteInput {
                    layer: layer as u32,
                    decode,
                    input,
                    caps: [self.math.mlp_gate_softcap, self.math.mlp_up_softcap],
                    scale: self.math.route_scale,
                },
                self.phase_profile.as_deref(),
                None,
            )?
        {
            #[cfg(test)]
            self.record_device_route(layer, prefix)?;
            return Ok(out);
        }
        let route = self.moe_route(layer, prefix, input)?;
        self.moe_with_route(layer, prefix, input, &route)
    }

    fn moe_with_route(
        &self,
        layer: usize,
        prefix: &str,
        input: &[f32],
        route: &MoeRoute,
    ) -> Result<Vec<f32>, EngError> {
        let _span = self.phase_span(Work::Experts);
        let gate_up = format!("{prefix}.experts.w13_weight");
        let down = format!("{prefix}.experts.w2_weight");
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Weights::Gguf(weights) = &self.weights
            && let Some(output) = weights.batched_experts(
                [&gate_up, &down],
                super::cuda_projection::gguf::streaming::ResidentRoute {
                    layer: layer as u32,
                    ids: &route.selected,
                    input,
                    caps: [self.math.mlp_gate_softcap, self.math.mlp_up_softcap],
                },
                |id| route.weight(id, self.math.route_scale),
            )?
        {
            return Ok(output);
        }
        #[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
        if let Some((metal, meta, bytes)) = self.weights.metal_ref()
            && let Some(output) = metal.batched_experts(
                meta,
                bytes,
                [&gate_up, &down],
                &route.selected,
                input,
                self.hidden(),
                [self.math.mlp_gate_softcap, self.math.mlp_up_softcap],
                |id| route.weight(id, self.math.route_scale),
            )?
        {
            return Ok(output);
        }
        let activation = self.weights.activate(input)?;
        let mut output = vec![0.0; self.hidden()];
        #[cfg(all(feature = "native-cuda", target_os = "linux"))]
        if let Weights::Gguf(weights) = &self.weights
            && weights.stream_experts(
                [&gate_up, &down],
                layer as u32,
                &route.selected,
                input,
                |gate, up| self.math.expert_activation(gate, up),
                |id, row| add(&mut output, row, route.weight(id, self.math.route_scale)),
            )?
        {
            return Ok(output);
        }
        for &id in &route.selected {
            let key = ExpertId {
                layer: layer as u32,
                expert: u32::try_from(id).map_err(|_| bad("Inkling expert id overflows"))?,
            };
            let pairs = self
                .weights
                .expert(&gate_up, key, activation.as_ref(), input)?;
            let middle: Vec<f32> = pairs
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[gate, up]| self.math.expert_activation(gate, up))
                .collect();
            let activation = self.weights.activate(&middle)?;
            let contribution = self
                .weights
                .expert(&down, key, activation.as_ref(), &middle)?;
            add(
                &mut output,
                &contribution,
                route.weight(id, self.math.route_scale),
            );
        }
        Ok(output)
    }
}

/// One profile snapshot of the device residency: the free device bytes, the resident whole
/// expert bytes, the adaptive cache bytes and the whole-layer count.
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn residency_step(step: &'static str, weights: &Weights) -> Option<serde_json::Value> {
    let cuda = match weights {
        Weights::Gguf(w) => w.cuda()?,
        _ => return None,
    };
    let (resident, cache, whole_layers) = cuda.residency_bytes();
    Some(serde_json::json!({
        "step": step,
        "free": cuda.free_device_bytes().ok(),
        "resident": resident,
        "cache": cache,
        "whole_layers": whole_layers,
    }))
}

fn control_names(layer: &str, role: Role) -> [String; 3] {
    let ctrl = format!("{layer}.controllers.{}", role.name());
    ["down", "gain", "forget"].map(|part| format!("{ctrl}.{part}_weight"))
}

fn attention_norm_name(layer: &str, local: bool, role_index: usize) -> String {
    let norm = if local {
        "attn_norm"
    } else {
        ATTENTION_ROLES[role_index].1
    };
    format!("{layer}.{norm}.weight")
}

fn apply_control(input: &mut [f32], message: Vec<f32>, [gain, forget]: [Vec<f32>; 2]) {
    for (((value, message), gain), forget) in input.iter_mut().zip(message).zip(gain).zip(forget) {
        *value = (*value - forget.tanh() * *value) + gain.tanh() * message;
    }
}

enum AttentionInput {
    Token {
        decode: bool,
    },
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    Grouped(Option<super::cpu_attention::AttentionProjection>),
}

struct MoeRoute {
    selected: Vec<usize>,
    scores: Vec<f32>,
    total: f32,
}

impl MoeRoute {
    fn weight(&self, expert: usize, scale: f32) -> f32 {
        scale * (self.scores[expert] / self.total)
    }
}

pub(crate) fn inspect_cpu_config(
    bytes: &[u8],
    spec: &TextSpec,
    context: u32,
    tokenizer_dir: &Path,
) -> Result<(), EngError> {
    let config = CpuConfig::parse(bytes, spec, context as usize)?;
    let bundle = crate::family::chat_protocols::load_inkling_tokenizer(
        tokenizer_dir,
        crate::family::INKLING_LOOP_PROTOCOL,
    )?;
    validate_tokenizer(
        spec.unpadded_vocab_size as u32,
        config.eos_token_id,
        bundle.vocab_size(),
        bundle.eos_token_ids(),
    )
}

pub(crate) fn inspect_gguf_config(
    plan: &GgufPlan,
    context: u32,
    tokenizer_dir: &Path,
) -> Result<(), EngError> {
    let config = CpuConfig::from_gguf(plan, context as usize)?;
    let bundle = crate::family::chat_protocols::load_inkling_tokenizer(
        tokenizer_dir,
        crate::family::INKLING_LOOP_PROTOCOL,
    )?;
    validate_tokenizer(
        plan.spec.unpadded_vocab_size as u32,
        config.eos_token_id,
        bundle.vocab_size(),
        bundle.eos_token_ids(),
    )
}

fn validate_tokenizer(
    model_vocab: u32,
    model_eos: u32,
    vocab: u32,
    eos: &[u32],
) -> Result<(), EngError> {
    if model_vocab != vocab || !eos.contains(&model_eos) {
        return Err(bad(
            "tokenizer vocabulary or EOS differs from the checkpoint",
        ));
    }
    Ok(())
}

impl CpuConfig {
    fn from_gguf(plan: &GgufPlan, context: usize) -> Result<Self, EngError> {
        let meta = Metadata::new(&plan.header);
        let arch = plan.layout.architecture();
        let int = |key| {
            meta.integer(&format!("{arch}.{key}"))
                .map(|value| value as usize)
        };
        let float = |key| meta.float(&format!("{arch}.{key}"));
        let eos = meta.integer("tokenizer.ggml.eos_token_id")?;
        if eos >= plan.spec.unpadded_vocab_size {
            return Err(bad("GGUF EOS is outside the unpadded vocabulary"));
        }
        let math = TextMath {
            d_rel: int("attention.relative_length")?,
            rel_extent: int("attention.relative_extent")?,
            sconv_kernel_size: int("shortconv.l_cache")?,
            rms_norm_eps: float("attention.layer_norm_rms_epsilon")?,
            qk_l2_clip_threshold: float("attention.qk_clip")?,
            rel_l2_clip_threshold: float("attention.relative_clip")?,
            log_scaling_n_floor: int("attention.log_scale_floor")?,
            log_scaling_alpha: float("attention.log_scale_alpha")?,
            final_logit_softcapping: float("final_logit_softcapping")?,
            mlp_gate_softcap: float("activation.situ_beta")?,
            mlp_up_softcap: float("activation.situ_linear_beta")?,
            route_scale: float("expert_weights_scale")?,
            q_bias: false,
            o_bias: false,
            attn_res_normalize_values: true,
            use_value_norm_no_gamma: true,
            use_gate_bias: true,
        };
        math.validate(context, &plan.spec)?;
        Ok(Self {
            eos_token_id: eos as u32,
            text_config: math,
        })
    }

    fn parse(bytes: &[u8], spec: &TextSpec, context: usize) -> Result<Self, EngError> {
        let config: Self = serde_json::from_slice(bytes)
            .map_err(|error| bad(format!("read text forward parameters: {error}")))?;
        config.text_config.validate(context, spec)?;
        Ok(config)
    }
}

impl TextMath {
    fn validate_common(&self, context: usize, spec: &TextSpec) -> Result<(), EngError> {
        let max = spec.model_max_length as usize;
        if !(1..=max).contains(&context) {
            return Err(bad(format!("Inkling text context must be in 1..={max}")));
        }
        if self.log_scaling_n_floor == 0
            || self.log_scaling_n_floor > (1 << 30) - 1
            || !self.log_scaling_alpha.is_finite()
            || self.log_scaling_alpha < 0.0
        {
            return Err(bad(
                "Inkling log query scale needs a positive floor and a finite, non-negative alpha",
            ));
        }
        if self.q_bias
            || self.o_bias
            || !self.use_gate_bias
            || !self.attn_res_normalize_values
            || !self.use_value_norm_no_gamma
            || ![
                self.rms_norm_eps,
                self.qk_l2_clip_threshold,
                self.rel_l2_clip_threshold,
                self.final_logit_softcapping,
                self.mlp_gate_softcap,
                self.mlp_up_softcap,
                self.route_scale,
            ]
            .into_iter()
            .all(|value| value.is_finite() && value > 0.0)
        {
            return Err(bad("unsupported native CPU forward parameters"));
        }
        Ok(())
    }

    fn validate(&self, context: usize, spec: &TextSpec) -> Result<(), EngError> {
        self.validate_common(context, spec)?;
        // The CPU pilot accepts the released Mini attention and convolution sizes.
        let attention_dims = [
            spec.num_attention_heads,
            spec.num_key_value_heads,
            spec.head_dim,
            spec.swa_num_attention_heads,
            spec.swa_num_key_value_heads,
            spec.swa_head_dim,
        ];
        if attention_dims != [24, 8, 128, 24, 8, 128]
            || spec.hidden_size != 2304
            || spec.vocab_size != 201_024
            || spec.unpadded_vocab_size != 200_058
            || [self.d_rel, self.rel_extent, self.sconv_kernel_size] != [16, 1024, 4]
        {
            return Err(bad("unsupported native CPU forward parameters"));
        }
        Ok(())
    }
}

pub(super) fn route(scores: &[f32], bias: &[f32], count: usize) -> Result<Vec<usize>, EngError> {
    let mut order: Vec<(usize, f32)> = scores
        .iter()
        .zip(bias)
        .enumerate()
        .map(|(id, (score, bias))| (id, score + bias))
        .collect();
    if order.iter().any(|&(_, score)| !score.is_finite()) {
        return Err(bad("non-finite expert routing score"));
    }
    order.sort_unstable_by(|(left_id, left), (right_id, right)| {
        right.total_cmp(left).then_with(|| left_id.cmp(right_id))
    });
    Ok(order.into_iter().take(count).map(|(id, _)| id).collect())
}

pub(super) fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

pub(super) fn rms_norm(x: &mut [f32], eps: f32) {
    rms_norm_with_scale(x, eps);
}

/// Adds the attention output to the stream (sealing a block at a block boundary) and returns the
/// stream's MLP depth mix for `query`.
fn attention_residual(stream: &mut Stream, seal: bool, query: &[f32], attn: Vec<f32>) -> Vec<f32> {
    if seal {
        stream.seal(attn);
    } else {
        stream.add_current(&attn);
    }
    stream.mix(0, query)
}

/// The controller input of one role: the row's input followed by the message the bank mixes for
/// `query`, each half RMS-normalized, and the two norm scales.
fn control_input_from(
    input: &[f32],
    bank: &MessageBank,
    query: &[f32],
) -> (ControlInput, [f32; 2]) {
    let message = bank.stream.mix(bank.first_block, query);
    let mut gate = input.to_vec();
    gate.extend_from_slice(&message);
    let (left, right) = gate.split_at_mut(input.len());
    let scales = [
        rms_norm_with_scale(left, MIX_EPS),
        rms_norm_with_scale(right, MIX_EPS),
    ];
    (ControlInput { gate, message }, scales)
}

fn rms_norm_with_scale(x: &mut [f32], eps: f32) -> f32 {
    let scale = (dot(x, x) / x.len() as f32 + eps).sqrt().recip();
    for value in x {
        *value *= scale;
    }
    scale
}

pub(super) fn sigmoid(x: f32) -> f32 {
    (1.0 + (-x).exp()).recip()
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
fn vocab_softcap_enabled() -> bool {
    Switch::VocabSoftcap.on()
}

fn softcap(x: f32, cap: f32) -> f32 {
    cap * (x / cap).tanh()
}

fn add(dst: &mut [f32], src: &[f32], scale: f32) {
    for (dst, src) in dst.iter_mut().zip(src) {
        *dst += scale * src;
    }
}

#[test]
fn routing_uses_bias_to_rank_and_orders_ties_by_expert() {
    assert_eq!(
        route(&[0.9, 0.2, 0.5, 0.5], &[0.0, 1.0, 0.0, 0.0], 3).unwrap(),
        [1, 0, 2]
    );
}

#[test]
fn route_f64_ranks_like_route_and_measures_the_margin() {
    let (selected, margin) = route_f64(vec![0.875, 1.25, 0.5, 0.125], 3);
    assert_eq!(selected, [1, 0, 2]);
    assert_eq!(margin, 0.375);
    // Equal keys keep the lower expert first.
    assert_eq!(
        route_f64(vec![0.875, 1.25, 0.5, 0.5, 0.125], 4).0,
        [1, 0, 2, 3]
    );
}

#[test]
#[ignore = "requires the native Inkling 2 Mini safetensors checkpoint"]
fn native_cpu_logits() {
    logits_probe(|_| ());
}

#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
#[test]
#[ignore = "requires a leased CUDA device and the native Mini checkpoint"]
fn native_cuda_logits() {
    logits_probe(|model| model.enable_cuda(0).unwrap());
}

#[cfg(test)]
fn logits_probe(prepare: impl FnOnce(&mut CpuForward)) {
    use std::{
        env,
        io::{BufWriter, Write},
        time::Instant,
    };

    let directory = env::var_os("FIFI_INKLING_MODEL_DIR").expect("set FIFI_INKLING_MODEL_DIR");
    let output = env::var_os("FIFI_INKLING_LOGITS").expect("set FIFI_INKLING_LOGITS");
    let tokens =
        env::var("FIFI_INKLING_TOKEN_IDS").expect("set comma-separated FIFI_INKLING_TOKEN_IDS");
    let tokens = tokens
        .split(',')
        .map(|token| token.parse::<u32>().expect("invalid token ID"))
        .collect::<Vec<_>>();
    let last_only = env::var_os("FIFI_INKLING_LAST_LOGITS_ONLY").is_some();
    let mut model = CpuForward::open(Path::new(&directory), tokens.len()).unwrap();
    prepare(&mut model);
    let mut output = BufWriter::new(fs::File::create(output).unwrap());
    let last_index = tokens.len() - 1;
    for (index, token) in tokens.into_iter().enumerate() {
        let start = Instant::now();
        let Some(logits) = model
            .token(token, !last_only || index == last_index)
            .unwrap()
        else {
            eprintln!(
                "token={token} prefill seconds={:.3}",
                start.elapsed().as_secs_f64()
            );
            continue;
        };
        let top = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        eprintln!(
            "token={token} top_id={} top_logit={} seconds={:.3}",
            top.0,
            top.1,
            start.elapsed().as_secs_f64()
        );
        for value in logits {
            output.write_all(&value.to_le_bytes()).unwrap();
        }
    }
    output.flush().unwrap();
}

#[cfg(test)]
mod query_scale_tests {
    use super::{Attention, InklingSnapshotSpec, LayerVisit, PrefixState, TextMath, VisitState};
    use std::sync::Arc;

    fn math() -> TextMath {
        serde_json::from_value(serde_json::json!({
            "d_rel": 16, "rel_extent": 1024, "sconv_kernel_size": 4, "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 1.0, "rel_l2_clip_threshold": 1.0,
            "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1,
            "final_logit_softcapping": 30.0, "mlp_gate_softcap": 1.0, "mlp_up_softcap": 1.0,
            "route_scale": 1.0, "q_bias": false, "o_bias": false,
            "attn_res_normalize_values": true, "use_value_norm_no_gamma": true,
            "use_gate_bias": true
        }))
        .unwrap()
    }

    /// Exactly 1 on a local visit and through the floor, so a context of at most the floor
    /// keeps its bits; past it, `1 + alpha * ln((position + 1) / floor)`.
    #[test]
    fn the_query_scale_is_one_through_the_floor_and_logarithmic_past_it() {
        let math = math();
        for position in [0, 1023, 8191] {
            assert_eq!(
                math.query_scale(Attention::Global, position).to_bits(),
                1f32.to_bits()
            );
        }
        for position in [8191, 100_000, 1 << 20] {
            assert_eq!(
                math.query_scale(Attention::Local, position).to_bits(),
                1f32.to_bits()
            );
        }
        for (position, want) in [
            (8192, 1.0 + 0.1 * (8193f64 / 8192.0).ln()),
            (16_383, 1.0 + 0.1 * 2f64.ln()),
            (262_143, 1.0 + 0.1 * 32f64.ln()),
        ] {
            let got = f64::from(math.query_scale(Attention::Global, position));
            assert!(
                (got - want).abs() <= 1e-6,
                "position {position}: {got} against {want}"
            );
        }
    }

    fn make_synthetic_prefix_state(
        spec: &InklingSnapshotSpec,
        fed: usize,
        seed: u32,
    ) -> PrefixState {
        let mut x = seed as u64 + 0x9e37_79b9_7f4a_7c15;
        let mut next_f32 = || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            f32::from_bits(((x >> 32) as u32 & 0x3fff_ffff) | 0x3e00_0000)
        };
        let mut visits = Vec::with_capacity(spec.visits.len());
        for v in &spec.visits {
            let (_, _, kv_width) = spec.visit_dims(v.attention);
            let rows = match v.attention {
                Attention::Local => fed.min(spec.window),
                Attention::Global => fed,
            };
            let active_conv = fed.min(spec.past);
            let mut conv_bytes = Vec::new();
            for w in [kv_width, kv_width, spec.hidden, spec.hidden] {
                for _ in 0..active_conv {
                    for _ in 0..w {
                        conv_bytes.extend_from_slice(&next_f32().to_le_bytes());
                    }
                }
                if spec.past > active_conv {
                    conv_bytes.resize(conv_bytes.len() + (spec.past - active_conv) * w * 4, 0);
                }
            }
            let mut k_bytes = Vec::with_capacity(rows * kv_width * 4);
            let mut v_bytes = Vec::with_capacity(rows * kv_width * 4);
            for _ in 0..(rows * kv_width) {
                k_bytes.extend_from_slice(&next_f32().to_le_bytes());
                v_bytes.extend_from_slice(&next_f32().to_le_bytes());
            }
            visits.push(
                VisitState::from_snapshot_parts(
                    fed,
                    spec.past,
                    kv_width,
                    spec.hidden,
                    rows,
                    &conv_bytes,
                    &k_bytes,
                    &v_bytes,
                )
                .expect("synthetic visit"),
            );
        }
        let mut features = Vec::new();
        if !spec.taps.is_empty() {
            let feat_width = spec.taps.len() * spec.hidden;
            for _ in 0..fed {
                let row: Vec<f32> = (0..feat_width).map(|_| next_f32()).collect();
                features.push(Arc::from(row));
            }
        }
        PrefixState {
            position: fed,
            visits,
            features,
        }
    }

    fn synthetic_spec(taps: Vec<usize>) -> InklingSnapshotSpec {
        InklingSnapshotSpec {
            visits: vec![
                LayerVisit {
                    weight_layer: 0,
                    state_slot: 0,
                    attention: Attention::Local,
                },
                LayerVisit {
                    weight_layer: 1,
                    state_slot: 1,
                    attention: Attention::Global,
                },
                LayerVisit {
                    weight_layer: 2,
                    state_slot: 2,
                    attention: Attention::Local,
                },
            ],
            context: 2_048,
            past: 3,
            hidden: 16,
            swa_kv_heads: 2,
            swa_head_dim: 8,
            global_kv_heads: 4,
            global_head_dim: 8,
            window: 8,
            taps,
            local_kv_format: crate::family::kv_format::KvFormat::F32,
            global_kv_format: crate::family::kv_format::KvFormat::F32,
            kv_transform: crate::family::kv_format::KvTransformMeta::NONE,
        }
    }

    #[test]
    fn inkling_native_hadamard_snapshot_preserves_int8_g32_transform_identity_and_fails_closed() {
        use crate::family::kv_format::{KvFormat, KvTransformMeta};
        use crate::family::step::state_disk::{pack_snapshot_planes, unpack_snapshot_planes};

        const INT8_G32: KvFormat = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        let mut base = synthetic_spec(Vec::new());
        base.swa_head_dim = 128;
        base.global_head_dim = 128;
        let plain_f32_shape = base.shape().expect("plain f32 shape");

        let mut q8_plain_spec = InklingSnapshotSpec {
            visits: base.visits.clone(),
            context: base.context,
            past: base.past,
            hidden: base.hidden,
            swa_kv_heads: base.swa_kv_heads,
            swa_head_dim: base.swa_head_dim,
            global_kv_heads: base.global_kv_heads,
            global_head_dim: base.global_head_dim,
            window: base.window,
            taps: Vec::new(),
            local_kv_format: INT8_G32,
            global_kv_format: INT8_G32,
            kv_transform: KvTransformMeta::NONE,
        };
        let q8_plain_shape = q8_plain_spec.shape().expect("plain q8 shape");

        q8_plain_spec.kv_transform = KvTransformMeta::FWHT_Q8_D256;
        assert!(
            q8_plain_spec.shape().is_err(),
            "head_dim=128 Inkling layout must reject d=256 transform"
        );

        q8_plain_spec.kv_transform = KvTransformMeta::FWHT_Q8_D128;
        let h128_shape = q8_plain_spec.shape().expect("h128 shape");
        assert!(h128_shape.has_visit_transforms());
        for slot in 0..h128_shape.visits.len() {
            assert_eq!(
                h128_shape.effective_visit_transform(slot),
                KvTransformMeta::FWHT_Q8_D128
            );
        }
        assert!(
            !h128_shape.same_layout(&q8_plain_shape),
            "transformed shape must reject untagged Int8 snapshot"
        );
        assert!(
            !h128_shape.same_layout(&plain_f32_shape),
            "transformed Int8 shape must reject F32 snapshot"
        );

        let positions = 12usize;
        let conv_bytes = q8_plain_shape.ring.unwrap();
        let fixed_in: Vec<u8> = (0..conv_bytes).map(|i| ((i * 7 + 3) % 251) as u8).collect();
        let plane_pattern = |slot: usize, is_v: bool, first: usize, row: usize, idx: usize| -> u8 {
            ((slot * 31 + usize::from(is_v) * 17 + (first + row) * 13 + idx * 5) % 241) as u8
        };
        let snap = pack_snapshot_planes(
            &h128_shape,
            positions,
            fixed_in.clone(),
            |slot, first, rows, k_dst, v_opt| {
                let v_dst = v_opt.expect("V plane");
                let k_row = k_dst.len() / rows;
                for r in 0..rows {
                    for i in 0..k_row {
                        k_dst[r * k_row + i] = plane_pattern(slot, false, first, r, i);
                        v_dst[r * k_row + i] = plane_pattern(slot, true, first, r, i);
                    }
                }
                Ok(())
            },
        )
        .expect("pack native Int8 + dh128 slab");
        assert_eq!(snap.shape(), &h128_shape);

        let mut restored_planes = Vec::new();
        let fixed_out = unpack_snapshot_planes(
            &h128_shape,
            positions,
            snap.buffer(),
            |slot, first_pos, rows, is_v, bytes| {
                let row_bytes = bytes.len() / rows;
                for r in 0..rows {
                    for (i, &got) in bytes[r * row_bytes..(r + 1) * row_bytes].iter().enumerate() {
                        assert_eq!(got, plane_pattern(slot, is_v, first_pos, r, i));
                    }
                }
                restored_planes.push((slot, first_pos, rows, is_v, bytes.len()));
                Ok(())
            },
        )
        .expect("unpack native Int8 + dh128 slab");
        assert_eq!(fixed_out, fixed_in.as_slice());
        assert_eq!(restored_planes.len(), h128_shape.visits.len() * 2);

        // Sparse slot export + bounded-RAM chunked streaming restore must preserve transformed
        // representation bitwise across uneven chunk splits without inverse FWHT or requant.
        let (sparse_pos, sparse_total, sparse_slot) =
            crate::family::step::state_disk::export_sparse_snapshot_slot(
                &h128_shape,
                positions,
                6,
                fixed_in.clone(),
                |slot, first, rows, k_dst, v_opt| {
                    let v_dst = v_opt.expect("V plane");
                    let k_row = k_dst.len() / rows;
                    for r in 0..rows {
                        for i in 0..k_row {
                            k_dst[r * k_row + i] = plane_pattern(slot, false, first, r, i);
                            v_dst[r * k_row + i] = plane_pattern(slot, true, first, r, i);
                        }
                    }
                    Ok(())
                },
            )
            .expect("export sparse h128 slot");
        assert_eq!(sparse_pos, positions);
        assert_eq!(sparse_total as usize, snap.buffer().len());

        let (planned_total, fixed_len, spans) =
            crate::family::step::state_disk::plan_snapshot_slab(&h128_shape, positions)
                .expect("plan h128 slab");
        assert_eq!(planned_total, snap.buffer().len());
        assert_eq!(fixed_len, conv_bytes);
        let mut raw_fixed = vec![0u8; fixed_len];
        crate::family::kv_disk::SlotBytes::read(sparse_slot.as_ref(), 0, &mut raw_fixed)
            .expect("read sparse fixed prefix");
        assert_eq!(raw_fixed, &snap.buffer()[..fixed_len]);

        let skip_prefix = 6usize;
        let mut skipped_probe = vec![0u8; 16];
        assert!(
            spans
                .iter()
                .any(|sp| h128_shape.visits[sp.visit_slot].window.is_none()),
            "test fixture must include at least one non-windowed global visit"
        );
        for span in &spans {
            let vshape = &h128_shape.visits[span.visit_slot];
            let rows = (span.slab_end - span.slab_start) / span.row_bytes;
            let skipped = if vshape.window.is_none() {
                skip_prefix.min(rows)
            } else {
                0
            };
            if skipped > 0 {
                assert!(
                    crate::family::kv_disk::SlotBytes::read(
                        sparse_slot.as_ref(),
                        span.slab_start,
                        &mut skipped_probe,
                    )
                    .is_err(),
                    "reading skipped prefix bytes at slot {} must fail closed",
                    span.visit_slot
                );
            }
            let tail_off = span.slab_start + skipped * span.row_bytes;
            if tail_off < span.slab_end {
                let mut seg = vec![0u8; span.slab_end - tail_off];
                crate::family::kv_disk::SlotBytes::read(sparse_slot.as_ref(), tail_off, &mut seg)
                    .expect("read sparse segment tail");
                assert_eq!(seg, &snap.buffer()[tail_off..span.slab_end]);
            }
        }
        // Stream canonical slab across uneven chunks through RowStreamingReassembler.
        let mut reasm =
            crate::family::step::state_disk::RowStreamingReassembler::from_snapshot_shape(
                &h128_shape,
                positions,
            )
            .expect("streaming reassembler");
        let mut restored_stream = Vec::new();
        let mut off = 0usize;
        for step_chunk in [17usize, 97, 251, 509, 1024] {
            if off >= snap.buffer().len() {
                break;
            }
            let end = (off + step_chunk).min(snap.buffer().len());
            reasm
                .place_chunk(
                    off,
                    &snap.buffer()[off..end],
                    |slot, first_pos, rows, is_v, bytes| {
                        let row_bytes = bytes.len() / rows;
                        for r in 0..rows {
                            for (i, &got) in
                                bytes[r * row_bytes..(r + 1) * row_bytes].iter().enumerate()
                            {
                                assert_eq!(got, plane_pattern(slot, is_v, first_pos, r, i));
                            }
                        }
                        restored_stream.push((slot, first_pos, rows, is_v));
                        Ok(())
                    },
                )
                .expect("place streaming chunk");
            off = end;
        }
        if off < snap.buffer().len() {
            reasm
                .place_chunk(
                    off,
                    &snap.buffer()[off..],
                    |slot, first_pos, rows, is_v, bytes| {
                        let row_bytes = bytes.len() / rows;
                        for r in 0..rows {
                            for (i, &got) in
                                bytes[r * row_bytes..(r + 1) * row_bytes].iter().enumerate()
                            {
                                assert_eq!(got, plane_pattern(slot, is_v, first_pos, r, i));
                            }
                        }
                        restored_stream.push((slot, first_pos, rows, is_v));
                        Ok(())
                    },
                )
                .expect("place final streaming chunk");
        }
        assert_eq!(reasm.finish(positions).unwrap(), fixed_in);
        assert!(!restored_stream.is_empty());
    }

    #[test]
    fn inkling_snapshot_roundtrips_local_global_convs_and_dspark_bit_exact() {
        let plain_spec = synthetic_spec(Vec::new());
        let dspark_spec = synthetic_spec(vec![0, 2]);
        let dspark_other_taps = synthetic_spec(vec![0, 1, 2]);

        for fed in [0usize, 2, 3, 8, 17] {
            let plain = make_synthetic_prefix_state(&plain_spec, fed, 100 + fed as u32);
            let snap = plain_spec.pack(&plain, false).expect("pack plain");
            let restored = plain_spec.unpack(&snap).expect("unpack plain");
            assert_eq!(restored.position, fed);
            assert!(restored.features.is_empty());
            for (slot, (a, b)) in plain.visits.iter().zip(&restored.visits).enumerate() {
                a.bitwise_eq(b)
                    .unwrap_or_else(|e| panic!("plain fed={fed} visit {slot}: {e}"));
            }
            // Refuses restoring non-DSpark snapshot into DSpark-enabled load.
            assert!(
                dspark_spec.unpack(&snap).is_err(),
                "must refuse non-DSpark snapshot on DSpark load (fed={fed})"
            );

            let dspark = make_synthetic_prefix_state(&dspark_spec, fed, 200 + fed as u32);
            let dsnap = dspark_spec.pack(&dspark, false).expect("pack dspark");
            let drest = dspark_spec.unpack(&dsnap).expect("unpack dspark");
            assert_eq!(drest.position, fed);
            assert_eq!(drest.features.len(), fed);
            for (slot, (a, b)) in dspark.visits.iter().zip(&drest.visits).enumerate() {
                a.bitwise_eq(b)
                    .unwrap_or_else(|e| panic!("dspark fed={fed} visit {slot}: {e}"));
            }
            for (pos, (fa, fb)) in dspark.features.iter().zip(&drest.features).enumerate() {
                assert_eq!(
                    fa.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    fb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "dspark fed={fed} feature[{pos}] mismatch"
                );
            }
            // Refuses restoring DSpark snapshot into plain load or mismatched tap count.
            assert!(plain_spec.unpack(&dsnap).is_err());
            assert!(dspark_other_taps.unpack(&dsnap).is_err());
        }
    }

    #[test]
    fn inkling_step_disk_tier_persists_restarts_and_isolates_dspark_identity() {
        use crate::family::kv_disk::KvCacheSettings;
        use crate::family::session::SaveKind;
        use crate::family::step::layout::PositionEncoding;
        use crate::family::step::state_disk::open_serial_disk_tier;
        use std::time::Duration;

        let dir = tempfile::tempdir().expect("tempdir");
        let kv_cfg = KvCacheSettings {
            enabled: Some(true),
            dir: Some(dir.path().join("cache")),
            quota_bytes: Some(1 << 28),
        };
        let text_id = crate::tokenizer::TokenizerIdentity {
            tokenizer_json: [1u8; 32],
            tokenizer_config_json: [2u8; 32],
            chat_template_jinja: [3u8; 32],
            generation_config_json: [4u8; 32],
        };
        let spec = synthetic_spec(vec![0, 2]);
        let shape = spec.shape().expect("shape");
        let fed = 1_200usize;
        let state = make_synthetic_prefix_state(&spec, fed, 77);
        let snap = spec.pack(&state, false).expect("pack");
        let key: Vec<u32> = (0..=(fed as u32)).map(|i| i.wrapping_mul(13) + 5).collect();
        let mut prompt = key.clone();
        prompt.extend_from_slice(&[99, 100, 101]);

        // Explicit gate: None config stays off.
        let none_tier = open_serial_disk_tier(
            "inkling2",
            "inkling2",
            "inkling2.text",
            "cpu.reference",
            None,
            true,
            "weights-a".into(),
            &text_id,
            &shape,
            spec.context,
            &PositionEncoding::Relative,
            512,
            "inkling2 backend=cpu kv=f32 dspark=taps:[0, 2];draft:d1".into(),
            false,
        )
        .expect("plan none");
        assert!(
            none_tier.is_none(),
            "explicit gate must stay off without kv_cache"
        );

        // Open with explicit kv_cache, spill Periodic checkpoint, drain cleanly.
        let mut tier = crate::family::kv_disk::with_test_probe_rate(
            crate::family::kv_disk::HEALTHY_TEST_PROBE_RATE_BPS,
            || {
                open_serial_disk_tier(
                    "inkling2",
                    "inkling2",
                    "inkling2.text",
                    "cpu.reference",
                    Some(&kv_cfg),
                    true,
                    "weights-a".into(),
                    &text_id,
                    &shape,
                    spec.context,
                    &PositionEncoding::Relative,
                    512,
                    "inkling2 backend=cpu kv=f32 dspark=taps:[0, 2];draft:d1".into(),
                    false,
                )
            },
        )
        .expect("open tier")
        .expect("tier on");
        assert!(tier.spill_snapshot(&key, SaveKind::Periodic, snap));
        let outcome = tier.drain_pending_with_bound(&|_, _| Duration::from_secs(60));
        assert!(outcome.persisted && !outcome.pending && !outcome.failed_or_timed_out);
        assert_eq!(outcome.last_durable_positions, Some(fed));
        drop(tier);

        // Reopen with mismatched DSpark draft digest -> must NOT hit.
        let mut wrong_draft = crate::family::kv_disk::with_test_probe_rate(
            crate::family::kv_disk::HEALTHY_TEST_PROBE_RATE_BPS,
            || {
                open_serial_disk_tier(
                    "inkling2",
                    "inkling2",
                    "inkling2.text",
                    "cpu.reference",
                    Some(&kv_cfg),
                    true,
                    "weights-a".into(),
                    &text_id,
                    &shape,
                    spec.context,
                    &PositionEncoding::Relative,
                    512,
                    "inkling2 backend=cpu kv=f32 dspark=taps:[0, 2];draft:d2".into(),
                    false,
                )
            },
        )
        .expect("open wrong draft")
        .expect("tier on");
        assert!(wrong_draft.promote_snapshot(&prompt, 0).is_none());
        drop(wrong_draft);

        // Reopen with matching identity -> bit-exact restore of visits + convs + DSpark features.
        let mut reopened = crate::family::kv_disk::with_test_probe_rate(
            crate::family::kv_disk::HEALTHY_TEST_PROBE_RATE_BPS,
            || {
                open_serial_disk_tier(
                    "inkling2",
                    "inkling2",
                    "inkling2.text",
                    "cpu.reference",
                    Some(&kv_cfg),
                    true,
                    "weights-a".into(),
                    &text_id,
                    &shape,
                    spec.context,
                    &PositionEncoding::Relative,
                    512,
                    "inkling2 backend=cpu kv=f32 dspark=taps:[0, 2];draft:d1".into(),
                    false,
                )
            },
        )
        .expect("reopen")
        .expect("tier on");
        let (key_len, loaded_snap) = reopened
            .promote_snapshot(&prompt, 0)
            .expect("must promote saved Inkling snapshot");
        assert_eq!(key_len, key.len());
        let restored = spec.unpack(&loaded_snap).expect("unpack promoted");
        assert_eq!(restored.position, fed);
        assert_eq!(restored.features.len(), fed);
        for (slot, (a, b)) in state.visits.iter().zip(&restored.visits).enumerate() {
            a.bitwise_eq(b)
                .unwrap_or_else(|e| panic!("reopened visit {slot}: {e}"));
        }
        for (pos, (fa, fb)) in state.features.iter().zip(&restored.features).enumerate() {
            assert_eq!(
                fa.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                fb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "reopened feature[{pos}] mismatch"
            );
        }
    }
}
