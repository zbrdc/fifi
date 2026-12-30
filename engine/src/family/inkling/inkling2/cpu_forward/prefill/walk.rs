//! Unified single-stream Inkling CUDA prefill driven by the shared `family::step::recipe::Walk`.
//!
//! Every prefill stage runs on one CUDA stream (`ResidentAttention::stream()`). Those stages are
//! chunk embedding gather (`step::tail::Tail`), depth-attention seeding, and pass mark/rewind
//! and residual seal/add (`step::depth::Depth`). The remaining stages are attention & MLP
//! controllers, relative attention, device-only grouped MoE routing (`DeferredRoute`), and output
//! short convolutions. Execution uses zero cross-stream `cudaEventRecord` / `cudaStreamWaitEvent`
//! edges and zero per-visit MoE host syncs.

use std::cell::RefCell;
use std::collections::VecDeque;

use super::super::{
    ATTENTION_ROLES, MIX_EPS,
    controller_batch::{controller_batch_enabled, multirow_controllers_enabled, name_refs},
};
use super::{
    Attention, CpuForward, EngError, GgufTextWeights, Role, VisitState, attention_norm_name, bad,
    control_names, prefill_projection_batch_enabled, resident_mlp,
};
use crate::family::inkling::inkling2::{
    cpu_attention::DeferredTile,
    cuda_projection::{
        DEVICE_HEADROOM,
        gguf::{
            ControlledRows, DeferredRoute, PROMPT_TILES,
            attention::{
                ResidentAttention,
                prefill::{self, PrefillConv},
            },
        },
    },
    phase_profile::Work,
    recipe,
    switches::Switch,
};
use crate::family::project::cuda::CudaWeights;
use crate::family::step::{
    depth::{self as step_depth, Depth, DepthSite, Mix},
    layout::StepStateLayout,
    recipe::{Layer, Model, Repeat, Site, Stage, Walk},
    rows::StepIo,
    scratch::{Core, OnDevice},
    state::State,
    stepper::{BatchedDenseHead, DenseHeadScratch},
    tail::Tail,
    walk::{self, Half},
};
use crate::kernels::cuda::{
    CudaContext, DeviceBuffer, DeviceRange, DeviceStream, PinnedBuf,
    prefill::gemm_q::M_MAX,
    resident::{
        dense_gemv::DenseDtype,
        depth_attention::{MAX_BLOCKS, MAX_STATES},
        embed::EMBED_MAX_TOKENS,
        relative_prep::PrepShape,
    },
};

const WORD: usize = size_of::<f32>();
const CONV_PAST: usize = PrepShape::TAPS - 1;
/// Constant rows per visit: three attention queries (0..3) and norms (3..6), plus the MLP query (6)
/// and norm (7). Banked visits add the three attention control queries (8..11) and the MLP control
/// query (11).
const CONSTANTS: usize = 12;

/// Rows of the next projection launch, from `left` rows and a stage of `capacity`. The tensor-core
/// GEMM takes all it can hold. The exact kernels take a whole prompt tile or the remaining rows.
/// Each row's outputs do not depend on the count.
fn projection_rows(left: usize, capacity: usize, tensor_core: bool) -> usize {
    let rows = left.min(capacity);
    if tensor_core {
        return rows.min(M_MAX);
    }
    PROMPT_TILES
        .into_iter()
        .find(|&tile| rows >= tile)
        .unwrap_or(rows)
}

impl CpuForward {
    fn fill_visit_constants(
        &self,
        words: &mut [f32],
        physical: usize,
        layer: &str,
        local: bool,
        banked: bool,
    ) -> Result<(), EngError> {
        let width = self.hidden();
        let roles = if local { 1 } else { 3 };
        let mut put = |index: usize, values: &[f32]| {
            words[index * width..][..width].copy_from_slice(values);
        };
        if let Some(query) = physical.checked_sub(1) {
            for role in 0..roles {
                let name = format!("model.llm.attn_res.attn_queries.{query}");
                put(role, &self.weights.row(&name, role, width)?);
            }
        }
        for role in 0..roles {
            put(
                3 + role,
                &self
                    .weights
                    .vec(&attention_norm_name(layer, local, role), width)?,
            );
        }
        put(
            6,
            &self
                .weights
                .vec(&format!("model.llm.attn_res.mlp_queries.{physical}"), width)?,
        );
        put(
            7,
            &self
                .weights
                .vec(&format!("{layer}.mlp_norm.weight"), width)?,
        );
        if banked {
            let roles = [Role::Query, Role::Key, Role::Value, Role::Mlp];
            for (index, role) in (8..).zip(roles) {
                put(index, &self.control_query(physical, role)?);
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct LayerAttnConst {
    scales_off: usize,
    scales_bytes: usize,
    kv_weights_off: usize,
    kv_weights_bytes: usize,
    attn_sconv_off: usize,
    mlp_sconv_off: usize,
}

/// Pre-resolved constant slab uploaded once per pooled [`UnifiedPrefill`]. It holds
/// `[layers * 12 * width]` visit constants, `[width]` `embed_norm.weight`,
/// and `[layers * 3 * experts]` MoE `[router_bias, gate_scales, down_scales]`. For active
/// `PrefillDeviceConv`, it also holds per-layer `[q_scale | rel_scale]`, `[k_sconv | v_sconv]`,
/// `attn_sconv.weight`, and `mlp_sconv.weight`.
struct UnifiedConstants {
    buf: DeviceBuffer,
    host_bias: Vec<Vec<f32>>,
    attn: Option<Vec<LayerAttnConst>>,
    layers: usize,
    width: usize,
    experts: usize,
}

impl UnifiedConstants {
    fn upload(
        forward: &CpuForward,
        weights: &GgufTextWeights,
        context: &CudaContext,
        include_attn: bool,
    ) -> Result<Self, EngError> {
        let width = forward.hidden();
        let layers = forward.spec.stored_layers();
        let experts = forward.spec.n_routed_experts as usize;
        let visit_words = layers * CONSTANTS * width;
        let embed_norm_off = visit_words;
        let moe_off = embed_norm_off + 3 * width;
        let base_words = moe_off + layers * 3 * experts;
        let mut words = vec![0.0f32; base_words];
        let mut host_bias = Vec::with_capacity(layers);
        let core = &forward.spec.core;
        for physical in 0..layers {
            let layer = format!("model.llm.layers.{physical}");
            let prefix = format!("{layer}.mlp");
            let local = forward
                .spec
                .local_layer_ids
                .binary_search(&physical)
                .is_ok();
            let banked =
                core.num_passes > 1 && (core.core_start..core.core_end).contains(&physical);
            forward.fill_visit_constants(
                &mut words[physical * CONSTANTS * width..][..CONSTANTS * width],
                physical,
                &layer,
                local,
                banked,
            )?;
            let bias = forward
                .weights
                .vec(&format!("{prefix}.gate.bias"), experts)?;
            let [gate_scales, down_scales] = weights.layer_expert_scales(&prefix, experts)?;
            let dst = &mut words[moe_off + physical * 3 * experts..][..3 * experts];
            dst[..experts].copy_from_slice(&bias);
            dst[experts..2 * experts].copy_from_slice(&gate_scales);
            dst[2 * experts..].copy_from_slice(&down_scales);
            host_bias.push(bias.into_owned());
        }
        for (i, name) in [
            "model.llm.embed_norm.weight",
            "model.llm.attn_res.output_query",
            "model.llm.norm.weight",
        ]
        .into_iter()
        .enumerate()
        {
            let v = forward.weights.vec(name, width)?;
            words[embed_norm_off + i * width..][..width].copy_from_slice(&v);
        }
        let attn = if include_attn {
            let taps = PrepShape::TAPS;
            let mut entries = Vec::with_capacity(layers);
            for physical in 0..layers {
                let layer = format!("model.llm.layers.{physical}");
                let attn_prefix = format!("{layer}.attn");
                let local = forward
                    .spec
                    .local_layer_ids
                    .binary_search(&physical)
                    .is_ok();
                let kind = if local {
                    Attention::Local
                } else {
                    Attention::Global
                };
                let (q_heads, kv_heads, head_dim) = forward.attention_head_dims(kind);
                let q_ch = q_heads * head_dim;
                let rel_w = q_heads * forward.math.d_rel;
                let kv_ch = kv_heads * head_dim;

                let scales_off = words.len() * WORD;
                let q_scale = forward
                    .weights
                    .vec(&format!("{attn_prefix}.q_l2_clip.scale"), q_ch)?;
                let rel_scale = forward
                    .weights
                    .vec(&format!("{attn_prefix}.rel_l2_clip.scale"), rel_w)?;
                words.extend_from_slice(&q_scale);
                words.extend_from_slice(&rel_scale);
                let scales_bytes = (q_ch + rel_w) * WORD;

                let kv_weights_off = words.len() * WORD;
                let kv_suffix = if local { "weight" } else { "static_w" };
                let k_w = forward
                    .weights
                    .vec(&format!("{attn_prefix}.k_sconv.{kv_suffix}"), taps * kv_ch)?;
                let v_w = forward
                    .weights
                    .vec(&format!("{attn_prefix}.v_sconv.{kv_suffix}"), taps * kv_ch)?;
                words.extend_from_slice(&k_w);
                words.extend_from_slice(&v_w);
                let kv_weights_bytes = 2 * taps * kv_ch * WORD;

                let attn_sconv_off = words.len() * WORD;
                let attn_w = forward
                    .weights
                    .vec(&format!("{layer}.attn_sconv.weight"), taps * width)?;
                words.extend_from_slice(&attn_w);

                let mlp_sconv_off = words.len() * WORD;
                let mlp_w = forward
                    .weights
                    .vec(&format!("{layer}.mlp_sconv.weight"), taps * width)?;
                words.extend_from_slice(&mlp_w);

                entries.push(LayerAttnConst {
                    scales_off,
                    scales_bytes,
                    kv_weights_off,
                    kv_weights_bytes,
                    attn_sconv_off,
                    mlp_sconv_off,
                });
            }
            Some(entries)
        } else {
            None
        };
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
        Ok(Self {
            buf: context.upload(&bytes)?,
            host_bias,
            attn,
            layers,
            width,
            experts,
        })
    }

    fn visit_row(&self, physical: usize, index: usize) -> Result<DeviceRange<'_>, EngError> {
        let off = (physical * CONSTANTS + index) * self.width * WORD;
        self.buf.range(off, self.width * WORD)
    }

    fn tail_vec(&self, idx: usize) -> Result<DeviceRange<'_>, EngError> {
        let off = (self.layers * CONSTANTS + idx) * self.width * WORD;
        self.buf.range(off, self.width * WORD)
    }

    fn moe_params(&self, physical: usize) -> Result<DeviceRange<'_>, EngError> {
        let off = ((self.layers * CONSTANTS + 3) * self.width + physical * 3 * self.experts) * WORD;
        self.buf.range(off, 3 * self.experts * WORD)
    }

    fn attn_entry(&self, physical: usize) -> Result<LayerAttnConst, EngError> {
        self.attn
            .as_ref()
            .and_then(|v| v.get(physical))
            .copied()
            .ok_or_else(|| bad("unified constants missing pre-resolved attention weights"))
    }

    fn query_scales(&self, physical: usize) -> Result<DeviceRange<'_>, EngError> {
        let e = self.attn_entry(physical)?;
        self.buf.range(e.scales_off, e.scales_bytes)
    }

    fn kv_weights(&self, physical: usize) -> Result<DeviceRange<'_>, EngError> {
        let e = self.attn_entry(physical)?;
        self.buf.range(e.kv_weights_off, e.kv_weights_bytes)
    }

    fn attn_sconv(&self, physical: usize) -> Result<DeviceRange<'_>, EngError> {
        let e = self.attn_entry(physical)?;
        self.buf
            .range(e.attn_sconv_off, PrepShape::TAPS * self.width * WORD)
    }

    fn mlp_sconv(&self, physical: usize) -> Result<DeviceRange<'_>, EngError> {
        let e = self.attn_entry(physical)?;
        self.buf
            .range(e.mlp_sconv_off, PrepShape::TAPS * self.width * WORD)
    }
}

#[derive(Clone, Copy)]
struct ConvSlotLayout {
    kv_off: usize,
    kv_bytes: usize,
    attn_off: usize,
    mlp_off: usize,
}

/// Device-resident convolution history slab (~3.66 MiB) + sticky attention/conv status +
/// chunk-level banked controller health + one coalesced pinned H2D/D2H transfer buffer.
///
/// The slab holds the chunk's working copy of all visits' four short-convolution histories
/// (`k`, `v`, `attn`, `mlp`, each 3 rows right-aligned oldest-first). Host `VisitState` is
/// untouched until chunk-end status and finiteness validation passes, giving atomic chunk-commit.
struct DeviceConvWorkspace {
    slab: DeviceBuffer,
    slots: Vec<ConvSlotLayout>,
    shift_scratch: DeviceBuffer,
    attn_status: DeviceBuffer,
    chunk_health: Option<DeviceBuffer>,
    banked_index: Vec<Option<usize>>,
    banked_visits: usize,
    width: usize,
    transfer: RefCell<PinnedBuf>,
}

impl DeviceConvWorkspace {
    fn allocate(
        forward: &CpuForward,
        context: &CudaContext,
        layout: &[recipe::Visit],
        rows: usize,
    ) -> Result<Self, EngError> {
        let width = forward.hidden();
        let width_bytes = width * WORD;
        let visits = forward.visits.len();
        let mut slots = Vec::with_capacity(visits);
        let mut off = 0usize;
        let mut max_kv_bytes = 0usize;
        for visit in &forward.visits {
            let (_, kv_heads, head_dim) = forward.attention_head_dims(visit.attention);
            let kv_bytes = kv_heads * head_dim * WORD;
            max_kv_bytes = max_kv_bytes.max(kv_bytes);
            let kv_off = off;
            off += 2 * CONV_PAST * kv_bytes;
            let attn_off = off;
            off += CONV_PAST * width_bytes;
            let mlp_off = off;
            off += CONV_PAST * width_bytes;
            slots.push(ConvSlotLayout {
                kv_off,
                kv_bytes,
                attn_off,
                mlp_off,
            });
        }
        let slab_bytes = off.max(WORD);
        let mut banked_index = vec![None; visits];
        let mut banked_visits = 0usize;
        for (i, v) in layout.iter().enumerate() {
            if v.3.is_some() {
                banked_index[i] = Some(banked_visits);
                banked_visits += 1;
            }
        }
        let ctrl_health_bytes = banked_visits * 12 * rows * WORD;
        let slab = context.allocate(slab_bytes)?;
        let shift_scratch = context.allocate((2 * (CONV_PAST - 1) * max_kv_bytes).max(WORD))?;
        let attn_status = context.allocate(rows * WORD)?;
        let chunk_health = (ctrl_health_bytes > 0)
            .then(|| context.allocate(ctrl_health_bytes))
            .transpose()?;
        let readback_bytes = WORD + visits * WORD + rows * WORD + ctrl_health_bytes + slab_bytes;
        let transfer = RefCell::new(context.pinned_buf(readback_bytes)?);
        Ok(Self {
            slab,
            slots,
            shift_scratch,
            attn_status,
            chunk_health,
            banked_index,
            banked_visits,
            width,
            transfer,
        })
    }

    fn kv(&self, slot: usize) -> Result<DeviceRange<'_>, EngError> {
        let s = self.slots[slot];
        self.slab.range(s.kv_off, 2 * CONV_PAST * s.kv_bytes)
    }

    fn attn(&self, slot: usize) -> Result<DeviceRange<'_>, EngError> {
        let s = self.slots[slot];
        self.slab.range(s.attn_off, CONV_PAST * self.width * WORD)
    }

    fn mlp(&self, slot: usize) -> Result<DeviceRange<'_>, EngError> {
        let s = self.slots[slot];
        self.slab.range(s.mlp_off, CONV_PAST * self.width * WORD)
    }

    fn pack_host_histories(
        &self,
        states: &[VisitState],
        dst: &mut [u8],
    ) -> Result<[Vec<usize>; 3], EngError> {
        let visits = self.slots.len();
        if states.len() != visits || dst.len() != self.slab.bytes() {
            return Err(bad("device conv slab state count or extent mismatch"));
        }
        dst.fill(0);
        let width_bytes = self.width * WORD;
        let mut kv_lens = Vec::with_capacity(visits);
        let mut attn_lens = Vec::with_capacity(visits);
        let mut mlp_lens = Vec::with_capacity(visits);
        let write_plane = |buf: &mut [u8],
                           plane: &VecDeque<Vec<f32>>,
                           row_bytes: usize|
         -> Result<(), EngError> {
            let len = plane.len();
            if len > CONV_PAST || plane.iter().any(|r| r.len() * WORD != row_bytes) {
                return Err(bad("invalid host convolution history geometry"));
            }
            let start = (CONV_PAST - len) * row_bytes;
            for (i, row) in plane.iter().rev().enumerate() {
                let dst_row = &mut buf[start + i * row_bytes..][..row_bytes];
                for (out, &val) in dst_row.as_chunks_mut::<WORD>().0.iter_mut().zip(row) {
                    *out = val.to_ne_bytes();
                }
            }
            Ok(())
        };
        for (slot, (state, layout)) in states.iter().zip(&self.slots).enumerate() {
            let [k, v, attn, mlp] = state.conv_histories_raw();
            if k.len() != v.len() {
                return Err(bad(format!(
                    "mismatched K/V convolution history length on slot {slot}"
                )));
            }
            write_plane(
                &mut dst[layout.kv_off..][..CONV_PAST * layout.kv_bytes],
                k,
                layout.kv_bytes,
            )?;
            write_plane(
                &mut dst[layout.kv_off + CONV_PAST * layout.kv_bytes..]
                    [..CONV_PAST * layout.kv_bytes],
                v,
                layout.kv_bytes,
            )?;
            write_plane(
                &mut dst[layout.attn_off..][..CONV_PAST * width_bytes],
                attn,
                width_bytes,
            )?;
            write_plane(
                &mut dst[layout.mlp_off..][..CONV_PAST * width_bytes],
                mlp,
                width_bytes,
            )?;
            kv_lens.push(k.len());
            attn_lens.push(attn.len());
            mlp_lens.push(mlp.len());
        }
        Ok([kv_lens, attn_lens, mlp_lens])
    }

    fn unpack_host_histories(
        &self,
        src: &[u8],
        [kv_lens, attn_lens, mlp_lens]: [&[usize]; 3],
    ) -> Result<Vec<[VecDeque<Vec<f32>>; 4]>, EngError> {
        let visits = self.slots.len();
        if src.len() != self.slab.bytes()
            || kv_lens.len() != visits
            || attn_lens.len() != visits
            || mlp_lens.len() != visits
        {
            return Err(bad("device conv slab readback extent mismatch"));
        }
        let width_bytes = self.width * WORD;
        let read_plane =
            |buf: &[u8], len: usize, row_bytes: usize| -> Result<VecDeque<Vec<f32>>, EngError> {
                if len > CONV_PAST {
                    return Err(bad("invalid device convolution history count"));
                }
                let start = (CONV_PAST - len) * row_bytes;
                let mut rows = VecDeque::with_capacity(len);
                // Stored right-aligned oldest-first; push_front yields newest-first VecDeque.
                for i in 0..len {
                    let slice = &buf[start + i * row_bytes..][..row_bytes];
                    let row: Vec<f32> = slice
                        .as_chunks::<WORD>()
                        .0
                        .iter()
                        .map(|w| f32::from_ne_bytes(*w))
                        .collect();
                    if !row.iter().all(|x| x.is_finite()) {
                        return Err(bad("non-finite CUDA prefill convolution history"));
                    }
                    rows.push_front(row);
                }
                Ok(rows)
            };
        let mut out = Vec::with_capacity(visits);
        for (slot, layout) in self.slots.iter().enumerate() {
            let k = read_plane(
                &src[layout.kv_off..][..CONV_PAST * layout.kv_bytes],
                kv_lens[slot],
                layout.kv_bytes,
            )?;
            let v = read_plane(
                &src[layout.kv_off + CONV_PAST * layout.kv_bytes..][..CONV_PAST * layout.kv_bytes],
                kv_lens[slot],
                layout.kv_bytes,
            )?;
            let attn = read_plane(
                &src[layout.attn_off..][..CONV_PAST * width_bytes],
                attn_lens[slot],
                width_bytes,
            )?;
            let mlp = read_plane(
                &src[layout.mlp_off..][..CONV_PAST * width_bytes],
                mlp_lens[slot],
                width_bytes,
            )?;
            out.push([k, v, attn, mlp]);
        }
        Ok(out)
    }
}

/// Banked attention-controller pairs and (for U3a non-deferred mode) per-visit gate health receipt.
struct UnifiedControls {
    pairs: DeviceBuffer,
    per_visit_health: Option<(DeviceBuffer, RefCell<PinnedBuf>)>,
}

/// Pooled single-stream Inkling CUDA prefill workspace driven by [`Walk`].
pub(super) struct UnifiedPrefill {
    layers: Vec<Layer>,
    blocks: Vec<usize>,
    planes: Vec<usize>,
    layout: Vec<recipe::Visit>,
    core: Core,
    state: State,
    empty_weights: CudaWeights,
    depth: DeviceBuffer,
    bank: Option<DeviceBuffer>,
    prelude: Option<DeviceBuffer>,
    health: DeviceBuffer,
    dummy_input: DeviceBuffer,
    inputs: DeviceBuffer,
    mlp: DeviceBuffer,
    controls: Option<UnifiedControls>,
    constants: UnifiedConstants,
    expert_status: DeviceBuffer,
    device_conv: Option<DeviceConvWorkspace>,
    tail: Tail,
    cap_rows: usize,
    capacity: usize,
    width: usize,
    visits: usize,
}

impl UnifiedPrefill {
    fn can_fit(
        &self,
        rows: usize,
        width: usize,
        capacity: usize,
        visits: usize,
        device_conv: bool,
    ) -> bool {
        self.cap_rows >= rows
            && self.width == width
            && self.capacity == capacity
            && self.visits == visits
            && self.device_conv.is_some() == device_conv
            && self.tail.chunk_capacity() >= rows
    }

    fn allocate(
        forward: &CpuForward,
        weights: &GgufTextWeights,
        context: &CudaContext,
        rows: usize,
        capacity: usize,
        device_conv_enabled: bool,
    ) -> Result<Option<Self>, EngError> {
        let width = forward.hidden();
        let vocab = forward.spec.vocab_size as usize;
        if weights.resident_embedding_bytes(width, vocab)?.is_none() {
            return Ok(None);
        }
        let had_embed = forward.has_shared_embedding();
        let embed = match forward.shared_embedding(context) {
            Ok(Some(embed)) => embed,
            Ok(None) | Err(EngError::MemoryPlan(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        let opened = (|| -> Result<Self, EngError> {
            let layers = recipe::layers(&forward.spec);
            if layers.len() != forward.visits.len() {
                return Err(bad("the Inkling recipe and visits differ in length"));
            }
            let layout = recipe::token_layout(&layers);
            let has_repeat = layers.iter().any(|l| {
                matches!(
                    l.site,
                    Site::DepthAttention {
                        repeat: Repeat::Mark,
                        ..
                    }
                )
            });
            let has_banked = layout.iter().any(|v| v.3.is_some());
            let plane_count = 1 + usize::from(has_banked);
            let blocks = step_depth::blocks(&layers);
            let planes = step_depth::planes(&layers, plane_count);
            let visits = layers.len();
            let device = OnDevice(context);
            let stride_bytes = (1 + capacity) * width * WORD;
            let state_bytes = rows * stride_bytes;
            // Allocate every device buffer before launching any async work so an OOM declines
            // cleanly with zero stream side effects.
            let core = Core::new_depth_only(&device, rows, width)?;
            let state = State::from_layout(&device, &StepStateLayout::builder(0).finalize()?)?;
            let empty_weights = CudaWeights::from_weights(Vec::new())?;
            let depth = context.allocate(state_bytes)?;
            let bank = has_banked
                .then(|| context.allocate(state_bytes))
                .transpose()?;
            let prelude = has_repeat
                .then(|| context.allocate(state_bytes))
                .transpose()?;
            let health = context.allocate(WORD)?;
            let dummy_input = context.allocate(WORD)?;
            let inputs = context.allocate(rows * 3 * width * WORD)?;
            let mlp = context.allocate(rows * width * WORD)?;
            let controls = if has_banked {
                let need_pairs = 3 * rows * 2 * width * WORD;
                let per_visit_health = if device_conv_enabled {
                    None
                } else {
                    let need_health = 3 * rows * 2 * WORD;
                    Some((
                        context.allocate(need_health)?,
                        RefCell::new(context.pinned_buf(need_health)?),
                    ))
                };
                Some(UnifiedControls {
                    pairs: context.allocate(need_pairs)?,
                    per_visit_health,
                })
            } else {
                None
            };
            let constants =
                UnifiedConstants::upload(forward, weights, context, device_conv_enabled)?;
            let expert_status = context.allocate(visits.max(1) * WORD)?;
            let device_conv = device_conv_enabled
                .then(|| DeviceConvWorkspace::allocate(forward, context, &layout, rows))
                .transpose()?;
            let tail = Tail::from_shared_chunks(context, embed, vocab, rows)?;
            if (context.memory_info()?.free as u64) < DEVICE_HEADROOM {
                return Err(EngError::MemoryPlan(
                    "unified prefill workspace leaves insufficient GPU headroom".into(),
                ));
            }
            Ok(Self {
                layers,
                blocks,
                planes,
                layout,
                core,
                state,
                empty_weights,
                depth,
                bank,
                prelude,
                health,
                dummy_input,
                inputs,
                mlp,
                controls,
                constants,
                expert_status,
                device_conv,
                tail,
                cap_rows: rows,
                capacity,
                width,
                visits,
            })
        })();
        match opened {
            Ok(ws) => Ok(Some(ws)),
            Err(EngError::MemoryPlan(_)) => {
                if !had_embed {
                    forward.release_unshared_embedding();
                }
                Ok(None)
            }
            Err(error) => {
                if !had_embed {
                    forward.release_unshared_embedding();
                }
                Err(error)
            }
        }
    }

    fn depth_site_view(&self) -> Depth<'_> {
        Depth {
            width: self.width,
            capacity: self.capacity,
            eps: MIX_EPS,
            states: &self.depth,
            bank: self.bank.as_ref(),
            mark: self.prelude.as_ref(),
            health: &self.health,
        }
    }
}

/// Optional test-only observer passed to the unified walk to capture chunk-end depth states
/// or inject a cancellation fault at `(visit, half, stage)`.
#[cfg(test)]
pub(super) struct WalkObserver {
    pub(super) end_streams: Option<Vec<super::super::Stream>>,
    pub(super) fail_at: Option<(usize, Half, Stage)>,
}

struct PendingVisit {
    attn_conv: Option<PrefillConv>,
    mlp_conv: Option<PrefillConv>,
    banked_attn_health: bool,
    banked_mlp_health: bool,
}

impl PendingVisit {
    fn empty() -> Self {
        Self {
            attn_conv: None,
            mlp_conv: None,
            banked_attn_health: false,
            banked_mlp_health: false,
        }
    }
}

/// Drains the unified stream on early error unwind before stack-local [`PrefillConv`] buffers drop.
/// Disarmed after ownership moves into `PendingVisit`.
struct StreamDrain<'a> {
    stream: &'a DeviceStream,
    armed: bool,
}

impl<'a> StreamDrain<'a> {
    fn new(stream: &'a DeviceStream) -> Self {
        Self {
            stream,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StreamDrain<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.stream.synchronize();
        }
    }
}

/// Single-stream [`Model`] implementation for Inkling multi-row prefill over [`Walk`].
struct PrefillStep<'a> {
    f: &'a CpuForward,
    weights: &'a GgufTextWeights,
    ctx: &'a CudaContext,
    attention: &'a ResidentAttention,
    ws: &'a UnifiedPrefill,
    tokens: &'a [u32],
    states: RefCell<&'a mut [VisitState]>,
    resident_mlp: RefCell<&'a mut resident_mlp::Workspace>,
    pending: RefCell<PendingVisit>,
    /// Working per-slot history lengths `[kv, attn, mlp]` for U3b `device_conv` mode.
    hist_lens: RefCell<[Vec<usize>; 3]>,
    #[cfg(test)]
    observer: Option<RefCell<&'a mut WalkObserver>>,
}

impl PrefillStep<'_> {
    fn stream(&self) -> &DeviceStream {
        self.attention.stream()
    }

    /// Drains the unified stream, clears every pending pinned transfer, drops any in-flight
    /// [`PrefillConv`] buffers, and invalidates device attention cursors on error.
    fn drain_on_error(&self) {
        let stream = self.stream();
        let _ = stream.synchronize();
        if let Some(controls) = &self.ws.controls
            && let Some((_, pinned)) = &controls.per_visit_health
        {
            let _ = pinned.borrow_mut().complete(stream);
        }
        if let Some(dc) = &self.ws.device_conv {
            let _ = dc.transfer.borrow_mut().complete(stream);
        }
        self.resident_mlp.borrow_mut().complete_on(stream);
        // Drop any held PrefillConv buffers only after the stream is idle.
        let mut pending = self.pending.borrow_mut();
        pending.attn_conv = None;
        pending.mlp_conv = None;
        pending.banked_attn_health = false;
        pending.banked_mlp_health = false;
        self.attention.invalidate();
    }

    fn verify_banked_attn_health(&self, rows: usize) -> Result<(), EngError> {
        let Some(controls) = &self.ws.controls else {
            return Err(bad(
                "unified walk missing attention controller health buffer",
            ));
        };
        let Some((_, pinned)) = &controls.per_visit_health else {
            return Err(bad(
                "unified walk missing per-visit attention controller health",
            ));
        };
        let mut pinned = pinned.borrow_mut();
        pinned.complete(self.stream())?;
        let mut words = vec![0.0f32; 3 * rows * 2];
        pinned.read_f32(0, &mut words)?;
        if words.iter().any(|&w| w != 0.0) {
            return Err(bad("non-finite Inkling device controller gate"));
        }
        Ok(())
    }

    fn finish_and_commit_chunk(&self, n: usize) -> Result<(), EngError> {
        let Some(dc) = &self.ws.device_conv else {
            return self.check_chunk_statuses();
        };
        let stream = self.stream();
        let visits = self.ws.visits;
        let depth_off = 0usize;
        let expert_off = WORD;
        let attn_off = expert_off + visits * WORD;
        let ctrl_off = attn_off + n * WORD;
        let ctrl_bytes = if dc.chunk_health.is_some() {
            dc.banked_visits * 12 * n * WORD
        } else {
            0
        };
        let slab_off = ctrl_off + ctrl_bytes;
        let slab_bytes = dc.slab.bytes();
        let mut transfer = dc.transfer.borrow_mut();
        let queued = (|| -> Result<(), EngError> {
            self.ctx.copy_to_pinned(
                stream,
                self.ws.health.range(0, WORD)?,
                &mut transfer,
                depth_off,
            )?;
            self.ctx.copy_to_pinned(
                stream,
                self.ws.expert_status.range(0, visits * WORD)?,
                &mut transfer,
                expert_off,
            )?;
            self.ctx.copy_to_pinned(
                stream,
                dc.attn_status.range(0, n * WORD)?,
                &mut transfer,
                attn_off,
            )?;
            if let Some(chunk_health) = &dc.chunk_health {
                self.ctx.copy_to_pinned(
                    stream,
                    chunk_health.range(0, ctrl_bytes)?,
                    &mut transfer,
                    ctrl_off,
                )?;
            }
            self.ctx.copy_to_pinned(
                stream,
                dc.slab.range(0, slab_bytes)?,
                &mut transfer,
                slab_off,
            )?;
            Ok(())
        })();
        // Exactly ONE stream synchronization for the entire chunk.
        transfer.synchronize_after_enqueue(stream, queued)?;

        let mut depth_word = [0u8; WORD];
        transfer.read(depth_off, &mut depth_word)?;
        if f32::from_ne_bytes(depth_word).to_bits() != 0 {
            return Err(bad("non-finite Inkling unified walk depth stream"));
        }
        let mut expert_bytes = vec![0u8; visits * WORD];
        transfer.read(expert_off, &mut expert_bytes)?;
        for (visit, chunk) in expert_bytes.as_chunks::<WORD>().0.iter().enumerate() {
            if u32::from_ne_bytes(*chunk) != 0 {
                return Err(bad(format!(
                    "CUDA device-only expert prefill met a nonfinite value or invalid route on visit {visit}"
                )));
            }
        }
        let mut attn_bytes = vec![0u8; n * WORD];
        transfer.read(attn_off, &mut attn_bytes)?;
        if attn_bytes
            .as_chunks::<WORD>()
            .0
            .iter()
            .any(|chunk| u32::from_ne_bytes(*chunk) != 0)
        {
            return Err(bad(
                "invalid CUDA relative attention or convolution batch state",
            ));
        }
        if ctrl_bytes > 0 {
            let mut ctrl_words = vec![0.0f32; ctrl_bytes / WORD];
            transfer.read_f32(ctrl_off, &mut ctrl_words)?;
            if ctrl_words.iter().any(|&w| w != 0.0) {
                return Err(bad("non-finite Inkling device controller gate or norm"));
            }
        }
        let mut slab_raw = vec![0u8; slab_bytes];
        transfer.read(slab_off, &mut slab_raw)?;
        drop(transfer);

        let lens = self.hist_lens.borrow();
        let committed = dc.unpack_host_histories(&slab_raw, [&lens[0], &lens[1], &lens[2]])?;
        drop(lens);
        // Atomic chunk-commit: host VisitState is mutated only after every status and tail check passed.
        let mut states = self.states.borrow_mut();
        for (slot, histories) in committed.into_iter().enumerate() {
            states[slot].set_conv_histories(histories);
            states[slot].advance_ring(n);
        }
        Ok(())
    }

    fn check_chunk_statuses(&self) -> Result<(), EngError> {
        let stream = self.stream();
        let mut health_word = [0u8; WORD];
        self.ws.health.read_at(stream, 0, &mut health_word)?;
        if f32::from_ne_bytes(health_word).to_bits() != 0 {
            return Err(bad("non-finite Inkling unified walk depth stream"));
        }
        let mut status_bytes = vec![0u8; self.ws.visits * WORD];
        self.ws
            .expert_status
            .read_at(stream, 0, &mut status_bytes)?;
        for (visit, chunk) in status_bytes.as_chunks::<WORD>().0.iter().enumerate() {
            if u32::from_ne_bytes(*chunk) != 0 {
                return Err(bad(format!(
                    "CUDA device-only expert prefill met a nonfinite value or invalid route on visit {visit}"
                )));
            }
        }
        Ok(())
    }
}

impl Model for PrefillStep<'_> {
    fn family(&self) -> &'static str {
        "inkling2"
    }

    fn layers(&self) -> &[Layer] {
        &self.ws.layers
    }

    fn io(&self, exact: bool) -> StepIo<'_> {
        StepIo {
            family: "inkling2",
            ctx: self.ctx,
            stream: self.stream(),
            weights: &self.ws.empty_weights,
            derived: None,
            product_q8: &self.ws.core.read_q8,
            fixup: &self.ws.core.fixup,
            exact,
        }
    }

    fn core(&self) -> &Core {
        &self.ws.core
    }

    fn state(&self) -> &State {
        &self.ws.state
    }

    fn hidden(&self) -> usize {
        self.ws.width
    }

    fn eps(&self) -> f32 {
        self.f.math.rms_norm_eps
    }

    fn depth_site(&self) -> Result<DepthSite<'_>, EngError> {
        Ok(DepthSite {
            depth: self.ws.depth_site_view(),
            blocks: &self.ws.blocks,
            planes: &self.ws.planes,
            input: &self.ws.dummy_input,
        })
    }

    fn depth_custom_read(&self, _visit: usize, _half: Half, _n: usize) -> bool {
        true
    }

    fn begin(&self, n: usize) -> Result<(), EngError> {
        let stream = self.stream();
        let width = self.ws.width;
        let stride = (1 + self.ws.capacity) * width * WORD;
        self.ws.depth.zero_at(stream, 0, n * stride)?;
        self.ws.health.zero_at(stream, 0, WORD)?;
        self.ws
            .expert_status
            .zero_at(stream, 0, self.ws.visits * WORD)?;
        if let Some(dc) = &self.ws.device_conv {
            dc.attn_status.zero_at(stream, 0, n * WORD)?;
            if let Some(chunk_health) = &dc.chunk_health {
                chunk_health.zero_at(stream, 0, dc.banked_visits * 12 * n * WORD)?;
            }
            let states = self.states.borrow();
            let mut transfer = dc.transfer.borrow_mut();
            let mut lens = None;
            transfer.fill(dc.slab.bytes(), |dst| {
                lens = Some(dc.pack_host_histories(&states, dst)?);
                Ok(())
            })?;
            *self.hist_lens.borrow_mut() =
                lens.ok_or_else(|| bad("failed to pack device conv histories"))?;
            self.ctx.copy_from_pinned(
                stream,
                &mut transfer,
                0,
                dc.slab.range(0, dc.slab.bytes())?,
            )?;
        }
        let raw_rows = self.ws.mlp.range(0, n * width * WORD)?;
        self.ws
            .tail
            .gather_chunk_rows(self.ctx, stream, self.tokens, width, raw_rows)?;
        let embed_norm = self.ws.constants.tail_vec(0)?;
        self.ws.depth_site_view().seed_rows(
            self.ctx,
            stream,
            raw_rows,
            Some((embed_norm, self.f.math.rms_norm_eps)),
            0,
            n,
        )
    }

    fn relative(&self, visit: usize, slot: usize, n: usize, _p0: usize) -> Result<(), EngError> {
        let v = self.f.visits[visit];
        let physical = v.weight_layer;
        let layer = format!("model.llm.layers.{physical}");
        let width = self.ws.width;
        let plane = self.ws.planes[visit];
        let blocks = self.ws.blocks[visit];
        let bank = self.ws.layout[visit].3;
        let local = v.attention == Attention::Local;
        let eps = self.f.math.rms_norm_eps;
        let stream = self.stream();
        let depth = self.ws.depth_site_view();
        if let Some(dc) = &self.ws.device_conv {
            let bridge = self
                .f
                .prefill_bridge_device(&layer, v)?
                .ok_or_else(|| bad("unified walk lost deferred prefill attention bridge"))?;
            let initial_attn = self.hist_lens.borrow()[1][slot];
            let mut attn_conv = self
                .attention
                .admit_prefill_conv_device(self.ctx, [n, width], initial_attn, dc.attn(slot)?)?
                .ok_or_else(|| {
                    EngError::MemoryPlan("unified walk attention conv out of memory".into())
                })?;
            let mut conv_guard = StreamDrain::new(stream);
            let keep = bridge.keep();
            let query_scales = self.ws.constants.query_scales(physical)?;
            let kv_weights = self.ws.constants.kv_weights(physical)?;
            let conv_weights = self.ws.constants.attn_sconv(physical)?;
            let kv_history = dc.kv(slot)?;
            let shift_scratch = dc.shift_scratch.range(0, dc.shift_scratch.bytes())?;
            let sticky_status = dc.attn_status.range(0, n * WORD)?;
            let states = self.states.borrow();
            let mut kv_hist_len = self.hist_lens.borrow()[0][slot];
            if let Some((bank_blocks, first_block)) = bank {
                let controls = self
                    .ws
                    .controls
                    .as_ref()
                    .ok_or_else(|| bad("unified walk missing banked controller scratch"))?;
                let b = dc.banked_index[visit]
                    .ok_or_else(|| bad("unified walk missing banked visit index"))?;
                let chunk_health = dc
                    .chunk_health
                    .as_ref()
                    .ok_or_else(|| bad("unified walk missing chunk controller health slab"))?;
                let control_span = self.f.phase_span(Work::Controller);
                let prepare_span = self.f.phase_span(Work::AttentionControlPrepare);
                let pair_words = 2 * width;
                let plane_words = n * pair_words;
                let mixed = |role: usize, side: usize| {
                    let at = (role * plane_words + side * width) * WORD;
                    controls
                        .pairs
                        .range(at, ((n - 1) * pair_words + width) * WORD)
                };
                for role in 0..3 {
                    let source = if local { 0 } else { role };
                    depth.mix(
                        self.ctx,
                        stream,
                        Mix {
                            query: (physical > 0)
                                .then(|| self.ws.constants.visit_row(physical, source))
                                .transpose()?,
                            norm: None,
                            first_block: 0,
                            out: mixed(role, 0)?,
                            stride: pair_words,
                        },
                        (plane, blocks),
                        n,
                    )?;
                    depth.mix(
                        self.ctx,
                        stream,
                        Mix {
                            query: Some(self.ws.constants.visit_row(physical, 8 + role)?),
                            norm: None,
                            first_block,
                            out: mixed(role, 1)?,
                            stride: pair_words,
                        },
                        (plane ^ 1, bank_blocks),
                        n,
                    )?;
                }
                drop(prepare_span);
                let gamma = |role: usize| {
                    self.ws
                        .constants
                        .visit_row(physical, 3 + if local { 0 } else { role })
                };
                let base_words = b * 12 * n;
                let gate_health = chunk_health.range(base_words * WORD, 6 * n * WORD)?;
                let norm_health = chunk_health.range((base_words + 6 * n) * WORD, 3 * n * WORD)?;
                let control = ControlledRows {
                    pairs: controls.pairs.range(0, 3 * plane_words * WORD)?,
                    gammas: [gamma(0)?, gamma(1)?, gamma(2)?],
                    health: gate_health,
                    rows: n,
                    hidden: width,
                    gate_eps: MIX_EPS,
                };
                let names = ATTENTION_ROLES.map(|(role, _)| control_names(&layer, role));
                let shape = [self.f.spec.core.gate_rank as usize, width];
                let controllers = self
                    .weights
                    .attention_controllers(name_refs(&names), shape, n)?
                    .ok_or_else(|| bad("unified walk lost banked attention controllers"))?;
                let ran = self.f.attention_requests(&layer, v.attention, |calls| {
                    controllers.grouped_chained_device_tiles_deferred_on(
                        stream,
                        &control,
                        calls,
                        (eps, keep),
                        norm_health,
                        |first, count, coeffs, side| {
                            bridge.consume_deferred_tile(
                                self.f,
                                &states[slot],
                                &mut kv_hist_len,
                                DeferredTile {
                                    tile_first: first,
                                    count,
                                    coeffs,
                                    side,
                                    query_scales,
                                    kv_history,
                                    kv_weights,
                                    shift_scratch,
                                    conv_weights,
                                    external_out: &self.ws.core.mix_out,
                                    sticky_status,
                                },
                                &mut attn_conv,
                            )
                        },
                    )
                })?;
                drop(control_span);
                if !ran {
                    return Err(bad(
                        "unified walk banked attention controller declined mid-chunk",
                    ));
                }
            } else {
                let row_words = 3 * width;
                for role in 0..3 {
                    let source = if local { 0 } else { role };
                    depth.mix(
                        self.ctx,
                        stream,
                        Mix {
                            query: (physical > 0)
                                .then(|| self.ws.constants.visit_row(physical, source))
                                .transpose()?,
                            norm: Some((self.ws.constants.visit_row(physical, 3 + source)?, eps)),
                            first_block: 0,
                            out: self
                                .ws
                                .inputs
                                .range(role * width * WORD, ((n - 1) * row_words + width) * WORD)?,
                            stride: row_words,
                        },
                        (plane, blocks),
                        n,
                    )?;
                }
                let widths = [width; 3];
                let projector = self
                    .f
                    .attention_requests(&layer, v.attention, |calls| {
                        self.weights.prefill_projection(widths, calls)
                    })?
                    .ok_or_else(|| bad("unified walk lost unbanked attention projector"))?;
                let projected = projector.capacity_for(widths, keep)?;
                if bridge.tile_capacity().min(projected) < 2 {
                    return Err(bad("unified walk attention tile capacity under 2"));
                }
                let mut first = 0;
                while first < n {
                    let count = projection_rows(
                        n - first,
                        projected,
                        Switch::PrefillTensorCoreProjections.on(),
                    );
                    let x = self
                        .ws
                        .inputs
                        .range(first * row_words * WORD, count * row_words * WORD)?;
                    let (coeffs, side) =
                        projector.tile_device_all_on(stream, x, (count, widths), keep)?;
                    bridge.consume_deferred_tile(
                        self.f,
                        &states[slot],
                        &mut kv_hist_len,
                        DeferredTile {
                            tile_first: first,
                            count,
                            coeffs,
                            side,
                            query_scales,
                            kv_history,
                            kv_weights,
                            shift_scratch,
                            conv_weights,
                            external_out: &self.ws.core.mix_out,
                            sticky_status,
                        },
                        &mut attn_conv,
                    )?;
                    first += count;
                }
            }
            self.hist_lens.borrow_mut()[0][slot] = kv_hist_len;
            let mut pending = self.pending.borrow_mut();
            conv_guard.disarm();
            pending.attn_conv = Some(attn_conv);
            pending.banked_attn_health = false;
            return Ok(());
        }
        let bridge = self
            .f
            .prefill_bridge(&layer, v, true)?
            .ok_or_else(|| bad("unified walk lost prefill attention bridge"))?;
        let mut states = self.states.borrow_mut();
        let mut attn_conv = bridge
            .admit_conv_external(self.f, &states[slot], n)?
            .ok_or_else(|| {
                EngError::MemoryPlan("unified walk attention conv out of memory".into())
            })?;
        let mut conv_guard = StreamDrain::new(stream);
        let keep = bridge.keep();
        if let Some((bank_blocks, first_block)) = bank {
            let controls = self
                .ws
                .controls
                .as_ref()
                .ok_or_else(|| bad("unified walk missing banked controller scratch"))?;
            let (per_visit_health, per_visit_pinned) = controls
                .per_visit_health
                .as_ref()
                .ok_or_else(|| bad("unified walk missing per-visit controller health buffer"))?;
            let control_span = self.f.phase_span(Work::Controller);
            let prepare_span = self.f.phase_span(Work::AttentionControlPrepare);
            let pair_words = 2 * width;
            let plane_words = n * pair_words;
            let mixed = |role: usize, side: usize| {
                let at = (role * plane_words + side * width) * WORD;
                controls
                    .pairs
                    .range(at, ((n - 1) * pair_words + width) * WORD)
            };
            for role in 0..3 {
                let source = if local { 0 } else { role };
                depth.mix(
                    self.ctx,
                    stream,
                    Mix {
                        query: (physical > 0)
                            .then(|| self.ws.constants.visit_row(physical, source))
                            .transpose()?,
                        norm: None,
                        first_block: 0,
                        out: mixed(role, 0)?,
                        stride: pair_words,
                    },
                    (plane, blocks),
                    n,
                )?;
                depth.mix(
                    self.ctx,
                    stream,
                    Mix {
                        query: Some(self.ws.constants.visit_row(physical, 8 + role)?),
                        norm: None,
                        first_block,
                        out: mixed(role, 1)?,
                        stride: pair_words,
                    },
                    (plane ^ 1, bank_blocks),
                    n,
                )?;
            }
            drop(prepare_span);
            let gamma = |role: usize| {
                self.ws
                    .constants
                    .visit_row(physical, 3 + if local { 0 } else { role })
            };
            let control = ControlledRows {
                pairs: controls.pairs.range(0, 3 * plane_words * WORD)?,
                gammas: [gamma(0)?, gamma(1)?, gamma(2)?],
                health: per_visit_health.range(0, 3 * n * 2 * WORD)?,
                rows: n,
                hidden: width,
                gate_eps: MIX_EPS,
            };
            let names = ATTENTION_ROLES.map(|(role, _)| control_names(&layer, role));
            let shape = [self.f.spec.core.gate_rank as usize, width];
            let controllers = self
                .weights
                .attention_controllers(name_refs(&names), shape, n)?
                .ok_or_else(|| bad("unified walk lost banked attention controllers"))?;
            let ran = self.f.attention_requests(&layer, v.attention, |calls| {
                controllers.grouped_chained_device_tiles_on(
                    stream,
                    &control,
                    calls,
                    (eps, keep),
                    |host, range| {
                        let range =
                            range.ok_or_else(|| bad("missing resident Inkling query tile"))?;
                        bridge.consume_into(
                            self.f,
                            &mut states[slot],
                            host,
                            range,
                            &mut attn_conv,
                            &self.ws.core.mix_out,
                        )
                    },
                )
            })?;
            drop(control_span);
            if !ran {
                return Err(bad(
                    "unified walk banked attention controller declined mid-chunk",
                ));
            }
            let health_range = per_visit_health.range(0, 3 * n * 2 * WORD)?;
            let mut pinned = per_visit_pinned.borrow_mut();
            self.ctx
                .copy_to_pinned(stream, health_range, &mut pinned, 0)?;
            let mut pending = self.pending.borrow_mut();
            conv_guard.disarm();
            pending.attn_conv = Some(attn_conv);
            pending.banked_attn_health = true;
            return Ok(());
        }

        let row_words = 3 * width;
        for role in 0..3 {
            let source = if local { 0 } else { role };
            depth.mix(
                self.ctx,
                stream,
                Mix {
                    query: (physical > 0)
                        .then(|| self.ws.constants.visit_row(physical, source))
                        .transpose()?,
                    norm: Some((self.ws.constants.visit_row(physical, 3 + source)?, eps)),
                    first_block: 0,
                    out: self
                        .ws
                        .inputs
                        .range(role * width * WORD, ((n - 1) * row_words + width) * WORD)?,
                    stride: row_words,
                },
                (plane, blocks),
                n,
            )?;
        }
        let widths = [width; 3];
        let projector = self
            .f
            .attention_requests(&layer, v.attention, |calls| {
                self.weights.prefill_projection(widths, calls)
            })?
            .ok_or_else(|| bad("unified walk lost unbanked attention projector"))?;
        let projected = projector.capacity_for(widths, keep)?;
        if bridge.tile_capacity().min(projected) < 2 {
            return Err(bad("unified walk attention tile capacity under 2"));
        }
        let mut first = 0;
        while first < n {
            let count = projection_rows(
                n - first,
                projected,
                Switch::PrefillTensorCoreProjections.on(),
            );
            let x = self
                .ws
                .inputs
                .range(first * row_words * WORD, count * row_words * WORD)?;
            let (host, side) = projector.tile_device_on(stream, x, (count, widths), keep)?;
            bridge.consume_into(
                self.f,
                &mut states[slot],
                host,
                side,
                &mut attn_conv,
                &self.ws.core.mix_out,
            )?;
            first += count;
        }
        let mut pending = self.pending.borrow_mut();
        conv_guard.disarm();
        pending.attn_conv = Some(attn_conv);
        pending.banked_attn_health = false;
        Ok(())
    }

    fn stacked_routed(&self, visit: usize, n: usize, _p0: usize) -> Result<(), EngError> {
        let v = self.f.visits[visit];
        let slot = v.state_slot;
        let physical = v.weight_layer;
        let layer = format!("model.llm.layers.{physical}");
        let prefix = format!("{layer}.mlp");
        let width = self.ws.width;
        let plane = self.ws.planes[visit];
        let seal = physical.is_multiple_of(self.f.spec.n_layers_per_attn_res_block);
        let blocks = self.ws.blocks[visit] + usize::from(seal);
        let bank = self.ws.layout[visit].3;
        let eps = self.f.math.rms_norm_eps;
        let stream = self.stream();
        let depth = self.ws.depth_site_view();
        let mut mlp_conv = if let Some(dc) = &self.ws.device_conv {
            let initial_mlp = self.hist_lens.borrow()[2][slot];
            self.attention
                .admit_prefill_conv_device(self.ctx, [n, width], initial_mlp, dc.mlp(slot)?)?
                .ok_or_else(|| {
                    EngError::MemoryPlan("unified walk expert conv out of memory".into())
                })?
        } else {
            let states = self.states.borrow();
            self.f
                .admit_prompt_mlp_conv_external(&states[slot], &layer, n)?
                .ok_or_else(|| {
                    EngError::MemoryPlan("unified walk expert conv out of memory".into())
                })?
        };
        let mut conv_guard = StreamDrain::new(stream);
        let destination = mlp_conv.expert_destination()?;
        let deferred = DeferredRoute {
            stream,
            bias_scales: self.ws.constants.moe_params(physical)?,
            status: self.ws.expert_status.range(visit * WORD, WORD)?,
        };
        if let Some((bank_blocks, first_block)) = bank {
            let mut resident_mlp = self.resident_mlp.borrow_mut();
            let mlp = resident_mlp
                .admit_prevalidated_device(
                    self.f,
                    self.weights,
                    (physical, &layer, &prefix),
                    n,
                    &self.ws.constants.host_bias[physical],
                )?
                .ok_or_else(|| bad("unified walk lost banked resident MLP"))?;
            let pair_words = 2 * width;
            let fill = |[pairs, gamma]: [DeviceRange<'_>; 2]| {
                let half = |side: usize| {
                    pairs.slice(side * width * WORD, ((n - 1) * pair_words + width) * WORD)
                };
                depth.mix(
                    self.ctx,
                    stream,
                    Mix {
                        query: Some(self.ws.constants.visit_row(physical, 6)?),
                        norm: None,
                        first_block: 0,
                        out: half(0)?,
                        stride: pair_words,
                    },
                    (plane, blocks),
                    n,
                )?;
                depth.mix(
                    self.ctx,
                    stream,
                    Mix {
                        query: Some(self.ws.constants.visit_row(physical, 11)?),
                        norm: None,
                        first_block,
                        out: half(1)?,
                        stride: pair_words,
                    },
                    (plane ^ 1, bank_blocks),
                    n,
                )?;
                self.ctx
                    .copy_device(stream, self.ws.constants.visit_row(physical, 7)?, gamma)
            };
            if let Some(dc) = &self.ws.device_conv {
                let b = dc.banked_index[visit]
                    .ok_or_else(|| bad("unified walk missing banked visit index"))?;
                let chunk_health = dc
                    .chunk_health
                    .as_ref()
                    .ok_or_else(|| bad("unified walk missing chunk controller health slab"))?;
                let mlp_health = chunk_health.range((b * 12 * n + 9 * n) * WORD, 3 * n * WORD)?;
                mlp.execute_device_deferred_on(self.f, n, deferred, fill, destination, mlp_health)?;
                self.pending.borrow_mut().banked_mlp_health = false;
            } else {
                mlp.execute_device_on(self.f, n, deferred, fill, destination)?;
                self.pending.borrow_mut().banked_mlp_health = true;
            }
        } else {
            let activations = self.ws.mlp.range(0, n * width * WORD)?;
            depth.mix(
                self.ctx,
                stream,
                Mix {
                    query: Some(self.ws.constants.visit_row(physical, 6)?),
                    norm: Some((self.ws.constants.visit_row(physical, 7)?, eps)),
                    first_block: 0,
                    out: activations,
                    stride: width,
                },
                (plane, blocks),
                n,
            )?;
            let router = format!("{prefix}.gate.weight");
            let expert_names = [
                format!("{prefix}.experts.w13_weight"),
                format!("{prefix}.experts.w2_weight"),
            ];
            let route = resident_mlp::Route {
                physical: physical as u32,
                weights: self.weights,
                router: &router,
                bias: &self.ws.constants.host_bias[physical],
                experts: &expert_names,
                caps: [self.f.math.mlp_gate_softcap, self.f.math.mlp_up_softcap],
            };
            route.dispatch_deferred(self.f, n, activations, destination, deferred)?;
            self.pending.borrow_mut().banked_mlp_health = false;
        }
        if let Some(dc) = &self.ws.device_conv {
            self.attention.enqueue_prefill_expert_conv_deferred(
                self.ctx,
                &mut mlp_conv,
                self.ws.constants.mlp_sconv(physical)?,
                &self.ws.core.forward_out,
                dc.attn_status.range(0, n * WORD)?,
            )?;
        } else {
            self.attention.enqueue_prefill_expert_conv_into(
                self.ctx,
                &mut mlp_conv,
                &self.ws.core.forward_out,
            )?;
        }
        conv_guard.disarm();
        self.pending.borrow_mut().mlp_conv = Some(mlp_conv);
        Ok(())
    }

    fn tap(&self, visit: usize, half: Half, stage: Stage) -> Result<(), EngError> {
        #[cfg(test)]
        if let Some(observer) = &self.observer
            && observer.borrow().fail_at == Some((visit, half, stage))
        {
            return Err(bad("injected unified walk cancellation fault"));
        }
        if half != Half::Forward || stage != Stage::Apply {
            return Ok(());
        }
        let slot = self.f.visits[visit].state_slot;
        let rows = self.tokens.len();
        let deferred_dsts = if let Some(dc) = &self.ws.device_conv {
            Some((dc.attn(slot)?, dc.mlp(slot)?))
        } else {
            None
        };
        let (attn_conv, mlp_conv, check_attn_health, check_mlp_health) = {
            let mut pending = self.pending.borrow_mut();
            let attn = pending
                .attn_conv
                .take()
                .ok_or_else(|| bad("unified walk missing pending attention conv"))?;
            let mlp = pending
                .mlp_conv
                .take()
                .ok_or_else(|| bad("unified walk missing pending expert conv"))?;
            let attn_health = std::mem::replace(&mut pending.banked_attn_health, false);
            let mlp_health = std::mem::replace(&mut pending.banked_mlp_health, false);
            (attn, mlp, attn_health, mlp_health)
        };
        if let Some((attn_dst, mlp_dst)) = deferred_dsts {
            self.attention.finish_prefill_conv_tails_deferred(
                self.ctx, attn_conv, mlp_conv, attn_dst, mlp_dst,
            )?;
            let mut lens = self.hist_lens.borrow_mut();
            lens[1][slot] = (lens[1][slot] + rows).min(CONV_PAST);
            lens[2][slot] = (lens[2][slot] + rows).min(CONV_PAST);
            return Ok(());
        }
        let mut states = self.states.borrow_mut();
        self.f
            .publish_visit_conv_tails_on_stream(&mut states[slot], attn_conv, mlp_conv)?;
        if check_attn_health {
            self.verify_banked_attn_health(rows)?;
        }
        if check_mlp_health {
            self.resident_mlp
                .borrow_mut()
                .verify_health_on(self.stream(), rows)?;
        }
        Ok(())
    }
}

/// Checks that every visit of `forward` can execute on [`UnifiedPrefill`] before mutating any
/// sequence or K/V ring state.
fn can_admit_all_visits(
    forward: &CpuForward,
    weights: &GgufTextWeights,
    resident_mlp: &mut resident_mlp::Workspace,
    rows: usize,
    require_device_kv: bool,
) -> Result<bool, EngError> {
    let width = forward.hidden();
    let experts = forward.spec.n_routed_experts as usize;
    let top_k = forward.spec.num_experts_per_tok as usize;
    let gate_rank = forward.spec.core.gate_rank as usize;
    let caps = [forward.math.mlp_gate_softcap, forward.math.mlp_up_softcap];
    let layers = recipe::layers(&forward.spec);
    let layout = recipe::token_layout(&layers);
    let widths = [width; 3];
    let mut checked_unbanked = vec![false; forward.spec.stored_layers()];
    let mut checked_banked = vec![false; forward.spec.stored_layers()];
    for (&visit, visit_layout) in forward.visits.iter().zip(&layout) {
        let physical = visit.weight_layer;
        let layer = format!("model.llm.layers.{physical}");
        let prefix = format!("{layer}.mlp");
        let banked = visit_layout.3.is_some();
        let Some(bridge) = forward.prefill_bridge(&layer, visit, true)? else {
            return Ok(false);
        };
        if bridge.tile_capacity() < 2 || (require_device_kv && !bridge.kv_enabled()) {
            return Ok(false);
        }
        if banked {
            if !checked_banked[physical] {
                let names = ATTENTION_ROLES.map(|(role, _)| control_names(&layer, role));
                let Some(controllers) =
                    weights.attention_controllers(name_refs(&names), [gate_rank, width], rows)?
                else {
                    return Ok(false);
                };
                if !forward.attention_requests(&layer, visit.attention, |calls| {
                    controllers.can_chain_device_tiles(calls, rows, bridge.keep())
                })? {
                    return Ok(false);
                }
                if resident_mlp
                    .admit(forward, weights, (physical, &layer, &prefix), rows)?
                    .is_none()
                {
                    return Ok(false);
                }
                checked_banked[physical] = true;
            }
        } else if !checked_unbanked[physical] {
            let router = format!("{prefix}.gate.weight");
            let expert_names = [
                format!("{prefix}.experts.w13_weight"),
                format!("{prefix}.experts.w2_weight"),
            ];
            if weights.resident_prefill_router_shape(physical as u32, &router, rows)
                != Some([experts, width])
            {
                return Ok(false);
            }
            if !weights.admit_resident_prefill_experts(
                expert_names.each_ref().map(String::as_str),
                physical as u32,
                [rows, top_k, width, experts],
                caps,
            )? {
                return Ok(false);
            }
            let Some(projector) = forward.attention_requests(&layer, visit.attention, |calls| {
                weights.prefill_projection(widths, calls)
            })?
            else {
                return Ok(false);
            };
            if bridge
                .tile_capacity()
                .min(projector.capacity_for(widths, bridge.keep())?)
                < 2
            {
                return Ok(false);
            }
            checked_unbanked[physical] = true;
        }
    }
    Ok(true)
}

/// Runs a full grouped prefill chunk through the shared single-stream [`Walk`] and reuses `pooled`
/// where it fits. Returns `Ok(true)` for a chunk completed on the unified walk. Returns `Ok(false)`
/// before modifying any state for a declining chunk that should fall back to the host prefill path.
/// Returns `Err(...)` for a runtime fault after state began advancing.
pub(super) struct UnifiedScoreReq<'a> {
    pub(super) selected: &'a [u32],
    pub(super) sampler_vocab: usize,
    pub(super) out: Option<Vec<crate::family::scoring::CompactRow>>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_unified_chunk(
    pooled: &mut Option<UnifiedPrefill>,
    forward: &CpuForward,
    weights: &GgufTextWeights,
    states: &mut [VisitState],
    tokens: &[u32],
    resident_mlp: &mut resident_mlp::Workspace,
    score: Option<&mut UnifiedScoreReq<'_>>,
    #[cfg(test)] observer: Option<&mut WalkObserver>,
) -> Result<bool, EngError> {
    if !Switch::PrefillUnifiedWalk.on() {
        return Ok(false);
    }
    run_unified_chunk_inner(
        pooled,
        forward,
        weights,
        states,
        tokens,
        resident_mlp,
        score,
        #[cfg(test)]
        None,
        #[cfg(test)]
        observer,
    )
}

fn unified_walk_eligible(forward: &CpuForward, weights: &GgufTextWeights, rows: usize) -> bool {
    Switch::PrefillDeviceEmbed.on()
        && Switch::PrefillDeviceOnlyExperts.on()
        && Switch::PrefillOutputConv.on()
        && Switch::PrefillResidentExpertConv.on()
        && Switch::GroupedChainAttention.on()
        && controller_batch_enabled()
        && multirow_controllers_enabled()
        && prefill::enabled()
        && prefill_projection_batch_enabled()
        && prefill::resident_query_enabled()
        && resident_mlp::enabled()
        && !forward.draft_window_enabled()
        && forward.taps.is_empty()
        && forward.math.sconv_kernel_size == 4
        && !weights.observes_experts()
        && !(std::env::var("FIFI_INKLING_DEBUG_PREFILL_ROUTES").as_deref() == Ok("1"))
        && !(std::env::var("FIFI_INKLING_DEBUG_CHAIN_COMPARE").as_deref() == Ok("1"))
        && (2..=MAX_STATES.min(EMBED_MAX_TOKENS)).contains(&rows)
}

fn device_conv_compatible(forward: &CpuForward, states_len: usize, visits: usize) -> bool {
    Switch::PrefillKvPrep.on()
        && states_len == visits
        && forward
            .visits
            .iter()
            .enumerate()
            .all(|(i, v)| v.state_slot == i)
        && forward.attention_head_dims(Attention::Local).2 == PrepShape::WIDTH
        && forward.attention_head_dims(Attention::Global).2 == PrepShape::WIDTH
}

fn score_unified_chunk(
    ws: &UnifiedPrefill,
    forward: &CpuForward,
    context: &CudaContext,
    stream: &DeviceStream,
    rows: usize,
    req: &mut UnifiedScoreReq<'_>,
    plan: (&DeviceBuffer, DenseDtype, usize, DenseHeadScratch),
) -> Result<(), EngError> {
    let (codes, dtype, vocab, scratch) = plan;
    let mut score_guard = StreamDrain::new(stream);
    let last = ws.visits - 1;
    let seal = forward.visits[last]
        .weight_layer
        .is_multiple_of(forward.spec.n_layers_per_attn_res_block);
    let hidden = ws.mlp.range(0, rows * ws.width * WORD)?;
    ws.depth_site_view().mix(
        context,
        stream,
        Mix {
            query: Some(ws.constants.tail_vec(1)?),
            norm: None,
            first_block: 0,
            out: hidden,
            stride: ws.width,
        },
        (ws.planes[last], ws.blocks[last] + usize::from(seal)),
        rows,
    )?;
    let cap = forward.math.final_logit_softcapping;
    req.out = Some(scratch.score(BatchedDenseHead {
        ctx: context,
        stream,
        hidden,
        d: ws.width,
        eps: forward.math.rms_norm_eps,
        output_norm: ws.constants.tail_vec(2)?,
        head_codes: codes.range(0, codes.bytes())?,
        head_dtype: dtype,
        vocab,
        softcap: (cap.is_finite() && cap > 0.0).then_some(cap),
        selected: req.selected,
        sampler_vocab: req.sampler_vocab,
    })?);
    score_guard.disarm();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_unified_chunk_inner(
    pooled: &mut Option<UnifiedPrefill>,
    forward: &CpuForward,
    weights: &GgufTextWeights,
    states: &mut [VisitState],
    tokens: &[u32],
    resident_mlp: &mut resident_mlp::Workspace,
    score: Option<&mut UnifiedScoreReq<'_>>,
    #[cfg(test)] device_conv_override: Option<bool>,
    #[cfg(test)] observer: Option<&mut WalkObserver>,
) -> Result<bool, EngError> {
    let rows = tokens.len();
    if !unified_walk_eligible(forward, weights, rows) {
        return Ok(false);
    }
    let Some((context, attention)) = weights.resident_attention() else {
        return Ok(false);
    };
    let width = forward.hidden();
    let visits = forward.visits.len();
    if visits == 0 {
        return Ok(false);
    }
    let score_head = if score.is_some() {
        let vocab = forward.spec.unpadded_vocab_size as usize;
        match weights.cuda().and_then(|c| c.resident_head_raw()) {
            Some((codes, dtype, shape)) if shape == [vocab, width] => Some((codes, dtype, vocab)),
            _ => return Ok(false),
        }
    } else {
        None
    };
    let capacity = super::peak_blocks(forward, 0, 0);
    if capacity > MAX_BLOCKS {
        return Ok(false);
    }
    #[cfg(test)]
    let device_conv_switch = device_conv_override.unwrap_or_else(|| Switch::PrefillDeviceConv.on());
    #[cfg(not(test))]
    let device_conv_switch = Switch::PrefillDeviceConv.on();
    let device_conv = device_conv_switch && device_conv_compatible(forward, states.len(), visits);
    // Drop any undersized or mode-mismatched pooled workspace BEFORE `can_admit_all_visits` so
    // old buffers never coexist in VRAM while expert or MLP controller workspaces grow.
    if pooled
        .as_ref()
        .is_some_and(|ws| !ws.can_fit(rows, width, capacity, visits, device_conv))
    {
        *pooled = None;
    }
    let has_banked = pooled.as_ref().is_some_and(|ws| ws.controls.is_some());
    // When a pooled `UnifiedPrefill` already fits `rows` (and `resident_mlp` fits when banked),
    // every layer's immutable resident weights, controllers, and expert stacks were already
    // validated on initial allocation — skip repeating the 48-visit / 3072-expert pre-flight scan,
    // unless runtime per-expert eviction has compacted any layer since admission.
    let already_admitted = !weights.has_evicted_experts()
        && pooled.is_some()
        && (!has_banked || resident_mlp.fits([rows, width, forward.spec.core.gate_rank as usize]));
    if !already_admitted
        && !can_admit_all_visits(forward, weights, resident_mlp, rows, device_conv)?
    {
        return Ok(false);
    }
    let Some(ws) = (match pooled.take() {
        Some(existing) => Some(existing),
        None => UnifiedPrefill::allocate(forward, weights, context, rows, capacity, device_conv)?,
    }) else {
        return Ok(false);
    };
    // Pre-reserve both convolution buffer sets before advancing any causal state so tight VRAM
    // (e.g. 512K or a short tail chunk missing exact-size conv pool reuse) declines cleanly
    // instead of failing mid-chunk.
    let prewarmed = if device_conv {
        attention.prewarm_prefill_conv_device(context, [rows, width])?
    } else {
        attention.prewarm_prefill_conv_external(context, [rows, width])?
    };
    if !prewarmed {
        return Ok(false);
    }
    let score_plan = if let Some((codes, dtype, vocab)) = score_head {
        let Some(scratch) =
            DenseHeadScratch::admit(context, DEVICE_HEADROOM, rows, width, vocab, dtype)?
        else {
            return Ok(false);
        };
        Some((codes, dtype, vocab, scratch))
    } else {
        None
    };
    // From here on the walk advances causal K/V and convolution state; any error fails the chunk
    // transactionally and drains the stream before dropping local buffers.
    let step = PrefillStep {
        f: forward,
        weights,
        ctx: context,
        attention,
        ws: &ws,
        tokens,
        states: RefCell::new(states),
        resident_mlp: RefCell::new(resident_mlp),
        pending: RefCell::new(PendingVisit::empty()),
        hist_lens: RefCell::new([Vec::new(), Vec::new(), Vec::new()]),
        #[cfg(test)]
        observer: observer.map(RefCell::new),
    };
    let ran = weights
        .fence_moe_heat_stream(attention.stream())
        .and_then(|()| walk::visits(&mut Walk(&step), rows, forward.position, |_, _| Ok(())))
        .and_then(|()| step.finish_and_commit_chunk(rows));
    if ran.is_err() {
        step.drain_on_error();
    }
    #[cfg(test)]
    if ran.is_ok()
        && let Some(observer) = &step.observer
    {
        let last = ws.visits - 1;
        let seal = forward.visits[last]
            .weight_layer
            .is_multiple_of(forward.spec.n_layers_per_attn_res_block);
        let blocks = ws.blocks[last] + usize::from(seal);
        let plane = ws.planes[last];
        let depth = ws.depth_site_view();
        observer.borrow_mut().end_streams = Some(tests::download_depth_states(
            &depth,
            attention.stream(),
            plane,
            blocks,
            rows,
        ));
    }
    drop(step);
    ran?;
    if let (Some(req), Some(plan)) = (score, score_plan) {
        score_unified_chunk(&ws, forward, context, attention.stream(), rows, req, plan)?;
    }
    weights.on_moe_heat_step_end(attention.stream(), true)?;
    *pooled = Some(ws);
    static USED: std::sync::Once = std::sync::Once::new();
    USED.call_once(|| eprintln!("Inkling CUDA ran grouped prefill on the unified Walk"));
    if device_conv {
        static USED_DEV_CONV: std::sync::Once = std::sync::Once::new();
        USED_DEV_CONV.call_once(|| {
            eprintln!(
                "Inkling CUDA kept unified Walk prefill convolution histories and statuses device-resident"
            )
        });
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::inkling::inkling2::cpu_forward::{Stream, Weights};

    /// Downloads `rows` states (current + `blocks` sealed rows each) from `depth` on `plane`.
    pub(super) fn download_depth_states(
        depth: &Depth<'_>,
        stream: &DeviceStream,
        plane: usize,
        blocks: usize,
        rows: usize,
    ) -> Vec<Stream> {
        let row_bytes = depth.width * WORD;
        let stride_bytes = (1 + depth.capacity) * row_bytes;
        let mut bytes = vec![0u8; rows * stride_bytes];
        depth
            .plane(plane)
            .unwrap()
            .read_at(stream, 0, &mut bytes)
            .unwrap();
        let floats = |slice: &[u8]| -> Vec<f32> {
            slice
                .as_chunks::<WORD>()
                .0
                .iter()
                .map(|w| f32::from_ne_bytes(*w))
                .collect()
        };
        bytes
            .chunks_exact(stride_bytes)
            .map(|state| {
                let current = floats(&state[..row_bytes]);
                let sealed = (0..blocks)
                    .map(|b| floats(&state[(1 + b) * row_bytes..(2 + b) * row_bytes]))
                    .collect();
                Stream::from_parts(current, sealed)
            })
            .collect()
    }

    fn assert_streams_bitwise_eq(label: &str, actual: &[Stream], expected: &[Stream]) {
        assert_eq!(actual.len(), expected.len(), "{label}: row count");
        for (r, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                a.block_count(),
                e.block_count(),
                "{label}: row {r} sealed block count"
            );
            let mut a_bytes = vec![0u8; (1 + a.block_count()) * a.current().len() * WORD];
            let mut e_bytes = vec![0u8; a_bytes.len()];
            a.write_device_state(&mut a_bytes);
            e.write_device_state(&mut e_bytes);
            if a_bytes != e_bytes {
                let first = a_bytes
                    .as_chunks::<WORD>()
                    .0
                    .iter()
                    .zip(e_bytes.as_chunks::<WORD>().0)
                    .enumerate()
                    .find(|(_, (x, y))| x != y)
                    .unwrap();
                let x = f32::from_ne_bytes(*first.1.0);
                let y = f32::from_ne_bytes(*first.1.1);
                panic!(
                    "{label}: row {r} word {} differed: {x} ({:#010x}) != {y} ({:#010x})",
                    first.0,
                    x.to_bits(),
                    y.to_bits()
                );
            }
        }
    }

    #[test]
    fn unified_walk_recipe_blocks_and_planes() {
        let spec: crate::family::inkling::inkling2::TextSpec =
            serde_json::from_value(serde_json::json!({
                "model_type": "inkling2",
                "model_max_length": 4096,
                "vocab_size": 128,
                "unpadded_vocab_size": 128,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 24,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "swa_num_attention_heads": 4,
                "swa_num_key_value_heads": 2,
                "swa_head_dim": 16,
                "sliding_window_size": 128,
                "local_layer_ids": [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22],
                "n_layers_per_attn_res_block": 4,
                "n_routed_experts": 8,
                "num_experts_per_tok": 2,
                "n_shared_experts": 0,
                "loop_config": {
                    "core_start": 8,
                    "core_end": 20,
                    "num_passes": 3,
                    "gate_rank": 16,
                    "is_varloop": false
                }
            }))
            .unwrap();
        let layers = recipe::layers(&spec);
        assert_eq!(layers.len(), 48);
        let blocks = step_depth::blocks(&layers);
        let planes = step_depth::planes(&layers, 2);
        let layout = recipe::token_layout(&layers);
        assert_eq!(layout.len(), 48);
        // Prelude (0..8) and pass 0 (8..20) run on plane 0 unbanked; pass 1 (20..32) rewinds to
        // plane 1 banked; pass 2 (32..44) rewinds back to plane 0 banked; coda (44..48) stays on
        // plane 0 unbanked.
        for visit in 0..20 {
            assert_eq!(planes[visit], 0, "visit {visit}");
            assert!(layout[visit].3.is_none(), "visit {visit} unbanked");
        }
        for visit in 20..32 {
            assert_eq!(planes[visit], 1, "visit {visit}");
            assert!(layout[visit].3.is_some(), "visit {visit} banked");
        }
        for visit in 32..44 {
            assert_eq!(planes[visit], 0, "visit {visit}");
            assert!(layout[visit].3.is_some(), "visit {visit} banked");
        }
        for visit in 44..48 {
            assert_eq!(planes[visit], 0, "visit {visit}");
            assert!(layout[visit].3.is_none(), "visit {visit} unbanked");
        }
        assert_eq!(blocks[8], blocks[20]);
        assert_eq!(blocks[8], blocks[32]);
        assert!(recipe::peak_blocks(layers.iter(), 0) <= MAX_BLOCKS);
    }

    #[test]
    fn device_stream_synced_and_pinned_complete_avoid_redundant_sync() {
        const TEST: &str = "inkling2::cpu_forward::prefill::walk::device_stream_synced_and_pinned_complete_avoid_redundant_sync";
        if !crate::kernels::cuda::device_present(TEST) {
            return;
        }
        let ctx = CudaContext::new().expect("CUDA context");
        let s1 = ctx.stream().unwrap();
        let s2 = ctx.stream().unwrap();
        let buf = ctx.upload(&42.0f32.to_ne_bytes()).unwrap();
        let mut pinned = ctx.pinned_buf(WORD).unwrap();
        ctx.copy_to_pinned(&s1, buf.range(0, WORD).unwrap(), &mut pinned, 0)
            .unwrap();
        // Wrong stream must be refused and leave the pending transfer intact.
        assert!(pinned.complete(&s2).is_err());
        // Synchronizing s1 proves completion; `complete(&s1)` clears pending without re-syncing.
        s1.synchronize().unwrap();
        pinned.complete(&s1).unwrap();
        let mut out = [0.0f32; 1];
        pinned.read_f32(0, &mut out).unwrap();
        assert_eq!(out[0].to_bits(), 42.0f32.to_bits());
        // Second copy without prior stream.synchronize() must synchronize inside `complete`.
        let buf2 = ctx.upload(&(-7.5f32).to_ne_bytes()).unwrap();
        ctx.copy_to_pinned(&s1, buf2.range(0, WORD).unwrap(), &mut pinned, 0)
            .unwrap();
        pinned.complete(&s1).unwrap();
        pinned.read_f32(0, &mut out).unwrap();
        assert_eq!(out[0].to_bits(), (-7.5f32).to_bits());
        crate::kernels::cuda::record_device_test_passed(TEST);
    }

    #[test]
    fn exact_projections_take_whole_visit_tiles() {
        let runs = |mut left: usize, capacity, tensor_core| {
            let mut runs = Vec::new();
            while left > 0 {
                let rows = projection_rows(left, capacity, tensor_core);
                runs.push(rows);
                left -= rows;
            }
            runs
        };
        assert_eq!(runs(1024, 1024, false), [512, 512]);
        assert_eq!(runs(512, 1024, false), [512]);
        assert_eq!(runs(511, 1024, false), [256, 128, 64, 63]);
        assert_eq!(runs(512, 100, false), [64; 8]);
        assert_eq!(runs(30, 1024, false), [30]);
        assert_eq!(runs(512, 1024, true), [512]);
        assert_eq!(runs(512, 300, true), [300, 212]);
        assert_eq!(runs(2048, 2048, true), [2048]);
        assert_eq!(runs(5000, 5000, true), [M_MAX, 5000 - M_MAX]);
    }

    /// Runs a chunk through the host `prompt_visit` recovery path (used when `PrefillUnifiedWalk`
    /// is disabled or declines admission), returning the chunk-end depth streams.
    fn run_host_fallback_chunk(
        model: &mut CpuForward,
        tokens: &[u32],
    ) -> Result<Vec<Stream>, EngError> {
        model.materialize_token_rows()?;
        model.window = None;
        model.failed = true;
        let mut state = std::mem::take(&mut model.state);
        let Weights::Gguf(weights) = &model.weights else {
            return Err(bad("expected GGUF weights"));
        };
        let mut rows = model.embed_prompt_rows(tokens, false)?;
        let core = &model.spec.core;
        let width = core.core_end - core.core_start;
        let end = core.core_start + width * core.num_passes;
        let mut resident_mlp = resident_mlp::enabled().then(resident_mlp::Workspace::default);
        for &visit in &model.visits {
            let slot = visit.state_slot;
            let pass_start = (core.core_start..end).contains(&slot)
                && (slot - core.core_start).is_multiple_of(width);
            let pass = pass_start.then(|| (slot - core.core_start) / width);
            if let Some(pass) = pass {
                for row in &mut rows {
                    row.begin_pass(pass)?;
                }
            } else if slot == end {
                for row in &mut rows {
                    row.bank = None;
                    row.prelude = None;
                }
            }
            model.materialize_ring(slot, &mut state[slot])?;
            model.prompt_visit(
                visit,
                &mut state[slot],
                &mut rows,
                weights,
                (false, resident_mlp.as_mut()),
            )?;
        }
        let streams = rows.into_iter().map(|r| r.stream).collect();
        model.state = state;
        model.position += tokens.len();
        model.failed = false;
        Ok(streams)
    }

    /// Runs a chunk explicitly through [`run_unified_chunk_inner`], returning the final depth
    /// states and optionally overriding `PrefillDeviceConv` (`Some(true)` = U3b,
    /// `Some(false)` = U3a).
    fn run_unified_chunk_with_streams(
        model: &mut CpuForward,
        pooled: &mut Option<UnifiedPrefill>,
        mlp_ws: &mut resident_mlp::Workspace,
        tokens: &[u32],
        device_conv_override: Option<bool>,
        fail_at: Option<(usize, Half, Stage)>,
    ) -> Result<Vec<Stream>, EngError> {
        model.materialize_token_rows()?;
        model.window = None;
        model.failed = true;
        let mut state = std::mem::take(&mut model.state);
        let Weights::Gguf(weights) = &model.weights else {
            return Err(bad("expected GGUF weights"));
        };
        let rows = tokens.len();
        let mut observer = WalkObserver {
            end_streams: None,
            fail_at,
        };
        let ran = run_unified_chunk_inner(
            pooled,
            model,
            weights,
            &mut state,
            tokens,
            mlp_ws,
            None,
            device_conv_override,
            Some(&mut observer),
        )?;
        assert!(ran, "unified Walk declined chunk of {rows} rows");
        model.state = state;
        model.position += rows;
        model.failed = false;
        Ok(observer.end_streams.unwrap_or_default())
    }

    #[test]
    fn device_conv_slab_pack_unpack_roundtrip_and_nonfinite_rejection() {
        const TEST: &str = "inkling2::cpu_forward::prefill::walk::device_conv_slab_pack_unpack_roundtrip_and_nonfinite_rejection";
        if !crate::kernels::cuda::device_present(TEST) {
            return;
        }
        let ctx = CudaContext::new().expect("CUDA context");
        let kv_ch = 4usize;
        let width = 6usize;
        let kv_bytes = kv_ch * WORD;
        let width_bytes = width * WORD;
        let slot_bytes = 2 * CONV_PAST * kv_bytes + 2 * CONV_PAST * width_bytes;
        let slots = vec![
            ConvSlotLayout {
                kv_off: 0,
                kv_bytes,
                attn_off: 2 * CONV_PAST * kv_bytes,
                mlp_off: 2 * CONV_PAST * kv_bytes + CONV_PAST * width_bytes,
            },
            ConvSlotLayout {
                kv_off: slot_bytes,
                kv_bytes,
                attn_off: slot_bytes + 2 * CONV_PAST * kv_bytes,
                mlp_off: slot_bytes + 2 * CONV_PAST * kv_bytes + CONV_PAST * width_bytes,
            },
        ];
        let slab_bytes = 2 * slot_bytes;
        let dc = DeviceConvWorkspace {
            slab: ctx.allocate(slab_bytes).unwrap(),
            slots,
            shift_scratch: ctx.allocate(2 * (CONV_PAST - 1) * kv_bytes).unwrap(),
            attn_status: ctx.allocate(4 * WORD).unwrap(),
            chunk_health: None,
            banked_index: vec![None; 2],
            banked_visits: 0,
            width,
            transfer: RefCell::new(ctx.pinned_buf(slab_bytes).unwrap()),
        };
        let mk = |rows: &[f32], len: usize| -> VecDeque<Vec<f32>> {
            rows.iter()
                .map(|&v| (0..len).map(|i| v + i as f32 * 0.25).collect())
                .collect()
        };
        let mut states = vec![VisitState::default(), VisitState::default()];
        states[0].set_conv_histories([
            mk(&[10.0], kv_ch),
            mk(&[20.0], kv_ch),
            mk(&[], width),
            mk(&[30.0, 31.0], width),
        ]);
        states[1].set_conv_histories([
            mk(&[1.0, 2.0, 3.0], kv_ch),
            mk(&[4.0, 5.0, 6.0], kv_ch),
            mk(&[7.0], width),
            mk(&[8.0, 9.0, 10.0], width),
        ]);
        let mut buf = vec![0u8; slab_bytes];
        let lens = dc.pack_host_histories(&states, &mut buf).unwrap();
        assert_eq!(lens[0], vec![1, 3]);
        assert_eq!(lens[1], vec![0, 1]);
        assert_eq!(lens[2], vec![2, 3]);
        let unpacked = dc
            .unpack_host_histories(&buf, [&lens[0], &lens[1], &lens[2]])
            .unwrap();
        for (slot, want) in states.iter().enumerate() {
            let [wk, wv, wa, wm] = want.conv_histories_raw();
            assert_eq!(&unpacked[slot][0], wk, "slot {slot} k");
            assert_eq!(&unpacked[slot][1], wv, "slot {slot} v");
            assert_eq!(&unpacked[slot][2], wa, "slot {slot} attn");
            assert_eq!(&unpacked[slot][3], wm, "slot {slot} mlp");
        }
        // Inject a NaN into slot 1's newest mlp row -> unpack must reject before any commit.
        let nan_off = dc.slots[1].mlp_off + (CONV_PAST - 1) * width_bytes;
        buf[nan_off..nan_off + WORD].copy_from_slice(&f32::NAN.to_ne_bytes());
        assert!(
            dc.unpack_host_histories(&buf, [&lens[0], &lens[1], &lens[2]])
                .is_err()
        );
        crate::kernels::cuda::record_device_test_passed(
            "inkling2::cpu_forward::prefill::walk::device_conv_slab_pack_unpack_roundtrip_and_nonfinite_rejection",
        );
    }

    #[test]
    #[ignore = "requires leased CUDA and fully resident Inkling Mini GGUF"]
    fn unified_walk_device_conv_matches_u3a_intermediate_states_and_chunks() {
        let path = std::env::var_os("FIFI_INKLING_MODEL_DIR").expect("set FIFI_INKLING_MODEL_DIR");
        // Test n=1 prefix, n=2 (< CONV_PAST K/V history shift), small multi-row chunks (5, 17),
        // a full 2048-row chunk, and a non-aligned final chunk (137) followed by 4 decode tokens.
        let chunk_sizes = [1usize, 2, 5, 17, 2048, 137];
        let total_prefill: usize = chunk_sizes.iter().sum();
        let decode_steps = 4usize;
        let context = total_prefill + decode_steps + 16;

        let mut u3a = CpuForward::open(std::path::Path::new(&path), context).unwrap();
        u3a.enable_cuda(0).unwrap();
        let vocab = u3a.spec.unpadded_vocab_size as u32;
        let tokens: Vec<u32> = (0..total_prefill + decode_steps)
            .map(|i| 1 + ((i as u32).wrapping_mul(2654435761) % (vocab - 2)))
            .collect();

        // Run U3a (DEVICE_CONV=0) first and save chunk-boundary snapshots + final depth states +
        // decode logits, then drop U3a before opening U3b so two models never coexist in 24 GiB VRAM.
        let mut u3a_snapshots = Vec::new();
        let mut u3a_streams = Vec::new();
        let mut u3a_pooled = None;
        let mut u3a_mlp_ws = resident_mlp::Workspace::default();
        let mut pos = 0usize;
        for &size in &chunk_sizes {
            let chunk = &tokens[pos..pos + size];
            if size == 1 {
                u3a.token(chunk[0], false).unwrap();
                u3a_streams.push(Vec::new());
            } else {
                u3a_streams.push(
                    run_unified_chunk_with_streams(
                        &mut u3a,
                        &mut u3a_pooled,
                        &mut u3a_mlp_ws,
                        chunk,
                        Some(false),
                        None,
                    )
                    .unwrap(),
                );
            }
            u3a_snapshots.push(u3a.snapshot().unwrap());
            pos += size;
        }
        drop(u3a_pooled);
        drop(u3a_mlp_ws);
        let mut u3a_logits = Vec::new();
        let mut u3a_chained = 0usize;
        for &tok in &tokens[total_prefill..total_prefill + decode_steps] {
            u3a_logits.push(u3a.token(tok, true).unwrap().unwrap());
            u3a_chained += usize::from(u3a.resident_token.is_some());
        }
        assert_eq!(
            u3a_chained, decode_steps,
            "U3a (DEVICE_CONV=0) prefill-to-decode transition did not stay on whole_resident_decode"
        );
        drop(u3a);

        // Run U3b (DEVICE_CONV=1) across the identical sequence and verify 100% bitwise equality.
        let mut u3b = CpuForward::open(std::path::Path::new(&path), context).unwrap();
        u3b.enable_cuda(0).unwrap();
        let mut u3b_pooled = None;
        let mut u3b_mlp_ws = resident_mlp::Workspace::default();
        pos = 0;
        for (ci, &size) in chunk_sizes.iter().enumerate() {
            let chunk = &tokens[pos..pos + size];
            if size == 1 {
                u3b.token(chunk[0], false).unwrap();
            } else {
                let streams = run_unified_chunk_with_streams(
                    &mut u3b,
                    &mut u3b_pooled,
                    &mut u3b_mlp_ws,
                    chunk,
                    Some(true),
                    None,
                )
                .unwrap();
                assert_streams_bitwise_eq(
                    &format!("chunk {ci} (size={size}) depth states"),
                    &streams,
                    &u3a_streams[ci],
                );
            }
            let snap = u3b.snapshot().unwrap();
            let expected = &u3a_snapshots[ci];
            assert_eq!(snap.position, expected.position, "chunk {ci} position");
            assert_eq!(snap.visits.len(), expected.visits.len());
            for (v, (actual, want)) in snap.visits.iter().zip(&expected.visits).enumerate() {
                actual.bitwise_eq(want).unwrap_or_else(|e| {
                    panic!("chunk {ci} (size={size}) visit {v} state mismatch: {e}")
                });
            }
            pos += size;
        }
        // Release prefill pool before decode so TokenWorkspace opens cleanly (matching serve path).
        drop(u3b_pooled);
        drop(u3b_mlp_ws);
        let mut u3b_chained = 0usize;
        for (step, &tok) in tokens[total_prefill..total_prefill + decode_steps]
            .iter()
            .enumerate()
        {
            let logits = u3b.token(tok, true).unwrap().unwrap();
            u3b_chained += usize::from(u3b.resident_token.is_some());
            assert_eq!(logits.len(), u3a_logits[step].len());
            if let Some((i, (a, b))) = logits
                .iter()
                .zip(&u3a_logits[step])
                .enumerate()
                .find(|(_, (a, b))| a.to_bits() != b.to_bits())
            {
                panic!(
                    "decode step {step} logit[{i}] differed: {a} ({:#010x}) != {b} ({:#010x})",
                    a.to_bits(),
                    b.to_bits()
                );
            }
        }
        assert_eq!(
            u3b_chained, decode_steps,
            "U3b (DEVICE_CONV=1) prefill-to-decode transition did not stay on whole_resident_decode"
        );

        // Verify the host `prompt_visit` fallback path (PrefillUnifiedWalk=0 / decline) still runs
        // cleanly and matches U3b's top-1 prediction on a short chunk + decode transition.
        u3b.reset();
        let short = &tokens[..8];
        let mut short_pooled = None;
        let mut short_mlp_ws = resident_mlp::Workspace::default();
        run_unified_chunk_with_streams(
            &mut u3b,
            &mut short_pooled,
            &mut short_mlp_ws,
            short,
            Some(true),
            None,
        )
        .unwrap();
        drop(short_pooled);
        drop(short_mlp_ws);
        let u3b_short_logits = u3b.token(tokens[8], true).unwrap().unwrap();

        u3b.reset();
        let host_streams = run_host_fallback_chunk(&mut u3b, short).unwrap();
        let host_stream_len = host_streams.len();
        let host_short_logits = u3b.token(tokens[8], true).unwrap().unwrap();
        let host_chained = u3b.resident_token.is_some();
        // Drop the CUDA model before final assertions so a failed assert cannot drop live CUDA
        // owners while unwinding and latch TERMINAL for subsequent tests in this binary.
        drop(u3b);
        assert_eq!(host_stream_len, short.len());
        assert!(
            host_chained,
            "host fallback prefill-to-decode transition did not stay on whole_resident_decode"
        );
        assert!(
            host_short_logits.iter().all(|x| x.is_finite()),
            "host fallback produced non-finite logits"
        );
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .unwrap()
                .0
        };
        let max_diff = u3b_short_logits
            .iter()
            .zip(&host_short_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let dot: f64 = u3b_short_logits
            .iter()
            .zip(&host_short_logits)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let norm_a: f64 = u3b_short_logits
            .iter()
            .map(|&a| f64::from(a) * f64::from(a))
            .sum::<f64>()
            .sqrt();
        let norm_b: f64 = host_short_logits
            .iter()
            .map(|&b| f64::from(b) * f64::from(b))
            .sum::<f64>()
            .sqrt();
        let cosine = dot / (norm_a * norm_b);
        assert_eq!(
            argmax(&host_short_logits),
            argmax(&u3b_short_logits),
            "host fallback argmax differed from U3b (max_diff={max_diff}, cosine={cosine:.6})"
        );
        assert!(
            cosine > 0.999 && max_diff < 1.0,
            "host fallback logits diverged from U3b: max_diff={max_diff}, cosine={cosine:.6}"
        );
        eprintln!(
            "Unified Walk U3b vs U3a equivalence PASS: chunks={chunk_sizes:?} visits=48 bitwise_eq=100% u3a_chained={u3a_chained}/{decode_steps} u3b_chained={u3b_chained}/{decode_steps} host_fallback_max_diff={max_diff:.6} host_fallback_cosine={cosine:.6}"
        );
    }

    #[test]
    #[ignore = "requires leased CUDA and fully resident Inkling Mini GGUF"]
    fn unified_walk_rollback_and_cancellation_safety() {
        let path = std::env::var_os("FIFI_INKLING_MODEL_DIR").expect("set FIFI_INKLING_MODEL_DIR");
        let mut model = CpuForward::open(std::path::Path::new(&path), 256).unwrap();
        model.enable_cuda(0).unwrap();
        let vocab = model.spec.unpadded_vocab_size as u32;
        let tokens: Vec<u32> = (0..40)
            .map(|i| 1 + ((i as u32).wrapping_mul(2654435761) % (vocab - 2)))
            .collect();

        // Inject cancellation faults mid-attention, mid-MoE (banked pass 1), and at chunk end
        // under both U3b (device_conv=true) and U3a rollback (device_conv=false).
        let faults = [
            ("mid_attention_unbanked", (10, Half::Mixer, Stage::Apply)),
            ("mid_moe_banked_pass1", (25, Half::Forward, Stage::Branch)),
            ("chunk_boundary_coda", (47, Half::Forward, Stage::Apply)),
        ];
        for device_conv in [true, false] {
            model.reset();
            let mut pooled = None;
            let mut mlp_ws = resident_mlp::Workspace::default();
            // Establish a committed prefix and warm TokenWorkspace CUDA Graphs with a decode token.
            run_unified_chunk_with_streams(
                &mut model,
                &mut pooled,
                &mut mlp_ws,
                &tokens[..8],
                Some(device_conv),
                None,
            )
            .unwrap();
            let _ = model.token(tokens[8], true).unwrap().unwrap();
            assert!(
                model.resident_token.is_some(),
                "device_conv={device_conv}: TokenWorkspace CUDA graph must be warmed before fault injection"
            );
            let prefix = model.snapshot().unwrap();
            assert_eq!(prefix.position, 9);

            // Clean reference continuation after `prefix`.
            run_unified_chunk_with_streams(
                &mut model,
                &mut pooled,
                &mut mlp_ws,
                &tokens[9..25],
                Some(device_conv),
                None,
            )
            .unwrap();
            let ref_snap = model.snapshot().unwrap();
            let ref_logits = model.token(tokens[25], true).unwrap().unwrap();

            for (label, fault) in faults {
                model.restore(&prefix);
                assert_eq!(model.position(), prefix.position);
                assert!(!model.failed);
                let err = run_unified_chunk_with_streams(
                    &mut model,
                    &mut pooled,
                    &mut mlp_ws,
                    &tokens[9..25],
                    Some(device_conv),
                    Some(fault),
                );
                assert!(
                    err.is_err(),
                    "device_conv={device_conv} {label}: expected injected fault"
                );
                // Failed chunk must not publish partial state or advance position.
                assert!(
                    model.failed,
                    "device_conv={device_conv} {label}: failed flag must be latched"
                );
                assert_eq!(
                    model.position(),
                    prefix.position,
                    "device_conv={device_conv} {label}: position must not advance"
                );
                // Subsequent forward must be refused until restore/reset.
                assert!(
                    model.token(tokens[9], true).is_err(),
                    "device_conv={device_conv} {label}: failed sequence must refuse decode"
                );
                // Restore invalidates partial device K/V ring state and refreshes CUDA Graphs.
                model.restore(&prefix);
                assert!(!model.failed);
                assert_eq!(model.position(), prefix.position);
                // Retry the exact same chunk and decode continuation -> bitwise identical to reference!
                run_unified_chunk_with_streams(
                    &mut model,
                    &mut pooled,
                    &mut mlp_ws,
                    &tokens[9..25],
                    Some(device_conv),
                    None,
                )
                .unwrap();
                let recovered_snap = model.snapshot().unwrap();
                for (v, (actual, want)) in recovered_snap
                    .visits
                    .iter()
                    .zip(&ref_snap.visits)
                    .enumerate()
                {
                    actual.bitwise_eq(want).unwrap_or_else(|e| {
                        panic!("device_conv={device_conv} {label}: recovered visit {v} state mismatch: {e}")
                    });
                }
                let recovered_logits = model.token(tokens[25], true).unwrap().unwrap();
                assert!(
                    recovered_logits
                        .iter()
                        .zip(&ref_logits)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "device_conv={device_conv} {label}: recovered decode logits differed from clean reference"
                );
                eprintln!("Unified Walk rollback gate PASS: device_conv={device_conv} {label}");
            }
        }
    }
}
