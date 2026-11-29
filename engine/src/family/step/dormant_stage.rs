//! Shared KV-format-agnostic dormant block staging, adaptive top-K selection, and CUDA recall.
//!
//! Host builds compile and test [`dormant_recall_armed`], [`BlockPlaneLayout`], and
//! [`AdaptiveTopkPolicy`]. Under `native-cuda`, [`DormantRecallStage`] executes device-to-host
//! block demotion (parking verified bytes in [`ParkStore`] and optionally zeroing evicted device
//! ranges) and stream-ordered pinned host-to-device recall.

#[cfg(feature = "native-cuda")]
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::sync::OnceLock;

#[cfg(feature = "native-cuda")]
use sha2::{Digest, Sha256};

use crate::EngError;
use crate::family::kv_format::{KvFormat, KvRowShape};
#[cfg(feature = "native-cuda")]
use crate::family::parking::{
    PARK_FORMAT_VERSION, ParkIdentity, ParkKey, ParkProfile, ParkStore, ParkedPayload, StagingChunk,
};
#[cfg(feature = "native-cuda")]
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceEvent, DeviceStream, PinnedBuf};
#[cfg(feature = "native-cuda")]
use crate::sched::dormant_recall::{DormantBlockTracker, RecallPlan};

/// Content identifier of a parked KV block.
pub(crate) type ChunkId = [u8; 32];

#[cfg(feature = "native-cuda")]
const STAGE_CHUNK_BYTES: usize = 65_536;

/// Whether shared dormant KV block residency and recall is armed. Default off; read once.
pub(crate) fn dormant_recall_armed() -> bool {
    static ARMED: OnceLock<bool> = OnceLock::new();
    *ARMED.get_or_init(|| std::env::var("FIFI_KV_DORMANT_RECALL").as_deref() == Ok("1"))
}

/// Role of one contiguous device KV plane `[n_kv_head][capacity][cell_bytes]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlaneRole {
    KCodes,
    KScales,
    VCodes,
    VScales,
}

/// Per-plane byte geometry of one KV plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlaneSpec {
    pub(crate) role: PlaneRole,
    pub(crate) cell_bytes: usize,
    pub(crate) total_bytes: usize,
}

/// Unpacked `(plane_idx, head_idx, slice)` view inside a contiguous block payload.
pub(crate) type UnpackedSlice<'a> = (usize, usize, &'a [u8]);

/// Byte span of one `(plane, head)` slice for a single KV block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockSlice {
    pub(crate) plane_idx: usize,
    pub(crate) head_idx: usize,
    pub(crate) byte_offset: usize,
    pub(crate) byte_len: usize,
}

/// KV-format-agnostic byte layout of block-partitioned KV planes `[n_kv_head][capacity][cell_bytes]`.
///
/// Covers 2 planes (`[KCodes, VCodes]` for float formats), 3 planes (asymmetric float + quantized),
/// or 4 planes (`[KCodes, KScales, VCodes, VScales]` for quantized formats).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BlockPlaneLayout {
    k_format: KvFormat,
    v_format: KvFormat,
    shape: KvRowShape,
    capacity: usize,
    block_tokens: usize,
    planes: Vec<PlaneSpec>,
}

fn bad_request(detail: impl Into<String>) -> EngError {
    EngError::BadRequest(format!("dormant_stage: {}", detail.into()))
}

fn checked_mul_usize(a: usize, b: usize, what: &str) -> Result<usize, EngError> {
    a.checked_mul(b)
        .ok_or_else(|| bad_request(format!("{what} overflows usize")))
}

fn plane_cell_bytes(
    format: KvFormat,
    shape: KvRowShape,
    n_kv_head: usize,
) -> Result<(usize, usize), EngError> {
    let payload_row = usize::try_from(format.payload_bytes(shape)?)
        .map_err(|_| bad_request("payload bytes overflow usize"))?;
    let scale_row = usize::try_from(format.scale_bytes(shape)?)
        .map_err(|_| bad_request("scale bytes overflow usize"))?;
    if !payload_row.is_multiple_of(n_kv_head) || !scale_row.is_multiple_of(n_kv_head) {
        return Err(bad_request(
            "plane row bytes do not divide evenly across n_kv_head",
        ));
    }
    Ok((payload_row / n_kv_head, scale_row / n_kv_head))
}

fn push_plane(
    planes: &mut Vec<PlaneSpec>,
    role: PlaneRole,
    cell_bytes: usize,
    n_kv_head: usize,
    capacity: usize,
) -> Result<(), EngError> {
    let head_bytes = checked_mul_usize(capacity, cell_bytes, "plane head bytes")?;
    let total_bytes = checked_mul_usize(n_kv_head, head_bytes, "plane total bytes")?;
    planes.push(PlaneSpec {
        role,
        cell_bytes,
        total_bytes,
    });
    Ok(())
}

impl BlockPlaneLayout {
    /// Builds a validated layout for asymmetric or uniform `(k_format, v_format)`.
    pub(crate) fn new(
        k_format: KvFormat,
        v_format: KvFormat,
        shape: KvRowShape,
        capacity: usize,
        block_tokens: usize,
    ) -> Result<Self, EngError> {
        let n_kv_head =
            usize::try_from(shape.heads_kv).map_err(|_| bad_request("heads_kv overflows usize"))?;
        let head_dim =
            usize::try_from(shape.head_dim).map_err(|_| bad_request("head_dim overflows usize"))?;
        if n_kv_head == 0 || head_dim == 0 || capacity == 0 {
            return Err(bad_request(
                "n_kv_head, head_dim, and capacity must all be nonzero",
            ));
        }
        if block_tokens == 0 || !block_tokens.is_power_of_two() {
            return Err(bad_request(format!(
                "block_tokens ({block_tokens}) must be a positive power of two"
            )));
        }

        let (k_code_cell, k_scale_cell) = plane_cell_bytes(k_format, shape, n_kv_head)?;
        let (v_code_cell, v_scale_cell) = plane_cell_bytes(v_format, shape, n_kv_head)?;

        let mut planes = Vec::with_capacity(4);
        push_plane(
            &mut planes,
            PlaneRole::KCodes,
            k_code_cell,
            n_kv_head,
            capacity,
        )?;
        if k_scale_cell > 0 {
            push_plane(
                &mut planes,
                PlaneRole::KScales,
                k_scale_cell,
                n_kv_head,
                capacity,
            )?;
        }
        push_plane(
            &mut planes,
            PlaneRole::VCodes,
            v_code_cell,
            n_kv_head,
            capacity,
        )?;
        if v_scale_cell > 0 {
            push_plane(
                &mut planes,
                PlaneRole::VScales,
                v_scale_cell,
                n_kv_head,
                capacity,
            )?;
        }

        Ok(Self {
            k_format,
            v_format,
            shape,
            capacity,
            block_tokens,
            planes,
        })
    }

    /// Builds a validated layout where K and V share `format`.
    pub(crate) fn symmetric(
        format: KvFormat,
        shape: KvRowShape,
        capacity: usize,
        block_tokens: usize,
    ) -> Result<Self, EngError> {
        Self::new(format, format, shape, capacity, block_tokens)
    }

    pub(crate) fn k_format(&self) -> KvFormat {
        self.k_format
    }

    pub(crate) fn v_format(&self) -> KvFormat {
        self.v_format
    }

    pub(crate) fn shape(&self) -> KvRowShape {
        self.shape
    }

    pub(crate) fn n_kv_head(&self) -> usize {
        self.shape.heads_kv as usize
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    pub(crate) fn num_planes(&self) -> usize {
        self.planes.len()
    }

    pub(crate) fn planes(&self) -> &[PlaneSpec] {
        &self.planes
    }

    /// Total host payload bytes per token across all KV heads and planes.
    pub(crate) fn token_bytes(&self) -> usize {
        let per_head: usize = self.planes.iter().map(|p| p.cell_bytes).sum();
        per_head * self.n_kv_head()
    }

    /// Exact packed payload byte length for a block containing `valid_tokens`.
    pub(crate) fn block_payload_bytes(&self, valid_tokens: usize) -> Result<usize, EngError> {
        if valid_tokens > self.block_tokens {
            return Err(bad_request(format!(
                "valid_tokens ({valid_tokens}) exceeds block_tokens ({})",
                self.block_tokens
            )));
        }
        checked_mul_usize(valid_tokens, self.token_bytes(), "block payload bytes")
    }

    /// Computes exact `(plane_idx, head_idx, byte_offset, byte_len)` spans for `block_idx`.
    pub(crate) fn slice_ranges(
        &self,
        block_idx: usize,
        valid_tokens: usize,
    ) -> Result<Vec<BlockSlice>, EngError> {
        if valid_tokens == 0 || valid_tokens > self.block_tokens {
            return Err(bad_request(format!(
                "valid_tokens ({valid_tokens}) must be in 1..={}",
                self.block_tokens
            )));
        }
        let start_cell = checked_mul_usize(block_idx, self.block_tokens, "block start cell")?;
        let end_cell = start_cell
            .checked_add(valid_tokens)
            .ok_or_else(|| bad_request("block end cell overflows usize"))?;
        if end_cell > self.capacity {
            return Err(bad_request(format!(
                "block {block_idx} span [{start_cell}..{end_cell}) exceeds capacity {}",
                self.capacity
            )));
        }

        let n_kv_head = self.n_kv_head();
        let mut out = Vec::with_capacity(self.planes.len() * n_kv_head);
        for (plane_idx, plane) in self.planes.iter().enumerate() {
            let byte_len = checked_mul_usize(valid_tokens, plane.cell_bytes, "slice byte_len")?;
            for head_idx in 0..n_kv_head {
                let head_base = checked_mul_usize(head_idx, self.capacity, "head cell base")?;
                let cell_idx = head_base + start_cell;
                let byte_offset =
                    checked_mul_usize(cell_idx, plane.cell_bytes, "slice byte_offset")?;
                out.push(BlockSlice {
                    plane_idx,
                    head_idx,
                    byte_offset,
                    byte_len,
                });
            }
        }
        Ok(out)
    }

    /// Packs per-`(plane, head)` byte slices in layout order into one contiguous payload.
    pub(crate) fn pack_block_slices(
        &self,
        valid_tokens: usize,
        slices: &[&[u8]],
    ) -> Result<Vec<u8>, EngError> {
        if valid_tokens == 0 || valid_tokens > self.block_tokens {
            return Err(bad_request(format!(
                "valid_tokens ({valid_tokens}) must be in 1..={}",
                self.block_tokens
            )));
        }
        let n_kv_head = self.n_kv_head();
        let expected_slices = self.planes.len() * n_kv_head;
        if slices.len() != expected_slices {
            return Err(bad_request(format!(
                "expected {expected_slices} plane-head slices, got {}",
                slices.len()
            )));
        }
        let total = self.block_payload_bytes(valid_tokens)?;
        let mut out = Vec::with_capacity(total);
        let mut idx = 0;
        for plane in &self.planes {
            let expected_len = valid_tokens * plane.cell_bytes;
            for _head in 0..n_kv_head {
                let slice = slices[idx];
                if slice.len() != expected_len {
                    return Err(bad_request(format!(
                        "slice {idx} length ({}) does not match expected {expected_len}",
                        slice.len()
                    )));
                }
                out.extend_from_slice(slice);
                idx += 1;
            }
        }
        Ok(out)
    }

    /// Validates and splits a contiguous packed payload back into `(plane_idx, head_idx, slice)`.
    pub(crate) fn unpack_block_slices<'a>(
        &self,
        valid_tokens: usize,
        payload: &'a [u8],
    ) -> Result<Vec<UnpackedSlice<'a>>, EngError> {
        if valid_tokens == 0 || valid_tokens > self.block_tokens {
            return Err(bad_request(format!(
                "valid_tokens ({valid_tokens}) must be in 1..={}",
                self.block_tokens
            )));
        }
        let expected_total = self.block_payload_bytes(valid_tokens)?;
        if payload.len() != expected_total {
            return Err(bad_request(format!(
                "packed payload length ({}) does not match expected {expected_total}",
                payload.len()
            )));
        }
        let n_kv_head = self.n_kv_head();
        let mut out = Vec::with_capacity(self.planes.len() * n_kv_head);
        let mut offset = 0;
        for (plane_idx, plane) in self.planes.iter().enumerate() {
            let slice_len = valid_tokens * plane.cell_bytes;
            for head_idx in 0..n_kv_head {
                out.push((plane_idx, head_idx, &payload[offset..offset + slice_len]));
                offset += slice_len;
            }
        }
        Ok(out)
    }
}

/// Power-of-two ladder selector choosing the smallest `top_k` achieving `target_mass`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AdaptiveTopkPolicy {
    pub(crate) min_top_k: usize,
    pub(crate) max_top_k: usize,
    pub(crate) target_mass: f32,
    pub(crate) block_tokens: usize,
    pub(crate) sink: usize,
    pub(crate) recent: usize,
}

/// Output of [`AdaptiveTopkPolicy::select`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AdaptiveSelection {
    pub(crate) chosen_top_k: usize,
    pub(crate) captured_candidate_mass: f32,
    pub(crate) per_block_mass: Vec<f32>,
    pub(crate) selected_blocks: Vec<usize>,
}

impl AdaptiveTopkPolicy {
    /// Validates policy bounds and fails closed on invalid parameters.
    pub(crate) fn validate(&self) -> Result<(), EngError> {
        if self.min_top_k == 0 {
            return Err(bad_request("min_top_k must be nonzero"));
        }
        if self.min_top_k > self.max_top_k {
            return Err(bad_request(format!(
                "min_top_k ({}) exceeds max_top_k ({})",
                self.min_top_k, self.max_top_k
            )));
        }
        if !self.target_mass.is_finite() || self.target_mass <= 0.0 || self.target_mass > 1.0 {
            return Err(bad_request(format!(
                "target_mass ({}) must be finite in (0.0, 1.0]",
                self.target_mass
            )));
        }
        if self.block_tokens == 0 || !self.block_tokens.is_power_of_two() {
            return Err(bad_request(format!(
                "block_tokens ({}) must be a positive power of two",
                self.block_tokens
            )));
        }
        Ok(())
    }

    /// Evaluates per-head candidate relevance over `[sink .. visible_keys - recent)`,
    /// selects the smallest ladder `top_k` reaching `target_mass`, and aggregates block masses.
    pub(crate) fn select(
        &self,
        scores: &[f32],
        n_kv_head: usize,
        stride: usize,
        visible_keys: usize,
    ) -> Result<AdaptiveSelection, EngError> {
        self.validate()?;
        validate_select_inputs(self, scores, n_kv_head, stride, visible_keys)?;

        let cand_lo = self.sink;
        let cand_hi = visible_keys - self.recent;
        let candidate_len = cand_hi - cand_lo;
        let num_blocks = visible_keys.div_ceil(self.block_tokens);
        let mut per_block_f64 = vec![0.0_f64; num_blocks];
        let mut per_head_ranked: Vec<Vec<(usize, f64, f32)>> = Vec::with_capacity(n_kv_head);

        for kvh in 0..n_kv_head {
            let head_scores = &scores[kvh * stride..kvh * stride + visible_keys];
            validate_head_scores(kvh, head_scores, cand_lo, cand_hi)?;
            let probs = normalize_candidate_probs(&head_scores[cand_lo..cand_hi]);
            for (offset, &prob) in probs.iter().enumerate() {
                per_block_f64[(cand_lo + offset) / self.block_tokens] += prob / (n_kv_head as f64);
            }
            let mut ranked: Vec<(usize, f64, f32)> = probs
                .into_iter()
                .enumerate()
                .map(|(offset, prob)| (cand_lo + offset, prob, head_scores[cand_lo + offset]))
                .collect();
            ranked.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            per_head_ranked.push(ranked);
        }

        let (chosen_top_k, captured_candidate_mass) =
            pick_ladder_k(self, &per_head_ranked, candidate_len);

        let mut block_set = BTreeSet::new();
        for ranked in &per_head_ranked {
            for &(pos, _, _) in ranked.iter().take(chosen_top_k) {
                block_set.insert(pos / self.block_tokens);
            }
        }

        Ok(AdaptiveSelection {
            chosen_top_k,
            captured_candidate_mass,
            per_block_mass: per_block_f64.into_iter().map(|m| m as f32).collect(),
            selected_blocks: block_set.into_iter().collect(),
        })
    }
}

fn validate_select_inputs(
    policy: &AdaptiveTopkPolicy,
    scores: &[f32],
    n_kv_head: usize,
    stride: usize,
    visible_keys: usize,
) -> Result<(), EngError> {
    if n_kv_head == 0 {
        return Err(bad_request("n_kv_head must be nonzero"));
    }
    if stride < visible_keys {
        return Err(bad_request(format!(
            "stride ({stride}) is smaller than visible_keys ({visible_keys})"
        )));
    }
    let required = checked_mul_usize(n_kv_head, stride, "scores buffer length")?;
    if scores.len() < required {
        return Err(bad_request(format!(
            "scores slice length ({}) is smaller than required {required}",
            scores.len()
        )));
    }
    let protected = policy
        .sink
        .checked_add(policy.recent)
        .ok_or_else(|| bad_request("sink + recent overflows usize"))?;
    if visible_keys <= protected {
        return Err(bad_request(format!(
            "visible_keys ({visible_keys}) leaves no candidate beyond sink + recent ({protected})"
        )));
    }
    Ok(())
}

fn validate_head_scores(
    kvh: usize,
    head_scores: &[f32],
    cand_lo: usize,
    cand_hi: usize,
) -> Result<(), EngError> {
    for (pos, &val) in head_scores.iter().enumerate() {
        let in_cand = pos >= cand_lo && pos < cand_hi;
        if in_cand {
            if !val.is_finite() {
                return Err(bad_request(format!(
                    "non-finite candidate score at head {kvh} pos {pos}: {val}"
                )));
            }
        } else if val.is_nan() || val == f32::INFINITY {
            return Err(bad_request(format!(
                "invalid masked score at head {kvh} pos {pos}: {val}"
            )));
        }
    }
    Ok(())
}

/// Converts candidate scores to a probability distribution.
///
/// `sparse_score` outputs are already non-negative softmax masses (sum > 0 across lanes), so
/// non-negative vectors normalize directly; inputs containing negative logits use `softmax`.
fn normalize_candidate_probs(cand: &[f32]) -> Vec<f64> {
    let has_negative = cand.iter().any(|&v| v < 0.0);
    if !has_negative {
        let sum: f64 = cand.iter().map(|&v| f64::from(v)).sum();
        if sum > 0.0 {
            return cand.iter().map(|&v| f64::from(v) / sum).collect();
        }
        let uniform = 1.0 / (cand.len() as f64);
        return vec![uniform; cand.len()];
    }
    let max_val = cand.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f64> = cand
        .iter()
        .map(|&v| (f64::from(v) - f64::from(max_val)).exp())
        .collect();
    let sum: f64 = probs.iter().sum();
    if sum > 0.0 {
        for p in &mut probs {
            *p /= sum;
        }
    }
    probs
}

fn pick_ladder_k(
    policy: &AdaptiveTopkPolicy,
    per_head_ranked: &[Vec<(usize, f64, f32)>],
    candidate_len: usize,
) -> (usize, f32) {
    let k_cap = policy.max_top_k.min(candidate_len);
    let n_heads = per_head_ranked.len() as f64;
    let mut k = policy.min_top_k.min(k_cap);

    loop {
        let captured: f64 = per_head_ranked
            .iter()
            .map(|ranked| ranked.iter().take(k).map(|item| item.1).sum::<f64>())
            .sum::<f64>()
            / n_heads;
        let captured_f32 = (captured as f32).min(1.0);
        if captured_f32 >= policy.target_mass || k >= k_cap {
            return (k, captured_f32);
        }
        k = k.saturating_mul(2).min(k_cap);
    }
}

/// Execution counters returned by [`DormantRecallStage::execute_plan`].
#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StageStepStats {
    pub(crate) demoted_blocks: usize,
    pub(crate) promoted_blocks: usize,
    pub(crate) recalled_bytes: usize,
    pub(crate) stalled: bool,
}

/// CUDA-side dormant KV block eviction and stream-ordered recall staging runtime.
#[cfg(feature = "native-cuda")]
pub(crate) struct DormantRecallStage {
    tracker: DormantBlockTracker,
    store: ParkStore,
    layout: BlockPlaneLayout,
    entry_id: u64,
    parked: BTreeMap<usize, (ChunkId, usize)>,
    pinned: PinnedBuf,
    copy_stream: DeviceStream,
    sync_event: DeviceEvent,
}

#[cfg(feature = "native-cuda")]
impl DormantRecallStage {
    /// Creates a recall stage owning a dedicated copy stream, sync event, and pinned buffer.
    pub(crate) fn new(
        ctx: &CudaContext,
        tracker: DormantBlockTracker,
        layout: BlockPlaneLayout,
        park_budget_bytes: u64,
        entry_id: u64,
    ) -> Result<Self, EngError> {
        if tracker.config().block_tokens != layout.block_tokens() {
            return Err(bad_request(format!(
                "tracker block_tokens ({}) does not match layout block_tokens ({})",
                tracker.config().block_tokens,
                layout.block_tokens()
            )));
        }
        let initial_bytes = layout.block_payload_bytes(layout.block_tokens())?.max(1);
        let pinned = ctx.pinned_buf(initial_bytes)?;
        let copy_stream = ctx.stream()?;
        let sync_event = ctx.event()?;
        Ok(Self {
            tracker,
            store: ParkStore::new(park_budget_bytes),
            layout,
            entry_id,
            parked: BTreeMap::new(),
            pinned,
            copy_stream,
            sync_event,
        })
    }

    pub(crate) fn tracker(&self) -> &DormantBlockTracker {
        &self.tracker
    }

    pub(crate) fn tracker_mut(&mut self) -> &mut DormantBlockTracker {
        &mut self.tracker
    }

    pub(crate) fn layout(&self) -> &BlockPlaneLayout {
        &self.layout
    }

    pub(crate) fn parked(&self) -> &BTreeMap<usize, (ChunkId, usize)> {
        &self.parked
    }

    pub(crate) fn store_used_bytes(&self) -> u64 {
        self.store.used_bytes()
    }

    /// Reads all `(plane, head)` ranges of `block_idx` (`valid_tokens`) into host staging,
    /// verifies the chunk plan, parks the block in [`ParkStore`], and optionally zeros those exact
    /// device byte ranges on `compute_stream`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn demote_block(
        &mut self,
        ctx: &CudaContext,
        compute_stream: &DeviceStream,
        planes: &[&DeviceBuffer],
        block_idx: usize,
        valid_tokens: usize,
        chunk_id: ChunkId,
        zero_device_ranges: bool,
    ) -> Result<(), EngError> {
        self.validate_planes(planes)?;
        self.drain_pinned_if_pending()?;

        let slices = self.layout.slice_ranges(block_idx, valid_tokens)?;
        let total_bytes = self.layout.block_payload_bytes(valid_tokens)?;
        if self.pinned.len() < total_bytes {
            self.pinned = ctx.pinned_buf(total_bytes)?;
        }

        compute_stream.record(&self.sync_event)?;
        self.copy_stream.wait(&self.sync_event)?;

        let mut pinned_off = 0;
        for slice in &slices {
            let src = planes[slice.plane_idx].range(slice.byte_offset, slice.byte_len)?;
            ctx.copy_to_pinned(&self.copy_stream, src, &mut self.pinned, pinned_off)?;
            pinned_off += slice.byte_len;
        }
        self.copy_stream.record(&self.sync_event)?;
        self.pinned.wait(&self.sync_event)?;

        let mut raw_bytes = vec![0u8; total_bytes];
        self.pinned.read(0, &mut raw_bytes)?;
        let payload = build_verified_payload(raw_bytes)?;
        let key = block_park_key(
            self.entry_id,
            block_idx,
            chunk_id,
            &self.layout,
            valid_tokens,
        )?;
        if !self.store.park(key, payload) {
            return Err(EngError::MemoryPlan(format!(
                "dormant_stage: ParkStore refused block {block_idx} ({total_bytes} B)"
            )));
        }
        self.parked.insert(block_idx, (chunk_id, valid_tokens));

        if zero_device_ranges {
            zero_block_slices(compute_stream, planes, &slices)?;
        }
        Ok(())
    }

    /// Executes `plan.demotions` and `plan.promotions` against device KV `planes`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_plan(
        &mut self,
        ctx: &CudaContext,
        compute_stream: &DeviceStream,
        planes: &[&DeviceBuffer],
        committed_tokens: usize,
        plan: &RecallPlan,
        zero_device_ranges: bool,
        force_wait: bool,
    ) -> Result<StageStepStats, EngError> {
        self.validate_planes(planes)?;
        self.drain_pinned_if_pending()?;

        let mut stats = StageStepStats::default();
        for &(block_idx, chunk_id) in &plan.demotions {
            let valid_tokens =
                valid_tokens_for(block_idx, committed_tokens, self.layout.block_tokens())?;
            if self.try_reuse_parked(
                compute_stream,
                planes,
                block_idx,
                valid_tokens,
                chunk_id,
                zero_device_ranges,
            )? {
                stats.demoted_blocks += 1;
                continue;
            }
            self.demote_block(
                ctx,
                compute_stream,
                planes,
                block_idx,
                valid_tokens,
                chunk_id,
                zero_device_ranges,
            )?;
            stats.demoted_blocks += 1;
        }

        if plan.promotions.is_empty() {
            return Ok(stats);
        }

        let restored = self.restore_promoted_payloads(&plan.promotions)?;
        let total_recall_bytes: usize = restored.iter().map(|r| r.payload.len()).sum();
        if self.pinned.len() < total_recall_bytes {
            self.pinned = ctx.pinned_buf(total_recall_bytes)?;
        }

        let mut pinned_off = 0;
        for entry in &restored {
            self.pinned.write(pinned_off, &entry.payload)?;
            pinned_off += entry.payload.len();
        }
        let mut pinned_off = 0;
        for entry in &restored {
            let mut slice_off = pinned_off;
            for slice in &entry.slices {
                let dst = planes[slice.plane_idx].range(slice.byte_offset, slice.byte_len)?;
                ctx.copy_from_pinned(&self.copy_stream, &mut self.pinned, slice_off, dst)?;
                slice_off += slice.byte_len;
            }
            pinned_off += entry.payload.len();
        }
        self.copy_stream.record(&self.sync_event)?;

        let stalled = plan.stall_for_recall || force_wait;
        if stalled {
            compute_stream.wait(&self.sync_event)?;
            self.pinned.wait(&self.sync_event)?;
        }

        stats.promoted_blocks = restored.len();
        stats.recalled_bytes = total_recall_bytes;
        stats.stalled = stalled;
        Ok(stats)
    }

    fn validate_planes(&self, planes: &[&DeviceBuffer]) -> Result<(), EngError> {
        if planes.len() != self.layout.num_planes() {
            return Err(bad_request(format!(
                "expected {} device planes, got {}",
                self.layout.num_planes(),
                planes.len()
            )));
        }
        for (idx, (buf, spec)) in planes.iter().zip(self.layout.planes()).enumerate() {
            if buf.bytes() < spec.total_bytes {
                return Err(bad_request(format!(
                    "device plane {idx} has {} B, below required {} B",
                    buf.bytes(),
                    spec.total_bytes
                )));
            }
        }
        Ok(())
    }

    fn drain_pinned_if_pending(&mut self) -> Result<(), EngError> {
        if self.pinned.pending_stream().is_some() {
            self.pinned.wait(&self.sync_event)?;
        }
        Ok(())
    }

    fn try_reuse_parked(
        &mut self,
        compute_stream: &DeviceStream,
        planes: &[&DeviceBuffer],
        block_idx: usize,
        valid_tokens: usize,
        chunk_id: ChunkId,
        zero_device_ranges: bool,
    ) -> Result<bool, EngError> {
        let Some(&(prev_id, prev_tokens)) = self.parked.get(&block_idx) else {
            return Ok(false);
        };
        let full_tokens = self.layout.block_tokens();
        if prev_id != chunk_id || prev_tokens != full_tokens || valid_tokens != full_tokens {
            return Ok(false);
        }
        let key = block_park_key(self.entry_id, block_idx, prev_id, &self.layout, prev_tokens)?;
        if self.store.restore(&key.tokens, &key.identity).is_none() {
            return Ok(false);
        }
        if zero_device_ranges {
            let slices = self.layout.slice_ranges(block_idx, valid_tokens)?;
            zero_block_slices(compute_stream, planes, &slices)?;
        }
        Ok(true)
    }

    fn restore_promoted_payloads(
        &mut self,
        promotions: &[(usize, ChunkId)],
    ) -> Result<Vec<RestoredBlock>, EngError> {
        let mut out = Vec::with_capacity(promotions.len());
        for &(block_idx, chunk_id) in promotions {
            let &(parked_id, valid_tokens) = self.parked.get(&block_idx).ok_or_else(|| {
                EngError::Checkpoint(format!(
                    "dormant_stage: promoted block {block_idx} is missing from parked table"
                ))
            })?;
            if parked_id != chunk_id {
                return Err(EngError::Checkpoint(format!(
                    "dormant_stage: chunk id mismatch on promoted block {block_idx}"
                )));
            }
            let key = block_park_key(
                self.entry_id,
                block_idx,
                chunk_id,
                &self.layout,
                valid_tokens,
            )?;
            let (_, payload) = self
                .store
                .restore(&key.tokens, &key.identity)
                .ok_or_else(|| {
                    EngError::Checkpoint(format!(
                        "dormant_stage: parked payload missing for promoted block {block_idx}"
                    ))
                })?;
            verify_payload_digest(&payload)?;
            let _ = self
                .layout
                .unpack_block_slices(valid_tokens, &payload.kv_rows)?;
            let slices = self.layout.slice_ranges(block_idx, valid_tokens)?;
            out.push(RestoredBlock {
                slices,
                payload: payload.kv_rows,
            });
        }
        Ok(out)
    }
}

#[cfg(feature = "native-cuda")]
struct RestoredBlock {
    slices: Vec<BlockSlice>,
    payload: Vec<u8>,
}

#[cfg(feature = "native-cuda")]
fn valid_tokens_for(
    block_idx: usize,
    committed_tokens: usize,
    block_tokens: usize,
) -> Result<usize, EngError> {
    let start = checked_mul_usize(block_idx, block_tokens, "block start token")?;
    if start >= committed_tokens {
        return Err(bad_request(format!(
            "block {block_idx} start ({start}) exceeds committed_tokens ({committed_tokens})"
        )));
    }
    Ok((committed_tokens - start).min(block_tokens))
}

#[cfg(feature = "native-cuda")]
fn zero_block_slices(
    compute_stream: &DeviceStream,
    planes: &[&DeviceBuffer],
    slices: &[BlockSlice],
) -> Result<(), EngError> {
    for slice in slices {
        planes[slice.plane_idx].zero_at(compute_stream, slice.byte_offset, slice.byte_len)?;
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn build_verified_payload(kv_rows: Vec<u8>) -> Result<ParkedPayload, EngError> {
    let digest = Sha256::digest(&kv_rows);
    let candidate = ParkedPayload {
        state: digest.to_vec(),
        kv_rows,
    };
    let stage_bytes = candidate.kv_rows.len().clamp(1, STAGE_CHUNK_BYTES);
    let chunks: Vec<StagingChunk> = candidate.staging_chunks(stage_bytes)?;
    let refs: Vec<(StagingChunk, &[u8])> = chunks
        .iter()
        .map(|&chunk| {
            let src = match chunk.region {
                crate::family::parking::StagingRegion::State => &candidate.state,
                crate::family::parking::StagingRegion::KvRows => &candidate.kv_rows,
            };
            (chunk, &src[chunk.src_offset..chunk.src_offset + chunk.len])
        })
        .collect();
    ParkedPayload::reassemble_from_chunks(candidate.state.len(), candidate.kv_rows.len(), &refs)
}

#[cfg(feature = "native-cuda")]
fn verify_payload_digest(payload: &ParkedPayload) -> Result<(), EngError> {
    let expected = Sha256::digest(&payload.kv_rows);
    if payload.state.as_slice() != expected.as_slice() {
        return Err(EngError::Checkpoint(
            "dormant_stage: restored block payload failed sha256 verification".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn format_tag(fmt: KvFormat) -> [u8; 9] {
    let mut out = [0u8; 9];
    match fmt {
        KvFormat::F16 => out[0] = 1,
        KvFormat::F32 => out[0] = 2,
        KvFormat::Bf16 => out[0] = 3,
        KvFormat::Int8 { group, scale_bytes } => {
            out[0] = 4;
            out[1..5].copy_from_slice(&group.to_le_bytes());
            out[5..9].copy_from_slice(&scale_bytes.to_le_bytes());
        }
        KvFormat::Int4 { group, scale_bytes } => {
            out[0] = 5;
            out[1..5].copy_from_slice(&group.to_le_bytes());
            out[5..9].copy_from_slice(&scale_bytes.to_le_bytes());
        }
        KvFormat::Affine8 { group, param_bytes } => {
            out[0] = 6;
            out[1..5].copy_from_slice(&group.to_le_bytes());
            out[5..9].copy_from_slice(&param_bytes.to_le_bytes());
        }
    }
    out
}

#[cfg(feature = "native-cuda")]
fn profile_for(k_format: KvFormat, v_format: KvFormat) -> ParkProfile {
    match (k_format, v_format) {
        (
            KvFormat::F16 | KvFormat::Bf16 | KvFormat::F32,
            KvFormat::F16 | KvFormat::Bf16 | KvFormat::F32,
        ) => ParkProfile::F16,
        (
            KvFormat::Int8 { .. } | KvFormat::Int4 { .. } | KvFormat::Affine8 { .. },
            KvFormat::Int8 { .. } | KvFormat::Int4 { .. } | KvFormat::Affine8 { .. },
        ) => ParkProfile::Q8,
        _ => ParkProfile::AsymmetricQ8KF16,
    }
}

#[cfg(feature = "native-cuda")]
fn block_park_key(
    entry_id: u64,
    block_idx: usize,
    chunk_id: ChunkId,
    layout: &BlockPlaneLayout,
    valid_tokens: usize,
) -> Result<ParkKey, EngError> {
    let block_u32 = u32::try_from(block_idx).map_err(|_| bad_request("block_idx overflows u32"))?;
    let mut tmpl_hasher = Sha256::new();
    tmpl_hasher.update(b"fifi-dormant-block-v1");
    tmpl_hasher.update(entry_id.to_le_bytes());
    tmpl_hasher.update((block_idx as u64).to_le_bytes());
    tmpl_hasher.update((valid_tokens as u64).to_le_bytes());
    let template: [u8; 32] = tmpl_hasher.finalize().into();

    let mut cfg_hasher = Sha256::new();
    cfg_hasher.update(format_tag(layout.k_format()));
    cfg_hasher.update(format_tag(layout.v_format()));
    cfg_hasher.update(layout.shape().heads_kv.to_le_bytes());
    cfg_hasher.update(layout.shape().head_dim.to_le_bytes());
    cfg_hasher.update((layout.capacity() as u64).to_le_bytes());
    cfg_hasher.update((layout.block_tokens() as u64).to_le_bytes());
    let cache_config: [u8; 32] = cfg_hasher.finalize().into();

    Ok(ParkKey {
        identity: ParkIdentity {
            model: chunk_id,
            template,
            cache_config,
            format: PARK_FORMAT_VERSION,
            profile: profile_for(layout.k_format(), layout.v_format()),
            images: Vec::new(),
        },
        tokens: vec![block_u32],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> KvRowShape {
        KvRowShape {
            heads_kv: 2,
            head_dim: 256,
        }
    }

    #[test]
    fn default_off_without_env() {
        assert_eq!(
            std::env::var("FIFI_KV_DORMANT_RECALL"),
            Err(std::env::VarError::NotPresent)
        );
        assert!(!dormant_recall_armed());
    }

    #[test]
    fn block_plane_layout_exact_bytes_and_slice_offsets_across_formats() {
        let int8_g32 = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        let int4_g32 = KvFormat::Int4 {
            group: 32,
            scale_bytes: 2,
        };

        let f16 = BlockPlaneLayout::symmetric(KvFormat::F16, shape(), 4096, 128).unwrap();
        assert_eq!(f16.num_planes(), 2);
        assert_eq!(f16.token_bytes(), 2_048);
        assert_eq!(f16.block_payload_bytes(128).unwrap(), 262_144);

        let bf16 = BlockPlaneLayout::symmetric(KvFormat::Bf16, shape(), 4096, 128).unwrap();
        assert_eq!(bf16.num_planes(), 2);
        assert_eq!(bf16.token_bytes(), 2_048);
        assert_eq!(bf16.block_payload_bytes(128).unwrap(), 262_144);

        let asym_f16_q8 =
            BlockPlaneLayout::new(KvFormat::F16, int8_g32, shape(), 4096, 128).unwrap();
        assert_eq!(asym_f16_q8.num_planes(), 3);
        assert_eq!(asym_f16_q8.token_bytes(), 1_568);
        assert_eq!(asym_f16_q8.block_payload_bytes(128).unwrap(), 200_704);

        let q8 = BlockPlaneLayout::symmetric(int8_g32, shape(), 4096, 128).unwrap();
        assert_eq!(q8.num_planes(), 4);
        assert_eq!(q8.token_bytes(), 1_088);
        assert_eq!(q8.block_payload_bytes(128).unwrap(), 139_264);

        let q4 = BlockPlaneLayout::symmetric(int4_g32, shape(), 4096, 128).unwrap();
        assert_eq!(q4.num_planes(), 4);
        assert_eq!(q4.token_bytes(), 576);
        assert_eq!(q4.block_payload_bytes(128).unwrap(), 73_728);

        let asym_q8_q4 = BlockPlaneLayout::new(int8_g32, int4_g32, shape(), 4096, 128).unwrap();
        assert_eq!(asym_q8_q4.num_planes(), 4);
        assert_eq!(asym_q8_q4.token_bytes(), 832);
        assert_eq!(asym_q8_q4.block_payload_bytes(128).unwrap(), 106_496);

        let slices = q8.slice_ranges(8, 128).unwrap();
        assert_eq!(slices.len(), 8);
        assert_eq!(
            slices[0],
            BlockSlice {
                plane_idx: 0,
                head_idx: 0,
                byte_offset: 1024 * 256,
                byte_len: 128 * 256,
            }
        );
        assert_eq!(
            slices[1],
            BlockSlice {
                plane_idx: 0,
                head_idx: 1,
                byte_offset: (4096 + 1024) * 256,
                byte_len: 128 * 256,
            }
        );
        assert_eq!(
            slices[2],
            BlockSlice {
                plane_idx: 1,
                head_idx: 0,
                byte_offset: 1024 * 16,
                byte_len: 128 * 16,
            }
        );

        // Pack/unpack deterministic round-trip and length refusal.
        let mut owned_slices = Vec::with_capacity(slices.len());
        for (idx, s) in slices.iter().enumerate() {
            owned_slices.push(vec![(idx + 1) as u8; s.byte_len]);
        }
        let slice_refs: Vec<&[u8]> = owned_slices.iter().map(Vec::as_slice).collect();
        let packed = q8.pack_block_slices(128, &slice_refs).unwrap();
        assert_eq!(packed.len(), 139_264);
        let unpacked = q8.unpack_block_slices(128, &packed).unwrap();
        assert_eq!(unpacked.len(), 8);
        for (idx, (p, h, bytes)) in unpacked.iter().enumerate() {
            assert_eq!(*p, slices[idx].plane_idx);
            assert_eq!(*h, slices[idx].head_idx);
            assert_eq!(*bytes, slice_refs[idx]);
        }
        assert!(
            q8.unpack_block_slices(128, &packed[..packed.len() - 1])
                .is_err()
        );
    }

    #[test]
    fn block_plane_layout_refuses_invalid_inputs_fail_closed() {
        let int8_g32 = KvFormat::Int8 {
            group: 32,
            scale_bytes: 2,
        };
        assert!(matches!(
            BlockPlaneLayout::symmetric(
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 0,
                    head_dim: 256
                },
                1024,
                128
            ),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            BlockPlaneLayout::symmetric(
                KvFormat::F16,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 0
                },
                1024,
                128
            ),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            BlockPlaneLayout::symmetric(KvFormat::F16, shape(), 0, 128),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            BlockPlaneLayout::symmetric(KvFormat::F16, shape(), 1024, 0),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            BlockPlaneLayout::symmetric(KvFormat::F16, shape(), 1024, 96),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            BlockPlaneLayout::symmetric(
                int8_g32,
                KvRowShape {
                    heads_kv: 2,
                    head_dim: 250
                },
                1024,
                128
            ),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn adaptive_topk_policy_needle_diffuse_sentinels_and_refusals() {
        let policy = AdaptiveTopkPolicy {
            min_top_k: 128,
            max_top_k: 1024,
            target_mass: 0.95,
            block_tokens: 128,
            sink: 4,
            recent: 64,
        };
        let n_kv_head = 2;
        let stride = 4096;
        let visible_keys = 4096;

        // Sharp needle in block 8 (tokens 1024..1152), -inf in sink and recent slots.
        let mut needle_scores = vec![1e-6_f32; n_kv_head * stride];
        for h in 0..n_kv_head {
            let row = &mut needle_scores[h * stride..h * stride + visible_keys];
            for slot in &mut row[..policy.sink] {
                *slot = f32::NEG_INFINITY;
            }
            for slot in &mut row[visible_keys - policy.recent..] {
                *slot = f32::NEG_INFINITY;
            }
            for slot in &mut row[1024..1152] {
                *slot = 1.0;
            }
        }
        let needle_sel = policy
            .select(&needle_scores, n_kv_head, stride, visible_keys)
            .unwrap();
        assert_eq!(needle_sel.chosen_top_k, 128);
        assert!(
            needle_sel.captured_candidate_mass > 0.99,
            "got {}",
            needle_sel.captured_candidate_mass
        );
        assert_eq!(needle_sel.selected_blocks, vec![8]);
        assert_eq!(needle_sel.per_block_mass.len(), 32);
        assert!(needle_sel.per_block_mass[8] > 0.99);

        // Diffuse candidate distribution over 768 tokens requires top_k=512 or 1024 to hit 0.95.
        let mut diffuse_scores = vec![0.0_f32; n_kv_head * stride];
        for h in 0..n_kv_head {
            let row = &mut diffuse_scores[h * stride..h * stride + visible_keys];
            for slot in &mut row[..policy.sink] {
                *slot = f32::NEG_INFINITY;
            }
            for slot in &mut row[visible_keys - policy.recent..] {
                *slot = f32::NEG_INFINITY;
            }
            for slot in &mut row[512..1280] {
                *slot = 1.0;
            }
        }
        let diffuse_sel = policy
            .select(&diffuse_scores, n_kv_head, stride, visible_keys)
            .unwrap();
        assert_eq!(diffuse_sel.chosen_top_k, 1024);
        assert!(diffuse_sel.captured_candidate_mass >= 0.95);

        // 530-token high band out of uniform background hits 0.95 at 512.
        let mut mid_scores = vec![0.0_f32; n_kv_head * stride];
        for h in 0..n_kv_head {
            let row = &mut mid_scores[h * stride..h * stride + visible_keys];
            for slot in &mut row[512..1042] {
                *slot = 1.0;
            }
        }
        let mid_sel = policy
            .select(&mid_scores, n_kv_head, stride, visible_keys)
            .unwrap();
        assert_eq!(mid_sel.chosen_top_k, 512);
        assert!(mid_sel.captured_candidate_mass >= 0.95);

        // Refuses NaN, +inf, -inf in candidate band, and invalid bounds fail-closed.
        let mut nan_scores = needle_scores.clone();
        nan_scores[100] = f32::NAN;
        assert!(matches!(
            policy.select(&nan_scores, n_kv_head, stride, visible_keys),
            Err(EngError::BadRequest(_))
        ));
        let mut pos_inf = needle_scores.clone();
        pos_inf[0] = f32::INFINITY;
        assert!(matches!(
            policy.select(&pos_inf, n_kv_head, stride, visible_keys),
            Err(EngError::BadRequest(_))
        ));
        let mut neg_inf_cand = needle_scores.clone();
        neg_inf_cand[200] = f32::NEG_INFINITY;
        assert!(matches!(
            policy.select(&neg_inf_cand, n_kv_head, stride, visible_keys),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            policy.select(&needle_scores[..100], n_kv_head, stride, visible_keys),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            policy.select(&needle_scores, n_kv_head, stride, 68),
            Err(EngError::BadRequest(_))
        ));

        let bad_policies = [
            AdaptiveTopkPolicy {
                min_top_k: 0,
                ..policy
            },
            AdaptiveTopkPolicy {
                min_top_k: 2048,
                max_top_k: 1024,
                ..policy
            },
            AdaptiveTopkPolicy {
                target_mass: 0.0,
                ..policy
            },
            AdaptiveTopkPolicy {
                target_mass: 1.05,
                ..policy
            },
            AdaptiveTopkPolicy {
                target_mass: f32::NAN,
                ..policy
            },
            AdaptiveTopkPolicy {
                block_tokens: 96,
                ..policy
            },
        ];
        for bad in bad_policies {
            assert!(matches!(bad.validate(), Err(EngError::BadRequest(_))));
        }
    }
}

#[cfg(all(test, feature = "native-cuda"))]
mod cuda_tests {
    use super::*;
    use crate::kernels::cuda::device_present;
    use crate::kernels::cuda::resident::kv8_append::{Kv8CodeScale, Kv8Data, Kv8Shape};
    use crate::kernels::cuda::resident::sparse_decode::{
        SparseDecodeData, SparseDecodeShape, status_refused,
    };
    use crate::kernels::cuda::resident::sparse_score::{SparseScoreData, SparseScoreShape};
    use crate::kernels::cuda::resident::sparse_sketch::{SparseSketchData, SparseSketchShape};
    use crate::kernels::cuda::resident::sparse_topk::{SparseTopkData, SparseTopkShape};
    use crate::kernels::cuda::resident::step_params::{OFFSET_POS, OFFSET_STATUS, StepParams};
    use crate::sched::dormant_recall::{BlockResidency, DormantBlockConfig};

    struct SplitRng(u64);

    impl SplitRng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn signed(&mut self) -> f32 {
            let unit = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
            unit * 2.0 - 1.0
        }
    }

    fn le_f32(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn from_le_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn normalize(v: &mut [f32]) {
        let norm = v
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            let inv = (1.0 / norm) as f32;
            for x in v.iter_mut() {
                *x *= inv;
            }
        }
    }

    fn orthonormal_basis(heads_kv: usize, rank: usize, head_dim: usize) -> Vec<f32> {
        let mut rng = SplitRng::new(0x5eed_ba51_5002);
        let mut basis = vec![0.0_f32; heads_kv * rank * head_dim];
        for h in 0..heads_kv {
            let head_off = h * rank * head_dim;
            for r in 0..rank {
                let mut row: Vec<f64> = (0..head_dim).map(|_| f64::from(rng.signed())).collect();
                for prev in 0..r {
                    let prev_slice =
                        &basis[head_off + prev * head_dim..head_off + (prev + 1) * head_dim];
                    let dot: f64 = row
                        .iter()
                        .zip(prev_slice)
                        .map(|(&a, &b)| a * f64::from(b))
                        .sum();
                    for (a, &b) in row.iter_mut().zip(prev_slice) {
                        *a -= dot * f64::from(b);
                    }
                }
                let norm = row.iter().map(|&a| a * a).sum::<f64>().sqrt();
                let dst = &mut basis[head_off + r * head_dim..head_off + (r + 1) * head_dim];
                for (d, &a) in dst.iter_mut().zip(&row) {
                    *d = (a / norm) as f32;
                }
            }
        }
        basis
    }

    fn topic_vector(
        basis: &[f32],
        kvh: usize,
        rank: usize,
        head_dim: usize,
        r0: usize,
        r1: usize,
    ) -> Vec<f32> {
        let head_off = kvh * rank * head_dim;
        let mut out = vec![0.0_f32; head_dim];
        for d in 0..head_dim {
            out[d] = 0.8 * basis[head_off + r0 * head_dim + d]
                + 0.6 * basis[head_off + r1 * head_dim + d];
        }
        normalize(&mut out);
        out
    }

    fn make_query(
        dirs: &[Vec<f32>],
        heads_q: usize,
        heads_kv: usize,
        head_dim: usize,
        q_norm: f32,
        seed: u64,
    ) -> Vec<f32> {
        let mut qrng = SplitRng::new(seed);
        let group = heads_q / heads_kv;
        let mut q = vec![0.0_f32; heads_q * head_dim];
        for h in 0..heads_q {
            let kvh = h / group;
            let dst = &mut q[h * head_dim..(h + 1) * head_dim];
            for d in 0..head_dim {
                dst[d] = dirs[kvh][d] + 0.04 * qrng.signed();
            }
            normalize(dst);
            for slot in dst.iter_mut() {
                *slot *= q_norm;
            }
        }
        q
    }

    fn chunk_id_of(block: usize) -> ChunkId {
        let mut id = [0u8; 32];
        id[..8].copy_from_slice(&(block as u64).to_le_bytes());
        id[8] = 0x5D;
        id
    }

    #[test]
    fn dormant_stage_evicts_zeros_and_recalls_bit_exact_sparse_decode() {
        if !device_present(
            "dormant_stage::dormant_stage_evicts_zeros_and_recalls_bit_exact_sparse_decode",
        ) {
            return;
        }
        const N: usize = 4_096;
        const HEADS_Q: usize = 16;
        const HEADS_KV: usize = 2;
        const HEAD_DIM: usize = 256;
        const RANK: usize = 16;
        const SINK: usize = 4;
        const RECENT: usize = 64;
        const BLOCK_TOKENS: usize = 128;
        const NEEDLE_BLOCK: usize = 8;
        const CHUNK_ROWS: usize = 1_024;
        let scale = 1.0_f32 / (HEAD_DIM as f32).sqrt();

        let basis = orthonormal_basis(HEADS_KV, RANK, HEAD_DIM);
        let mut rng = SplitRng::new(0x2468_1357_abcd_0008);
        let mut k_host = vec![0.0_f32; N * HEADS_KV * HEAD_DIM];
        let mut v_host = vec![0.0_f32; N * HEADS_KV * HEAD_DIM];
        let mut needle_dirs = Vec::with_capacity(HEADS_KV);
        let mut recent_topic_dirs = Vec::with_capacity(HEADS_KV);
        for kvh in 0..HEADS_KV {
            needle_dirs.push(topic_vector(&basis, kvh, RANK, HEAD_DIM, 12, 13));
            recent_topic_dirs.push(topic_vector(&basis, kvh, RANK, HEAD_DIM, 10, 11));
        }

        for pos in 0..N {
            let block = pos / BLOCK_TOKENS;
            for kvh in 0..HEADS_KV {
                let (signal, sig_weight, v_tag) = if block == NEEDLE_BLOCK {
                    (&needle_dirs[kvh], 0.94_f32, 1.5_f32)
                } else if block >= 28 {
                    let w = if block >= 30 { 0.94_f32 } else { 0.78_f32 };
                    (&recent_topic_dirs[kvh], w, -1.2_f32)
                } else {
                    let topic = block % 5;
                    let r0 = (topic * 2) % 10;
                    let r1 = (r0 + 1) % 10;
                    let tmp = topic_vector(&basis, kvh, RANK, HEAD_DIM, r0, r1);
                    let noise_weight = (1.0 - 0.84_f32 * 0.84_f32).sqrt();
                    let mut noise = vec![0.0_f32; HEAD_DIM];
                    for n in &mut noise {
                        *n = rng.signed();
                    }
                    normalize(&mut noise);
                    let row = &mut k_host[(pos * HEADS_KV + kvh) * HEAD_DIM..][..HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        row[d] = 0.84 * tmp[d] + noise_weight * noise[d];
                    }
                    normalize(row);
                    let vrow = &mut v_host[(pos * HEADS_KV + kvh) * HEAD_DIM..][..HEAD_DIM];
                    for (d, slot) in vrow.iter_mut().enumerate() {
                        let phase = ((topic + 1) as f32) * 0.15 + (d as f32) * 0.03;
                        *slot = 0.3 * phase.sin() + 0.05 * rng.signed();
                    }
                    continue;
                };

                let noise_weight = (1.0 - sig_weight * sig_weight).sqrt();
                let mut noise = vec![0.0_f32; HEAD_DIM];
                for n in &mut noise {
                    *n = rng.signed();
                }
                normalize(&mut noise);
                let row = &mut k_host[(pos * HEADS_KV + kvh) * HEAD_DIM..][..HEAD_DIM];
                for d in 0..HEAD_DIM {
                    row[d] = sig_weight * signal[d] + noise_weight * noise[d];
                }
                normalize(row);
                let vrow = &mut v_host[(pos * HEADS_KV + kvh) * HEAD_DIM..][..HEAD_DIM];
                for (d, slot) in vrow.iter_mut().enumerate() {
                    let sign = if d % 2 == 0 { 1.0 } else { -1.0 };
                    *slot = v_tag * sign * (0.25 + ((d % 16) as f32) * 0.02) + 0.04 * rng.signed();
                }
            }
        }

        let needle_q = make_query(
            &needle_dirs,
            HEADS_Q,
            HEADS_KV,
            HEAD_DIM,
            192.0,
            0xaaaa_0008,
        );
        let ctx = CudaContext::new().expect("cuda context");
        let compute_stream = ctx.stream().expect("compute stream");

        let code_bytes = HEADS_KV * N * HEAD_DIM;
        let scale_bytes = HEADS_KV * N * (HEAD_DIM / 32) * 2;
        let sketch_bytes = HEADS_KV * N * RANK * 2;
        let score_bytes = HEADS_KV * N * 4;
        let chunk_f32_bytes = CHUNK_ROWS * HEADS_KV * HEAD_DIM * 4;
        let q_bytes = HEADS_Q * HEAD_DIM * 4;

        let k_codes = ctx.allocate(code_bytes).unwrap();
        let k_scales = ctx.allocate(scale_bytes).unwrap();
        let v_codes = ctx.allocate(code_bytes).unwrap();
        let v_scales = ctx.allocate(scale_bytes).unwrap();
        let sketch = ctx.allocate(sketch_bytes).unwrap();
        let scores = ctx.allocate(score_bytes).unwrap();
        let k_stage = ctx.allocate(chunk_f32_bytes).unwrap();
        let v_stage = ctx.allocate(chunk_f32_bytes).unwrap();
        let basis_buf = ctx.upload(&le_f32(&basis)).unwrap();
        let q_buf = ctx.allocate(q_bytes).unwrap();
        let out_sparse_buf = ctx.allocate(q_bytes).unwrap();
        let indices_buf = ctx.allocate(HEADS_KV * (1024 + SINK + RECENT) * 4).unwrap();
        let counts_buf = ctx.allocate(HEADS_KV * 4).unwrap();
        let params_buf = ctx
            .allocate(crate::kernels::cuda::resident::step_params::STEP_PARAMS_BYTES)
            .unwrap();
        let step_params = StepParams::new(0, (N - 1) as i32).unwrap();

        for pos0 in (0..N).step_by(CHUNK_ROWS) {
            let elem_off = pos0 * HEADS_KV * HEAD_DIM;
            let elem_len = CHUNK_ROWS * HEADS_KV * HEAD_DIM;
            k_stage
                .write_at(
                    &compute_stream,
                    0,
                    &le_f32(&k_host[elem_off..elem_off + elem_len]),
                )
                .unwrap();
            v_stage
                .write_at(
                    &compute_stream,
                    0,
                    &le_f32(&v_host[elem_off..elem_off + elem_len]),
                )
                .unwrap();
            ctx.kv8_chunk(
                &compute_stream,
                Kv8Shape::linear(CHUNK_ROWS, HEADS_KV, HEAD_DIM, N, Kv8CodeScale::StoredHalf),
                Kv8Data {
                    k: k_stage.range(0, chunk_f32_bytes).unwrap(),
                    v: v_stage.range(0, chunk_f32_bytes).unwrap(),
                    k_codes: k_codes.range(0, code_bytes).unwrap(),
                    k_scales: k_scales.range(0, scale_bytes).unwrap(),
                    v_codes: v_codes.range(0, code_bytes).unwrap(),
                    v_scales: v_scales.range(0, scale_bytes).unwrap(),
                },
                pos0,
            )
            .unwrap();
            ctx.sparse_sketch_chunk(
                &compute_stream,
                SparseSketchShape {
                    rows: CHUNK_ROWS,
                    n_kv_head: HEADS_KV,
                    head_dim: HEAD_DIM,
                    rank: RANK,
                    cells: N,
                },
                SparseSketchData {
                    k: k_stage.range(0, chunk_f32_bytes).unwrap(),
                    basis: basis_buf.range(0, basis.len() * 4).unwrap(),
                    sketch: sketch.range(0, sketch_bytes).unwrap(),
                },
                pos0,
            )
            .unwrap();
        }
        compute_stream.synchronize().unwrap();

        let policy = AdaptiveTopkPolicy {
            min_top_k: 128,
            max_top_k: 1024,
            target_mass: 0.95,
            block_tokens: BLOCK_TOKENS,
            sink: SINK,
            recent: RECENT,
        };
        let layout = BlockPlaneLayout::symmetric(
            KvFormat::Int8 {
                group: 32,
                scale_bytes: 2,
            },
            KvRowShape {
                heads_kv: HEADS_KV as u64,
                head_dim: HEAD_DIM as u64,
            },
            N,
            BLOCK_TOKENS,
        )
        .unwrap();
        let tracker = DormantBlockTracker::new(DormantBlockConfig {
            block_tokens: BLOCK_TOKENS,
            sink_blocks: 1,
            recent_blocks: 1,
            low_watermark_blocks: 8,
            high_watermark_blocks: 12,
            ema_decay: 0.75,
            dormant_mass_stall_threshold: 0.10,
        })
        .unwrap();
        let mut stage =
            DormantRecallStage::new(&ctx, tracker, layout, 32 * 1024 * 1024, 1).unwrap();
        let planes = [&k_codes, &k_scales, &v_codes, &v_scales];

        let run_score = |query: &[f32]| -> Vec<f32> {
            q_buf.write_at(&compute_stream, 0, &le_f32(query)).unwrap();
            params_buf
                .write_at(&compute_stream, 0, &step_params.to_bytes())
                .unwrap();
            scores.zero_at(&compute_stream, 0, score_bytes).unwrap();
            ctx.sparse_score(
                &compute_stream,
                SparseScoreShape {
                    n_q_head: HEADS_Q,
                    n_kv_head: HEADS_KV,
                    head_dim: HEAD_DIM,
                    rank: RANK,
                    cells: N,
                    sink: SINK,
                    recent: RECENT,
                    scale,
                },
                SparseScoreData {
                    q: q_buf.range(0, q_bytes).unwrap(),
                    basis: basis_buf.range(0, basis.len() * 4).unwrap(),
                    sketch: sketch.range(0, sketch_bytes).unwrap(),
                    scores: scores.range(0, score_bytes).unwrap(),
                },
                params_buf.range(OFFSET_POS, 4).unwrap(),
                params_buf.range(OFFSET_STATUS, 4).unwrap(),
            )
            .unwrap();
            compute_stream.synchronize().unwrap();
            let mut host_bytes = vec![0u8; score_bytes];
            scores.read_at(&compute_stream, 0, &mut host_bytes).unwrap();
            from_le_f32(&host_bytes)
        };

        let run_topk_and_decode = |top_k: usize| -> Vec<f32> {
            let row = top_k + SINK + RECENT;
            let topk_shape = SparseTopkShape {
                n_kv_head: HEADS_KV,
                cells: N,
                top_k,
                sink: SINK,
                recent: RECENT,
            };
            ctx.sparse_topk(
                &compute_stream,
                topk_shape,
                SparseTopkData {
                    scores: scores.range(0, score_bytes).unwrap(),
                    indices: indices_buf.range(0, topk_shape.index_bytes()).unwrap(),
                    counts: counts_buf.range(0, topk_shape.count_bytes()).unwrap(),
                },
                params_buf.range(OFFSET_POS, 4).unwrap(),
                params_buf.range(OFFSET_STATUS, 4).unwrap(),
            )
            .unwrap();
            ctx.sparse_decode(
                &compute_stream,
                SparseDecodeShape {
                    n_kv_head: HEADS_KV,
                    n_head: HEADS_Q,
                    head_dim: HEAD_DIM,
                    cells: N,
                    row,
                    scale,
                },
                SparseDecodeData {
                    q: q_buf.range(0, q_bytes).unwrap(),
                    k_codes: k_codes.range(0, code_bytes).unwrap(),
                    k_scales: k_scales.range(0, scale_bytes).unwrap(),
                    v_codes: v_codes.range(0, code_bytes).unwrap(),
                    v_scales: v_scales.range(0, scale_bytes).unwrap(),
                    indices: indices_buf.range(0, topk_shape.index_bytes()).unwrap(),
                    counts: counts_buf.range(0, topk_shape.count_bytes()).unwrap(),
                    out: out_sparse_buf.range(0, q_bytes).unwrap(),
                    proj: None,
                    status: params_buf.range(OFFSET_STATUS, 4).unwrap(),
                },
            )
            .unwrap();
            compute_stream.synchronize().unwrap();
            let mut status_bytes = [0u8; 4];
            params_buf
                .read_at(&compute_stream, OFFSET_STATUS, &mut status_bytes)
                .unwrap();
            assert!(!status_refused(u32::from_le_bytes(status_bytes)));
            let mut out_bytes = vec![0u8; q_bytes];
            out_sparse_buf
                .read_at(&compute_stream, 0, &mut out_bytes)
                .unwrap();
            from_le_f32(&out_bytes)
        };

        // 1. Capture baseline sparse decode on needle query before eviction.
        let baseline_scores = run_score(&needle_q);
        let baseline_sel = policy.select(&baseline_scores, HEADS_KV, N, N).unwrap();
        assert_eq!(baseline_sel.chosen_top_k, 128);
        assert!(baseline_sel.captured_candidate_mass > 0.99);
        assert_eq!(baseline_sel.selected_blocks, vec![NEEDLE_BLOCK]);
        let baseline_out = run_topk_and_decode(baseline_sel.chosen_top_k);

        // 2. Drive tracker + stage through a recent-only lull so block 8 demotes and is zeroed.
        for step in 0..8usize {
            let topic_q = make_query(
                &recent_topic_dirs,
                HEADS_Q,
                HEADS_KV,
                HEAD_DIM,
                192.0,
                0xcafe_0000 + step as u64,
            );
            let step_scores = run_score(&topic_q);
            let sel = policy.select(&step_scores, HEADS_KV, N, N).unwrap();
            let plan = stage
                .tracker_mut()
                .observe_and_plan(N, &sel.per_block_mass, &sel.selected_blocks, chunk_id_of)
                .unwrap();
            stage
                .execute_plan(&ctx, &compute_stream, &planes, N, &plan, true, false)
                .unwrap();
        }
        assert_eq!(
            stage.tracker().residency(NEEDLE_BLOCK),
            Some(BlockResidency::CappedStub {
                chunk_id: chunk_id_of(NEEDLE_BLOCK),
            })
        );

        // 3. Running sparse_decode on needle query BEFORE recall must observe zeroed VRAM.
        let needle_scores = run_score(&needle_q);
        let needle_sel = policy.select(&needle_scores, HEADS_KV, N, N).unwrap();
        assert_eq!(needle_sel.chosen_top_k, 128);
        assert_eq!(needle_sel.selected_blocks, vec![NEEDLE_BLOCK]);
        let zeroed_out = run_topk_and_decode(needle_sel.chosen_top_k);
        let zeroed_diff = zeroed_out
            .iter()
            .zip(&baseline_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            zeroed_diff > 0.05,
            "expected zeroed device block to corrupt decode output before recall, got max_abs_diff={zeroed_diff}"
        );

        // 4. Observe, recall via DormantRecallStage, and verify bit-exact equality with baseline.
        let recall_plan = stage
            .tracker_mut()
            .observe_and_plan(
                N,
                &needle_sel.per_block_mass,
                &needle_sel.selected_blocks,
                chunk_id_of,
            )
            .unwrap();
        let promoted_blocks: Vec<usize> = recall_plan.promotions.iter().map(|&(b, _)| b).collect();
        assert_eq!(promoted_blocks, vec![NEEDLE_BLOCK]);
        assert!(recall_plan.stall_for_recall);

        let stats = stage
            .execute_plan(&ctx, &compute_stream, &planes, N, &recall_plan, true, false)
            .unwrap();
        assert_eq!(stats.promoted_blocks, 1);
        assert_eq!(
            stats.recalled_bytes,
            stage.layout().block_payload_bytes(BLOCK_TOKENS).unwrap()
        );
        assert!(stats.stalled);

        let restored_out = run_topk_and_decode(needle_sel.chosen_top_k);
        let restored_diff = restored_out
            .iter()
            .zip(&baseline_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert_eq!(restored_diff, 0.0, "recalled decode must match baseline");
        assert_eq!(restored_out, baseline_out);
    }
}
