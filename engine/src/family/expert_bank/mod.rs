//! The shared host half of the expert-bank seam: the slot-policy contract, the host places,
//! the copy plan of a pass, the counters, and (in [`policy`]) the slot policies themselves.
//! Ungated on purpose — plain host gates compile and run the seam's tests without the card
//! feature (knowledge: `native-cuda-gated-tests-invisible-to-featureless-lib-gates`). The
//! first family's bank (`family/qwen/flash_next/cuda/bank.rs`) keeps the device owner, the
//! pinned-store budget and its construction of the seam's [`ReplaceOnMissLru`]; this module
//! is what a second family's bank can share without adopting that family's pass protocol:
//! the state types are policy-agnostic, the trait is the four-method contract whose rules
//! are stated there.

pub(crate) mod bank_tier;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) mod cold_staging;
pub(crate) mod cross_pass_pin;
pub(crate) mod dense_stream;
pub(crate) mod doorbell;
pub(crate) mod extent_read;
pub(crate) mod host_tier;
pub(crate) mod layer_adaptive;
pub(crate) mod layer_stream;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) mod layer_stream_card;
#[cfg(all(test, feature = "native-cuda", target_os = "linux"))]
mod layer_stream_card_tests;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) mod pinned_region;
// disk_store is host-only and unwired on purpose until the config keys and
// the restore path exist; drop this allow when they do.
#[expect(
    dead_code,
    reason = "wired in a later change: config keys + restore path"
)]
pub(crate) mod disk_store;
pub(crate) mod policy;
#[cfg(any(test, all(feature = "native-cuda", target_os = "linux")))]
pub(crate) use policy::ReplaceOnMissLru;

use crate::EngError;

/// One expert the cold staging bank serves for a chunk layer: its channel and the byte
/// ranges of its three stacks in the checkpoint mapping (the fill gathers them
/// stack-major into the pinned ring and DMAs them into the staging slots).
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkColdStage {
    pub expert: u16,
    pub channel: u16,
    pub gate: std::ops::Range<usize>,
    pub up: std::ops::Range<usize>,
    pub down: std::ops::Range<usize>,
}

pub(crate) const NO_PLACE: u32 = u32::MAX;

/// Ranks per layer the `slots_per_layer` experts (`0..experts`, fitting `u16`) with the highest
/// counts in `counts[layer][expert]`, ties broken by lowest expert id, returning sorted `u16` slot
/// holders per layer.
pub(crate) fn rank_hot_experts(
    layers: usize,
    experts: usize,
    slots_per_layer: usize,
    counts: &[Vec<u64>],
) -> Result<Vec<Vec<u16>>, String> {
    let per_layer = vec![slots_per_layer; layers];
    rank_hot_experts_per_layer(layers, experts, &per_layer, counts)
}

/// Generalizes [`rank_hot_experts`] to heterogeneous per-layer slot counts `layer_slots[layer]`.
pub(crate) fn rank_hot_experts_per_layer(
    layers: usize,
    experts: usize,
    layer_slots: &[usize],
    counts: &[Vec<u64>],
) -> Result<Vec<Vec<u16>>, String> {
    if counts.len() != layers || layer_slots.len() != layers {
        return Err(format!(
            "static profile: {} count rows / {} slot entries for {} layers",
            counts.len(),
            layer_slots.len(),
            layers
        ));
    }
    if experts > u16::MAX as usize + 1 {
        return Err(format!(
            "static profile: {} experts do not fit u16 ids",
            experts
        ));
    }
    let mut held = Vec::with_capacity(layers);
    for (layer, (row, &cap)) in counts.iter().zip(layer_slots.iter()).enumerate() {
        if row.len() != experts {
            return Err(format!(
                "static profile: layer {layer} has {} counts",
                row.len()
            ));
        }
        if cap > experts {
            return Err(format!(
                "static profile: layer {layer} slots {cap} exceed {experts} experts"
            ));
        }
        let mut ids: Vec<u16> = (0..experts as u16).collect();
        ids.sort_by(|&a, &b| row[b as usize].cmp(&row[a as usize]).then(a.cmp(&b)));
        ids.truncate(cap);
        ids.sort_unstable();
        held.push(ids);
    }
    Ok(held)
}

pub(crate) fn plan_error(detail: String) -> EngError {
    EngError::MemoryPlan(format!("Flash-Next expert bank: {detail}"))
}

pub(crate) fn bank_error(detail: String) -> EngError {
    EngError::BadRequest(format!("Flash-Next expert bank: {detail}"))
}
/// The sizes of the bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BankGeometry {
    pub(crate) layers: usize,
    pub(crate) experts: usize,
    pub(crate) top_k: usize,
    /// Device slots in every layer.
    pub(crate) slots: usize,
    /// Bytes of one expert record (`SlotBankLayout::record_bytes`, 1,881,600 in the 3.05 pack).
    pub(crate) record_bytes: usize,
}

impl BankGeometry {
    /// Refuses a bank without `top_k + 1` slots (the filler needs one), more slots than experts,
    /// expert numbers that do not fit u16 and a record that is not whole floats.
    pub(crate) fn new(
        layers: usize,
        experts: usize,
        top_k: usize,
        slots: usize,
        record_bytes: usize,
    ) -> Result<Self, EngError> {
        if layers == 0 || top_k == 0 || record_bytes == 0 || !record_bytes.is_multiple_of(4) {
            return Err(plan_error(format!(
                "{layers} layers, top-{top_k} and a {record_bytes}-byte record are not a bank"
            )));
        }
        // `u16::MAX` is the empty-slot sentinel of the policy, so it cannot be an expert number.
        if experts == 0 || experts > usize::from(u16::MAX) {
            return Err(plan_error(format!(
                "{experts} experts do not fit a 16-bit expert number below the sentinel"
            )));
        }
        if slots <= top_k {
            return Err(plan_error(format!(
                "{slots} slots per layer cannot protect {top_k} picks and the filler slot; \
                 the bank needs {} or more",
                top_k + 1
            )));
        }
        if slots > experts {
            return Err(plan_error(format!(
                "{slots} slots exceed the {experts} experts of a layer"
            )));
        }
        Ok(Self {
            layers,
            experts,
            top_k,
            slots,
            record_bytes,
        })
    }

    // The bank the tier plan settled is the first family's construction: `from_plan` lives in
    // `family/qwen/flash_next/cuda/bank.rs` (an inherent impl of this struct) so the seam does not
    // depend on that family's moe modules.

    /// Byte offset of `slot` (or of a host place) in a layer's buffer.
    pub(crate) fn offset(&self, index: usize) -> usize {
        index * self.record_bytes
    }

    pub(crate) fn device_bytes_per_layer(&self) -> u64 {
        self.slots as u64 * self.record_bytes as u64
    }

    /// Lifts a uniform [`BankGeometry`] into a [`HeterogeneousBankGeometry`] with identical slot
    /// counts and record sizes across all layers.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "heterogeneous layer-capacity contract")
    )]
    pub(crate) fn to_heterogeneous(self) -> Result<HeterogeneousBankGeometry, EngError> {
        HeterogeneousBankGeometry::new(
            self.experts,
            self.top_k,
            vec![self.slots; self.layers],
            vec![self.record_bytes as u64; self.layers],
        )
    }
}

/// Heterogeneous per-layer extension of [`BankGeometry`]: permits distinct physical slot counts
/// and distinct per-layer expert record byte sizes (`IQ2_S`, `IQ3_XXS`, `Q4_K`, `Q6_K`, `Q8_0`,
/// `BF16`, etc.) under one authoritative physical VRAM budget.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "heterogeneous layer-capacity contract")
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HeterogeneousBankGeometry {
    pub(crate) experts: usize,
    pub(crate) top_k: usize,
    pub(crate) layer_slots: Vec<usize>,
    pub(crate) layer_record_bytes: Vec<u64>,
}

#[cfg_attr(
    not(test),
    allow(dead_code, reason = "heterogeneous layer-capacity contract")
)]
impl HeterogeneousBankGeometry {
    pub(crate) fn new(
        experts: usize,
        top_k: usize,
        layer_slots: Vec<usize>,
        layer_record_bytes: Vec<u64>,
    ) -> Result<Self, EngError> {
        let layers = layer_slots.len();
        if layers == 0 || layer_record_bytes.len() != layers || top_k == 0 {
            return Err(plan_error(
                "heterogeneous bank geometry requires matching non-empty layer vectors".into(),
            ));
        }
        if experts == 0 || experts > usize::from(u16::MAX) {
            return Err(plan_error(format!(
                "{experts} experts do not fit a 16-bit expert number below the sentinel"
            )));
        }
        for (layer, (&slots, &rb)) in layer_slots
            .iter()
            .zip(layer_record_bytes.iter())
            .enumerate()
        {
            if rb == 0 || !rb.is_multiple_of(4) {
                return Err(plan_error(format!(
                    "layer {layer} record bytes {rb} must be a positive multiple of 4"
                )));
            }
            if slots <= top_k || slots > experts {
                return Err(plan_error(format!(
                    "layer {layer} slots {slots} outside {}..={experts}",
                    top_k + 1
                )));
            }
        }
        Ok(Self {
            experts,
            top_k,
            layer_slots,
            layer_record_bytes,
        })
    }

    pub(crate) fn layers(&self) -> usize {
        self.layer_slots.len()
    }

    pub(crate) fn slots_for_layer(&self, layer: usize) -> Option<usize> {
        self.layer_slots.get(layer).copied()
    }

    pub(crate) fn record_bytes_for_layer(&self, layer: usize) -> Option<u64> {
        self.layer_record_bytes.get(layer).copied()
    }

    pub(crate) fn total_device_bytes(&self) -> Result<u64, EngError> {
        layer_adaptive::LayerCapacityPlan::bytes_for(&self.layer_slots, &self.layer_record_bytes)
    }

    /// Returns `Some(slots)` if every layer has the same slot count, `None` when heterogeneous.
    pub(crate) fn is_uniform(&self) -> Option<usize> {
        let first = *self.layer_slots.first()?;
        self.layer_slots
            .iter()
            .all(|&s| s == first)
            .then_some(first)
    }

    /// Returns `(min_slots, max_slots)` across all layers.
    pub(crate) fn slot_bounds(&self) -> (usize, usize) {
        let min = self.layer_slots.iter().copied().min().unwrap_or(0);
        let max = self.layer_slots.iter().copied().max().unwrap_or(0);
        (min, max)
    }

    /// Summarizes a heterogeneous geometry as a backwards-compatible [`BankGeometry`] using
    /// `min_slots` (the guaranteed minimum capacity across every layer) and `max_record_bytes`
    /// (aligned to 4 bytes). By contrast, [`crate::family::mem::moe_context::SlotTable::slots`]
    /// reports the maximum slot index across layers for allocation/bounds checks. Callers
    /// requiring exact per-layer capacities must read [`Self::layer_slots`] and
    /// [`Self::layer_record_bytes`] directly.
    /// capacities must read [`Self::layer_slots`] and [`Self::layer_record_bytes`] directly.
    pub(crate) fn summary_uniform(&self) -> Result<BankGeometry, EngError> {
        let min_slots = self.layer_slots.iter().copied().min().unwrap_or(0);
        let max_rb = self.layer_record_bytes.iter().copied().max().unwrap_or(0);
        let record_bytes = usize::try_from(max_rb)
            .map_err(|_| plan_error("heterogeneous max record_bytes overflows usize".into()))?;
        BankGeometry::new(
            self.layers(),
            self.experts,
            self.top_k,
            min_slots,
            record_bytes,
        )
    }

    pub(crate) fn total_cold_bytes(&self) -> Result<u64, EngError> {
        let mut total = 0u64;
        for (&slots, &rb) in self.layer_slots.iter().zip(self.layer_record_bytes.iter()) {
            let cold = (self.experts - slots) as u64;
            let bytes = cold
                .checked_mul(rb)
                .ok_or_else(|| plan_error("cold expert byte total overflows".into()))?;
            total = total
                .checked_add(bytes)
                .ok_or_else(|| plan_error("cold expert byte sum overflows".into()))?;
        }
        Ok(total)
    }
}

/// Which experts the pinned store holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HostMode {
    /// Only the experts that are not in a slot, plus one spare place per layer. An expert that
    /// leaves a slot is written back into the place its successor just left.
    Exclusive,
    /// Every expert of every layer: eviction is free, and the store is 43 GiB.
    Inclusive,
    /// No pinned host store at all: every cold record is read through the staging ring on
    /// demand (the disk rung). An eviction needs no write-back — the disk holds the bytes —
    /// which makes it cheaper per eviction than the exclusive store, not dearer.
    Disk,
}

impl HostMode {
    pub(crate) fn places_per_layer(self, geometry: &BankGeometry) -> usize {
        match self {
            Self::Exclusive => geometry.experts - geometry.slots + 1,
            Self::Inclusive => geometry.experts,
            Self::Disk => 0,
        }
    }

    /// Per-layer pinned host places for a [`HeterogeneousBankGeometry`].
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "heterogeneous layer-capacity contract")
    )]
    pub(crate) fn places_for_layer(
        self,
        geometry: &HeterogeneousBankGeometry,
        layer: usize,
    ) -> Option<usize> {
        let slots = geometry.slots_for_layer(layer)?;
        Some(match self {
            Self::Exclusive => geometry.experts - slots + 1,
            Self::Inclusive => geometry.experts,
            Self::Disk => 0,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// The slot policy.
// ---------------------------------------------------------------------------------------------

/// One slot changing hands: `incoming` takes `slot` from `outgoing`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SlotMove {
    pub(crate) slot: u16,
    pub(crate) incoming: u16,
    pub(crate) outgoing: u16,
}

/// What a policy decided for one pass.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct PassPlan {
    /// Distinct experts of the pass.
    pub(crate) distinct: usize,
    pub(crate) hits: usize,
    /// In pick order.
    pub(crate) moves: Vec<SlotMove>,
}

/// The classifier-facing table half of the seam: the slot row a tiered classifier reads and
/// the slot -> expert inverse. A family whose pass protocol differs from the first bank's
/// copy planning implements just this half without adopting `SlotPolicy`.
pub(crate) trait SlotTable {
    /// The classifier's table of `layer`: the slot of every expert, or -1.
    fn slot_row(&self, layer: usize) -> &[i32];

    /// The expert in `slot` of `layer`.
    fn expert_in_slot(&self, layer: usize, slot: usize) -> Option<u16>;
}

/// The seam a shared policy fills in. Every method keeps the rules in the module doc.
pub(crate) trait SlotPolicy: SlotTable {
    /// Plans the copies of one layer for the router's picks. `picks` holds every pick of the token
    /// in this layer, hits included (`-1`, the router fault, is skipped; any other id outside the
    /// layer is refused; repeats count once). Atomic: an `Err` changes nothing.
    fn plan_pass(&mut self, layer: usize, picks: &[i32]) -> Result<PassPlan, EngError>;

    /// Admits experts without a router pass, oldest use first (a prefill chunk's experts after the
    /// chunk). The last `slots` distinct experts are kept; the rest are dropped.
    fn admit(&mut self, layer: usize, experts_by_use: &[u16]) -> Result<PassPlan, EngError>;
}

// ---------------------------------------------------------------------------------------------
// Host places and the copies of a pass.
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct LayerPlaces {
    /// Place of every expert in the pinned store or `NO_PLACE`.
    place_of: Vec<u32>,
    free: Vec<u32>,
}

/// The place of every expert that is in the pinned store.
#[derive(Debug, Clone)]
pub(crate) struct HostPlaces {
    mode: HostMode,
    layers: Vec<LayerPlaces>,
}

impl HostPlaces {
    /// `rows[layer][expert]` is the slot of the expert or -1. Exclusive: the experts without a slot
    /// take places 0.. in id order and one place stays free. Inclusive: place = expert.
    fn new_for_experts(experts: usize, mode: HostMode, rows: &[&[i32]]) -> Self {
        let layers = rows
            .iter()
            .map(|row| match mode {
                HostMode::Inclusive => LayerPlaces {
                    place_of: (0..experts as u32).collect(),
                    free: Vec::new(),
                },
                HostMode::Disk => LayerPlaces {
                    place_of: vec![NO_PLACE; experts],
                    free: Vec::new(),
                },
                HostMode::Exclusive => {
                    let mut place_of = vec![NO_PLACE; experts];
                    let mut next = 0u32;
                    for (expert, &slot) in row.iter().enumerate() {
                        if slot < 0 {
                            place_of[expert] = next;
                            next += 1;
                        }
                    }
                    LayerPlaces {
                        place_of,
                        free: vec![next],
                    }
                }
            })
            .collect();
        Self { mode, layers }
    }

    pub(crate) fn place_of(&self, layer: usize, expert: u16) -> Option<u32> {
        let place = *self.layers.get(layer)?.place_of.get(usize::from(expert))?;
        (place != NO_PLACE).then_some(place)
    }

    /// `(place, expert)` of every expert the store holds in `layer`, by place.
    pub(crate) fn occupied(&self, layer: usize) -> Vec<(u32, u16)> {
        let mut held: Vec<(u32, u16)> = self.layers.get(layer).map_or_else(Vec::new, |places| {
            places
                .place_of
                .iter()
                .enumerate()
                .filter(|&(_, &place)| place != NO_PLACE)
                .map(|(expert, &place)| (place, expert as u16))
                .collect()
        });
        held.sort_unstable();
        held
    }

    /// An expert leaves a slot: Exclusive gives it a free place (the one to write it back
    /// to). Inclusive and Disk never write back: Inclusive holds every expert anyway, and
    /// Disk's bytes live on the disk, which is what makes its evictions free.
    fn demote(&mut self, layer: usize, expert: u16) -> Result<Option<u32>, EngError> {
        if matches!(self.mode, HostMode::Inclusive | HostMode::Disk) {
            return Ok(None);
        }
        let places = self
            .layers
            .get_mut(layer)
            .ok_or_else(|| bank_error(format!("layer {layer} is outside the bank")))?;
        let place = places
            .free
            .pop()
            .ok_or_else(|| bank_error("no free host place for the evicted expert".into()))?;
        let slot = &mut places.place_of[usize::from(expert)];
        if *slot != NO_PLACE {
            return Err(bank_error(format!(
                "expert {expert} already has a host place"
            )));
        }
        *slot = place;
        Ok(Some(place))
    }

    /// An expert enters a slot: its place is where the copy reads, and Exclusive frees it.
    /// Disk has no places: None says the copy reads the record from the source instead.
    fn promote(&mut self, layer: usize, expert: u16) -> Result<Option<u32>, EngError> {
        if self.mode == HostMode::Disk {
            return Ok(None);
        }
        let places = self
            .layers
            .get_mut(layer)
            .ok_or_else(|| bank_error(format!("layer {layer} is outside the bank")))?;
        let place = places.place_of[usize::from(expert)];
        if place == NO_PLACE {
            return Err(bank_error(format!("expert {expert} has no host place")));
        }
        if self.mode == HostMode::Exclusive {
            places.place_of[usize::from(expert)] = NO_PLACE;
            places.free.push(place);
        }
        Ok(Some(place))
    }
}

/// The evicted expert, written back (D2H) from the slot into `dst_place` before the slot is
/// overwritten.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Demote {
    pub(crate) expert: u16,
    pub(crate) dst_place: u32,
}

/// One slot refill, in stream order: the optional write-back, then the H2D of `src_place`.
/// `src_place == NO_PLACE` (the disk rung only): the copy reads the record from the bank's
/// source instead of the host store — the rung's every-miss staging-ring read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CopyOp {
    pub(crate) slot: u16,
    pub(crate) incoming: u16,
    pub(crate) src_place: u32,
    pub(crate) demote: Option<Demote>,
}

/// The copies of one layer's pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PassCopies {
    pub(crate) layer: usize,
    pub(crate) distinct: usize,
    pub(crate) hits: usize,
    pub(crate) ops: Vec<CopyOp>,
}

/// Counters of the passes so far.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BankStats {
    pub(crate) passes: u64,
    pub(crate) picks: u64,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) demotions: u64,
    /// Passes with three or more misses in one layer: the first two hide behind the resident pass
    /// (`flash-next-moe-graph-ab-measured`).
    pub(crate) layers_with_3_plus_misses: u64,
    /// Passes by their miss count, `0..=top_k`.
    pub(crate) miss_histogram: Vec<u64>,
}

impl BankStats {
    fn new(top_k: usize) -> Self {
        Self {
            passes: 0,
            picks: 0,
            hits: 0,
            misses: 0,
            demotions: 0,
            layers_with_3_plus_misses: 0,
            miss_histogram: vec![0; top_k + 1],
        }
    }

    pub(crate) fn hit_rate(&self) -> f64 {
        if self.picks == 0 {
            1.0
        } else {
            self.hits as f64 / self.picks as f64
        }
    }
}

/// The host owner of the bank: the policy, the host places, the counters.
pub(crate) struct ExpertBankState<P: SlotPolicy> {
    geometry: BankGeometry,
    heterogeneous: HeterogeneousBankGeometry,
    mode: HostMode,
    policy: P,
    places: HostPlaces,
    stats: BankStats,
    poisoned: bool,
}

#[cfg(all(feature = "native-cuda", target_os = "linux"))]
impl ExpertBankState<ReplaceOnMissLru> {
    pub(in crate::family) fn experts_by_recency(&self, layer: usize) -> Option<Vec<u16>> {
        self.policy.experts_by_recency(layer)
    }
}

impl<P: SlotPolicy> ExpertBankState<P> {
    /// A bank around any policy that starts filled (every slot holds an expert).
    pub(crate) fn with_policy(
        geometry: BankGeometry,
        mode: HostMode,
        policy: P,
    ) -> Result<Self, EngError> {
        let heterogeneous = geometry.to_heterogeneous()?;
        let mut state = Self::with_heterogeneous_policy(heterogeneous, mode, policy)?;
        state.geometry = geometry;
        Ok(state)
    }

    /// Builds an [`ExpertBankState`] around a policy whose per-layer slot capacities and physical
    /// record byte sizes follow [`HeterogeneousBankGeometry`]. Validates that every layer's initial
    /// `slot_row` holds exact bijection `0..layer_slots[layer]` with no duplicates or out-of-range
    /// indices.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "heterogeneous layer-capacity contract")
    )]
    pub(crate) fn with_heterogeneous_policy(
        heterogeneous: HeterogeneousBankGeometry,
        mode: HostMode,
        policy: P,
    ) -> Result<Self, EngError> {
        let layers = heterogeneous.layers();
        let rows: Vec<&[i32]> = (0..layers).map(|layer| policy.slot_row(layer)).collect();
        if rows.iter().any(|row| row.len() != heterogeneous.experts) {
            return Err(bank_error("the policy has no slot row for a layer".into()));
        }
        for (layer, row) in rows.iter().enumerate() {
            let expected_slots = heterogeneous.layer_slots[layer];
            let mut seen = vec![false; expected_slots];
            let mut held = 0usize;
            for &slot in *row {
                if slot < 0 {
                    continue;
                }
                let Some(flag) = usize::try_from(slot).ok().and_then(|s| seen.get_mut(s)) else {
                    return Err(bank_error(format!(
                        "layer {layer}: slot {slot} is outside 0..{expected_slots}"
                    )));
                };
                if *flag {
                    return Err(bank_error(format!("layer {layer}: duplicate slot {slot}")));
                }
                *flag = true;
                held += 1;
            }
            if held != expected_slots {
                return Err(bank_error(format!(
                    "layer {layer}: the policy holds {held} experts, the bank has {expected_slots} slots"
                )));
            }
        }
        let geometry = heterogeneous.summary_uniform()?;
        let places = HostPlaces::new_for_experts(heterogeneous.experts, mode, &rows);
        Ok(Self {
            geometry,
            heterogeneous,
            mode,
            policy,
            places,
            stats: BankStats::new(geometry.top_k),
            poisoned: false,
        })
    }

    pub(crate) fn geometry(&self) -> &BankGeometry {
        &self.geometry
    }

    /// Returns the uniform `BankGeometry` only when every layer has identical slot
    /// capacity and record size; fails closed on heterogeneous geometries so callers
    /// indexing flat uniform buffers cannot silently truncate larger layers.
    #[cfg_attr(
        not(any(test, feature = "native-cuda")),
        allow(dead_code, reason = "uniform-only device-bank admission guard")
    )]
    pub(crate) fn require_uniform_geometry(&self) -> Result<BankGeometry, EngError> {
        let uniform_slots = self.heterogeneous.is_uniform().is_some();
        let uniform_bytes = self
            .heterogeneous
            .layer_record_bytes
            .windows(2)
            .all(|w| w[0] == w[1]);
        if uniform_slots && uniform_bytes {
            Ok(self.geometry)
        } else {
            Err(EngError::BadRequest(
                "uniform device expert bank requires equal per-layer slot counts and record bytes; \
                 migrate to per-layer heterogeneous allocation before passing non-uniform geometry"
                    .into(),
            ))
        }
    }

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "heterogeneous layer-capacity contract")
    )]
    pub(crate) fn heterogeneous_geometry(&self) -> &HeterogeneousBankGeometry {
        &self.heterogeneous
    }

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "heterogeneous layer-capacity contract")
    )]
    pub(crate) fn slots_for_layer(&self, layer: usize) -> Option<usize> {
        self.heterogeneous.slots_for_layer(layer)
    }

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "heterogeneous layer-capacity contract")
    )]
    pub(crate) fn total_device_bytes(&self) -> Result<u64, EngError> {
        self.heterogeneous.total_device_bytes()
    }

    pub(crate) fn mode(&self) -> HostMode {
        self.mode
    }

    pub(crate) fn places(&self) -> &HostPlaces {
        &self.places
    }

    pub(crate) fn stats(&self) -> &BankStats {
        &self.stats
    }

    /// The classifier's slot row of `layer` (upload it after every pass that moved a slot).
    pub(crate) fn slot_row(&self, layer: usize) -> &[i32] {
        self.policy.slot_row(layer)
    }

    pub(crate) fn expert_in_slot(&self, layer: usize, slot: usize) -> Option<u16> {
        self.policy.expert_in_slot(layer, slot)
    }

    /// Plans the copies of one decode layer for the router's picks (all of them, hits included).
    pub(crate) fn begin_pass(
        &mut self,
        layer: usize,
        picks: &[i32],
    ) -> Result<PassCopies, EngError> {
        self.check_usable()?;
        let plan = self.policy.plan_pass(layer, picks)?;
        self.translate(layer, plan, true)
    }

    /// Admits the experts a prefill chunk used, oldest use first. Not counted as decode traffic.
    pub(crate) fn admit(
        &mut self,
        layer: usize,
        experts_by_use: &[u16],
    ) -> Result<PassCopies, EngError> {
        self.check_usable()?;
        let plan = self.policy.admit(layer, experts_by_use)?;
        self.translate(layer, plan, false)
    }

    /// Marks the host model as ahead of or apart from the device: every later pass is refused. The
    /// device owner calls it when the copies of a planned pass failed.
    pub(crate) fn poison(&mut self) {
        self.poisoned = true;
    }

    /// Whether the host model may no longer match the device. Readers of the slot row check it
    /// (`DeviceBank::slot_row` refuses once it is set).
    pub(crate) fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    fn check_usable(&self) -> Result<(), EngError> {
        if self.poisoned {
            return Err(bank_error(
                "an earlier pass left the host places inconsistent with the policy".into(),
            ));
        }
        Ok(())
    }

    fn translate(
        &mut self,
        layer: usize,
        plan: PassPlan,
        counted: bool,
    ) -> Result<PassCopies, EngError> {
        let mut ops = Vec::with_capacity(plan.moves.len());
        for mv in &plan.moves {
            // Demote first: the write-back takes a free place, and the incoming expert's place
            // frees only after its copy (stream order makes the reuse safe).
            let step = self
                .places
                .demote(layer, mv.outgoing)
                .and_then(|demote| Ok((demote, self.places.promote(layer, mv.incoming)?)));
            let (demote, src_place) = step.inspect_err(|_| self.poisoned = true)?;
            // Disk has no host place: the sentinel says the copy reads the record from the
            // bank's source, which is the disk rung's every-miss staging-ring read.
            let src_place = src_place.unwrap_or(NO_PLACE);
            ops.push(CopyOp {
                slot: mv.slot,
                incoming: mv.incoming,
                src_place,
                demote: demote.map(|dst_place| Demote {
                    expert: mv.outgoing,
                    dst_place,
                }),
            });
        }
        if counted {
            let misses = plan.moves.len();
            self.stats.passes += 1;
            self.stats.picks += plan.distinct as u64;
            self.stats.hits += plan.hits as u64;
            self.stats.misses += misses as u64;
            self.stats.demotions += ops.iter().filter(|op| op.demote.is_some()).count() as u64;
            self.stats.layers_with_3_plus_misses += u64::from(misses >= 3);
            let bin = misses.min(self.geometry.top_k);
            self.stats.miss_histogram[bin] += 1;
        }
        Ok(PassCopies {
            layer,
            distinct: plan.distinct,
            hits: plan.hits,
            ops,
        })
    }
}

/// Byte span descriptor of a 3-part (`[gate, up, down]`) packed expert record.
pub(crate) trait PartedRecord {
    fn record_bytes(&self) -> usize;
    fn part_ranges(&self) -> [std::ops::Range<usize>; 3];
}

/// Part-major stacks match `matvec_expert`: each part contains all slots contiguously.
/// The buffer base and each part start remain 4-byte aligned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PartedExpertStacks {
    pub(crate) parts: [std::ops::Range<usize>; 3],
    pub(crate) bytes: usize,
    slots: usize,
}

impl PartedExpertStacks {
    pub(crate) fn new<R: PartedRecord>(record: &R, slots: usize) -> Result<Self, EngError> {
        let bad = || EngError::MemoryPlan("invalid expert stack size".into());
        if slots == 0 {
            return Err(bad());
        }
        let mut offset = 0usize;
        let mut ranges = Vec::with_capacity(3);
        for part in record.part_ranges() {
            let len = part
                .end
                .checked_sub(part.start)
                .filter(|n| *n > 0)
                .ok_or_else(bad)?;
            let start = offset.checked_add(3).ok_or_else(bad)? & !3;
            let end = start
                .checked_add(len.checked_mul(slots).ok_or_else(bad)?)
                .ok_or_else(bad)?;
            ranges.push(start..end);
            offset = end;
        }
        Ok(Self {
            parts: ranges.try_into().map_err(|_| bad())?,
            bytes: offset,
            slots,
        })
    }

    /// Copy one packed host record into its part-major slot; validation occurs before writes.
    #[cfg_attr(not(test), allow(dead_code, reason = "parted stack CPU helper"))]
    pub(crate) fn copy_record<R: PartedRecord>(
        &self,
        layout: &R,
        slot: usize,
        record: &[u8],
        stack: &mut [u8],
    ) -> Result<(), EngError> {
        let destinations = self.copy_ranges(layout, slot, record.len(), stack.len())?;
        for (src, dest) in layout.part_ranges().into_iter().zip(destinations) {
            stack[dest].copy_from_slice(&record[src]);
        }
        Ok(())
    }

    /// Synchronous ordered uploads into a device stack buffer.
    #[cfg(all(feature = "native-cuda", target_os = "linux"))]
    pub(crate) fn upload_record<R: PartedRecord>(
        &self,
        layout: &R,
        slot: usize,
        record: &[u8],
        stack: &crate::kernels::cuda::DeviceBuffer,
        stream: &crate::kernels::cuda::DeviceStream,
    ) -> Result<(), EngError> {
        let destinations = self.copy_ranges(layout, slot, record.len(), stack.bytes())?;
        for (src, dest) in layout.part_ranges().into_iter().zip(destinations) {
            stack.write_at(stream, dest.start, &record[src])?;
        }
        Ok(())
    }

    pub(crate) fn copy_ranges<R: PartedRecord>(
        &self,
        layout: &R,
        slot: usize,
        record_bytes: usize,
        stack_bytes: usize,
    ) -> Result<[std::ops::Range<usize>; 3], EngError> {
        let bad = || EngError::BadRequest("invalid expert stack copy".into());
        if record_bytes != layout.record_bytes()
            || stack_bytes != self.bytes
            || *self != Self::new(layout, self.slots)?
        {
            return Err(bad());
        }
        let mut destinations = Vec::with_capacity(3);
        for (index, part) in layout.part_ranges().into_iter().enumerate() {
            if part.start > part.end || part.end > record_bytes {
                return Err(bad());
            }
            let dest = self.slot(index, slot)?;
            if part.len() != dest.len() || dest.end > stack_bytes {
                return Err(bad());
            }
            destinations.push(dest);
        }
        destinations.try_into().map_err(|_| bad())
    }

    pub(crate) fn slot(
        &self,
        part: usize,
        slot: usize,
    ) -> Result<std::ops::Range<usize>, EngError> {
        let bad = || EngError::BadRequest("invalid expert stack slot".into());
        let range = self.parts.get(part).ok_or_else(bad)?;
        if slot >= self.slots {
            return Err(bad());
        }
        let stride = range.len() / self.slots;
        let start = range
            .start
            .checked_add(stride.checked_mul(slot).ok_or_else(bad)?)
            .ok_or_else(bad)?;
        Ok(start..start.checked_add(stride).ok_or_else(bad)?)
    }
}

pub(crate) fn disk_pass<P: SlotPolicy>(
    state: &mut ExpertBankState<P>,
    layer: usize,
    picks: &[i32],
    slots: &mut Vec<u32>,
    mut replace: impl FnMut(usize, u32) -> Result<(), EngError>,
) -> Result<PassCopies, EngError> {
    let copies = state.begin_pass(layer, picks)?;
    let mut next = slots.clone();
    for op in &copies.ops {
        let slot = usize::from(op.slot);
        let result = if op.src_place == NO_PLACE && op.demote.is_none() && slot < next.len() {
            replace(slot, u32::from(op.incoming))
        } else {
            Err(EngError::BadRequest("unexpected disk copy plan".into()))
        };
        if let Err(error) = result {
            state.poison();
            return Err(error);
        }
        next[slot] = u32::from(op.incoming);
    }
    *slots = next;
    Ok(copies)
}

#[cfg(test)]
mod heterogeneous_bank_tests {
    use super::cross_pass_pin::SelectiveCrossPassLru;
    use super::layer_adaptive::LayerResponseCurves;
    use super::*;
    use crate::family::device_budget::KvPlan;
    use crate::family::execution_identity::TierPlanRecord;
    use crate::family::expert_bank::bank_tier::TierChoice;
    use crate::family::mem::moe_context::{
        HostFrame, HostMemory, HostPinPlan, HostTerms, TierInputs, TierPlan, TierShape,
    };

    fn identity_rows(experts: usize, layer_slots: &[usize]) -> Vec<Vec<i32>> {
        layer_slots
            .iter()
            .map(|&slots| {
                (0..slots as i32)
                    .chain(std::iter::repeat_n(-1, experts - slots))
                    .collect()
            })
            .collect()
    }

    #[test]
    fn heterogeneous_expert_bank_state_and_replace_on_miss_work_across_all_host_modes() {
        let layer_slots = vec![12usize, 6, 8, 10];
        let layer_rb = vec![1_561_600u64, 1_971_200, 2_176_000, 2_662_400];
        let geom =
            HeterogeneousBankGeometry::new(32, 4, layer_slots.clone(), layer_rb.clone()).unwrap();
        assert_eq!(geom.is_uniform(), None);
        assert_eq!(geom.slot_bounds(), (6, 12));
        let expected_bytes = 12 * 1_561_600u64 + 6 * 1_971_200 + 8 * 2_176_000 + 10 * 2_662_400;
        assert_eq!(geom.total_device_bytes().unwrap(), expected_bytes);

        let rows_owned = identity_rows(32, &layer_slots);
        let rows: Vec<&[i32]> = rows_owned.iter().map(Vec::as_slice).collect();
        let counts = vec![vec![1u64; 32]; 4];

        for mode in [HostMode::Exclusive, HostMode::Inclusive, HostMode::Disk] {
            let policy =
                ReplaceOnMissLru::from_heterogeneous_fill(geom.clone(), &rows, &counts, None)
                    .expect("policy");
            let mut state = ExpertBankState::with_heterogeneous_policy(geom.clone(), mode, policy)
                .expect("state");
            assert_eq!(state.total_device_bytes().unwrap(), expected_bytes);
            assert_eq!(state.slots_for_layer(0), Some(12));
            assert_eq!(state.slots_for_layer(1), Some(6));
            if mode == HostMode::Exclusive {
                assert_eq!(mode.places_for_layer(&geom, 0), Some(32 - 12 + 1));
                assert_eq!(mode.places_for_layer(&geom, 1), Some(32 - 6 + 1));
            }
            // Layer 0: experts 10, 11 are resident hits (slots 0..12); expert 20 is a miss.
            let c0 = state.begin_pass(0, &[0, 10, 11, 20]).expect("pass L0");
            assert_eq!(c0.hits, 3);
            assert_eq!(c0.ops.len(), 1);
            assert!(usize::from(c0.ops[0].slot) < 12);

            // Layer 1 (only 6 slots): experts 6, 7, 25 are misses; 1 is hit.
            let c1 = state.begin_pass(1, &[1, 6, 7, 25]).expect("pass L1");
            assert_eq!(c1.hits, 1);
            assert_eq!(c1.ops.len(), 3);
            for op in &c1.ops {
                assert!(usize::from(op.slot) < 6);
                if mode == HostMode::Exclusive {
                    assert!(op.demote.is_some());
                    assert_ne!(op.src_place, NO_PLACE);
                } else if mode == HostMode::Disk {
                    assert!(op.demote.is_none());
                    assert_eq!(op.src_place, NO_PLACE);
                }
            }

            // Prefill admit respects per-layer capacity: admitting 10 experts into 6-slot layer 1
            // keeps the newest 6 experts without overflowing layer 1's slots.
            let adm = state
                .admit(1, &[10, 11, 12, 13, 14, 15, 16, 17, 18, 19])
                .expect("admit L1");
            assert!(adm.ops.iter().all(|op| usize::from(op.slot) < 6));
            let res_count = state.slot_row(1).iter().filter(|&&s| s >= 0).count();
            assert_eq!(res_count, 6);
        }
    }

    #[test]
    fn heterogeneous_cross_pass_pin_and_uniform_parity_hold() {
        // 1. Uniform parity: `with_policy` and `with_heterogeneous_policy(geom.to_heterogeneous())`
        // produce bit-identical copy plans and slot rows.
        let unif = BankGeometry::new(3, 24, 4, 8, 1_024_000).unwrap();
        let rows_owned = identity_rows(24, &[8, 8, 8]);
        let rows: Vec<&[i32]> = rows_owned.iter().map(Vec::as_slice).collect();
        let counts = vec![vec![0u64; 24]; 3];
        let p_a = ReplaceOnMissLru::from_fill(unif, &rows, &counts, None).unwrap();
        let p_b = ReplaceOnMissLru::from_heterogeneous_fill(
            unif.to_heterogeneous().unwrap(),
            &rows,
            &counts,
            None,
        )
        .unwrap();
        let mut s_a = ExpertBankState::with_policy(unif, HostMode::Exclusive, p_a).unwrap();
        let mut s_b = ExpertBankState::with_heterogeneous_policy(
            unif.to_heterogeneous().unwrap(),
            HostMode::Exclusive,
            p_b,
        )
        .unwrap();
        for (layer, picks) in [
            (0, [0, 9, 10, 11]),
            (1, [2, 3, 15, 16]),
            (2, [19, 20, 21, 22]),
        ] {
            assert_eq!(
                s_a.begin_pass(layer, &picks).unwrap(),
                s_b.begin_pass(layer, &picks).unwrap()
            );
            assert_eq!(s_a.slot_row(layer), s_b.slot_row(layer));
        }

        // 2. Heterogeneous SelectiveCrossPassLru works inside ExpertBankState across 2 passes.
        let het = HeterogeneousBankGeometry::new(
            24,
            4,
            vec![10, 6, 8],
            vec![4_423_680, 6_451_200, 8_355_840],
        )
        .unwrap();
        let cp = SelectiveCrossPassLru::new_heterogeneous(het.clone(), 2, vec![true, true, false])
            .expect("cross-pass het");
        let mut cp_state =
            ExpertBankState::with_heterogeneous_policy(het, HostMode::Disk, cp).expect("state");
        assert!(
            cp_state.require_uniform_geometry().is_err(),
            "non-uniform ExpertBankState must fail closed on uniform-only guard"
        );
        assert!(
            s_a.require_uniform_geometry().is_ok(),
            "uniform ExpertBankState must pass uniform-only guard"
        );
        let p0 = cp_state.begin_pass(1, &[0, 1, 10, 11]).expect("pass0 L1");
        assert!(p0.ops.iter().all(|op| usize::from(op.slot) < 6));
        let p1 = cp_state.begin_pass(1, &[12, 13, 14, 15]).expect("pass1 L1");
        assert!(p1.ops.iter().all(|op| usize::from(op.slot) < 6));
        assert_eq!(cp_state.slot_row(1).iter().filter(|&&s| s >= 0).count(), 6);
    }

    #[test]
    fn heterogeneous_state_refuses_mismatched_counts_oob_slots_and_reports_tier_record() {
        let het =
            HeterogeneousBankGeometry::new(16, 2, vec![6, 4], vec![4_423_680, 6_451_200]).unwrap();
        // Mismatched row count (layer 1 has 6 instead of 4) must be refused.
        let bad_rows = identity_rows(16, &[6, 6]);
        let refs: Vec<&[i32]> = bad_rows.iter().map(Vec::as_slice).collect();
        let counts = vec![vec![0u64; 16]; 2];
        assert!(
            ReplaceOnMissLru::from_heterogeneous_fill(het.clone(), &refs, &counts, None).is_err()
        );

        // End-to-end TierPlan -> HeterogeneousBankGeometry -> TierPlanRecord & ExpertPlacement.
        let shape = TierShape {
            layers: 4,
            experts: 64,
            top_k: 4,
            expert_bytes: 2_000_000,
        };
        let host = HostMemory::with_floor(64 << 30, 48 << 30, 0);
        let inputs = TierInputs::measured(
            shape,
            (1 << 30, 0),
            KvPlan {
                positions: 1,
                bytes_per_position: 1,
            },
            4 << 30,
            HostFrame::new(host, HostTerms::DEFAULT),
            16 << 20,
        );
        let tier = TierPlan::new(&inputs).unwrap();
        let rb = vec![1_561_600u64, 1_971_200, 2_176_000, 2_662_400];
        let curves = LayerResponseCurves {
            experts: 64,
            step: 4,
            min_slots: 8,
            max_slots: 64,
            record_bytes: rb,
            exposed_us: (0..4)
                .map(|l| {
                    (0..15)
                        .map(|i| {
                            let c = 8 + i * 4;
                            let knee = if l == 0 || l == 3 { 52.0 } else { 20.0 };
                            ((knee - c as f64).max(0.0)).powi(2)
                        })
                        .collect()
                })
                .collect(),
        };
        let (_plan, geom) = tier.plan_layer_capacities(&curves, 0.25).unwrap();
        let rec = TierPlanRecord::from_heterogeneous(&tier, &geom).unwrap();
        assert_eq!(rec.bank_bytes, geom.total_device_bytes().unwrap());
        assert_eq!(rec.cold_bytes, geom.total_cold_bytes().unwrap());
        assert_eq!(
            rec.layer_slots.as_deref(),
            Some(geom.layer_slots.as_slice())
        );

        let pin_plan = HostPinPlan::new(
            &geom.summary_uniform().unwrap(),
            HostMode::Disk,
            &host,
            &HostTerms::DEFAULT,
        )
        .unwrap();
        let placement = pin_plan
            .expert_placement_heterogeneous(&geom, TierChoice::Disk, Some(500_000_000))
            .unwrap();
        assert_eq!(
            placement.vram_bytes,
            Some(geom.total_device_bytes().unwrap())
        );
        assert_eq!(placement.slots_per_layer, None);
        assert_eq!(placement.layer_slots_min_max, Some(geom.slot_bounds()));
    }
}

#[cfg(test)]
mod disk_pass_tests {
    use super::{BankGeometry, ExpertBankState, HostMode, ReplaceOnMissLru, disk_pass};
    use crate::EngError;

    fn state() -> ExpertBankState<ReplaceOnMissLru> {
        let geometry = BankGeometry::new(1, 5, 2, 3, 32).unwrap();
        let mapping = [0, 1, 2, -1, -1];
        let policy =
            ReplaceOnMissLru::from_fill(geometry, &[&mapping], &[vec![0; 5]], None).unwrap();
        ExpertBankState::with_policy(geometry, HostMode::Disk, policy).unwrap()
    }

    #[test]
    fn disk_pass_publishes_after_hit_and_multiple_misses() {
        let mut state = state();
        let mut slots = vec![0, 1, 2];
        let mut contents = slots.clone();
        let hit = disk_pass(&mut state, 0, &[1, 2], &mut slots, |_, _| {
            panic!("hit copied")
        })
        .unwrap();
        assert!(hit.ops.is_empty());
        let mut order = Vec::new();
        let copies = disk_pass(&mut state, 0, &[3, 4], &mut slots, |slot, expert| {
            order.push((slot, expert));
            contents[slot] = expert;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            order,
            copies
                .ops
                .iter()
                .map(|op| (usize::from(op.slot), u32::from(op.incoming)))
                .collect::<Vec<_>>()
        );
        assert_eq!(order.len(), 2);
        assert_eq!(slots, contents);
        for (slot, expert) in slots.iter().enumerate() {
            assert_eq!(state.expert_in_slot(0, slot).map(u32::from), Some(*expert));
        }
    }

    #[test]
    fn disk_pass_failure_does_not_publish_and_poisons_state() {
        let mut state = state();
        let mut slots = vec![0, 1, 2];
        let before = slots.clone();
        let mut calls = 0;
        let result = disk_pass(&mut state, 0, &[3, 4], &mut slots, |_, _| {
            calls += 1;
            if calls == 2 {
                Err(EngError::BadRequest("injected".into()))
            } else {
                Ok(())
            }
        });
        assert!(result.is_err());
        assert_eq!(calls, 2);
        assert!(state.is_poisoned());
        assert_eq!(slots, before);
    }
}
