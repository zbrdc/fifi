//! Dense in-place GGUF extent table and cyclic multi-pass layer streaming driver.
//!
//! A dense model whose layers exceed device memory can stream whole layer payloads directly from
//! GGUF shard files or pinned host memory into reusable staging slots using the same
//! [`StreamPlan`] placement logic as routed-expert streaming (`LayerExperts::new(1, vec![bytes])`).
//!
//! - [`DenseLayerTable::from_tensor_spans`] validates GGUF tensor file ranges, rejects zero-length,
//!   overlapping, out-of-bounds, and intra-shard gapped spans, coalesces abutting tensors within
//!   each shard into sequential [`ShardExtent`]s, and supports layers split across multiple shards.
//! - [`CyclicLayerDriver`] drives consecutive decode or batched/speculative passes over a
//!   [`StreamPlan`], wrapping from the tail streamed layers of pass `n` into prefetching the head
//!   streamed layers of pass `n + 1` so staging slots stay busy across token boundaries.
//! - [`amortized_pass_cost`] prices effective per-token transfer bytes and latency across active
//!   sequences and speculative verification windows.

#![cfg_attr(not(test), allow(dead_code))]

use std::{
    collections::{HashSet, VecDeque},
    time::Instant,
};

use crate::{
    EngError,
    family::expert_bank::{
        extent_read::span_of,
        layer_stream::{
            ExpertTransport, Home, LayerExperts, LayerRecipe, StreamBudget, StreamPlan, UploadSet,
        },
    },
    weights::{GgufTensor, GgufType},
};

fn table_error(detail: String) -> EngError {
    EngError::Checkpoint(format!("dense layer stream: {detail}"))
}

fn driver_error(detail: String) -> EngError {
    EngError::BadRequest(format!("dense layer stream: {detail}"))
}

/// Input tensor file span assigned to a dense layer before coalescing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TensorSpan {
    pub(crate) layer_index: usize,
    pub(crate) name: String,
    pub(crate) shard_index: usize,
    pub(crate) file_offset: u64,
    pub(crate) byte_len: u64,
    pub(crate) ggml_type: GgufType,
}

impl TensorSpan {
    /// Builds a [`TensorSpan`] directly from a parsed [`GgufTensor`] assigned to `layer_index`.
    #[allow(dead_code)]
    pub(crate) fn from_gguf(layer_index: usize, tensor: &GgufTensor) -> Self {
        Self {
            layer_index,
            name: tensor.name().to_owned(),
            shard_index: tensor.shard(),
            file_offset: tensor.abs_offset(),
            byte_len: tensor.byte_len(),
            ggml_type: tensor.ggml_type(),
        }
    }
}

/// One tensor's logical location inside its layer's concatenated staging buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DenseTensorEntry {
    pub(crate) name: String,
    pub(crate) offset_in_layer: u64,
    pub(crate) byte_len: u64,
    pub(crate) ggml_type: GgufType,
}

/// One contiguous byte range inside a single GGUF shard file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShardExtent {
    pub(crate) shard_index: usize,
    pub(crate) file_offset: u64,
    pub(crate) byte_len: u64,
}

impl ShardExtent {
    /// Sector-aligned `(span, delta)` needed to read this extent via direct I/O (`extent_read`).
    pub(crate) fn direct_read_span(&self) -> Result<(usize, usize), EngError> {
        let len = usize::try_from(self.byte_len).map_err(|_| {
            table_error(format!(
                "extent of {} bytes on shard {} overflows usize",
                self.byte_len, self.shard_index
            ))
        })?;
        Ok(span_of(self.file_offset, len))
    }
}

/// Coalesced file extents and tensor table for one dense layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DenseLayerExtent {
    pub(crate) layer_index: usize,
    pub(crate) total_bytes: u64,
    pub(crate) extents: Vec<ShardExtent>,
    pub(crate) tensors: Vec<DenseTensorEntry>,
}

impl DenseLayerExtent {
    /// Produces the single-expert [`LayerExperts`] descriptor consumed by [`StreamPlan::choose`].
    pub(crate) fn as_layer_experts(&self) -> Result<LayerExperts, EngError> {
        LayerExperts::new(1, vec![self.total_bytes])
    }
}

/// Validated per-layer GGUF extent table for in-place dense layer streaming.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DenseLayerTable {
    layers: Vec<DenseLayerExtent>,
    total_bytes: u64,
}

impl DenseLayerTable {
    /// Validates and coalesces `spans` across `layer_count` layers and `shard_sizes` files.
    ///
    /// Invariants enforced:
    /// - `layer_count > 0` and `shard_sizes` is non-empty.
    /// - Every span has a non-empty name, `byte_len > 0`, valid `layer_index`, valid `shard_index`,
    ///   and `file_offset + byte_len <= shard_sizes[shard_index]`.
    /// - No two spans anywhere in the table overlap on the same shard.
    /// - Every layer has at least one tensor and no duplicate tensor names.
    /// - Within a single shard, a layer's tensors must abut with zero gap so they coalesce into one
    ///   contiguous [`ShardExtent`]; layers split across two (or more) shards yield one contiguous
    ///   [`ShardExtent`] per shard in shard order.
    pub(crate) fn from_tensor_spans(
        layer_count: usize,
        shard_sizes: &[u64],
        spans: &[TensorSpan],
    ) -> Result<Self, EngError> {
        if layer_count == 0 {
            return Err(table_error("layer_count must be at least 1".to_owned()));
        }
        if shard_sizes.is_empty() {
            return Err(table_error(
                "at least one shard size is required".to_owned(),
            ));
        }

        // Validate every span and prepare global shard-ordered overlap check.
        let mut global_ranges: Vec<(usize, u64, u64, &str)> = Vec::with_capacity(spans.len());
        let mut by_layer: Vec<Vec<&TensorSpan>> = vec![Vec::new(); layer_count];
        for span in spans {
            if span.name.is_empty() {
                return Err(table_error("tensor span has an empty name".to_owned()));
            }
            if span.layer_index >= layer_count {
                return Err(table_error(format!(
                    "tensor {} names layer {} outside 0..{layer_count}",
                    span.name, span.layer_index
                )));
            }
            if span.byte_len == 0 {
                return Err(table_error(format!(
                    "tensor {} in layer {} has zero byte length",
                    span.name, span.layer_index
                )));
            }
            let Some(&shard_len) = shard_sizes.get(span.shard_index) else {
                return Err(table_error(format!(
                    "tensor {} references shard {} outside 0..{}",
                    span.name,
                    span.shard_index,
                    shard_sizes.len()
                )));
            };
            let end = span.file_offset.checked_add(span.byte_len).ok_or_else(|| {
                table_error(format!(
                    "tensor {} file range overflows u64 ({} + {})",
                    span.name, span.file_offset, span.byte_len
                ))
            })?;
            if end > shard_len {
                return Err(table_error(format!(
                    "tensor {} range {}..{end} exceeds shard {} length {shard_len}",
                    span.name, span.file_offset, span.shard_index
                )));
            }
            global_ranges.push((span.shard_index, span.file_offset, end, &span.name));
            by_layer[span.layer_index].push(span);
        }

        global_ranges.sort_by_key(|&(shard, start, end, _)| (shard, start, end));
        for pair in global_ranges.windows(2) {
            if pair[0].0 == pair[1].0 && pair[0].2 > pair[1].1 {
                return Err(table_error(format!(
                    "overlapping spans on shard {}: {} ({}..{}) and {} ({}..{})",
                    pair[0].0, pair[0].3, pair[0].1, pair[0].2, pair[1].3, pair[1].1, pair[1].2
                )));
            }
        }

        let mut layers = Vec::with_capacity(layer_count);
        let mut total_bytes = 0u64;
        for (layer_index, mut layer_spans) in by_layer.into_iter().enumerate() {
            if layer_spans.is_empty() {
                return Err(table_error(format!("layer {layer_index} has no tensors")));
            }
            layer_spans.sort_by_key(|span| (span.shard_index, span.file_offset));

            let mut seen_names = HashSet::with_capacity(layer_spans.len());
            let mut extents: Vec<ShardExtent> = Vec::new();
            let mut tensors = Vec::with_capacity(layer_spans.len());
            let mut layer_cursor = 0u64;

            for span in layer_spans {
                if !seen_names.insert(span.name.as_str()) {
                    return Err(table_error(format!(
                        "duplicate tensor name {} in layer {layer_index}",
                        span.name
                    )));
                }
                match extents.last_mut() {
                    Some(last) if last.shard_index == span.shard_index => {
                        let last_end = last.file_offset + last.byte_len;
                        if span.file_offset > last_end {
                            return Err(table_error(format!(
                                "non-contiguous gap of {} bytes before tensor {} in layer {layer_index} on shard {}",
                                span.file_offset - last_end,
                                span.name,
                                span.shard_index
                            )));
                        }
                        if span.file_offset < last_end {
                            return Err(table_error(format!(
                                "overlapping tensor {} in layer {layer_index} on shard {}",
                                span.name, span.shard_index
                            )));
                        }
                        last.byte_len =
                            last.byte_len.checked_add(span.byte_len).ok_or_else(|| {
                                table_error(format!(
                                    "layer {layer_index} extent length overflows u64"
                                ))
                            })?;
                    }
                    _ => {
                        extents.push(ShardExtent {
                            shard_index: span.shard_index,
                            file_offset: span.file_offset,
                            byte_len: span.byte_len,
                        });
                    }
                }
                tensors.push(DenseTensorEntry {
                    name: span.name.clone(),
                    offset_in_layer: layer_cursor,
                    byte_len: span.byte_len,
                    ggml_type: span.ggml_type,
                });
                layer_cursor = layer_cursor.checked_add(span.byte_len).ok_or_else(|| {
                    table_error(format!("layer {layer_index} byte total overflows u64"))
                })?;
            }

            total_bytes = total_bytes.checked_add(layer_cursor).ok_or_else(|| {
                table_error("total dense layer table bytes overflow u64".to_owned())
            })?;
            layers.push(DenseLayerExtent {
                layer_index,
                total_bytes: layer_cursor,
                extents,
                tensors,
            });
        }

        Ok(Self {
            layers,
            total_bytes,
        })
    }

    pub(crate) fn layers(&self) -> &[DenseLayerExtent] {
        &self.layers
    }

    pub(crate) fn layer(&self, index: usize) -> Option<&DenseLayerExtent> {
        self.layers.get(index)
    }

    pub(crate) fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Converts every dense layer into `LayerExperts::new(1, vec![layer_bytes])` for
    /// [`StreamPlan::choose`].
    pub(crate) fn to_layer_experts(&self) -> Result<Vec<LayerExperts>, EngError> {
        self.layers
            .iter()
            .map(DenseLayerExtent::as_layer_experts)
            .collect()
    }

    /// Builds [`LayerExperts`] descriptors and chooses a [`StreamPlan`] under `budget`.
    pub(crate) fn choose_stream_plan(
        &self,
        budget: StreamBudget,
    ) -> Result<(Vec<LayerExperts>, StreamPlan), EngError> {
        let descriptors = self.to_layer_experts()?;
        let plan = StreamPlan::choose(&descriptors, budget)?;
        Ok((descriptors, plan))
    }
}

/// Effective per-token transfer cost across concurrent sequences and verification windows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AmortizedPassCost {
    pub(crate) streamed_bytes: u64,
    pub(crate) bw_gb_s: f64,
    pub(crate) active_rows: usize,
    pub(crate) verify_rows: usize,
    /// Total token rows amortized across one full pass (`active_rows * verify_rows`).
    pub(crate) effective_rows: usize,
    /// Total transfer wall time of one full weight pass at `bw_gb_s`, in milliseconds.
    pub(crate) pass_ms: f64,
    /// Effective weight bytes streamed per token row.
    pub(crate) bytes_per_token: f64,
    /// Effective transfer time per token row, in milliseconds.
    pub(crate) ms_per_token: f64,
    /// Bandwidth-ceiling token throughput (`effective_rows / pass_seconds`).
    pub(crate) tokens_per_second: f64,
}

/// Prices the effective per-token read cost of streaming `streamed_bytes` at `bw_gb_s` GB/s across
/// `active_rows` concurrent sequences each verifying `verify_rows` tokens in one pass.
pub(crate) fn amortized_pass_cost(
    streamed_bytes: u64,
    bw_gb_s: f64,
    active_rows: usize,
    verify_rows: usize,
) -> Result<AmortizedPassCost, EngError> {
    if !bw_gb_s.is_finite() || bw_gb_s <= 0.0 {
        return Err(driver_error(format!(
            "bandwidth {bw_gb_s} GB/s must be finite and positive"
        )));
    }
    if active_rows == 0 || verify_rows == 0 {
        return Err(driver_error(format!(
            "active_rows ({active_rows}) and verify_rows ({verify_rows}) must be positive"
        )));
    }
    let effective_rows = active_rows
        .checked_mul(verify_rows)
        .ok_or_else(|| driver_error("active_rows * verify_rows overflows usize".to_owned()))?;
    let pass_seconds = streamed_bytes as f64 / (bw_gb_s * 1e9);
    let pass_ms = pass_seconds * 1e3;
    let denom = effective_rows as f64;
    let bytes_per_token = streamed_bytes as f64 / denom;
    let ms_per_token = pass_ms / denom;
    let tokens_per_second = if pass_seconds > 0.0 {
        denom / pass_seconds
    } else {
        f64::INFINITY
    };
    Ok(AmortizedPassCost {
        streamed_bytes,
        bw_gb_s,
        active_rows,
        verify_rows,
        effective_rows,
        pass_ms,
        bytes_per_token,
        ms_per_token,
        tokens_per_second,
    })
}

struct CyclicFlight<T> {
    pass_index: u64,
    layer: usize,
    slot: usize,
    ticket: T,
}

/// Per-pass execution summary from [`CyclicLayerDriver`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CyclicPassReport {
    pub(crate) pass_index: u64,
    pub(crate) moved_bytes: u64,
    pub(crate) copy_seconds: f64,
    pub(crate) exposed_seconds: f64,
    pub(crate) hidden_seconds: f64,
    pub(crate) wrap_prefetches_issued: u64,
}

/// Summary of speculatively prefetched flights drained on [`CyclicLayerDriver::finish_and_drain`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct DrainReport {
    pub(crate) drained_flights: u64,
    pub(crate) drained_bytes: u64,
    pub(crate) drained_copy_seconds: f64,
}

/// Cumulative counters tracked by [`CyclicLayerDriver`] across all passes.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct CyclicStats {
    pub(crate) passes_completed: u64,
    pub(crate) wrap_prefetches_issued: u64,
    pub(crate) total_bytes_moved: u64,
    pub(crate) total_copy_seconds: f64,
    pub(crate) exposed_seconds: f64,
    pub(crate) hidden_seconds: f64,
    pub(crate) drained_flights: u64,
    pub(crate) drained_bytes: u64,
}

impl CyclicStats {
    /// Share of transfer latency hidden behind compute (`hidden / total_copy`).
    pub(crate) fn overlap_ratio(&self) -> f64 {
        if self.total_copy_seconds > 0.0 {
            (self.hidden_seconds / self.total_copy_seconds).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }
}

/// Cyclic multi-pass layer streaming scheduler over a [`StreamPlan`].
///
/// While single-pass `LayerMajor` stops prefetching at the last streamed layer of a prompt,
/// `CyclicLayerDriver` wraps around from the tail streamed layers of pass `n` into prefetching the
/// first streamed layer(s) of pass `n + 1` into alternate staging slots. When generation ends,
/// [`Self::finish_and_drain`] waits on and releases any in-flight speculative wrap-around slots.
pub(crate) struct CyclicLayerDriver<'a, T: ExpertTransport> {
    plan: &'a StreamPlan,
    layers: &'a [LayerExperts],
    transport: T,
    streamed: Vec<usize>,
    free: Vec<usize>,
    flights: VecDeque<CyclicFlight<T::Ticket>>,
    prefetch_pass: u64,
    prefetch_cursor: usize,
    next_pass: u64,
    stats: CyclicStats,
}

impl<'a, T: ExpertTransport> CyclicLayerDriver<'a, T> {
    pub(crate) fn new(
        plan: &'a StreamPlan,
        layers: &'a [LayerExperts],
        transport: T,
    ) -> Result<Self, EngError> {
        if plan.layers() != layers.len() {
            return Err(driver_error(format!(
                "plan places {} layers, model has {}",
                plan.layers(),
                layers.len()
            )));
        }
        let streamed = plan.streamed();
        if !streamed.is_empty() && plan.staging_slots() == 0 {
            return Err(driver_error(
                "streamed layers require at least one staging slot".to_owned(),
            ));
        }
        Ok(Self {
            plan,
            layers,
            transport,
            streamed,
            free: (0..plan.staging_slots()).rev().collect(),
            flights: VecDeque::new(),
            prefetch_pass: 0,
            prefetch_cursor: 0,
            next_pass: 0,
            stats: CyclicStats::default(),
        })
    }

    pub(crate) fn transport(&self) -> &T {
        &self.transport
    }

    pub(crate) fn stats(&self) -> CyclicStats {
        self.stats
    }

    /// Number of transfers currently queued in staging slots.
    pub(crate) fn in_flight(&self) -> usize {
        self.flights.len()
    }

    /// Fills any free staging slots ahead of `self.next_pass`. Call before the first pass to
    /// overlap initial weight transfers with embedding lookup.
    pub(crate) fn warm(&mut self) -> Result<(), EngError> {
        let _ = self.fill_prefetch_slots(self.next_pass, true)?;
        Ok(())
    }

    /// Runs one full pass across all layers, wrapping tail prefetches into pass `n + 1` so
    /// staging slots remain active across consecutive token passes.
    pub(crate) fn run_pass(
        &mut self,
        recipe: &mut impl LayerRecipe,
    ) -> Result<CyclicPassReport, EngError> {
        self.run_pass_inner(recipe, true)
    }

    /// Runs one full pass without wrapping prefetches into a subsequent pass.
    pub(crate) fn run_final_pass(
        &mut self,
        recipe: &mut impl LayerRecipe,
    ) -> Result<CyclicPassReport, EngError> {
        self.run_pass_inner(recipe, false)
    }

    fn run_pass_inner(
        &mut self,
        recipe: &mut impl LayerRecipe,
        allow_wrap: bool,
    ) -> Result<CyclicPassReport, EngError> {
        if recipe.layers() != self.layers.len() {
            return Err(driver_error(format!(
                "recipe has {} layers, plan has {}",
                recipe.layers(),
                self.layers.len()
            )));
        }
        let pass_index = self.next_pass;
        let mut wrap_issued = self.fill_prefetch_slots(pass_index, allow_wrap)?;
        let mut moved_bytes = 0u64;
        let mut copy_seconds = 0.0f64;
        let mut per_layer_exposed = vec![0.0f64; self.layers.len()];

        for (layer, exposed_slot) in per_layer_exposed.iter_mut().enumerate() {
            let slot = if self.plan.home(layer) == Home::Card {
                None
            } else {
                let flight = self.flights.pop_front().ok_or_else(|| {
                    driver_error(format!(
                        "pass {pass_index} layer {layer} has no transfer in flight"
                    ))
                })?;
                if flight.pass_index != pass_index || flight.layer != layer {
                    return Err(driver_error(format!(
                        "in-flight transfer is pass {} layer {}, expected pass {pass_index} layer {layer}",
                        flight.pass_index, flight.layer
                    )));
                }
                let waited = Instant::now();
                let done = self.transport.wait(flight.ticket)?;
                *exposed_slot += waited.elapsed().as_secs_f64();
                moved_bytes += done.bytes;
                copy_seconds += done.seconds;
                Some(flight.slot)
            };

            for piece in 0..recipe.pieces() {
                let _ = recipe.route(layer, piece)?;
                recipe.visit(layer, piece, slot)?;
            }

            if let Some(slot) = slot {
                self.transport.release(slot)?;
                self.free.push(slot);
                wrap_issued += self.fill_prefetch_slots(pass_index, allow_wrap)?;
            }
        }

        // Replace host waits with transport-measured compute-stream stalls when reported.
        let mut device_stalls: Vec<Option<f64>> = vec![None; self.layers.len()];
        for (layer, seconds) in self.transport.take_stalls()? {
            if let Some(entry) = device_stalls.get_mut(layer) {
                *entry = Some(entry.unwrap_or(0.0) + seconds);
            }
        }
        for (exposed, stall) in per_layer_exposed.iter_mut().zip(device_stalls) {
            if let Some(seconds) = stall {
                *exposed = seconds;
            }
        }

        let exposed_seconds: f64 = per_layer_exposed.iter().sum();
        let hidden_seconds = (copy_seconds - exposed_seconds).max(0.0);

        self.next_pass += 1;
        self.stats.passes_completed += 1;
        self.stats.wrap_prefetches_issued += wrap_issued;
        self.stats.total_bytes_moved += moved_bytes;
        self.stats.total_copy_seconds += copy_seconds;
        self.stats.exposed_seconds += exposed_seconds;
        self.stats.hidden_seconds += hidden_seconds;

        Ok(CyclicPassReport {
            pass_index,
            moved_bytes,
            copy_seconds,
            exposed_seconds,
            hidden_seconds,
            wrap_prefetches_issued: wrap_issued,
        })
    }

    fn fill_prefetch_slots(
        &mut self,
        current_pass: u64,
        allow_wrap: bool,
    ) -> Result<u64, EngError> {
        if self.streamed.is_empty() {
            return Ok(0);
        }
        let mut wrap_issued = 0u64;
        while !self.free.is_empty() {
            if !allow_wrap && self.prefetch_pass > current_pass {
                break;
            }
            let layer = self.streamed[self.prefetch_cursor];
            let pass_for_flight = self.prefetch_pass;
            let slot = self.free.pop().expect("free staging slot");
            let ticket = match self.transport.begin(layer, &UploadSet::Whole, slot) {
                Ok(ticket) => ticket,
                Err(error) => {
                    self.free.push(slot);
                    return Err(error);
                }
            };
            self.flights.push_back(CyclicFlight {
                pass_index: pass_for_flight,
                layer,
                slot,
                ticket,
            });
            if pass_for_flight > current_pass {
                wrap_issued += 1;
            }
            self.prefetch_cursor += 1;
            if self.prefetch_cursor == self.streamed.len() {
                self.prefetch_cursor = 0;
                self.prefetch_pass += 1;
            }
        }
        Ok(wrap_issued)
    }

    /// Completes and releases every remaining speculative wrap-around flight so no transport
    /// ticket or staging slot is left dangling at the end of a request.
    pub(crate) fn finish_and_drain(&mut self) -> Result<DrainReport, EngError> {
        let mut report = DrainReport::default();
        while let Some(flight) = self.flights.pop_front() {
            let done = self.transport.wait(flight.ticket)?;
            self.transport.release(flight.slot)?;
            self.free.push(flight.slot);
            report.drained_flights += 1;
            report.drained_bytes += done.bytes;
            report.drained_copy_seconds += done.seconds;
        }
        let _ = self.transport.take_stalls()?;
        self.stats.drained_flights += report.drained_flights;
        self.stats.drained_bytes += report.drained_bytes;
        self.stats.total_bytes_moved += report.drained_bytes;
        self.stats.total_copy_seconds += report.drained_copy_seconds;
        self.prefetch_pass = self.next_pass;
        self.prefetch_cursor = 0;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::expert_bank::layer_stream::{Picks, TransferReport};
    use std::cell::RefCell;

    const MIB: u64 = 1 << 20;

    fn span(
        layer_index: usize,
        name: &str,
        shard_index: usize,
        file_offset: u64,
        byte_len: u64,
        ggml_type: GgufType,
    ) -> TensorSpan {
        TensorSpan {
            layer_index,
            name: name.to_owned(),
            shard_index,
            file_offset,
            byte_len,
            ggml_type,
        }
    }

    #[test]
    fn single_shard_coalescing_and_two_shard_split_layer_extents() {
        // Layer 0: three abutting tensors on shard 0 -> coalesces into 1 ShardExtent.
        // Layer 1: two abutting tensors at the tail of shard 0 + two abutting tensors at the start
        //          of shard 1 -> produces 2 ShardExtents with exact offset_in_layer continuity.
        let spans = vec![
            span(0, "blk.0.attn_q.weight", 0, 4_096, 4 * MIB, GgufType::Q4K),
            span(
                0,
                "blk.0.attn_k.weight",
                0,
                4_096 + 4 * MIB,
                2 * MIB,
                GgufType::Q4K,
            ),
            span(
                0,
                "blk.0.ffn_gate.weight",
                0,
                4_096 + 6 * MIB,
                6 * MIB,
                GgufType::Q4K,
            ),
            // Out-of-order input within layer 1 to prove deterministic sorting.
            span(
                1,
                "blk.1.ffn_down.weight",
                1,
                8_192 + 5 * MIB,
                3 * MIB,
                GgufType::F16,
            ),
            span(
                1,
                "blk.1.attn_v.weight",
                0,
                4_096 + 15 * MIB,
                MIB,
                GgufType::Q4K,
            ),
            span(
                1,
                "blk.1.attn_q.weight",
                0,
                4_096 + 12 * MIB,
                3 * MIB,
                GgufType::Q4K,
            ),
            span(1, "blk.1.ffn_gate.weight", 1, 8_192, 5 * MIB, GgufType::F16),
        ];
        let shard_sizes = [4_096 + 16 * MIB, 8_192 + 8 * MIB];
        let table = DenseLayerTable::from_tensor_spans(2, &shard_sizes, &spans).unwrap();

        assert_eq!(table.layers().len(), 2);
        assert_eq!(table.total_bytes(), 24 * MIB);

        // Layer 0 coalesced into a single contiguous ShardExtent.
        let l0 = table.layer(0).unwrap();
        assert_eq!(l0.total_bytes, 12 * MIB);
        assert_eq!(
            l0.extents,
            vec![ShardExtent {
                shard_index: 0,
                file_offset: 4_096,
                byte_len: 12 * MIB,
            }]
        );
        assert_eq!(l0.tensors.len(), 3);
        assert_eq!(l0.tensors[0].offset_in_layer, 0);
        assert_eq!(l0.tensors[1].offset_in_layer, 4 * MIB);
        assert_eq!(l0.tensors[2].offset_in_layer, 6 * MIB);

        // Layer 1 split across shard 0 (4 MiB) and shard 1 (8 MiB).
        let l1 = table.layer(1).unwrap();
        assert_eq!(l1.total_bytes, 12 * MIB);
        assert_eq!(
            l1.extents,
            vec![
                ShardExtent {
                    shard_index: 0,
                    file_offset: 4_096 + 12 * MIB,
                    byte_len: 4 * MIB,
                },
                ShardExtent {
                    shard_index: 1,
                    file_offset: 8_192,
                    byte_len: 8 * MIB,
                },
            ]
        );
        assert_eq!(l1.tensors[0].name, "blk.1.attn_q.weight");
        assert_eq!(l1.tensors[0].offset_in_layer, 0);
        assert_eq!(l1.tensors[1].name, "blk.1.attn_v.weight");
        assert_eq!(l1.tensors[1].offset_in_layer, 3 * MIB);
        assert_eq!(l1.tensors[2].name, "blk.1.ffn_gate.weight");
        assert_eq!(l1.tensors[2].offset_in_layer, 4 * MIB);
        assert_eq!(l1.tensors[3].name, "blk.1.ffn_down.weight");
        assert_eq!(l1.tensors[3].offset_in_layer, 9 * MIB);

        // Direct-read span helper aligns cleanly.
        let (aligned_span, delta) = l0.extents[0].direct_read_span().unwrap();
        assert_eq!(delta, 0);
        assert_eq!(aligned_span as u64, 12 * MIB);
    }

    #[test]
    fn table_refuses_overlaps_gaps_zero_length_and_oob_and_feeds_stream_plan() {
        // Overlap within a layer.
        let overlap = vec![
            span(0, "a", 0, 0, 4_096, GgufType::Q4K),
            span(0, "b", 0, 2_048, 4_096, GgufType::Q4K),
        ];
        assert!(matches!(
            DenseLayerTable::from_tensor_spans(1, &[16_384], &overlap),
            Err(EngError::Checkpoint(_))
        ));

        // Cross-layer overlap on the same shard.
        let cross_overlap = vec![
            span(0, "l0", 0, 0, 8_192, GgufType::Q4K),
            span(1, "l1", 0, 4_096, 8_192, GgufType::Q4K),
        ];
        assert!(matches!(
            DenseLayerTable::from_tensor_spans(2, &[16_384], &cross_overlap),
            Err(EngError::Checkpoint(_))
        ));

        // Intra-shard gap within one layer is refused.
        let gap = vec![
            span(0, "a", 0, 0, 4_096, GgufType::Q4K),
            span(0, "b", 0, 8_192, 4_096, GgufType::Q4K),
        ];
        assert!(matches!(
            DenseLayerTable::from_tensor_spans(1, &[16_384], &gap),
            Err(EngError::Checkpoint(_))
        ));

        // Zero-length span is refused.
        let zero = vec![span(0, "a", 0, 0, 0, GgufType::Q4K)];
        assert!(matches!(
            DenseLayerTable::from_tensor_spans(1, &[16_384], &zero),
            Err(EngError::Checkpoint(_))
        ));

        // Out-of-bounds end offset is refused.
        let oob = vec![span(0, "a", 0, 8_192, 16_384, GgufType::Q4K)];
        assert!(matches!(
            DenseLayerTable::from_tensor_spans(1, &[16_384], &oob),
            Err(EngError::Checkpoint(_))
        ));

        // Valid 5-layer table plugs straight into StreamPlan::choose via LayerExperts::new(1, ...).
        let spans: Vec<TensorSpan> = (0..5)
            .map(|l| {
                span(
                    l,
                    &format!("blk.{l}.w"),
                    0,
                    l as u64 * 10 * MIB,
                    10 * MIB,
                    GgufType::Q4K,
                )
            })
            .collect();
        let table = DenseLayerTable::from_tensor_spans(5, &[50 * MIB], &spans).unwrap();
        let (descriptors, plan) = table
            .choose_stream_plan(StreamBudget {
                card_bytes: 30 * MIB, // 1 resident + 2 staging slots
                host_bytes: 20 * MIB, // 2 pinned + 2 disk
                staging_slots: 2,
            })
            .unwrap();
        assert_eq!(descriptors.len(), 5);
        assert!(
            descriptors
                .iter()
                .all(|d| d.experts == 1 && d.bytes() == 10 * MIB)
        );
        assert_eq!(plan.staging_slots(), 2);
        assert_eq!(plan.staging_bytes(), 20 * MIB);
        assert_eq!(plan.resident_bytes(), 10 * MIB);
        assert_eq!(plan.pinned_bytes(), 20 * MIB);
        assert_eq!(plan.disk_bytes(), 20 * MIB);
        assert_eq!(plan.streamed().len(), 4);
    }

    #[test]
    fn amortized_pass_cost_scales_with_active_sequences_and_verify_windows() {
        let solo = amortized_pass_cost(30_000_000_000, 30.0, 1, 1).unwrap();
        assert_eq!(solo.effective_rows, 1);
        assert!((solo.pass_ms - 1_000.0).abs() < 1e-6);
        assert!((solo.ms_per_token - 1_000.0).abs() < 1e-6);
        assert!((solo.tokens_per_second - 1.0).abs() < 1e-6);

        let batched = amortized_pass_cost(30_000_000_000, 30.0, 4, 4).unwrap();
        assert_eq!(batched.effective_rows, 16);
        assert!((batched.bytes_per_token - 30_000_000_000.0 / 16.0).abs() < 1e-3);
        assert!((batched.ms_per_token - 62.5).abs() < 1e-6);
        assert!((batched.tokens_per_second - 16.0).abs() < 1e-6);

        assert!(amortized_pass_cost(1_000, 0.0, 1, 1).is_err());
        assert!(amortized_pass_cost(1_000, f64::NAN, 1, 1).is_err());
        assert!(amortized_pass_cost(1_000, 10.0, 0, 1).is_err());
        assert!(amortized_pass_cost(1_000, 10.0, 1, 0).is_err());
    }

    // ---- CyclicLayerDriver tests over deterministic fake transport & recipe ----

    #[derive(Default)]
    struct EventLog {
        events: Vec<String>,
    }

    struct FakeTransport<'a> {
        log: &'a RefCell<EventLog>,
        layers: Vec<LayerExperts>,
        copy_s: f64,
        /// Current owner of each staging slot: `Some((layer, seq))` while occupied.
        slot_owner: Vec<Option<usize>>,
        next_stalls: Vec<(usize, f64)>,
        active_tickets: usize,
    }

    impl ExpertTransport for FakeTransport<'_> {
        type Ticket = (usize, usize, u64);

        fn begin(
            &mut self,
            layer: usize,
            set: &UploadSet,
            slot: usize,
        ) -> Result<Self::Ticket, EngError> {
            assert!(
                self.slot_owner[slot].is_none(),
                "slot {slot} collision: still held by layer {:?}",
                self.slot_owner[slot]
            );
            assert_eq!(*set, UploadSet::Whole);
            self.slot_owner[slot] = Some(layer);
            self.active_tickets += 1;
            self.log
                .borrow_mut()
                .events
                .push(format!("begin L{layer} s{slot}"));
            Ok((layer, slot, self.layers[layer].bytes()))
        }

        fn wait(&mut self, ticket: Self::Ticket) -> Result<TransferReport, EngError> {
            self.active_tickets = self
                .active_tickets
                .checked_sub(1)
                .expect("wait without active ticket");
            self.log
                .borrow_mut()
                .events
                .push(format!("wait L{} s{}", ticket.0, ticket.1));
            Ok(TransferReport {
                bytes: ticket.2,
                seconds: self.copy_s,
            })
        }

        fn release(&mut self, slot: usize) -> Result<(), EngError> {
            let held = self.slot_owner[slot].take().expect("release of empty slot");
            self.log
                .borrow_mut()
                .events
                .push(format!("release L{held} s{slot}"));
            Ok(())
        }

        fn take_stalls(&mut self) -> Result<Vec<(usize, f64)>, EngError> {
            Ok(std::mem::take(&mut self.next_stalls))
        }
    }

    struct DenseRecipe<'a> {
        log: &'a RefCell<EventLog>,
        layers: usize,
        pieces: Vec<usize>,
    }

    impl LayerRecipe for DenseRecipe<'_> {
        fn layers(&self) -> usize {
            self.layers
        }

        fn pieces(&self) -> usize {
            self.pieces.len()
        }

        fn rows(&self, piece: usize) -> usize {
            self.pieces[piece]
        }

        fn predict(&mut self, _layer: usize) -> Option<Vec<u32>> {
            None
        }

        fn route(&mut self, _layer: usize, _piece: usize) -> Result<Option<Picks>, EngError> {
            Ok(None)
        }

        fn visit(
            &mut self,
            layer: usize,
            piece: usize,
            slot: Option<usize>,
        ) -> Result<(), EngError> {
            self.log
                .borrow_mut()
                .events
                .push(format!("visit L{layer} p{piece} {slot:?}"));
            Ok(())
        }
    }

    #[test]
    fn cyclic_driver_wraps_tail_into_next_pass_layer_zero_with_zero_slot_collision_and_clean_drain()
    {
        // 4 dense layers, all streamed across 2 staging slots.
        let layers: Vec<LayerExperts> = (0..4)
            .map(|_| LayerExperts::new(1, vec![8 * MIB]).unwrap())
            .collect();
        let plan = StreamPlan::choose(
            &layers,
            StreamBudget {
                card_bytes: 16 * MIB, // 2 staging slots, 0 resident
                host_bytes: 32 * MIB,
                staging_slots: 2,
            },
        )
        .unwrap();
        assert_eq!(plan.streamed(), vec![0, 1, 2, 3]);

        let log = RefCell::new(EventLog::default());
        let transport = FakeTransport {
            log: &log,
            layers: layers.clone(),
            copy_s: 0.02,
            slot_owner: vec![None; 2],
            next_stalls: vec![(0, 0.005), (1, 0.005), (2, 0.005), (3, 0.005)],
            active_tickets: 0,
        };
        let mut driver = CyclicLayerDriver::new(&plan, &layers, transport).unwrap();
        let mut recipe = DenseRecipe {
            log: &log,
            layers: 4,
            pieces: vec![4], // e.g., 4-token verify window
        };

        // Pass 0: during L2 release, pass 1's L0 must prefetch into slot 0 BEFORE L3 visits in slot 1.
        let p0 = driver.run_pass(&mut recipe).unwrap();
        assert_eq!(p0.pass_index, 0);
        assert_eq!(p0.moved_bytes, 4 * 8 * MIB);
        assert_eq!(p0.wrap_prefetches_issued, 2);
        assert!((p0.copy_seconds - 0.08).abs() < 1e-9);
        assert!((p0.exposed_seconds - 0.02).abs() < 1e-9);
        assert!((p0.hidden_seconds - 0.06).abs() < 1e-9);
        assert_eq!(
            driver.in_flight(),
            2,
            "L0 and L1 of pass 1 already in flight"
        );

        let events_after_p0 = log.borrow().events.clone();
        let l3_visit = events_after_p0
            .iter()
            .position(|e| e == "visit L3 p0 Some(1)")
            .expect("L3 visit in slot 1");
        let second_l0_begin = events_after_p0
            .iter()
            .enumerate()
            .filter(|(_, e)| *e == "begin L0 s0")
            .nth(1)
            .map(|(idx, _)| idx)
            .expect("wrap-around prefetch of pass 1 L0 into slot 0");
        assert!(
            second_l0_begin < l3_visit,
            "pass 1 L0 must be prefetched into slot 0 before pass 0 L3 visits slot 1: {events_after_p0:?}"
        );

        // Pass 1 consumes the already-in-flight L0 and L1 seamlessly, then wraps into pass 2.
        let p1 = driver.run_pass(&mut recipe).unwrap();
        assert_eq!(p1.pass_index, 1);
        assert_eq!(p1.moved_bytes, 4 * 8 * MIB);
        assert_eq!(p1.wrap_prefetches_issued, 2);
        assert_eq!(driver.in_flight(), 2);

        // Pass 2 as final pass consumes in-flight pass 2 L0/L1 and issues no pass 3 wrap prefetch.
        let p2 = driver.run_final_pass(&mut recipe).unwrap();
        assert_eq!(p2.pass_index, 2);
        assert_eq!(p2.wrap_prefetches_issued, 0);
        assert_eq!(driver.in_flight(), 0);

        // Run one more wrapping pass, then verify finish_and_drain releases all in-flight slots.
        let p3 = driver.run_pass(&mut recipe).unwrap();
        assert_eq!(p3.pass_index, 3);
        assert_eq!(driver.in_flight(), 2);

        let drain = driver.finish_and_drain().unwrap();
        assert_eq!(drain.drained_flights, 2);
        assert_eq!(drain.drained_bytes, 2 * 8 * MIB);
        assert_eq!(driver.in_flight(), 0);
        assert_eq!(driver.transport().active_tickets, 0);
        assert!(driver.transport().slot_owner.iter().all(Option::is_none));

        let stats = driver.stats();
        assert_eq!(stats.passes_completed, 4);
        assert_eq!(stats.wrap_prefetches_issued, 6);
        assert_eq!(stats.drained_flights, 2);
        assert_eq!(stats.drained_bytes, 2 * 8 * MIB);
        assert_eq!(stats.total_bytes_moved, 18 * 8 * MIB);
        assert!(stats.overlap_ratio() > 0.7);
    }

    #[test]
    fn cyclic_driver_handles_mixed_resident_and_streamed_layers_and_all_resident_plans() {
        // 5 layers: 1 resident (L0 on card), 4 streamed (L1..L4).
        let layers: Vec<LayerExperts> = (0..5)
            .map(|_| LayerExperts::new(1, vec![4 * MIB]).unwrap())
            .collect();
        let plan = StreamPlan::choose(
            &layers,
            StreamBudget {
                card_bytes: 12 * MIB, // 1 resident + 2 staging slots
                host_bytes: 16 * MIB,
                staging_slots: 2,
            },
        )
        .unwrap();
        assert_eq!(plan.home(0), Home::Card);
        assert_eq!(plan.streamed(), vec![1, 2, 3, 4]);

        let log = RefCell::new(EventLog::default());
        let transport = FakeTransport {
            log: &log,
            layers: layers.clone(),
            copy_s: 0.01,
            slot_owner: vec![None; 2],
            next_stalls: Vec::new(),
            active_tickets: 0,
        };
        let mut driver = CyclicLayerDriver::new(&plan, &layers, transport).unwrap();
        let mut recipe = DenseRecipe {
            log: &log,
            layers: 5,
            pieces: vec![1],
        };
        driver.warm().unwrap();
        assert_eq!(driver.in_flight(), 2);
        let p0 = driver.run_pass(&mut recipe).unwrap();
        assert_eq!(p0.moved_bytes, 4 * 4 * MIB);
        assert_eq!(p0.wrap_prefetches_issued, 2);
        let drain = driver.finish_and_drain().unwrap();
        assert_eq!(drain.drained_flights, 2);
        assert!(driver.transport().slot_owner.iter().all(Option::is_none));

        // All-resident model: zero transfers, zero wrap prefetches, clean drain.
        let resident_plan = StreamPlan::choose(
            &layers,
            StreamBudget {
                card_bytes: 20 * MIB,
                host_bytes: 0,
                staging_slots: 2,
            },
        )
        .unwrap();
        let log2 = RefCell::new(EventLog::default());
        let transport2 = FakeTransport {
            log: &log2,
            layers: layers.clone(),
            copy_s: 0.01,
            slot_owner: Vec::new(),
            next_stalls: Vec::new(),
            active_tickets: 0,
        };
        let mut resident_driver =
            CyclicLayerDriver::new(&resident_plan, &layers, transport2).unwrap();
        let mut recipe2 = DenseRecipe {
            log: &log2,
            layers: 5,
            pieces: vec![2],
        };
        let rep = resident_driver.run_pass(&mut recipe2).unwrap();
        assert_eq!(rep.moved_bytes, 0);
        assert_eq!(rep.wrap_prefetches_issued, 0);
        assert_eq!(
            resident_driver.finish_and_drain().unwrap().drained_flights,
            0
        );
    }
}
