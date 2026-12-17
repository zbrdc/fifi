//! The part of the resident step that belongs to one sequence.
//!
//! One step serves several sessions by time slicing: the weights, the context, the stream, the
//! activation arena, the prefill arena and the prefix store are the step's own and shared. What a
//! sequence owns is its KV planes, its DeltaNet and convolution state and step words (all in
//! [`ResidentState`]), the graph captured over those buffers, and the per-job reports. A
//! [`SeqPart`] holds exactly that. `swap_seq` exchanges it with the part the step runs, a move of
//! a few handles with no device work, so a step that serves one session never swaps and runs the
//! code it always ran.
//!
//! A captured graph bakes in the addresses of the state it ran over, so the graph travels with the
//! state: the field order of [`SeqPart`] drops the graph first.

use super::super::dims::StepOptions;
use super::super::run_report::{PrefillReport, RunReport};
use super::super::state::ResidentState;
use super::QwenResidentStep;
use crate::family::session_park;
use crate::family::{kv_disk::SharedDiskBudget, mem::resource_ledger::ResourceLedger};
use crate::{EngError, family::decode_step::state_layout::StateLayout, kernels::cuda::GraphExec};
use std::sync::Arc;

/// One sequence's state on the device and the bookkeeping that follows it.
pub(crate) struct SeqPart<'a> {
    // Declaration order is drop order: the graph that bakes in the state's addresses goes first.
    graph: Option<GraphExec<'a>>,
    pub(super) state: ResidentState,
    warmed: bool,
    report: RunReport,
    prefill_report: PrefillReport,
}

impl SeqPart<'_> {
    /// The KV cells the sequence's planes hold.
    pub(crate) fn cells(&self) -> usize {
        self.state.layout().kv.capacity
    }
}

/// The forms a step can run in, as the sessions executor asks about them.
#[derive(Clone, Copy, Default)]
struct SessionForms {
    paged: bool,
    sparse: bool,
    tiered: bool,
}

/// The form that keeps state outside the part a session owns, when the step runs one. The
/// tiered form is not one: its banks, host pool, staging and scratch belong to the step and are
/// used inside one call, so sessions share them as they share the weights.
fn session_refusal(forms: SessionForms) -> Option<&'static str> {
    let _ = forms.tiered;
    if forms.paged {
        Some("paged KV")
    } else if forms.sparse {
        Some("sparse decode")
    } else {
        None
    }
}

impl<'a> QwenResidentStep<'a> {
    /// Whether this step can serve more than one session: the plain and the tiered resident
    /// step. The tiered runtime (banks, host pool, staging, scratch) is the step's own and is used
    /// inside one call, so sessions share it as they share the weights. The paged and sparse
    /// forms keep state outside the part a session owns.
    pub(crate) fn check_sessions(&self) -> Result<(), EngError> {
        let refused = session_refusal(SessionForms {
            paged: self.res.paged.is_some(),
            sparse: self.res.sparse.is_some(),
            tiered: self.tiered_mode,
        });
        match refused {
            Some(what) => Err(EngError::BadRequest(format!(
                "engine config: max_seqs above 1 needs the plain resident step, not {what}"
            ))),
            None => Ok(()),
        }
    }

    /// A fresh sequence part whose KV planes hold `cells` positions, zeroed and ready to run. The
    /// stream is the step's own, so the part's first token orders after its own zero fill.
    pub(crate) fn new_seq(&mut self, cells: usize) -> Result<SeqPart<'a>, EngError> {
        self.check_sessions()?;
        let options = self.seq_options(cells);
        let state = ResidentState::allocate(self.context, &self.stream, &self.res.dims, &options)?;
        state.bind_post_allocation_ledger(&self.ledger);
        let mut part = SeqPart {
            graph: None,
            state,
            warmed: false,
            report: RunReport::default(),
            prefill_report: PrefillReport::default(),
        };
        // The report of a part carries the step's chunk facts, as the build's own does.
        self.swap_seq(&mut part);
        self.refill_prefill_report();
        self.swap_seq(&mut part);
        Ok(part)
    }

    /// Exchanges the part the step runs with `part`. Device work already queued for the part
    /// that leaves stays ordered on the one stream, ahead of anything the part that arrives runs.
    pub(crate) fn swap_seq(&mut self, part: &mut SeqPart<'a>) {
        std::mem::swap(&mut self.graph, &mut part.graph);
        std::mem::swap(&mut self.state, &mut part.state);
        std::mem::swap(&mut self.warmed, &mut part.warmed);
        std::mem::swap(&mut self.report, &mut part.report);
        std::mem::swap(&mut self.prefill_report, &mut part.prefill_report);
    }

    /// The options of a sequence part whose KV planes hold `cells` positions.
    pub(in crate::family::qwen::qwen36::cuda) fn seq_options(&self, cells: usize) -> StepOptions {
        let layout = self.state.layout();
        StepOptions {
            kv_mode: layout.kv.mode,
            context_tokens: cells,
            delta_slots: layout.delta.slots,
            forked_experts: self.forked_experts,
            tiered: None,
            layout: self.layout,
        }
    }

    /// Device bytes of a sequence part whose KV planes hold `cells` positions.
    pub(crate) fn seq_bytes_at(&self, cells: usize) -> u64 {
        StateLayout::new(&self.res.dims, &self.seq_options(cells))
            .and_then(|layout| layout.bytes())
            .map_or(u64::MAX, |bytes| bytes as u64)
    }

    /// Free device memory now, or `None` when the card cannot be read.
    pub(crate) fn free_device_bytes(&self) -> Option<u64> {
        self.context.memory_info().ok().map(|info| info.free as u64)
    }

    /// Re-lays the planes of `part` (which is out of the step) in `cells` cells with the sequence
    /// intact: the part's graph baked the old planes, so it goes first and the next token warms
    /// and captures again. On an error the part keeps its planes.
    pub(crate) fn grow_seq(
        &mut self,
        part: &mut SeqPart<'a>,
        cells: usize,
    ) -> Result<(), EngError> {
        self.check_sessions()?;
        let options = self.seq_options(cells);
        // Queued work may still read the old planes or run the old graph.
        self.stream.synchronize()?;
        let grown = part
            .state
            .grown(self.context, &self.stream, &self.res.dims, &options)?;
        grown.bind_post_allocation_ledger(&self.ledger);
        part.graph = None;
        part.warmed = false;
        part.state = grown;
        Ok(())
    }

    /// Contracts an inactive private sequence part toward `cells` (`>= its tokens`),
    /// reallocating the resident state while preserving its tokens and recurrent state.
    pub(crate) fn shrink_seq(
        &mut self,
        part: &mut SeqPart<'a>,
        cells: usize,
    ) -> Result<u64, EngError> {
        self.check_sessions()?;
        let target = cells.max(part.state.tokens().max(1));
        if target >= part.cells() {
            return Ok(0);
        }
        let before = self.seq_bytes_at(part.cells());
        let options = self.seq_options(target);
        self.stream.synchronize()?;
        let shrunk = part
            .state
            .grown(self.context, &self.stream, &self.res.dims, &options)?;
        shrunk.bind_post_allocation_ledger(&self.ledger);
        part.graph = None;
        part.warmed = false;
        part.state = shrunk;
        Ok(before.saturating_sub(self.seq_bytes_at(target)))
    }

    /// Contracts the running resident private state toward `cells` (`>= populated`).
    pub(crate) fn shrink_resident_state(
        &mut self,
        cells: usize,
        populated: usize,
    ) -> Result<u64, EngError> {
        self.check_sessions()?;
        let target = cells.max(populated.max(self.state.tokens()).max(1));
        if target >= self.seq_cells() {
            return Ok(0);
        }
        let before = self.seq_bytes_at(self.seq_cells());
        let options = self.seq_options(target);
        self.stream.synchronize()?;
        let shrunk = self
            .state
            .grown(self.context, &self.stream, &self.res.dims, &options)?;
        shrunk.bind_post_allocation_ledger(&self.ledger);
        self.graph = None;
        self.warmed = false;
        self.state = shrunk;
        Ok(before.saturating_sub(self.seq_bytes_at(target)))
    }

    /// The KV cells the running part holds.
    pub(crate) fn seq_cells(&self) -> usize {
        self.state.layout().kv.capacity
    }
}

impl crate::family::pooled_sessions::PartHost for QwenResidentStep<'static> {
    type Part = SeqPart<'static>;
    const LABEL: &'static str = "q36 cuda";

    fn check_sessions(&self) -> Result<(), EngError> {
        QwenResidentStep::check_sessions(self)
    }

    fn funded_sessions(&self) -> Option<usize> {
        self.sessions_funded
    }

    fn context_cells(&self) -> usize {
        self.seq_cells()
    }

    fn ceiling_cells(&self) -> usize {
        self.ceiling_cells.unwrap_or_else(|| self.seq_cells())
    }

    fn new_part(&mut self, cells: usize) -> Result<Self::Part, EngError> {
        self.new_seq(cells)
    }

    fn swap_part(&mut self, part: &mut Self::Part) {
        self.swap_seq(part);
    }

    fn grow_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<(), EngError> {
        self.grow_seq(part, cells)
    }

    fn shrink_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<u64, EngError> {
        self.shrink_seq(part, cells)
    }

    fn shrink_resident_kv(&mut self, cells: usize, populated: usize) -> Result<u64, EngError> {
        self.shrink_resident_state(cells, populated)
    }

    fn part_category_backed_bytes(&self, part: &Self::Part) -> Option<(u64, u64, u64)> {
        part.state.category_backed_bytes()
    }

    fn part_category_occupied_bytes(
        &self,
        part: &Self::Part,
        materialized_rows: usize,
    ) -> Option<(u64, u64)> {
        part.state.category_occupied_bytes(materialized_rows)
    }

    fn resident_category_backed_bytes(&self) -> Option<(u64, u64, u64)> {
        self.state.category_backed_bytes()
    }

    fn resident_category_occupied_bytes(&self, materialized_rows: usize) -> Option<(u64, u64)> {
        self.state.category_occupied_bytes(materialized_rows)
    }

    fn before_decode(&mut self) {
        self.log_prefill_job();
    }

    fn part_cells(part: &Self::Part) -> usize {
        part.cells()
    }

    fn part_fed(part: &Self::Part) -> usize {
        part.state.tokens()
    }

    fn part_bytes_at(&self, cells: usize) -> u64 {
        self.seq_bytes_at(cells)
    }

    fn free_device_bytes(&self) -> Option<u64> {
        QwenResidentStep::free_device_bytes(self)
    }

    fn finish_save(&mut self) -> Result<(), EngError> {
        self.complete_prefix_save()
    }

    fn discard_save(&mut self) {
        self.drop_pending_prefix();
    }

    fn eos_ids(&self) -> std::sync::Arc<[u32]> {
        std::sync::Arc::clone(&self.rules.eos)
    }

    fn sampler_vocab(&self) -> usize {
        self.rules.sampler_vocab
    }

    fn embedding_rows(&self) -> usize {
        self.res.dims.shape.vocab
    }

    fn batched(&self) -> bool {
        self.can_batch_window()
    }

    fn direct_window_rows(&self) -> usize {
        QwenResidentStep::direct_window_rows(self)
    }

    fn step_parts_drawn(
        &mut self,
        parts: &mut [&mut Self::Part],
        tokens: &[u32],
        samplers: &[&crate::family::sampler::Sampler],
    ) -> Result<Vec<u32>, EngError> {
        self.step_parts_drawn_impl(parts, tokens, samplers)
    }

    fn session_parking_armed(&self) -> bool {
        self.park
            .as_ref()
            .is_some_and(|p| p.session_parking_armed())
    }

    fn semantic_anchors_armed(&self) -> bool {
        self.park
            .as_ref()
            .is_some_and(|p| p.semantic_anchors_armed())
    }

    fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
        self.stream.synchronize()
    }

    fn peek_semantic_anchor_len(&self, prompt: &[u32], limit: usize) -> usize {
        self.park
            .as_ref()
            .map_or(0, |p| p.longest_match_len(prompt, limit))
    }

    fn save_semantic_anchor(
        &mut self,
        _st: &crate::family::session::DecodeSession,
        key: &[u32],
        kind: crate::family::session_park::AnchorKind,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<bool, EngError> {
        let Some(mut park) = self.park.take() else {
            return Ok(false);
        };
        let res = self.state.park_begin_export(&self.stream).and_then(|()| {
            let (kv, delta, layout, fed) = self.state.park_kv_and_delta()?;
            park.save_qwen36_anchor(
                self.context,
                &self.stream,
                kv,
                delta,
                &layout,
                fed,
                key,
                kind,
                cancel,
            )
        });
        self.park = Some(park);
        res
    }

    fn restore_semantic_anchor(
        &mut self,
        st: &mut crate::family::session::DecodeSession,
        prompt: &[u32],
        limit: usize,
    ) -> Result<usize, EngError> {
        let Some(mut park) = self.park.take() else {
            return Ok(0);
        };
        let cap = self.state.layout().kv.capacity;
        let prep = match park.find_and_load_longest(prompt, limit.min(cap)) {
            Ok(Some(v)) => v,
            Ok(None) => {
                self.park = Some(park);
                return Ok(0);
            }
            Err(e) => {
                self.park = Some(park);
                return Err(e);
            }
        };
        let (idx, anchor, loaded) = prep;
        let res = self.state.park_begin_import(&self.stream).and_then(|()| {
            let (kv, delta, layout, _) = self.state.park_kv_and_delta()?;
            park.apply_qwen36_anchor(
                self.context,
                &self.stream,
                kv,
                delta,
                &layout,
                &anchor,
                &loaded,
            )
        });
        let timings = match res {
            Ok(t) => t,
            Err(e) => {
                let _ = self.reset_state();
                self.park = Some(park);
                return Err(e);
            }
        };
        park.commit_loaded_restore(idx, &anchor, timings);
        self.park = Some(park);
        let n = anchor.key.len();
        if let Some(pool) = self.prefix_pins.as_mut()
            && let Err(e) = pool.invalidate()
        {
            let _ = self.reset_state();
            return Err(e);
        }
        if n > 0 {
            self.state.park_finish_import(n - 1);
            if let Some(sp) = self.res.sparse.as_ref() {
                sp.note_restore(n - 1);
            }
            self.refill_prefill_report();
            st.apply_restored_prefix(&prompt[..n]);
        }
        Ok(n)
    }

    fn prefix_store_match_len(&self, prompt: &[u32]) -> usize {
        self.prefix
            .longest_candidate_len(prompt, &self.prefill_path())
            .unwrap_or(0)
    }

    fn disk_match_len(&self, prompt: &[u32]) -> usize {
        use crate::family::kv_disk::DiskOwner;
        self.disk_ref()
            .map_or(0, |d| d.longest_disk_candidate_len(prompt))
    }

    const OWNS_PER_PART_LEDGER: bool = true;

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        Some(Arc::clone(&self.ledger))
    }

    fn shared_disk_budget(&mut self) -> Option<Arc<SharedDiskBudget>> {
        session_park::shared_disk_and_park_budget(self.disk.as_mut(), self.park.as_ref())
    }

    fn bind_resource_ledger(&mut self, ledger: &Arc<ResourceLedger>) {
        self.ledger = Arc::clone(ledger);
        self.state.bind_resource_ledger(ledger);
        session_park::rebind_disk_and_park_ledger(self.disk.as_mut(), self.park.as_ref(), ledger);
    }

    fn session_park_telemetry(&self) -> Option<&Arc<session_park::SessionParkTelemetry>> {
        self.park.as_ref().map(|p| p.telemetry_arc())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tiered_step_can_serve_sessions_and_every_form_with_outside_state_cannot() {
        assert_eq!(session_refusal(SessionForms::default()), None);
        assert_eq!(
            session_refusal(SessionForms {
                tiered: true,
                ..SessionForms::default()
            }),
            None,
            "the tiered runtime is the step's own"
        );
        let refusing = [
            (
                SessionForms {
                    paged: true,
                    ..SessionForms::default()
                },
                "paged KV",
            ),
            (
                SessionForms {
                    sparse: true,
                    ..SessionForms::default()
                },
                "sparse decode",
            ),
        ];
        for (forms, what) in refusing {
            assert_eq!(session_refusal(forms), Some(what));
            // A tiered step that is also one of them is still refused for it.
            assert_eq!(
                session_refusal(SessionForms {
                    tiered: true,
                    ..forms
                }),
                Some(what)
            );
        }
    }
}
