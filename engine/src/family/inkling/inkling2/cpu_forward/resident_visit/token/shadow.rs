//! Admission is read-only with respect to the sequence. After commitment there
//! is no fallback even for an enqueue error: a kernel may have appended K/V.
use super::*;
use crate::family::inkling::inkling2::{TextSpec, gguf_weights::GgufTextWeights, switches::Switch};
use std::time::{Duration, Instant};

/// Extra VRAM headroom requested above the shared [`crate::family::mem::DEVICE`]
/// `runtime_overhead_floor` (`384 MiB`) for unpooled prefill workspaces. The sum matches
/// `DEVICE_HEADROOM` (`384 MiB + 128 MiB = 512 MiB`).
pub(in crate::family::inkling::inkling2) const PREFILL_WORKSPACE_HEADROOM_BYTES: u64 = 128 << 20;
/// Periodic decode-step stride for probing runtime VRAM pressure with opt-in `FIFI_MOE_EVICT=1`
/// armed. It amortizes `cuMemGetInfo` to <5 us/tok.
const DECODE_PRESSURE_PROBE_STRIDE: u32 = 32;
/// Minimum interval between idle-worker VRAM slack probes for evicted experts awaiting restoration.
const IDLE_RESTORE_PROBE_COOLDOWN: Duration = Duration::from_secs(2);

/// Pure runtime pressure decision coordinated with the shared R17 device floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RuntimePressureAction {
    None,
    Reclaim { deficit_bytes: u64 },
    Restore { slack_bytes: u64 },
}

/// Evaluates whether current free VRAM requires reclaiming (`free < floor + needed`) or permits
/// restoring evicted experts (`free > floor + needed`). Uses the caller-provided shared R17
/// `floor_bytes` (`DEVICE.runtime_overhead_floor`) so no overlapping reservation floor exists.
pub(super) fn evaluate_runtime_pressure(
    free_bytes: u64,
    needed_bytes: u64,
    floor_bytes: u64,
    has_evicted: bool,
) -> RuntimePressureAction {
    let required = floor_bytes.saturating_add(needed_bytes);
    match free_bytes.checked_sub(required) {
        None => RuntimePressureAction::Reclaim {
            deficit_bytes: required - free_bytes,
        },
        Some(slack_bytes) if has_evicted && slack_bytes > 0 => {
            RuntimePressureAction::Restore { slack_bytes }
        }
        Some(_) => RuntimePressureAction::None,
    }
}

impl CpuForward {
    fn gguf_weights(&self) -> Option<&GgufTextWeights> {
        match &self.weights {
            Weights::Gguf(w) => Some(w),
            _ => None,
        }
    }

    pub(in crate::family::inkling::inkling2) fn runtime_per_expert_evict_armed(&self) -> bool {
        self.gguf_weights()
            .is_some_and(|w| w.runtime_per_expert_evict_armed())
    }

    pub(in crate::family::inkling::inkling2) fn has_evicted_experts(&self) -> bool {
        self.gguf_weights().is_some_and(|w| w.has_evicted_experts())
    }

    fn free_vram_bytes(&self) -> Option<u64> {
        self.gguf_weights().and_then(|w| w.free_vram_bytes())
    }

    fn update_expert_residency(
        &mut self,
        op: impl FnOnce(&GgufTextWeights, &TextSpec) -> Result<(usize, u64), EngError>,
    ) -> Result<(usize, u64), EngError> {
        self.materialize_token_rows()?;
        let Some(w) = self.gguf_weights() else {
            return Ok((0, 0));
        };
        let (changed, bytes) = op(w, &self.spec)?;
        if changed > 0 {
            self.resident_token = None;
            self.release_prefill_pool();
        }
        Ok((changed, bytes))
    }

    pub(in crate::family::inkling::inkling2) fn reclaim_experts_for_demand(
        &mut self,
        deficit_bytes: u64,
        prefill_active: bool,
    ) -> Result<(usize, u64), EngError> {
        self.update_expert_residency(|w, spec| {
            w.reclaim_experts_for_demand(spec, deficit_bytes, prefill_active)
        })
    }

    pub(in crate::family::inkling::inkling2) fn restore_experts_on_slack(
        &mut self,
        slack_bytes: u64,
        prefill_active: bool,
    ) -> Result<(usize, u64), EngError> {
        self.update_expert_residency(|w, spec| {
            w.restore_experts_on_slack(spec, slack_bytes, prefill_active)
        })
    }

    fn pressure_action(&self, needed: u64, has_evicted: bool) -> Option<RuntimePressureAction> {
        let free = self.free_vram_bytes()?;
        let floor = crate::family::mem::DEVICE.runtime_overhead_floor;
        Some(evaluate_runtime_pressure(free, needed, floor, has_evicted))
    }

    fn try_restore_idle(&mut self, tag: &str) {
        self.last_idle_restore_probe = Some(Instant::now());
        if let Err(err) = self.maybe_restore_experts_on_slack(false) {
            eprintln!("inkling2 cuda: moe_evict {tag} restore failed: {err:?}");
        }
    }

    /// Server-level runtime VRAM pressure check (strictly opt-in via `FIFI_MOE_EVICT=1`).
    ///
    /// Reclamation priority order (coordinated with R17 shared `DEVICE.runtime_overhead_floor`,
    /// never releasing `ResidentAttention` KV rings):
    /// 1. Release transient `PrefillPool` and `ResidentToken` workspaces first, then
    ///    re-probe VRAM.
    /// 2. Invoke the shared `MoeEvictController` to compact cold MoE experts only while free VRAM
    ///    remains below `DEVICE.runtime_overhead_floor + needed_bytes`.
    pub(in crate::family::inkling::inkling2) fn maybe_reclaim_for_vram_pressure(
        &mut self,
        needed_bytes: u64,
        prefill_active: bool,
    ) -> Result<(usize, u64), EngError> {
        if !self.runtime_per_expert_evict_armed()
            || !matches!(
                self.pressure_action(needed_bytes, false),
                Some(RuntimePressureAction::Reclaim { .. })
            )
        {
            return Ok((0, 0));
        }
        // Step 1: reclaim transient workspaces before evicting any MoE expert.
        if !self.prefill_pool.borrow().is_empty() || self.resident_token.is_some() {
            self.materialize_token_rows()?;
            self.resident_token = None;
            self.release_prefill_pool();
        }
        let Some(RuntimePressureAction::Reclaim { deficit_bytes }) =
            self.pressure_action(needed_bytes, false)
        else {
            return Ok((0, 0));
        };
        // Step 2: reclaim cold MoE experts through the shared `MoeEvictController`.
        self.reclaim_experts_for_demand(deficit_bytes, prefill_active)
    }

    /// Server-level idle-slack restoration check (strictly opt-in via `FIFI_MOE_EVICT=1`).
    /// Uses the shared R17 `DEVICE.runtime_overhead_floor` and delegates dwell & `1.5x` headroom
    /// hysteresis to `MoeEvictController`.
    pub(in crate::family::inkling::inkling2) fn maybe_restore_experts_on_slack(
        &mut self,
        prefill_active: bool,
    ) -> Result<(usize, u64), EngError> {
        if !self.idle_moe_evict_pending() {
            return Ok((0, 0));
        }
        let Some(RuntimePressureAction::Restore { slack_bytes }) = self.pressure_action(0, true)
        else {
            return Ok((0, 0));
        };
        self.restore_experts_on_slack(slack_bytes, prefill_active)
    }

    /// Periodic decode-path VRAM pressure probe (strictly no-op with `FIFI_MOE_EVICT` off).
    pub(in crate::family::inkling::inkling2) fn maybe_probe_decode_vram_pressure(
        &mut self,
    ) -> Result<(), EngError> {
        if !self.runtime_per_expert_evict_armed() {
            return Ok(());
        }
        let tick = self.decode_pressure_probe_tick;
        self.decode_pressure_probe_tick = tick.wrapping_add(1);
        if self.position == 0 || tick.is_multiple_of(DECODE_PRESSURE_PROBE_STRIDE) {
            let _ = self.maybe_reclaim_for_vram_pressure(0, false)?;
        }
        Ok(())
    }

    /// Turn-end runtime maintenance: releases tight prefill workspaces. It resets decode probe
    /// state. While armed, it attempts idle-slack restoration, or pressure reclamation
    /// for still-tight VRAM.
    pub(in crate::family::inkling::inkling2) fn on_serve_turn_end(&mut self) {
        self.release_prefill_pool_if_tight(true);
        self.decode_pressure_probe_tick = 0;
        if !self.runtime_per_expert_evict_armed() {
            return;
        }
        if self.has_evicted_experts() {
            self.try_restore_idle("turn-end");
        } else if let Err(err) = self.maybe_reclaim_for_vram_pressure(0, false) {
            eprintln!("inkling2 cuda: moe_evict turn-end pressure check failed: {err:?}");
        }
    }

    pub(in crate::family::inkling::inkling2) fn idle_moe_evict_pending(&self) -> bool {
        self.runtime_per_expert_evict_armed() && self.has_evicted_experts()
    }

    pub(in crate::family::inkling::inkling2) fn idle_moe_evict_step(&mut self) {
        if self.idle_moe_evict_pending()
            && !self
                .last_idle_restore_probe
                .is_some_and(|last| last.elapsed() < IDLE_RESTORE_PROBE_COOLDOWN)
        {
            self.try_restore_idle("idle");
        }
    }

    pub(in crate::family::inkling::inkling2::cpu_forward) fn admit_resident_token(
        &mut self,
    ) -> Result<bool, EngError> {
        if !Switch::ResidentToken.on() || self.draft_window_enabled() || !self.taps.is_empty() {
            return Ok(false);
        }
        let Some(cuda) = self.gguf_weights().and_then(|w| w.cuda()) else {
            return Ok(false);
        };
        if cuda.has_evicted_experts() {
            self.resident_token = None;
            return Ok(false);
        }
        if let Some(ws) = &self.resident_token {
            let ready = ws.ready(cuda, &self.state, self.position);
            self.release_prefill_pool_if_tight(false);
            return Ok(ready);
        }
        // Release any retained prefill workspaces before lazy TokenWorkspace allocation so
        // 512K decode admission never competes with idle prefill buffers.
        self.release_prefill_pool();
        let Some(cuda) = self.gguf_weights().and_then(|w| w.cuda()) else {
            return Ok(false);
        };
        match TokenWorkspace::open(self, cuda, &self.state) {
            Ok(Some(ws)) => {
                self.resident_token = Some(ws);
                Ok(true)
            }
            Ok(None) | Err(EngError::MemoryPlan(_)) => Ok(false),
            Err(e) => Err(e),
        }
    }
    fn run_resident_mode<T>(
        &mut self,
        id: u32,
        vocab: usize,
        greedy: Option<usize>,
        read_out: impl FnOnce(&TokenWorkspace, &CudaContext) -> Result<T, EngError>,
    ) -> Result<Option<T>, EngError> {
        if self.failed {
            return Err(bad(
                "a previous CPU forward failed and invalidated the sequence state",
            ));
        }
        if self.position >= self.context || u64::from(id) >= self.spec.unpadded_vocab_size {
            return Err(bad("token or sequence is outside the Inkling text limits"));
        }
        if vocab == 0 || vocab > self.spec.unpadded_vocab_size as usize {
            return Ok(None);
        }
        self.prepare_decode_residency()?;
        self.ensure_progressive_kv_capacity(self.position + 1)?;
        if !self.admit_resident_token()? {
            return Ok(None);
        }
        self.commit_resident_with(|ws, f, cuda, states| {
            ws.run_step(f, cuda, states, id, (false, greedy), read_out)
        })
        .map(Some)
    }

    pub(in crate::family::inkling::inkling2) fn greedy_resident_token(
        &mut self,
        id: u32,
        vocab: usize,
    ) -> Result<Option<u32>, EngError> {
        self.run_resident_mode(id, vocab, Some(vocab), |ws, _| {
            let mut pair = [0u8; RESULT_PAIR_BYTES];
            ws.pinned.read(ws.pick.start, &mut pair)?;
            u32::try_from(ResultPair::from_bytes(pair).into_token()?)
                .map_err(|_| bad("resident token pick produced negative id"))
        })
    }

    fn resident_draw_eligible(&self) -> bool {
        Switch::ResidentToken.on()
            && !self.draft_window_enabled()
            && self.taps.is_empty()
            && self
                .gguf_weights()
                .and_then(|w| w.cuda())
                .is_some_and(|c| !c.has_evicted_experts())
    }

    pub(in crate::family::inkling::inkling2) fn masked_resident_token(
        &mut self,
        id: u32,
        vocab: usize,
        sampler: &mut crate::family::sampler::Sampler,
    ) -> Result<Option<u32>, EngError> {
        if !self.resident_draw_eligible() {
            return Ok(None);
        }
        crate::family::decode_step::draw::try_draw_masked_opt(sampler, vocab, |mask, s| {
            self.run_resident_mode(id, vocab, None, |ws, ctx| {
                ws.masked.draw_range(
                    ctx,
                    &ws.stream,
                    ws.logits.device(&ws.journal)?,
                    mask,
                    s,
                    vocab,
                )
            })
        })
    }

    pub(in crate::family::inkling::inkling2) fn shortlist_resident_token(
        &mut self,
        id: u32,
        vocab: usize,
        sampler: &mut crate::family::sampler::Sampler,
    ) -> Result<Option<u32>, EngError> {
        if !self.resident_draw_eligible() {
            return Ok(None);
        }
        crate::family::decode_step::draw::try_draw_shortlist_opt(sampler, |s| {
            self.run_resident_mode(id, vocab, None, |ws, ctx| {
                ws.masked.draw_shortlist_range(
                    ctx,
                    &ws.stream,
                    ws.logits.device(&ws.journal)?,
                    s,
                    vocab,
                )
            })
        })
    }

    pub(in crate::family::inkling::inkling2) fn compact_row_resident_token(
        &mut self,
        id: u32,
        selected: u32,
        vocab: usize,
    ) -> Result<Option<crate::family::scoring::CompactRow>, EngError> {
        if (selected as usize) >= vocab {
            return Err(EngError::BadRequest(format!(
                "score: selected token {selected} is outside sampler_vocab {vocab}"
            )));
        }
        let full = self.spec.unpadded_vocab_size as usize;
        self.run_resident_mode(id, vocab, None, |ws, ctx| {
            crate::family::step::stepper::compact_row_from_device_range(
                ctx,
                &ws.stream,
                ws.logits.device(&ws.journal)?,
                full,
                vocab,
                selected,
            )
        })
    }

    pub(in crate::family::inkling::inkling2::cpu_forward) fn commit_resident_token(
        &mut self,
        id: u32,
    ) -> Result<Vec<f32>, EngError> {
        self.commit_resident_with(|ws, f, cuda, states| {
            ws.run_step(f, cuda, states, id, (true, None), |ws, _| {
                ws.read_finite_logits()
            })
        })
    }

    pub(in crate::family::inkling::inkling2::cpu_forward) fn commit_resident_feed(
        &mut self,
        id: u32,
    ) -> Result<(), EngError> {
        self.commit_resident_with(|ws, f, cuda, states| {
            ws.run_step(f, cuda, states, id, (false, None), |_, _| Ok(()))
        })
    }

    fn commit_resident_with<T>(
        &mut self,
        run: impl FnOnce(
            &mut TokenWorkspace,
            &CpuForward,
            &GgufCuda,
            &[VisitState],
        ) -> Result<T, EngError>,
    ) -> Result<T, EngError> {
        self.window = None;
        self.failed = true;
        let mut states = std::mem::take(&mut self.state);
        let mut ws = self.resident_token.take().expect("admitted resident token");
        let outcome: Result<T, EngError> = (|| {
            let _span = self.phase_span(Work::ResidentVisit);
            let cuda = self
                .gguf_weights()
                .and_then(|w| w.cuda())
                .expect("admitted CUDA token");
            let profile = self
                .weights
                .cuda_projection()
                .and_then(|p| p.begin_token().map(|start| (p, start)));
            let result = run(&mut ws, self, cuda, &states)?;
            ws.commit(self, cuda, &mut states);
            if let Some((p, start)) = profile {
                p.end_token(start, self.position, true);
            }
            Ok(result)
        })();
        self.resident_token = Some(ws);
        let result = outcome.inspect_err(|_| self.invalidate_device_attention())?;
        self.state = states;
        self.position += 1;
        self.failed = false;
        static USED: Once = Once::new();
        USED.call_once(|| {
            eprintln!(
                "Inkling CUDA used whole resident decode token: {} visits, one readback fence",
                self.visits.len()
            )
        });
        Ok(result)
    }
}

impl CpuForward {
    /// Brings rows that only the device holds back to the host state: those of a chain token
    /// and the K/V of device prompt visits. Every host-orchestrated consumer calls this method
    /// first. It is a no-op while no visit is resident or ring-only.
    pub(in crate::family::inkling::inkling2::cpu_forward) fn materialize_resident(
        &mut self,
    ) -> Result<(), EngError> {
        self.materialize_token_rows()?;
        let mut states = std::mem::take(&mut self.state);
        let outcome = states
            .iter_mut()
            .enumerate()
            .try_for_each(|(slot, state)| self.materialize_ring(slot, state));
        self.state = states;
        outcome
    }

    fn slot_kv_capacity(&self, slot: usize) -> usize {
        self.visits
            .iter()
            .find(|v| v.state_slot == slot)
            .map_or(0, |v| self.kv_capacity(v.attention))
    }

    /// The K/V rows of one ring-only visit, read back into its host state.
    pub(in crate::family::inkling::inkling2::cpu_forward) fn materialize_ring(
        &self,
        slot: usize,
        state: &mut VisitState,
    ) -> Result<(), EngError> {
        if !state.is_ring_only() {
            return Ok(());
        }
        let w = self
            .gguf_weights()
            .ok_or_else(|| bad("ring-only rows without GGUF weights"))?;
        let (_, attention) = w
            .cuda()
            .and_then(|cuda| cuda.resident_attention())
            .ok_or_else(|| bad("ring-only rows without the device attention"))?;
        let rows = attention.download_prompt_ring(slot, state.position())?;
        state.adopt_ring(rows, self.slot_kv_capacity(slot));
        Ok(())
    }

    /// Brings the rows of a chain token back to the host state. Ring-only visits stay ring-only.
    pub(in crate::family::inkling::inkling2::cpu_forward) fn materialize_token_rows(
        &mut self,
    ) -> Result<(), EngError> {
        self.materialize_token_rows_with_kv(true)
    }

    pub(in crate::family::inkling::inkling2::cpu_forward) fn materialize_token_rows_with_kv(
        &mut self,
        include_kv: bool,
    ) -> Result<(), EngError> {
        if !self.state.iter().any(VisitState::is_resident) {
            return Ok(());
        }
        let past = self.math.sconv_kernel_size - 1;
        let capacities: Vec<usize> = (0..self.state.len())
            .map(|slot| self.slot_kv_capacity(slot))
            .collect();
        let Weights::Gguf(w) = &self.weights else {
            return Err(bad("resident rows without GGUF weights"));
        };
        let cuda = w
            .cuda()
            .ok_or_else(|| bad("resident rows without the CUDA projection"))?;
        let mut states = std::mem::take(&mut self.state);
        let position = self.position;
        let outcome = self.resident_token.as_mut().map_or(
            Err(bad("resident rows without the token arenas")),
            |ws| {
                ws.materialize_with_kv(
                    cuda,
                    Cursor {
                        states: &mut states,
                        position,
                        past,
                        capacities: &capacities,
                    },
                    include_kv,
                )
            },
        );
        self.state = states;
        outcome
    }
}

#[cfg(test)]
mod runtime_pressure_tests {
    use super::*;
    use crate::family::executor::{ExecutorOps, SerialDecode};
    use crate::family::mem::DEVICE;
    use crate::family::session::{DecodeSession, TokenStepper};
    use std::cell::Cell;
    use std::rc::Rc;

    #[test]
    fn pressure_decision_uses_shared_r17_floor_and_handles_boundaries() {
        let floor = DEVICE.runtime_overhead_floor;
        assert_eq!(floor, 384 << 20);
        // No pressure, no evicted experts -> None.
        assert_eq!(
            evaluate_runtime_pressure(floor, 0, floor, false),
            RuntimePressureAction::None
        );
        assert_eq!(
            evaluate_runtime_pressure(floor + (512 << 20), 0, floor, false),
            RuntimePressureAction::None
        );
        // Below floor -> Reclaim exact deficit.
        assert_eq!(
            evaluate_runtime_pressure(floor - (100 << 20), 0, floor, false),
            RuntimePressureAction::Reclaim {
                deficit_bytes: 100 << 20,
            }
        );
        // Prefill workspace headroom adds on top of shared floor (`384 + 128 = 512 MiB`).
        let prefill_need = PREFILL_WORKSPACE_HEADROOM_BYTES;
        assert_eq!(
            evaluate_runtime_pressure(floor + (64 << 20), prefill_need, floor, false),
            RuntimePressureAction::Reclaim {
                deficit_bytes: 64 << 20,
            }
        );
        assert_eq!(
            evaluate_runtime_pressure(floor + prefill_need, prefill_need, floor, false),
            RuntimePressureAction::None
        );
        // Evicted experts + slack above floor -> Restore exact slack.
        assert_eq!(
            evaluate_runtime_pressure(floor, 0, floor, true),
            RuntimePressureAction::None
        );
        assert_eq!(
            evaluate_runtime_pressure(floor + (256 << 20), 0, floor, true),
            RuntimePressureAction::Restore {
                slack_bytes: 256 << 20,
            }
        );
        // Evicted experts + still under floor -> Reclaim takes priority over Restore.
        assert_eq!(
            evaluate_runtime_pressure(floor - (32 << 20), 0, floor, true),
            RuntimePressureAction::Reclaim {
                deficit_bytes: 32 << 20,
            }
        );
    }

    struct IdleStepDummy {
        pending: Rc<Cell<bool>>,
        steps: Rc<Cell<usize>>,
    }

    impl TokenStepper for IdleStepDummy {
        const OPERATION: &'static str = "idle_step_dummy";
        fn feed(&mut self, _token: u32) -> Result<(), EngError> {
            Ok(())
        }
        fn logits(&mut self, _token: u32) -> Result<Vec<f32>, EngError> {
            Ok(vec![1.0, 0.0])
        }
        fn fed(&self) -> usize {
            0
        }
        fn reset(&mut self) -> Result<(), EngError> {
            Ok(())
        }
        fn idle_work_pending(&self) -> bool {
            self.pending.get()
        }
        fn idle_work_step(&mut self) {
            self.steps.set(self.steps.get() + 1);
            self.pending.set(false);
        }
    }

    #[test]
    fn serial_decode_forwards_stepper_idle_work_to_worker_background_loop() {
        let pending = Rc::new(Cell::new(false));
        let steps = Rc::new(Cell::new(0));
        let mut ex = SerialDecode::new(
            IdleStepDummy {
                pending: Rc::clone(&pending),
                steps: Rc::clone(&steps),
            },
            vec![1],
            2,
            16,
        );
        let _session = DecodeSession::default();
        assert!(!ex.background_pending());
        pending.set(true);
        assert!(ex.background_pending());
        ex.background_step();
        assert_eq!(steps.get(), 1);
        assert!(!ex.background_pending());
    }
}
