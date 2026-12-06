//! Admission is read-only with respect to the sequence. After commitment there
//! is no fallback even for an enqueue error: a kernel may have appended K/V.
use super::*;
use crate::family::inkling2::switches::Switch;
use std::time::{Duration, Instant};

/// Extra VRAM headroom requested above the shared [`crate::family::mem::DEVICE`]
/// `runtime_overhead_floor` (`384 MiB`) when prefill workspaces are not yet pooled
/// (`384 MiB + 128 MiB = 512 MiB`, matching `DEVICE_HEADROOM`).
pub(in crate::family::inkling2) const PREFILL_WORKSPACE_HEADROOM_BYTES: u64 = 128 << 20;
/// Periodic decode-step stride for probing runtime VRAM pressure when opt-in
/// `FIFI_MOE_EVICT=1` is armed (amortizes `cuMemGetInfo` to <5 us/tok).
const DECODE_PRESSURE_PROBE_STRIDE: u32 = 32;
/// Minimum interval between idle-worker VRAM slack probes when evicted experts await restoration.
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
    if free_bytes < required {
        RuntimePressureAction::Reclaim {
            deficit_bytes: required - free_bytes,
        }
    } else if has_evicted {
        let slack_bytes = free_bytes - required;
        if slack_bytes > 0 {
            RuntimePressureAction::Restore { slack_bytes }
        } else {
            RuntimePressureAction::None
        }
    } else {
        RuntimePressureAction::None
    }
}

impl CpuForward {
    pub(in crate::family::inkling2) fn runtime_per_expert_evict_armed(&self) -> bool {
        match &self.weights {
            Weights::Gguf(w) => w.runtime_per_expert_evict_armed(),
            _ => false,
        }
    }

    pub(in crate::family::inkling2) fn has_evicted_experts(&self) -> bool {
        match &self.weights {
            Weights::Gguf(w) => w.has_evicted_experts(),
            _ => false,
        }
    }

    fn free_vram_bytes(&self) -> Option<u64> {
        match &self.weights {
            Weights::Gguf(w) => w.free_vram_bytes(),
            _ => None,
        }
    }

    pub(in crate::family::inkling2) fn reclaim_experts_for_demand(
        &mut self,
        deficit_bytes: u64,
        prefill_active: bool,
    ) -> Result<(usize, u64), EngError> {
        // Materialize any device-resident conv tails before dropping `resident_token`.
        self.materialize_token_rows()?;
        let Weights::Gguf(w) = &self.weights else {
            return Ok((0, 0));
        };
        let (evicted, freed) =
            w.reclaim_experts_for_demand(&self.spec, deficit_bytes, prefill_active)?;
        if evicted > 0 {
            self.resident_token = None;
            self.release_prefill_pool();
        }
        Ok((evicted, freed))
    }

    pub(in crate::family::inkling2) fn restore_experts_on_slack(
        &mut self,
        slack_bytes: u64,
        prefill_active: bool,
    ) -> Result<(usize, u64), EngError> {
        // Materialize any device-resident conv tails before dropping `resident_token`.
        self.materialize_token_rows()?;
        let Weights::Gguf(w) = &self.weights else {
            return Ok((0, 0));
        };
        let (restored, bytes) =
            w.restore_experts_on_slack(&self.spec, slack_bytes, prefill_active)?;
        if restored > 0 {
            self.resident_token = None;
            self.release_prefill_pool();
        }
        Ok((restored, bytes))
    }

    /// Server-level runtime VRAM pressure check (strictly opt-in via `FIFI_MOE_EVICT=1`).
    ///
    /// Reclamation priority order (coordinated with R17 shared `DEVICE.runtime_overhead_floor`,
    /// never releasing `ResidentAttention` KV rings):
    /// 1. Release transient `PrefillPool` and `ResidentToken` workspaces first, then re-probe VRAM.
    /// 2. Only if free VRAM remains below `DEVICE.runtime_overhead_floor + needed_bytes`, invoke
    ///    the shared `MoeEvictController` to compact cold MoE experts.
    pub(in crate::family::inkling2) fn maybe_reclaim_for_vram_pressure(
        &mut self,
        needed_bytes: u64,
        prefill_active: bool,
    ) -> Result<(usize, u64), EngError> {
        if !self.runtime_per_expert_evict_armed() {
            return Ok((0, 0));
        }
        let Some(free_before) = self.free_vram_bytes() else {
            return Ok((0, 0));
        };
        let floor = crate::family::mem::DEVICE.runtime_overhead_floor;
        let RuntimePressureAction::Reclaim { .. } =
            evaluate_runtime_pressure(free_before, needed_bytes, floor, false)
        else {
            return Ok((0, 0));
        };
        // Step 1: reclaim transient workspaces before evicting any MoE expert.
        let had_transient = !self.prefill_pool.borrow().is_empty() || self.resident_token.is_some();
        if had_transient {
            self.materialize_token_rows()?;
            self.resident_token = None;
            self.release_prefill_pool();
        }
        let Some(free_after_transient) = self.free_vram_bytes() else {
            return Ok((0, 0));
        };
        let RuntimePressureAction::Reclaim { deficit_bytes } =
            evaluate_runtime_pressure(free_after_transient, needed_bytes, floor, false)
        else {
            return Ok((0, 0));
        };
        // Step 2: reclaim cold MoE experts through the shared `MoeEvictController`.
        self.reclaim_experts_for_demand(deficit_bytes, prefill_active)
    }

    /// Server-level idle-slack restoration check (strictly opt-in via `FIFI_MOE_EVICT=1`).
    /// Uses the shared R17 `DEVICE.runtime_overhead_floor` and delegates dwell & `1.5x` headroom
    /// hysteresis to `MoeEvictController`.
    pub(in crate::family::inkling2) fn maybe_restore_experts_on_slack(
        &mut self,
        prefill_active: bool,
    ) -> Result<(usize, u64), EngError> {
        if !self.runtime_per_expert_evict_armed() || !self.has_evicted_experts() {
            return Ok((0, 0));
        }
        let Some(free) = self.free_vram_bytes() else {
            return Ok((0, 0));
        };
        let floor = crate::family::mem::DEVICE.runtime_overhead_floor;
        let RuntimePressureAction::Restore { slack_bytes } =
            evaluate_runtime_pressure(free, 0, floor, true)
        else {
            return Ok((0, 0));
        };
        self.restore_experts_on_slack(slack_bytes, prefill_active)
    }

    /// Periodic decode-path VRAM pressure probe (strictly no-op when `FIFI_MOE_EVICT` is off).
    pub(in crate::family::inkling2) fn maybe_probe_decode_vram_pressure(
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

    /// Turn-end runtime maintenance: releases tight prefill workspaces, resets decode probe state,
    /// and attempts idle-slack restoration (or pressure reclamation if still tight) when armed.
    pub(in crate::family::inkling2) fn on_serve_turn_end(&mut self) {
        self.release_prefill_pool_if_tight(true);
        self.decode_pressure_probe_tick = 0;
        if !self.runtime_per_expert_evict_armed() {
            return;
        }
        if self.has_evicted_experts() {
            self.last_idle_restore_probe = Some(Instant::now());
            if let Err(err) = self.maybe_restore_experts_on_slack(false) {
                eprintln!("inkling2 cuda: moe_evict turn-end restore failed: {err:?}");
            }
        } else if let Err(err) = self.maybe_reclaim_for_vram_pressure(0, false) {
            eprintln!("inkling2 cuda: moe_evict turn-end pressure check failed: {err:?}");
        }
    }

    pub(in crate::family::inkling2) fn idle_moe_evict_pending(&self) -> bool {
        self.runtime_per_expert_evict_armed() && self.has_evicted_experts()
    }

    pub(in crate::family::inkling2) fn idle_moe_evict_step(&mut self) {
        if !self.idle_moe_evict_pending() {
            return;
        }
        if self
            .last_idle_restore_probe
            .is_some_and(|last| last.elapsed() < IDLE_RESTORE_PROBE_COOLDOWN)
        {
            return;
        }
        self.last_idle_restore_probe = Some(Instant::now());
        if let Err(err) = self.maybe_restore_experts_on_slack(false) {
            eprintln!("inkling2 cuda: moe_evict idle restore failed: {err:?}");
        }
    }

    pub(in crate::family::inkling2::cpu_forward) fn admit_resident_token(
        &mut self,
    ) -> Result<bool, EngError> {
        if !Switch::ResidentToken.on() || self.draft_window_enabled() || !self.taps.is_empty() {
            return Ok(false);
        }
        let Weights::Gguf(w) = &self.weights else {
            return Ok(false);
        };
        let Some(cuda) = w.cuda() else {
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
        let Weights::Gguf(w) = &self.weights else {
            return Ok(false);
        };
        let Some(cuda) = w.cuda() else {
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
    pub(in crate::family::inkling2) fn greedy_resident_token(
        &mut self,
        id: u32,
        vocab: usize,
    ) -> Result<Option<u32>, EngError> {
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
        self.commit_resident_with(|ws, f, cuda, states| ws.run_greedy(f, cuda, states, id, vocab))
            .map(Some)
    }

    pub(in crate::family::inkling2::cpu_forward) fn commit_resident_token(
        &mut self,
        id: u32,
    ) -> Result<Vec<f32>, EngError> {
        self.commit_resident_with(|ws, f, cuda, states| ws.run(f, cuda, states, id))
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
            let Weights::Gguf(w) = &self.weights else {
                unreachable!("admitted GGUF token")
            };
            let cuda = w.cuda().expect("admitted CUDA token");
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
    /// and the K/V of device prompt visits. Every host-orchestrated consumer calls it first; it
    /// is a no-op while no visit is resident or ring-only.
    pub(in crate::family::inkling2::cpu_forward) fn materialize_resident(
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

    /// The K/V rows of one ring-only visit, read back into its host state.
    pub(in crate::family::inkling2::cpu_forward) fn materialize_ring(
        &self,
        slot: usize,
        state: &mut VisitState,
    ) -> Result<(), EngError> {
        if !state.is_ring_only() {
            return Ok(());
        }
        let Weights::Gguf(w) = &self.weights else {
            return Err(bad("ring-only rows without GGUF weights"));
        };
        let Some((_, attention)) = w.cuda().and_then(|cuda| cuda.resident_attention()) else {
            return Err(bad("ring-only rows without the device attention"));
        };
        let capacity = self
            .visits
            .iter()
            .find(|v| v.state_slot == slot)
            .map_or(0, |v| self.kv_capacity(v.attention));
        let rows = attention.download_prompt_ring(slot, state.position())?;
        state.adopt_ring(rows, capacity);
        Ok(())
    }

    /// Brings the rows of a chain token back to the host state; ring-only visits stay so.
    pub(in crate::family::inkling2::cpu_forward) fn materialize_token_rows(
        &mut self,
    ) -> Result<(), EngError> {
        self.materialize_token_rows_with_kv(true)
    }

    pub(in crate::family::inkling2::cpu_forward) fn materialize_token_rows_with_kv(
        &mut self,
        include_kv: bool,
    ) -> Result<(), EngError> {
        if !self.state.iter().any(VisitState::is_resident) {
            return Ok(());
        }
        let Weights::Gguf(w) = &self.weights else {
            return Err(bad("resident rows without GGUF weights"));
        };
        let Some(cuda) = w.cuda() else {
            return Err(bad("resident rows without the CUDA projection"));
        };
        let past = self.math.sconv_kernel_size - 1;
        let capacities: Vec<usize> = (0..self.state.len())
            .map(|slot| {
                self.visits
                    .iter()
                    .find(|v| v.state_slot == slot)
                    .map_or(0, |v| self.kv_capacity(v.attention))
            })
            .collect();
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
