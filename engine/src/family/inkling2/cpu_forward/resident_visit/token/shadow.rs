//! Admission is read-only with respect to the sequence. After commitment there
//! is no fallback even for an enqueue error: a kernel may have appended K/V.
use super::*;
use crate::family::inkling2::switches::Switch;

impl CpuForward {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(in crate::family::inkling2) fn reclaim_experts_for_demand(
        &mut self,
        deficit_bytes: u64,
        prefill_active: bool,
    ) -> Result<(usize, u64), EngError> {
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

    #[cfg_attr(not(test), allow(dead_code))]
    pub(in crate::family::inkling2) fn restore_experts_on_slack(
        &mut self,
        slack_bytes: u64,
        prefill_active: bool,
    ) -> Result<(usize, u64), EngError> {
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
                ws.materialize(
                    cuda,
                    Cursor {
                        states: &mut states,
                        position,
                        past,
                        capacities: &capacities,
                    },
                )
            },
        );
        self.state = states;
        outcome
    }
}
