//! Shared zero-D2H / zero-sync single-token `Mailbox` decode runtime for cached MoE stacks.
//!
//! Reuses [`expert_store`](super::expert_store)'s `open_shard_regions`, `MailboxAdapter`,
//! `seed_last_seen`, and timeout/wrap constants alongside [`LayerServer::spawn_shards`] and the
//! resident `tiered_classify_lru_to_mailbox` / `tiered_wait_add` kernels. Families with resident
//! slot stacks (e.g., Flash-Next GGUF caches) wire `arm`, `classify`, `wait_add`, and `finish`
//! around their existing router / shared / routed-expert phases. They do not re-implement LRU pick
//! readbacks, per-layer host syncs, or `RequestPort` adapters.

use std::cell::Cell;
use std::path::Path;

use crate::EngError;
use crate::expert_tier::cpu_pool::{CpuPool, ExpertKernel};
use crate::expert_tier::locator::ExpertLocator;
use crate::expert_tier::server::{LayerServer, MAX_PICKS};
use crate::family::mem::moe_evict::use_mailbox_from_env;
use crate::family::step::expert_store::{
    LRU_VISIT_WRAP_THRESHOLD, MAILBOX_POOL_TIMEOUT, MAILBOX_STATUS_PINNED_BYTES,
    MAILBOX_WAIT_TIMEOUT_NS, MailboxAdapter, open_shard_regions, seed_last_seen,
    seed_last_seen_bytes,
};
use crate::kernels::cuda::resident::tiered_classify::{
    CTRL_BYTES, ClassifyCall, ClassifyShape, LOG_BYTES_PER_PICK, MAX_TOP_K, REQUEST_BYTES,
};
use crate::kernels::cuda::resident::tiered_wait_add::WaitAddCall;
use crate::kernels::cuda::{
    CudaContext, DeviceBuffer, DeviceEvent, DeviceRange, DeviceStream, Mailbox, PinnedBuf,
};
use crate::kernels::expert_cpu::{ExpertActivation, ExpertShape};
use crate::kernels::expert_cpu_q8k::DotBackend;
use crate::weights::{ExpertTensorNames, GgufWeights};

const _: () = assert!(MAX_PICKS == MAX_TOP_K);

/// Cumulative counters recorded by [`MailboxDecode`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MailboxTotals {
    /// Layers classified through `tiered_classify_lru_to_mailbox`.
    pub(crate) visits: u64,
    /// Per-layer miss requests served by [`LayerServer`] (each holds 1..=`top_k` missed experts).
    pub(crate) requests: u64,
    pub(crate) busy_us: u64,
}

/// Device-side LRU classifier + host CPU `LayerServer` for identity-seeded cached MoE layers.
///
/// Field drop order is safety-critical: `server` stops and joins before `mailbox` unmaps.
pub(crate) struct MailboxDecode {
    server: LayerServer,
    mailbox: Mailbox,
    slot_row_devs: Vec<DeviceBuffer>,
    last_seen_devs: Vec<DeviceBuffer>,
    slot_ids: DeviceBuffer,
    weights: DeviceBuffer,
    log_out: DeviceBuffer,
    ctrl: DeviceBuffer,
    word: DeviceBuffer,
    dummy_mbox_req: DeviceBuffer,
    dummy_mbox_row: DeviceBuffer,
    status_pinned: PinnedBuf,
    read_event: DeviceEvent,
    n_expert: usize,
    slots: usize,
    top_k: usize,
    hidden: usize,
    armed: bool,
    last_seq: u64,
    poisoned: bool,
    pending_visits: Cell<u64>,
    totals: MailboxTotals,
}

/// Builds the identity `slot_row_dev` table (`0..slots` -> `0..slots`, `slots..experts` -> `-1`).
fn identity_slot_row_bytes(experts: usize, slots: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(experts * size_of::<i32>());
    for id in 0..experts {
        let slot: i32 = if id < slots { id as i32 } else { -1 };
        bytes.extend_from_slice(&slot.to_le_bytes());
    }
    bytes
}

impl MailboxDecode {
    /// Opens [`MailboxDecode`] for checkpoints that support shard-mapped
    /// `LayerServer::spawn_shards` with `FIFI_MOE_EVICT_MAILBOX=1` set. For a disabled switch
    /// or ineligible checkpoint, it returns `Ok(None)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_open_from_env(
        ctx: &CudaContext,
        gguf: &GgufWeights,
        primary_path: &Path,
        block_indices: &[usize],
        experts: usize,
        slots: usize,
        top_k: usize,
        shape: ExpertShape,
        activation: ExpertActivation,
        label: &str,
    ) -> Result<Option<Self>, EngError> {
        if !use_mailbox_from_env()? {
            return Ok(None);
        }
        let opened = Self::try_open(
            ctx,
            gguf,
            primary_path,
            block_indices,
            experts,
            slots,
            top_k,
            shape,
            activation,
        )?;
        if opened.is_some() {
            eprintln!("{label}: opt-in zero-D2H Mailbox decode active (FIFI_MOE_EVICT_MAILBOX=1)");
        } else {
            eprintln!(
                "{label}: FIFI_MOE_EVICT_MAILBOX=1 requested but checkpoint/shape is ineligible; using staged cache"
            );
        }
        Ok(opened)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_open(
        ctx: &CudaContext,
        gguf: &GgufWeights,
        primary_path: &Path,
        block_indices: &[usize],
        experts: usize,
        slots: usize,
        top_k: usize,
        shape: ExpertShape,
        activation: ExpertActivation,
    ) -> Result<Option<Self>, EngError> {
        if block_indices.is_empty()
            || block_indices.len() > 1024
            || experts > 4096
            || slots < top_k
            || slots > experts
            || top_k == 0
            || top_k > MAX_TOP_K
        {
            return Ok(None);
        }
        let mappings = open_shard_regions(gguf, Some(primary_path));
        if mappings.shards.is_empty() {
            return Ok(None);
        }
        let locator = match ExpertLocator::new_for_shards(
            gguf.header(),
            gguf.shard_lens(),
            &ExpertTensorNames::standard(),
            block_indices,
            experts,
            shape,
        ) {
            Ok(loc) => loc,
            Err(_) => return Ok(None),
        };
        let mailbox = match ctx.mailbox(shape.hidden) {
            Ok(mb) => mb,
            Err(_) => return Ok(None),
        };
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 8));
        let pool = CpuPool::with_kernel_and_activation(
            threads,
            shape,
            ExpertKernel::Q8g(
                DotBackend::detect(),
                crate::kernels::cuda::q8_quant_policy(),
            ),
            activation,
        )
        .map_err(|e| EngError::Backend {
            operation: "mailbox_decode_pool",
            message: format!("failed to spawn cold-expert CPU pool: {e:?}"),
        })?;
        let port = mailbox.port()?;
        let server = LayerServer::spawn_shards(
            MailboxAdapter(port),
            locator,
            mappings.shards,
            pool,
            MAILBOX_POOL_TIMEOUT,
        )
        .map_err(|e| EngError::Backend {
            operation: "mailbox_decode_server",
            message: format!("failed to spawn mailbox server: {e:?}"),
        })?;

        let row_bytes = identity_slot_row_bytes(experts, slots);
        let mut slot_row_devs = Vec::with_capacity(block_indices.len());
        let mut last_seen_devs = Vec::with_capacity(block_indices.len());
        for _ in 0..block_indices.len() {
            slot_row_devs.push(ctx.upload(&row_bytes)?);
            last_seen_devs.push(seed_last_seen(ctx, slots)?);
        }
        let mut ctrl_init = [0u8; CTRL_BYTES];
        ctrl_init[24..32].copy_from_slice(&(experts as u64).to_le_bytes());
        let [
            slot_ids,
            weights,
            log_out,
            word,
            dummy_mbox_req,
            dummy_mbox_row,
        ] = ctx.allocate_zeroed_array([
            top_k * size_of::<i32>(),
            top_k * size_of::<f32>(),
            top_k * LOG_BYTES_PER_PICK,
            4,
            REQUEST_BYTES,
            shape.hidden * size_of::<f32>(),
        ])?;

        Ok(Some(Self {
            server,
            mailbox,
            slot_row_devs,
            last_seen_devs,
            slot_ids,
            weights,
            log_out,
            ctrl: ctx.upload(&ctrl_init)?,
            word,
            dummy_mbox_req,
            dummy_mbox_row,
            status_pinned: ctx.pinned_buf(MAILBOX_STATUS_PINNED_BYTES)?,
            read_event: ctx.host_sync_event()?,
            n_expert: experts,
            slots,
            top_k,
            hidden: shape.hidden,
            armed: false,
            last_seq: 0,
            poisoned: false,
            pending_visits: Cell::new(0),
            totals: MailboxTotals::default(),
        }))
    }

    pub(crate) fn arm(&mut self) {
        if !self.poisoned && !self.armed {
            self.server.arm();
            self.armed = true;
        }
    }

    pub(crate) fn is_armed(&self) -> bool {
        self.armed
    }

    pub(crate) fn totals(&self) -> MailboxTotals {
        self.totals
    }

    /// Queues `tiered_classify_lru_to_mailbox` and returns `(slot_ids, weights_out)` for phase 2.
    pub(crate) fn classify<'a>(
        &'a self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        layer: usize,
        ids: DeviceRange<'_>,
        weights: DeviceRange<'_>,
        norm_row: DeviceRange<'_>,
    ) -> Result<(DeviceRange<'a>, DeviceRange<'a>), EngError> {
        let slot_row = self.slot_row_devs.get(layer).ok_or_else(|| {
            EngError::BadRequest(format!("mailbox_decode: layer {layer} out of range"))
        })?;
        let last_seen = &self.last_seen_devs[layer];
        let slot_ids = self.slot_ids.range(0, self.top_k * size_of::<i32>())?;
        let weights_out = self.weights.range(0, self.top_k * size_of::<f32>())?;
        ctx.tiered_classify_lru_to_mailbox(
            stream,
            ClassifyCall {
                shape: ClassifyShape {
                    n_expert: self.n_expert,
                    slots: self.slots,
                    top_k: self.top_k,
                    hidden: self.hidden,
                    layer,
                },
                ids,
                weights,
                slot_row: slot_row.range(0, self.n_expert * size_of::<i32>())?,
                norm_row,
                slot_ids_out: slot_ids,
                weights_out,
                log_out: self.log_out.range(0, self.top_k * LOG_BYTES_PER_PICK)?,
                ctrl: self.ctrl.range(0, CTRL_BYTES)?,
                word: self.word.range(0, 4)?,
                mbox_req: self.dummy_mbox_req.range(0, REQUEST_BYTES)?,
                mbox_row: self
                    .dummy_mbox_row
                    .range(0, self.hidden * size_of::<f32>())?,
            },
            last_seen.range(0, self.slots * size_of::<u64>())?,
            &self.mailbox,
        )?;
        self.pending_visits
            .set(self.pending_visits.get().saturating_add(1));
        Ok((slot_ids, weights_out))
    }

    pub(crate) fn wait_add(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        resid_out: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        ctx.tiered_wait_add(
            stream,
            WaitAddCall {
                hidden: self.hidden,
                ctrl: self.ctrl.range(0, CTRL_BYTES)?,
                word: self.word.range(0, 4)?,
                resid: resid_out,
                mailbox: &self.mailbox,
                timeout_ns: MAILBOX_WAIT_TIMEOUT_NS,
            },
        )
    }

    /// Reads coalesced `ctrl[2..4] + word` in one stream-ordered event wait and collects the
    /// CPU [`LayerServer`] for the token.
    pub(crate) fn finish(
        &mut self,
        ctx: &CudaContext,
        stream: &DeviceStream,
    ) -> Result<(), EngError> {
        if !self.armed {
            return Ok(());
        }
        self.armed = false;
        let visits_this_token = self.pending_visits.replace(0);
        let status_res = (|| {
            let enqueue_res = (|| {
                ctx.copy_to_pinned(stream, self.ctrl.range(16, 16)?, &mut self.status_pinned, 0)?;
                ctx.copy_to_pinned(stream, self.word.range(0, 4)?, &mut self.status_pinned, 16)?;
                stream.record(&self.read_event)
            })();
            if let Err(err) = enqueue_res {
                let _ = self.status_pinned.synchronize(stream);
                return Err(err);
            }
            PinnedBuf::wait_all(&mut [&mut self.status_pinned], &self.read_event)?;
            let mut status_bytes = [0u8; 20];
            self.status_pinned.read(0, &mut status_bytes)?;
            let seq = u64::from_le_bytes(status_bytes[0..8].try_into().expect("8 bytes"));
            let visit = u64::from_le_bytes(status_bytes[8..16].try_into().expect("8 bytes"));
            let word = i32::from_le_bytes(status_bytes[16..20].try_into().expect("4 bytes"));
            Ok((seq, visit, word))
        })();
        let (expected, visit_seq, word) = match &status_res {
            Ok((seq_now, visit, word)) => {
                let delta = seq_now.saturating_sub(self.last_seq);
                self.last_seq = *seq_now;
                (delta, *visit, *word)
            }
            Err(_) => (0, 0, 0),
        };
        let served = self.server.collect(expected);
        self.totals.visits = self.totals.visits.saturating_add(visits_this_token);
        self.totals.requests = self.totals.requests.saturating_add(served.served);
        let busy_us = served.busy.as_micros().min(u128::from(u64::MAX)) as u64;
        self.totals.busy_us = self.totals.busy_us.saturating_add(busy_us);
        if status_res.is_err() {
            self.poisoned = true;
        }
        status_res?;
        if let Some(err) = served.first_error {
            self.poisoned = true;
            return Err(EngError::Backend {
                operation: "mailbox_decode",
                message: format!("cold-expert mailbox server error: {err:?}"),
            });
        }
        if visit_seq >= LRU_VISIT_WRAP_THRESHOLD {
            let seed_base = (self.n_expert as u64).to_le_bytes();
            if let Err(err) = self.ctrl.write_at(stream, 24, &seed_base) {
                self.poisoned = true;
                return Err(err);
            }
            let seen_bytes = seed_last_seen_bytes(self.slots);
            for dev in &self.last_seen_devs {
                if let Err(err) = dev.write_at(stream, 0, &seen_bytes) {
                    self.poisoned = true;
                    return Err(err);
                }
            }
        }
        if word != 0 {
            let _ = self.word.zero_at(stream, 0, 4);
            return Err(EngError::Backend {
                operation: "mailbox_decode",
                message: format!("device tiered classify/wait fault (word=0x{word:x})"),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_slot_row_marks_resident_and_cold_experts() {
        let bytes = identity_slot_row_bytes(5, 3);
        let got: Vec<i32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        assert_eq!(got, [0, 1, 2, -1, -1]);
    }
}
