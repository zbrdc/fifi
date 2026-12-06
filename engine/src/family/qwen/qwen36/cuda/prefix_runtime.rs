//! The step's deferred prefix lifecycle, delegating to `family::decode_step::prefix`.
use super::super::{
    prefix::{
        CudaPrefillPath, PinnedPoolAdmission, StagePinnedArgs, admit_device_tip, admit_pinned_pool,
        complete_pinned_save, configure_tiered_store, restore_pinned_snapshot, stage_pinned_save,
    },
    state::pinned::PinnedSnapshot,
};
use super::QwenResidentStep;
use crate::{
    EngError,
    family::{
        decode_step::state_layout::StateLayout,
        kv_disk::DiskOwner,
        session::{DecodeSession, PrefixIdentity, SaveKind},
    },
};

const LABEL: &str = "q36 cuda";
const TIERED_EXTRA_BYTES_ENV: &str = "Q36_TIERED_PREFIX_EXTRA_BYTES";
const PIN_BYTES_ENV: &str = "Q36_CUDA_PINNED_PREFIX_BYTES";
const KILL_SWITCHES_HINT: &str =
    "Q36_CUDA_PINNED_PREFIX=0 (pageable), Q36_CUDA_STATE_ONLY_PREFIX=0 (pinned only)";
const DEVICE_TIP_DISABLE_HINT: &str = "Q36_CUDA_STATE_ONLY_PREFIX=0";

impl QwenResidentStep<'_> {
    /// Names the weights, tokenizer and template this load serves. Without all three nothing is
    /// written to disk and nothing is read from it.
    pub(crate) fn set_prefix_identity(&mut self, identity: PrefixIdentity) {
        self.prefix_identity = identity;
        if let Some(park) = &mut self.park {
            let attn = &self.res.dims.shape.attn;
            park.set_qwen36_identity_with_transform(
                self.state.layout(),
                attn.rotary_dim,
                attn.theta,
                &self.prefix_identity,
                self.state.kv_transform(),
            );
        }
    }

    pub(crate) fn prefix_identity(&self) -> PrefixIdentity {
        self.prefix_identity.clone()
    }

    /// Import refills the report; freeze lookup facts afterward, before later saves replace it.
    pub(crate) fn record_prefix_lookup(&mut self, prompt: &[u32], covered: usize) {
        self.prefill_report
            .observe_prefix_lookup(&self.prefix, prompt, covered);
        self.prefill_report.prefix_lookup.tier = self.restore_tier(covered);
    }

    /// Called once after tiered banks are attached and serving has enabled prefix reuse.
    pub(crate) fn configure_tiered_prefix_store(
        &mut self,
        capacity: usize,
    ) -> Result<(), EngError> {
        let layout = StateLayout::new(&self.res.dims, &self.seq_options(capacity))?;
        configure_tiered_store(
            LABEL,
            "Qwen36 tiered prefix",
            TIERED_EXTRA_BYTES_ENV,
            &mut self.prefix,
            &layout,
            capacity,
        )
    }

    pub(crate) fn enable_pinned_prefix(&mut self) -> Result<(), EngError> {
        self.enable_pinned_prefix_with(None)
    }

    /// [`Self::enable_pinned_prefix`] with the byte cap of the pool given by the caller.
    pub(crate) fn enable_pinned_prefix_with(&mut self, cap: Option<usize>) -> Result<(), EngError> {
        if self.started || self.is_tiered() || self.prefix.key_len().is_some() {
            return Err(EngError::BadRequest(
                "pinned prefix needs a fresh non-tiered step".into(),
            ));
        }
        let spec = PinnedPoolAdmission {
            label: LABEL,
            budget_label: "Qwen36 pinned prefix",
            pin_bytes_env: PIN_BYTES_ENV,
            kill_switches_hint: KILL_SWITCHES_HINT,
        };
        self.prefix_pins = admit_pinned_pool(
            &spec,
            self.context,
            *self.state.layout(),
            cap,
            &mut self.prefix,
        )?;
        Ok(())
    }

    /// The extra device slot is accounted by the constructor before admitting the prefill arena.
    pub(crate) fn enable_device_tip(&mut self) -> Result<usize, EngError> {
        if self.started || self.prefix_pins.is_none() || self.prefix.key_len().is_some() {
            return Err(EngError::BadRequest(
                "device tip needs a fresh pinned-prefix step".into(),
            ));
        }
        let Some(tip) = admit_device_tip(
            LABEL,
            DEVICE_TIP_DISABLE_HINT,
            self.context,
            &self.stream,
            &self.state,
        )?
        else {
            return Ok(0);
        };
        let bytes = tip.bytes();
        self.device_tip = Some(tip);
        Ok(bytes)
    }

    pub(crate) fn pinned_prefix_enabled(&self) -> bool {
        self.prefix_pins.is_some()
    }

    pub(crate) fn stage_pinned_prefix(
        &mut self,
        session: &DecodeSession,
        key: &[u32],
        kind: SaveKind,
        path: (CudaPrefillPath, PrefixIdentity),
    ) -> Result<bool, EngError> {
        let fed = self.tokens();
        let frozen = session.prepare_prefix_save(key, fed)?;
        self.complete_prefix_save()?;
        if self.prefix.limits().entries == 0 {
            return Ok(false);
        }
        self.free_slot_for_save();
        let pool = self
            .prefix_pins
            .as_mut()
            .ok_or_else(|| EngError::BadRequest("pinned prefix was not enabled".into()))?;
        self.pending_prefix = stage_pinned_save(
            StagePinnedArgs {
                context: self.context,
                stream: &self.stream,
                state: &mut self.state,
                prefix: &mut self.prefix,
                pool,
                device_tip: self.device_tip.as_mut(),
            },
            frozen,
            fed,
            key,
            kind,
            path,
        )?;
        Ok(self.pending_prefix.is_some())
    }

    /// Drops a pending pinned-prefix save without finishing it.
    pub(crate) fn drop_pending_prefix(&mut self) {
        self.pending_prefix = None;
    }

    pub(crate) fn complete_prefix_save(&mut self) -> Result<(), EngError> {
        let Some(pending) = self.pending_prefix.take() else {
            return Ok(());
        };
        if self.state.health() != crate::family::graph_state::book::Health::Valid {
            return Ok(());
        }
        let pool = self
            .prefix_pins
            .as_mut()
            .ok_or_else(|| EngError::BadRequest("pending prefix lost its pool".into()))?;
        if complete_pinned_save(
            LABEL,
            self.context,
            &self.stream,
            &self.state,
            &mut self.prefix,
            pool,
            pending,
        )? {
            self.spill_after_save();
        }
        Ok(())
    }

    pub(crate) fn restore_pinned_prefix(&mut self, saved: &PinnedSnapshot) -> Result<(), EngError> {
        self.complete_prefix_save()?;
        let pool = self
            .prefix_pins
            .as_mut()
            .ok_or_else(|| EngError::BadRequest("pinned snapshot lost its pool".into()))?;
        let source = restore_pinned_snapshot(
            LABEL,
            self.context,
            &self.stream,
            &mut self.state,
            pool,
            self.device_tip.as_ref(),
            saved,
        )?;
        self.restore_source = Some(source);
        self.refill_prefill_report();
        Ok(())
    }
}
