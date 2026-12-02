//! The serving entry of the Raon-1 family: the engine start that `enginesrv` calls for a
//! `raon1` entry. The weights are one GGUF file; the tokenizer bundle comes from the same file.
//!
//! One session per engine, driven by the shared [`SerialDecode`] executor with prompt reuse over
//! [`DecodeSession`]. The model side is [`RaonStep`], the shared [`DeviceStepper`] over
//! [`Raon1Device`]: prompt rows run as chunks without the head, greedy decode picks tokens on the
//! device when the embedding table is resident, non-greedy requests with `top_k <= 20` or open
//! vocabulary draw via the host-equal device shortlist and softmax-mass certificate, and other
//! requests read the logits row back to the host sampler.

use std::path::Path;

use crate::{
    EngError, family::qwen::flash_next::factory::StartedEngine, sched::worker::ReadyNote,
    tokenizer::TokenizerBundle,
};

/// The server-family key a config names to select this family.
pub(crate) const FAMILY: &str = "raon1";

/// Opt-in switch for multi-session [`PooledSessions`] serving on Raon-1 (default OFF until
/// qualified; set `FIFI_RAON_POOLED_SESSIONS=1|true|on|yes` to enable).
#[cfg(feature = "native-cuda")]
pub(crate) const RAON_POOLED_SESSIONS_VAR: &str = "FIFI_RAON_POOLED_SESSIONS";

/// Optional session ceiling when [`RAON_POOLED_SESSIONS_VAR`] is enabled (default 4, range 1..=16).
#[cfg(any(test, feature = "native-cuda"))]
pub(crate) const RAON_MAX_SEQS_VAR: &str = "FIFI_RAON_MAX_SEQS";

#[cfg(any(test, feature = "native-cuda"))]
const DEFAULT_POOLED_MAX_SEQS: usize = 4;
#[cfg(any(test, feature = "native-cuda"))]
const MAX_POOLED_SEQS: usize = 16;

#[cfg(any(test, feature = "native-cuda"))]
fn parse_pooled_flag(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        )
    })
}

#[cfg(any(test, feature = "native-cuda"))]
fn parse_max_seqs(raw: Option<&str>) -> Result<usize, EngError> {
    let Some(text) = raw else {
        return Ok(DEFAULT_POOLED_MAX_SEQS);
    };
    let n = text.trim().parse::<usize>().map_err(|_| {
        EngError::BadRequest(format!(
            "{RAON_MAX_SEQS_VAR}={text:?} is not a valid integer"
        ))
    })?;
    if !(1..=MAX_POOLED_SEQS).contains(&n) {
        return Err(EngError::BadRequest(format!(
            "{RAON_MAX_SEQS_VAR}={n} must be in 1..={MAX_POOLED_SEQS}"
        )));
    }
    Ok(n)
}

#[cfg(feature = "native-cuda")]
fn raon_pooled_sessions_from_env() -> Result<Option<usize>, EngError> {
    if !parse_pooled_flag(std::env::var(RAON_POOLED_SESSIONS_VAR).ok().as_deref()) {
        return Ok(None);
    }
    parse_max_seqs(std::env::var(RAON_MAX_SEQS_VAR).ok().as_deref()).map(Some)
}

/// Starts the engine thread for the GGUF at `model_path` (the file, or a directory with one
/// Raon-1 GGUF). `context_limit` is the configured limit; `None` derives it from device memory.
#[cfg(not(feature = "native-cuda"))]
pub(crate) fn start_raon1_engine(
    model_path: &Path,
    context_limit: Option<u32>,
    bundle: TokenizerBundle,
    kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
    prefix_reuse: bool,
    ready_note: ReadyNote,
) -> Result<StartedEngine, EngError> {
    let _ = (
        model_path,
        context_limit,
        bundle,
        kv_cache,
        prefix_reuse,
        ready_note,
    );
    Err(EngError::BadRequest(
        "engine config: Raon-1 serves on CUDA; build with --features native-cuda on Linux".into(),
    ))
}

#[cfg(all(test, feature = "native-cuda"))]
pub(crate) use device::{RaonStep, start_raon1_pooled_engine};
#[cfg(feature = "native-cuda")]
pub(crate) use device::start_raon1_engine;

#[cfg(feature = "native-cuda")]
mod device {
    use super::*;
    use crate::family::engine_announce::spawn_planned_engine;
    use crate::family::raon::raon1::cuda::{CHUNK, HeadRows, Raon1Device, Raon1Part};
    use crate::family::session::Kept;
    use crate::family::step::pooled_host::{PooledDeviceStep, pooled_reuse_gguf_disk};
    use crate::family::step::snapshot::{SnapshotShape, StateSnapshot};
    use crate::family::step::state::AsyncSnapshotImport;
    #[cfg(test)]
    use crate::family::step::stepper::DeviceStepper;
    use crate::family::step::stepper::{DeviceStep, ShortlistIo, serial_reuse_gguf_disk};

    /// The served stepper of Raon-1: shared position/generation/failure tracking over
    /// [`Raon1Device`].
    #[cfg(test)]
    pub(crate) type RaonStep = DeviceStepper<Raon1Device>;

    impl DeviceStep for Raon1Device {
        const OPERATION: &'static str = "raon1";

        fn feed_rows(&mut self, tokens: &[u32], pos: usize) -> Result<(), EngError> {
            self.feed(tokens, pos, HeadRows::None)?;
            Ok(())
        }

        fn decode_to_logits(&mut self, token: u32, pos: usize) -> Result<(), EngError> {
            self.step_decode(token, pos)
        }

        fn shortlist_io(&self) -> Option<ShortlistIo<'_>> {
            Some(self.shortlist_io())
        }

        fn takes_tokens(&self) -> bool {
            self.takes_tokens()
        }

        fn decode_token(
            &mut self,
            token: u32,
            pos: usize,
            sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            self.decode_token(token, pos, sampler_vocab)
        }

        fn reset(&mut self) -> Result<(), EngError> {
            self.reset()
        }

        fn reset_running(&mut self) -> Result<(), EngError> {
            self.reset_running()
        }

        fn kept_bytes(&self) -> u64 {
            self.kept_bytes()
        }

        fn keep(&self, rows: usize) -> Result<Kept, EngError> {
            self.keep(rows)
        }

        fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
            self.put_back(kept)
        }

        fn step_state(
            &self,
        ) -> Option<(
            &crate::family::step::state::State,
            &crate::kernels::cuda::DeviceStream,
        )> {
            Some(self.step_state())
        }

        fn after_state_import(&mut self) {
            self.clear_cursor();
        }

        fn export_snapshot(
            &self,
            rows: usize,
        ) -> Result<Option<crate::family::step::snapshot::StateSnapshot>, EngError> {
            Raon1Device::export_snapshot(self, rows).map(Some)
        }

        fn import_snapshot(
            &mut self,
            snap: &crate::family::step::snapshot::StateSnapshot,
        ) -> Result<(), EngError> {
            Raon1Device::import_snapshot(self, snap)
        }

        fn moe_heat_report(&self) -> Option<crate::family::mem::moe_heat::MoeHeatReport> {
            self.moe_heat_report()
        }

        fn moe_evict_report(&self) -> Option<crate::family::mem::moe_evict::MoeEvictReport> {
            self.moe_evict_report()
        }

        fn after_decode_sync(&self) -> Result<(), EngError> {
            self.after_decode_sync()
        }
    }

    impl PooledDeviceStep for Raon1Device {
        type Part = Raon1Part;
        type PrefixPath = ();
        const LABEL: &'static str = "raon1";

        fn prefix_path(&self) {}

        fn context_cells(&self) -> usize {
            self.cells()
        }

        fn ceiling_cells(&self) -> usize {
            self.ceiling_cells()
        }

        fn trained_ceiling_cells(&self) -> usize {
            self.trained_ceiling_cells()
        }

        fn invalidate_part_graphs(part: &mut Raon1Part) {
            part.invalidate_graphs();
        }

        fn moe_evict_reclaimable(&self) -> (usize, u64) {
            self.moe_evict_reclaimable()
        }

        fn has_evicted_experts(&self) -> bool {
            self.has_evicted_experts()
        }

        fn moe_evict_staging_bytes(&self) -> u64 {
            self.moe_evict_staging_bytes()
        }

        fn would_reclaim_for_demand(&self, deficit_bytes: u64, prefill_active: bool) -> bool {
            self.would_reclaim_for_demand(deficit_bytes, prefill_active)
        }

        fn would_restore_on_slack(&self, slack_bytes: u64, prefill_active: bool) -> bool {
            self.would_restore_on_slack(slack_bytes, prefill_active)
        }

        fn reclaim_experts_for_demand(
            &mut self,
            deficit_bytes: u64,
            pool_free_cells: usize,
            prefill_active: bool,
        ) -> Result<((usize, u64), Option<EngError>), EngError> {
            self.reclaim_experts_for_demand(deficit_bytes, pool_free_cells, prefill_active)
        }

        fn restore_experts_on_slack(
            &mut self,
            slack_bytes: u64,
            prefill_active: bool,
        ) -> Result<((usize, u64), Option<EngError>), EngError> {
            self.restore_experts_on_slack(slack_bytes, prefill_active)
        }

        fn vocab_rows(&self) -> usize {
            self.vocab()
        }

        fn new_part(&mut self, cells: usize) -> Result<Raon1Part, EngError> {
            Raon1Device::new_part(self, cells)
        }

        fn swap_part(&mut self, part: &mut Raon1Part) {
            Raon1Device::swap_part(self, part);
        }

        fn grow_part(&mut self, part: &mut Raon1Part, cells: usize) -> Result<(), EngError> {
            Raon1Device::grow_part(self, part, cells)
        }

        fn part_cells(part: &Raon1Part) -> usize {
            part.cells()
        }

        fn part_fed(part: &Raon1Part) -> usize {
            part.fed()
        }

        fn part_cursor_mut(part: &mut Raon1Part) -> (&mut usize, &mut bool) {
            (&mut part.fed, &mut part.failed)
        }

        fn part_bytes_at(&self, cells: usize) -> u64 {
            Raon1Device::part_bytes_at(self, cells)
        }

        fn free_device_bytes(&self) -> Option<u64> {
            Raon1Device::free_device_bytes(self)
        }

        fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
            Raon1Device::sync_for_reclaim(self)
        }

        fn snapshot_shape(&self) -> SnapshotShape {
            Raon1Device::snapshot_shape(self)
        }

        fn snapshot_bytes(&self, fed: usize) -> Result<usize, EngError> {
            Raon1Device::snapshot_bytes(self, fed)
        }

        fn ensure_async_h2d_ready(&self) -> Result<bool, EngError> {
            Raon1Device::ensure_async_h2d_ready(self)
        }

        fn begin_part_h2d_restore(
            &self,
            part: &Raon1Part,
            snap: &StateSnapshot,
        ) -> Result<AsyncSnapshotImport, EngError> {
            Raon1Device::begin_part_h2d_restore(self, part, snap)
        }

        fn step_part_h2d_restore(
            &self,
            part: &mut Raon1Part,
            imp: &mut AsyncSnapshotImport,
            max_chunks: usize,
            blocking: bool,
        ) -> Result<bool, EngError> {
            Raon1Device::step_part_h2d_restore(self, part, imp, max_chunks, blocking)
        }

        fn abort_part_h2d_restore(&self, part: &mut Raon1Part, imp: &mut AsyncSnapshotImport) {
            Raon1Device::abort_part_h2d_restore(self, part, imp);
        }
    }

    fn validate_vocab(model: &Raon1Device, eos: &[u32], vocab: usize) -> Result<(), EngError> {
        if eos.is_empty() || eos.iter().any(|&id| id as usize >= model.vocab()) {
            return Err(EngError::Checkpoint(
                "raon1 serve: EOS ids must be non-empty and within the vocabulary".into(),
            ));
        }
        if vocab > model.vocab() {
            return Err(EngError::Checkpoint(
                "raon1 serve: the tokenizer vocabulary exceeds the checkpoint's".into(),
            ));
        }
        Ok(())
    }

    /// Starts a pooled multi-session Raon-1 engine via shared [`PooledSessions`] + [`PooledStepHost`].
    pub(crate) fn start_raon1_pooled_engine(
        model_path: &Path,
        context_limit: Option<u32>,
        bundle: TokenizerBundle,
        kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
        prefix_reuse: bool,
        max_seqs: usize,
        ready_note: ReadyNote,
    ) -> Result<StartedEngine, EngError> {
        let (_, files) = crate::family::gguf_select::candidates(model_path)?;
        let path = files
            .first()
            .map(|file| file.path.clone())
            .ok_or_else(|| EngError::Checkpoint("raon1 serve: no GGUF file found".into()))?;
        let text_identity = *bundle.identity();
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).map_err(|_| {
            EngError::Checkpoint("raon1 serve: the vocabulary exceeds usize".into())
        })?;
        let wanted = context_limit.map(|limit| limit as usize);
        let (engine, context) = spawn_planned_engine(
            CHUNK,
            ready_note,
            "raon1",
            move |_, announce| {
                let model = Raon1Device::load_pooled(&path, wanted, &mut |_| {})?;
                validate_vocab(&model, &eos, vocab)?;
                let (ceiling, header, pos_enc) = (
                    model.ceiling_cells(),
                    model.weights_header().clone(),
                    model.position_encoding(),
                );
                announce(u32::try_from(ceiling).unwrap_or(u32::MAX));
                let numeric = format!(
                    "raon1-cuda-f16-mla; {}",
                    crate::kernels::cuda::numeric_switches()
                );
                let (pooled, session) = pooled_reuse_gguf_disk(
                    model,
                    eos,
                    vocab,
                    CHUNK,
                    max_seqs,
                    false,
                    FAMILY,
                    "step.raon1",
                    kv_cache.as_ref(),
                    prefix_reuse,
                    &path,
                    &header,
                    &text_identity,
                    &pos_enc,
                    numeric,
                )?;
                eprintln!(
                    "raon1 cuda: pooled sessions active (max_seqs={max_seqs}, ceiling={ceiling} cells, prefix_reuse={prefix_reuse})"
                );
                Ok((pooled, session))
            },
        )?;
        Ok(StartedEngine {
            engine,
            bundle,
            context_limit: context,
        })
    }

    /// The engine thread loads the model and announces the context it planned once validated.
    pub(crate) fn start_raon1_engine(
        model_path: &Path,
        context_limit: Option<u32>,
        bundle: TokenizerBundle,
        kv_cache: Option<crate::family::kv_disk::KvCacheSettings>,
        prefix_reuse: bool,
        ready_note: ReadyNote,
    ) -> Result<StartedEngine, EngError> {
        if let Some(max_seqs) = raon_pooled_sessions_from_env()? {
            return start_raon1_pooled_engine(
                model_path,
                context_limit,
                bundle,
                kv_cache,
                prefix_reuse,
                max_seqs,
                ready_note,
            );
        }
        let (_, files) = crate::family::gguf_select::candidates(model_path)?;
        let path = files
            .first()
            .map(|file| file.path.clone())
            .ok_or_else(|| EngError::Checkpoint("raon1 serve: no GGUF file found".into()))?;
        let text_identity = *bundle.identity();
        let eos = bundle.eos_token_ids().to_vec();
        let vocab = usize::try_from(bundle.vocab_size()).map_err(|_| {
            EngError::Checkpoint("raon1 serve: the vocabulary exceeds usize".into())
        })?;
        let wanted = context_limit.map(|limit| limit as usize);
        let (engine, context) =
            spawn_planned_engine(CHUNK, ready_note, "raon1", move |_, announce| {
                let t_all = std::time::Instant::now();
                let model = Raon1Device::load(&path, wanted, &mut |_| {})?;
                let device_load_ms = t_all.elapsed().as_secs_f64() * 1e3;
                validate_vocab(&model, &eos, vocab)?;
                let (cells, header, pos_enc) = (
                    model.cells(),
                    model.weights_header().clone(),
                    model.position_encoding(),
                );
                announce(u32::try_from(cells).unwrap_or(u32::MAX));
                let t_disk = std::time::Instant::now();
                let res = serial_reuse_gguf_disk(
                    model,
                    eos,
                    vocab,
                    cells,
                    CHUNK,
                    FAMILY,
                    "step.raon1",
                    kv_cache.as_ref(),
                    prefix_reuse,
                    &path,
                    &header,
                    &text_identity,
                    &pos_enc,
                    format!(
                        "raon1-cuda-f16-mla; {}",
                        crate::kernels::cuda::numeric_switches()
                    ),
                );
                if std::env::var("FIFI_LOAD_PROFILE").as_deref() == Ok("1") {
                    let r = |v: f64| (v * 10.0).round() / 10.0;
                    eprintln!(
                        "fifi: load_profile {}",
                        serde_json::json!({
                            "family": "raon1",
                            "phase": "serve_ready",
                            "device_load_ms": r(device_load_ms),
                            "kv_disk_open_ms": r(t_disk.elapsed().as_secs_f64() * 1e3),
                            "total_ms": r(t_all.elapsed().as_secs_f64() * 1e3),
                        })
                    );
                }
                res
            })?;
        Ok(StartedEngine {
            engine,
            bundle,
            context_limit: context,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raon_pooled_sessions_flag_defaults_off_and_validates_max_seqs() {
        assert!(!parse_pooled_flag(None));
        assert!(!parse_pooled_flag(Some("0")));
        assert!(!parse_pooled_flag(Some("false")));
        assert!(parse_pooled_flag(Some("1")));
        assert!(parse_pooled_flag(Some("TRUE")));
        assert!(parse_pooled_flag(Some("yes")));
        assert!(parse_pooled_flag(Some("on")));

        assert_eq!(parse_max_seqs(None).unwrap(), DEFAULT_POOLED_MAX_SEQS);
        assert_eq!(parse_max_seqs(Some("1")).unwrap(), 1);
        assert_eq!(parse_max_seqs(Some("8")).unwrap(), 8);
        assert_eq!(parse_max_seqs(Some("16")).unwrap(), 16);
        assert!(parse_max_seqs(Some("0")).is_err());
        assert!(parse_max_seqs(Some("17")).is_err());
        assert!(parse_max_seqs(Some("abc")).is_err());
    }
}
