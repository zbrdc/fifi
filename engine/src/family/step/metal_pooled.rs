//! Shared multi-session [`PartHost`] adapter over [`MetalStepRunner`] and [`MetalTokenStepper`].
//!
//! Keeps weights, compute pipelines, scratch allocations, and the single [`MetalContext`] adapter
//! lease shared across sessions. Gives each session its own [`MetalPart`] (`State`, cursor,
//! and streaming restore slot). All execution stays inside `fifi` library code with zero server
//! dependencies. Multi-row batched decode stays off by default behind `FIFI_METAL_BATCHED_WINDOW`.

use std::sync::{Arc, atomic::AtomicBool};

use super::metal_runner::{MetalStepRunner, MetalTokenStepper};
use super::state::State;
use super::state_disk::RowStreamingReassembler;
use crate::EngError;
use crate::family::executor::{
    AsyncDiskPromoteStart, BackgroundPhase, ExecutorOps, GenerationState, PrefillPairOutcome,
    SerialDecode, SessionCapacityBounds,
};
use crate::family::mem::resource_ledger::ResourceLedger;
use crate::family::pooled_sessions::{PartHost, PooledSession, PooledSessions};
use crate::family::sampler::Sampler;
use crate::family::scoring::{CompactRow, ScoreOutput, ScoreRequest};
use crate::family::session::{DecodeSession, Kept, SaveKind, StoreLimits, TokenStepper};
use crate::family::step::metal_serve::parse_opt_in_flag;
use crate::kernels::metal::DeviceBuffer as MetalBuffer;
use crate::sched::job::{DormantReport, PrefixReport};
use crate::tokenizer::DecodeBatch;

type Result<T, E = EngError> = std::result::Result<T, E>;

/// Environment switch opting into multi-session [`PooledSessions`] on shared Metal runners.
pub(crate) const METAL_POOLED_SESSIONS_ENV: &str = "FIFI_METAL_POOLED_SESSIONS";

/// Parses `FIFI_METAL_POOLED_SESSIONS` (`0`/unset/empty => false, `1` => true).
pub(crate) fn parse_metal_pooled_sessions(raw: Option<&str>) -> Result<bool, EngError> {
    parse_opt_in_flag(METAL_POOLED_SESSIONS_ENV, raw)
}

/// Returns the pooled session cap for `opt_in` and `requested_max_seqs`.
pub(crate) fn resolve_metal_pooled_max_seqs(
    opt_in: bool,
    requested_max_seqs: usize,
) -> Option<usize> {
    opt_in.then(|| requested_max_seqs.max(2))
}

/// One sequence's carried device state on a shared [`MetalStepRunner`].
pub(crate) struct MetalPart {
    state: State<MetalBuffer>,
    fed: usize,
    failed: bool,
    generation: u64,
    streaming_restore: Option<RowStreamingReassembler>,
}

/// Shared [`PartHost`] over [`SerialDecode<MetalTokenStepper>`] using one [`MetalContext`] lease.
pub(crate) struct MetalPartHost {
    serial: SerialDecode<MetalTokenStepper>,
    ceiling_cells: usize,
    eos: Arc<[u32]>,
    sampler_vocab: usize,
    ledger: Arc<ResourceLedger>,
    batched_window: bool,
}

impl MetalPartHost {
    /// Wraps a warmed `serial` executor and its authoritative `ledger` for pooled Metal serving.
    pub(crate) fn new(
        serial: SerialDecode<MetalTokenStepper>,
        eos: Vec<u32>,
        sampler_vocab: usize,
        ceiling_cells: usize,
        ledger: Arc<ResourceLedger>,
    ) -> Self {
        Self {
            serial,
            ceiling_cells,
            eos: Arc::from(eos),
            sampler_vocab,
            ledger,
            batched_window: false,
        }
    }

    /// Opts this pooled host into multi-row batched Metal decode windows.
    pub(crate) fn with_batched_window(mut self, enabled: bool) -> Self {
        self.batched_window = enabled;
        self
    }

    pub(crate) fn runner(&self) -> &MetalStepRunner {
        self.serial.step().runner()
    }
}

/// Opens a standalone pooled Metal executor and its initial session without any server wrapper.
pub(crate) fn open_metal_pooled_sessions(
    mut host: MetalPartHost,
    max_seqs: usize,
    allow_single: bool,
) -> Result<(PooledSessions<MetalPartHost>, PooledSession<MetalPart>), EngError> {
    if !host.batched_window && super::metal_window::metal_batched_window_from_env()? {
        host.batched_window = true;
    }
    PooledSessions::new(host, DecodeSession::default(), max_seqs, allow_single)
}

impl ExecutorOps for MetalPartHost {
    type Session = DecodeSession;

    fn check_prompt(&self, prompt_tokens: usize) -> Result<()> {
        self.serial.check_prompt(prompt_tokens)
    }

    fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
        self.serial.history(st)
    }

    fn state_positions(&self, st: &Self::Session) -> Option<(usize, Option<u32>)> {
        self.serial.state_positions(st)
    }

    fn reset(&mut self, st: &mut Self::Session) -> Result<()> {
        self.serial.reset(st)
    }

    fn reset_for_request(
        &mut self,
        st: &mut Self::Session,
        prompt_tokens: usize,
        completion_limit: Option<u32>,
        has_prefix_boundary: bool,
    ) -> Result<()> {
        self.serial
            .reset_for_request(st, prompt_tokens, completion_limit, has_prefix_boundary)
    }

    fn set_tenant_scope(&mut self, scope: Option<&str>) {
        self.serial.set_tenant_scope(scope);
    }

    fn prefill(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<()> {
        self.serial.prefill(st, toks)
    }

    fn prefill_for_decode(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<()> {
        self.serial.prefill_for_decode(st, toks)
    }

    fn try_prefill_pair(
        &mut self,
        st: &mut Self::Session,
        tokens: &[u32],
        first_piece: usize,
        cancel: &AtomicBool,
    ) -> Result<PrefillPairOutcome> {
        self.serial
            .try_prefill_pair(st, tokens, first_piece, cancel)
    }

    fn decode(
        &mut self,
        st: &mut Self::Session,
        generation: &mut GenerationState,
    ) -> Result<DecodeBatch> {
        self.serial.decode(st, generation)
    }

    fn supports_score(&self) -> bool {
        self.serial.supports_score()
    }

    fn score(
        &mut self,
        st: &mut Self::Session,
        request: &ScoreRequest,
        cancel: &AtomicBool,
    ) -> Result<ScoreOutput> {
        self.serial.score(st, request, cancel)
    }

    fn after_emit(&mut self) -> Result<()> {
        self.serial.after_emit()
    }

    fn boundary(&mut self, st: &mut Self::Session) {
        self.serial.boundary(st);
    }

    fn prefill_piece(&self) -> Option<usize> {
        self.serial.prefill_piece()
    }

    fn request_prefill_piece(&self, st: &Self::Session) -> Option<std::num::NonZeroUsize> {
        self.serial.request_prefill_piece(st)
    }

    fn prefix_limits(&self) -> StoreLimits {
        self.serial.prefix_limits()
    }

    fn prefix_store_active(&self) -> bool {
        self.serial.prefix_store_active()
    }

    fn prefix_block_spacing(&self) -> Option<usize> {
        self.serial.prefix_block_spacing()
    }

    fn save_prefix(&mut self, st: &Self::Session, key: &[u32], kind: SaveKind) -> Result<bool> {
        self.serial.save_prefix(st, key, kind)
    }

    fn restore_prefix(&mut self, st: &mut Self::Session, prompt: &[u32]) -> Result<usize> {
        self.serial.restore_prefix(st, prompt)
    }

    fn restore_prefix_under(
        &mut self,
        st: &mut Self::Session,
        prompt: &[u32],
        tip: usize,
    ) -> Result<usize> {
        self.serial.restore_prefix_under(st, prompt, tip)
    }

    fn prefix_report(&self) -> Option<PrefixReport> {
        self.serial.prefix_report()
    }

    fn dormant_report(&self) -> Option<DormantReport> {
        self.serial.dormant_report()
    }

    fn kv_dtype_label(&self) -> Option<String> {
        self.serial.kv_dtype_label()
    }

    fn kv_transform(&self) -> crate::family::kv_format::KvTransformMeta {
        self.serial.kv_transform()
    }

    fn evict_one_prefix_entry(&mut self, protect: Option<u64>) -> Option<u64> {
        self.serial.evict_one_prefix_entry(protect)
    }

    fn restored_anchor_of(&self, st: &Self::Session) -> Option<u64> {
        self.serial.restored_anchor_of(st)
    }

    fn restore_candidate(&self, prompt: &[u32]) -> Option<u64> {
        self.serial.restore_candidate(prompt)
    }

    fn background_pending(&self) -> bool {
        self.serial.background_pending()
    }

    fn background_step(&mut self) {
        self.serial.background_step();
    }

    fn background_step_phase(&mut self, phase: BackgroundPhase) {
        self.serial.background_step_phase(phase);
    }

    fn background_drain(&mut self) {
        self.serial.background_drain();
    }

    fn has_disk_tier(&self) -> bool {
        self.serial.has_disk_tier()
    }

    fn start_async_disk_promote(
        &mut self,
        prompt: &[u32],
        tip: Option<usize>,
        cancel: Arc<AtomicBool>,
    ) -> AsyncDiskPromoteStart {
        self.serial.start_async_disk_promote(prompt, tip, cancel)
    }

    fn poll_async_disk_promotes(&mut self) -> Vec<(u64, bool)> {
        self.serial.poll_async_disk_promotes()
    }

    fn cancel_async_disk_promote_id(&mut self, id: u64) {
        self.serial.cancel_async_disk_promote_id(id);
    }

    fn cancel_async_disk_promote(&mut self) {
        self.serial.cancel_async_disk_promote();
    }

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        Some(Arc::clone(&self.ledger))
    }

    fn shared_disk_budget(&mut self) -> Option<Arc<crate::family::kv_disk::SharedDiskBudget>> {
        self.serial.shared_disk_budget()
    }

    fn session_capacity_bounds(&self) -> Option<SessionCapacityBounds> {
        self.serial.session_capacity_bounds()
    }
}

impl TokenStepper for MetalPartHost {
    const OPERATION: &'static str = "metal pooled step";

    fn enforces_output_constraints(&self) -> bool {
        self.serial.step().enforces_output_constraints()
    }

    fn feed(&mut self, token: u32) -> Result<(), EngError> {
        self.serial.step_mut().feed(token)
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
        self.serial.step_mut().feed_rows(tokens)
    }

    fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
        self.serial.step_mut().logits(token)
    }

    fn supports_compact_scoring(&self) -> bool {
        self.serial.step().supports_compact_scoring()
    }

    fn compact_batch_size(&self) -> usize {
        self.serial.step().compact_batch_size()
    }

    fn compact_rows_batch(
        &mut self,
        inputs: &[u32],
        selected: &[u32],
        sampler_vocab: usize,
    ) -> Result<Option<Vec<CompactRow>>, EngError> {
        self.serial
            .step_mut()
            .compact_rows_batch(inputs, selected, sampler_vocab)
    }

    fn compact_row(
        &mut self,
        token: u32,
        selected: u32,
        sampler_vocab: usize,
    ) -> Result<Option<CompactRow>, EngError> {
        self.serial
            .step_mut()
            .compact_row(token, selected, sampler_vocab)
    }

    fn next_token(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        sampler_vocab: usize,
    ) -> Result<u32, EngError> {
        self.serial
            .step_mut()
            .next_token(token, sampler, sampler_vocab)
    }

    fn fed(&self) -> usize {
        self.serial.step().fed()
    }

    fn stepper_prefill_piece(&self) -> Option<usize> {
        self.serial.step().stepper_prefill_piece()
    }

    fn reset(&mut self) -> Result<(), EngError> {
        self.serial.step_mut().reset()
    }

    fn kept_bytes(&self) -> Option<u64> {
        self.serial.step().kept_bytes()
    }

    fn keep(&mut self) -> Result<Kept, EngError> {
        self.serial.step_mut().keep()
    }

    fn put_back(&mut self, kept: &Kept) -> Result<(), EngError> {
        self.serial.step_mut().put_back(kept)
    }

    fn kept_generation(&self) -> u64 {
        self.serial.step().kept_generation()
    }

    fn kv_dtype_label(&self) -> Option<String> {
        self.serial.step().kv_dtype_label()
    }
}

impl PartHost for MetalPartHost {
    type Part = MetalPart;
    const LABEL: &'static str = "metal step";

    fn check_sessions(&self) -> Result<(), EngError> {
        if self.runner().is_derived_enabled() {
            return Err(EngError::BadRequest(
                "pooled Metal sessions do not yet support FIFI_KVQ_DERIVED_STATE=1".to_owned(),
            ));
        }
        Ok(())
    }

    fn context_cells(&self) -> usize {
        self.runner().cache_rows()
    }

    fn ceiling_cells(&self) -> usize {
        self.ceiling_cells
    }

    fn new_part(&mut self, cells: usize) -> Result<Self::Part, EngError> {
        let state = self
            .serial
            .step()
            .runner()
            .allocate_state_for_cells(cells)?;
        Ok(MetalPart {
            state,
            fed: 0,
            failed: false,
            generation: 0,
            streaming_restore: None,
        })
    }

    fn swap_part(&mut self, part: &mut Self::Part) {
        if let Err(err) = self.serial.step_mut().swap_part_state(
            &mut part.state,
            &mut part.streaming_restore,
            &mut part.fed,
            &mut part.generation,
            &mut part.failed,
        ) {
            eprintln!("metal pooled: swap_part failed: {}", err.describe());
        }
    }

    fn grow_part(&mut self, part: &mut Self::Part, cells: usize) -> Result<(), EngError> {
        let grown = self.serial.step_mut().runner_mut().grow_state_for_cells(
            &part.state,
            cells,
            part.fed,
        )?;
        part.state = grown;
        Ok(())
    }

    fn part_cells(part: &Self::Part) -> usize {
        part.state.rows()
    }

    fn part_fed(part: &Self::Part) -> usize {
        part.fed
    }

    fn part_bytes_at(&self, cells: usize) -> u64 {
        self.runner().part_bytes_at(cells)
    }

    fn free_device_bytes(&self) -> Option<u64> {
        let ws = self.runner().recommended_max_working_set_size().ok()? as u64;
        Some(ws.saturating_sub(self.runner().live_bytes() as u64))
    }

    fn total_device_bytes(&self) -> Option<u64> {
        self.runner()
            .recommended_max_working_set_size()
            .ok()
            .map(|b| b as u64)
    }

    fn sync_for_reclaim(&mut self) -> Result<(), EngError> {
        self.serial.step().runner().sync_for_reclaim()
    }

    fn eos_ids(&self) -> Arc<[u32]> {
        Arc::clone(&self.eos)
    }

    fn sampler_vocab(&self) -> usize {
        self.sampler_vocab
    }

    fn embedding_rows(&self) -> usize {
        self.runner().vocab()
    }

    fn batched(&self) -> bool {
        self.batched_window && self.runner().supports_batched_window()
    }

    fn draws_on_device(&self) -> bool {
        false
    }

    fn direct_window_rows(&self) -> usize {
        self.runner().direct_window_rows()
    }

    fn step_parts_logits(
        &mut self,
        parts: &mut [&mut Self::Part],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        if parts.len() != tokens.len() {
            return Err(EngError::BadRequest(
                "metal batched window needs one token per part".to_owned(),
            ));
        }
        for (slot, part) in parts.iter().enumerate() {
            if part.failed {
                return Err(EngError::BadRequest(format!(
                    "metal batched window slot {slot} requires reset"
                )));
            }
            if part.streaming_restore.is_some() {
                return Err(EngError::BadRequest(format!(
                    "metal batched window slot {slot} has an active restore"
                )));
            }
            if part.fed >= part.state.rows() {
                return Err(EngError::ContextLimit(format!(
                    "metal batched window slot {slot} position {} reaches {}",
                    part.fed,
                    part.state.rows()
                )));
            }
        }
        let states: Vec<&State<MetalBuffer>> = parts.iter().map(|p| &p.state).collect();
        let positions: Vec<usize> = parts.iter().map(|p| p.fed).collect();
        let result = self
            .serial
            .step_mut()
            .runner_mut()
            .step_window_logits(&states, &positions, tokens);
        match result {
            Ok(rows) => {
                for part in parts.iter_mut() {
                    if part.fed == 0 {
                        part.generation = part.generation.saturating_add(1);
                    }
                    part.fed += 1;
                }
                Ok(rows)
            }
            Err(err) => {
                for part in parts.iter_mut() {
                    part.failed = true;
                }
                Err(err)
            }
        }
    }

    fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
        Some(Arc::clone(&self.ledger))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::cell_pool::INITIAL_CELLS;
    use crate::family::kv_format::KvFormat;
    use crate::family::step::layout::KV_INT8_G32;
    use crate::family::step::metal_runner::tests::write_synthetic_muse_gguf_with_ctx;
    use crate::tokenizer::{IncrementalDecoder, Tokenizer};

    fn test_tokenizer(vocab: usize) -> Tokenizer {
        let entries: Vec<String> = (0..vocab).map(|id| format!("\"t{id}\":{id}")).collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"post_processor":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},"model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{{{}}},"merges":[]}}}}"#,
            entries.join(",")
        );
        Tokenizer::from_bytes(json.as_bytes()).expect("synthetic tokenizer")
    }

    fn argmax(logits: &[f32]) -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| {
                a.partial_cmp(b)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| ib.cmp(ia))
            })
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    }

    fn make_host(path: &std::path::Path, ctx: usize, fmt: KvFormat) -> MetalPartHost {
        let runner = MetalStepRunner::open_gguf_muse_with_kv_format(path, ctx, 16, fmt)
            .expect("open synthetic muse");
        let vocab = runner.vocab();
        let live = runner.live_bytes() as u64;
        let ws = runner.recommended_max_working_set_size().unwrap_or(0) as u64;
        let ledger =
            ResourceLedger::from_current_mac((ws > 0).then_some(ws), live, None, false, 0, 0);
        let serial = SerialDecode::new(MetalTokenStepper::new(runner), vec![], vocab, ctx)
            .with_resource_ledger(Arc::clone(&ledger));
        MetalPartHost::new(serial, vec![], vocab, ctx, ledger)
    }

    #[test]
    fn metal_pooled_sessions_opt_in_parser_defaults_off() {
        assert!(!parse_metal_pooled_sessions(None).expect("none"));
        assert!(!parse_metal_pooled_sessions(Some("")).expect("empty"));
        assert!(!parse_metal_pooled_sessions(Some("0")).expect("zero"));
        assert!(parse_metal_pooled_sessions(Some("1")).expect("one"));
        assert!(parse_metal_pooled_sessions(Some("yes")).is_err());
        assert!(parse_metal_pooled_sessions(Some("2")).is_err());
        assert_eq!(resolve_metal_pooled_max_seqs(false, 1), None);
        assert_eq!(resolve_metal_pooled_max_seqs(false, 4), None);
        assert_eq!(resolve_metal_pooled_max_seqs(true, 1), Some(2));
        assert_eq!(resolve_metal_pooled_max_seqs(true, 4), Some(4));
    }

    #[test]
    fn metal_pooled_sessions_match_single_session_and_grow_across_initial_cells() {
        // Two live sessions need ceiling >= 2 * INITIAL_CELLS.
        let ctx = 2 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("muse-pooled.gguf");
        write_synthetic_muse_gguf_with_ctx(&model, ctx as u32);

        let prompt_a: Vec<u32> = (0..18).map(|i| ((i * 5 + 1) % 30) as u32).collect();
        let prompt_b: Vec<u32> = (0..14).map(|i| ((i * 7 + 3) % 30) as u32).collect();
        let tok = test_tokenizer(32);

        for fmt in [KvFormat::F16, KV_INT8_G32] {
            // 1. Reference single-session decode for A and B.
            let mut ref_a = make_host(&model, ctx, fmt);
            ref_a
                .feed_rows(&prompt_a[..prompt_a.len() - 1])
                .expect("feed ref a");
            let ref_logits_a = ref_a
                .logits(*prompt_a.last().unwrap())
                .expect("logits ref a");
            let ref_tok_a = argmax(&ref_logits_a);
            drop(ref_a);

            let mut ref_b = make_host(&model, ctx, fmt);
            ref_b
                .feed_rows(&prompt_b[..prompt_b.len() - 1])
                .expect("feed ref b");
            let ref_logits_b = ref_b
                .logits(*prompt_b.last().unwrap())
                .expect("logits ref b");
            let ref_tok_b = argmax(&ref_logits_b);
            drop(ref_b);

            // 2. Interleaved two-session PooledSessions on a single MetalContext lease.
            let host = make_host(&model, ctx, fmt);
            assert!(
                !host.batched(),
                "Metal pooled host stays honestly unbatched"
            );
            let (mut pooled, mut sess_a) =
                open_metal_pooled_sessions(host, 2, false).expect("open pooled");
            let mut sess_b = pooled.new_session().expect("sess b");

            pooled.reset(&mut sess_a).expect("reset a");
            pooled.reset(&mut sess_b).expect("reset b");
            pooled.prefill(&mut sess_a, &prompt_a).expect("pf a");
            pooled.prefill(&mut sess_b, &prompt_b).expect("pf b");

            let mut gen_a =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(1);
            let mut gen_b =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(1);
            let _ = pooled.decode(&mut sess_a, &mut gen_a).expect("dec a");
            let _ = pooled.decode(&mut sess_b, &mut gen_b).expect("dec b");
            assert_eq!(
                pooled.history(&sess_a).last().copied(),
                Some(ref_tok_a),
                "session A mismatch on {fmt:?}"
            );
            assert_eq!(
                pooled.history(&sess_b).last().copied(),
                Some(ref_tok_b),
                "session B mismatch on {fmt:?}"
            );

            // 3. Direct grow_part across INITIAL_CELLS boundary preserves exact logits.
            let mut part_host = make_host(&model, ctx, fmt);
            let mut part = part_host.new_part(INITIAL_CELLS).expect("new part");
            part_host.swap_part(&mut part);
            part_host
                .feed_rows(&prompt_a[..prompt_a.len() - 1])
                .expect("feed part");
            part_host.swap_part(&mut part);
            assert_eq!(MetalPartHost::part_cells(&part), INITIAL_CELLS);
            part_host.grow_part(&mut part, ctx).expect("grow part");
            assert_eq!(MetalPartHost::part_cells(&part), ctx);
            assert_eq!(MetalPartHost::part_fed(&part), prompt_a.len() - 1);
            part_host.swap_part(&mut part);
            let grown_logits = part_host
                .logits(*prompt_a.last().unwrap())
                .expect("grown logits");
            let max_abs = ref_logits_a
                .iter()
                .zip(&grown_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(max_abs, 0.0, "grow_part altered logits on {fmt:?}");
            part_host.sync_for_reclaim().expect("sync reclaim");
            drop(part);
            drop(part_host);
        }
    }

    #[test]
    fn metal_batched_window_opt_in_parser_defaults_off() {
        use super::super::metal_window::{direct_window_rows, parse_metal_batched_window};
        assert!(!parse_metal_batched_window(None).expect("none"));
        assert!(!parse_metal_batched_window(Some("")).expect("empty"));
        assert!(!parse_metal_batched_window(Some("0")).expect("zero"));
        assert!(parse_metal_batched_window(Some("1")).expect("one"));
        assert!(parse_metal_batched_window(Some("yes")).is_err());
        assert!(parse_metal_batched_window(Some("2")).is_err());
        assert_eq!(
            direct_window_rows(16),
            crate::family::step::EXACT_BATCH_ROWS
        );
        assert_eq!(direct_window_rows(4), 4);
    }

    #[test]
    fn metal_batched_window_matches_single_session_f16_and_int8() {
        let ctx = 3 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("muse-window.gguf");
        write_synthetic_muse_gguf_with_ctx(&model, ctx as u32);
        let tok = test_tokenizer(32);
        let prompts: [Vec<u32>; 3] = [
            (0..18).map(|i| ((i * 5 + 1) % 30) as u32).collect(),
            (0..14).map(|i| ((i * 7 + 3) % 30) as u32).collect(),
            (0..10).map(|i| ((i * 3 + 2) % 30) as u32).collect(),
        ];

        for fmt in [KvFormat::F16, KV_INT8_G32] {
            // 1. Solo greedy reference sequence (3 steps per prompt).
            let mut solo_toks = Vec::with_capacity(3);
            let mut solo_first_logits = Vec::with_capacity(3);
            for prompt in &prompts {
                let mut r = make_host(&model, ctx, fmt);
                assert!(!r.batched(), "default MetalPartHost stays unbatched");
                r.feed_rows(&prompt[..prompt.len() - 1]).expect("solo feed");
                let mut next = *prompt.last().unwrap();
                let mut emitted = Vec::with_capacity(3);
                for step_i in 0..3 {
                    let logits = r.logits(next).expect("solo logits");
                    if step_i == 0 {
                        solo_first_logits.push(logits.clone());
                    }
                    next = argmax(&logits);
                    emitted.push(next);
                }
                solo_toks.push(emitted);
                drop(r);
            }

            // 2. Direct step_parts_logits check across 2 sessions at distinct positions.
            let mut host = make_host(&model, ctx, fmt).with_batched_window(true);
            assert!(host.batched(), "opted-in MetalPartHost must report batched");
            assert!(!host.draws_on_device(), "M1 returns unified-RAM logits");
            let mut p0 = host.new_part(INITIAL_CELLS).expect("p0");
            let mut p1 = host.new_part(INITIAL_CELLS).expect("p1");
            for (p, prompt) in [(&mut p0, &prompts[0]), (&mut p1, &prompts[1])] {
                host.swap_part(p);
                host.feed_rows(&prompt[..prompt.len() - 1])
                    .expect("batched prefill");
                host.swap_part(p);
            }
            let got = host
                .step_parts_logits(
                    &mut [&mut p0, &mut p1],
                    &[*prompts[0].last().unwrap(), *prompts[1].last().unwrap()],
                )
                .expect("step_parts_logits");
            assert_eq!(got.len(), 2);
            for (row_idx, (g, w)) in got.iter().zip(&solo_first_logits[..2]).enumerate() {
                let max_abs = g
                    .iter()
                    .zip(w)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!("metal_batched_window fmt={fmt:?} row={row_idx} max_abs={max_abs:.4e}");
                assert!(
                    max_abs <= 1e-2,
                    "fmt={fmt:?} row={row_idx} diverged from solo logits: max_abs={max_abs:.4e}"
                );
                assert_eq!(
                    argmax(g),
                    solo_toks[row_idx][0],
                    "fmt={fmt:?} row={row_idx}"
                );
            }
            assert_eq!(p0.fed, prompts[0].len());
            assert_eq!(p1.fed, prompts[1].len());
            host.sync_for_reclaim().expect("sync reclaim");
            drop((p0, p1, host));

            // 3. End-to-end 3-session PooledSessions::decode_window over 3 consecutive steps.
            let win_host = make_host(&model, ctx, fmt).with_batched_window(true);
            let (mut pooled, mut s0) =
                open_metal_pooled_sessions(win_host, 3, false).expect("open pooled 3");
            let mut s1 = pooled.new_session().expect("s1");
            let mut s2 = pooled.new_session().expect("s2");
            let mut sessions = [&mut s0, &mut s1, &mut s2];
            for (s, prompt) in sessions.iter_mut().zip(&prompts) {
                pooled.reset(s).expect("reset");
                pooled.prefill(s, prompt).expect("prefill");
            }
            let mut g0 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let mut g1 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let mut g2 =
                GenerationState::non_sampling(IncrementalDecoder::new(&tok)).with_max_tokens(3);
            let expected_steps: Vec<[u32; 3]> = (0..3)
                .map(|s| [solo_toks[0][s], solo_toks[1][s], solo_toks[2][s]])
                .collect();
            for (step_i, expected_row) in expected_steps.iter().enumerate() {
                let mut gens = [&mut g0, &mut g1, &mut g2];
                let out = pooled
                    .decode_window(&mut sessions, &mut gens)
                    .expect("decode_window");
                assert_eq!(out.len(), 3);
                for (row_idx, (row, &expected_tok)) in out.into_iter().zip(expected_row).enumerate()
                {
                    let batch = row.expect("window row ok");
                    assert_eq!(
                        batch.tokens,
                        vec![expected_tok],
                        "fmt={fmt:?} step={step_i} row={row_idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn metal_batched_window_refuses_invalid_inputs_without_advancing_fed() {
        let ctx = 2 * INITIAL_CELLS;
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("muse-window-neg.gguf");
        write_synthetic_muse_gguf_with_ctx(&model, ctx as u32);
        let mut host = make_host(&model, ctx, KvFormat::F16).with_batched_window(true);
        let mut p0 = host.new_part(INITIAL_CELLS).expect("p0");
        let mut p1 = host.new_part(INITIAL_CELLS).expect("p1");

        // Mismatched token count leaves fed untouched.
        assert!(
            host.step_parts_logits(&mut [&mut p0, &mut p1], &[1])
                .is_err()
        );
        assert_eq!((p0.fed, p1.fed), (0, 0));

        // Single-part window fails closed.
        assert!(host.step_parts_logits(&mut [&mut p0], &[1]).is_err());
        assert_eq!(p0.fed, 0);

        // Out-of-range token fails closed before GPU dispatch.
        let bad_tok = host.runner().vocab() as u32;
        assert!(
            host.step_parts_logits(&mut [&mut p0, &mut p1], &[1, bad_tok])
                .is_err()
        );
        assert_eq!((p0.fed, p1.fed), (0, 0));

        // Failed part fails closed without advancing either slot.
        p1.failed = true;
        assert!(
            host.step_parts_logits(&mut [&mut p0, &mut p1], &[1, 2])
                .is_err()
        );
        assert_eq!((p0.fed, p1.fed), (0, 0));
        p1.failed = false;

        // Position at state.rows() fails closed before GPU dispatch.
        p1.fed = p1.state.rows();
        assert!(
            host.step_parts_logits(&mut [&mut p0, &mut p1], &[1, 2])
                .is_err()
        );
        assert_eq!(p0.fed, 0);
        assert_eq!(p1.fed, p1.state.rows());

        host.sync_for_reclaim().expect("sync reclaim");
        drop((p0, p1, host));
    }
}
