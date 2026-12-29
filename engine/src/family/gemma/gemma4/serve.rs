//! The serving wrap of the resident Bolt executor.
//!
//! One session serves a request at a time. `max_seqs` above one (the default plans it from free
//! memory) serves several sessions in one decode window. The token side is the shared
//! `DecodeSession` (`family::session`): it owns the committed tokens, the pending token and the
//! finish rules (cancel, length, end of sequence, context limit). The model side is a
//! `TokenStepper` that feeds prompt rows cache-only and reads the capped logits of a decode step.
//! Host sampling draws from that row. Prompt rows run the cache-writing layer prefix only (the
//! shared layers after the prefix write no cache cells and feed nothing but the final norm).
//! The pending token's decode runs the head.

use std::path::Path;

use crate::{EngError, capability::probe::CompiledBackends};

/// Build eligibility only. A CUDA build still has to pass the Bolt checkpoint check at load.
pub(crate) fn check_backend(model: &Path, backends: &CompiledBackends) -> Result<(), EngError> {
    if backends.cuda {
        Ok(())
    } else {
        Err(cuda_required(model))
    }
}

pub(crate) fn cuda_required(model: &Path) -> EngError {
    EngError::BadRequest(format!(
        "gemma4 serves only the Nemotron Bolt E4B on the native-cuda build; \
         this build has no CUDA engine (model directory {})",
        model.display()
    ))
}

/// Whether the weights file a model path names has the geometry the Bolt engine runs. The file's
/// own header says so: no `config.json` or tokenizer file has to sit beside it. Serving
/// and diagnostics share this gate. It is not a memory check.
pub(crate) fn check_checkpoint(model_path: &Path) -> Result<(), EngError> {
    bolt_geometry(model_path).map_err(|cause| {
        EngError::BadRequest(format!(
            "gemma4 serves only the Bolt geometry on the native-cuda build; \
             {} is not a file of it: {}",
            model_path.display(),
            cause.describe()
        ))
    })
}

/// The weights files of a model path that the load's own opener (`open_bolt_weights`, called by
/// `load_choosing`) accepts, largest first: the only files the load may choose among. For a model
/// path without an accepted file, the error is the largest file's.
pub(crate) fn bolt_files(
    model_path: &Path,
) -> Result<Vec<crate::family::gguf_select::GgufFile>, EngError> {
    let (_, files) = crate::family::gguf_select::candidates(model_path)?;
    let mut first_error = None;
    let mut valid = Vec::with_capacity(files.len());
    for file in files {
        match super::open_bolt_weights(&file.path) {
            Ok(_) => valid.push(file),
            Err(error) => {
                first_error.get_or_insert(error);
            }
        }
    }
    match (valid.is_empty(), first_error) {
        (true, Some(error)) => Err(error),
        _ => Ok(valid),
    }
}

/// The header and tensor inventory check of every file the load may choose.
pub(crate) fn bolt_geometry(model_path: &Path) -> Result<(), EngError> {
    bolt_files(model_path).map(|_| ())
}

#[cfg(any(test, feature = "native-cuda"))]
/// Names the layout of a Bolt snapshot's bytes: bump it when `BoltSnapshot` stores them differently.
/// Version 2 keeps only the last window of each sliding layer, in position order; an entry of
/// version 1 holds every position of every layer and must never be read as one.
pub(super) const BOLT_LAYOUT_TAG: &str = "bolt-kv8-snapshot-v2";

#[cfg(any(test, feature = "native-cuda"))]
/// What a Bolt single-card CUDA load fixes about the entries it writes.
pub(super) const BOLT_CONTRACT: crate::family::kv_disk::FamilyContract =
    crate::family::kv_disk::FamilyContract {
        adapter: "gemma4.bolt",
        backend: "cuda.single-card",
        snapshot_schema: "gemma4.bolt.kv8-cells.v2",
        payload_abi: "kv8-planes-by-physical-layer.v1",
        position_policy: "absolute-rope-from-zero",
        render_mode: "chat",
    };

#[cfg(feature = "native-cuda")]
fn bad(message: &str) -> EngError {
    EngError::BadRequest(format!("gemma4 serve: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::gguf_select::candidates;

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("gemma4-serve-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }

    #[test]
    fn a_model_path_with_no_gguf_refuses_and_several_are_ranked() {
        let dir = scratch("none");
        assert!(candidates(&dir).is_err());
        std::fs::write(dir.join("bolt.gguf"), b"xx").expect("write");
        assert_eq!(candidates(&dir).expect("one").1.len(), 1);
        std::fs::write(dir.join("other.gguf"), b"xxxx").expect("write");
        let (_, files) = candidates(&dir).expect("two");
        assert_eq!(files[0].path, dir.join("other.gguf"));
        assert_eq!(files[1].path, dir.join("bolt.gguf"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bolt_numerical_terms_bind_weights_layout_splits_and_switches() {
        use crate::family::execution_identity::{
            EngineNumericalIdentity, SplitKvLoadSpec, split_kv_load_terms,
        };
        let kv_fmt = crate::family::kv_format::KvFormat::INT8_G32.canonical_name();
        let digest = |w: &str, layers: &[usize], splits, flags: &[(&str, bool)]| {
            let spec = SplitKvLoadSpec {
                digest_tag: "bolt-kv-v1",
                path_prefix: "bolt-kv8",
                layout_tag: BOLT_LAYOUT_TAG,
                contract: &BOLT_CONTRACT,
                layer_bytes: layers,
                kv_format: &kv_fmt,
                kv_transform: "none",
                attention_splits: splits,
                attn_split_max: 32,
            };
            let terms = split_kv_load_terms(w.into(), &spec, flags).expect("non-empty weights");
            assert!(terms.recurrence.is_none());
            EngineNumericalIdentity::new(terms).digest
        };
        let base_flags = [
            ("wide_prefill", true),
            ("dense_chunk_gemm", true),
            ("fp_tc", false),
            ("fp_wmma", false),
            ("sub256_prefill", true),
        ];
        assert!(
            split_kv_load_terms(
                String::new(),
                &SplitKvLoadSpec {
                    digest_tag: "bolt-kv-v1",
                    path_prefix: "bolt-kv8",
                    layout_tag: BOLT_LAYOUT_TAG,
                    contract: &BOLT_CONTRACT,
                    layer_bytes: &[8, 16],
                    kv_format: &kv_fmt,
                    kv_transform: "none",
                    attention_splits: Some(32),
                    attn_split_max: 32,
                },
                &base_flags,
            )
            .is_none()
        );
        let base = digest("w1", &[8, 16], Some(32), &base_flags);
        assert_eq!(base, digest("w1", &[8, 16], Some(32), &base_flags));
        assert_ne!(base, digest("w2", &[8, 16], Some(32), &base_flags));
        assert_ne!(base, digest("w1", &[8, 24], Some(32), &base_flags));
        assert_ne!(base, digest("w1", &[8, 16], None, &base_flags));
        assert_ne!(base, digest("w1", &[8, 16], Some(8), &base_flags));
        for idx in 0..base_flags.len() {
            let mut changed = base_flags;
            changed[idx].1 = !changed[idx].1;
            assert_ne!(base, digest("w1", &[8, 16], Some(32), &changed));
        }
    }
}

#[cfg(feature = "native-cuda")]
mod device {
    use std::{path::Path, sync::Arc};

    use super::super::config::MaxSeqs;
    use super::super::kv_tier::{self, BoltFamily, TIER_LABEL};
    use super::super::resident::bolt::{self, Bolt, BoltSeq, BoltSnapshot, VOCAB};
    use crate::family::mem::{hybrid_kv, resource_ledger::ResourceLedger};
    use crate::family::spec::NEMOTRON_BOLT_E4B;
    use crate::{
        EngError,
        family::{
            cell_pool::{
                CellRequest, CellRoom, INITIAL_CELLS, admission_room, even_share,
                session_cells_or_queue,
            },
            engine_announce::spawn_planned_engine,
            executor::{ExecutorOps, GenerationState, SessionCapacityBounds, StartedEngine},
            host_store::{HostStorePlan, largest_entry_bytes},
            kv_disk::{
                self as kv_cache, AsyncDiskOwner, DiskOwner, DiskParts, HostStoreDisk,
                KvCacheSettings, PumpPhase, SharedDiskBudget,
            },
            seq_plan::{SeqInputs, plan_seqs},
            session::{
                DecodeSession, Limits, PrefixIdentity, PrefixStore, SaveKind, ShadowLcp,
                StoreLimits, TokenStepper,
            },
            window::{self, WindowRows},
        },
        sched::{
            job::{PrefixHit, PrefixReport, PrefixTier},
            worker::ReadyNote,
        },
        tokenizer::DecodeBatch,
    };

    /// The token side is the shared `DecodeSession`. `pos` is the model cache position (the number
    /// of tokens fed). `seq` holds the KV planes and position words of this session. The finish
    /// rules live in `family::session`, not here.
    pub(crate) struct BoltSession {
        core: DecodeSession,
        pos: usize,
        seq: BoltSeq,
    }

    pub(crate) struct BoltServe {
        model: Bolt,
        eos: Vec<u32>,
        /// Prefix store with no roots and one entry for each session the host funds. An entry is
        /// a copy of the saving session's cache below its position, held in host memory. The copy
        /// contains every position of the full-attention layers and the last window of the
        /// sliding layers. A restore writes the entry into any session, so reuse works whatever
        /// the number of sessions and whichever pooled session serves the next request.
        /// The entries live in host memory, not a device slab, because the device memory
        /// belongs to the sessions' planes. The reason is also the trade-off. An entry is at most
        /// one session's kept cache (283 MiB at 32,768 positions: 8,704 bytes a position
        /// and the 10.6 MiB window). An entry costs a transfer over the bus (about 46 MB for a
        /// 4,000-token prefix), where recomputing the prefix costs its whole prefill.
        prefix: PrefixStore<BoltSnapshot, PrefixIdentity>,
        /// The load-time identity half of the prefix path: constant for one loaded Bolt, so live
        /// behaviour is unchanged. A persisted or cross-step store refuses entries another load
        /// wrote. Empty for now: the Bolt loader reads the GGUF header digest at open but does not
        /// retain it. Threading the digest means widening `bolt::load`'s return. This seam takes
        /// the digest after that return widens.
        identity: PrefixIdentity,
        /// The least free VRAM seen while serving. The marks take a throttled reading at the
        /// first prefill and decode, at the largest prefill piece, and with more sessions live.
        marks: crate::family::mem::fill::FreeMarks,
        /// The sessions the engine serves at once. The worker reads it after start.
        max_seqs: usize,
        /// The even share of the pool among the sessions, for the start line: a session holds the
        /// cells of its tokens and grows from there.
        share: usize,
        /// The prompt rows the worker feeds per tick while sessions share the model.
        prompt_rows: usize,
        /// The kind of the entry the last restore used, the prompt tokens it shared beyond the
        /// restored prefix and the shadow lookup, for `prefix_report`.
        prefix_hit: PrefixHit,
        prefix_uncached: u32,
        prefix_shadow: Option<ShadowLcp>,
        /// The on-disk tier behind the host store, for a host store that has one.
        disk: Option<HostStoreDisk>,
        /// The tier facts of the last restore, for `prefix_report`.
        prefix_tier: PrefixTier,
    }

    /// The store's one-tip shape (no roots, no periodic points), for the tests that drive the
    /// executor with a fixed store.
    #[cfg(test)]
    const ONE_TIP: StoreLimits = StoreLimits {
        roots: 0,
        entries: 1,
    };

    /// The model side of one session: feeds prompt rows cache-only and reads
    /// the capped logits of a decode step. The session never holds it.
    pub(crate) struct Step<'a> {
        model: &'a mut Bolt,
        seq: &'a BoltSeq,
        pos: &'a mut usize,
    }

    impl TokenStepper for Step<'_> {
        const OPERATION: &'static str = "gemma4_bolt";

        fn feed(&mut self, token: u32) -> Result<(), EngError> {
            self.model
                .prefill_batch(self.seq, &[token], *self.pos, false)?;
            *self.pos += 1;
            Ok(())
        }

        fn feed_rows(&mut self, tokens: &[u32]) -> Result<(), EngError> {
            for chunk in tokens.chunks(self.model.rows) {
                self.model
                    .prefill_batch(self.seq, chunk, *self.pos, false)?;
                *self.pos += chunk.len();
            }
            Ok(())
        }

        fn logits(&mut self, token: u32) -> Result<Vec<f32>, EngError> {
            self.model.decode(self.seq, token, *self.pos)?;
            *self.pos += 1;
            self.model.capped_logits()
        }

        /// The next token is drawn on the device from the capped logits: one word leaves the card.
        fn next_token(
            &mut self,
            token: u32,
            sampler: &mut crate::family::sampler::Sampler,
            sampler_vocab: usize,
        ) -> Result<u32, EngError> {
            if sampler_vocab != VOCAB {
                return Err(EngError::Backend {
                    operation: Self::OPERATION,
                    message: "the sampler vocabulary is not the head width".to_owned(),
                });
            }
            let m = &mut *self.model;
            if let Some(d) =
                crate::family::decode_step::draw::try_draw_masked(sampler, VOCAB, |k, s| {
                    m.decode(self.seq, token, *self.pos)?;
                    *self.pos += 1;
                    m.draw
                        .draw_masked(&m.ctx, &m.stream, &m.logits_capped.buf, k, s, VOCAB)
                })?
            {
                return Ok(d);
            }
            if sampler.blocks_unmasked_device_draw() {
                let logits = self.logits(token)?;
                return crate::family::decode_step::draw::host_draw(
                    Self::OPERATION,
                    &logits,
                    sampler,
                    sampler_vocab,
                );
            }
            let drawn = self
                .model
                .decode_draw(self.seq, token, *self.pos, sampler)?;
            *self.pos += 1;
            sampler.accept_device_draw(drawn)?;
            Ok(drawn)
        }

        #[rustfmt::skip]        fn supports_compact_scoring(&self) -> bool { true }
        #[rustfmt::skip]        fn compact_batch_size(&self) -> usize { self.model.rows.max(1) }
        #[rustfmt::skip]        fn compact_row(&mut self, token: u32, selected: u32, sampler_vocab: usize) -> Result<Option<crate::family::scoring::CompactRow>, EngError> { if sampler_vocab != VOCAB { return Err(EngError::BadRequest("score: sampler vocabulary is not the head width".into())); } self.model.decode(self.seq, token, *self.pos)?; *self.pos += 1; crate::family::step::stepper::compact_row_from_device(&self.model.ctx, &self.model.stream, &self.model.logits_capped.buf, VOCAB, sampler_vocab, selected).map(Some) }
        #[rustfmt::skip]        fn compact_rows_batch(&mut self, inputs: &[u32], selected: &[u32], sampler_vocab: usize) -> Result<Option<Vec<crate::family::scoring::CompactRow>>, EngError> { if sampler_vocab != VOCAB { return Err(EngError::BadRequest("score: sampler vocabulary is not the head width".into())); } crate::family::step::stepper::check_compact_batch_bounds("bolt", *self.pos, self.seq.cells(), VOCAB, inputs)?; let piece = self.model.rows; crate::family::step::stepper::score_compact_chunks(self, inputs, selected, sampler_vocab, piece, |this, t, s| this.compact_row(t, s, sampler_vocab)?.ok_or_else(|| EngError::BadRequest("score: bolt single row unavailable".into())), |this, ic, sc| { this.model.prefill_batch(this.seq, ic, *this.pos, true)?; *this.pos += ic.len(); let (slot, win, fixup) = this.model.score_scratch(); let mut cands = vec![&this.model.scratch.ple_all.buf, &this.model.scratch.gate.buf]; if let Some(w) = win { cands.push(w); } crate::family::step::stepper::score_native_head_from_candidates(&this.model.ctx, &this.model.stream, this.model.scratch.h[slot].buf.range(0, ic.len() * bolt::HIDDEN * 4)?, (bolt::HIDDEN, this.model.eps), (&this.model.out_norm.buf, &this.model.embed), &cands, fixup, Some(bolt::SOFT_CAP), (sc, sampler_vocab), (&this.model.scratch.nrm.buf, &this.model.scratch.q8_hidden, &this.model.logits_capped.buf)) }) }

        #[rustfmt::skip]        fn fed(&self) -> usize { *self.pos }

        fn reset(&mut self) -> Result<(), EngError> {
            // A replay from position 0 overwrites every cache cell it uses.
            *self.pos = 0;
            Ok(())
        }
    }

    impl ExecutorOps for BoltServe {
        type Session = BoltSession;

        fn max_seqs(&self) -> usize {
            self.max_seqs
        }

        /// Bolt's batching is measured: idle prompts take whole pieces, and a pooled session that
        /// idles for the default interval is released.
        fn batch_policy(&self) -> crate::family::executor::BatchPolicy {
            hybrid_kv::window_batch_policy()
        }

        /// Whether the device has room for one more session's planes and the headroom. A probe
        /// that cannot read the device says yes, and the allocation decides.
        fn can_admit_session(&self) -> bool {
            if !self.model.gpu_cow_enabled() && self.model.pool().free() < INITIAL_CELLS {
                return false;
            }
            let Some(cost) = hybrid_kv::spec_hybrid_seq_cost(&NEMOTRON_BOLT_E4B, self.model.rows)
            else {
                return true;
            };
            let var_bytes = if self.model.gpu_cow_enabled() {
                0
            } else {
                cost.per_position.saturating_mul(INITIAL_CELLS as u64)
            };
            let per_session = var_bytes
                .saturating_add(cost.fixed)
                .saturating_add(crate::family::mem::DEVICE.bolt_headroom);
            self.model
                .ctx
                .memory_info()
                .map_or(true, |info| info.free as u64 >= per_session)
        }

        /// The entries live in host memory and the sessions on the device: dropping an entry does
        /// not make room for a session.
        fn eviction_frees_session_memory(&self) -> bool {
            false
        }

        fn prompt_rows_per_tick(&self) -> Option<usize> {
            (self.max_seqs > 1).then_some(self.prompt_rows)
        }

        fn new_session(&mut self) -> Result<Self::Session, EngError> {
            self.model.reclaim_stale_graph();
            let session = BoltSession {
                core: DecodeSession::default(),
                pos: 0,
                seq: self.model.new_seq_cells(INITIAL_CELLS)?,
            };
            let (live, model) = (self.model.live_sessions(), &self.model);
            if let Some(line) = self
                .marks
                .sample_sessions(live, std::time::Instant::now(), || model.free_vram())
            {
                eprintln!("bolt cuda: {line}");
            }
            Ok(session)
        }

        /// Sizes the session's cells to the request, leased from the pool. A request that names its
        /// generation limit holds the prompt and the limit. A request that names none holds the
        /// even share. A prompt above the share holds what it needs while the pool can fund it.
        /// A pool that cannot fund the prompt yet refuses with a memory-plan error and the worker
        /// queues the request until a session lets go. The planes are released before the new ones
        /// are allocated and their contents are not kept: this runs before any prefix restore.
        fn reset_for_request(
            &mut self,
            st: &mut Self::Session,
            prompt_tokens: usize,
            completion_limit: Option<u32>,
            _has_prefix_boundary: bool,
        ) -> Result<(), EngError> {
            // Release any prior request's CoW block pins & credits first so `reachable()` reflects
            // the pool capacity available to this incoming request, then reserve via `resize_seq`.
            self.reset(st)?;
            let room = CellRoom {
                reachable: st.seq.reachable(),
                ceiling: self.model.cells(),
                // A session holds the cells of its tokens and grows as it decodes.
                share: INITIAL_CELLS,
            };
            let request = CellRequest {
                prompt: prompt_tokens,
                completion: Some(admission_room(completion_limit)),
            };
            let cells = session_cells_or_queue(request, room)?;
            self.model.resize_seq(&mut st.seq, cells)
        }

        fn decode_window(
            &mut self,
            sessions: &mut [&mut Self::Session],
            generations: &mut [&mut GenerationState],
        ) -> Result<Vec<Result<crate::tokenizer::DecodeBatch, EngError>>, EngError> {
            window::decode_window(self, sessions, generations)
        }

        fn history<'s>(&self, st: &'s Self::Session) -> &'s [u32] {
            st.core.history()
        }

        fn prefill_piece(&self) -> Option<usize> {
            Some(self.model.rows)
        }

        fn score_prefix_fed_align(&self) -> Option<usize> {
            Some(if self.model.gpu_cow_enabled() {
                crate::family::executor::lcm_usize(self.model.rows, bolt::COW_BLOCK_TOKENS)
            } else {
                self.model.rows
            })
        }

        fn reset(&mut self, st: &mut Self::Session) -> Result<(), EngError> {
            self.model.reclaim_stale_graph();
            // The restore facts of the report do not survive a job.
            self.prefix_hit = PrefixHit::Miss;
            self.prefix_uncached = 0;
            self.prefix_shadow = None;
            self.prefix_tier = PrefixTier::default();
            self.model.reset_seq_cow(&st.seq)?;
            st.core.reset(&mut Step {
                model: &mut self.model,
                seq: &st.seq,
                pos: &mut st.pos,
            })
        }

        fn check_prompt(&self, prompt_tokens: usize) -> Result<(), EngError> {
            // The most one session holds: a prompt below it queues until the pool funds it.
            crate::family::session::check_prompt(prompt_tokens, self.model.cells())
        }

        /// The limits of the store itself, so the worker's save-point
        /// planning sees what the store really keeps.
        fn prefix_limits(&self) -> StoreLimits {
            self.prefix.limits()
        }

        fn set_tenant_scope(&mut self, scope: Option<&str>) {
            crate::family::step::state_disk::bind_step_tenant_scope(
                &mut self.prefix,
                self.disk.as_mut(),
                None,
                scope,
            );
            self.model.set_tenant_scope(scope);
        }

        fn prefill(&mut self, st: &mut Self::Session, toks: &[u32]) -> Result<(), EngError> {
            // The prompt must stay below the cells the session holds: one more than its tokens.
            self.model.make_room(
                &mut st.seq,
                st.pos,
                st.core.history().len() + toks.len() + 1,
            )?;
            let cells = st.seq.cells();
            let out = st.core.prefill(
                &mut Step {
                    model: &mut self.model,
                    seq: &st.seq,
                    pos: &mut st.pos,
                },
                toks,
                cells,
            );
            let model = &self.model;
            if let Some(line) =
                self.marks
                    .sample_prefill(toks.len(), std::time::Instant::now(), || model.free_vram())
            {
                eprintln!("bolt cuda: {line}");
            }
            out
        }

        fn decode(
            &mut self,
            st: &mut Self::Session,
            generation: &mut GenerationState,
        ) -> Result<DecodeBatch, EngError> {
            let need = generation.decode_room_needed(st.core.history().len());
            self.model.make_room(&mut st.seq, st.pos, need)?;
            let limits = Limits {
                eos: &self.eos,
                sampler_vocab: VOCAB,
                context_limit: self.model.cells(),
            };
            let batch = st.core.decode(
                &mut Step {
                    model: &mut self.model,
                    seq: &st.seq,
                    pos: &mut st.pos,
                },
                generation,
                &limits,
            );
            let model = &self.model;
            if let Some(line) =
                self.marks
                    .sample("a decode batch", std::time::Instant::now(), || {
                        model.free_vram()
                    })
            {
                eprintln!("bolt cuda: {line}");
            }
            batch
        }

        fn boundary(&mut self, _st: &mut Self::Session) {}

        /// Saves a copy of the session's cache cells below its position as an entry of the store.
        /// The session rules (the pending token, the strict key match) are `DecodeSession`'s.
        /// The model state at the save point is the cells `0..pos`. A host that cannot hold the
        /// copy refuses with a memory-plan error, which the store treats as a denied save.
        fn save_prefix(
            &mut self,
            st: &Self::Session,
            key: &[u32],
            kind: SaveKind,
        ) -> Result<bool, EngError> {
            let identity = self.identity.clone();
            let model = &self.model;
            let saved =
                st.core
                    .save_prefix(&mut self.prefix, key, identity, st.pos, kind, || {
                        model.snapshot_seq(&st.seq, st.pos)
                    })?;
            if saved {
                if self.model.gpu_cow_enabled() {
                    let pub_len = st.pos.min(key.len());
                    if let Ok(published) = self.model.publish_seq_prefix(&st.seq, &key[..pub_len])
                        && let Some(stats) = self.model.gpu_cow_stats()
                    {
                        eprintln!(
                            "gemma4 bolt: honeycomb gpu cow publish: +{published} blocks \
                             (cached={} in_use={}/{} usable)",
                            stats.cached_blocks, stats.in_use_blocks, stats.usable_blocks
                        );
                    }
                }
                self.spill_after_save();
            }
            Ok(saved)
        }

        /// Writes the saved entry into the (reset) session and moves its position to the entry's.
        /// The cells above stay as they are. Every read is bounded by the position word and the
        /// tail prefill that follows overwrites them. Any session can take any entry.
        fn restore_prefix(
            &mut self,
            st: &mut Self::Session,
            prompt: &[u32],
        ) -> Result<usize, EngError> {
            // The host store missed or holds a shorter prefix: the disk may hold a longer one.
            self.promote_from_disk((), prompt);
            let identity = self.identity.clone();
            let model = &self.model;
            let BoltSession { core, pos, seq } = st;
            let mut gpu_matched = 0usize;
            let covered = core.restore_prefix(&mut self.prefix, prompt, identity, |saved| {
                gpu_matched = model.restore_seq_prefix(seq, prompt, saved)?;
                *pos = saved.fed();
                Ok(())
            })?;
            if covered > 0
                && self.model.gpu_cow_enabled()
                && let Some(stats) = self.model.gpu_cow_stats()
            {
                eprintln!(
                    "gemma4 bolt: honeycomb gpu cow restore: gpu_pinned={gpu_matched}/{covered} \
                     tokens (in_use={}/{} usable, occupied={:.2}/{:.2} MiB reserved, \
                     hits={} misses={}, cow_copies={} rollbacks={} alloc_fail={}, h2d_saved={:.2} MiB)",
                    stats.in_use_blocks,
                    stats.usable_blocks,
                    stats.occupied_bytes as f64 / (1024.0 * 1024.0),
                    stats.reserved_bytes as f64 / (1024.0 * 1024.0),
                    stats.attach_hits,
                    stats.attach_misses,
                    stats.cow_copies_total,
                    stats.rollbacks_total,
                    stats.alloc_failures_total,
                    stats.h2d_bytes_saved_total as f64 / (1024.0 * 1024.0),
                );
            }
            // The restore facts of the report, read now: the store moves on with the job's saves.
            self.prefix_hit = self.prefix.restored_kind().into();
            self.prefix_uncached = self.prefix.uncached_shared(prompt, covered);
            self.prefix_shadow = self.prefix.shadow_report();
            self.prefix_tier = self.restore_tier_of(covered, None);
            Ok(covered)
        }

        /// The entries the store holds, the host bytes of their copies, and the facts of the last
        /// restore. The request log and the usage report use the result.
        fn prefix_report(&self) -> Option<PrefixReport> {
            let stored = self.prefix.roots_len() + self.prefix.entries_len();
            Some(PrefixReport {
                entries: u32::try_from(stored).unwrap_or(u32::MAX),
                bytes: self
                    .prefix
                    .snapshots()
                    .map(|snapshot| snapshot.bytes() as u64)
                    .sum(),
                hit: self.prefix_hit,
                uncached_shared: self.prefix_uncached,
                shadow: self.prefix_shadow,
                restore_drops: self.prefix.restore_drop_count(),
                evictions: self.prefix.eviction_count(),
                save_side: self.prefix.save_side_totals(),
                tier: self.prefix_tier,
            })
        }

        fn after_emit(&mut self) -> Result<(), EngError> {
            self.pump_disk_phase(PumpPhase::Decode);
            Ok(())
        }

        /// Whether the disk tier has saves the engine thread should advance while it waits.
        fn background_pending(&self) -> bool {
            DiskOwner::disk_pending(self)
        }

        /// Advances pending spill writes at idle pace with no active request.
        fn background_step(&mut self) {
            self.pump_disk_phase(PumpPhase::Idle);
        }

        fn background_step_phase(&mut self, phase: crate::family::executor::BackgroundPhase) {
            self.background_step_disk_phase(phase);
        }

        /// A graceful stop: cancels any in-flight async promotion and writes the tips that exist
        /// only in host memory, within the tier's bound.
        fn background_drain(&mut self) {
            use crate::family::kv_disk::AsyncDiskOwner;
            self.cancel_async_disk_promote_owner(None);
            self.drain_disk();
        }

        fn has_disk_tier(&self) -> bool {
            self.disk.is_some()
        }

        fn start_async_disk_promote(
            &mut self,
            prompt: &[u32],
            _tip: Option<usize>,
            cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
        ) -> crate::family::executor::AsyncDiskPromoteStart {
            self.start_async_disk_promote_owner((), prompt, cancel)
        }

        fn poll_async_disk_promotes(&mut self) -> Vec<(u64, bool)> {
            self.poll_async_disk_promotes_owner(())
        }

        fn cancel_async_disk_promote_id(&mut self, id: u64) {
            self.cancel_async_disk_promote_owner(Some(id));
        }

        fn cancel_async_disk_promote(&mut self) {
            self.cancel_async_disk_promote_owner(None);
        }

        fn kv_dtype_label(&self) -> Option<String> {
            Some(crate::family::kv_format::KvFormat::INT8_G32.canonical_name())
        }

        fn numerical_terms(&self) -> Option<crate::family::execution_identity::NumericalTerms> {
            use crate::family::execution_identity::{SplitKvLoadSpec, split_kv_load_terms};
            use crate::kernels::cuda::{prefill::gemm_q, resident::dense_gemv};
            let layers = self
                .model
                .snapshot_layer_bytes(2 * NEMOTRON_BOLT_E4B.sliding_window as usize);
            let splits = self
                .model
                .scratch
                .attn_part
                .is_some()
                .then(|| self.model.attn_splits());
            let fmt = crate::family::kv_format::KvFormat::INT8_G32.canonical_name();
            let spec = SplitKvLoadSpec {
                digest_tag: "bolt-kv-v1",
                path_prefix: "bolt-kv8",
                layout_tag: super::BOLT_LAYOUT_TAG,
                contract: &super::BOLT_CONTRACT,
                layer_bytes: &layers,
                kv_format: &fmt,
                kv_transform: "none",
                attention_splits: splits,
                attn_split_max: bolt::ATTN_SPLIT_MAX,
            };
            let mut terms = split_kv_load_terms(
                self.model.weights_identity.clone(),
                &spec,
                &[
                    ("wide_prefill", self.model.wide_prefill_active()),
                    ("dense_chunk_gemm", self.model.gemm_active()),
                    ("fp_tc", dense_gemv::fp_tc_enabled()),
                    ("fp_wmma", dense_gemv::fp_wmma_enabled(&self.model.ctx)),
                    (
                        "sub256_prefill",
                        gemm_q::sub256_prefill_enabled(&self.model.ctx),
                    ),
                ],
            )?;
            terms
                .switches
                .push(crate::kernels::cuda::numeric_switches());
            Some(terms)
        }

        fn coalesce_qualified_default(&self) -> bool {
            self.model.coalesce_qualified_default()
        }

        fn shared_disk_budget(&mut self) -> Option<Arc<SharedDiskBudget>> {
            self.disk.as_mut().map(HostStoreDisk::ensure_shared_budget)
        }

        fn resource_ledger_arc(&self) -> Option<Arc<ResourceLedger>> {
            Some(self.model.resource_ledger())
        }

        fn session_capacity_bounds(&self) -> Option<SessionCapacityBounds> {
            Some(SessionCapacityBounds {
                total_cells: self.model.pool().total(),
                max_session_cells: self.model.cells(),
            })
        }

        fn park_idle_session(
            &mut self,
            st: &mut Self::Session,
            reason: crate::family::session_park::ParkReason,
            cancel: &std::sync::atomic::AtomicBool,
        ) -> Result<(), EngError> {
            if matches!(reason, crate::family::session_park::ParkReason::IdleTurnEnd)
                && !cancel.load(std::sync::atomic::Ordering::Relaxed)
            {
                let history = st.core.history();
                if self.model.gpu_cow_enabled() {
                    let pub_len = st.pos.min(history.len());
                    if pub_len >= bolt::COW_BLOCK_TOKENS {
                        let _ = self.model.publish_seq_prefix(&st.seq, &history[..pub_len]);
                    }
                }
                if self.prefix.limits().entries > 0
                    && st.core.is_finished()
                    && st.pos >= 1
                    && st.core.pending().is_some()
                    && st.pos.checked_add(1) == Some(history.len())
                {
                    let identity = self.identity.clone();
                    let model = &self.model;
                    let save_res = st.core.save_finished_prefix(
                        &mut self.prefix,
                        history,
                        identity,
                        st.pos,
                        || model.snapshot_seq(&st.seq, st.pos),
                    );
                    match save_res {
                        Ok(true) => self.spill_after_save(),
                        Ok(false) | Err(EngError::MemoryPlan(_)) => {}
                        Err(err @ EngError::Backend { .. }) => return Err(err),
                        Err(_) => {}
                    }
                }
            }
            self.model.invalidate_graph_for_seq(st.seq.id);
            self.reset(st)?;
            let min_cells = INITIAL_CELLS.min(self.model.cells());
            if st.seq.cells() > min_cells {
                self.model.resize_seq(&mut st.seq, min_cells)?;
            }
            Ok(())
        }

        #[rustfmt::skip]        crate::family::executor::impl_serial_score!(BoltSession, |this, st, req, cancel| { this.model.make_room(&mut st.seq, st.pos, req.prompt.len() + req.continuation.len())?; crate::family::executor::score_serial_rows(&mut Step { model: &mut this.model, seq: &st.seq, pos: &mut st.pos }, req, cancel, VOCAB) });
    }

    impl DiskOwner for BoltServe {
        type Snapshot = BoltSnapshot;
        type Path = PrefixIdentity;
        type Family<'a> = BoltFamily<'a>;
        type Restore = ();

        fn disk_ref(&self) -> Option<&HostStoreDisk> {
            self.disk.as_ref()
        }

        fn disk_mut(&mut self) -> Option<&mut HostStoreDisk> {
            self.disk.as_mut()
        }

        fn disk_parts(&mut self, _restore: Option<()>) -> Option<DiskParts<'_, BoltFamily<'_>>> {
            let model = &self.model;
            let disk = self.disk.as_mut()?;
            Some(DiskParts {
                disk,
                family: BoltFamily {
                    layer_bytes: Box::new(|cells| model.snapshot_layer_bytes(cells)),
                    context_cells: model.cells(),
                },
                store: &mut self.prefix,
            })
        }

        fn restore_path(&self) -> PrefixIdentity {
            self.identity.clone()
        }
    }

    impl WindowRows for BoltServe {
        type Stepper<'a> = Step<'a>;
        /// The planes are preallocated, so a position costs no growth.
        type Permit = ();
        const OPERATION: &'static str = "gemma4_bolt";

        fn split<'a>(
            &'a mut self,
            session: &'a mut BoltSession,
        ) -> (&'a mut DecodeSession, Step<'a>, Limits<'a>) {
            let BoltSession { core, pos, seq } = session;
            let cells = self.model.cells();
            (
                core,
                Step {
                    model: &mut self.model,
                    seq,
                    pos,
                },
                Limits {
                    eos: &self.eos,
                    sampler_vocab: VOCAB,
                    context_limit: cells,
                },
            )
        }

        /// A row grows before the step that needs more cells, and a row the pool cannot fund is
        /// refused alone.
        fn activate_row(&mut self, session: &mut BoltSession) -> Result<(), EngError> {
            self.model
                .make_room(&mut session.seq, session.pos, session.core.history().len())
        }

        fn check_row(&self, session: &BoltSession, token: u32) -> Result<(), EngError> {
            let cells = self.model.cells();
            if session.pos >= cells {
                return Err(EngError::ContextLimit(format!(
                    "position {} reaches the {cells} cell context",
                    session.pos
                )));
            }
            if token as usize >= VOCAB {
                return Err(EngError::BadRequest(
                    "token is outside the embedding table".to_owned(),
                ));
            }
            Ok(())
        }

        fn row_growth(&self, _session: &BoltSession) -> Result<u64, EngError> {
            Ok(0)
        }

        fn reserve_growth(&mut self, _bytes: u64) -> Result<(), EngError> {
            Ok(())
        }

        /// The logits rows of a window with a request that records its draw: only the host walk
        /// has the candidates.
        fn step_rows(
            &mut self,
            sessions: &mut [&mut BoltSession],
            tokens: &[u32],
        ) -> Result<Vec<Vec<f32>>, EngError> {
            let direct = self.model.direct_window_rows();
            let mut rows = Vec::with_capacity(sessions.len());
            for (start, len) in crate::family::window::window_chunk_ranges(sessions.len(), direct) {
                let end = start + len;
                let seqs: Vec<&BoltSeq> = sessions[start..end]
                    .iter()
                    .map(|session| &session.seq)
                    .collect();
                let positions: Vec<usize> = sessions[start..end]
                    .iter()
                    .map(|session| session.pos)
                    .collect();
                rows.extend(
                    self.model
                        .decode_rows(&seqs, &tokens[start..end], &positions)?,
                );
            }
            for session in sessions.iter_mut() {
                session.pos += 1;
            }
            Ok(rows)
        }

        fn draws_on_device(&self) -> bool {
            true
        }

        /// One token of every session through one step, and the next token of each drawn from
        /// its own sampler.
        fn step_rows_drawn(
            &mut self,
            sessions: &mut [&mut BoltSession],
            tokens: &[u32],
            samplers: &[&crate::family::sampler::Sampler],
        ) -> Result<Vec<u32>, EngError> {
            let direct = self.model.direct_window_rows();
            let mut drawn = Vec::with_capacity(sessions.len());
            for (start, len) in crate::family::window::window_chunk_ranges(sessions.len(), direct) {
                let end = start + len;
                let seqs: Vec<&BoltSeq> = sessions[start..end]
                    .iter()
                    .map(|session| &session.seq)
                    .collect();
                let positions: Vec<usize> = sessions[start..end]
                    .iter()
                    .map(|session| session.pos)
                    .collect();
                drawn.extend(self.model.decode_rows_draw(
                    &seqs,
                    &tokens[start..end],
                    &positions,
                    &samplers[start..end],
                )?);
            }
            for session in sessions.iter_mut() {
                session.pos += 1;
            }
            Ok(drawn)
        }
    }

    /// The free device bytes the planner may spend on extra sessions: what remains once the
    /// first session is allocated.
    fn plan_sessions(
        model: &Bolt,
        seqs: MaxSeqs,
    ) -> Result<crate::family::seq_plan::SeqPlan, EngError> {
        let free = u64::try_from(model.ctx.memory_info()?.free).unwrap_or(u64::MAX);
        let mut cost = hybrid_kv::spec_hybrid_seq_cost(&NEMOTRON_BOLT_E4B, model.rows)
            .ok_or_else(|| EngError::MemoryPlan("the Bolt sequence cost overflows".into()))?;
        if model.gpu_cow_enabled() {
            // Global KV is pre-allocated in the shared CoW slab; each extra session only allocates
            // its fixed local sliding-window rings and window buffers.
            cost.per_position = 0;
        }
        let ceiling = (model.pool().total() / INITIAL_CELLS).max(1);
        let inputs = SeqInputs {
            free,
            headroom: crate::family::mem::DEVICE.bolt_headroom,
            cost,
            context: INITIAL_CELLS as u64,
            row_cap: ceiling,
            ceiling,
        };
        plan_seqs(inputs, seqs.explicit())
    }

    /// The prefix store the start gives the executor, and the plan behind it. The store holds host
    /// copies of up to a whole session's cache. It keeps one entry for each conversation the engine
    /// serves at once, as many as the host funds. A configuration that turns reuse off keeps
    /// nothing. No roots: a prompt has no stable head to pin. `host` reads the host facts and runs
    /// only with reuse on.
    fn prefix_store(
        prefix_reuse: bool,
        budget: impl FnOnce() -> Option<u64>,
        sessions: usize,
        cells: usize,
    ) -> (PrefixStore<BoltSnapshot, PrefixIdentity>, HostStorePlan) {
        // The full-attention layers keep every position; the sliding layers keep their last window.
        let entry_bytes = largest_entry_bytes(
            hybrid_kv::spec_full_kv8_bytes_per_position(&NEMOTRON_BOLT_E4B),
            cells as u64,
        )
        .saturating_add(
            hybrid_kv::spec_window_snapshot_kv8_bytes(&NEMOTRON_BOLT_E4B).unwrap_or(u64::MAX),
        );
        let plan = HostStorePlan::for_start(prefix_reuse, entry_bytes, budget, sessions);
        (PrefixStore::with_limits(plan.limits(0)), plan)
    }

    /// `model_path` is the model directory or one `.gguf` file in it. A directory with several
    /// `.gguf` files serves the highest-precision one that the device memory admits. `seqs` is the
    /// explicit session count or the count the free memory funds. Several sessions turn the decode
    /// graph off, and the start line says so. Prefix reuse works at every count.
    pub(crate) fn start_bolt_engine(
        model_path: &Path,
        tokenizer_dir: &Path,
        ready_note: ReadyNote,
        seqs: MaxSeqs,
        prompt_rows: Option<usize>,
        kv_cache: Option<KvCacheSettings>,
        prefix_reuse: bool,
    ) -> Result<StartedEngine, EngError> {
        let tier_plan = kv_cache::plan_tier(kv_cache.as_ref(), "gemma4", TIER_LABEL)?;
        let files = super::bolt_files(model_path)?;
        let bundle = crate::tokenizer::TokenizerBundle::load_observed_for(
            tokenizer_dir,
            crate::family::GEMMA4_PROTOCOL,
        )?;
        let text_identity = *bundle.identity();
        let eos = bundle.eos_token_ids().to_vec();
        if eos.is_empty() || eos.iter().any(|&id| id as usize >= VOCAB) {
            return Err(super::bad(
                "EOS ids must be non-empty and within vocabulary",
            ));
        }
        if bundle.vocab_size() as usize != VOCAB {
            return Err(super::bad(
                "the tokenizer vocabulary differs from the checkpoint vocabulary",
            ));
        }
        // The engine thread plans the KV cells from the free card and announces them before the
        // weights are uploaded; the server's request bound needs the figure before the engine is
        // ready.
        let (engine, context_limit) = spawn_planned_engine::<BoltServe, _>(
            hybrid_kv::WINDOW_PREFILL_LADDER_64_TO_8[0],
            ready_note,
            "Bolt",
            move |_, announce| {
                let mut model = bolt::load_choosing(&files, seqs, &mut |cells| {
                    announce(u32::try_from(cells).unwrap_or(u32::MAX));
                })?;
                model.bind_cow_text_identity(&text_identity);
                let first = model.new_seq_cells(INITIAL_CELLS)?;
                let ask = hybrid_kv::resolve_decode_graph_sessions(
                    "FIFI_BOLT_DECODE_GRAPH=1",
                    seqs.explicit(),
                    model.graph_explicit_single_session(),
                );
                if let Some(note) = &ask.note {
                    eprintln!("gemma4 bolt: {note}");
                }
                let plan = plan_sessions(&model, MaxSeqs::from_explicit(ask.explicit_seqs))?;
                eprintln!("gemma4 bolt: {}", plan.describe());
                if plan.seqs == 1 && prompt_rows.is_some() {
                    eprintln!(
                        "gemma4 bolt: prompt_rows has no effect with one session: it sets how many prompt rows are fed per tick while several sessions share the model"
                    );
                }
                if plan.seqs > 1 {
                    model.reserve_window(plan.seqs.min(Bolt::WINDOW_ROWS))?;
                    if model.graph_mode.active() {
                        eprintln!(
                            "gemma4 bolt: {} sessions share the model; single-active-session decode uses the CUDA graph and concurrent windows run eagerly",
                            plan.seqs
                        );
                    } else {
                        eprintln!(
                            "gemma4 bolt: {} sessions share the model, and the decode graph is disarmed",
                            plan.seqs
                        );
                    }
                }
                // What names this load to an entry kept outside the process: the checkpoint, the
                // pinned tokenizer and template, the layout of a snapshot and the numeric path.
                let load = kv_tier::load_identity(
                    &model.weights_identity,
                    &text_identity,
                    // Taken twice the window in: a layout that keeps the whole prefix and one that keeps
                    // the window differ here, so an entry of the old layout is not read as the new one.
                    &model.snapshot_layer_bytes(
                        2 * crate::family::spec::NEMOTRON_BOLT_E4B.sliding_window as usize,
                    ),
                    bolt::attn_split_wanted()?.then(|| model.attn_splits()),
                );
                let identity = PrefixIdentity::pinned(
                    load.weights.as_str(),
                    load.tokenizer.as_str(),
                    load.template.as_str(),
                );
                let (prefix, store) = prefix_store(
                    prefix_reuse,
                    || kv_cache::default_host_budget(crate::family::mem::process_resident_bytes()),
                    plan.seqs,
                    model.cells(),
                );
                eprintln!("gemma4 bolt: {}", store.describe());
                let disk = tier_plan.as_ref().and_then(|(resolved, origin)| {
                    HostStoreDisk::open(TIER_LABEL, resolved, origin, &load, store.entries.max(1))
                        .map(|d| d.with_resource_ledger(&model.resource_ledger()))
                });
                let model_pool = model.pool().total();
                let mut serve = BoltServe {
                    prompt_rows: prompt_rows.unwrap_or(model.rows),
                    model,
                    eos: eos.clone(),
                    prefix,
                    identity,
                    max_seqs: plan.seqs,
                    share: even_share(model_pool, plan.seqs),
                    marks: crate::family::mem::fill::FreeMarks::default(),
                    prefix_hit: PrefixHit::Miss,
                    prefix_uncached: 0,
                    prefix_shadow: None,
                    disk,
                    prefix_tier: PrefixTier::default(),
                };
                serve.log_host_budget();
                if plan.seqs > 1 {
                    eprintln!(
                        "gemma4 bolt: one pool of {model_pool} cells, {} each when {} sessions are live; a session holds the cells of its tokens and grows as it decodes",
                        serve.share, plan.seqs
                    );
                    eprintln!(
                        "gemma4 bolt: {} prompt rows per tick while sessions share the model ({})",
                        serve.prompt_rows,
                        if prompt_rows.is_some() {
                            "set"
                        } else {
                            "automatic"
                        }
                    );
                }
                Ok((
                    serve,
                    BoltSession {
                        core: DecodeSession::default(),
                        pos: 0,
                        seq: first,
                    },
                ))
            },
        )?;
        Ok(StartedEngine {
            engine,
            bundle,
            context_limit,
        })
    }

    #[cfg(test)]
    mod prefix_tests {
        use super::*;

        const GIB: u64 = 1 << 30;

        /// The start builds its store through `prefix_store`, so these cases are what a start does
        /// with the flag, the host and the session count.
        #[test]
        fn the_start_gives_the_store_the_flag_the_sessions_and_the_host() {
            let roomy = || Some(48 * GIB);
            // Reuse off keeps no entries and never reads the host.
            let (store, plan) = prefix_store(false, || panic!("the host is not read"), 4, 32_768);
            assert_eq!((store.limits().roots, store.limits().entries), (0, 0));
            assert!(plan.configured_off);
            // Reuse on keeps one entry for each session, and no roots.
            for sessions in [1, 2, 4, 8] {
                let (store, _) = prefix_store(true, roomy, sessions, 32_768);
                assert_eq!(
                    (store.limits().roots, store.limits().entries),
                    (0, sessions),
                    "{sessions} sessions"
                );
            }
            // A budget that funds two entries bounds a larger engine. The per-entry cost is
            // the store's own: the full-attention positions plus one window snapshot.
            let per_entry = largest_entry_bytes(
                hybrid_kv::spec_full_kv8_bytes_per_position(&NEMOTRON_BOLT_E4B),
                32_768u64,
            )
            .saturating_add(
                hybrid_kv::spec_window_snapshot_kv8_bytes(&NEMOTRON_BOLT_E4B).unwrap_or(u64::MAX),
            );
            let two = || Some(2 * per_entry);
            assert_eq!(prefix_store(true, two, 8, 32_768).0.limits().entries, 2);
            // A budget under one entry keeps the store planned, with its saves waiting on the
            // host.
            let busy = || Some(per_entry / 2);
            let (store, plan) = prefix_store(true, busy, 4, 32_768);
            assert_eq!(store.limits().entries, 1);
            assert!(!plan.funded && plan.on());
            // A machine whose memory is unknown keeps one entry.
            assert_eq!(prefix_store(true, || None, 4, 32_768).0.limits().entries, 1);
        }

        /// Panics when no Bolt Q8_0 file is configured: an explicit
        /// `--ignored` run without `BOLT_Q8_FILE` is a setup error, not a pass.
        fn bolt_file() -> std::path::PathBuf {
            std::env::var("BOLT_Q8_FILE")
                .map(std::path::PathBuf::from)
                .expect("BOLT_Q8_FILE must point at a Bolt Q8_0 file")
        }

        #[test]
        #[ignore = "requires BOLT_Q8_FILE and a device; use --release --test-threads=1"]
        fn compact_bolt_row_matches_the_full_capped_row() {
            let path = bolt_file();
            let bytes = std::fs::metadata(&path).expect("model file").len();
            let model = bolt::load_choosing(
                &[crate::family::gguf_select::GgufFile { path, bytes }],
                MaxSeqs::Count(1),
                &mut |_| {},
            )
            .expect("load Bolt");
            let mut serve = serve_of(model);
            let mut session = sized_session(&mut serve, 8);
            let mut step = Step {
                model: &mut serve.model,
                seq: &session.seq,
                pos: &mut session.pos,
            };
            step.feed_rows(&[1, 2, 3]).expect("prompt rows");
            let selected = 7;
            let got = step
                .compact_row(4, selected, VOCAB)
                .expect("compact row")
                .expect("compact row present");
            let full = step.model.capped_logits().expect("full capped row");
            let want = crate::family::scoring::score_row(0, &full, VOCAB, selected, 5)
                .expect("host reduction");
            let within = |a: f64, b: f64| (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0);
            assert!(
                within(got.selected_logprob, want.logprob),
                "{got:?} {want:?}"
            );
            assert!(within(got.entropy, want.entropy), "{got:?} {want:?}");
            assert_eq!((got.argmax, got.runner_up), (want.argmax, want.runner_up));
            assert!(within(got.margin, want.margin), "{got:?} {want:?}");
            assert_eq!(got.top.len(), want.top_logprobs.len());
            for (device, host) in got.top.iter().zip(&want.top_logprobs) {
                assert_eq!(device.token, host.token);
                assert!(within(device.logprob, host.logprob), "{device:?} {host:?}");
            }
        }

        /// Greedy argmax of the capped logits after one decode step.
        fn greedy_step(model: &mut Bolt, seq: &BoltSeq, token: u32, pos: usize) -> u32 {
            model.decode(seq, token, pos).expect("decode");
            let logits = model.capped_logits().expect("capped logits");
            logits
                .iter()
                .enumerate()
                .fold((0u32, logits[0]), |(best, value), (index, &other)| {
                    if other > value {
                        (index as u32, other)
                    } else {
                        (best, value)
                    }
                })
                .0
        }

        /// Feeds a prompt cache-only, holding nothing pending: the model-level
        /// control for cold runs.
        fn feed(model: &mut Bolt, seq: &BoltSeq, prompt: &[u32]) {
            for (index, &token) in prompt.iter().enumerate() {
                model
                    .prefill_batch(seq, &[token], index, false)
                    .expect("prefill");
            }
        }

        /// A true cold replay of a restore past a decode. A snapshot is taken at the save point;
        /// turn 1 decodes 48 greedy tokens past it (cells P..P+48 now hold turn-1 tokens, and a
        /// sliding layer's ring has wrapped over the oldest cells of the window); the restore
        /// writes the snapshot back, the tail prefill overwrites the first cells of that span with
        /// DIFFERENT tokens, and the drawn chain must equal the chain a cold run of prompt + tail
        /// draws after a reset. A cache read above the position word would leak the surviving
        /// turn-1 cells into the restored run and break the equality. The prompt is 3,000 tokens
        /// so turn 1 crosses the 512-position sliding window.
        #[test]
        #[ignore = "requires a Bolt Q8_0 file and a device"]
        fn a_restore_past_a_decode_matches_the_cold_replay() {
            let mut model: Bolt = bolt::load(&bolt_file()).expect("load");
            let seq = model.new_seq().expect("sequence");
            let prompt: Vec<u32> = (0..3_000u32).map(|index| 100 + (index % 977)).collect();
            feed(&mut model, &seq, &prompt);
            // The save point mirrors the session's: `prompt.len() - 1` tokens
            // fed, the last token held pending.
            let saved = prompt.len() - 1;
            let snapshot = model.snapshot_seq(&seq, saved).expect("snapshot");
            // Turn 1: 48 greedy tokens past the save point.
            let mut token = prompt[saved];
            for pos in (saved..).take(48) {
                token = greedy_step(&mut model, &seq, token, pos);
            }
            // The restored branch: rewind to the save point, feed the held
            // token plus an extension whose tokens differ from turn 1's drawn
            // tokens (one window of rows), then draw greedily.
            let extension: Vec<u32> = (0..7).map(|index| 90_000 + index).collect();
            let mut tail: Vec<u32> = vec![prompt[saved]];
            tail.extend_from_slice(&extension);
            let draw = |model: &mut Bolt| -> Vec<u32> {
                model
                    .prefill_batch(&seq, &tail, saved, false)
                    .expect("tail prefill");
                let mut token = *tail.last().expect("tail");
                let mut drawn = Vec::new();
                for pos in (saved + tail.len()..).take(24) {
                    token = greedy_step(model, &seq, token, pos);
                    drawn.push(token);
                }
                drawn
            };
            model.restore_seq(&seq, &snapshot).expect("restore");
            let restored = draw(&mut model);
            // The cold control: reset (position 0), re-feed the prompt, then
            // the same tail and greedy continuation.
            feed(&mut model, &seq, &prompt);
            let cold = draw(&mut model);
            assert_eq!(restored, cold, "the restore must match the cold replay");
            assert!(
                restored.windows(2).any(|pair| pair[0] != pair[1]),
                "the drawn chain must not be constant"
            );
        }

        /// The graphed decode must draw the identical greedy chain as the
        /// eager one. Run 1 draws eagerly; the re-feed from position 0
        /// overwrites every cell the first run read below its position word;
        /// run 2 arms the graph (the first clean step warms, the second
        /// captures, the rest replay) and must reproduce run 1's chain over a
        /// mid-run prefill too — the restore flow feeds rows while the graph
        /// exists, and the next decode must still replay it.
        #[test]
        #[ignore = "requires a Bolt Q8_0 file and a device"]
        fn a_graphed_greedy_run_matches_the_eager_run() {
            let mut model: Bolt = bolt::load(&bolt_file()).expect("load");
            let seq = model.new_seq().expect("sequence");
            assert!(
                model.graph_mode.active(),
                "the decode graph is armed by default when FIFI_BOLT_DECODE_GRAPH is unset"
            );
            model.use_decode_graph(false);
            // 1,000 prompt rows and 96 more drawn: every decode reads past
            // the 512-position sliding window of the local layers (the spec's
            // sliding_window), so the windowed attention of a replay is
            // exercised over its full span.
            let prompt: Vec<u32> = (0..1_000u32).map(|index| 100 + (index % 977)).collect();
            let extension: Vec<u32> = (0..8u32).map(|index| 90_000 + index).collect();
            let run = |model: &mut Bolt, prompt: &[u32]| -> Vec<u32> {
                feed(model, &seq, prompt);
                let saved = prompt.len() - 1;
                let mut token = prompt[saved];
                let mut drawn = Vec::new();
                for pos in (saved..).take(10) {
                    token = greedy_step(model, &seq, token, pos);
                    drawn.push(token);
                }
                model
                    .prefill_batch(&seq, &extension, saved + 10, false)
                    .expect("mid-run prefill");
                let mut token = *extension.last().expect("extension");
                for pos in (saved + 10 + extension.len()..).take(86) {
                    token = greedy_step(model, &seq, token, pos);
                    drawn.push(token);
                }
                drawn
            };
            let eager = run(&mut model, &prompt);
            // Poison: a divergent eager run leaves OTHER values in every cell
            // the graphed run will read, so a replay that reads or writes a
            // stale cell (the capture-time position, say) draws a different
            // chain instead of matching the identical leftovers.
            let poison: Vec<u32> = (0..1_000u32).map(|index| 200_000 + (index % 891)).collect();
            let spoiled = run(&mut model, &poison);
            assert_ne!(eager, spoiled, "the poison run must diverge");
            model.use_decode_graph(true);
            let graphed = run(&mut model, &prompt);
            assert_eq!(eager, graphed, "the graphed chain must be byte-identical");
            assert!(
                model.graph_mode.replays() > 80,
                "the steps must have replayed (replays: {})",
                model.graph_mode.replays()
            );
            assert_eq!(model.graph_mode.refusal(), None, "no refusal may occur");
            let mut status = [0u8; 4];
            model
                .ctx
                .download(&model.scratch.status, &mut status)
                .expect("status word");
            assert_eq!(
                u32::from_le_bytes(status),
                0,
                "no KV8 append may have refused mid-run"
            );
            assert!(
                eager.windows(2).any(|pair| pair[0] != pair[1]),
                "the drawn chain must not be constant"
            );
        }

        /// The graphed decode with the split attention armed must still draw
        /// the identical greedy chain as the eager split run: the capture
        /// replays the part+combine pair exactly. The same poison discipline
        /// as the unsplit parity test, at a shorter draw to keep the suite
        /// time bounded.
        #[test]
        #[ignore = "requires a Bolt Q8_0 file and a device"]
        fn a_graphed_split_run_matches_the_eager_split_run() {
            let mut model: Bolt = bolt::load(&bolt_file()).expect("load");
            let seq = model.new_seq().expect("sequence");
            let prompt: Vec<u32> = (0..1_000u32).map(|index| 100 + (index % 977)).collect();
            // The chain AND the logits bits per step: matching the greedy
            // chain alone is weaker than the pin this test owes, and the
            // bits make every replayed buffer write checkable.
            let run = |model: &mut Bolt, prompt: &[u32]| -> (Vec<u32>, Vec<Vec<u32>>) {
                feed(model, &seq, prompt);
                let saved = prompt.len() - 1;
                let mut token = prompt[saved];
                let mut drawn = Vec::new();
                let mut bits = Vec::new();
                for pos in (saved..).take(24) {
                    model.decode(&seq, token, pos).expect("decode");
                    let logits = model.capped_logits().expect("capped logits");
                    bits.push(logits.iter().map(|value| value.to_bits()).collect());
                    token = logits
                        .iter()
                        .enumerate()
                        .fold((0u32, logits[0]), |(best, value), (index, &other)| {
                            if other > value {
                                (index as u32, other)
                            } else {
                                (best, value)
                            }
                        })
                        .0;
                    drawn.push(token);
                }
                (drawn, bits)
            };
            // Capture a decode graph against the unsplit state first.
            model.use_decode_graph(true);
            let (unsplit, _) = run(&mut model, &prompt);
            assert!(model.graph_captured(), "the graph must be captured");
            let replays_unsplit = model.graph_mode.replays();
            // Arming the split must drop that graph: its capture points at the
            // pre-split launches, and a replay after the part buffer appears
            // (or the buffer frees on disarm) would read freed or dead state.
            model.use_attn_split(true).expect("arm split");
            assert!(!model.graph_captured(), "arming must invalidate the graph");
            model.use_decode_graph(false);
            let (eager, eager_bits) = run(&mut model, &prompt);
            assert!(
                eager.windows(2).any(|pair| pair[0] != pair[1]),
                "the drawn chain must not be constant"
            );
            let poison: Vec<u32> = (0..1_000u32).map(|index| 200_000 + (index % 891)).collect();
            let (spoiled, _) = run(&mut model, &poison);
            assert_ne!(eager, spoiled, "the poison run must diverge");
            model.use_attn_split(false).expect("disarm split");
            assert!(
                !model.split_armed(),
                "the disarm itself must free the partial buffer"
            );
            model.use_attn_split(true).expect("re-arm split");
            model.use_decode_graph(true);
            let (graphed, graphed_bits) = run(&mut model, &prompt);
            assert_eq!(eager, graphed, "the graphed split chain must match");
            assert_eq!(
                eager_bits, graphed_bits,
                "every replayed logits word must be bit-identical to the eager split run"
            );
            assert!(
                model.graph_captured(),
                "the graph must have recaptured after the re-arm"
            );
            assert!(
                model.graph_mode.replays() > replays_unsplit + 20,
                "the recaptured graph must replay the split steps (delta {})",
                model.graph_mode.replays() - replays_unsplit
            );
            assert!(model.graph_mode.replays() > 20, "must have replayed");
            assert_eq!(model.graph_mode.refusal(), None, "no refusal may occur");
            let _ = unsplit;
        }

        /// A serve with room for three sessions and no tokenizer: the tests drive the executor
        /// seam and the model directly.
        fn serve_of(model: Bolt) -> BoltServe {
            serve_with(model, 3)
        }

        fn serve_with(model: Bolt, sessions: usize) -> BoltServe {
            let pool = model.pool().total();
            BoltServe {
                prompt_rows: model.rows,
                model,
                eos: vec![0],
                prefix: PrefixStore::with_limits(ONE_TIP),
                identity: PrefixIdentity::default(),
                max_seqs: sessions,
                share: even_share(pool, sessions),
                marks: crate::family::mem::fill::FreeMarks::default(),
                prefix_hit: PrefixHit::Miss,
                prefix_uncached: 0,
                prefix_shadow: None,
                disk: None,
                prefix_tier: PrefixTier::default(),
            }
        }

        /// A new session sized to a request of `prompt_tokens` that names no generation limit.
        fn sized_session(serve: &mut BoltServe, prompt_tokens: usize) -> BoltSession {
            let mut session = serve.new_session().expect("session");
            serve
                .reset_for_request(&mut session, prompt_tokens, None, false)
                .expect("sized for the request");
            session
        }

        /// The model's own tokenizer, so the decoder accepts the ids the sampler returns.
        /// Set BOLT_TOKENIZER_JSON to the path of tokenizer.json; the test returns early without it.
        fn model_generation() -> Option<GenerationState> {
            let path = std::env::var("BOLT_TOKENIZER_JSON").ok()?;
            let bytes = std::fs::read(path).expect("tokenizer.json");
            let tokenizer = crate::tokenizer::Tokenizer::from_bytes(&bytes).expect("tokenizer");
            Some(GenerationState::new(
                crate::tokenizer::IncrementalDecoder::new(&tokenizer),
            ))
        }

        /// Fills the model's stated context, then decodes four steps, so the memory plan and the
        /// thermals are measured at the limit. The prompt is prefilled in chunks of 64. The bound
        /// it verifies is the model's funded context: a prompt of that many tokens is refused at
        /// admission.
        #[test]
        #[ignore = "requires BOLT_Q8_FILE, BOLT_TOKENIZER_JSON and a device; use --release --test-threads=1"]
        fn fills_the_stated_context() {
            let model: Bolt = bolt::load(&bolt_file()).expect("load");
            let cells = model.cells();
            let mut serve = serve_with(model, 1);
            assert!(matches!(
                serve.check_prompt(cells),
                Err(crate::EngError::PromptTooLong { .. })
            ));
            let body = cells - 4;
            let prompt: Vec<u32> = (0..body).map(|index| 2 + (index as u32 % 1000)).collect();
            let mut session = sized_session(&mut serve, body);
            serve.check_prompt(body).expect("body fits");
            for chunk in prompt.chunks(64) {
                serve.prefill(&mut session, chunk).expect("prefill");
            }
            let Some(mut generation) = model_generation() else {
                return;
            };
            let mut produced = 0usize;
            for _ in 0..4 {
                let batch = serve.decode(&mut session, &mut generation).expect("decode");
                produced += batch.tokens.len();
                if batch.finish.is_some() {
                    break;
                }
            }
            assert_eq!(serve.history(&session).len(), body + produced);
            assert!(produced >= 1, "no token was produced");
        }

        /// Prefills two tokens, decodes three steps and resets, so the history the executor
        /// reports follows the tokens it fed and drew.
        #[test]
        #[ignore = "requires BOLT_Q8_FILE, BOLT_TOKENIZER_JSON and a device; use --release --test-threads=1"]
        fn prefills_and_decodes_three_tokens() {
            let model: Bolt = bolt::load(&bolt_file()).expect("load");
            let mut serve = serve_with(model, 1);
            let mut session = sized_session(&mut serve, 2);
            serve.check_prompt(2).expect("two prompt tokens fit");
            serve.prefill(&mut session, &[2, 17]).expect("prefill");
            assert_eq!(serve.history(&session), &[2, 17]);
            let Some(mut generation) = model_generation() else {
                return;
            };
            let mut produced = 0usize;
            for _ in 0..3 {
                let batch = serve.decode(&mut session, &mut generation).expect("decode");
                produced += batch.tokens.len();
                if batch.finish.is_some() {
                    break;
                }
            }
            assert!(produced >= 1, "no token was produced");
            assert_eq!(serve.history(&session).len(), 2 + produced);
            serve.reset(&mut session).expect("reset");
            assert!(serve.history(&session).is_empty());
        }

        /// One prompt near the model's context takes the whole pool of a default start; eight
        /// short sessions take an even share each and a long prompt queues while they are live.
        /// The cells of every session are printed.
        #[test]
        #[ignore = "requires the pinned Bolt file and a device; use --release --test-threads=1"]
        fn one_long_prompt_or_eight_short_sessions_share_the_pool() {
            let path = bolt_file();
            let bytes = std::fs::metadata(&path).expect("model file").len();
            let model = bolt::load_choosing(
                &[crate::family::gguf_select::GgufFile { path, bytes }],
                MaxSeqs::Auto,
                &mut |_| {},
            )
            .expect("load");
            let (pool, ceiling) = (model.pool().total(), model.cells());
            let mut serve = serve_with(model, Bolt::WINDOW_ROWS);
            let share = serve.share;
            eprintln!("pool {pool} cells, one session up to {ceiling}, even share {share}");

            // Eight short sessions run together, each holding the cells of its prompt and some room.
            let short = prompt(40, 1);
            let mut sessions: Vec<BoltSession> = (0..Bolt::WINDOW_ROWS)
                .map(|_| sized_session(&mut serve, short.len()))
                .collect();
            for session in &sessions {
                assert_eq!(session.seq.cells(), 2 * INITIAL_CELLS);
            }
            eprintln!(
                "8 short sessions: {:?} cells each, {} pool cells free",
                sessions.iter().map(|s| s.seq.cells()).collect::<Vec<_>>(),
                serve.model.pool().free()
            );
            for session in &mut sessions {
                serve.prefill(session, &short).expect("prefill");
            }
            let seqs: Vec<&BoltSeq> = sessions.iter().map(|session| &session.seq).collect();
            serve.model.reserve_window(seqs.len()).expect("window rows");
            let positions: Vec<usize> = sessions.iter().map(|session| session.pos).collect();
            let rows = serve
                .model
                .decode_rows(&seqs, &vec![2u32; seqs.len()], &positions)
                .expect("eight sessions decode together");
            assert_eq!(rows.len(), Bolt::WINDOW_ROWS);

            // A prompt above an even share queues while they are live: the pool cannot fund it.
            let long_len = ceiling - 4_096;
            let mut waiting = serve.new_session().expect("a ninth session");
            assert!(matches!(
                serve.reset_for_request(&mut waiting, long_len, None, false),
                Err(EngError::MemoryPlan(_))
            ));
            drop(waiting);

            // The sessions let go and the same prompt takes the pool.
            drop(sessions);
            let mut lone = sized_session(&mut serve, long_len);
            eprintln!(
                "1 long prompt of {long_len} tokens: {} cells, {} pool cells free",
                lone.seq.cells(),
                serve.model.pool().free()
            );
            assert_eq!(lone.seq.cells(), ceiling);
            let started = std::time::Instant::now();
            serve
                .prefill(&mut lone, &prompt(long_len, 3))
                .expect("the long prompt prefills");
            eprintln!("prefill of {long_len} tokens took {:?}", started.elapsed());
            // The last prompt token stays pending for the first decode step.
            assert_eq!(lone.pos, long_len - 1);
        }

        fn prompt(len: usize, offset: u32) -> Vec<u32> {
            (0..len as u32)
                .map(|index| 100 + offset + (index % 977))
                .collect()
        }

        /// The capped logits bits of decoding the pending last token of `session`.
        fn next_logits(serve: &mut BoltServe, session: &BoltSession, token: u32) -> Vec<u32> {
            serve
                .model
                .decode(&session.seq, token, session.pos)
                .expect("decode");
            serve
                .model
                .capped_logits()
                .expect("logits")
                .iter()
                .map(|value| value.to_bits())
                .collect()
        }

        /// Verifies default-on multi-session graph promotion across every required transition:
        /// single-active-session graph replay -> concurrent multi-session eager window ->
        /// back to single-active-session graph replay -> backing growth (`make_room`) ->
        /// Honeycomb snapshot + restore/migration to another session -> drop/cancellation
        /// reclamation (`reclaim_stale_graph`) and shared `ResourceLedger` binding.
        #[test]
        #[ignore = "needs the Bolt GGUF file and a CUDA card (BOLT_Q8_FILE)"]
        fn a_graphed_multi_session_model_transitions_across_concurrent_growth_restore_and_reclaim()
        {
            let Some(path) = std::env::var_os("BOLT_Q8_FILE").map(std::path::PathBuf::from) else {
                return;
            };
            let mut model = bolt::load(&path).expect("load");
            model.reserve_window(2).expect("reserve window");
            let ledger = model.resource_ledger();
            let _snap = ledger.snapshot();

            let prompt_a: &[u32] = &[2, 236777, 108, 255999, 105, 2364, 107];
            let prompt_b: &[u32] = &[2, 236777, 108, 105, 2364, 107, 108];

            let mut eager_a = model.new_seq_cells(128).expect("eager a");
            let eager_b = model.new_seq_cells(128).expect("eager b");
            model.use_decode_graph(false);
            feed(&mut model, &eager_a, &prompt_a[..prompt_a.len() - 1]);
            feed(&mut model, &eager_b, &prompt_b[..prompt_b.len() - 1]);
            let mut ea_tok = *prompt_a.last().unwrap();
            let mut ea_pos = prompt_a.len() - 1;
            let eb_tok = *prompt_b.last().unwrap();
            let eb_pos = prompt_b.len() - 1;

            let mut expected_single1 = Vec::new();
            for _ in 0..4 {
                ea_tok = greedy_step(&mut model, &eager_a, ea_tok, ea_pos);
                ea_pos += 1;
                expected_single1.push(ea_tok);
            }
            let rows = model
                .decode_rows(&[&eager_a, &eager_b], &[ea_tok, eb_tok], &[ea_pos, eb_pos])
                .expect("eager window");
            ea_tok = rows[0]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            let eb_next = rows[1]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            ea_pos += 1;
            let expected_win = (ea_tok, eb_next);

            let mut expected_post_win = Vec::new();
            for _ in 0..3 {
                ea_tok = greedy_step(&mut model, &eager_a, ea_tok, ea_pos);
                ea_pos += 1;
                expected_post_win.push(ea_tok);
            }
            model
                .make_room(&mut eager_a, ea_pos, 160)
                .expect("eager grow");
            let mut expected_post_grow = Vec::new();
            for _ in 0..3 {
                ea_tok = greedy_step(&mut model, &eager_a, ea_tok, ea_pos);
                ea_pos += 1;
                expected_post_grow.push(ea_tok);
            }
            let mut expected_post_migrate = Vec::new();
            for _ in 0..3 {
                ea_tok = greedy_step(&mut model, &eager_a, ea_tok, ea_pos);
                ea_pos += 1;
                expected_post_migrate.push(ea_tok);
            }
            drop(eager_a);
            drop(eager_b);

            model.use_decode_graph(true);
            let mut seq_a = model.new_seq_cells(128).expect("seq a");
            let seq_b = model.new_seq_cells(128).expect("seq b");
            feed(&mut model, &seq_a, &prompt_a[..prompt_a.len() - 1]);
            feed(&mut model, &seq_b, &prompt_b[..prompt_b.len() - 1]);
            let mut a_tok = *prompt_a.last().unwrap();
            let mut a_pos = prompt_a.len() - 1;
            let b_tok = *prompt_b.last().unwrap();
            let b_pos = prompt_b.len() - 1;

            let mut got_single1 = Vec::new();
            for _ in 0..4 {
                a_tok = greedy_step(&mut model, &seq_a, a_tok, a_pos);
                a_pos += 1;
                got_single1.push(a_tok);
            }
            assert_eq!(got_single1, expected_single1);
            assert!(model.graph_captured());
            assert!(model.graph_mode.replays() > 0);

            let rows = model
                .decode_rows(&[&seq_a, &seq_b], &[a_tok, b_tok], &[a_pos, b_pos])
                .expect("graphed model concurrent window");
            a_tok = rows[0]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            let b_next = rows[1]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            a_pos += 1;
            assert_eq!((a_tok, b_next), expected_win);

            let replays_before = model.graph_mode.replays();
            let mut got_post_win = Vec::new();
            for _ in 0..3 {
                a_tok = greedy_step(&mut model, &seq_a, a_tok, a_pos);
                a_pos += 1;
                got_post_win.push(a_tok);
            }
            assert_eq!(got_post_win, expected_post_win);
            assert!(model.graph_mode.replays() > replays_before);

            model.make_room(&mut seq_a, a_pos, 160).expect("grow seq_a");
            assert!(
                !model.graph_captured() || model.gpu_cow_enabled(),
                "non-CoW plane growth must invalidate prior graph before reallocation"
            );
            let mut got_post_grow = Vec::new();
            for _ in 0..3 {
                a_tok = greedy_step(&mut model, &seq_a, a_tok, a_pos);
                a_pos += 1;
                got_post_grow.push(a_tok);
            }
            assert_eq!(got_post_grow, expected_post_grow);
            assert!(model.graph_captured());

            let snap = model.snapshot_seq(&seq_a, a_pos).expect("snapshot");
            let seq_c = model.new_seq_cells(seq_a.cells()).expect("seq c");
            model
                .restore_seq(&seq_c, &snap)
                .expect("restore into seq_c");
            drop(seq_a);
            drop(seq_b);
            model.reclaim_stale_graph();
            assert!(!model.graph_captured());

            let mut got_post_migrate = Vec::new();
            let mut c_tok = a_tok;
            for c_pos in a_pos..a_pos + 3 {
                c_tok = greedy_step(&mut model, &seq_c, c_tok, c_pos);
                got_post_migrate.push(c_tok);
            }
            assert_eq!(got_post_migrate, expected_post_migrate);
            assert!(model.graph_captured());

            drop(seq_c);
            model.reclaim_stale_graph();
            assert!(!model.graph_captured());
        }

        /// A prefix saved by one session restores into a different, dirty session and the
        /// continuation matches a cold run bit for bit, with the source session having moved on
        /// (decoded and reset) since the save.
        #[test]
        #[ignore = "requires a Bolt Q8_0 file and a device"]
        fn a_saved_prefix_restores_into_another_session_and_matches_a_cold_run() {
            restore_matches_a_cold_run(300);
        }

        /// The same past the 512-cell sliding window of the local layers and with planes larger
        /// than the 8 MiB zero chunk (20,000 positions: 10 MB per global plane range, 5 MB per
        /// local one). The largest range a snapshot can copy is 16 MB (32,768 cells of 512), under
        /// the 64 MiB staging chunk of a device copy, so one copy never splits a range.
        #[test]
        #[ignore = "requires a Bolt Q8_0 file and a device"]
        fn a_long_saved_prefix_restores_bit_exact_past_the_window_and_the_copy_chunk() {
            restore_matches_a_cold_run(20_000);
        }

        fn restore_matches_a_cold_run(base_len: usize) {
            let mut serve = serve_of(bolt::load(&bolt_file()).expect("load"));
            let base = prompt(base_len, 0);
            let extended: Vec<u32> = base.iter().copied().chain(prompt(40, 5_000)).collect();
            let mut source = sized_session(&mut serve, base.len());
            let mut target = sized_session(&mut serve, extended.len());
            let mut cold = sized_session(&mut serve, extended.len());

            serve.reset(&mut source).expect("reset");
            serve.prefill(&mut source, &base).expect("prefill");
            assert!(
                serve
                    .save_prefix(&source, &base, SaveKind::Tip)
                    .expect("save")
            );
            // The source moves on: it decodes past the save point and is reset for another job.
            let mut token = *base.last().expect("prompt");
            for step in 0..8 {
                serve
                    .model
                    .decode(&source.seq, token, source.pos + step)
                    .expect("decode");
                token = 200 + step as u32;
            }
            serve.reset(&mut source).expect("reset");
            serve
                .prefill(&mut source, &prompt(64, 9_000))
                .expect("other prompt");

            // The target held other data; the restore covers the whole saved key.
            serve.reset(&mut target).expect("reset");
            serve
                .prefill(&mut target, &prompt(500, 7_000))
                .expect("dirty");
            serve.reset(&mut target).expect("reset");
            let covered = serve
                .restore_prefix(&mut target, &extended)
                .expect("restore");
            assert_eq!(covered, base.len(), "the whole saved prompt restores");
            assert_eq!(
                target.pos,
                base.len() - 1,
                "the cache position is the entry's"
            );
            serve
                .prefill(&mut target, &extended[covered..])
                .expect("tail prefill");

            serve.reset(&mut cold).expect("reset");
            serve.prefill(&mut cold, &extended).expect("cold prefill");
            assert_eq!(target.pos, cold.pos);
            let last = *extended.last().expect("prompt");
            let restored = next_logits(&mut serve, &target, last);
            let fresh = next_logits(&mut serve, &cold, last);
            assert_eq!(
                restored, fresh,
                "a restored session continues like a cold one"
            );
        }

        /// The greedy chain of `steps` tokens after the pending last token of a prefilled session.
        fn draw_chain(serve: &mut BoltServe, session: &BoltSession, steps: usize) -> Vec<u32> {
            let mut token = session.core.pending().expect("a pending token");
            let mut chain = Vec::new();
            for step in 0..steps {
                serve
                    .model
                    .decode(&session.seq, token, session.pos + step)
                    .expect("decode");
                let logits = serve.model.capped_logits().expect("logits");
                token = logits
                    .iter()
                    .enumerate()
                    .fold((0u32, logits[0]), |(best, value), (index, &other)| {
                        if other > value {
                            (index as u32, other)
                        } else {
                            (best, value)
                        }
                    })
                    .0;
                chain.push(token);
            }
            chain
        }

        /// Prefix reuse on and off give the same text: a conversation of six turns grows from 350
        /// to well past the 512-position window of the sliding layers, and at every turn the
        /// session that restores the previous turn's saved prefix draws the chain a cold prefill
        /// of the whole prompt draws.
        #[test]
        #[ignore = "requires a Bolt Q8_0 file and a device"]
        fn reuse_on_and_off_draw_the_same_text_over_a_conversation_past_the_window() {
            let mut serve = serve_of(bolt::load(&bolt_file()).expect("load"));
            let mut hot = sized_session(&mut serve, 2_048);
            let mut cold = sized_session(&mut serve, 2_048);
            let mut convo = prompt(200, 0);
            let mut equal = 0;
            for turn in 0..6u32 {
                convo.extend(prompt(150 + 40 * turn as usize, 1_000 * (turn + 1)));
                serve.reset(&mut cold).expect("reset");
                serve.prefill(&mut cold, &convo).expect("cold prefill");
                let cold_chain = draw_chain(&mut serve, &cold, 24);

                serve.reset(&mut hot).expect("reset");
                let covered = serve.restore_prefix(&mut hot, &convo).expect("restore");
                assert!(
                    turn == 0 || covered > 0,
                    "turn {turn} restores the saved prefix"
                );
                serve
                    .prefill(&mut hot, &convo[covered..])
                    .expect("tail prefill");
                assert_eq!(hot.pos, cold.pos, "turn {turn}");
                assert!(
                    serve
                        .save_prefix(&hot, &convo, SaveKind::Tip)
                        .expect("save"),
                    "turn {turn} saves its prompt"
                );
                let hot_chain = draw_chain(&mut serve, &hot, 24);
                assert_eq!(
                    hot_chain,
                    cold_chain,
                    "turn {turn} at {} tokens",
                    convo.len()
                );
                equal += 1;
                convo.extend(&cold_chain);
            }
            assert_eq!(equal, 6);
            assert!(
                convo.len() > 1_200,
                "the conversation passed the window twice"
            );
        }

        /// A different prompt saves over the tip, and the old key no longer restores: the store
        /// holds one entry and answers only for keys the prompt extends.
        #[test]
        #[ignore = "requires a Bolt Q8_0 file and a device"]
        fn the_store_answers_only_for_a_key_the_prompt_extends() {
            let mut serve = serve_of(bolt::load(&bolt_file()).expect("load"));
            let mut first = serve.new_session().expect("first");
            let first_key = prompt(64, 0);
            let other_key = prompt(64, 300);
            serve.reset(&mut first).expect("reset");
            serve.prefill(&mut first, &first_key).expect("prefill");
            assert!(
                serve
                    .save_prefix(&first, &first_key, SaveKind::Tip)
                    .expect("save")
            );
            serve.reset(&mut first).expect("reset");
            serve
                .prefill(&mut first, &other_key)
                .expect("prefill other");
            assert!(
                serve
                    .save_prefix(&first, &other_key, SaveKind::Tip)
                    .expect("save other")
            );

            assert_eq!(serve.kv_dtype_label().as_deref(), Some("int8-g32"));
            assert_eq!(
                serve.kv_transform(),
                crate::family::kv_format::KvTransformMeta::NONE
            );
            let mut second = serve.new_session().expect("second");
            serve.reset(&mut second).expect("reset");
            let stale: Vec<u32> = first_key.iter().copied().chain(500..512).collect();
            assert_eq!(serve.restore_prefix(&mut second, &stale).expect("stale"), 0);
            assert_eq!(second.pos, 0, "a miss leaves the session as reset");
            let fresh: Vec<u32> = other_key.iter().copied().chain(600..612).collect();
            assert_eq!(
                serve.restore_prefix(&mut second, &fresh).expect("fresh"),
                other_key.len()
            );
        }
    }
}

#[cfg(feature = "native-cuda")]
pub(crate) use device::start_bolt_engine;
