//! The token tail of a decode step: what turns a step over rows into a step over token ids.
//!
//! Before the visits, the embedding row of the token in the step parameters is gathered on the
//! device. After the head, the id of the largest logit goes back into the step parameters and into
//! eight bytes the host reads. A greedy token then costs the host one small read. The logits row
//! stays on the device for whoever wants it.
//!
//! The gather reads the table as the file stores it and writes the row a host gather of the same
//! table writes. Thus a step from a token id has the logits of a step from that host row. The pick
//! takes the lowest id among equal logits, which is the host sampler's greedy rule.

use std::rc::Rc;

use crate::EngError;
use crate::family::mem::DEVICE;
use crate::family::sampler::Sampler;
use crate::kernels::cuda::resident::block_ops::BlockOp;
use crate::kernels::cuda::resident::embed::{EmbedTable, check_host_ids};
use crate::kernels::cuda::resident::logit_mask::{LogitMaskCall, plan_geometry};
use crate::kernels::cuda::resident::shortlist::{
    self, ShortlistCall, ShortlistMaskedCall, ShortlistMassCall, ShortlistMassMaskedCall,
};
use crate::kernels::cuda::resident::step_params::{
    ARGMAX_PART_BYTES, ArgmaxCall, OFFSET_STATUS, OFFSET_TOKEN_ID, RESULT_PAIR_BYTES, ResultPair,
    STEP_PARAMS_BYTES,
};
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream};
use crate::tokenizer::lazy_grammar::LogitBitmask;
use crate::weights::GgufWeights;

/// Preserve the optional host gather for small physical margin or live device
/// grant. The upload still reserves atomically.
pub(crate) fn embedding_fits(ctx: &CudaContext, bytes: u64, extra: u64) -> Result<bool, EngError> {
    use crate::family::mem::ResourceLedger;
    let Some(reserve) = DEVICE.embedding_table_reserve.checked_add(extra) else {
        return Ok(false);
    };
    let ledger = match ResourceLedger::cuda_worker_set_arc(std::slice::from_ref(ctx))? {
        Some(worker) => Some(worker),
        None => ctx.backing_ledger()?,
    };
    if ledger.is_some_and(|l| l.domain_headroom(l.canonical_device_domain()) < bytes) {
        return Ok(false);
    }
    Ok((ctx.memory_info()?.free as u64)
        .checked_sub(bytes)
        .is_some_and(|left| left >= reserve))
}

/// The tensor `name` of `file` as an embedding table of `rows` by `k` on the device. Returned
/// where a device gather reads its stored type and the device has the room. `None` leaves the
/// gather to the host.
#[cfg(test)]
pub(crate) fn device_table(
    ctx: &CudaContext,
    file: &GgufWeights,
    name: &str,
    (rows, k): (usize, usize),
) -> Result<Option<EmbedTable>, EngError> {
    device_table_with_reserve(ctx, file, name, (rows, k), 0)
}

/// Loads tensor `name` of `file` as a device embedding table of `rows` by `k`. It runs for a
/// stored type that a device gather reads and free memory that keeps
/// [`DEVICE.embedding_table_reserve`] plus `extra_reserve` bytes free. Returns `None` to keep the
/// gather on the host.
pub(crate) fn device_table_with_reserve(
    ctx: &CudaContext,
    file: &GgufWeights,
    name: &str,
    (rows, k): (usize, usize),
    extra_reserve: u64,
) -> Result<Option<EmbedTable>, EngError> {
    let Some(tensor) = file.header().tensor(name) else {
        return Ok(None);
    };
    let (kind, len_u64) = (tensor.ggml_type(), tensor.byte_len());
    if !EmbedTable::gathers(kind) || !embedding_fits(ctx, len_u64, extra_reserve)? {
        return Ok(None);
    }
    let Ok(len) = usize::try_from(len_u64) else {
        return Ok(None);
    };
    // A context bound by the opt-in workspace or dense load already has a
    // device budget. Reserve there before reading, without a full host copy.
    if streamable_embedding(kind, tensor.dims(), rows, k) {
        let stream = ctx.backing_ledger()?.is_some();
        #[cfg(all(test, feature = "cuda-arms-qualification"))]
        let stream = match std::env::var("FIFI_TEST_STREAM_EMBED").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            Err(std::env::VarError::NotPresent) => stream,
            _ => panic!("FIFI_TEST_STREAM_EMBED must be 0 or 1"),
        };
        if stream {
            let weight =
                crate::family::project::cuda::matrix::upload_matrix(file, ctx, name, k, rows)?;
            #[cfg(all(test, feature = "cuda-arms-qualification"))]
            eprintln!("streamed native embedding: {name} {rows}x{k} {len} bytes");
            return Ok(Some(EmbedTable::Native(weight)));
        }
    } else if let Some(ty) = EmbedTable::dense(kind)
        && ctx.backing_ledger()?.is_some()
    {
        // Dense views may include trailing padding. Copy the stored extent,
        // not a reconstructed rows * k prefix, just as the bulk path does.
        let table = ctx.upload_weight_blocks(
            name,
            len,
            ty.width(),
            crate::kernels::CHUNK_LIMIT,
            &mut |at, dst| file.read_range(name, at as u64, dst),
        )?;
        return Ok(Some(EmbedTable::Dense { table, ty, rows, k }));
    } else if ctx.backing_ledger()?.is_some()
        && !streamable_embedding(kind, tensor.dims(), rows, k)
        && crate::kernels::cuda::resident::matvec_q::QuantType::from_gguf(kind).is_some()
    {
        let quant = crate::kernels::cuda::QuantTensor {
            name,
            ty: kind,
            n_rows: rows,
            k,
            source_len: len,
        };
        let weight = ctx.upload_matrix(quant, crate::kernels::CHUNK_LIMIT, &mut |at, dst| {
            file.read_range(name, at as u64, dst)
        })?;
        return Ok(Some(EmbedTable::Native(weight)));
    }
    let (_, bytes) = file.read_tensor(name)?;
    EmbedTable::upload(ctx, name, (kind, rows, k), &bytes).map(Some)
}

fn streamable_embedding(
    kind: crate::weights::GgufType,
    dims: &[u64],
    rows: usize,
    k: usize,
) -> bool {
    dims == [k as u64, rows as u64]
        && crate::kernels::cuda::resident::matvec_q::QuantType::from_gguf(kind).is_some()
}

/// The table and the scratch of the pick (and optional chunk-gather scratch).
pub(crate) struct Tail {
    table: Rc<EmbedTable>,
    part: DeviceBuffer,
    result: DeviceBuffer,
    chunk: Option<(DeviceBuffer, DeviceBuffer, usize)>,
}

impl Tail {
    pub(crate) fn new(
        ctx: &CudaContext,
        table: impl Into<Rc<EmbedTable>>,
    ) -> Result<Self, EngError> {
        Ok(Self {
            table: table.into(),
            part: ctx.allocate(ARGMAX_PART_BYTES)?,
            result: ctx.allocate(RESULT_PAIR_BYTES)?,
            chunk: None,
        })
    }

    /// Wraps a shared resident embedding table with scratch for prompt chunks up to `max_rows`
    /// tokens (and single-token decode picks).
    pub(crate) fn from_shared_chunks(
        ctx: &CudaContext,
        table: Rc<EmbedTable>,
        vocab: usize,
        max_rows: usize,
    ) -> Result<Self, EngError> {
        let mut tail = Self::new(ctx, table)?;
        tail.chunk = Some((ctx.allocate(max_rows * 4)?, ctx.upload(&[0u8; 4])?, vocab));
        Ok(tail)
    }

    /// Maximum token rows the chunk-gather scratch can hold, or `0` without allocation.
    pub(crate) fn chunk_capacity(&self) -> usize {
        self.chunk
            .as_ref()
            .map_or(0, |(ids, _, _)| ids.bytes() / size_of::<i32>())
    }

    /// Queues the gather of the row of the token id in `params` into `row`. The caller has
    /// checked the id against the table: a bad id would flag the status word, which the first
    /// kernel of the visits resets.
    pub(crate) fn gather(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        params: &DeviceBuffer,
        row: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let words = [
            params.range(OFFSET_TOKEN_ID, 4)?,
            row,
            params.range(OFFSET_STATUS, 4)?,
        ];
        self.table.gather(ctx, stream, words, 1)
    }

    /// Queues a single-token gather from `params` and broadcasts it across `streams` residual
    /// streams into `resid` (`[streams][hidden]`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gather_step_streams(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        params: &DeviceBuffer,
        (streams, hidden): (usize, usize),
        scratch_rows: &DeviceBuffer,
        resid: &DeviceBuffer,
    ) -> Result<(), EngError> {
        if !(1..=16).contains(&streams) {
            return Err(EngError::BadRequest(format!(
                "tail gather_step_streams: invalid streams {streams}"
            )));
        }
        let dst = if streams == 1 { resid } else { scratch_rows };
        self.gather(ctx, stream, params, dst.range(0, hidden * 4)?)?;
        if streams > 1 {
            ctx.block_op(
                stream,
                BlockOp::hc_broadcast(
                    1,
                    streams,
                    hidden,
                    scratch_rows.range(0, hidden * 4)?,
                    resid.range(0, streams * hidden * 4)?,
                )?,
            )?;
        }
        Ok(())
    }

    /// Gathers a chunk of `tokens` on the device directly into packed `[n][hidden]` `dst` rows.
    pub(crate) fn gather_chunk_rows(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        tokens: &[u32],
        hidden: usize,
        dst: DeviceRange<'_>,
    ) -> Result<(), EngError> {
        let Some((ids_buf, status_buf, vocab)) = &self.chunk else {
            return Err(EngError::BadRequest(
                "tail gather_chunk_rows: chunk scratch was not allocated".into(),
            ));
        };
        let n = tokens.len();
        if n == 0 || n * 4 > ids_buf.bytes() {
            return Err(EngError::BadRequest(format!(
                "tail gather_chunk_rows: {} tokens exceed chunk capacity {}",
                n,
                ids_buf.bytes() / 4
            )));
        }
        let ids: Vec<i32> = tokens
            .iter()
            .map(|&t| i32::try_from(t).unwrap_or(-1))
            .collect();
        check_host_ids(&ids, *vocab)?;
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        ids_buf.write_at_enqueue(stream, 0, &bytes)?;
        self.table.gather(
            ctx,
            stream,
            [
                ids_buf.range(0, n * 4)?,
                dst.slice(0, n * hidden * 4)?,
                status_buf.range(0, 4)?,
            ],
            n,
        )
    }

    /// Gathers a chunk of `tokens` on the device and broadcasts each row bit-for-bit across
    /// `streams` residual streams into `resid` (`[n][streams][hidden]`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gather_chunk(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        tokens: &[u32],
        (streams, hidden): (usize, usize),
        scratch_rows: &DeviceBuffer,
        resid: &DeviceBuffer,
    ) -> Result<(), EngError> {
        if !(1..=16).contains(&streams) {
            return Err(EngError::BadRequest(format!(
                "tail gather_chunk: invalid streams {streams}"
            )));
        }
        let Some((ids_buf, status_buf, vocab)) = &self.chunk else {
            return Err(EngError::BadRequest(
                "tail gather_chunk: chunk scratch was not allocated".into(),
            ));
        };
        let n = tokens.len();
        if n == 0 || n * 4 > ids_buf.bytes() {
            return Err(EngError::BadRequest(format!(
                "tail gather_chunk: {n} tokens exceed chunk capacity {}",
                ids_buf.bytes() / 4
            )));
        }
        let ids: Vec<i32> = tokens
            .iter()
            .map(|&t| i32::try_from(t).unwrap_or(-1))
            .collect();
        check_host_ids(&ids, *vocab)?;
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        ids_buf.write_at_enqueue(stream, 0, &bytes)?;
        let dst = if streams == 1 { resid } else { scratch_rows };
        self.table.gather(
            ctx,
            stream,
            [
                ids_buf.range(0, n * 4)?,
                dst.range(0, n * hidden * 4)?,
                status_buf.range(0, 4)?,
            ],
            n,
        )?;
        if streams > 1 {
            ctx.block_op(
                stream,
                BlockOp::hc_broadcast(
                    n,
                    streams,
                    hidden,
                    scratch_rows.range(0, n * hidden * 4)?,
                    resid.range(0, n * streams * hidden * 4)?,
                )?,
            )?;
        }
        Ok(())
    }

    /// Queues the pick over the first `vocab` values of `logits`: the id goes into `params` and
    /// into the bytes [`Self::picked`] reads. It is the last kernel of the step that writes the
    /// status word.
    pub(crate) fn pick(
        &self,
        ctx: &CudaContext,
        stream: &DeviceStream,
        logits: &DeviceBuffer,
        vocab: usize,
        params: &DeviceBuffer,
    ) -> Result<(), EngError> {
        ctx.argmax(
            stream,
            ArgmaxCall {
                n: vocab,
                logits: logits.range(0, vocab * 4)?,
                part: self.part.range(0, ARGMAX_PART_BYTES)?,
                params: params.range(0, STEP_PARAMS_BYTES)?,
                result: Some(self.result.range(0, RESULT_PAIR_BYTES)?),
            },
        )
    }

    /// The 8-byte result pair written by [`Self::pick`], for callers that coalesce readback.
    pub(crate) fn result_range(&self) -> Result<DeviceRange<'_>, EngError> {
        self.result.range(0, RESULT_PAIR_BYTES)
    }

    /// Waits for the step and returns the id it picked. A flagged step is an error.
    pub(crate) fn picked(&self, stream: &DeviceStream) -> Result<u32, EngError> {
        let mut pair = [0u8; RESULT_PAIR_BYTES];
        self.result.read_at(stream, 0, &mut pair)?;
        let picked = ResultPair::from_bytes(pair).into_token()?;
        u32::try_from(picked).map_err(|_| EngError::Backend {
            operation: "token_pick",
            message: format!("the device picked the id {picked}"),
        })
    }
}

/// Whether `sampler` can draw on the device via the host-equal top-20 shortlist (for `top_k` in
/// `1..=20`). Also covers the top-20 shortlist with softmax-mass certificate (for open-vocabulary
/// `top_k == 0` with a finite positive f32 inverse temperature).
pub(crate) fn can_shortlist_sample(sampler: &Sampler) -> bool {
    sampler.can_take_device_shortlist(shortlist::K as u32)
}

/// Encodes f32 values as little-endian bytes.
pub(crate) fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Decodes little-endian bytes into f32 values.
pub(crate) fn f32_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// Reads `vocab` f32 logits starting at `logits.offset()` on `stream`.
pub(crate) fn read_logits_range(
    stream: &DeviceStream,
    logits: DeviceRange<'_>,
    vocab: usize,
) -> Result<Vec<f32>, EngError> {
    let byte_len = vocab
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| EngError::BadRequest("logits row byte length overflows".to_owned()))?;
    if byte_len == 0 || byte_len > logits.bytes() {
        return Err(EngError::BadRequest(format!(
            "logits read of {vocab} values exceeds buffer of {} bytes",
            logits.bytes()
        )));
    }
    let mut bytes = vec![0u8; byte_len];
    logits
        .buffer()
        .read_at(stream, logits.offset(), &mut bytes)?;
    Ok(f32_values(&bytes))
}

/// Reads the first `vocab` f32 logits of `logits` from the device on `stream`.
pub(crate) fn read_logits_row(
    stream: &DeviceStream,
    logits: &DeviceBuffer,
    vocab: usize,
) -> Result<Vec<f32>, EngError> {
    read_logits_range(stream, logits.range(0, logits.bytes())?, vocab)
}

/// One visible head shard participating in [`sample_sharded_shortlist`]. Callers must supply
/// disjoint shards covering all visible token ids `[0, vocab)`.
pub(crate) struct ShortlistShard<'a> {
    pub(crate) ctx: &'a CudaContext,
    pub(crate) stream: &'a DeviceStream,
    /// First global vocabulary id of this shard's logits.
    pub(crate) start: usize,
    pub(crate) logits: DeviceRange<'a>,
    pub(crate) scratch: DeviceRange<'a>,
}

/// Checks whether `sampler` supports a cross-shard top-`K` shortlist draw.
/// Excludes constraints (including pre-trigger lazy grammars), modifiers, logprobs, capture, and greedy draws.
pub(crate) fn can_sharded_shortlist_sample(
    sampler: &Sampler,
    vocab: usize,
    session_vocab: usize,
) -> bool {
    if vocab == 0
        || vocab > session_vocab
        || u32::try_from(vocab).is_err()
        || sampler.is_constrained()
        || sampler.capture_armed()
        || sampler.has_logits_modifiers()
        || sampler.wants_logprobs()
        || sampler.is_greedy()
    {
        return false;
    }
    let top_k = sampler.params().top_k() as usize;
    if (1..=shortlist::K).contains(&top_k) {
        return true;
    }
    if top_k == 0 && sampler.open_unconstrained_draw_on_device() {
        let inv_temp = (1.0 / sampler.params().temperature()) as f32;
        return inv_temp.is_finite() && inv_temp > 0.0;
    }
    false
}

/// Merges per-shard top-`K` `(local_id, logit)` shortlists into the exact global top-`k`
/// ordered by descending logit and ascending global token id (matching host `Sampler::sample`).
/// Drops padded ids `>= vocab`, rejects non-finite logits, overflow, and duplicate global ids.
pub(crate) fn merge_sharded_shortlists(
    shards: impl IntoIterator<Item = (usize, Vec<(u32, f32)>)>,
    vocab: usize,
    k: usize,
) -> Result<Vec<(u32, f32)>, EngError> {
    if k == 0 || vocab == 0 || u32::try_from(vocab).is_err() {
        return Err(EngError::BadRequest(format!(
            "sharded shortlist requires positive k ({k}) and u32 vocab ({vocab})"
        )));
    }
    let mut merged = Vec::new();
    for (start, entries) in shards {
        for (local_id, logit) in entries {
            if !logit.is_finite() {
                return Err(EngError::Backend {
                    operation: "sample",
                    message: "device shortlist found non-finite logits".to_owned(),
                });
            }
            let global = start
                .checked_add(local_id as usize)
                .ok_or_else(|| EngError::Backend {
                    operation: "sample",
                    message: "sharded shortlist token index overflows".to_owned(),
                })?;
            if global >= vocab {
                continue;
            }
            merged.push((global as u32, logit));
        }
    }
    if merged.is_empty() {
        return Err(EngError::Backend {
            operation: "sample",
            message: "sharded shortlist produced no visible candidates".to_owned(),
        });
    }
    merged.sort_unstable_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    for pair in merged.windows(2) {
        if pair[0].0 == pair[1].0 {
            return Err(EngError::BadRequest(format!(
                "sharded shortlist received duplicate global token id {}",
                pair[0].0
            )));
        }
    }
    merged.truncate(k);
    Ok(merged)
}

/// Rescales per-shard softmax masses (each anchored at its own shard maximum `max_c`) onto
/// `global_max` in `f64`. Enforces `max_c <= global_max` so every exponent is non-positive.
pub(crate) fn combine_sharded_masses(
    shard_max_and_mass: &[(f32, f64)],
    global_max: f32,
    inv_temperature: f32,
) -> Result<f64, EngError> {
    if !inv_temperature.is_finite() || inv_temperature <= 0.0 || !global_max.is_finite() {
        return Err(EngError::BadRequest(
            "sharded softmax mass requires finite positive inverse temperature and global max"
                .to_owned(),
        ));
    }
    let mut total = 0.0_f64;
    let inv_t = f64::from(inv_temperature);
    let gmax = f64::from(global_max);
    for &(max_c, mass_c) in shard_max_and_mass {
        if !max_c.is_finite() || max_c > global_max || !mass_c.is_finite() || mass_c < 0.0 {
            return Err(EngError::Backend {
                operation: "sample",
                message: format!(
                    "invalid sharded softmax mass entry (max={max_c}, global_max={global_max}, mass={mass_c})"
                ),
            });
        }
        total += mass_c * ((f64::from(max_c) - gmax) * inv_t).exp();
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(EngError::Backend {
            operation: "sample",
            message: format!("combined sharded softmax mass is not positive finite ({total})"),
        });
    }
    Ok(total)
}

/// Runs `shortlist` across visible head shards in parallel and merges them on the host.
/// Also runs `shortlist_mass` for `top_k == 0`.
/// Reads back `176 B` per shard (`240 B` with mass). Falls back to `fallback_row` on a declined open certificate.
///
/// Final shortlist record (`RESULT_BYTES`) and `MASS_PARTS` `f64` partials sit contiguously.
const MASS_COMBINED_BYTES: usize = shortlist::RESULT_BYTES + shortlist::MASS_PARTS * 8;
const _: () = assert!(shortlist::RESULT_OFFSET + shortlist::RESULT_BYTES == shortlist::MASS_OFFSET);
pub(crate) fn sample_sharded_shortlist(
    shards: &[ShortlistShard<'_>],
    sampler: &mut Sampler,
    vocab: usize,
    fallback_row: impl FnOnce() -> Result<Vec<f32>, EngError>,
) -> Result<u32, EngError> {
    if shards.is_empty() || vocab == 0 || u32::try_from(vocab).is_err() {
        return Err(EngError::BadRequest(format!(
            "sharded shortlist requires non-empty shards and u32 vocab ({vocab})"
        )));
    }
    if !can_sharded_shortlist_sample(sampler, vocab, vocab) {
        return Err(EngError::BadRequest(
            "sampler configuration is not eligible for sharded shortlist".to_owned(),
        ));
    }
    let top_k = sampler.params().top_k() as usize;
    let want_mass = top_k == 0;
    if !want_mass && !(1..=shortlist::K).contains(&top_k) {
        return Err(EngError::BadRequest(format!(
            "sharded shortlist requires top_k 0 or 1..={}, got {top_k}",
            shortlist::K
        )));
    }
    let inv_temperature = if want_mass {
        let t = (1.0 / sampler.params().temperature()) as f32;
        if !t.is_finite() || t <= 0.0 {
            return Err(EngError::BadRequest(
                "sharded open shortlist requires finite positive temperature".to_owned(),
            ));
        }
        Some(t)
    } else {
        None
    };
    let need_scratch = if want_mass {
        shortlist::MASS_SCRATCH_BYTES
    } else {
        shortlist::SCRATCH_BYTES
    };
    // Queue every visible shard before synchronizing any card so shards run in parallel.
    let mut active = Vec::with_capacity(shards.len());
    for shard in shards {
        if shard.start >= vocab {
            continue;
        }
        let shard_rows = shard.logits.bytes() / size_of::<f32>();
        let visible_n = shard_rows.min(vocab - shard.start);
        if visible_n == 0 {
            continue;
        }
        if shard.scratch.bytes() < need_scratch {
            return Err(EngError::MemoryPlan(format!(
                "sharded shortlist scratch has {} bytes, needs {need_scratch}",
                shard.scratch.bytes()
            )));
        }
        let logits_range = shard.logits.slice(0, visible_n * size_of::<f32>())?;
        let shortlist_scratch = shard.scratch.slice(0, shortlist::SCRATCH_BYTES)?;
        shard.ctx.shortlist(
            shard.stream,
            ShortlistCall {
                k: shortlist::K,
                logits: logits_range,
                scratch: shortlist_scratch,
                n: visible_n,
            },
        )?;
        if let Some(inv_t) = inv_temperature {
            let mass_scratch = shard.scratch.slice(0, shortlist::MASS_SCRATCH_BYTES)?;
            shard.ctx.shortlist_mass(
                shard.stream,
                ShortlistMassCall {
                    k: shortlist::K,
                    logits: logits_range,
                    scratch: mass_scratch,
                    n: visible_n,
                    inv_temperature: inv_t,
                },
            )?;
        }
        active.push((shard, visible_n));
    }
    if active.is_empty() {
        return Err(EngError::Backend {
            operation: "sample",
            message: "sharded shortlist had no visible shards".to_owned(),
        });
    }
    let mut per_shard = Vec::with_capacity(active.len());
    let mut max_and_mass = Vec::with_capacity(active.len());
    let mut buf = [0u8; MASS_COMBINED_BYTES];
    for (shard, visible_n) in active {
        let read_len = if want_mass {
            MASS_COMBINED_BYTES
        } else {
            shortlist::RESULT_BYTES
        };
        shard.scratch.buffer().read_at(
            shard.stream,
            shard.scratch.offset() + shortlist::RESULT_OFFSET,
            &mut buf[..read_len],
        )?;
        let entries = decode_shortlist(&buf[..shortlist::RESULT_BYTES], visible_n)?;
        if want_mass {
            let shard_max = entries
                .first()
                .map(|&(_, l)| l)
                .ok_or_else(|| EngError::Backend {
                    operation: "sample",
                    message: "sharded shortlist returned an empty shard".to_owned(),
                })?;
            let mass: f64 = buf[shortlist::RESULT_BYTES..MASS_COMBINED_BYTES]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|part| f64::from_le_bytes(*part))
                .sum();
            max_and_mass.push((shard_max, mass));
        }
        per_shard.push((shard.start, entries));
    }
    let merged = merge_sharded_shortlists(per_shard, vocab, shortlist::K)?;
    if let Some(inv_t) = inv_temperature {
        let global_mass = combine_sharded_masses(&max_and_mass, merged[0].1, inv_t)?;
        sampler.sample_open_shortlist(&merged, vocab, global_mass, fallback_row)
    } else {
        sampler.sample_shortlist(&merged, vocab)
    }
}

pub(crate) fn decode_shortlist(bytes: &[u8], vocab: usize) -> Result<Vec<(u32, f32)>, EngError> {
    if bytes.len() < shortlist::RESULT_BYTES {
        return Err(EngError::Backend {
            operation: "sample",
            message: "shortlist readback buffer is truncated".to_owned(),
        });
    }
    if bytes[160..164] != [0; 4] {
        return Err(EngError::Backend {
            operation: "sample",
            message: "device shortlist found non-finite logits".to_owned(),
        });
    }
    Ok(bytes[..vocab.min(shortlist::K) * 8]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|entry| {
            (
                u32::from_le_bytes(entry[4..8].try_into().expect("candidate id word")),
                f32::from_le_bytes(entry[..4].try_into().expect("candidate logit word")),
            )
        })
        .collect())
}

/// Tri-state opt-in switch for fused shortlist + softmax-mass (`FIFI_CUDA_SHORTLIST_FUSE_MASS`,
/// default off until qualified across discrete CUDA architectures).
fn shortlist_fuse_mass_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = std::env::var("FIFI_CUDA_SHORTLIST_FUSE_MASS").ok();
        match crate::env_switch::parse_tri_state_bool(
            "FIFI_CUDA_SHORTLIST_FUSE_MASS",
            raw.as_deref(),
            false,
        ) {
            Ok(Some(v)) => v,
            Ok(None) => false,
            Err(msg) => {
                eprintln!("warning: {msg}; defaulting to off");
                false
            }
        }
    })
}

fn read_shortlist_with_xf(
    ctx: &CudaContext,
    stream: &DeviceStream,
    scratch: DeviceRange<'_>,
    buf: &mut [u8],
    xf: Option<DeviceRange<'_>>,
) -> Result<(), EngError> {
    let Some(xf_range) = xf else {
        return scratch
            .buffer()
            .read_at(stream, scratch.offset() + shortlist::RESULT_OFFSET, buf);
    };
    const _: () = assert!(shortlist::MASS_SCRATCH_BYTES > shortlist::RESULT_OFFSET);
    const XF_REL: usize = shortlist::MASS_SCRATCH_BYTES - shortlist::RESULT_OFFSET;
    const COMBINED_WITH_XF: usize = XF_REL + 4;
    if buf.len() > XF_REL {
        return Err(EngError::BadRequest(format!(
            "device shortlist readback of {} bytes exceeds {XF_REL}-byte span",
            buf.len()
        )));
    }
    ctx.copy_device_nonoverlapping(
        stream,
        xf_range,
        scratch.slice(shortlist::MASS_SCRATCH_BYTES, 4)?,
    )?;
    let mut combined = [0u8; COMBINED_WITH_XF];
    scratch.buffer().read_at(
        stream,
        scratch.offset() + shortlist::RESULT_OFFSET,
        &mut combined,
    )?;
    if u32::from_ne_bytes(
        combined[XF_REL..COMBINED_WITH_XF]
            .try_into()
            .expect("xf flag word"),
    ) != 0
    {
        return Err(EngError::BadRequest(
            "cuda shortlist head: weight matrix contains non-finite values".to_owned(),
        ));
    }
    buf.copy_from_slice(&combined[..buf.len()]);
    Ok(())
}

/// Draws one token from a device logits range using the host-equal shortlist (`top_k` 1..=20,
/// 176-byte readback). Alternatively uses the shortlist plus softmax-mass certificate
/// (`top_k == 0`, 240-byte readback unfused or 184-byte readback with
/// `FIFI_CUDA_SHORTLIST_FUSE_MASS=1`). That path reads the full logits range only after the
/// certificate declines.
pub(crate) fn sample_shortlist_range(
    ctx: &CudaContext,
    stream: &DeviceStream,
    logits: DeviceRange<'_>,
    scratch: DeviceRange<'_>,
    sampler: &mut Sampler,
    sampler_vocab: usize,
) -> Result<u32, EngError> {
    sample_shortlist_range_with_xf(ctx, stream, logits, scratch, sampler, sampler_vocab, None)
}

/// Same as [`sample_shortlist_range`], coalescing an optional 4-byte `xf` non-finite flag copy
/// into the single shortlist D2H readback so callers skip a separate pre-shortlist sync.
/// For `Some(xf)`, `scratch` holds at least `shortlist::MASS_SCRATCH_BYTES + 4` bytes.
pub(crate) fn sample_shortlist_range_with_xf(
    ctx: &CudaContext,
    stream: &DeviceStream,
    logits: DeviceRange<'_>,
    scratch: DeviceRange<'_>,
    sampler: &mut Sampler,
    sampler_vocab: usize,
    xf: Option<DeviceRange<'_>>,
) -> Result<u32, EngError> {
    let logits_bytes = sampler_vocab
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| EngError::BadRequest("device shortlist vocabulary overflows".to_owned()))?;
    if sampler_vocab == 0 || logits_bytes > logits.bytes() {
        return Err(EngError::BadRequest(format!(
            "device shortlist vocabulary {sampler_vocab} is outside 1..={}",
            logits.bytes() / size_of::<f32>()
        )));
    }
    let logits_range = logits.slice(0, logits_bytes)?;
    if sampler.open_draw_on_device() && shortlist_fuse_mass_enabled() {
        let inv_temperature = (1.0 / sampler.params().temperature()) as f32;
        ctx.shortlist_with_mass(
            stream,
            ShortlistMassCall {
                k: shortlist::K,
                logits: logits_range,
                scratch: scratch.slice(0, shortlist::MASS_SCRATCH_BYTES)?,
                n: sampler_vocab,
                inv_temperature,
            },
        )?;
        const _: () =
            assert!(shortlist::RESULT_OFFSET + shortlist::RESULT_BYTES == shortlist::MASS_OFFSET);
        const COMBINED_FUSED: usize = shortlist::RESULT_BYTES + size_of::<f64>();
        let mut buf = [0u8; COMBINED_FUSED];
        read_shortlist_with_xf(ctx, stream, scratch, &mut buf, xf)?;
        let candidates = decode_shortlist(&buf[..shortlist::RESULT_BYTES], sampler_vocab)?;
        let mass = f64::from_le_bytes(
            buf[shortlist::RESULT_BYTES..]
                .try_into()
                .expect("fused mass word"),
        );
        return sampler.sample_open_shortlist(&candidates, sampler_vocab, mass, || {
            read_logits_range(stream, logits, sampler_vocab)
        });
    }
    ctx.shortlist(
        stream,
        ShortlistCall {
            k: shortlist::K,
            logits: logits_range,
            scratch: scratch.slice(0, shortlist::SCRATCH_BYTES)?,
            n: sampler_vocab,
        },
    )?;
    if sampler.open_draw_on_device() {
        let inv_temperature = (1.0 / sampler.params().temperature()) as f32;
        ctx.shortlist_mass(
            stream,
            ShortlistMassCall {
                k: shortlist::K,
                logits: logits_range,
                scratch: scratch.slice(0, shortlist::MASS_SCRATCH_BYTES)?,
                n: sampler_vocab,
                inv_temperature,
            },
        )?;
        // Final shortlist record (RESULT_BYTES) and MASS_PARTS f64 partials sit contiguously.
        const _: () =
            assert!(shortlist::RESULT_OFFSET + shortlist::RESULT_BYTES == shortlist::MASS_OFFSET);
        const COMBINED: usize = shortlist::RESULT_BYTES + shortlist::MASS_PARTS * 8;
        let mut buf = [0u8; COMBINED];
        read_shortlist_with_xf(ctx, stream, scratch, &mut buf, xf)?;
        let candidates = decode_shortlist(&buf[..shortlist::RESULT_BYTES], sampler_vocab)?;
        let mass: f64 = buf[shortlist::RESULT_BYTES..]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|part| f64::from_le_bytes(*part))
            .sum();
        return sampler.sample_open_shortlist(&candidates, sampler_vocab, mass, || {
            read_logits_range(stream, logits, sampler_vocab)
        });
    }
    let mut buf = [0u8; shortlist::RESULT_BYTES];
    read_shortlist_with_xf(ctx, stream, scratch, &mut buf, xf)?;
    let candidates = decode_shortlist(&buf, sampler_vocab)?;
    sampler.sample_shortlist(&candidates, sampler_vocab)
}

fn decode_shortlist_masked(bytes: &[u8], vocab: usize) -> Result<Vec<(u32, f32)>, EngError> {
    if bytes.len() < shortlist::RESULT_BYTES {
        return Err(EngError::Backend {
            operation: "sample",
            message: "masked shortlist readback buffer is truncated".to_owned(),
        });
    }
    if bytes[160..164] != [0; 4] {
        return Err(EngError::Backend {
            operation: "sample",
            message: "device shortlist found non-finite logits".to_owned(),
        });
    }
    let mut out = Vec::with_capacity(vocab.min(shortlist::K));
    let mut ended = false;
    for entry in bytes[..vocab.min(shortlist::K) * 8].as_chunks::<8>().0 {
        let id = u32::from_le_bytes(entry[4..8].try_into().expect("candidate id word"));
        let logit = f32::from_le_bytes(entry[..4].try_into().expect("candidate logit word"));
        if id == u32::MAX {
            ended = true;
        } else if ended {
            return Err(EngError::Backend {
                operation: "sample",
                message: "masked shortlist had a candidate after an empty slot".to_owned(),
            });
        } else {
            out.push((id, logit));
        }
    }
    Ok(out)
}

/// Draws one token from a device logits range under an active grammar `bitmask`. Uploads only
/// `ceil(vocab/32) * 4` bytes of bitmask (H2D). Reads back 176 bytes (constrained greedy
/// or `top_k` 1..=20) or 240 bytes (open-vocabulary `top_k == 0`). That open-vocabulary path reads
/// the full logits range only for >= 20 allowed tokens after the certificate declines.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_shortlist_masked_range(
    ctx: &CudaContext,
    stream: &DeviceStream,
    logits: DeviceRange<'_>,
    scratch: DeviceRange<'_>,
    mask_buf: DeviceRange<'_>,
    bitmask: &LogitBitmask,
    sampler: &mut Sampler,
    sampler_vocab: usize,
) -> Result<u32, EngError> {
    sample_shortlist_masked_range_with_xf(
        ctx,
        stream,
        logits,
        scratch,
        mask_buf,
        bitmask,
        sampler,
        sampler_vocab,
        None,
    )
}

/// Same as [`sample_shortlist_masked_range`], coalescing an optional 4-byte `xf` non-finite flag
/// copy into the single masked shortlist D2H readback.
/// For `Some(xf)`, `scratch` holds at least `shortlist::MASS_SCRATCH_BYTES + 4` bytes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_shortlist_masked_range_with_xf(
    ctx: &CudaContext,
    stream: &DeviceStream,
    logits: DeviceRange<'_>,
    scratch: DeviceRange<'_>,
    mask_buf: DeviceRange<'_>,
    bitmask: &LogitBitmask,
    sampler: &mut Sampler,
    sampler_vocab: usize,
    xf: Option<DeviceRange<'_>>,
) -> Result<u32, EngError> {
    let geom = plan_geometry(1, sampler_vocab)?;
    if bitmask.vocab < sampler_vocab || bitmask.as_words().len() < geom.mask_words {
        return Err(EngError::BadRequest(format!(
            "logit bitmask covers {} tokens ({} words), but vocab {sampler_vocab} needs {} words",
            bitmask.vocab,
            bitmask.as_words().len(),
            geom.mask_words
        )));
    }
    if geom.logits_bytes > logits.bytes() {
        return Err(EngError::BadRequest(format!(
            "device masked shortlist vocabulary {sampler_vocab} exceeds buffer of {} values",
            logits.bytes() / size_of::<f32>()
        )));
    }
    let logits_range = logits.slice(0, geom.logits_bytes)?;
    let mask_range = mask_buf.slice(0, geom.mask_bytes)?;
    let mask_bytes = bitmask_word_bytes(&bitmask.as_words()[..geom.mask_words]);
    mask_buf
        .buffer()
        .write_at_enqueue(stream, mask_buf.offset(), &mask_bytes)?;
    if !sampler.is_greedy() && sampler.params().top_k() == 0 && shortlist_fuse_mass_enabled() {
        let inv_temperature = (1.0 / sampler.params().temperature()) as f32;
        ctx.shortlist_masked_with_mass(
            stream,
            ShortlistMassMaskedCall {
                k: shortlist::K,
                logits: logits_range,
                bitmask: mask_range,
                scratch: scratch.slice(0, shortlist::MASS_SCRATCH_BYTES)?,
                n: sampler_vocab,
                inv_temperature,
            },
        )?;
        const _: () =
            assert!(shortlist::RESULT_OFFSET + shortlist::RESULT_BYTES == shortlist::MASS_OFFSET);
        const COMBINED_FUSED: usize = shortlist::RESULT_BYTES + size_of::<f64>();
        let mut buf = [0u8; COMBINED_FUSED];
        read_shortlist_with_xf(ctx, stream, scratch, &mut buf, xf)?;
        let candidates = decode_shortlist_masked(&buf[..shortlist::RESULT_BYTES], sampler_vocab)?;
        let mass = f64::from_le_bytes(
            buf[shortlist::RESULT_BYTES..]
                .try_into()
                .expect("fused mass word"),
        );
        return sampler.sample_open_shortlist_masked(
            &candidates,
            sampler_vocab,
            mass,
            bitmask,
            || read_logits_range(stream, logits, sampler_vocab),
        );
    }
    ctx.shortlist_masked(
        stream,
        ShortlistMaskedCall {
            k: shortlist::K,
            logits: logits_range,
            bitmask: mask_range,
            scratch: scratch.slice(0, shortlist::SCRATCH_BYTES)?,
            n: sampler_vocab,
        },
    )?;
    if !sampler.is_greedy() && sampler.params().top_k() == 0 {
        let inv_temperature = (1.0 / sampler.params().temperature()) as f32;
        ctx.shortlist_mass_masked(
            stream,
            ShortlistMassMaskedCall {
                k: shortlist::K,
                logits: logits_range,
                bitmask: mask_range,
                scratch: scratch.slice(0, shortlist::MASS_SCRATCH_BYTES)?,
                n: sampler_vocab,
                inv_temperature,
            },
        )?;
        const COMBINED: usize = shortlist::RESULT_BYTES + shortlist::MASS_PARTS * 8;
        let mut buf = [0u8; COMBINED];
        read_shortlist_with_xf(ctx, stream, scratch, &mut buf, xf)?;
        let candidates = decode_shortlist_masked(&buf[..shortlist::RESULT_BYTES], sampler_vocab)?;
        let mass: f64 = buf[shortlist::RESULT_BYTES..]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|part| f64::from_le_bytes(*part))
            .sum();
        return sampler.sample_open_shortlist_masked(
            &candidates,
            sampler_vocab,
            mass,
            bitmask,
            || read_logits_range(stream, logits, sampler_vocab),
        );
    }
    let mut buf = [0u8; shortlist::RESULT_BYTES];
    read_shortlist_with_xf(ctx, stream, scratch, &mut buf, xf)?;
    let candidates = decode_shortlist_masked(&buf, sampler_vocab)?;
    sampler.sample_shortlist_masked(&candidates, sampler_vocab)
}

/// Draws one token from the logits row already on the device under an active grammar `bitmask`.
/// Uploads only `ceil(vocab/32) * 4` bytes of bitmask (H2D). Reads back 176 bytes (constrained
/// greedy or `top_k` 1..=20) or 240 bytes (open-vocabulary `top_k == 0`). That open-vocabulary
/// path reads the full logits row only for >= 20 allowed tokens after the certificate declines.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_shortlist_masked(
    ctx: &CudaContext,
    stream: &DeviceStream,
    logits: &DeviceBuffer,
    scratch: &DeviceBuffer,
    mask_buf: &DeviceBuffer,
    bitmask: &LogitBitmask,
    sampler: &mut Sampler,
    sampler_vocab: usize,
) -> Result<u32, EngError> {
    sample_shortlist_masked_range(
        ctx,
        stream,
        logits.range(0, logits.bytes())?,
        scratch.range(0, scratch.bytes())?,
        mask_buf.range(0, mask_buf.bytes())?,
        bitmask,
        sampler,
        sampler_vocab,
    )
}

/// Serializes packed `u32` logit-mask words as little-endian bytes for device upload.
pub(crate) fn bitmask_word_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(words));
    for &word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

/// Uploads `bitmask` into `mask_buf` on `stream` and queues the in-place GPU logit masking
/// kernel over the first `vocab` f32 values of `logits` before on-device `argmax` or `shortlist`.
#[allow(
    dead_code,
    reason = "staged for CUDA step families adopting on-device grammar masking"
)]
pub(crate) fn apply_logit_bitmask(
    ctx: &CudaContext,
    stream: &DeviceStream,
    logits: &DeviceBuffer,
    mask_buf: &DeviceBuffer,
    bitmask: &LogitBitmask,
    vocab: usize,
) -> Result<(), EngError> {
    let geom = plan_geometry(1, vocab)?;
    if bitmask.vocab < vocab || bitmask.as_words().len() < geom.mask_words {
        return Err(EngError::BadRequest(format!(
            "logit bitmask covers {} tokens ({} words), but vocab {vocab} needs {} words",
            bitmask.vocab,
            bitmask.as_words().len(),
            geom.mask_words
        )));
    }
    if std::ptr::eq(logits, mask_buf) {
        return Err(EngError::BadRequest(
            "logit mask logits and bitmask buffers must be distinct".to_owned(),
        ));
    }
    let logits_range = logits.range(0, geom.logits_bytes)?;
    let mask_range = mask_buf.range(0, geom.mask_bytes)?;
    let bytes = bitmask_word_bytes(&bitmask.as_words()[..geom.mask_words]);
    mask_buf.write_at_enqueue(stream, 0, &bytes)?;
    ctx.logit_mask(
        stream,
        LogitMaskCall {
            logits: logits_range,
            bitmask: mask_range,
            rows: 1,
            vocab,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::sampler::SamplingParams;

    #[test]
    fn streaming_requires_native_embedding_matrix_in_file_order() {
        use crate::weights::GgufType;
        let dims = [512, 13];
        for kind in [GgufType::Q4K, GgufType::Q6K, GgufType::Q80] {
            assert!(streamable_embedding(kind, &dims, 13, 512));
            assert!(!streamable_embedding(kind, &dims, 512, 13));
            assert!(!streamable_embedding(kind, &[512, 13, 1], 13, 512));
            assert!(!streamable_embedding(kind, &[512], 13, 512));
        }
        for kind in [GgufType::F16, GgufType::Bf16, GgufType::F32] {
            assert!(!streamable_embedding(kind, &dims, 13, 512));
        }
    }

    #[test]
    fn can_shortlist_sample_gates_bounded_open_and_special_samplers() {
        let greedy = Sampler::greedy();
        assert!(!can_shortlist_sample(&greedy));

        let k1 = Sampler::new(SamplingParams::new(0.8, 0.9, 1).unwrap(), 1);
        assert!(can_shortlist_sample(&k1));
        let k20 = Sampler::new(SamplingParams::new(0.8, 0.9, 20).unwrap(), 1);
        assert!(can_shortlist_sample(&k20));
        let k21 = Sampler::new(SamplingParams::new(0.8, 0.9, 21).unwrap(), 1);
        assert!(!can_shortlist_sample(&k21));

        let open = Sampler::new(SamplingParams::new(0.8, 0.95, 0).unwrap(), 1);
        assert!(can_shortlist_sample(&open));
        let open_p0 = Sampler::new(SamplingParams::new(0.8, 0.0, 0).unwrap(), 1);
        assert!(can_shortlist_sample(&open_p0));

        // Tiny temperature whose f32 reciprocal overflows to +inf cannot run shortlist_mass,
        // while bounded top_k <= 20 computes softmax in f64 on host and remains eligible.
        let open_tiny_t = Sampler::new(SamplingParams::new(1e-45, 0.95, 0).unwrap(), 1);
        assert!(!can_shortlist_sample(&open_tiny_t));
        let bounded_tiny_t = Sampler::new(SamplingParams::new(1e-45, 0.95, 10).unwrap(), 1);
        assert!(can_shortlist_sample(&bounded_tiny_t));

        let mut captured = Sampler::new(SamplingParams::new(0.8, 0.9, 10).unwrap(), 1);
        let _cap = captured.arm_capture(4);
        assert!(!can_shortlist_sample(&captured));
    }

    #[test]
    fn decode_shortlist_validates_bounds_finiteness_and_layout() {
        let short = [0u8; shortlist::RESULT_BYTES - 1];
        assert!(matches!(
            decode_shortlist(&short, 5),
            Err(EngError::Backend {
                operation: "sample",
                ..
            })
        ));

        let mut bad = [0u8; shortlist::RESULT_BYTES];
        bad[160..164].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            decode_shortlist(&bad, 5),
            Err(EngError::Backend {
                operation: "sample",
                ..
            })
        ));

        let mut ok = [0u8; shortlist::RESULT_BYTES];
        let entries = [(42u32, 3.25f32), (7, -1.5), (99, 0.0)];
        for (i, &(id, logit)) in entries.iter().enumerate() {
            ok[i * 8..i * 8 + 4].copy_from_slice(&logit.to_le_bytes());
            ok[i * 8 + 4..i * 8 + 8].copy_from_slice(&id.to_le_bytes());
        }
        assert_eq!(decode_shortlist(&ok, 2).unwrap(), entries[..2]);
        assert_eq!(decode_shortlist(&ok, 3).unwrap(), entries);
    }

    #[test]
    fn bitmask_word_bytes_encodes_little_endian_words() {
        assert!(bitmask_word_bytes(&[]).is_empty());
        assert_eq!(
            bitmask_word_bytes(&[0x0102_0304, 0xaabb_ccdd]),
            vec![0x04, 0x03, 0x02, 0x01, 0xdd, 0xcc, 0xbb, 0xaa]
        );
        let mut mask = LogitBitmask::empty(35);
        mask.set(0, true);
        mask.set(31, true);
        mask.set(33, true);
        assert_eq!(
            bitmask_word_bytes(mask.as_words()),
            vec![0x01, 0x00, 0x00, 0x80, 0x02, 0x00, 0x00, 0x00]
        );
    }

    #[test]
    fn apply_logit_bitmask_matches_host_reference_and_rejects_bad_args() {
        if !crate::kernels::cuda::device_present(
            "apply_logit_bitmask_matches_host_reference_and_rejects_bad_args",
        ) {
            return;
        }
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let vocab = 37usize;
        let mask_words = LogitBitmask::word_count(vocab);
        let initial: Vec<f32> = (0..vocab).map(|i| (i as f32) * 0.25 - 4.0).collect();
        let logits_buf = ctx.upload(&f32_bytes(&initial)).expect("upload logits");
        let mask_buf = ctx.allocate(mask_words * 4).expect("alloc mask");

        let mut bitmask = LogitBitmask::empty(vocab);
        for tok in [0u32, 5, 31, 32, 36] {
            bitmask.set(tok, true);
        }

        // Reject vocab == 0, undersized bitmask, and aliased buffers before touching logits.
        assert!(matches!(
            apply_logit_bitmask(&ctx, &stream, &logits_buf, &mask_buf, &bitmask, 0),
            Err(EngError::BadRequest(_))
        ));
        let short_mask = LogitBitmask::all_allowed(vocab - 1);
        assert!(matches!(
            apply_logit_bitmask(&ctx, &stream, &logits_buf, &mask_buf, &short_mask, vocab),
            Err(EngError::BadRequest(_))
        ));
        assert!(matches!(
            apply_logit_bitmask(&ctx, &stream, &logits_buf, &logits_buf, &bitmask, vocab),
            Err(EngError::BadRequest(_))
        ));

        apply_logit_bitmask(&ctx, &stream, &logits_buf, &mask_buf, &bitmask, vocab)
            .expect("apply_logit_bitmask");
        let got = read_logits_row(&stream, &logits_buf, vocab).expect("read logits");
        let mut expected = initial;
        bitmask.apply_to_logits(&mut expected);
        for (idx, (&a, &b)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "idx={idx}: got {a:?} vs {b:?}");
        }
    }

    #[test]
    fn merge_sharded_shortlists_sorts_ties_drops_padding_and_rejects_bad_inputs() {
        let s0 = vec![(0u32, 3.0f32), (2, 3.0), (5, 1.0)];
        let s1 = vec![(1u32, 4.5f32), (0, 3.0), (4, 9.0)];
        // vocab=10 drops shard-1 local 4 (global 10 >= 10). Ties (including +0.0/-0.0) keep ascending global id.
        let got = merge_sharded_shortlists([(0, s0), (6, s1)], 10, 4).expect("merge");
        assert_eq!(got, vec![(7, 4.5), (0, 3.0), (2, 3.0), (6, 3.0)]);
        let z = merge_sharded_shortlists([(0, vec![(1, -0.0f32)]), (2, vec![(0, 0.0f32)])], 4, 2)
            .expect("signed zero tie");
        assert_eq!(z.iter().map(|&(id, _)| id).collect::<Vec<_>>(), vec![1, 2]);

        // Non-finite logit rejected.
        assert!(matches!(
            merge_sharded_shortlists([(0, vec![(0, f32::NAN)])], 4, 4),
            Err(EngError::Backend {
                operation: "sample",
                ..
            })
        ));
        // Duplicate global token id rejected.
        assert!(matches!(
            merge_sharded_shortlists([(0, vec![(3, 1.0)]), (2, vec![(1, 2.0)])], 8, 4),
            Err(EngError::BadRequest(_))
        ));
        // Empty visible result after dropping padding rejected.
        assert!(matches!(
            merge_sharded_shortlists([(4, vec![(0, 1.0)])], 4, 4),
            Err(EngError::Backend {
                operation: "sample",
                ..
            })
        ));
    }

    #[test]
    fn combine_sharded_masses_matches_full_row_f64_reference() {
        let row = [1.2_f32, -0.5, 3.8, 0.4, 2.1, -2.0, 3.8, 1.9];
        let temp = 0.7_f32;
        let inv_t = 1.0_f32 / temp;
        let shard0 = &row[..3];
        let shard1 = &row[3..];
        let shard_stats = |s: &[f32]| -> (f32, f64) {
            let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = s.iter().map(|&x| f64::from(((x - m) * inv_t).exp())).sum();
            (m, sum)
        };
        let s0 = shard_stats(shard0);
        let s1 = shard_stats(shard1);
        let gmax = s0.0.max(s1.0);
        let combined = combine_sharded_masses(&[s0, s1], gmax, inv_t).expect("combine");
        let expected: f64 = row
            .iter()
            .map(|&x| ((f64::from(x) - f64::from(gmax)) * f64::from(inv_t)).exp())
            .sum();
        assert!(
            (combined - expected).abs() <= 1e-6 * expected,
            "combined={combined} expected={expected}"
        );
        // Reject shard max strictly above global max and non-positive inverse temperature.
        assert!(matches!(
            combine_sharded_masses(&[(4.0, 1.0)], 3.0, inv_t),
            Err(EngError::Backend {
                operation: "sample",
                ..
            })
        ));
        assert!(matches!(
            combine_sharded_masses(&[(1.0, 1.0)], 1.0, 0.0),
            Err(EngError::BadRequest(_))
        ));
    }

    #[test]
    fn can_sharded_shortlist_sample_rejects_pre_trigger_lazy_grammar() {
        use crate::family::sampler::SamplingParams;
        use crate::tokenizer::lazy_grammar::{
            AllowedTokenSet, LazyGrammarConfig, LazyGrammarController,
        };
        let params = SamplingParams::new(0.8, 1.0, 8).expect("top_k=8 params");
        let unconstrained = Sampler::new(params, 1);
        assert!(can_sharded_shortlist_sample(&unconstrained, 16, 16));
        let ctrl = LazyGrammarController::new(
            LazyGrammarConfig::new(16, 16, vec![0, 1]),
            AllowedTokenSet::new(vec![2], vec![]),
        )
        .into_boxed();
        let constrained = Sampler::new(params, 1).with_lazy_grammar(ctrl);
        assert!(constrained.is_constrained());
        assert!(!constrained.is_grammar_mask_active());
        assert!(!can_sharded_shortlist_sample(&constrained, 16, 16));
    }
}
