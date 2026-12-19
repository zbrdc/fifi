//! Real-checkpoint composed serial-versus-pooled parity. Test-only: no serving default,
//! arithmetic, dispatcher, precision, tolerance, or qualified width is changed here.
//!
//! "Complete" means every byte of the canonical session snapshot, compared whole and reported
//! per region, at every boundary from the end of prefill through the last decode step, for each
//! row of a ten-row pooled window against the same prompt run alone.
//!
//! Three limits of the claim. The prompts are synthetic token ids: the official tokenizer
//! supplies the sampler's vocabulary width and never tokenizes. Logits are not compared; greedy
//! token ids and state are. The shape is fixed at ten rows, four decode steps and context 64,
//! with no eviction, pool growth, reclaim, cancellation or early finish.
//!
//! One comparison holds by construction: every reference reset takes the full-zero path
//! (`resume::reset_full_zero`), so the open indexer block is zero on both sides.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use sha2::{Digest, Sha256};

use super::super::{
    driver::{FlashDeviceStep, TokenDriver, TokenFeeds},
    executor::CudaRules,
    resume,
    staged_device::GgufCardDevice,
    staged_moe::{GgufMoeOwner, GgufStep},
};
use super::{GgufExecutor, GgufSession, cuda_rules, driver_shape};
use crate::eval::corpus::sha256_hex;
use crate::family::{
    executor::{ExecutorOps, GenerationState},
    project::cuda::CudaProjector,
    qwen::flash_next::load::gguf::{
        GgufModel, staged_trunk::GgufTrunk, token_feed::GgufTokenFeeds,
    },
    sampler::Sampler,
    session::StoreLimits,
    step::{
        EXACT_BATCH_ROWS,
        pooled_host::{PooledDeviceStep, finish_pooled_step_host},
        snapshot::{HOST_PLE_HEADER_BYTES, PartKind, StateSnapshot, unpack_host_ple_tail},
    },
};
use crate::{
    family::{decode_step::flash_runtime::ple_threads, step::layout::QsaIndexFormat},
    kernels::cuda::{CudaContext, DeviceStream},
    tokenizer::IncrementalDecoder,
};

#[derive(serde::Deserialize)]
struct ComposedWorkload {
    name: String,
    context: usize,
    decode_steps: usize,
    rows: Vec<ComposedRow>,
}

#[derive(serde::Deserialize)]
struct ComposedRow {
    prompt_ids: Vec<u32>,
}

struct RealExecutor {
    exec: GgufExecutor,
    first: GgufSession,
    ctx: &'static CudaContext,
    host_tail_bytes: usize,
}

fn token_sha256(tokens: &[u32]) -> String {
    let mut hash = Sha256::new();
    for token in tokens {
        hash.update(token.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

/// The production assembly (`gguf_start::make`) without its phase clock, with token feeds built
/// without read-ahead, and without a resource ledger. Both sides are built here, so the
/// comparison is like for like; none of those three is exercised.
fn build_real(
    model: GgufModel,
    index_format: QsaIndexFormat,
    positions: usize,
    max_seqs: usize,
    rules: &CudaRules,
) -> RealExecutor {
    let projector: &'static CudaProjector =
        Box::leak(Box::new(CudaProjector::new().expect("the real model card")));
    let ctx = projector.context();
    let stream: &'static DeviceStream = Box::leak(Box::new(ctx.stream().expect("a stream")));
    let model: &'static GgufModel = Box::leak(Box::new(model));
    let shape = model.config().model_shape().expect("the real model shape");
    let layers = model.config().layers();
    let trunk: &'static GgufTrunk<'static> = Box::leak(Box::new(
        GgufTrunk::upload_with_final(model, ctx, stream, 0..layers).expect("the real trunk"),
    ));
    let step_rows = crate::family::step::qualified_direct_rows(max_seqs);
    let step =
        GgufStep::new_with_rows_index(ctx, stream, trunk, positions, step_rows, index_format)
            .expect("the real decode step");
    let owner = GgufMoeOwner::new(&step, shape.moe.top_k() + 1).expect("the real expert owner");
    let ngram = Box::leak(Box::new(model.ngram().expect("the real n-gram table")));
    let feeds = GgufTokenFeeds::without_read_ahead(model, ngram, ple_threads())
        .expect("the real token feed");
    let host_tail_bytes = feeds
        .ple_state()
        .map(|(_, ring)| {
            crate::family::step::snapshot::host_ple_tail_bytes(ring.len())
                .expect("the real host PLE tail size")
        })
        .expect("the real model has host PLE state");
    let driver = TokenDriver::new(
        GgufCardDevice::new(step, owner),
        feeds,
        driver_shape(&shape, layers, positions, rules.sampler_vocab),
    )
    .expect("the real token driver");
    let device = FlashDeviceStep::new(driver).expect("the real pooled device adapter");
    let snapshot_shape = device.snapshot_shape();
    let (exec, first) = finish_pooled_step_host(
        device,
        rules.eos.to_vec(),
        rules.sampler_vocab,
        1,
        max_seqs,
        true,
        snapshot_shape,
        StoreLimits::NONE,
        None,
        None,
    )
    .expect("the real executor");
    RealExecutor {
        exec,
        first,
        ctx,
        host_tail_bytes,
    }
}

/// Never reached: every row decodes exactly the workload's four steps. The ceiling only stops a
/// runaway loop from generating on its own.
const RUNAWAY_TOKEN_CEILING: u32 = 64;

fn generation(tokenizer: &crate::tokenizer::Tokenizer) -> GenerationState {
    GenerationState::with_sampler(IncrementalDecoder::new(tokenizer), Sampler::greedy())
        .with_max_tokens(RUNAWAY_TOKEN_CEILING)
}

fn run_serial(
    exec: &mut GgufExecutor,
    session: &mut GgufSession,
    tokenizer: &crate::tokenizer::Tokenizer,
    prompt: &[u32],
    steps: usize,
) -> (Vec<u32>, StateSnapshot) {
    resume::reset_full_zero(exec, session).expect("full-zero fresh reset");
    exec.prefill(session, prompt).expect("serial real prefill");
    let mut generation_state = generation(tokenizer);
    let mut tokens = Vec::with_capacity(steps);
    for step in 0..steps {
        let batch = exec
            .decode(session, &mut generation_state)
            .expect("serial real decode");
        assert!(
            batch.finish.is_none(),
            "serial row finished early at step {step}"
        );
        assert_eq!(batch.tokens.len(), 1, "serial step {step} token count");
        tokens.extend(batch.tokens);
    }
    let snapshot = exec
        .export_session_snapshot(session)
        .expect("export serial real state")
        .expect("Flash-Next full snapshot support");
    let repeat = exec
        .export_session_snapshot(session)
        .expect("repeat serial real state export")
        .expect("Flash-Next full snapshot support");
    assert_eq!(repeat.fed(), snapshot.fed());
    assert_eq!(repeat.first_stored_rows(), snapshot.first_stored_rows());
    assert!(repeat.shape().same_layout(snapshot.shape()));
    assert_eq!(
        repeat.buffer(),
        snapshot.buffer(),
        "serial export changed bytes"
    );
    // DecodeSession::prefill feeds prompt[..len-1] and keeps the last prompt token pending.
    assert_eq!(
        snapshot.fed(),
        prompt.len() + steps - 1,
        "serial fed position"
    );
    (tokens, snapshot)
}

fn export_pooled(exec: &mut GgufExecutor, session: &mut GgufSession) -> StateSnapshot {
    let snapshot = exec
        .export_session_snapshot(session)
        .expect("export pooled real state")
        .expect("Flash-Next full snapshot support");
    let repeat = exec
        .export_session_snapshot(session)
        .expect("repeat pooled real state export")
        .expect("Flash-Next full snapshot support");
    assert_eq!(repeat.fed(), snapshot.fed());
    assert_eq!(repeat.first_stored_rows(), snapshot.first_stored_rows());
    assert!(repeat.shape().same_layout(snapshot.shape()));
    assert_eq!(
        repeat.buffer(),
        snapshot.buffer(),
        "pooled export changed bytes"
    );
    snapshot
}

#[derive(Default)]
struct RegionTotal {
    regions: usize,
    bytes: usize,
    nonzero_bytes: usize,
    hash: Sha256,
}

fn region_report(snapshot: &StateSnapshot, host_tail_bytes: usize) -> serde_json::Value {
    let fed = snapshot.fed();
    let parts = snapshot.shape().parts(fed).expect("real snapshot regions");
    let buffer = snapshot.buffer();
    let mut totals: BTreeMap<String, RegionTotal> = BTreeMap::new();
    let mut offset = 0usize;
    let mut extra_fixed = None;
    for part in parts {
        let end = offset
            .checked_add(part.bytes)
            .expect("region offset overflow");
        assert!(end <= buffer.len(), "region exceeds snapshot buffer");
        let bytes = &buffer[offset..end];
        let label = format!("{:?}", part.kind);
        let total = totals.entry(label).or_default();
        total.regions += 1;
        total.bytes += bytes.len();
        total.nonzero_bytes += bytes.iter().filter(|&&byte| byte != 0).count();
        total.hash.update(bytes);
        if part.kind == PartKind::ExtraFixed {
            assert!(extra_fixed.is_none(), "duplicate ExtraFixed region");
            extra_fixed = Some((offset, end));
        }
        offset = end;
    }
    assert_eq!(
        offset,
        buffer.len(),
        "snapshot regions cover the whole buffer"
    );
    for required in ["Ring", "Record", "ExtraFixed", "IndexKeys"] {
        let total = totals
            .get(required)
            .unwrap_or_else(|| panic!("missing real snapshot region {required}"));
        assert!(
            total.regions > 0 && total.bytes > 0,
            "empty region {required}"
        );
        assert!(
            total.nonzero_bytes > 0,
            "zero region {required} at fed {fed}"
        );
    }
    assert!(
        ["Keys", "Values", "WindowKeys", "WindowValues"]
            .iter()
            .any(|kind| totals
                .get(*kind)
                .is_some_and(|total| total.bytes > 0 && total.nonzero_bytes > 0)),
        "real attention K/V regions are empty at fed {fed}"
    );
    let parts_json: serde_json::Map<String, serde_json::Value> = totals
        .into_iter()
        .map(|(kind, total)| {
            (
                kind,
                serde_json::json!({
                    "regions": total.regions,
                    "bytes": total.bytes,
                    "nonzero_bytes": total.nonzero_bytes,
                    "sha256": format!("{:x}", total.hash.finalize()),
                }),
            )
        })
        .collect();
    let (extra_start, extra_end) = extra_fixed.expect("ExtraFixed region");
    assert!(host_tail_bytes > 0, "host PLE tail must be nonempty");
    assert!(
        extra_end - extra_start > host_tail_bytes,
        "device QSA/PLE ExtraFixed prefix must be nonempty"
    );
    let tail_start = extra_end - host_tail_bytes;
    let device_extra = &buffer[extra_start..tail_start];
    assert!(
        device_extra.iter().any(|&byte| byte != 0),
        "device QSA/PLE ExtraFixed prefix is zero at fed {fed}"
    );
    let tail = &buffer[tail_start..extra_end];
    assert!(tail.iter().any(|&byte| byte != 0), "host PLE tail is zero");
    assert!(host_tail_bytes >= HOST_PLE_HEADER_BYTES);
    assert_eq!((host_tail_bytes - HOST_PLE_HEADER_BYTES) % 4, 0);
    let ring_len = (host_tail_bytes - HOST_PLE_HEADER_BYTES) / std::mem::size_of::<f32>();
    let (history, ring) = unpack_host_ple_tail(tail, ring_len).expect("valid real host PLE tail");
    assert!(
        !history.is_empty(),
        "host PLE history is empty at fed {fed}"
    );
    assert!(
        ring.iter().any(|value| value.to_bits() != 0),
        "host PLE ring is zero"
    );
    serde_json::json!({
        "parts": parts_json,
        "device_extra_fixed_qsa_ple": {
            "offset": extra_start,
            "bytes": device_extra.len(),
            "nonzero_bytes": device_extra.iter().filter(|&&byte| byte != 0).count(),
            "sha256": sha256_hex(device_extra),
        },
        "host_ple_tail": {
            "offset": tail_start,
            "bytes": tail.len(),
            "nonzero_bytes": tail.iter().filter(|&&byte| byte != 0).count(),
            "history_tokens": history,
            "ring_nonzero_values": ring.iter().filter(|value| value.to_bits() != 0).count(),
            "sha256": sha256_hex(tail),
        },
    })
}

/// One row's evidence at one boundary, serial against pooled.
struct Boundary<'a> {
    row: usize,
    boundary: usize,
    expected_fed: usize,
    serial_tokens: &'a [u32],
    pooled_tokens: &'a [u32],
    serial: &'a StateSnapshot,
    pooled: &'a StateSnapshot,
    host_tail_bytes: usize,
    diagnostic_dir: &'a Path,
}

/// Compares one boundary. The `*_equal` fields are the external audit's contract: each is
/// `true` because the assertions above it have already held.
fn compare_boundary(b: Boundary<'_>) -> serde_json::Value {
    let Boundary {
        row,
        boundary,
        expected_fed,
        serial_tokens,
        pooled_tokens,
        serial,
        pooled,
        host_tail_bytes,
        diagnostic_dir,
    } = b;
    assert_eq!(
        serial_tokens, pooled_tokens,
        "row {row} boundary {boundary} tokens"
    );
    assert_eq!(
        serial.fed(),
        expected_fed,
        "row {row} boundary {boundary} serial fed"
    );
    assert_eq!(
        pooled.fed(),
        expected_fed,
        "row {row} boundary {boundary} pooled fed"
    );
    assert_eq!(
        serial.first_stored_rows(),
        pooled.first_stored_rows(),
        "row {row} first rows"
    );
    assert!(
        serial.shape().same_layout(pooled.shape()),
        "row {row} snapshot layout"
    );
    if serial.buffer() != pooled.buffer() {
        std::fs::create_dir_all(diagnostic_dir).expect("create composed diagnostic directory");
        let stem = diagnostic_dir.join(format!(
            "row{row}-boundary{boundary}-pid{}",
            std::process::id()
        ));
        std::fs::write(stem.with_extension("serial.bin"), serial.buffer())
            .expect("serial diagnostic");
        std::fs::write(stem.with_extension("pooled.bin"), pooled.buffer())
            .expect("pooled diagnostic");
        std::fs::write(
            stem.with_extension("shape.txt"),
            format!("{:#?}", serial.shape()),
        )
        .expect("shape diagnostic");
        let offset = serial
            .buffer()
            .iter()
            .zip(pooled.buffer())
            .position(|(a, b)| a != b);
        panic!(
            "row {row} boundary {boundary} complete snapshot mismatch: offset={offset:?} dumps={stem:?}"
        );
    }
    let pooled_regions = region_report(pooled, host_tail_bytes);
    let serial_hash = sha256_hex(serial.buffer());
    let pooled_hash = sha256_hex(pooled.buffer());
    eprintln!(
        "FLASH_NEXT_COMPOSED_ROW_OK row={row} boundary={boundary} fed={expected_fed} tokens={} snapshot_bytes={} snapshot_sha256={serial_hash}",
        serial_tokens.len(),
        serial.buffer().len()
    );
    serde_json::json!({
        "row": row,
        "boundary": boundary,
        "fed": expected_fed,
        "first_stored_rows": pooled.first_stored_rows(),
        "tokens": pooled_tokens,
        "serial_tokens_sha256": token_sha256(serial_tokens),
        "pooled_tokens_sha256": token_sha256(pooled_tokens),
        "snapshot_bytes": pooled.buffer().len(),
        "serial_snapshot_sha256": serial_hash,
        "pooled_snapshot_sha256": pooled_hash,
        "fed_equal": true,
        "first_stored_rows_equal": true,
        "layout_equal": true,
        "whole_buffer_equal": true,
        "regions": pooled_regions,
    })
}

/// One pooled decode window over every live session. Each row must still be running and must
/// yield exactly one token.
fn decode_window(
    exec: &mut GgufExecutor,
    sessions: &mut [GgufSession],
    gens: &mut [GenerationState],
    tokens: &mut [Vec<u32>],
    plan: &str,
) {
    let count = sessions.len();
    let mut row_sessions: Vec<&mut GgufSession> = sessions.iter_mut().collect();
    let mut row_gens: Vec<&mut GenerationState> = gens.iter_mut().collect();
    let rows = exec
        .decode_window(&mut row_sessions, &mut row_gens)
        .expect("ten-row real decode window");
    assert_eq!(rows.len(), count);
    eprintln!("FLASH_NEXT_COMPOSED_CHUNK_PLAN {plan}");
    for (index, row) in rows.into_iter().enumerate() {
        let batch = row.expect("real pooled row decode");
        assert!(batch.finish.is_none(), "pooled row {index} finished early");
        assert_eq!(batch.tokens.len(), 1, "pooled row {index} token count");
        tokens[index].extend(batch.tokens);
    }
}

/// The VRAM the GPU lease declares for this run: both executors of the pinned GGUF and ten
/// sessions.
const ADMISSION_BYTES: usize = 21 * 1024 * 1024 * 1024;

#[test]
#[ignore = "requires pinned Flash-Next GGUF, explicit opt-ins, 21 GiB and two CUDA adapter leases"]
fn real_gguf_composed_serial_pooled_complete_state_parity() {
    assert_eq!(
        std::env::var("INFERENCE_FLASH_NEXT_GGUF_SERVE").as_deref(),
        Ok("1"),
        "composed real execution requires explicit GGUF serving opt-in"
    );
    assert_eq!(
        std::env::var("FIFI_STEP_POOLED_SESSIONS").as_deref(),
        Ok("1"),
        "composed real execution requires explicit pooled-session opt-in"
    );
    assert!(resume::on(), "default-on prefix resume is required");
    let model_path = PathBuf::from(std::env::var_os("FIFI_FLASH_GGUF").expect("FIFI_FLASH_GGUF"));
    let workload_path = PathBuf::from(
        std::env::var_os("FIFI_FLASH_COMPOSED_WORKLOAD").expect("FIFI_FLASH_COMPOSED_WORKLOAD"),
    );
    let report_path = PathBuf::from(
        std::env::var_os("FIFI_FLASH_COMPOSED_OUT").expect("FIFI_FLASH_COMPOSED_OUT"),
    );
    let diagnostic_dir = PathBuf::from(
        std::env::var_os("FIFI_FLASH_COMPOSED_DIAG_DIR").expect("FIFI_FLASH_COMPOSED_DIAG_DIR"),
    );
    let workload_bytes = std::fs::read(&workload_path).expect("read composed workload");
    let workload: ComposedWorkload =
        serde_json::from_slice(&workload_bytes).expect("parse composed workload");
    let count = workload.rows.len();
    let steps = workload.decode_steps;
    assert_eq!(
        count, 10,
        "the qualified composed caller window is ten rows"
    );
    assert_eq!(
        steps, 4,
        "the qualified composed scope has four decode steps"
    );
    assert!(workload.rows.iter().all(|row| !row.prompt_ids.is_empty()));
    assert!(
        workload
            .rows
            .iter()
            .all(|row| row.prompt_ids.len() + steps < workload.context)
    );
    let precision = std::env::var("FIFI_QSA_INDEX_INT8").expect("explicit QSA precision");
    let index_format = QsaIndexFormat::from_env().expect("QSA index format");
    match precision.as_str() {
        "0" => assert_eq!(index_format, QsaIndexFormat::F32),
        "1" => assert_eq!(index_format, QsaIndexFormat::Int8G32),
        _ => panic!("FIFI_QSA_INDEX_INT8 must be exactly 0 or 1"),
    }
    let direct = crate::family::step::qualified_direct_rows(count);
    assert_eq!(
        EXACT_BATCH_ROWS, 8,
        "the qualified direct-launch ceiling changed"
    );
    assert_eq!(
        direct, EXACT_BATCH_ROWS,
        "ten caller rows must chunk at eight"
    );
    let chunk_ranges = crate::family::window::window_chunk_ranges(count, direct);
    assert_eq!(chunk_ranges, vec![(0, 8), (8, 2)]);

    let open = || {
        GgufModel::open(&model_path)
            .expect("open pinned real GGUF")
            .expect("a Flash-Next GGUF model")
    };
    let metadata = open();
    let head_vocab = metadata.config().model_shape().expect("real shape").vocab;
    let protocol = crate::family::qwen::identity::protocol_of_dims(&metadata.config().dims)
        .expect("real chat protocol");
    drop(metadata);
    // The model's official tokenizer assets (unsloth/Qwen3.8-Flash-Next) through the shared HF
    // loader, `load_observed_for`: the loader production serves (`load_for`) with the manifest
    // pin check skipped, because the pin is not this test's to assert. The report records the
    // four asset digests. The GGUF's metadata only supplies the head width the sampler is
    // checked against; it is never a tokenizer here.
    let tokenizer_dir = PathBuf::from(
        std::env::var_os("FIFI_FLASH_TOKENIZER_DIR").expect("FIFI_FLASH_TOKENIZER_DIR"),
    );
    let bundle = crate::tokenizer::TokenizerBundle::load_observed_for(&tokenizer_dir, protocol)
        .expect("the official tokenizer assets through the shared HF loader");
    // Every row must step through all four windows. Synthetic prompts can make the real model emit
    // EOS on the first greedy step, which finishes that row and refuses it to later windows
    // (`decode after finish`). Serial and pooled share these rules, so the comparison stays exact;
    // early-finish handling is covered by the host window tests.
    let rules = CudaRules {
        eos: Arc::from(&[][..]),
        sampler_vocab: cuda_rules(&bundle, head_vocab)
            .expect("real sampler rules")
            .sampler_vocab,
    };
    let tokenizer = bundle.tokenizer();

    // PooledSessions clamps max_seqs to `ceiling / INITIAL_CELLS` (CELL_GRANULE = 1024), so size
    // the shared pool for all `count` sessions while keeping `workload.context` as the logical
    // prompt/decode bound. Both serial and pooled share `pool_positions` so snapshot layouts agree.
    let pool_positions = workload
        .context
        .max(count * crate::family::cell_pool::INITIAL_CELLS);
    let mut serial = build_real(open(), index_format, pool_positions, 1, &rules);
    let serial_built_bytes = serial.ctx.live_bytes();
    let mut pooled = build_real(open(), index_format, pool_positions, count, &rules);
    assert_eq!(serial.host_tail_bytes, pooled.host_tail_bytes);
    let mut sessions = vec![pooled.first];
    for _ in 1..count {
        sessions.push(
            pooled
                .exec
                .new_session()
                .expect("another real pooled session"),
        );
    }
    let composed_built_bytes = pooled.ctx.live_bytes();
    let card_free_built = pooled
        .ctx
        .memory_info()
        .expect("card memory after build")
        .free;
    for (session, row) in sessions.iter_mut().zip(&workload.rows) {
        resume::reset_full_zero(&mut pooled.exec, session).expect("full-zero fresh reset");
        pooled
            .exec
            .prefill(session, &row.prompt_ids)
            .expect("pooled real prefill");
    }
    let mut gens: Vec<GenerationState> = (0..count).map(|_| generation(tokenizer)).collect();
    let mut pooled_tokens: Vec<Vec<u32>> = vec![Vec::new(); count];
    let mut boundaries = Vec::new();

    for boundary in 0..=steps {
        if boundary > 0 {
            decode_window(
                &mut pooled.exec,
                &mut sessions,
                &mut gens,
                &mut pooled_tokens,
                &format!(
                    "step={boundary} caller_rows={count} direct_rows={direct} ranges={chunk_ranges:?}"
                ),
            );
        }
        let mut row_reports = Vec::with_capacity(count);
        for (index, row) in workload.rows.iter().enumerate() {
            let (serial_tokens, serial_snapshot) = run_serial(
                &mut serial.exec,
                &mut serial.first,
                tokenizer,
                &row.prompt_ids,
                boundary,
            );
            let pooled_snapshot = export_pooled(&mut pooled.exec, &mut sessions[index]);
            row_reports.push(compare_boundary(Boundary {
                row: index,
                boundary,
                expected_fed: row.prompt_ids.len() + boundary - 1,
                serial_tokens: &serial_tokens,
                pooled_tokens: &pooled_tokens[index],
                serial: &serial_snapshot,
                pooled: &pooled_snapshot,
                host_tail_bytes: serial.host_tail_bytes,
                diagnostic_dir: &diagnostic_dir,
            }));
        }
        boundaries.push(serde_json::json!({"boundary": boundary, "rows": row_reports}));
    }
    let comparisons = count * (steps + 1);
    // CudaContext::live_bytes is one process-wide counter, so a single read already covers both
    // executors; the per-executor split is not observable and is not reported.
    let composed_final_bytes = pooled.ctx.live_bytes();
    assert!(
        composed_final_bytes <= ADMISSION_BYTES,
        "composed allocations exceed 21 GiB: {composed_final_bytes} bytes live"
    );
    let card_free_final = pooled.ctx.memory_info().expect("final card memory").free;
    let identity = bundle.identity();
    // `prefix_resume_default_on` is read here, at report time: every reference reset took the
    // full-zero path (`resume::reset_full_zero`) and restored the default before any execution.
    let report = serde_json::json!({
        "status": "ok",
        "workload": workload.name.clone(),
        "workload_path": workload_path.clone(),
        "workload_sha256": sha256_hex(&workload_bytes),
        "model_path": model_path.clone(),
        "tokenizer_dir": tokenizer_dir.clone(),
        "tokenizer_loader": "TokenizerBundle::load_observed_for",
        "tokenizer_json_sha256": sha256_hex(&identity.tokenizer_json),
        "tokenizer_config_json_sha256": sha256_hex(&identity.tokenizer_config_json),
        "chat_template_jinja_sha256": sha256_hex(&identity.chat_template_jinja),
        "generation_config_json_sha256": sha256_hex(&identity.generation_config_json),
        "index_format": format!("{index_format:?}"),
        "fifi_qsa_index_int8": precision,
        "gguf_serve_opt_in": "1",
        "pooled_sessions_opt_in": "1",
        "prefix_resume_default_on": resume::on(),
        "reference_reset": "full_zero_forced",
        "context": workload.context,
        "rows": count,
        "decode_steps": steps,
        "boundaries_per_row": steps + 1,
        "comparisons": comparisons,
        "serial_max_seqs": 1,
        "pooled_max_seqs": count,
        "direct_rows": direct,
        "chunk_ranges": chunk_ranges.clone(),
        "sampler_vocab": rules.sampler_vocab,
        "sampler_eos_count": rules.eos.len(),
        "head_vocab": head_vocab,
        "host_tail_bytes": serial.host_tail_bytes,
        "memory": {
            "serial_built_bytes": serial_built_bytes,
            "composed_built_bytes": composed_built_bytes,
            "composed_final_bytes": composed_final_bytes,
            "admission_bytes": ADMISSION_BYTES as u64,
            "card_free_built_bytes": card_free_built,
            "card_free_final_bytes": card_free_final,
        },
        "boundaries": boundaries,
    });
    let report_bytes = serde_json::to_vec_pretty(&report).expect("serialize composed report");
    std::fs::write(&report_path, &report_bytes).expect("write composed report");
    eprintln!(
        "FLASH_NEXT_COMPOSED_REAL_PARITY_OK format={index_format:?} context={} rows={count} decode_steps={steps} boundaries={} comparisons={comparisons} direct_rows={direct} ranges={chunk_ranges:?} snapshot_bytes_row0={} composed_final_bytes={composed_final_bytes} report_sha256={}",
        workload.context,
        steps + 1,
        report["boundaries"][0]["rows"][0]["snapshot_bytes"]
            .as_u64()
            .expect("row 0 snapshot bytes are recorded"),
        sha256_hex(&report_bytes),
    );
}

/// The GGUF's reconstructed tokenizer against the model's official tokenizer assets, as an
/// explicit compatibility check: the shared HF loader serves the official assets, and the GGUF
/// metadata is compared with them here only. Prints one JSON record of every compared item.
#[test]
#[ignore = "requires the pinned Flash-Next GGUF and its official tokenizer directory"]
fn gguf_metadata_against_the_official_tokenizer_assets() {
    let model_path = PathBuf::from(std::env::var_os("FIFI_FLASH_GGUF").expect("FIFI_FLASH_GGUF"));
    let tokenizer_dir = PathBuf::from(
        std::env::var_os("FIFI_FLASH_TOKENIZER_DIR").expect("FIFI_FLASH_TOKENIZER_DIR"),
    );
    let metadata = GgufModel::open(&model_path)
        .expect("open pinned real GGUF")
        .expect("a Flash-Next GGUF model");
    let head_vocab = metadata.config().model_shape().expect("real shape").vocab;
    let protocol = crate::family::qwen::identity::protocol_of_dims(&metadata.config().dims)
        .expect("real chat protocol");
    drop(metadata);
    let vocabulary = crate::tokenizer::gguf::vocabulary_gguf(&model_path)
        .expect("read the GGUF's tokenizer metadata")
        .expect("a GGUF carrying a vocabulary");
    let gguf = crate::tokenizer::gguf::bundle_from_gguf_for(&vocabulary, protocol)
        .expect("the GGUF-reconstructed tokenizer, for this comparison only");
    let official = crate::tokenizer::TokenizerBundle::load_observed_for(&tokenizer_dir, protocol)
        .expect("the official tokenizer assets through the shared HF loader");
    let sampler_vocab = official.vocab_size() as usize;
    assert!(
        sampler_vocab > 0 && sampler_vocab <= head_vocab,
        "the official vocabulary {sampler_vocab} against the head width {head_vocab}"
    );
    let samples = [
        "The capital of France is",
        "<|im_start|>user\nHello, world!<|im_end|>\n<|im_start|>assistant\n",
        "  leading,  double  spaces\tand a\ttab\n\nnewline  ",
        "日本語のテキストと emoji 🚀🧠 and accents café naïve",
        "def f(x):\n    return x**2  # comment\n",
    ];
    let mut encode_parity = true;
    let encodes: Vec<_> = samples
        .iter()
        .map(|text| {
            let gguf_ids = gguf
                .tokenizer()
                .encode(text)
                .expect("the GGUF reconstruction encodes");
            let official_ids = official
                .tokenizer()
                .encode(text)
                .expect("the official assets encode");
            let round_trip = official
                .tokenizer()
                .decode(&official_ids)
                .expect("the official assets decode");
            encode_parity &= gguf_ids == official_ids;
            let mut row = serde_json::json!({
                "text": text,
                "gguf_ids": gguf_ids.len(),
                "official_ids": official_ids.len(),
                "same": gguf_ids == official_ids,
                "official_round_trips": round_trip == *text,
            });
            if round_trip != *text {
                // A property of the shared engine's decode, identical on both sources since the ids
                // agree; recorded so the row explains itself.
                row["official_decoded"] = serde_json::Value::String(round_trip);
            }
            row
        })
        .collect();
    let identity = official.identity();
    let record = serde_json::json!({
        "official_source": "huggingface.co/unsloth/Qwen3.8-Flash-Next",
        "official_tokenizer_json_sha256": sha256_hex(&identity.tokenizer_json),
        "official_chat_template_jinja_sha256": sha256_hex(&identity.chat_template_jinja),
        "gguf_shard": model_path,
        "head_vocab": head_vocab,
        "official_vocab_size": official.vocab_size(),
        "gguf_vocab_size": gguf.vocab_size(),
        // The reconstruction pads the vocabulary to the head width; the padding ids are not tokens
        // of the official tokenizer, and a sampler given them may choose one.
        "gguf_padding_ids": gguf.vocab_size().saturating_sub(official.vocab_size()),
        "vocab_equal": official.vocab_size() == gguf.vocab_size(),
        "official_eos_token_ids": official.eos_token_ids(),
        "gguf_eos_token_ids": gguf.eos_token_ids(),
        "encodes": encodes,
        "encode_parity": encode_parity,
    });
    println!(
        "FLASH_NEXT_TOKENIZER_DISCREPANCY {}",
        serde_json::to_string(&record).expect("the record serializes")
    );
    assert_eq!(
        official.eos_token_ids(),
        gguf.eos_token_ids(),
        "the end-of-sequence ids the sampler rules depend on"
    );
    assert!(
        encode_parity,
        "the GGUF reconstruction encodes differently from the official assets"
    );
}
