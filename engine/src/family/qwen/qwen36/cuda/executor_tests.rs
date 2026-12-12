//! Unit tests of the chunk gate and the `feed_rows` routing of the CUDA executor. The step itself
//! needs the CUDA device and the pinned 20 GB model, so the gate is pinned on its pure pieces, the
//! routing on its one switch, the per-token identity on the shared `DecodeSession` over host
//! steppers, and the device-only wiring on the merged source (the `start_pins` style).

use super::dims::KvMode;
use super::executor::{ChunkPath, chunk_path_of, feed_per_token, piece_of};
use super::start_pins::{pinned, section_of};
use super::step::{ChunkFacts, ChunkVerdict, chunk_verdict};
use crate::EngError;
use crate::family::project::cuda::WeightLayout;
use crate::family::session::{DecodeSession, TokenStepper};
use crate::kernels::cuda::prefill::gemm_q::dense_takes;
use crate::kernels::cuda::resident::matvec_q::QuantType;
use crate::weights::GgufType;

type Result<T> = std::result::Result<T, EngError>;

const LIMIT: usize = 32_768;

/// The facts of a session that passes every chunk-gate condition.
fn ready() -> ChunkFacts {
    ChunkFacts {
        layout: WeightLayout::Native,
        kv_mode: KvMode::Fp16,
        kv8_chunked_prefill: false,
        tiered: false,
        m_sess_cap: 2048,
        arena: Some(2048),
    }
}

#[test]
fn the_gate_accepts_a_native_fp16_plain_session_and_carries_the_admitted_m() {
    assert_eq!(
        chunk_verdict(&ready()),
        ChunkVerdict::Ready { m_sess: 2048 },
        "the accept case"
    );
    let admitted = ChunkFacts {
        arena: Some(512),
        ..ready()
    };
    assert_eq!(
        chunk_verdict(&admitted),
        ChunkVerdict::Ready { m_sess: 512 },
        "the admitted M rides the accept verdict, not the cap"
    );
}

#[test]
fn the_gate_refuses_each_condition_with_its_typed_reason() {
    // The KV8 refusal stands because v1 has no KV8 prefill.
    let tiled = ChunkFacts {
        layout: WeightLayout::Tiled,
        ..ready()
    };
    assert_eq!(chunk_verdict(&tiled), ChunkVerdict::TiledLayout);
    let kv8 = ChunkFacts {
        kv_mode: KvMode::Int8G32,
        ..ready()
    };
    assert_eq!(chunk_verdict(&kv8), ChunkVerdict::Kv8);
    let tiered = ChunkFacts {
        tiered: true,
        ..ready()
    };
    assert_eq!(chunk_verdict(&tiered), ChunkVerdict::Tiered);
}

#[test]
fn the_gate_reports_the_earliest_refusal() {
    // The refusal order: Native, then Fp16, then tiered.
    let tiled_and_kv8 = ChunkFacts {
        layout: WeightLayout::Tiled,
        kv_mode: KvMode::Int8G32,
        ..ready()
    };
    assert_eq!(chunk_verdict(&tiled_and_kv8), ChunkVerdict::TiledLayout);
    let kv8_and_tiered = ChunkFacts {
        kv_mode: KvMode::Int8G32,
        tiered: true,
        ..ready()
    };
    assert_eq!(chunk_verdict(&kv8_and_tiered), ChunkVerdict::Kv8);
}

#[test]
fn kv8_chunking_is_opt_in_and_keeps_the_other_refusals() {
    let kv8 = ChunkFacts {
        kv_mode: KvMode::Int8G32,
        kv8_chunked_prefill: true,
        m_sess_cap: 512,
        arena: Some(512),
        ..ready()
    };
    assert_eq!(chunk_verdict(&kv8), ChunkVerdict::Ready { m_sess: 512 });
    assert_eq!(
        chunk_path_of(&chunk_verdict(&kv8)),
        ChunkPath::Chunked { m_sess: 512 }
    );
    assert_eq!(piece_of(&chunk_verdict(&kv8), 0, 82), Some(512));
    let small = ChunkFacts {
        m_sess_cap: 16,
        arena: Some(128),
        ..kv8
    };
    assert_eq!(chunk_verdict(&small), ChunkVerdict::Ready { m_sess: 16 });
    assert_eq!(piece_of(&chunk_verdict(&small), 0, 82), Some(16));
    assert_eq!(
        chunk_verdict(&ChunkFacts { arena: None, ..kv8 }),
        ChunkVerdict::NoArena
    );
    assert_eq!(
        chunk_verdict(&ChunkFacts {
            tiered: true,
            ..kv8
        }),
        ChunkVerdict::Tiered
    );
}

/// The gate has no weight-type refusal because every native type has a chunk kernel: the
/// in-house `gemm_q` for the four Ampere INT8 TC types, and the dequantizing GEMM for the rest.
/// A type added to the shared table without either kernel fails here instead of silently taking
/// the one-token-per-step path.
#[test]
fn every_native_type_has_a_chunk_kernel() {
    for ty in GgufType::native_types() {
        let quant = QuantType::from_gguf(ty).expect("a native type has a kernel type");
        assert!(
            quant.uses_dequantizing_gemm() || dense_takes(quant),
            "{} has no chunk kernel",
            ty.name()
        );
    }
}

#[test]
fn the_chunk_path_takes_the_admitted_m_sess() {
    for verdict in [
        ChunkVerdict::TiledLayout,
        ChunkVerdict::Kv8,
        ChunkVerdict::Tiered,
        ChunkVerdict::NoArena,
        ChunkVerdict::Ready { m_sess: 128 },
        ChunkVerdict::Ready { m_sess: 2048 },
    ] {
        let want = match verdict {
            ChunkVerdict::Ready { m_sess } => ChunkPath::Chunked { m_sess },
            _ => ChunkPath::PerToken,
        };
        assert_eq!(chunk_path_of(&verdict), want, "{verdict:?}");
    }
}

/// A host stepper with the CUDA override's own `feed_rows` wiring: a settable verdict,
/// routed through the real `chunk_path_of`, its arm through the real `feed_per_token`.
/// Everything but the two match lines is the trait's own surface.
struct Routed {
    fed: Vec<u32>,
    chunked: Vec<(usize, usize)>,
    verdict: ChunkVerdict,
}

impl TokenStepper for Routed {
    const OPERATION: &'static str = "routed";

    fn feed(&mut self, token: u32) -> Result<()> {
        self.fed.push(token);
        Ok(())
    }

    fn feed_rows(&mut self, tokens: &[u32]) -> Result<()> {
        match chunk_path_of(&self.verdict) {
            ChunkPath::PerToken => feed_per_token(self, tokens),
            ChunkPath::Chunked { m_sess } => {
                self.chunked.push((m_sess, tokens.len()));
                Ok(())
            }
        }
    }

    fn logits(&mut self, _token: u32) -> Result<Vec<f32>> {
        Ok(Vec::new())
    }

    fn fed(&self) -> usize {
        self.fed.len()
    }

    fn reset(&mut self) -> Result<()> {
        self.fed.clear();
        Ok(())
    }
}

/// A stepper that keeps the trait's default `feed_rows`: the loop every session runs
/// today.
struct DefaultLoop(Vec<u32>);

impl TokenStepper for DefaultLoop {
    const OPERATION: &'static str = "default";

    fn feed(&mut self, token: u32) -> Result<()> {
        self.0.push(token);
        Ok(())
    }

    fn logits(&mut self, _token: u32) -> Result<Vec<f32>> {
        Ok(Vec::new())
    }

    fn fed(&self) -> usize {
        self.0.len()
    }

    fn reset(&mut self) -> Result<()> {
        self.0.clear();
        Ok(())
    }
}

#[test]
fn feed_rows_feeds_token_for_token_as_the_default_loop_for_every_verdict() {
    // `QwenResidentStep` itself needs the CUDA device and the pinned 20 GB model, and the
    // tree's host-side fake steppers (the `Fake` and `Plain` of the `family::session`
    // tests) are private to that module, so the override is pinned at the lowest level
    // available: the shared `DecodeSession` driving two host steppers — one with the
    // override's exact routing, one with the trait default — over the same prompt call
    // sequences, for every verdict the gate can return.
    // The refusals only: an admitted verdict now takes the chunk arm, whose rows are the
    // chunk driver's own rows and not one token per step.
    let verdicts = [
        ChunkVerdict::TiledLayout,
        ChunkVerdict::Kv8,
        ChunkVerdict::Tiered,
        ChunkVerdict::NoArena,
    ];
    let sequences: Vec<Vec<Vec<u32>>> = vec![
        vec![vec![1, 2, 3]],
        vec![vec![7]],
        vec![vec![1, 2], vec![3, 4, 5]],
        // A one-token prompt leaves nothing for `feed_rows`; the next chunk's rows carry
        // its pending token first (the session's own rule).
        vec![vec![7], vec![1, 2], vec![3, 4, 5]],
        vec![(0..100).collect()],
    ];
    for verdict in verdicts {
        for calls in &sequences {
            let mut routed = Routed {
                fed: Vec::new(),
                chunked: Vec::new(),
                verdict,
            };
            let mut routed_session = DecodeSession::default();
            let mut plain = DefaultLoop(Vec::new());
            let mut plain_session = DecodeSession::default();
            for toks in calls {
                routed_session.prefill(&mut routed, toks, LIMIT).unwrap();
                plain_session.prefill(&mut plain, toks, LIMIT).unwrap();
            }
            assert_eq!(routed.fed, plain.0, "{verdict:?}: fed tokens");
            assert_eq!(
                routed_session.pending(),
                plain_session.pending(),
                "{verdict:?}: pending token"
            );
            assert_eq!(
                routed_session.history(),
                plain_session.history(),
                "{verdict:?}: history"
            );
        }
    }
}

#[test]
fn c1_cuda_executor_emits_the_job_local_prefix_report() {
    let body = pinned(section_of(
        include_str!("executor.rs"),
        "executor.rs",
        "fn prefix_report(",
    ));
    assert!(
        body.contains("self.last_prefill_report().prefix_lookup"),
        "{body}"
    );
    assert!(
        body.contains("Some(stored_prefix_report(&self.prefix,"),
        "{body}"
    );
}

#[test]
fn c1_lookup_wiring_observes_success_after_import_and_slot_return() {
    let body = pinned(section_of(
        include_str!("executor.rs"),
        "executor.rs",
        "fn restore_prefix(",
    ));
    let flag = body
        .find("self.prefix.set_shadow_enabled(shadow_block_lcp_enabled());")
        .unwrap();
    let restore = body.find("letcovered=st.restore_prefix(").unwrap();
    let returned = body.find("self.prefix=slot;").unwrap();
    let observe = body.find("self.record_prefix_lookup(prompt,n);").unwrap();
    assert!(
        flag < restore && restore < returned && returned < observe,
        "{body}"
    );
    assert!(
        body.contains("ifletOk(n)=covered{self.record_prefix_lookup(prompt,n);"),
        "{body}"
    );
    assert!(
        body.contains("}covered}"),
        "original restore error must propagate: {body}"
    );
}

#[test]
fn c2_staging_preserves_store_and_reporting_is_read_only() {
    let stage = pinned(section_of(
        include_str!("prefix_runtime.rs"),
        "prefix_runtime.rs",
        "fn stage_pinned_prefix(",
    ));
    assert!(!stage.contains("self.prefix="), "{stage}");
    assert!(
        !stage.contains("self.prefix.set_shadow_enabled("),
        "{stage}"
    );
    // The staging body lives in stage_pinned_save; the wrapper only borrows the slot and pool.
    let staging = pinned(section_of(
        include_str!("../../../decode_step/prefix.rs"),
        "decode_step/prefix.rs",
        "fn stage_pinned_save(",
    ));
    assert!(
        staging.contains("ifkind==SaveKind::Tip{prefix.take_tip_if(key,&path,"),
        "{staging}"
    );
    assert!(
        staging.contains("pool.can_recycle(stream,state,saved)"),
        "{staging}"
    );
    assert!(
        staging.contains("pool.begin(context,stream,state,recycled)"),
        "{staging}"
    );
    // Staging borrows the slot: it must not replace it or flip its shadow flag.
    assert!(!staging.contains("*prefix="), "{staging}");
    assert!(!staging.contains("prefix.set_shadow_enabled("), "{staging}");
    let report = pinned(section_of(
        include_str!("executor.rs"),
        "executor.rs",
        "fn prefix_report(",
    ));
    assert!(
        report.contains("stored_prefix_report(&self.prefix,"),
        "{report}"
    );
    assert!(
        !report.contains("complete_prefix_save("),
        "report must not publish pending saves"
    );
}

#[test]
fn feed_rows_routes_through_the_chunk_gate() {
    // The step cannot run on the CPU, so the wiring is pinned on the merged source through the
    // `start_pins` matcher (comments stripped, whitespace collapsed, so a comment or a dead
    // spelling cannot satisfy a pin): the override routes every batch through `chunk_ready` and
    // takes its arm through the per-token loop.
    let body = pinned(section_of(
        include_str!("executor.rs"),
        "executor.rs",
        "fn feed_rows(",
    ));
    assert!(body.contains("chunk_path_of(&verdict)"), "{body}");
    assert!(body.contains("self.chunk_ready()"), "{body}");
    // The per-token arm is written inline and records one Feed step per token:
    // the pin names the recording, not a helper name.
    assert!(body.contains("for&tokenintokens"), "{body}");
    assert!(body.contains("self.record_feed("), "{body}");
    assert!(
        body.contains("self.feed_rows_chunked(tokens,m_sess)"),
        "{body}"
    );
    assert!(
        body.contains("note_feed_rows(&verdict,tokens.len())"),
        "{body}"
    );
}

#[test]
fn the_step_builds_its_chunk_facts_and_the_start_hands_the_cap_over() {
    // The build-time facts and the serve wiring, pinned the same way: `chunk_ready` reads the stored facts, and `make` opens KV8 only by opt-in
    // before handing over the 512-row cap. The old default remains unchanged.
    let step = include_str!("step.rs");
    let new = pinned(section_of(step, "step.rs", "fn build("));
    assert!(!new.contains("q6k"), "{new}");
    let ready = pinned(section_of(step, "step.rs", "fn chunk_ready("));
    assert!(
        ready.contains("chunk_verdict(&ChunkFacts{") && !ready.contains("q6k"),
        "{ready}"
    );
    let make = pinned(section_of(include_str!("start.rs"), "start.rs", "fn make("));
    let built = make
        .find("QwenResidentStep::new(")
        .expect("make builds the step");
    let opt_in = make
        .find("set_kv8_chunked_prefill(kv8_chunked)?;")
        .expect("make applies the explicit KV8 opt-in");
    let cap = make
        .find("set_m_sess_cap(ifkv8_chunked{modes.chunk_rows}else{DEFAULT_CUDA_PREFILL_CHUNK});")
        .expect("make hands the opted-in cap over");
    assert!(
        built < opt_in && opt_in < cap,
        "step {built}, opt-in {opt_in}, cap {cap}"
    );
}

#[test]
fn a_commented_out_cap_call_does_not_satisfy_the_pin() {
    // The pins strip comments through the `start_pins` matcher, so commenting out the cap handover
    // must FAIL the pin. The row runs the matcher on a doctored `make`: the commented call is gone
    // after stripping, the live call stays.
    let doctored = "fn make(rules: QwenRules) -> Result<()> {
    let mut step = QwenResidentStep::new(context, res, weights, options, rules)?;
    // step.set_m_sess_cap(DEFAULT_CUDA_PREFILL_CHUNK);
    Ok(step)
}
fn tail() {}";
    assert!(
        !pinned(doctored).contains("set_m_sess_cap(DEFAULT_CUDA_PREFILL_CHUNK);"),
        "the commented-out call must not survive the matcher"
    );
    let live = "fn make(rules: QwenRules) -> Result<()> {
    let mut step = QwenResidentStep::new(context, res, weights, options, rules)?;
    step.set_m_sess_cap(DEFAULT_CUDA_PREFILL_CHUNK);
    Ok(step)
}
fn tail() {}";
    let stripped = pinned(live);
    let cap = stripped
        .find("set_m_sess_cap(DEFAULT_CUDA_PREFILL_CHUNK);")
        .expect("the live call survives the matcher");
    let built = stripped
        .find("QwenResidentStep::new(")
        .expect("the step is built");
    assert!(built < cap, "step {built}, cap {cap}");
}

#[test]
fn default_worker_piece_caps_measured_depth_without_shrinking_the_arena() {
    let arena = ChunkVerdict::Ready { m_sess: 1024 };
    for (p0, want) in [
        (0, 1024),
        (72_704, 1024),
        (72_705, 512),
        (73_728, 512),
        (127_000, 512),
    ] {
        assert_eq!(piece_of(&arena, p0, 82), Some(want), "depth {p0}");
    }
    assert_eq!(arena, ChunkVerdict::Ready { m_sess: 1024 });
}

#[test]
fn default_worker_regrouping_preserves_the_cuda_chunk_plan() {
    use super::prefill_driver::pieces_of;

    let arena = ChunkVerdict::Ready { m_sess: 1024 };
    for p0 in [65_536, 72_704, 72_705, 73_727, 73_728, 81_920, 119_321] {
        let end = p0 + 4097;
        let mut at = p0;
        let mut grouped = Vec::new();
        while at < end {
            let rows = piece_of(&arena, at, 82).unwrap().min(end - at);
            grouped.extend(pieces_of(at, rows, 1024, 82).unwrap());
            at += rows;
        }
        assert_eq!(
            grouped,
            pieces_of(p0, 4097, 1024, 82).unwrap(),
            "depth {p0}"
        );
    }
}

#[test]
fn the_worker_piece_follows_the_verdict() {
    for m_sess in [2048usize, 1024, 512, 256, 128] {
        assert_eq!(
            piece_of(&ChunkVerdict::Ready { m_sess }, 0, 82),
            Some(m_sess),
            "the admitted size is the piece"
        );
    }
    for refusal in [
        ChunkVerdict::TiledLayout,
        ChunkVerdict::Kv8,
        ChunkVerdict::Tiered,
        ChunkVerdict::NoArena,
    ] {
        assert_eq!(
            piece_of(&refusal, 245_760, 82),
            None,
            "{refusal:?} keeps the fallback"
        );
    }
    let arena = ChunkVerdict::Ready { m_sess: 512 };
    assert_eq!(piece_of(&arena, 155_136, 82), Some(512));
    assert_eq!(piece_of(&arena, 155_137, 82), Some(256));
    assert_eq!(piece_of(&arena, 196_096, 82), Some(256));
    assert_eq!(piece_of(&arena, 196_097, 82), Some(256));
    assert_eq!(piece_of(&arena, 245_760, 82), Some(256));
    for m_sess in [16, 128, 256] {
        assert_eq!(
            piece_of(&ChunkVerdict::Ready { m_sess }, 127_000, 82),
            Some(m_sess)
        );
    }
}

#[test]
fn served_peer_executor_forwards_the_prefix_report() {
    let source = include_str!("card_session.rs");
    let (_, wrapper) = source
        .split_once("impl ExecutorOps for Q36CudaStep")
        .unwrap();
    let report = pinned(section_of(wrapper, "card_session.rs", "fn prefix_report("));
    assert!(
        report.contains("Self::Cards(session)=>session.prefix_report()"),
        "{report}"
    );
    assert!(
        report.contains("Self::Single(step)=>step.prefix_report()"),
        "{report}"
    );
}

#[test]
fn served_executors_wire_set_tenant_scope() {
    let (_, wrapper) = include_str!("card_session.rs")
        .split_once("impl ExecutorOps for Q36CudaStep")
        .unwrap();
    let scope_fn = pinned(section_of(
        wrapper,
        "card_session.rs",
        "fn set_tenant_scope(",
    ));
    assert!(
        scope_fn.contains("Self::Cards(session)=>session.set_tenant_scope(scope)"),
        "{scope_fn}"
    );
    assert!(
        scope_fn.contains("Self::Single(step)=>step.set_tenant_scope(scope)"),
        "{scope_fn}"
    );
    for (name, src) in [
        (
            "qwen36/cuda/card_session.rs",
            include_str!("card_session.rs"),
        ),
        ("qwen36/cuda/executor.rs", include_str!("executor.rs")),
        (
            "qwen36/resident/executor.rs",
            include_str!("../resident/executor.rs"),
        ),
        (
            "flint/mlx_executor.rs",
            include_str!("../../../flint/mlx_executor.rs"),
        ),
        (
            "gemma4/serve.rs",
            include_str!("../../../gemma/gemma4/serve.rs"),
        ),
        (
            "flash_next/resident/executor.rs",
            include_str!("../../flash_next/resident/executor.rs"),
        ),
    ] {
        assert!(
            src.contains("fn set_tenant_scope(&mut self, scope: Option<&str>)"),
            "{name} must implement ExecutorOps::set_tenant_scope"
        );
    }
}

#[test]
fn served_peer_executor_forwards_scoring() {
    let source = include_str!("card_session.rs");
    let (stepper_part, ops_part) = source
        .split_once("impl ExecutorOps for Q36CudaStep")
        .unwrap();
    let (_, stepper) = stepper_part
        .split_once("impl TokenStepper for Q36CudaStep")
        .unwrap();
    let supports_compact = pinned(section_of(
        stepper,
        "card_session.rs",
        "fn supports_compact_scoring(",
    ));
    assert!(
        supports_compact.contains("TokenStepper::supports_compact_scoring(step)"),
        "{supports_compact}"
    );
    assert!(
        supports_compact.contains("TokenStepper::supports_compact_scoring(&**session)"),
        "{supports_compact}"
    );
    let compact_row = pinned(section_of(stepper, "card_session.rs", "fn compact_row("));
    assert!(
        compact_row.contains("step.compact_row(token,selected,sampler_vocab)"),
        "{compact_row}"
    );
    assert!(
        compact_row.contains("session.compact_row(token,selected,sampler_vocab)"),
        "{compact_row}"
    );
    let supports_score = pinned(section_of(
        ops_part,
        "card_session.rs",
        "fn supports_score(",
    ));
    assert!(
        supports_score.contains("step.supports_score()"),
        "{supports_score}"
    );
    assert!(
        supports_score.contains("session.supports_score()"),
        "{supports_score}"
    );
    let score = pinned(section_of(ops_part, "card_session.rs", "fn score("));
    assert!(score.contains("step.score(st,request,cancel)"), "{score}");
    assert!(
        score.contains("session.score(st,request,cancel)"),
        "{score}"
    );
}
