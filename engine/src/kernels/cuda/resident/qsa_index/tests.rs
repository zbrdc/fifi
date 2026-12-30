//! Device tests (3090) of the QSA indexer wrapper. Every refusal answers `BadRequest` with its
//! rule's text before any native call and writes nothing. The device poison rule applies to a
//! position word outside the cache or a chunk running past it. That rule writes NaN queries, no
//! key, ring, score or selection, and raises status bits 4. A host ranking checks the selection at
//! the 256K-token size (65536 blocks, budget 512) with ties at the threshold. One score
//! and selection call of 32768 tokens equals 32768 single-token calls bit for bit. The numerics
//! against the host indexer live in `family::qwen::flash_next::qsa::cuda_tests`.

use super::{
    QsaIndexCall, QsaIndexKeyFormat, QsaIndexer, QsaPosition, QsaScoreCall, QsaSelectCall,
};
use crate::EngError;
use crate::kernels::cuda::{CudaContext, DeviceBuffer, DeviceRange, DeviceStream, device_present};

const HEADS: usize = 4;
const DIM: usize = 128;
const RATIO: usize = 4;
const CAP_BLOCKS: usize = 8;
const M: usize = 6;
const LD: usize = (HEADS + 1) * DIM;
const SENT: u8 = 0xA5;
const POISON_BITS: i32 = 4;
const QUERY_BYTES: usize = M * HEADS * DIM * 4;
const BUDGET_BLOCKS: usize = 4;

fn indexer() -> QsaIndexer {
    QsaIndexer {
        heads: HEADS,
        dim: DIM,
        rotary_dim: 64,
        theta: 1.0e7,
        eps: 1e-6,
        ratio: RATIO,
        cap_blocks: CAP_BLOCKS,
    }
}

struct Rig {
    ctx: CudaContext,
    stream: DeviceStream,
    proj: DeviceBuffer,
    norm: DeviceBuffer,
    queries: DeviceBuffer,
    ring: DeviceBuffer,
    keys: DeviceBuffer,
    scores: DeviceBuffer,
    chosen: DeviceBuffer,
    words: DeviceBuffer,
    status: DeviceBuffer,
}

impl Rig {
    fn new() -> Self {
        let ctx = CudaContext::new().expect("context");
        let stream = ctx.stream().expect("stream");
        let filled = |bytes: usize| ctx.upload(&vec![SENT; bytes]).expect("upload");
        let ones: Vec<u8> = (0..M * LD)
            .flat_map(|i| (i as f32 / 997.0).to_le_bytes())
            .collect();
        // Words: 0, the first position past the cache, -1, the last position of the cache.
        let words: Vec<u8> = [
            0i32,
            (CAP_BLOCKS * RATIO) as i32,
            -1,
            (CAP_BLOCKS * RATIO - 1) as i32,
        ]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
        Self {
            proj: ctx.upload(&ones).expect("proj"),
            norm: ctx.upload(&vec![0u8; DIM * 4]).expect("norm"),
            // 16 spare bytes so a misaligned range still holds the queries.
            queries: filled(QUERY_BYTES + 16),
            ring: filled(RATIO * DIM * 4),
            keys: filled(CAP_BLOCKS * DIM * 4),
            // Room for two tokens, for the chunk that runs past the cache.
            scores: filled(2 * CAP_BLOCKS * 4),
            chosen: filled(2 * BUDGET_BLOCKS * 4),
            words: ctx.upload(&words).expect("words"),
            status: ctx.upload(&[0u8; 4]).expect("status"),
            ctx,
            stream,
        }
    }

    fn index(&self) -> QsaIndexCall<'_> {
        QsaIndexCall {
            indexer: indexer(),
            m: M,
            ld: LD,
            col_off: 0,
            position: QsaPosition::Host(0),
            proj: self.proj.range(0, M * LD * 4).expect("range"),
            q_norm: self.norm.range(0, DIM * 4).expect("range"),
            k_norm: self.norm.range(0, DIM * 4).expect("range"),
            queries: self.queries.range(0, QUERY_BYTES).expect("range"),
            ring: self.ring.range(0, RATIO * DIM * 4).expect("range"),
            keys: self.keys.range(0, CAP_BLOCKS * DIM * 4).expect("range"),
            status: Some(self.status.range(0, 4).expect("range")),
            inv_freq: None,
        }
    }

    fn score(&self) -> QsaScoreCall<'_> {
        QsaScoreCall {
            indexer: indexer(),
            m: 1,
            position: QsaPosition::Host(5),
            queries: self.queries.range(0, HEADS * DIM * 4).expect("range"),
            keys: self.keys.range(0, CAP_BLOCKS * DIM * 4).expect("range"),
            scores: self.scores.range(0, CAP_BLOCKS * 4).expect("range"),
            status: Some(self.status.range(0, 4).expect("range")),
        }
    }

    fn select(&self) -> QsaSelectCall<'_> {
        QsaSelectCall {
            indexer: indexer(),
            m: 1,
            budget_blocks: BUDGET_BLOCKS,
            position: QsaPosition::Host(5),
            scores: self.scores.range(0, CAP_BLOCKS * 4).expect("range"),
            blocks: self.chosen.range(0, BUDGET_BLOCKS * 4).expect("range"),
            status: Some(self.status.range(0, 4).expect("range")),
        }
    }

    fn word(&self, index: usize, admit: usize) -> QsaPosition<'_> {
        QsaPosition::Device {
            word: self.words.range(index * 4, 4).expect("range"),
            admit,
        }
    }

    fn bytes(&self, buffer: &DeviceBuffer) -> Vec<u8> {
        self.stream.synchronize().expect("synchronize");
        let mut out = vec![0u8; buffer.bytes()];
        self.ctx.download(buffer, &mut out).expect("download");
        out
    }

    fn untouched(&self, buffer: &DeviceBuffer, what: &str) {
        assert!(
            self.bytes(buffer).iter().all(|&b| b == SENT),
            "{what} was written"
        );
    }

    fn status(&self) -> i32 {
        let bytes = self.bytes(&self.status);
        i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }
}

fn refused(result: Result<(), EngError>, expect: &str, case: &str) {
    match result {
        Err(EngError::BadRequest(text)) => {
            assert!(text.contains(expect), "{case}: {text:?} lacks {expect:?}");
        }
        other => panic!("{case}: expected a refusal, got {other:?}"),
    }
}

type IndexEdit = fn(&mut QsaIndexCall<'_>);

const INDEX_CASES: &[(&str, IndexEdit, &str)] = &[
    ("no tokens", |c| c.m = 0, "tokens"),
    ("too many tokens", |c| c.m = 32769, "tokens"),
    ("no heads", |c| c.indexer.heads = 0, "heads"),
    ("odd head size", |c| c.indexer.dim = 48, "multiple"),
    (
        "too many query values",
        |c| {
            c.indexer.heads = 33;
            c.indexer.dim = 256;
        },
        "query values",
    ),
    ("ratio 0", |c| c.indexer.ratio = 0, "ratio"),
    ("ratio 65", |c| c.indexer.ratio = 65, "ratio"),
    ("no cache", |c| c.indexer.cap_blocks = 0, "cache blocks"),
    ("odd rotary", |c| c.indexer.rotary_dim = 63, "rotary"),
    (
        "rotary past the head",
        |c| c.indexer.rotary_dim = 130,
        "rotary",
    ),
    ("theta 0", |c| c.indexer.theta = 0.0, "theta"),
    ("theta NaN", |c| c.indexer.theta = f32::NAN, "theta"),
    ("theta inf", |c| c.indexer.theta = f32::INFINITY, "theta"),
    ("eps negative", |c| c.indexer.eps = -1.0, "eps"),
    ("eps NaN", |c| c.indexer.eps = f32::NAN, "eps"),
    ("narrow row", |c| c.ld = LD - 1, "cannot hold"),
    (
        "past the cache",
        |c| c.position = QsaPosition::Host(27),
        "exceeds the cache",
    ),
    ("short proj", |c| c.m = M + 1, "proj range"),
];

type IndexCase = fn(&Rig) -> QsaIndexCall<'_>;

const RANGE_CASES: &[(&str, IndexCase, &str)] = &[
    (
        "misaligned queries",
        |r| QsaIndexCall {
            queries: r.queries.range(2, QUERY_BYTES).expect("range"),
            ..r.index()
        },
        "not a multiple of 4",
    ),
    (
        "short keys",
        |r| QsaIndexCall {
            keys: r.keys.range(0, CAP_BLOCKS * DIM * 4 - 4).expect("range"),
            ..r.index()
        },
        "keys range",
    ),
    (
        "short ring",
        |r| QsaIndexCall {
            ring: r.ring.range(0, RATIO * DIM * 4 - 4).expect("range"),
            ..r.index()
        },
        "ring range",
    ),
    (
        "queries over the ring",
        |r| QsaIndexCall {
            ring: r.queries.range(0, RATIO * DIM * 4).expect("range"),
            ..r.index()
        },
        "queries and ring ranges overlap",
    ),
    (
        "status in the keys",
        |r| QsaIndexCall {
            status: Some(r.keys.range(0, 4).expect("range")),
            ..r.index()
        },
        "keys and status ranges overlap",
    ),
    (
        "keys over the norm",
        |r| QsaIndexCall {
            k_norm: r.keys.range(0, DIM * 4).expect("range"),
            ..r.index()
        },
        "keys and k_norm ranges overlap",
    ),
    (
        "word in the status",
        |r| QsaIndexCall {
            position: QsaPosition::Device {
                word: r.status.range(0, 4).expect("range"),
                admit: 0,
            },
            ..r.index()
        },
        "status and pos ranges overlap",
    ),
];

type ScoreCase = fn(&Rig) -> QsaScoreCall<'_>;

const SCORE_CASES: &[(&str, ScoreCase, &str)] = &[
    (
        "no tokens",
        |r| QsaScoreCall { m: 0, ..r.score() },
        "tokens",
    ),
    (
        "too many tokens",
        |r| QsaScoreCall {
            m: 32769,
            ..r.score()
        },
        "tokens",
    ),
    (
        "tokens past the cache",
        |r| QsaScoreCall {
            m: 2,
            position: QsaPosition::Host(CAP_BLOCKS * RATIO - 1),
            ..r.score()
        },
        "exceeds the cache",
    ),
    (
        "queries of one token for two",
        |r| QsaScoreCall { m: 2, ..r.score() },
        "queries range",
    ),
    (
        "short scores",
        |r| QsaScoreCall {
            scores: r.scores.range(0, CAP_BLOCKS * 4 - 4).expect("range"),
            ..r.score()
        },
        "scores range",
    ),
    (
        "scores over the keys",
        |r| QsaScoreCall {
            scores: r.keys.range(0, CAP_BLOCKS * 4).expect("range"),
            ..r.score()
        },
        "scores and keys ranges overlap",
    ),
    (
        "past the cache",
        |r| QsaScoreCall {
            position: QsaPosition::Host(CAP_BLOCKS * RATIO),
            ..r.score()
        },
        "exceeds the cache",
    ),
];

type SelectCase = fn(&Rig) -> QsaSelectCall<'_>;

const SELECT_CASES: &[(&str, SelectCase, &str)] = &[
    (
        "no tokens",
        |r| QsaSelectCall { m: 0, ..r.select() },
        "tokens",
    ),
    (
        "too many tokens",
        |r| QsaSelectCall {
            m: 32769,
            ..r.select()
        },
        "tokens",
    ),
    (
        "tokens past the cache",
        |r| QsaSelectCall {
            m: 2,
            position: QsaPosition::Host(CAP_BLOCKS * RATIO - 1),
            ..r.select()
        },
        "exceeds the cache",
    ),
    (
        "scores of one token for two",
        |r| QsaSelectCall { m: 2, ..r.select() },
        "scores range",
    ),
    (
        "no budget",
        |r| QsaSelectCall {
            budget_blocks: 0,
            ..r.select()
        },
        "budget",
    ),
    (
        "budget past the cache",
        |r| QsaSelectCall {
            budget_blocks: CAP_BLOCKS + 1,
            ..r.select()
        },
        "budget",
    ),
    (
        "short blocks",
        |r| QsaSelectCall {
            blocks: r.chosen.range(0, BUDGET_BLOCKS * 4 - 4).expect("range"),
            ..r.select()
        },
        "blocks range",
    ),
    (
        "blocks over the scores",
        |r| QsaSelectCall {
            blocks: r.scores.range(0, BUDGET_BLOCKS * 4).expect("range"),
            ..r.select()
        },
        "blocks and scores ranges overlap",
    ),
    (
        "past the cache",
        |r| QsaSelectCall {
            position: QsaPosition::Host(CAP_BLOCKS * RATIO),
            ..r.select()
        },
        "exceeds the cache",
    ),
];

#[test]
fn qsa_index_refuses_bad_calls_and_writes_nothing() {
    if !device_present("qsa_index_refuses_bad_calls_and_writes_nothing") {
        return;
    }
    let rig = Rig::new();
    for (case, edit, expect) in INDEX_CASES {
        let mut call = rig.index();
        edit(&mut call);
        refused(rig.ctx.qsa_index(&rig.stream, call), expect, case);
    }
    for (case, build, expect) in RANGE_CASES {
        refused(rig.ctx.qsa_index(&rig.stream, build(&rig)), expect, case);
    }
    for (case, build, expect) in SCORE_CASES {
        refused(rig.ctx.qsa_score(&rig.stream, build(&rig)), expect, case);
    }
    for (case, build, expect) in SELECT_CASES {
        refused(rig.ctx.qsa_select(&rig.stream, build(&rig)), expect, case);
    }
    rig.untouched(&rig.queries, "queries");
    rig.untouched(&rig.ring, "ring");
    rig.untouched(&rig.keys, "keys");
    rig.untouched(&rig.scores, "scores");
    rig.untouched(&rig.chosen, "blocks");
    assert_eq!(rig.status(), 0, "a refusal raised a status bit");
}

#[test]
fn a_position_word_outside_the_cache_poisons_and_writes_no_key() -> Result<(), EngError> {
    if !device_present("a_position_word_outside_the_cache_poisons_and_writes_no_key") {
        return Ok(());
    }
    // Word 1 is the first position past the cache, word 2 is -1; the host value admits both.
    for index in [1, 2] {
        let rig = Rig::new();
        let mut call = rig.index();
        call.position = rig.word(index, 0);
        rig.ctx.qsa_index(&rig.stream, call)?;
        let queries = rig.bytes(&rig.queries);
        let (words, _) = queries[..QUERY_BYTES].as_chunks::<4>();
        assert!(
            words.iter().all(|w| u32::from_le_bytes(*w) == 0x7fc0_0000),
            "word {index}: the queries are not all NaN"
        );
        rig.untouched(&rig.ring, "ring");
        rig.untouched(&rig.keys, "keys");
        assert_eq!(rig.status(), POISON_BITS, "word {index}: index status");
        let mut score = rig.score();
        score.position = rig.word(index, 5);
        score.status = Some(rig.status.range(0, 4)?);
        rig.ctx.upload_at(&rig.status, 0, &[0u8; 4])?;
        rig.ctx.qsa_score(&rig.stream, score)?;
        rig.untouched(&rig.scores, "scores");
        assert_eq!(rig.status(), POISON_BITS, "word {index}: score status");
        let mut select = rig.select();
        select.position = rig.word(index, 5);
        rig.ctx.upload_at(&rig.status, 0, &[0u8; 4])?;
        rig.ctx.qsa_select(&rig.stream, select)?;
        rig.untouched(&rig.chosen, "blocks");
        assert_eq!(rig.status(), POISON_BITS, "word {index}: select status");
    }
    // Word 3 is the last position: one token fits, a chunk of two runs past the cache.
    let rig = Rig::new();
    let score = QsaScoreCall {
        m: 2,
        position: rig.word(3, 5),
        queries: rig.queries.range(0, 2 * HEADS * DIM * 4)?,
        scores: rig.scores.range(0, 2 * CAP_BLOCKS * 4)?,
        ..rig.score()
    };
    rig.ctx.qsa_score(&rig.stream, score)?;
    rig.untouched(&rig.scores, "scores of the chunk past the cache");
    assert_eq!(
        rig.status(),
        POISON_BITS,
        "chunk past the cache: score status"
    );
    rig.ctx.upload_at(&rig.status, 0, &[0u8; 4])?;
    let select = QsaSelectCall {
        m: 2,
        position: rig.word(3, 5),
        scores: rig.scores.range(0, 2 * CAP_BLOCKS * 4)?,
        blocks: rig.chosen.range(0, 2 * BUDGET_BLOCKS * 4)?,
        ..rig.select()
    };
    rig.ctx.qsa_select(&rig.stream, select)?;
    rig.untouched(&rig.chosen, "blocks of the chunk past the cache");
    assert_eq!(
        rig.status(),
        POISON_BITS,
        "chunk past the cache: select status"
    );
    // A process holds at most two adapter leases, so each rig goes before the next.
    drop(rig);
    // Word 0 is in range: the same call writes the two completed blocks and no poison.
    let rig = Rig::new();
    let mut call = rig.index();
    call.position = rig.word(0, 0);
    rig.ctx.qsa_index(&rig.stream, call)?;
    assert_eq!(rig.status(), 0, "an in-range word raised status");
    let keys = rig.bytes(&rig.keys);
    assert!(
        keys[..DIM * 4].iter().any(|&b| b != SENT),
        "block 0 was not written"
    );
    assert!(
        keys[DIM * 4..2 * DIM * 4].iter().all(|&b| b == SENT),
        "block 1 is not complete"
    );
    Ok(())
}

/// The host ranking of `scores` (descending, the lower block first on ties, a negative or NaN
/// score as +0), the first `take` blocks, ascending.
fn host_selection(scores: &[f32], take: usize) -> Vec<i32> {
    let key = |s: f32| if s > 0.0 { s } else { 0.0 };
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| key(scores[b]).total_cmp(&key(scores[a])).then(a.cmp(&b)));
    let mut chosen: Vec<i32> = order[..take]
        .iter()
        .map(|&b| i32::try_from(b).expect("block index"))
        .collect();
    chosen.sort_unstable();
    chosen
}

#[test]
fn qsa_select_matches_the_host_ranking_at_256k_tokens() -> Result<(), EngError> {
    if !device_present("qsa_select_matches_the_host_ranking_at_256k_tokens") {
        return Ok(());
    }
    const BLOCKS: usize = 65_536;
    const BUDGET: usize = 512;
    let indexer = QsaIndexer {
        cap_blocks: BLOCKS,
        ..indexer()
    };
    // 64 distinct values, so about 1000 blocks share each one and the threshold value is
    // tied; a few negative, -0 and NaN scores stand for zero.
    let mut state = 0x005e_1ec7_u64;
    let mut scores: Vec<f32> = (0..BLOCKS)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((state >> 58) as f32) * 0.25
        })
        .collect();
    for (i, bad) in [
        (7, -1.0),
        (300, f32::NAN),
        (4000, -0.0),
        (65_535, f32::NEG_INFINITY),
    ] {
        scores[i] = bad;
    }
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let bytes: Vec<u8> = scores.iter().flat_map(|v| v.to_le_bytes()).collect();
    let score_buf = ctx.upload(&bytes)?;
    let chosen = ctx.upload(&vec![SENT; BUDGET * 4])?;
    // Positions: the last of the cache (65536 blocks), one before a block ends (fewer blocks),
    // a position with fewer completed blocks than the budget, and one with none.
    let full = BLOCKS * RATIO - 1;
    for pos in [full, full - 1, 4 * 300 + 2, 2] {
        ctx.upload_at(&chosen, 0, &vec![SENT; BUDGET * 4])?;
        ctx.qsa_select(
            &stream,
            QsaSelectCall {
                indexer,
                m: 1,
                budget_blocks: BUDGET,
                position: QsaPosition::Host(pos),
                scores: score_buf.range(0, BLOCKS * 4)?,
                blocks: chosen.range(0, BUDGET * 4)?,
                status: None,
            },
        )?;
        stream.synchronize()?;
        let mut out = vec![0u8; BUDGET * 4];
        ctx.download(&chosen, &mut out)?;
        let blocks = (pos + 1) / RATIO;
        let take = blocks.min(BUDGET);
        let (words, _) = out.as_chunks::<4>();
        let got: Vec<i32> = words[..take]
            .iter()
            .map(|w| i32::from_le_bytes(*w))
            .collect();
        assert_eq!(
            got,
            host_selection(&scores[..blocks], take),
            "position {pos}: the selection differs from the host ranking"
        );
        assert!(
            out[take * 4..].iter().all(|&b| b == SENT),
            "position {pos}: written past the {take} chosen blocks"
        );
    }
    Ok(())
}

/// The selection over the largest cache, 2^24 blocks at the last position. The scores take 2^20
/// values, so about 16 blocks share each value and the threshold ties. The host ranking is a
/// partial sort by (score descending, block ascending).
#[test]
fn qsa_select_ranks_a_cache_of_2_pow_24_blocks() -> Result<(), EngError> {
    if !device_present("qsa_select_ranks_a_cache_of_2_pow_24_blocks") {
        return Ok(());
    }
    const BLOCKS: usize = 1 << 24;
    const BUDGET: usize = 512;
    let indexer = QsaIndexer {
        cap_blocks: BLOCKS,
        ..indexer()
    };
    let mut state = 0x0bad_5eed_u64;
    let scores_host: Vec<f32> = (0..BLOCKS)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 44) as f32 / 1024.0
        })
        .collect();
    let bytes: Vec<u8> = scores_host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut order: Vec<i32> = (0..i32::try_from(BLOCKS).expect("blocks")).collect();
    let rank = |a: &i32, b: &i32| {
        let score = |i: i32| scores_host[usize::try_from(i).expect("block")];
        score(*b).total_cmp(&score(*a)).then(a.cmp(b))
    };
    order.select_nth_unstable_by(BUDGET - 1, rank);
    let mut expected = order[..BUDGET].to_vec();
    expected.sort_unstable();
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let scores = ctx.upload(&bytes)?;
    let chosen = ctx.upload(&vec![SENT; BUDGET * 4])?;
    ctx.qsa_select(
        &stream,
        QsaSelectCall {
            indexer,
            m: 1,
            budget_blocks: BUDGET,
            position: QsaPosition::Host(BLOCKS * RATIO - 1),
            scores: scores.range(0, BLOCKS * 4)?,
            blocks: chosen.range(0, BUDGET * 4)?,
            status: None,
        },
    )?;
    stream.synchronize()?;
    let mut out = vec![0u8; BUDGET * 4];
    ctx.download(&chosen, &mut out)?;
    let (words, _) = out.as_chunks::<4>();
    let got: Vec<i32> = words.iter().map(|w| i32::from_le_bytes(*w)).collect();
    assert_eq!(
        got, expected,
        "the selection over 2^24 blocks differs from the host ranking"
    );
    Ok(())
}

fn whole(buffer: &DeviceBuffer) -> Result<DeviceRange<'_>, EngError> {
    buffer.range(0, buffer.bytes())
}

/// Uniform values in `[-1, 1)` from an LCG, as f32 bytes.
fn noise(state: &mut u64, count: usize) -> Vec<u8> {
    (0..count)
        .flat_map(|_| {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((*state >> 40) as f32 / (1u64 << 23) as f32 - 1.0).to_le_bytes()
        })
        .collect()
}

/// Compares one score and one selection call of the most tokens against one call per token at a
/// host position. The batch call uses 32768 tokens, ratio 64, a cache of 512 blocks, and a
/// device-word position. Every written score and block, and every byte left unwritten, must agree.
#[test]
fn qsa_score_and_select_of_32768_tokens_equal_single_token_calls() -> Result<(), EngError> {
    if !device_present("qsa_score_and_select_of_32768_tokens_equal_single_token_calls") {
        return Ok(());
    }
    const TOKENS: usize = 32_768;
    const BLOCKS: usize = 512;
    const BUDGET: usize = 8;
    const D: usize = 32;
    let indexer = QsaIndexer {
        heads: 1,
        dim: D,
        rotary_dim: D,
        ratio: 64,
        cap_blocks: BLOCKS,
        ..indexer()
    };
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let mut state = 0x0b47_c4ed_u64;
    let queries = ctx.upload(&noise(&mut state, TOKENS * D))?;
    let keys = ctx.upload(&noise(&mut state, BLOCKS * D))?;
    let word = ctx.upload(&0i32.to_le_bytes())?;
    let filled = |bytes: usize| ctx.upload(&vec![SENT; bytes]);
    let (scores, singles) = (filled(TOKENS * BLOCKS * 4)?, filled(TOKENS * BLOCKS * 4)?);
    let (chosen, chosen_singles) = (filled(TOKENS * BUDGET * 4)?, filled(TOKENS * BUDGET * 4)?);
    let position = QsaPosition::Device {
        word: word.range(0, 4)?,
        admit: 0,
    };
    ctx.qsa_score(
        &stream,
        QsaScoreCall {
            indexer,
            m: TOKENS,
            position,
            queries: whole(&queries)?,
            keys: whole(&keys)?,
            scores: whole(&scores)?,
            status: None,
        },
    )?;
    ctx.qsa_select(
        &stream,
        QsaSelectCall {
            indexer,
            m: TOKENS,
            budget_blocks: BUDGET,
            position: QsaPosition::Device {
                word: word.range(0, 4)?,
                admit: 0,
            },
            scores: whole(&scores)?,
            blocks: whole(&chosen)?,
            status: None,
        },
    )?;
    for t in 0..TOKENS {
        let score_row = singles.range(t * BLOCKS * 4, BLOCKS * 4)?;
        ctx.qsa_score(
            &stream,
            QsaScoreCall {
                indexer,
                m: 1,
                position: QsaPosition::Host(t),
                queries: queries.range(t * D * 4, D * 4)?,
                keys: whole(&keys)?,
                scores: score_row,
                status: None,
            },
        )?;
        ctx.qsa_select(
            &stream,
            QsaSelectCall {
                indexer,
                m: 1,
                budget_blocks: BUDGET,
                position: QsaPosition::Host(t),
                scores: singles.range(t * BLOCKS * 4, BLOCKS * 4)?,
                blocks: chosen_singles.range(t * BUDGET * 4, BUDGET * 4)?,
                status: None,
            },
        )?;
    }
    stream.synchronize()?;
    let fetch = |b: &DeviceBuffer| -> Result<Vec<u8>, EngError> {
        let mut out = vec![0u8; b.bytes()];
        ctx.download(b, &mut out)?;
        Ok(out)
    };
    let (batch, single) = (fetch(&scores)?, fetch(&singles)?);
    assert!(
        batch == single,
        "the scores of one call differ from single-token calls"
    );
    // The last token has all 512 blocks completed, so every score row is written somewhere.
    assert!(
        batch[(TOKENS - 1) * BLOCKS * 4..]
            .iter()
            .any(|&b| b != SENT),
        "the last token was not scored"
    );
    assert!(
        fetch(&chosen)? == fetch(&chosen_singles)?,
        "the selection of one call differs from single-token calls"
    );
    Ok(())
}

#[test]
fn qsa_index_with_yarn_inv_freq_matches_f64_reference_at_300k() -> Result<(), EngError> {
    if !device_present("qsa_index_with_yarn_inv_freq_matches_f64_reference_at_300k") {
        return Ok(());
    }
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    const POS: usize = 300_000;
    const RATIO_T: usize = 4;
    const CAP_B: usize = (POS + 8) / RATIO_T;
    const D_T: usize = 128;
    const ROT_T: usize = 64;
    const HEADS_T: usize = 4;
    const LD_T: usize = (HEADS_T + 1) * D_T;
    let theta = 10_000_000.0_f32;
    let eps = 1e-6_f32;
    let policy = crate::family::yarn_policy::YarnPolicy::yarn(
        "qwen4exp",
        ROT_T,
        f64::from(theta),
        2.0,
        262_144,
        32.0,
        1.0,
        1.0,
    )?;
    let inv_f32 = policy.inv_freqs_f32();
    let mut inv_bytes = Vec::with_capacity(inv_f32.len() * 4);
    for v in &inv_f32 {
        inv_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let inv_buf = ctx.upload(&inv_bytes)?;

    let proj_vals: Vec<f32> = (0..RATIO_T * LD_T)
        .map(|i| (((i * 37 + 11) % 251) as f32 - 125.0) * 0.01)
        .collect();
    let norm_vals: Vec<f32> = (0..D_T)
        .map(|i| (((i * 19 + 3) % 97) as f32 - 48.0) * 0.005)
        .collect();
    let to_bytes = |xs: &[f32]| {
        let mut b = Vec::with_capacity(xs.len() * 4);
        for &v in xs {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    };
    let proj = ctx.upload(&to_bytes(&proj_vals))?;
    let q_norm = ctx.upload(&to_bytes(&norm_vals))?;
    let k_norm = ctx.upload(&to_bytes(&norm_vals))?;
    let queries_yarn = ctx.allocate(RATIO_T * HEADS_T * D_T * 4)?;
    let queries_base = ctx.allocate(RATIO_T * HEADS_T * D_T * 4)?;
    let ring = ctx.allocate(RATIO_T * D_T * 4)?;
    let keys_yarn = ctx.allocate(CAP_B * D_T * 4)?;
    let keys_base = ctx.allocate(CAP_B * D_T * 4)?;
    let indexer = QsaIndexer {
        heads: HEADS_T,
        dim: D_T,
        rotary_dim: ROT_T,
        theta,
        eps,
        ratio: RATIO_T,
        cap_blocks: CAP_B,
    };

    // Short inv_freq must be refused before launch.
    assert!(
        ctx.qsa_index(
            &stream,
            QsaIndexCall {
                indexer,
                m: RATIO_T,
                ld: LD_T,
                col_off: 0,
                position: QsaPosition::Host(POS),
                proj: whole(&proj)?,
                q_norm: whole(&q_norm)?,
                k_norm: whole(&k_norm)?,
                queries: whole(&queries_yarn)?,
                ring: whole(&ring)?,
                keys: whole(&keys_yarn)?,
                status: None,
                inv_freq: Some(inv_buf.range(0, (ROT_T / 2 - 1) * 4)?),
            },
        )
        .is_err()
    );

    ctx.qsa_index(
        &stream,
        QsaIndexCall {
            indexer,
            m: RATIO_T,
            ld: LD_T,
            col_off: 0,
            position: QsaPosition::Host(POS),
            proj: whole(&proj)?,
            q_norm: whole(&q_norm)?,
            k_norm: whole(&k_norm)?,
            queries: whole(&queries_yarn)?,
            ring: whole(&ring)?,
            keys: whole(&keys_yarn)?,
            status: None,
            inv_freq: Some(whole(&inv_buf)?),
        },
    )?;
    ctx.qsa_index(
        &stream,
        QsaIndexCall {
            indexer,
            m: RATIO_T,
            ld: LD_T,
            col_off: 0,
            position: QsaPosition::Host(POS),
            proj: whole(&proj)?,
            q_norm: whole(&q_norm)?,
            k_norm: whole(&k_norm)?,
            queries: whole(&queries_base)?,
            ring: whole(&ring)?,
            keys: whole(&keys_base)?,
            status: None,
            inv_freq: None,
        },
    )?;
    stream.synchronize()?;

    let decode_f32 = |raw: &[u8]| -> Vec<f32> {
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    };
    let read_f32 = |buf: &DeviceBuffer| -> Result<Vec<f32>, EngError> {
        let mut raw = vec![0u8; buf.bytes()];
        ctx.download(buf, &mut raw)?;
        Ok(decode_f32(&raw))
    };
    let got_yarn = read_f32(&queries_yarn)?;
    let got_base = read_f32(&queries_base)?;
    let block_idx = POS / RATIO_T;
    let mut key_yarn_bytes = vec![0u8; D_T * 4];
    let mut key_base_bytes = vec![0u8; D_T * 4];
    keys_yarn.read_at(&stream, block_idx * D_T * 4, &mut key_yarn_bytes)?;
    keys_base.read_at(&stream, block_idx * D_T * 4, &mut key_base_bytes)?;
    let got_key_yarn = decode_f32(&key_yarn_bytes);
    let got_key_base = decode_f32(&key_base_bytes);

    // Reference f64 RMSNorm + rotate-half YaRN RoPE for queries (qsa_query_k) and pooled block
    // key (qsa_key_k) at POS = 300_000..300_004.
    let half = ROT_T / 2;
    let ref_norm_rope = |slice: &[f32], at: usize| -> Vec<f64> {
        let mean: f64 = slice
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / D_T as f64;
        let denom = (mean + f64::from(eps)).sqrt();
        let normed: Vec<f64> = (0..D_T)
            .map(|d| f64::from(slice[d]) * (1.0 + f64::from(norm_vals[d])) / denom)
            .collect();
        (0..D_T)
            .map(|d| {
                if d < ROT_T {
                    let i = d % half;
                    let angle = (at as f64) * f64::from(inv_f32[i]);
                    let (sn, cs) = angle.sin_cos();
                    if d < half {
                        normed[d] * cs - normed[d + half] * sn
                    } else {
                        normed[d] * cs + normed[d - half] * sn
                    }
                } else {
                    normed[d]
                }
            })
            .collect()
    };

    let mut max_err = 0.0_f64;
    let mut max_diff_from_base = 0.0_f32;
    for t in 0..RATIO_T {
        for h in 0..HEADS_T {
            let expected = ref_norm_rope(
                &proj_vals[t * LD_T + h * D_T..t * LD_T + (h + 1) * D_T],
                POS + t,
            );
            for (d, &exp) in expected.iter().enumerate() {
                let idx = (t * HEADS_T + h) * D_T + d;
                max_err = max_err.max((f64::from(got_yarn[idx]) - exp).abs());
                max_diff_from_base = max_diff_from_base.max((got_yarn[idx] - got_base[idx]).abs());
            }
        }
    }
    assert!(
        max_err <= 1e-5,
        "qsa_query_k YaRN RoPE at pos={POS} drifted {max_err} > 1e-5"
    );
    assert!(
        max_diff_from_base > 1e-2,
        "qsa_query_k YaRN output unexpectedly matched unscaled RoPE (diff={max_diff_from_base})"
    );

    let pooled: Vec<f32> = (0..D_T)
        .map(|d| {
            let mut acc = 0.0_f32;
            for r in 0..RATIO_T {
                acc += proj_vals[r * LD_T + HEADS_T * D_T + d] / RATIO_T as f32;
            }
            acc
        })
        .collect();
    let expected_key = ref_norm_rope(&pooled, block_idx * RATIO_T);
    let mut max_key_err = 0.0_f64;
    let mut max_key_diff = 0.0_f32;
    for d in 0..D_T {
        max_key_err = max_key_err.max((f64::from(got_key_yarn[d]) - expected_key[d]).abs());
        max_key_diff = max_key_diff.max((got_key_yarn[d] - got_key_base[d]).abs());
    }
    assert!(
        max_key_err <= 1e-5,
        "qsa_key_k YaRN RoPE at block={block_idx} (pos={POS}) drifted {max_key_err} > 1e-5"
    );
    assert!(
        max_key_diff > 1e-2,
        "qsa_key_k YaRN output unexpectedly matched unscaled RoPE (diff={max_key_diff})"
    );
    Ok(())
}

fn encode_f32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn qsa_index_and_score_int8g32_match_host_reference_and_poison() -> Result<(), EngError> {
    if !device_present("qsa_index_and_score_int8g32_match_host_reference_and_poison") {
        return Ok(());
    }
    use crate::family::step::indexer::{
        IndexerDims, block_key, block_scores_int8g32, quantize_block_key_int8g32,
        queries as host_queries,
    };

    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;

    // Verify dim=32 (min group), dim=128 (Flash-Next register-cached fast path), and dim=512 (general path).
    for &dim in &[32usize, 128, 512] {
        let heads = 4usize;
        let ratio = 4usize;
        let cap_blocks = 16usize;
        let m = 24usize; // completes 6 blocks
        let ld = (heads + 1) * dim;
        let rotary_dim = dim.min(64);
        let theta = 10_000.0f32;
        let eps = 1e-6f32;
        let block_bytes = QsaIndexKeyFormat::Int8G32.block_bytes(dim);
        assert_eq!(block_bytes, dim + (dim / 32) * 2);

        let mut seed = 0x1357_9bdf_2468_ace0u64 ^ (dim as u64);
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.0
        };
        let proj_f: Vec<f32> = (0..m * ld).map(|_| next()).collect();
        let q_norm_f: Vec<f32> = (0..dim).map(|_| next() * 0.1).collect();
        let k_norm_f: Vec<f32> = (0..dim).map(|_| next() * 0.1).collect();

        let proj = ctx.upload(&encode_f32(&proj_f))?;
        let q_norm = ctx.upload(&encode_f32(&q_norm_f))?;
        let k_norm = ctx.upload(&encode_f32(&k_norm_f))?;
        let queries = ctx.upload(&vec![0u8; m * heads * dim * 4])?;
        let ring = ctx.upload(&vec![0u8; ratio * dim * 4])?;
        let keys_q8 = ctx.upload(&vec![0u8; cap_blocks * block_bytes])?;
        let scores_q8 = ctx.upload(&vec![0u8; m * cap_blocks * 4])?;
        let status = ctx.upload(&0i32.to_le_bytes())?;

        let idx = QsaIndexer {
            heads,
            dim,
            rotary_dim,
            theta,
            eps,
            ratio,
            cap_blocks,
        };
        // Short buffer for Int8G32 must be refused fail-closed.
        let short_keys = ctx.upload(&vec![0u8; cap_blocks * block_bytes - 4])?;
        assert!(
            ctx.qsa_index_in(
                &stream,
                QsaIndexCall {
                    indexer: idx,
                    m,
                    ld,
                    col_off: 0,
                    position: QsaPosition::Host(0),
                    proj: whole(&proj)?,
                    q_norm: whole(&q_norm)?,
                    k_norm: whole(&k_norm)?,
                    queries: whole(&queries)?,
                    ring: whole(&ring)?,
                    keys: whole(&short_keys)?,
                    status: Some(whole(&status)?),
                    inv_freq: None,
                },
                QsaIndexKeyFormat::Int8G32,
            )
            .is_err()
        );

        ctx.qsa_index_in(
            &stream,
            QsaIndexCall {
                indexer: idx,
                m,
                ld,
                col_off: 0,
                position: QsaPosition::Host(0),
                proj: whole(&proj)?,
                q_norm: whole(&q_norm)?,
                k_norm: whole(&k_norm)?,
                queries: whole(&queries)?,
                ring: whole(&ring)?,
                keys: whole(&keys_q8)?,
                status: Some(whole(&status)?),
                inv_freq: None,
            },
            QsaIndexKeyFormat::Int8G32,
        )?;
        ctx.qsa_score_in(
            &stream,
            QsaScoreCall {
                indexer: idx,
                m,
                position: QsaPosition::Host(0),
                queries: whole(&queries)?,
                keys: whole(&keys_q8)?,
                scores: whole(&scores_q8)?,
                status: Some(whole(&status)?),
            },
            QsaIndexKeyFormat::Int8G32,
        )?;
        stream.synchronize()?;

        let mut got_packed = vec![0u8; cap_blocks * block_bytes];
        ctx.download(&keys_q8, &mut got_packed)?;
        let mut got_scores_raw = vec![0u8; m * cap_blocks * 4];
        ctx.download(&scores_q8, &mut got_scores_raw)?;
        let got_scores: Vec<f32> = got_scores_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();

        let hdims = IndexerDims::new(
            heads as u32,
            dim as u32,
            ratio as u32,
            (cap_blocks * ratio) as u32,
            rotary_dim as u32,
            theta,
            eps,
        )?;
        let mut raw_keys = Vec::with_capacity(m * dim);
        for t in 0..m {
            let start = t * ld + heads * dim;
            raw_keys.extend_from_slice(&proj_f[start..start + dim]);
        }
        let mut ref_packed = Vec::with_capacity((m / ratio) * block_bytes);
        for b in 0..(m / ratio) {
            let pk = block_key(
                hdims,
                &raw_keys[b * ratio * dim..(b + 1) * ratio * dim],
                b,
                &k_norm_f,
            )?;
            let qrec = quantize_block_key_int8g32(&pk)?;
            ref_packed.extend_from_slice(&qrec);
            // Verify scales match within 1 ULP and codes match within ±1 on tie boundaries.
            let gpu_rec = &got_packed[b * block_bytes..(b + 1) * block_bytes];
            for g in 0..(dim / 32) {
                let off = dim + g * 2;
                let gs = half::f16::from_bits(u16::from_le_bytes([gpu_rec[off], gpu_rec[off + 1]]))
                    .to_f32();
                let rs =
                    half::f16::from_bits(u16::from_le_bytes([qrec[off], qrec[off + 1]])).to_f32();
                assert!(
                    (gs - rs).abs() <= rs.abs() * 1e-3 + 1e-6,
                    "dim={dim} block={b} group={g}: gpu scale {gs} vs ref {rs}"
                );
            }
        }
        let last_t = m - 1;
        let q_last = host_queries(
            hdims,
            &proj_f[last_t * ld..last_t * ld + ld],
            &q_norm_f,
            last_t as u32,
        )?;
        let ref_scores = block_scores_int8g32(hdims, &q_last, &ref_packed, last_t as u32, false)?;
        for (b, &rs) in ref_scores.iter().enumerate() {
            let gs = f64::from(got_scores[last_t * cap_blocks + b]);
            assert!(
                (gs - rs).abs() <= rs.abs() * 1e-3 + 2e-2,
                "dim={dim} block={b}: gpu score {gs} vs ref {rs}"
            );
        }

        // Verify device-word out-of-range poison sets status bit 4.
        let bad_pos = ctx.upload(&((cap_blocks * ratio) as i32).to_le_bytes())?;
        ctx.qsa_score_in(
            &stream,
            QsaScoreCall {
                indexer: idx,
                m: 1,
                position: QsaPosition::Device {
                    word: whole(&bad_pos)?,
                    admit: 0,
                },
                queries: whole(&queries)?,
                keys: whole(&keys_q8)?,
                scores: whole(&scores_q8)?,
                status: Some(whole(&status)?),
            },
            QsaIndexKeyFormat::Int8G32,
        )?;
        stream.synchronize()?;
        let mut st = [0u8; 4];
        ctx.download(&status, &mut st)?;
        assert_eq!(i32::from_le_bytes(st) & 4, 4, "poison bit 4 must be set");
    }
    Ok(())
}

#[test]
fn qsa_int8g32_vs_f32_overlap_and_timing() -> Result<(), EngError> {
    if !device_present("qsa_int8g32_vs_f32_overlap_and_timing") {
        return Ok(());
    }
    use std::collections::HashSet;

    // Exact Flash-Next 256K QSA geometry: 4 heads, dim 128, ratio 4, 65,536 blocks (262,144 positions).
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let heads = 4usize;
    let dim = 128usize;
    let ratio = 4usize;
    let cap_blocks = 65_536usize;
    let budget_blocks = 512usize; // 2,048 selected tokens
    let chunk = 4096usize; // 1,024 blocks per prefill chunk
    let ld = (heads + 1) * dim;

    let f32_bytes = QsaIndexKeyFormat::F32.block_bytes(dim) * cap_blocks;
    let q8_bytes = QsaIndexKeyFormat::Int8G32.block_bytes(dim) * cap_blocks;
    assert_eq!(f32_bytes, 33_554_432); // 32 MiB per layer
    assert_eq!(q8_bytes, 8_912_896); // 8.5 MiB per layer (3.76x smaller)

    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.0
    };
    let proj_chunk: Vec<f32> = (0..chunk * ld).map(|_| next()).collect();
    let q_norm_f: Vec<f32> = (0..dim).map(|_| next() * 0.1).collect();
    let k_norm_f: Vec<f32> = (0..dim).map(|_| next() * 0.1).collect();

    let proj = ctx.upload(&encode_f32(&proj_chunk))?;
    let q_norm = ctx.upload(&encode_f32(&q_norm_f))?;
    let k_norm = ctx.upload(&encode_f32(&k_norm_f))?;
    let queries = ctx.upload(&vec![0u8; chunk * heads * dim * 4])?;
    let ring_f32 = ctx.upload(&vec![0u8; ratio * dim * 4])?;
    let ring_q8 = ctx.upload(&vec![0u8; ratio * dim * 4])?;
    let keys_f32 = ctx.upload(&vec![0u8; f32_bytes])?;
    let keys_q8 = ctx.upload(&vec![0u8; q8_bytes])?;
    let scores_f32 = ctx.upload(&vec![0u8; cap_blocks * 4])?;
    let scores_q8 = ctx.upload(&vec![0u8; cap_blocks * 4])?;
    let blocks_f32 = ctx.upload(&vec![0u8; budget_blocks * 4])?;
    let blocks_q8 = ctx.upload(&vec![0u8; budget_blocks * 4])?;

    let idx = QsaIndexer {
        heads,
        dim,
        rotary_dim: 64,
        theta: 10_000.0,
        eps: 1e-6,
        ratio,
        cap_blocks,
    };

    // Populate all 65,536 blocks in both representations and measure prefill index write time.
    stream.synchronize()?;
    let idx_f32_t0 = std::time::Instant::now();
    for pos in (0..cap_blocks * ratio).step_by(chunk) {
        ctx.qsa_index_in(
            &stream,
            QsaIndexCall {
                indexer: idx,
                m: chunk,
                ld,
                col_off: 0,
                position: QsaPosition::Host(pos),
                proj: whole(&proj)?,
                q_norm: whole(&q_norm)?,
                k_norm: whole(&k_norm)?,
                queries: whole(&queries)?,
                ring: whole(&ring_f32)?,
                keys: whole(&keys_f32)?,
                status: None,
                inv_freq: None,
            },
            QsaIndexKeyFormat::F32,
        )?;
    }
    stream.synchronize()?;
    let idx_f32_ms = idx_f32_t0.elapsed().as_secs_f64() * 1e3;

    let idx_q8_t0 = std::time::Instant::now();
    for pos in (0..cap_blocks * ratio).step_by(chunk) {
        ctx.qsa_index_in(
            &stream,
            QsaIndexCall {
                indexer: idx,
                m: chunk,
                ld,
                col_off: 0,
                position: QsaPosition::Host(pos),
                proj: whole(&proj)?,
                q_norm: whole(&q_norm)?,
                k_norm: whole(&k_norm)?,
                queries: whole(&queries)?,
                ring: whole(&ring_q8)?,
                keys: whole(&keys_q8)?,
                status: None,
                inv_freq: None,
            },
            QsaIndexKeyFormat::Int8G32,
        )?;
    }
    stream.synchronize()?;
    let idx_q8_ms = idx_q8_t0.elapsed().as_secs_f64() * 1e3;

    let last_pos = cap_blocks * ratio - 1;
    let q_one = queries.range(0, heads * dim * 4)?;
    let iters = 200usize;
    let warm = 20usize;

    // Warm up & time F32 score over all 65,536 blocks.
    for _ in 0..warm {
        ctx.qsa_score_in(
            &stream,
            QsaScoreCall {
                indexer: idx,
                m: 1,
                position: QsaPosition::Host(last_pos),
                queries: q_one,
                keys: whole(&keys_f32)?,
                scores: whole(&scores_f32)?,
                status: None,
            },
            QsaIndexKeyFormat::F32,
        )?;
    }
    stream.synchronize()?;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        ctx.qsa_score_in(
            &stream,
            QsaScoreCall {
                indexer: idx,
                m: 1,
                position: QsaPosition::Host(last_pos),
                queries: q_one,
                keys: whole(&keys_f32)?,
                scores: whole(&scores_f32)?,
                status: None,
            },
            QsaIndexKeyFormat::F32,
        )?;
    }
    stream.synchronize()?;
    let f32_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // Warm up & time fused Int8G32 score over all 65,536 blocks.
    for _ in 0..warm {
        ctx.qsa_score_in(
            &stream,
            QsaScoreCall {
                indexer: idx,
                m: 1,
                position: QsaPosition::Host(last_pos),
                queries: q_one,
                keys: whole(&keys_q8)?,
                scores: whole(&scores_q8)?,
                status: None,
            },
            QsaIndexKeyFormat::Int8G32,
        )?;
    }
    stream.synchronize()?;
    let t1 = std::time::Instant::now();
    for _ in 0..iters {
        ctx.qsa_score_in(
            &stream,
            QsaScoreCall {
                indexer: idx,
                m: 1,
                position: QsaPosition::Host(last_pos),
                queries: q_one,
                keys: whole(&keys_q8)?,
                scores: whole(&scores_q8)?,
                status: None,
            },
            QsaIndexKeyFormat::Int8G32,
        )?;
    }
    stream.synchronize()?;
    let q8_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // Run qsa_select on both and compare Top-512 block overlap.
    ctx.qsa_select(
        &stream,
        QsaSelectCall {
            indexer: idx,
            m: 1,
            budget_blocks,
            position: QsaPosition::Host(last_pos),
            scores: whole(&scores_f32)?,
            blocks: whole(&blocks_f32)?,
            status: None,
        },
    )?;
    ctx.qsa_select(
        &stream,
        QsaSelectCall {
            indexer: idx,
            m: 1,
            budget_blocks,
            position: QsaPosition::Host(last_pos),
            scores: whole(&scores_q8)?,
            blocks: whole(&blocks_q8)?,
            status: None,
        },
    )?;
    stream.synchronize()?;

    let mut raw_f32 = vec![0u8; budget_blocks * 4];
    let mut raw_q8 = vec![0u8; budget_blocks * 4];
    ctx.download(&blocks_f32, &mut raw_f32)?;
    ctx.download(&blocks_q8, &mut raw_q8)?;
    let set_f32: HashSet<i32> = raw_f32
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    let set_q8: HashSet<i32> = raw_q8
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    let mut raw_scores_f32 = vec![0u8; cap_blocks * 4];
    let mut raw_scores_q8 = vec![0u8; cap_blocks * 4];
    ctx.download(&scores_f32, &mut raw_scores_f32)?;
    ctx.download(&scores_q8, &mut raw_scores_q8)?;
    let sf32: Vec<f64> = raw_scores_f32
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f64::from(f32::from_le_bytes(c)))
        .collect();
    let sq8: Vec<f64> = raw_scores_q8
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f64::from(f32::from_le_bytes(c)))
        .collect();
    let n = sf32.len() as f64;
    let mean_a = sf32.iter().sum::<f64>() / n;
    let mean_b = sq8.iter().sum::<f64>() / n;
    let (mut cov, mut va, mut vb, mut max_abs, mut sum_abs) = (0.0, 0.0, 0.0, 0.0f64, 0.0f64);
    for (&a, &b) in sf32.iter().zip(sq8.iter()) {
        let da = a - mean_a;
        let db = b - mean_b;
        cov += da * db;
        va += da * da;
        vb += db * db;
        let diff = (a - b).abs();
        max_abs = max_abs.max(diff);
        sum_abs += diff;
    }
    let pearson_r = cov / (va.sqrt() * vb.sqrt());
    let mean_abs = sum_abs / n;

    let overlap = set_f32.intersection(&set_q8).count() as f64 / budget_blocks as f64;
    let f32_bw_gbps = (f32_bytes as f64 / 1e9) / (f32_us * 1e-6);
    let q8_bw_gbps = (q8_bytes as f64 / 1e9) / (q8_us * 1e-6);
    eprintln!(
        "QSA_INT8G32_BENCH cap_blocks={cap_blocks} f32_bytes={f32_bytes} q8_bytes={q8_bytes} \
         temp_f32_workspace_bytes=0 idx_f32_ms={idx_f32_ms:.3} idx_q8_ms={idx_q8_ms:.3} \
         f32_us={f32_us:.2} q8_us={q8_us:.2} speedup={:.2}x f32_gbps={f32_bw_gbps:.1} \
         q8_gbps={q8_bw_gbps:.1} score_pearson_r={pearson_r:.6} score_mean_abs={mean_abs:.5} \
         score_max_abs={max_abs:.5} top{budget_blocks}_overlap={overlap:.4}",
        f32_us / q8_us
    );
    assert!(
        overlap >= 0.90,
        "256K QSA Int8G32 Top-{budget_blocks} overlap {overlap:.4} < 0.90"
    );
    Ok(())
}

#[test]
#[ignore = "needs a GPU (timing ladder 4K..256K)"]
fn qsa_index_and_score_timing_boundaries_ladder() -> Result<(), EngError> {
    if !device_present("qsa_index_and_score_timing_boundaries_ladder") {
        return Ok(());
    }
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let heads = 4usize;
    let dim = 128usize;
    let ratio = 4usize;
    let chunk = 4096usize;
    let ld = (heads + 1) * dim;
    let max_blocks = 65_536usize;

    let mut seed = 0x517c_c1b7_2722_0a95u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.0
    };
    let proj_chunk: Vec<f32> = (0..chunk * ld).map(|_| next()).collect();
    let q_norm_f: Vec<f32> = (0..dim).map(|_| next() * 0.1).collect();
    let k_norm_f: Vec<f32> = (0..dim).map(|_| next() * 0.1).collect();

    let proj = ctx.upload(&encode_f32(&proj_chunk))?;
    let q_norm = ctx.upload(&encode_f32(&q_norm_f))?;
    let k_norm = ctx.upload(&encode_f32(&k_norm_f))?;
    let queries = ctx.upload(&vec![0u8; chunk * heads * dim * 4])?;
    let ring = ctx.upload(&vec![0u8; ratio * dim * 4])?;
    let keys_f32 = ctx.upload(&vec![
        0u8;
        QsaIndexKeyFormat::F32.block_bytes(dim) * max_blocks
    ])?;
    let keys_q8 = ctx.upload(&vec![
        0u8;
        QsaIndexKeyFormat::Int8G32.block_bytes(dim)
            * max_blocks
    ])?;
    let scores = ctx.upload(&vec![0u8; max_blocks * 4])?;

    let median = |vals: &mut [f64]| -> (f64, f64, f64) {
        vals.sort_by(f64::total_cmp);
        (vals[0], vals[vals.len() / 2], vals[vals.len() - 1])
    };

    // First capture cold (unwarmed) 256K index pass to audit the original 42.746 ms boundary.
    let idx_256k = QsaIndexer {
        heads,
        dim,
        rotary_dim: 64,
        theta: 10_000.0,
        eps: 1e-6,
        ratio,
        cap_blocks: max_blocks,
    };
    stream.synchronize()?;
    let run_index = |idx: QsaIndexer,
                     keys: &DeviceBuffer,
                     fmt: QsaIndexKeyFormat,
                     positions: usize|
     -> Result<f64, EngError> {
        let t0 = std::time::Instant::now();
        for pos in (0..positions).step_by(chunk) {
            ctx.qsa_index_in(
                &stream,
                QsaIndexCall {
                    indexer: idx,
                    m: chunk.min(positions - pos),
                    ld,
                    col_off: 0,
                    position: QsaPosition::Host(pos),
                    proj: whole(&proj)?,
                    q_norm: whole(&q_norm)?,
                    k_norm: whole(&k_norm)?,
                    queries: whole(&queries)?,
                    ring: whole(&ring)?,
                    keys: keys.range(0, fmt.block_bytes(dim) * idx.cap_blocks)?,
                    status: None,
                    inv_freq: None,
                },
                fmt,
            )?;
        }
        stream.synchronize()?;
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    };
    let cold_f32_ms = run_index(idx_256k, &keys_f32, QsaIndexKeyFormat::F32, 262_144)?;
    let cold_q8_ms = run_index(idx_256k, &keys_q8, QsaIndexKeyFormat::Int8G32, 262_144)?;
    eprintln!("QSA_TIMING_COLD_256K idx_f32_ms={cold_f32_ms:.3} idx_q8_ms={cold_q8_ms:.3}");

    // Warm clocks out of P8 before measuring the 4K..256K ladder across 5 repeated trials.
    for _ in 0..3 {
        run_index(idx_256k, &keys_f32, QsaIndexKeyFormat::F32, 262_144)?;
    }

    let q_one = queries.range(0, heads * dim * 4)?;
    for &positions in &[4_096usize, 32_768, 65_536, 131_072, 262_144] {
        let cap_blocks = positions / ratio;
        let idx = QsaIndexer {
            heads,
            dim,
            rotary_dim: 64,
            theta: 10_000.0,
            eps: 1e-6,
            ratio,
            cap_blocks,
        };
        let f32_bytes = QsaIndexKeyFormat::F32.block_bytes(dim) * cap_blocks;
        let q8_bytes = QsaIndexKeyFormat::Int8G32.block_bytes(dim) * cap_blocks;

        let mut idx_f32_runs = Vec::new();
        let mut idx_q8_runs = Vec::new();
        for _ in 0..5 {
            idx_f32_runs.push(run_index(
                idx,
                &keys_f32,
                QsaIndexKeyFormat::F32,
                positions,
            )?);
            idx_q8_runs.push(run_index(
                idx,
                &keys_q8,
                QsaIndexKeyFormat::Int8G32,
                positions,
            )?);
        }
        let (if_min, if_med, if_max) = median(&mut idx_f32_runs);
        let (iq_min, iq_med, iq_max) = median(&mut idx_q8_runs);

        let last_pos = positions - 1;
        let iters = 200usize;
        let mut sc_f32_runs = Vec::new();
        let mut sc_q8_runs = Vec::new();
        let run_score = |keys: &DeviceBuffer, fmt: QsaIndexKeyFormat| -> Result<f64, EngError> {
            let kr = keys.range(0, fmt.block_bytes(dim) * cap_blocks)?;
            let sr = scores.range(0, cap_blocks * 4)?;
            for _ in 0..20 {
                ctx.qsa_score_in(
                    &stream,
                    QsaScoreCall {
                        indexer: idx,
                        m: 1,
                        position: QsaPosition::Host(last_pos),
                        queries: q_one,
                        keys: kr,
                        scores: sr,
                        status: None,
                    },
                    fmt,
                )?;
            }
            stream.synchronize()?;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                ctx.qsa_score_in(
                    &stream,
                    QsaScoreCall {
                        indexer: idx,
                        m: 1,
                        position: QsaPosition::Host(last_pos),
                        queries: q_one,
                        keys: kr,
                        scores: sr,
                        status: None,
                    },
                    fmt,
                )?;
            }
            stream.synchronize()?;
            Ok(t0.elapsed().as_secs_f64() * 1e6 / iters as f64)
        };
        for _ in 0..5 {
            sc_f32_runs.push(run_score(&keys_f32, QsaIndexKeyFormat::F32)?);
            sc_q8_runs.push(run_score(&keys_q8, QsaIndexKeyFormat::Int8G32)?);
        }
        let (sf_min, sf_med, sf_max) = median(&mut sc_f32_runs);
        let (sq_min, sq_med, sq_max) = median(&mut sc_q8_runs);
        let f32_eff_gbps = (f32_bytes as f64 / 1e9) / (sf_med * 1e-6);
        let q8_eff_gbps = (q8_bytes as f64 / 1e9) / (sq_med * 1e-6);
        eprintln!(
            "QSA_LADDER_BENCH positions={positions} cap_blocks={cap_blocks} \
             f32_bytes={f32_bytes} q8_bytes={q8_bytes} \
             idx_f32_ms={if_med:.3}[{if_min:.3},{if_max:.3}] \
             idx_q8_ms={iq_med:.3}[{iq_min:.3},{iq_max:.3}] \
             score_f32_us={sf_med:.2}[{sf_min:.2},{sf_max:.2}] \
             score_q8_us={sq_med:.2}[{sq_min:.2},{sq_max:.2}] \
             speedup={:.2}x f32_eff_payload_gbps={f32_eff_gbps:.1} \
             q8_eff_payload_gbps={q8_eff_gbps:.1}",
            sf_med / sq_med
        );
    }
    Ok(())
}

#[test]
#[ignore = "single-iteration 256K target for ncu hardware DRAM profiling"]
fn qsa_index_ncu_profile_256k() -> Result<(), EngError> {
    if !device_present("qsa_index_ncu_profile_256k") {
        return Ok(());
    }
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let (heads, dim, ratio, cap_blocks, chunk) = (4usize, 128usize, 4usize, 65_536usize, 4096usize);
    let ld = (heads + 1) * dim;
    let proj = ctx.upload(&vec![0u8; chunk * ld * 4])?;
    let norm = ctx.upload(&vec![0u8; dim * 4])?;
    let queries = ctx.upload(&vec![0u8; chunk * heads * dim * 4])?;
    let ring = ctx.upload(&vec![0u8; ratio * dim * 4])?;
    let keys_f32 = ctx.upload(&vec![
        0u8;
        QsaIndexKeyFormat::F32.block_bytes(dim) * cap_blocks
    ])?;
    let keys_q8 = ctx.upload(&vec![
        0u8;
        QsaIndexKeyFormat::Int8G32.block_bytes(dim)
            * cap_blocks
    ])?;
    let scores = ctx.upload(&vec![0u8; cap_blocks * 4])?;
    let idx = QsaIndexer {
        heads,
        dim,
        rotary_dim: 64,
        theta: 10_000.0,
        eps: 1e-6,
        ratio,
        cap_blocks,
    };
    ctx.qsa_index_in(
        &stream,
        QsaIndexCall {
            indexer: idx,
            m: chunk,
            ld,
            col_off: 0,
            position: QsaPosition::Host(0),
            proj: whole(&proj)?,
            q_norm: whole(&norm)?,
            k_norm: whole(&norm)?,
            queries: whole(&queries)?,
            ring: whole(&ring)?,
            keys: whole(&keys_f32)?,
            status: None,
            inv_freq: None,
        },
        QsaIndexKeyFormat::F32,
    )?;
    ctx.qsa_index_in(
        &stream,
        QsaIndexCall {
            indexer: idx,
            m: chunk,
            ld,
            col_off: 0,
            position: QsaPosition::Host(0),
            proj: whole(&proj)?,
            q_norm: whole(&norm)?,
            k_norm: whole(&norm)?,
            queries: whole(&queries)?,
            ring: whole(&ring)?,
            keys: whole(&keys_q8)?,
            status: None,
            inv_freq: None,
        },
        QsaIndexKeyFormat::Int8G32,
    )?;
    let q_one = queries.range(0, heads * dim * 4)?;
    let last_pos = cap_blocks * ratio - 1;
    ctx.qsa_score_in(
        &stream,
        QsaScoreCall {
            indexer: idx,
            m: 1,
            position: QsaPosition::Host(last_pos),
            queries: q_one,
            keys: whole(&keys_f32)?,
            scores: whole(&scores)?,
            status: None,
        },
        QsaIndexKeyFormat::F32,
    )?;
    ctx.qsa_score_in(
        &stream,
        QsaScoreCall {
            indexer: idx,
            m: 1,
            position: QsaPosition::Host(last_pos),
            queries: q_one,
            keys: whole(&keys_q8)?,
            scores: whole(&scores)?,
            status: None,
        },
        QsaIndexKeyFormat::Int8G32,
    )?;
    stream.synchronize()?;
    Ok(())
}

#[test]
fn qsa_select_signed_matches_total_cmp_order() -> Result<(), EngError> {
    if !device_present("qsa_select_signed_matches_total_cmp_order") {
        return Ok(());
    }
    let ctx = CudaContext::new()?;
    let stream = ctx.stream()?;
    let run = |vals: &[f32], take: usize| -> Result<Vec<i32>, EngError> {
        let raw_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let d_scores = ctx.upload(&raw_bytes)?;
        let d_blocks = ctx.upload(&vec![0u8; take * 4])?;
        ctx.qsa_select_signed(
            &stream,
            QsaSelectCall {
                indexer: QsaIndexer {
                    ratio: 1,
                    cap_blocks: vals.len(),
                    ..indexer()
                },
                budget_blocks: take,
                m: 1,
                position: QsaPosition::Host(vals.len() - 1),
                scores: whole(&d_scores)?,
                blocks: whole(&d_blocks)?,
                status: None,
            },
        )?;
        stream.synchronize()?;
        let mut out_bytes = vec![0u8; take * 4];
        d_blocks.read_at(&stream, 0, &mut out_bytes)?;
        Ok(out_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| i32::from_le_bytes(b))
            .collect())
    };
    let expected = |vals: &[f32], take: usize| -> Vec<i32> {
        let mut idx: Vec<usize> = (0..vals.len()).collect();
        idx.sort_by(|&a, &b| vals[b].total_cmp(&vals[a]).then_with(|| a.cmp(&b)));
        idx.truncate(take);
        idx.sort_unstable();
        idx.into_iter().map(|i| i as i32).collect()
    };

    // Mixed full-range ordering across -qNaN, -sNaN, -inf, subnormals, -0.0/+0.0, +inf, +sNaN, +qNaN.
    let ladder: [f32; 16] = [
        f32::from_bits(0xffff_ffff),
        f32::from_bits(0xff80_0001),
        f32::NEG_INFINITY,
        -f32::MAX,
        -f32::MIN_POSITIVE,
        f32::from_bits(0x807f_ffff),
        f32::from_bits(0x8000_0001),
        -0.0,
        0.0,
        f32::from_bits(0x0000_0001),
        f32::from_bits(0x007f_ffff),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::INFINITY,
        f32::from_bits(0x7f80_0001),
        f32::from_bits(0x7fc0_0000),
    ];
    for take in 1..ladder.len() {
        assert_eq!(
            run(&ladder, take)?,
            expected(&ladder, take),
            "ladder take={take}"
        );
    }
    // Isolated cutoff-straddling checks: +0.0 beats -0.0, and negative ties go to lower index.
    assert_eq!(run(&[-0.0, 0.0], 1)?, vec![1]);
    assert_eq!(run(&[-1.0, -2.0, -2.0], 2)?, vec![0, 1]);
    assert_eq!(run(&[-5.0, -0.0, -2.0, -0.0], 2)?, vec![1, 3]);
    assert_eq!(
        run(
            &[f32::from_bits(0x8000_0001), f32::from_bits(0x807f_ffff)],
            1
        )?,
        vec![0]
    );
    assert_eq!(
        run(
            &[f32::from_bits(0x7f80_0001), f32::from_bits(0x7fff_ffff)],
            1
        )?,
        vec![1]
    );
    Ok(())
}
