//! The shared resident step on one device: what a model's forward pass needs that is not its
//! own math.
//!
//! A step runs a chunk of token rows layer by layer. Decoding is a chunk of one row, so prefill
//! and decode share one walk. [`walk`] holds that walk around a model's layers: the pieces of a
//! feed, the bounds, and the head rows. [`rows`] holds the [`rows::Device`] seam and the
//! activation rows that a projection reads. It also holds the projections, chosen by the type of
//! each weight tensor.
//!
//! [`ffn`] holds the gated feed-forward block over those projections. [`moe`] holds the routed
//! block of a router, a shared expert, and the kept experts. [`experts`] holds the routed expert
//! projections of a chunk. [`site`] holds the residual sites: the plain add and the routed
//! two-stream site. [`depth`] is the depth-attention site, attention residuals over depth.
//!
//! [`delta`] and [`attend`] are the mixers of a visit: the gated delta rule and the gated full
//! attention. Each runs over one row or a chunk. A chunk that a model declares with
//! [`recipe::Model::verify_window`] may have several rows. Even so, the one-row rule serves
//! that chunk row by row so each row keeps the bits of a one-row step. A prompt's chunk takes the
//! chunk scan.
//!
//! [`layout`] describes the byte geometry of a step's carried state using pure host arithmetic.
//! That geometry covers attention planes, non-pageable recurrent slabs, sliding-window ring bounds,
//! checkpoint intervals, checksums, and disk-tier slab spans. [`state`] is what a step carries from
//! token to token: the rings, records, and cache planes of its visits. [`keep`] copies the part of
//! the state that cannot be cut back to an earlier position. Thus a later request can resume from
//! that position. [`scratch`] is where a step's scratch comes from: one declaration both plans
//! and allocates it. [`head`] is the final norm and the projection onto the vocabulary. [`replay`]
//! records one-row or budgeted multi-layout steps and replays them under a session VRAM limit with
//! generation-based invalidation. [`async_pipe`] tracks a bounded two-round in-flight decode
//! pipeline with overshoot correction and deferred resource release. [`verify`] wires shared
//! multi-row speculative verification, recurrent rollback, and multi-round coordination over any
//! step backend. [`tail`] is the token tail of a decode step: the embedding gather before it
//! and the pick after it, on the device.
//!
//! [`recipe`] is a model's list of layers, each naming its tensors, and the one walk over them. A
//! model supplies that list, its widths and the rows it works in.

#[allow(
    dead_code,
    reason = "host builds compile and test the shared async decode pipeline; CUDA families adopt it incrementally"
)]
pub(crate) mod async_pipe;
#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "the shared step modules are live on native-Metal builds through metal_runner and on CUDA families; the allow covers host builds where no family compiles them"
    )
)]
pub(crate) mod attend;
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "backend-agnostic Quest-style min/max block-summary sketch geometry and host oracle"
    )
)]
pub(crate) mod block_sketch;
#[cfg(feature = "native-cuda")]
pub(crate) mod card_device;
pub mod cassette;
#[allow(
    dead_code,
    reason = "host builds compile and test causal rolling-prefix chunk identity; CUDA families adopt StepDormantExecutor incrementally"
)]
pub(crate) mod chunk_identity;
#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "the shared step modules are live on native-Metal builds through metal_runner and on CUDA families; the allow covers host builds where no family compiles them"
    )
)]
pub(crate) mod conv;
#[cfg(any(feature = "native-cuda", test))]
pub(crate) mod cow_kv;
#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "the shared step modules are live on native-Metal builds through metal_runner and on CUDA families; the allow covers host builds where no family compiles them"
    )
)]
pub(crate) mod delta;
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "shared immutable dense/attention weight block descriptors and placement evaluator; consumed by LoopStep CUDA serving and host qualification tests"
    )
)]
pub(crate) mod dense_blocks;
#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "the shared step modules are live on native-Metal builds through metal_runner and on CUDA families; the allow covers host builds where no family compiles them"
    )
)]
pub(crate) mod depth;
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged: the device kernel's parity test is the first reader of the reference"
    )
)]
pub(crate) mod derived_attention;
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "staged: nothing reads a derived page before the code-domain kernel"
    )
)]
pub(crate) mod derived_state;
#[cfg(feature = "native-cuda")]
pub(crate) mod device_step;
#[cfg(feature = "native-cuda")]
pub(crate) mod dormant_exec;
#[allow(
    dead_code,
    reason = "host builds compile and test dormant recall layout and adaptive top-k policy; CUDA families adopt DormantRecallStage incrementally"
)]
pub(crate) mod dormant_stage;
#[allow(
    dead_code,
    reason = "host builds compile and test the normed-embedding RMSNorm; CUDA card_device adopts it as the only production caller"
)]
pub(crate) mod embed_norm;
#[allow(
    dead_code,
    reason = "host builds compile and test routed-expert host spillover planning; CUDA loaders consume it via expert_store"
)]
pub mod expert_placement;
#[cfg(feature = "native-cuda")]
pub(crate) mod expert_store;
#[cfg(feature = "native-cuda")]
pub(crate) mod expert_store_ungated;
#[cfg(feature = "native-cuda")]
pub(crate) mod experts;
#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "the shared step modules are live on native-Metal builds through metal_runner and on CUDA families; the allow covers host builds where no family compiles them"
    )
)]
pub(crate) mod ffn;
#[allow(
    dead_code,
    reason = "shared gated/sparse/PLE CUDA raw staging and selection helpers; adopted by Slice 4B-2B serving"
)]
pub(crate) mod gated_cuda_load;
#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "the shared step modules are live on native-Metal builds through metal_runner and on CUDA families; the allow covers host builds where no family compiles them"
    )
)]
pub(crate) mod head;
#[allow(
    dead_code,
    reason = "portable host recurrent and KV state backing adopted across CPU and hybrid families"
)]
pub(crate) mod host_state;
pub(crate) mod indexer;
pub(crate) mod input_rows;
#[cfg(feature = "native-cuda")]
pub(crate) mod keep;
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "shared decode-vs-prefill and speculative-verify KL gate exercised by unit and device tests"
    )
)]
pub(crate) mod kl_gate;
pub(crate) mod kv_prefetch;
#[allow(
    dead_code,
    reason = "host builds compile and test the shared step state layout; CUDA families adopt it incrementally"
)]
pub(crate) mod layout;
pub(crate) mod loop_shape;
pub(crate) mod loop_step;
#[cfg(feature = "native-cuda")]
pub(crate) mod mailbox_decode;
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "shared Mamba-2 device mixer staged for Walk/LoopStep integration"
    )
)]
pub(crate) mod mamba;
#[cfg(all(
    feature = "native-metal",
    feature = "native-ane",
    target_os = "macos",
    target_arch = "aarch64"
))]
pub(crate) mod metal_ane;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) mod metal_dflash2;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
#[allow(
    dead_code,
    reason = "shared hybrid GDP/DSA/latent-MoE Metal runner used by nemochonk::metal_serve"
)]
pub(crate) mod metal_hybrid_step;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
#[allow(
    dead_code,
    reason = "shared Metal cassette swap and opt-in moe-heat collector used by MetalStepRunner and MetalHybridStep"
)]
pub(crate) mod metal_moe_heat;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
#[allow(
    dead_code,
    reason = "shared Metal PooledSessions adapter staged behind opt-in FIFI_METAL_POOLED_SESSIONS"
)]
pub(crate) mod metal_pooled;
pub(crate) mod metal_profile;
#[cfg(all(
    test,
    feature = "native-metal",
    target_os = "macos",
    target_arch = "aarch64"
))]
pub(crate) mod metal_qual;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
#[allow(
    dead_code,
    reason = "the Metal step runner serves Qwen3.6, Mellum and Inkling-2 Mini through metal_serve; the allow covers runner items no family reads yet"
)]
pub(crate) mod metal_runner;
#[cfg_attr(
    not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "pure opt-in flag and chunk parsers tested on all targets"
    )
)]
pub(crate) mod metal_serve;
#[cfg(all(
    test,
    feature = "native-metal",
    target_os = "macos",
    target_arch = "aarch64"
))]
mod metal_tests;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
#[allow(
    dead_code,
    reason = "shared Metal multi-row batched decode window staged behind opt-in FIFI_METAL_BATCHED_WINDOW"
)]
pub(crate) mod metal_window;
#[cfg_attr(
    not(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(
        dead_code,
        reason = "host builds compile and test the shared MoE dispatch policy; CUDA and Metal families run forward_on"
    )
)]
pub(crate) mod moe;
#[cfg(feature = "native-cuda")]
pub(crate) mod moe_heat_gpu;
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "host builds compile and test LatentUngatedConfig validation; CUDA LoopStep runs execution"
    )
)]
pub(crate) mod moe_ungated;
pub(crate) mod packed_topk;
#[allow(
    dead_code,
    reason = "host builds compile and test peer tier config, slot LRU, and layout accounting; CUDA builds exercise PeerKvTier incrementally"
)]
pub(crate) mod peer_tier;
#[cfg(feature = "native-cuda")]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "shared Gemma-family PLE execution block consumed by GemmaStep toward Bolt E4B migration"
    )
)]
pub(crate) mod ple_gemma;
#[cfg(feature = "native-cuda")]
pub(crate) mod pooled_host;
/// Prefill geometry flags: the strict value parsers and the fixed-geometry route check that
/// the routes of a family share.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "host builds compile the parsers for their tests; the routes that admit a geometry are CUDA-gated"
    )
)]
pub(crate) mod prefill_geometry;
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "host builds compile and test progressive KV arbitration; CUDA step hosts open coordinators at serve startup"
    )
)]
pub(crate) mod progressive_kv;
#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "the shared step modules are live on native-Metal builds through metal_runner and on CUDA families; the allow covers host builds where no family compiles them"
    )
)]
pub(crate) mod recipe;
#[allow(
    dead_code,
    reason = "host builds compile and test the multi-layout graph budget policy; CUDA families adopt ReplayTable incrementally"
)]
pub(crate) mod replay;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) mod route;
#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "the shared step modules are live on native-Metal builds through metal_runner and on CUDA families; the allow covers host builds where no family compiles them"
    )
)]
pub(crate) mod rows;
#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "the shared step modules are live on native-Metal builds through metal_runner and on CUDA families; the allow covers host builds where no family compiles them"
    )
)]
pub(crate) mod scratch;
#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(
        dead_code,
        reason = "shared section timing algebra, capability status, and ping-pong bank machine tested on all targets"
    )
)]
pub(crate) mod section_timing;
#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "the shared step modules are live on native-Metal builds through metal_runner and on CUDA families; the allow covers host builds where no family compiles them"
    )
)]
pub(crate) mod site;
#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(
        dead_code,
        reason = "portable snapshot types used by CUDA families and host tests"
    )
)]
pub(crate) mod snapshot;
#[allow(
    dead_code,
    reason = "host builds compile and test the shared sparse geometry and basis; CUDA builds expose diagnostic receipts and counters for tests and incremental family adoption"
)]
pub(crate) mod sparse_exec;
#[cfg(all(feature = "native-cuda", target_os = "linux"))]
pub(crate) mod spec_host;
#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "the shared step modules are live on native-Metal builds through metal_runner and on CUDA families; the allow covers host builds where no family compiles them"
    )
)]
pub(crate) mod state;
#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(
        dead_code,
        reason = "portable versioned step disk adapter used by CUDA families and host tests"
    )
)]
pub(crate) mod state_disk;
#[cfg(feature = "native-cuda")]
pub(crate) mod stepper;
#[cfg(feature = "native-cuda")]
pub(crate) mod tail;
#[allow(
    dead_code,
    reason = "shared DFlash2 tapped speculative contract used by CUDA spec_host and Metal serving"
)]
pub(crate) mod tapped_spec;
#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "the shared step modules are live on native-Metal builds through metal_runner and on CUDA families; the allow covers builds where only a subset of trunk_recipe items are reached"
    )
)]
pub(crate) mod trunk_recipe;
#[allow(
    dead_code,
    reason = "shared speculative verify adapter adopted incrementally by device families"
)]
pub(crate) mod verify;
#[cfg(feature = "native-vulkan")]
#[allow(
    dead_code,
    reason = "staged Vulkan dense step runner verified by GPU text-generation tests before server wiring"
)]
pub(crate) mod vulkan_runner;
#[allow(
    dead_code,
    reason = "helpers used by native-vulkan serving and host contract tests"
)]
pub(crate) mod vulkan_serve;
#[cfg(any(
    feature = "native-cuda",
    feature = "native-vulkan",
    all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
))]
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(
        dead_code,
        reason = "the shared step modules are live on native-Metal builds through metal_runner and on CUDA families; the allow covers host builds where no family compiles them"
    )
)]
pub(crate) mod walk;
/// Window-level decode conformance record per executor path. Preflight surfaces this static host
/// data as an Info check, with evidence pointers in its module doc.
pub(crate) mod window_conformance;
/// Serial-versus-window parity sweep over any [`DeviceStep`]. The families' device tests call it
/// with their steps.
#[cfg(all(test, feature = "native-cuda"))]
pub(crate) mod window_parity;

/// Shared exact direct-launch row contract. Up to this many rows, the shared decode paths use
/// row-invariant arithmetic proven bit-exact against one-row serial execution. The multi-column
/// decode matvec covers 1..=8 columns. The fused SwiGLU q8 kernel covers 1..=8 slots. Every
/// row-dependent decode threshold stays at or below this width until a backend conformance test
/// extends the contract. Caller windows are sized at runtime. Each executor chunks caller windows
/// at its own qualified `direct_window_rows` width, so a larger caller window never widens a device
/// launch without evidence.
///
/// That proof covers each operation in device unit tests with synthetic fixtures. It does not
/// cover the served multi-session pooled window, which is measured rather than assumed. An
/// admitted CUDA run tested the pooled window parity probe in December 2026 at direct
/// width 8. That run evaluated eight sessions over eight windows on a real routed Qwen3.6
/// checkpoint. It compared each pooled logits row with the same session's one-row decode at the
/// same positions. In the eight-session arm, 5 to 8 of 8 rows differed per session. The largest
/// absolute logit difference over all arms ran from 0.164 to 1.025. 4 of 160 compared window rows
/// changed their greedy token. Pooled-window exactness is therefore unqualified at this width,
/// and this eight-row direct bound stays the safe reference. Extend the contract only with a
/// backend conformance test that covers the pooled window.
pub(crate) const EXACT_BATCH_ROWS: usize = 8;

/// Resolve a runtime caller/plan request to the direct width currently qualified for exact composed
/// execution. This is deliberately a clamp, not a scheduler window limit. Callers may request more
/// rows and chunk them, while an unqualified direct launch can never grow implicitly.
#[cfg_attr(
    not(any(
        feature = "native-cuda",
        all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64")
    )),
    allow(
        dead_code,
        reason = "called by native CUDA and MLX step owners and their feature-gated unit tests"
    )
)]
pub(crate) fn qualified_direct_rows(requested: usize) -> usize {
    requested.clamp(1, EXACT_BATCH_ROWS)
}

/// The phase clock of a step records the device time and the host time of each phase. One shared
/// timing event backs every mark. The clock itself builds with the CUDA backend. The phases
/// and their totals are plain host code.
#[cfg_attr(
    not(any(test, feature = "native-cuda")),
    allow(
        dead_code,
        reason = "the phases and the totals of the step clock are read by the CUDA step owners and by their tests; the allow covers host builds without the CUDA backend"
    )
)]
pub(crate) mod phase_clock;

/// Pure geometry gate for `Int8G32` step attention: group 4 or 8 at head dimension 256,
/// or group 8 or 16 at head dimension 128.
#[cfg_attr(
    not(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(dead_code, reason = "called by device attend modules and unit tests")
)]
pub(crate) fn q8_kv_geometry_ok(heads: usize, kv_heads: usize, head_dim: usize) -> bool {
    kv_heads > 0
        && ((head_dim == 256 && (heads == 8 * kv_heads || heads == 4 * kv_heads))
            || (head_dim == 128 && (heads == 8 * kv_heads || heads == 16 * kv_heads)))
}

/// Pure geometry gate for genuine packed step attention (`kv_packed_attn.cu`):
/// `(D=256, G in {4, 8})` or `(D=128, G in {8, 16})`.
pub(crate) fn packed_kv_geometry_ok(heads: usize, kv_heads: usize, head_dim: usize) -> bool {
    kv_heads > 0
        && heads.is_multiple_of(kv_heads)
        && matches!(
            (head_dim, heads / kv_heads),
            (256, 8) | (256, 4) | (128, 8) | (128, 16)
        )
}

/// Returns `true` for a `pair` that selects a genuine packed low-bit or asymmetric K/V
/// representation executed through `kv_packed_attn.cu`. This excludes uniform `F16`, `F32`,
/// or `Int8G32`.
pub(crate) fn is_packed_kv_pair(pair: crate::family::kv_format::KvPlanePair) -> bool {
    use crate::family::kv_format::KvFormat;
    let is_f16 = pair.k == KvFormat::F16 && pair.v == KvFormat::F16;
    let is_f32 = pair.k == KvFormat::F32 && pair.v == KvFormat::F32;
    let is_q8 = pair.k == layout::KV_INT8_G32 && pair.v == layout::KV_INT8_G32;
    !is_f16 && !is_f32 && !is_q8
}

/// Parses an explicit `FIFI_STEP_KV_FORMAT` override. It returns `Some(true)`
/// for `q8`/`int8`/`1`/`on`/`true`, `Some(false)` for `f16`/`fp16`/`0`/`off`/`false`, or `None`
/// for unset or unrecognized values.
pub(crate) fn parse_step_kv_format_override(raw: Option<&str>) -> Option<bool> {
    let v = raw?.trim();
    if v.eq_ignore_ascii_case("q8")
        || v.eq_ignore_ascii_case("int8")
        || v == "1"
        || v.eq_ignore_ascii_case("on")
        || v.eq_ignore_ascii_case("true")
    {
        Some(true)
    } else if v.eq_ignore_ascii_case("f16")
        || v.eq_ignore_ascii_case("fp16")
        || v == "0"
        || v.eq_ignore_ascii_case("off")
        || v.eq_ignore_ascii_case("false")
    {
        Some(false)
    } else {
        None
    }
}

/// Parses an explicit `FIFI_STEP_KV_FORMAT` value into an authoritative [`KvPlanePair`].
/// Preserves legacy `q8`/`int8`/`1`/`on`/`true` and `f16`/`fp16`/`0`/`off`/`false` toggles while
/// admitting explicit research-only packed specifications (`int4_g32`, `int4_g64`,
/// `int4_asym_g32`, `int6_g32`, `int5_g32`, `k8v4_sym`, `k8v4_asym`, `k6v4_sym`).
pub(crate) fn parse_step_kv_plane_pair(
    raw: Option<&str>,
) -> Result<Option<crate::family::kv_format::KvPlanePair>, crate::EngError> {
    use crate::family::kv_format::{KvFormat, KvPlanePair, KvTransformMeta};
    let Some(raw) = raw else {
        return Ok(None);
    };
    let v = raw.trim();
    if v.is_empty() {
        return Ok(None);
    }
    if let Some(q8) = parse_step_kv_format_override(Some(v)) {
        let fmt = if q8 {
            layout::KV_INT8_G32
        } else {
            KvFormat::F16
        };
        return Ok(Some(KvPlanePair::uniform(fmt, KvTransformMeta::NONE)));
    }
    let pair = KvPlanePair::parse_spec(v)?;
    Ok(Some(pair))
}

/// True for any `pair` among the 8 compiled packed `(k, v)` kernel pairs implemented in
/// `kv_packed_attn.cu` (`mode_pair_supported`).
pub(crate) const fn is_compiled_packed_kv_pair(
    pair: crate::family::kv_format::KvPlanePair,
) -> bool {
    use crate::family::kv_format::KvFormat;
    matches!(
        (pair.k, pair.v),
        (KvFormat::INT4_G32, KvFormat::INT4_G32)
            | (KvFormat::INT4_G64, KvFormat::INT4_G64)
            | (KvFormat::INT4_ASYM_G32, KvFormat::INT4_ASYM_G32)
            | (KvFormat::INT6_G32, KvFormat::INT6_G32)
            | (KvFormat::INT5_G32, KvFormat::INT5_G32)
            | (KvFormat::INT8_G32, KvFormat::INT4_G32)
            | (KvFormat::INT8_G32, KvFormat::INT4_ASYM_G32)
            | (KvFormat::INT6_G32, KvFormat::INT4_G32)
    )
}

/// Resolves the active [`KvPlanePair`] for a step geometry. All packed representations stay
/// strictly opt-in and default-off until independent qualification. The resolver fails closed on
/// any unimplemented representation or asymmetric combination.
pub(crate) fn resolve_step_kv_plane_pair(
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    raw_override: Option<&str>,
    default_q8_on: bool,
) -> Result<crate::family::kv_format::KvPlanePair, crate::EngError> {
    use crate::family::kv_format::{KvFormat, KvPlanePair, KvTransformMeta};
    if let Some(pair) = parse_step_kv_plane_pair(raw_override)? {
        if is_packed_kv_pair(pair) {
            if !is_compiled_packed_kv_pair(pair) {
                return Err(crate::EngError::BadRequest(format!(
                    "FIFI_STEP_KV_FORMAT={} is not implemented by the packed LoopStep attention kernels",
                    pair.canonical_label()
                )));
            }
            if !packed_kv_geometry_ok(heads, kv_heads, head_dim) {
                return Err(crate::EngError::BadRequest(format!(
                    "FIFI_STEP_KV_FORMAT={} requires (head_dim=256, G in {{4,8}}) or (head_dim=128, G in {{8,16}}) (got heads={heads}, kv_heads={kv_heads}, head_dim={head_dim})",
                    pair.spec_tag()
                )));
            }
            return Ok(pair);
        }
        if pair.k == KvFormat::F16 && pair.v == KvFormat::F16 {
            return Ok(pair);
        }
        if pair.k == layout::KV_INT8_G32 && pair.v == layout::KV_INT8_G32 {
            if !q8_kv_geometry_ok(heads, kv_heads, head_dim) {
                // An explicit compact form the step kernels cannot run is refused and said so,
                // rather than silently becoming F16 where no caller can see why.
                crate::family::hardware_capability::record_refusal(
                    "step.kv_precision",
                    &format!(
                        "Int8G32 needs (head_dim=256, G in {{4,8}}) or (head_dim=128, G in {{8,16}}); this model is ({heads}/{kv_heads}/{head_dim})"
                    ),
                );
                return Ok(KvPlanePair::uniform(KvFormat::F16, KvTransformMeta::NONE));
            }
            return Ok(pair);
        }
        return Err(crate::EngError::BadRequest(format!(
            "FIFI_STEP_KV_FORMAT={} is not supported on LoopStep (supported: f16, q8, and compiled packed pairs)",
            pair.canonical_label()
        )));
    }
    let fmt = if default_q8_on && q8_kv_geometry_ok(heads, kv_heads, head_dim) {
        layout::KV_INT8_G32
    } else {
        KvFormat::F16
    };
    Ok(KvPlanePair::uniform(fmt, KvTransformMeta::NONE))
}

/// Reads `FIFI_STEP_KV_FORMAT` and resolves the active [`KvPlanePair`] against `default_q8_on`.
pub(crate) fn step_kv_plane_pair_with_default(
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    default_q8_on: bool,
) -> Result<crate::family::kv_format::KvPlanePair, crate::EngError> {
    let raw = crate::env_switch::read_env_opt(
        "FIFI_STEP_KV_FORMAT",
        std::env::var("FIFI_STEP_KV_FORMAT"),
    )
    .map_err(crate::EngError::BadRequest)?;
    resolve_step_kv_plane_pair(heads, kv_heads, head_dim, raw.as_deref(), default_q8_on)
}

/// Whether the operator explicitly authorized the experimental KV path: a compact form that runs
/// on this target but carries no numerical qualification for it.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "called by CUDA LoopStep")
)]
pub(crate) fn step_kv_experimental_opt_in() -> bool {
    std::env::var("FIFI_STEP_KV_EXPERIMENTAL")
        .ok()
        .as_deref()
        .and_then(|raw| crate::env_switch::parse_bool_word(raw, false))
        .unwrap_or(false)
}

/// Requires `FIFI_STEP_KV_EXPERIMENTAL=1` for an unqualified non-float KV plane pair on a
/// `LoopStep` plan without an explicit `kv_pair`.
#[cfg_attr(
    not(feature = "native-cuda"),
    allow(dead_code, reason = "called by CUDA LoopStep planning")
)]
pub(crate) fn check_spec_kv_experimental(
    explicit_pair: Option<crate::family::kv_format::KvPlanePair>,
    q8_default_on: bool,
    resolved: crate::family::kv_format::KvPlanePair,
    experimental_opt_in: bool,
) -> Result<(), crate::EngError> {
    if explicit_pair.is_some()
        || q8_default_on
        || (resolved.k.is_float() && resolved.v.is_float())
        || experimental_opt_in
    {
        return Ok(());
    }
    Err(crate::EngError::BadRequest(format!(
        "FIFI_STEP_KV_FORMAT={} is unqualified for this model/device; set FIFI_STEP_KV_EXPERIMENTAL=1 to opt in",
        resolved.spec_tag()
    )))
}

#[cfg(test)]
mod step_kv_format_tests {
    use super::parse_step_kv_plane_pair;
    use crate::family::kv_format::KvFormat;

    fn format(raw: Option<&str>) -> KvFormat {
        parse_step_kv_plane_pair(raw).unwrap().unwrap().k
    }

    #[test]
    fn unset_is_the_qualified_default_not_an_override() {
        assert!(parse_step_kv_plane_pair(None).unwrap().is_none());
        assert!(parse_step_kv_plane_pair(Some("")).unwrap().is_none());
    }

    #[test]
    fn legacy_int8_words_stay_supported() {
        for word in ["q8", "INT8", "1", "on", "true", " q8 "] {
            assert_eq!(format(Some(word)), super::layout::KV_INT8_G32, "{word:?}");
        }
    }

    #[test]
    fn legacy_f16_words_stay_supported() {
        for word in ["f16", "FP16", "0", "off", "false"] {
            assert_eq!(format(Some(word)), KvFormat::F16, "{word:?}");
        }
    }

    #[test]
    fn a_malformed_word_is_refused_not_treated_as_unset() {
        for word in ["bogus", "maybe", "8", "q8!", "yes"] {
            assert!(parse_step_kv_plane_pair(Some(word)).is_err(), "{word:?}");
        }
    }

    #[test]
    fn bf16_parses_but_is_refused_by_the_loopstep_resolver() {
        let pair = parse_step_kv_plane_pair(Some("bf16")).unwrap().unwrap();
        assert_eq!(pair.k, KvFormat::Bf16);
        assert!(super::resolve_step_kv_plane_pair(16, 2, 256, Some("bf16"), true).is_err());
    }

    #[test]
    fn unqualified_non_float_kv_requires_experimental_opt_in() {
        use crate::family::kv_format::{KvPlanePair, KvTransformMeta};

        let f16 = KvPlanePair::uniform(KvFormat::F16, KvTransformMeta::NONE);
        let q8 = KvPlanePair::uniform(super::layout::KV_INT8_G32, KvTransformMeta::NONE);

        assert!(super::check_spec_kv_experimental(None, true, q8, false).is_ok());
        assert!(super::check_spec_kv_experimental(Some(q8), false, q8, false).is_ok());
        assert!(super::check_spec_kv_experimental(None, false, f16, false).is_ok());
        let err = super::check_spec_kv_experimental(None, false, q8, false)
            .expect_err("unqualified q8 must require FIFI_STEP_KV_EXPERIMENTAL=1");
        assert!(err.describe().contains("FIFI_STEP_KV_EXPERIMENTAL=1"));
        assert!(super::check_spec_kv_experimental(None, false, q8, true).is_ok());
    }
}
