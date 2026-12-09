//! The shared resident step on one device: what a model's forward pass needs that is not its
//! own math.
//!
//! A step runs a chunk of token rows layer by layer, and decoding is the chunk of one row, so
//! prefill and decode are one walk. [`walk`] holds that walk around a model's layers: the pieces
//! of a feed, the bounds and the head rows. [`rows`] holds the [`rows::Device`] seam, the
//! activation rows a projection reads and the projections themselves, chosen by the type of each
//! weight tensor.
//!
//! [`ffn`] holds the gated feed-forward block over those projections, [`moe`] the routed block
//! of a router, a shared expert and the kept experts, [`experts`] the routed expert projections
//! of a chunk, and [`site`] the residual sites: the plain add and the routed
//! two-stream site. [`depth`] is the depth-attention site, attention residuals over depth.
//!
//! [`delta`] and [`attend`] are the mixers of a visit: the gated delta rule and the gated full
//! attention, each over one row or a chunk. A chunk a model declares a verify window
//! ([`recipe::Model::verify_window`]) is served row by row by the one-row rule even though it
//! has several rows, so each of its rows keeps the bits of a one-row step; a prompt's chunk
//! takes the chunk scan.
//!
//! [`layout`] describes the byte geometry of a step's carried state (attention planes,
//! non-pageable recurrent slabs, sliding-window ring bounds, checkpoint intervals, checksums and
//! disk-tier slab spans) using pure host arithmetic. [`state`] is what a step carries from token
//! to token: the rings, records and cache planes of its visits. [`keep`] copies the part of it
//! that cannot be cut back to an earlier position, so a later request can start from that
//! position. [`scratch`] is where a step's scratch comes from: one declaration both plans and
//! allocates it. [`head`] is the final norm and the projection onto the vocabulary, and
//! [`cert_head`] adds lossless certified quantized greedy screening over vocabulary rows.
//! [`replay`] records one-row or budgeted multi-layout steps and replays them under a session
//! VRAM limit with generation-based invalidation. [`async_pipe`] tracks a bounded two-round
//! in-flight decode pipeline with overshoot correction and deferred resource release. [`verify`]
//! wires shared multi-row speculative verification, recurrent rollback, certified greedy draws,
//! and multi-round coordination over any step backend. [`tail`]
//! is the token tail of a decode step: the embedding gather before it and the pick after it, on
//! the device.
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
#[allow(
    dead_code,
    reason = "host builds compile and test the certified quantized greedy head; CUDA families adopt it incrementally"
)]
pub(crate) mod cert_head;
#[allow(
    dead_code,
    reason = "host builds compile and test causal rolling-prefix chunk identity; CUDA families adopt StepDormantExecutor incrementally"
)]
pub(crate) mod chunk_identity;
#[cfg(any(
    feature = "native-cuda",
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
#[cfg(any(
    feature = "native-cuda",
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
    reason = "host builds compile and test routed-expert host spillover planning; CUDA loaders consume it via expert_store"
)]
pub(crate) mod expert_placement;
#[cfg(feature = "native-cuda")]
pub(crate) mod expert_store;
#[cfg(feature = "native-cuda")]
pub(crate) mod experts;
#[cfg(any(
    feature = "native-cuda",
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
#[cfg(any(
    feature = "native-cuda",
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
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
#[allow(
    dead_code,
    reason = "staged Metal projection accelerator for safetensors families"
)]
pub(crate) mod inkling_metal;
#[cfg_attr(
    not(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")),
    allow(
        dead_code,
        reason = "checked Metal safetensors bounds helpers shared with macOS Metal builds and tested across host targets"
    )
)]
pub(crate) mod inkling_metal_bounds;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) mod inkling_metal_decode;
#[cfg(all(feature = "native-metal", target_os = "macos", target_arch = "aarch64"))]
pub(crate) mod inkling_metal_prefill;
pub(crate) mod inkling_pooled;
pub(crate) mod input_rows;
#[cfg(feature = "native-cuda")]
pub(crate) mod keep;
#[allow(
    dead_code,
    reason = "host builds compile and test the shared step state layout; CUDA families adopt it incrementally"
)]
pub(crate) mod layout;
#[cfg(all(
    feature = "native-metal",
    feature = "native-ane",
    target_os = "macos",
    target_arch = "aarch64"
))]
pub(crate) mod metal_ane;
#[cfg(all(
    test,
    feature = "native-metal",
    target_os = "macos",
    target_arch = "aarch64"
))]
mod metal_qual;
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
#[allow(
    dead_code,
    reason = "host builds compile and test peer tier config, slot LRU, and layout accounting; CUDA builds exercise PeerKvTier incrementally"
)]
pub(crate) mod peer_tier;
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
#[cfg(any(
    feature = "native-cuda",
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
    reason = "shared speculative verify adapter adopted incrementally by device families"
)]
pub(crate) mod verify;
#[cfg(any(
    feature = "native-cuda",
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

/// Pure geometry gate for `Int8G32` step attention: group 4 or 8 and head dimension 256.
#[cfg_attr(
    not(any(
        feature = "native-cuda",
        all(feature = "native-metal", target_os = "macos", target_arch = "aarch64")
    )),
    allow(dead_code, reason = "called by device attend modules and unit tests")
)]
pub(crate) fn q8_kv_geometry_ok(heads: usize, kv_heads: usize, head_dim: usize) -> bool {
    kv_heads > 0 && (heads == 8 * kv_heads || heads == 4 * kv_heads) && head_dim == 256
}

/// Parses an explicit `FIFI_STEP_KV_FORMAT` override: `Some(true)` for `q8`/`int8`/`1`/`on`/`true`,
/// `Some(false)` for `f16`/`fp16`/`0`/`off`/`false`, or `None` when unset/unrecognized.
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

/// Resolves whether `Int8G32` KV caches are enabled given an optional env override and a
/// model-specific `default_on` policy, subject to [`q8_kv_geometry_ok`].
pub(crate) fn resolve_step_q8_kv(
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    env_override: Option<bool>,
    default_on: bool,
) -> bool {
    env_override.unwrap_or(default_on) && q8_kv_geometry_ok(heads, kv_heads, head_dim)
}

/// Resolves `Int8G32` KV cache activation on compatible attention layers (`group` in `{4, 8}`,
/// `head_dim = 256`) using `FIFI_STEP_KV_FORMAT` when explicitly set, otherwise `default_on`.
pub(crate) fn step_q8_kv_enabled_with_default(
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    default_on: bool,
) -> bool {
    let raw = std::env::var("FIFI_STEP_KV_FORMAT").ok();
    resolve_step_q8_kv(
        heads,
        kv_heads,
        head_dim,
        parse_step_kv_format_override(raw.as_deref()),
        default_on,
    )
}
