//! Safe launch wrappers and pure plan/sizing functions of the chunked-prefill kernels.
//! Attention: `attn_prep_chunk`, the chunk KV write for both cache formats, and
//! `attn_prefill`, the flash-style prefill attention with its KV-split plan. DeltaNet:
//! `gdn_scan_seq`, the value-sliced sequential gated-delta scan over a chunk, with the gated
//! output RMSNorm, and the reused decode conv (`gdn_conv`, called unedited with `m = M`) that
//! feeds it. MoE: `swiglu_rows`, the M-row SwiGLU of the MoE path.
//!
//! This tree follows the recipe of `resident/` (its doc says how to add a kernel). It uses one file
//! per kernel: `prefill/<n>.rs` with `prefill/<n>/tests.rs`, declared by one line at the end of
//! this file. The raw FFI lives in the child modules of `native/prefill.rs`. A wrapper checks every
//! argument, then queues its kernels on a [`DeviceStream`] and returns. It allocates nothing,
//! copies nothing, and never synchronizes. It converts every range with `raw_range` and queues it
//! through `launch_on` with `Claim::of` and `require_apart`.
//!
//! Prefill is eager and no launch reads or writes a `StepParams` field. `p0` and `m` are launch
//! arguments. The host checks them before any launch, and the device checks them again. A bound
//! violation ORs mask 8 of the optional prefill status word. `kernels::cuda` calls into `family`
//! only to name a capability gate's refusal in the hardware capability record. The other
//! family-facing helpers here already do the same (`kv_ring::ring_admits`). Every geometry value
//! stays a run-time argument of the entries, the plan, and the sizing. The compiled attention case
//! is head_dim 256 with 8 query heads per kv head. The compiled DeltaNet case is head_dim 128. Any
//! other value is a typed refusal before any launch.
//!
//! This parent carries no staging attribute (like `resident/mod.rs`): it holds no code, and
//! each child file carries its own.

// One `pub(crate) mod <n>;` line per kernel, alphabetical, below this line.
pub(crate) mod attn_full_rows;
pub(crate) mod attn_prefill;
pub(crate) mod attn_prep_chunk;
pub(crate) mod dense_chunk_gemm;
pub(crate) mod flint_qk;
pub(crate) mod gdn_scan_seq;
pub(crate) mod gemm_dq;
pub(crate) mod gemm_q;
pub(crate) mod grouped;
pub(crate) mod kv8_dequant;
pub(crate) mod row_ops;
pub(crate) mod swiglu_rows;
