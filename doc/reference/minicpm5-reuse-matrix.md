# MiniCPM5 reuse matrix

What the shared engine already provides for MiniCPM5-15B-A2.5B, what it lacks,
and where the family must declare a fact. Verified against the worktree at
`39a93a2d08` plus this slice's edits; every row names the code it rests on.
Byte figures are F32 and computed with `wa` (queries in the slice handoff).

## Geometry (published `config.json`)

28 layers (layer 0 dense, 1..27 routed), hidden 2048, 32 query heads and 2 KV
heads of 128 (GQA group 16), RoPE theta 5,000,000, RMS norm eps 1e-6, SiLU,
160 experts with top-16, `moe_intermediate_size` 512, one shared expert,
`routed_scaling_factor` 3.66, `n_group`/`topk_group` 1 and `norm_topk_prob` true
(the `MiniCPM5MoeConfig` defaults; `config.json` omits them), vocabulary 130560,
head separate from the embeddings in both artifacts.

| Item | F32 bytes | Device form |
|---|---|---|
| routed layer, 3 expert planes | 2,013,265,920 (1.9 GiB) | Q4_K super-blocks as published |
| routed layer, dense tensors | 118,768,256 | Q4_K, Q8_0 router |
| dense layer 0 | 306,200,576 | Q4_K |
| embeddings, head | 1,069,547,520 each | Q4_K, Q6_K |
| whole file | | 9,115,883,936 (slice 1 receipt) |

## Weights (`family/layer_weights.rs`)

| MiniCPM5 need | Shared shape | Verdict |
|---|---|---|
| layer 0 `ffn_gate`/`ffn_up`/`ffn_down` | `FeedForwardWeights::Dense { gate, up, down }` (`:61-66`) | reuse |
| layers 1..27 router, experts, shared expert | `FeedForwardWeights::Moe { router, experts, shared }` (`:67-71`) | reuse |
| attention q, k, v, o | `AttentionWeights { q, k, v, o, .. }` | reuse |
| attention output gate (`attn_gate`, sigmoid, `attn_out = attn * sigmoid(gate)`) | no field; no family uses one (`rg attn_gate` over `family/`, `weights/`: none) | **gap**: add an optional gate projection to `AttentionWeights` and the multiply to the shared attention; MiniCPM5 is the first consumer |
| per-layer dense vs routed | `FamilySpec` has no leading-dense field; Raon-1 decides in its own code (`raon1/cuda.rs:245`, `reference.rs:1238` over `spec.leading_dense`) | **gap**: declare the dense layer count in the shared spec and resolve `LayerWeights` from it |
| router: sigmoid scores, selection by score + `exp_probs_b.bias`, weights normalized, x 3.66 | `Router::{SoftmaxTopK { renorm }, SigmoidTopK, SigmoidGroup { groups }}` (`family/spec.rs:10-19`); `config.rs:168` and `host_shape.rs:73` match only `SoftmaxTopK`; `route.rs:29-30` knows the renorm flag | **gap**: a `SigmoidTopK` selection with an expert bias and a scale; `FamilySpec` has no scale field (Nemotron 3.5 folds its scale in its own forward). Extend the shared router, with Raon-1 (sigmoid + bias, its own scale) as the regression |
| q/k norms | `q_norm`/`k_norm` tensors exist; MiniCPM5 has none | leave unset |

## Step (`family/step/`)

The host reference (`family/minicpm/minicpm5/reference.rs`) is an oracle and
never a production path. The production step is the shared `Walk` over
`LoopStep`/`Visit` once the two gaps above exist in it: `Mixer::Attend` with
RoPE, GQA 16 and the output gate; `Forward::Dense` on layer 0 and
`Forward::Routed` with the biased sigmoid router on the rest. Slice 3 lands that
step host-first and then as a `TappedStep` (the DSpark roadmap's capture seam,
`docs/plans/minicpm5-dspark.md`). Raon-1's `LoopStep` is the precedent for the
routed half.

## Device kernels

Not read in this slice. Slice 3 qualifies, in this order: the dequantizing GEMV
and GEMM paths for Q4_K/Q6_K/Q8_0 at hidden 2048 and 130560 outputs; the MoE
expert path for 160 experts of 512 intermediate with top-16 and one shared
expert (`TierPlan` in `family/mem/moe_context.rs:453` sizes the expert tiers);
the router kernel for sigmoid + bias + scale; attention with 32/2 heads and the
output gate; RMSNorm at eps 1e-6 and RoPE at theta 5e6.

## Memory geometry and integration points

The brief's names, as they exist in this tree:

| Brief name | In the tree | Role for MiniCPM5 |
|---|---|---|
| `TierPlan` | `family/mem/moe_context.rs:453` | the expert tiers of a 27-layer, 160-expert model |
| `Honeycomb` | the session-parking NVMe spill (`family/step/pooled_host.rs:83`, `state_disk.rs:1192`; quota gauge at `server/metrics.rs:1496`); its state descriptors are the shared parked-state format (`SessionParkStore`, `family/session_park.rs:3430`) and `StepDiskTier` (`state_disk.rs:570`) | MiniCPM5's KV (28 layers, 32/2 heads of 128) is parked through the shared cache types the step owns, never a family layout; off while a drafter runs |
| `LoopArena`, `ResourceLedger`, `VirtualExpertPool` | doc comments only (`family/mem/phase_residency.rs:761`, `residency_transition.rs:6`) | none yet |
| | `plan_context` (`family/engine_announce.rs:79`) over `ContextBudget`/`Reserve` | sizes the context from the plan |
| | `MemoryHeadroomInput` (`family/mem/resource_cost.rs:500`) | the admission input |
| | `ResidencyManager` (`server/residency.rs:308`) | supervises the worker's resident set |

No parallel allocators, expert caches, schedulers or persistence: the family
declares facts (the leading dense count, the router variant and scale, the gate
projection) and the shared machinery does the work.

## Integration contract

The host reference (`family/minicpm/minicpm5/reference.rs`) is test-only
(`#[cfg(test)]`, checked by clippy on the production lib) and is never a serve
path. Production MiniCPM5 runs through the shared `Recipe` and `LoopStep`:
the family declares its facts in `FamilySpec` and the shared step, routing,
quantization and memory machinery executes them.

| Component | In the tree today | What MiniCPM5 declares |
|---|---|---|
| `TierPlan` | `family/mem/moe_context.rs:453` | 27 routed layers of 160 experts (512 intermediate) plus one shared expert; the dense layer 0 |
| `ResidencyManager` | `server/residency.rs:308` | the resident set the context plan needs (`plan_context`, `MemoryHeadroomInput`) |
| Honeycomb spill | `SessionParkStore`, `StepDiskTier` | nothing family-specific: the shared cache types are parked |
| `VirtualExpertPool`, `LoopArena`, `ResourceLedger` | doc comments only (`family/mem/phase_residency.rs:761`, `residency_transition.rs:6`) | consumers when they land as shared modules; no MiniCPM5 version is written before them |

MiniCPM5 stays one family among interchangeable models: a session's state,
parking and residency descriptors are the shared ones, so collaborative
inference across families is unchanged.

## Qualification order

1. Matched-weight CPU parity: the `dequant` arm of the parity test (this
   slice). No production qualification before it passes.
2. Matched-weight CUDA parity: the same dumps against the device step, after
   the shared `LoopStep` lands (slice 3). No production qualification before
   it passes either.
3. Serving qualification: greedy parity, sampling, cancellation, restoration,
   throughput, latency, energy and memory.
4. DSpark: a separate opt-in increment after the base model serves correctly
   (`docs/plans/minicpm5-dspark.md`).

GitHub origin stays on hold; artifacts stay local.
