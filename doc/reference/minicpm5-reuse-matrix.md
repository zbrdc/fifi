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
| `Honeycomb` | KV residency over GPU, peer GPU, host RAM and NVMe: the simulator `sched/honeycomb_sim.rs`, `HoneycombCostShadow` (`family/session_park.rs:1810`), `HoneycombStorageConfig` (`family/step/dormant_stage.rs:53`); the parked-state format is `SessionParkStore` (`session_park.rs:3430`) and `StepDiskTier` (`state_disk.rs:570`) | MiniCPM5's KV (28 layers, 32/2 heads of 128) is parked through the shared cache types the step owns, never a family layout; off while a drafter runs |
| `VirtualExpertPool` | plan name. Landed as the raw expert staging pool behind `FIFI_EXPERT_RAW_STAGE_POOL` on `task/virtualization-wave1` (commit 444a666a01, worktree `b0a52aa09/virtualization-integrate/wt`), 17 commits ahead of main and unmerged: on neither main nor this tree | consumed through the shared step once the wave lands; no MiniCPM5 version before it |
| `LoopArena` | plan name. The LoopStep workspace arena behind `FIFI_LOOP_ARENA`, same branch (585b3a7467) | same |
| `ResourceLedger` | plan name. The accounting lands with c5869895af on the same branch; on main only its admission bridge `MemoryHeadroomInput` (`family/mem/resource_cost.rs:500`), named in comments | the admission input; the ledger itself when the wave lands |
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
| `VirtualExpertPool`, `LoopArena`, `ResourceLedger` | `task/virtualization-wave1`, unmerged (`FIFI_EXPERT_RAW_STAGE_POOL`, `FIFI_LOOP_ARENA`, the ledger accounting) | consumers when the wave lands, through the shared step; no MiniCPM5 version is written before them |

MiniCPM5 stays one family among interchangeable models: a session's state,
parking and residency descriptors are the shared ones, so collaborative
inference across families is unchanged.

## Audit 2026-12-04, before slice 3

Every row above was re-read in this tree (`090e1cfb7c` plus this slice) and on
main (`435cf0c8df`); `doc/reference/optimization-switch-lifecycle.md` on main
names the landed forms.

- **The step already has MiniCPM5's routing form.** `moe::Router::Sigmoid {
  bias }` (`family/step/moe.rs:54`) selects by sigmoid plus a per-expert bias
  with the shared expert entering whole, and its launch carries a `scale`
  (`HostRoundedRoute`, `moe.rs:954`): Inkling-2's `Forward::StackedRouted` runs
  on it. MiniCPM5's stacks are separate `ffn_gate_exps`/`ffn_up_exps`/
  `ffn_down_exps` 3-D tensors, which is `Forward::Routed(moe::Names { stacks })`,
  not the fused gate-up of `StackedRouted`. What stays a gap: the spec-level
  `Router` (`family/spec.rs:10`) has no biased sigmoid, `FamilySpec` has no
  scale field, and the kernel's weight normalization and host rounding must be
  checked against the reference's kept sets and weights on the matched-weight
  dumps (the exact-tie rule applies) before the reuse is called.
- **The attention output gate is a gap.** No shared attention path multiplies
  the attended rows by `sigmoid(gate)` (`attend/latent.rs` gates a latent
  carried between steps, a different thing). `AttentionWeights` takes an
  optional gate projection and the shared attention the multiply; MiniCPM5 is
  the first consumer.
- **The leading dense layer is a gap.** `FamilySpec` has no field for it; the
  spec declares the count and `LayerWeights` resolves layer 0 as `Dense`.
- **Three of the brief's components are in flight, not on main.**
  `task/virtualization-wave1` (`b0a52aa09/virtualization-integrate/wt`, tip
  8d84a398dc, 17 commits ahead of main, last touched 2026-12-02) carries the
  ResourceLedger accounting, the VirtualExpertPool raw staging and the LoopStep
  workspace arena, each default-off. MiniCPM5 reaches them through the shared
  step when that branch lands; nothing in the family waits on them.
- **On main now:** `Recipe`/`Visit`/`Walk` (`family/recipe.rs:61-96`,
  `family/step/recipe.rs:97,652`), `Mixer::Attend`/`Forward` (`step/recipe.rs:194,219`),
  `TierPlan`, `ResidencyManager`, the Honeycomb parking types, and the host
  ledger (`FIFI_HOST_LEDGER`). `LoopStep` is Qwen's concrete step
  (`family/qwen/cuda/step.rs:95`), the precedent for the device half.

### Slice 3 order

1. Rebase onto main; land the three shared-step gaps above with their existing
   consumers as regressions (Raon-1 and Inkling-2 for routing, every attention
   family for the optional gate).
2. MiniCPM5's `Recipe`: layer 0 `Forward::Dense`, layers 1 to 27
   `Forward::Routed` with the biased sigmoid router and the shared expert;
   `Mixer::Attend { scoring: Scoring::Rotary, slot }` with the output gate.
   The host `Walk` runs against the same dumps under the frozen rule
   (`qualification/minicpm5-parity/gate-rules.json`), then the device step.
3. Memory and residency through the shared machinery only: `TierPlan` sizes
   the 27 by 160 expert tiers, `plan_context` and `MemoryHeadroomInput`
   admit, `ResidencyManager` supervises, and the shared cache types park through
   `SessionParkStore` and `StepDiskTier`. No family allocator, expert cache,
   scheduler or persistence is written.
4. Matched-weight CUDA parity under the frozen rule, then serving
   qualification; DSpark last, after the base model serves
   (`docs/plans/minicpm5-dspark.md`).
5. The positive architecture ratchet, with the first production step: a test
   that runs MiniCPM5's recipe through the shared `Walk`/`LoopStep` and
   asserts the resource owners by name (the arena, the expert pool, the
   ledgers, the residency manager), so convergence is verified by execution
   and not only by the line budgets. Qwen4 takes the same test.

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
