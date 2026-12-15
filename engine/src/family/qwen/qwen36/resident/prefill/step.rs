//! Chunk step assembly, without a page pool.
//!
//! `prefill` runs `T` prompt tokens. It splits them into chunks of at most `chunk_rows` tokens
//! (each part at most the depth-aware size of `kv_plan::depth_ranges`, so the score matrix of a deep
//! chunk stays within its budget) and runs each chunk layer by layer: layer 1 over all rows, then layer 2, and so on. A chunk of one
//! row runs the same blocks with `T = 1`. Every chunk but the last runs in `Prompt` mode, and the
//! last chunk runs in the requested mode. The head reads the last row only, except `Window`,
//! which reads every row.
//!
//! Synchronizations of one chunk with `L` layers, `D` DeltaNet layers, and `S = ceil(T / s)` parts
//! of the recurrence (`delta::gated_delta_recurrence`): the token-start import 1, then the routing
//! mode of the decoder. `Routing::Host` (the reference) reads the probabilities and imports the
//! sorted pairs of every layer (2 per layer, none for the last layer of a `Prompt` chunk);
//! `Routing::Device` (the default) makes none in a layer and instead
//! evaluates the layer output every `EVAL_CADENCE` layers (see below) plus the one health readback
//! of the chunk (the stacked router sums). Then `S` per DeltaNet layer when `S > 1` (one evaluation
//! of the operands and `S - 1` part boundaries) and none when `S = 1`, one final `evaluate`, and
//! the readbacks of the one-token step for the last row. So `Routing::Host` makes `2 L` in
//! `Prompt` and `2 L + 3`, `2 L + 4`, `2 L + 5` in `Generate`, `Logits`, and `Record` (8, 11, 12,
//! and 13 on the four-layer test model). `Routing::Device` makes `1 + cadence + 1 + 1` in
//! `Prompt` (6 on the test model with a cadence evaluate per layer) and one more per head readback
//! (7, 8, and 9 in `Generate`, `Logits`, and `Record`). The qualification build counts them
//! exactly.
//!
//! The retire cap of the adapter is a flat 512 MiB while a chunk runs and the previous cap (the
//! decoder's `DECODE_RETIRE_CAP`) afterwards, on every path. A chunk routes as its decoder holds:
//! `Routing::Host` calls the host-routed `moe::chunk` and `Routing::Device` the device-routed
//! `moe::chunk_device`; either way the result has `routes: None`. A chunk marks the state
//! poisoned before its first native call and publishes the new state only after the final
//! `evaluate` and the readbacks succeed. A host check that fails first changes nothing.
//!
//! The activation dtype: a chunk runs the same boundary casts as the decode step of `step.rs` — the
//! concatenated embedding rows, `bb`, the new keys and values, and the MoE combine convert at the
//! block edges — and the same dtype guard runs after each norm, after each layer, and on every
//! state tensor before the final `evaluate`; on the last layer of a `Prompt` chunk, where the head
//! and the post norm are skipped, the guard runs on the layer's `mid` itself. The DeltaNet state
//! and the convolution ring stay F32 whatever the activation dtype, the key-value cache keeps its
//! form's dtypes (F32 keys and values, or U32 codes beside activation-dtype scales and biases), and
//! the recorded rows read back as F32. An F32 decoder with the F32 cache form builds the same graph
//! as without the casts: every cast shares the tensor it would have copied.

use super::super::attn::KvBuffers;
use super::super::chunk_plan::{delta_retire_per_token, delta_subchunk};
use super::super::decoder::{ResidentDecoder, StepMode, StepResult};
use super::super::executor::compiled_layer_on;
use super::super::kv_plan::{depth_ranges, prefill_score_bound};
use super::super::moe::Routing;
use super::super::ops::{Ctx, cast_to, dim, linear, linear_rows, short_import, to_act, values};
use super::super::state::{LayerState, ResidentState, advance_charge};
use super::super::step::{check_dtype, read_token, split_rows};
use super::super::stream_timing::ForwardTiming;
use super::super::weights::{RFeedForward, RMixer};
use super::delta::fused_prefill_enabled;
use super::{attn, delta, moe};
use crate::family::prefill::mlx::PREFILL_RETIRE_CAP;
use crate::family::qwen::qwen36::settings::KvDtype;
use crate::kernels::mlx::native::compile::{
    CompileAttnPostLayerArgs, CompileAttnPreLayerArgs, CompileDeltaLayerArgs,
};
use crate::{
    EngError,
    family::route::check_health,
    family::stored::{self, SlicedWeight},
    kernels::{BinaryOp, PackedWeight},
    sched::GrowthPermit,
    tensor::{Dtype, ExecutionTensor},
    weights::StreamedCheckpoint,
};

/// Layers of a device-routed chunk between two evaluations of the layer output. The value
/// is 1: without the host routing synchronizations the retired bytes
/// of the chunk would grow by one layer of MoE temporaries per layer (the `repeat`, the gathered
/// products, and the un-sorted rows are about 208 MB per 512-row layer, on top of the projections
/// of the mixer), and a wider cadence would cross the flat 512 MiB `PREFILL_RETIRE_CAP` of the
/// adapter at 512 rows and force retire flushes. One layer keeps the peak at about one layer of
/// temporaries (about 1.04 GB planned workspace at 256 rows, `ChunkCost::workspace`); the cost is
/// one `evaluate` per layer, which is a stream synchronization without a readback. The Mac gates
/// measure the allocator peak (`mlx_peak_bytes` of the prompt-speed report) against the plan at
/// 256 and 512 rows; a measured peak below the plan with a wider cadence would justify raising
/// this constant.
const EVAL_CADENCE: usize = 1;

fn bad(message: &str) -> EngError {
    EngError::BadRequest(message.into())
}

/// The token count of a call. An empty call is a `BadRequest`.
fn row_count(tokens: &[u32]) -> Result<u32, EngError> {
    u32::try_from(tokens.len())
        .ok()
        .filter(|&rows| rows > 0)
        .ok_or_else(|| bad("a prefill needs between one and u32::MAX tokens"))
}

/// The query repeats per key-value head (`QH / KVH`, 8 on the real model): the width of the
/// score matrix that the depth-aware chunk bound plans with.
fn repeat_count(shape: &crate::family::qwen::qwen36::host::HostShape) -> Result<u64, EngError> {
    let (heads_q, heads_kv) = (shape.attn.heads_q, shape.attn.heads_kv);
    if heads_kv == 0 || heads_q % heads_kv != 0 {
        return Err(bad(
            "the query heads are not a multiple of the key-value heads",
        ));
    }
    u64::try_from(heads_q / heads_kv).map_err(|_| bad("the query repeat count exceeds u64"))
}

/// Runs `tokens` as a prefill and publishes the state after them. See `ResidentDecoder::prefill`.
///
/// The host checks of the whole prompt come first: a poisoned state, an empty prompt, and a prompt
/// that passes the context limit return an error and change nothing. Then the chunks run in order.
/// A failed host check or a denied growth permit (`MemoryPlan`) in a later chunk comes before
/// `begin`. It leaves the state clean, with the earlier chunks published and `state.pos()` after
/// the last of them. An error after `begin` poisons the state until `reset`. A chunk routes as its
/// decoder holds (`Routing::Host` or `Routing::Device`) and its result
/// has `routes: None`.
pub(in super::super) fn prefill(
    decoder: &mut ResidentDecoder<'_>,
    state: &mut ResidentState,
    tokens: &[u32],
    mode: StepMode,
) -> Result<StepResult, EngError> {
    let rows = row_count(tokens)?;
    state.check_chunk(&decoder.weights, decoder.context_limit, rows)?; // the whole prompt
    let parts = chunk_ranges(decoder, state.pos(), rows)?;
    let mut result = None;
    for (index, &(start, stop)) in parts.iter().enumerate() {
        let part = usize::try_from(start)
            .ok()
            .zip(usize::try_from(stop).ok())
            .and_then(|(start, stop)| tokens.get(start..stop))
            .ok_or_else(|| bad("a prefill chunk exceeds the platform size"))?;
        let part_mode = if index + 1 == parts.len() {
            mode
        } else {
            StepMode::Prompt
        };
        result = Some(chunk_with_cap(
            decoder,
            state,
            part,
            part_mode,
            PREFILL_RETIRE_CAP,
        )?);
    }
    result.ok_or_else(|| bad("a prefill needs at least one token"))
}

pub(in super::super) fn chunk_ranges(
    decoder: &ResidentDecoder<'_>,
    pos: u32,
    rows: u32,
) -> Result<Vec<(u32, u32)>, EngError> {
    // The depth-aware split: a deterministic function of the
    // prompt length, the start position, and the chunk setting, so snapshots and prefix reuse
    // see the same boundaries on a recompute. It applies to both KV forms.
    // The flash-prefill kernel materializes no score matrix, so under its whole
    // eligibility the budget split is moot and an unbounded budget keeps full chunks. Without
    // it, `Q36_PREFILL_QUERY_SLICE` (opt-in) moves the budget from the chunk to the query
    // block that `attn::chunk` runs.
    let score_bound = prefill_score_bound(
        decoder.weights.shape.attn.heads_q as u32,
        decoder.weights.shape.attn.heads_kv as u32,
        decoder.weights.shape.attn.head_dim as u32,
        decoder.weights.kv,
    )?;
    depth_ranges(
        pos,
        rows,
        decoder.chunk_rows,
        repeat_count(&decoder.weights.shape)?,
        score_bound,
    )
}

/// Runs `tokens` as one chunk with the retire cap `cap`. Tests use it to set a small cap. The gated
/// delta kernel ignores the sub-chunk size that the cap implies. See `prefill` for the checks and
/// the failure rules.
pub(in super::super) fn chunk_with_cap(
    decoder: &mut ResidentDecoder<'_>,
    state: &mut ResidentState,
    tokens: &[u32],
    mode: StepMode,
    cap: u64,
) -> Result<StepResult, EngError> {
    let rows = row_count(tokens)?;
    state.check_chunk(&decoder.weights, decoder.context_limit, rows)?;
    let growth = advance_charge(state, &decoder.weights, rows)?;
    let permit = decoder.budget.acquire_growth(growth)?;
    let old = state.begin();
    match decoder.kernels.set_retire_cap(cap) {
        Ok(previous) => {
            let result = run(decoder, state, old, permit, tokens, mode, cap);
            let restored = decoder.kernels.set_retire_cap(previous);
            result.and_then(|out| restored.map(|_| out))
        }
        Err(error) => Err(error),
    }
}

/// Reads the embedding row of every token, imports the packed rows, and
/// dequantizes them to `[T, hidden]` in the activation dtype (the dequantized rows are F32 and one
/// cast moves them to BF16). A token outside the table returns `BadRequest` from the read.
pub(in super::super) fn embed_rows(
    ctx: &mut Ctx<'_>,
    ckpt: &StreamedCheckpoint,
    embed: &SlicedWeight,
    tokens: &[u32],
) -> Result<ExecutionTensor, EngError> {
    if tokens.is_empty() {
        return Err(EngError::BadRequest(
            "embedding needs at least one token".into(),
        ));
    }
    let host = tokens
        .iter()
        .map(|&token| stored::read_slice(ckpt, embed, token))
        .collect::<Result<Vec<PackedWeight>, _>>()?;
    // The batched form (Q36_FUSED_PREFILL=1): one host-side concat of the rows'
    // payload/scales/biases bytes builds a single [T, hidden] PackedWeight. One dequantize
    // kernel replaces the T per-row kernels and the concatenate pass. The
    // dequantize op is the same one the per-row path runs, so the rounding is identical by
    // construction; a table whose rows lack a shared quantization or byte access falls back.
    let batched = super::super::moe::fused_prefill()
        && std::env::var_os("Q36_NO_EMBEDDED").is_none()
        && host
            .windows(2)
            .all(|w| w[0].quantization() == w[1].quantization())
        && host.iter().all(|row| row.payload().host_bytes().is_some());
    if batched {
        let count = u32::try_from(host.len()).map_err(|_| short_import())?;
        let hidden = host[0].logical_shape()[1];
        let mut payload = Vec::new();
        let mut scales = Vec::new();
        let mut biases = Vec::new();
        for row in &host {
            payload.extend_from_slice(row.payload().host_bytes().unwrap());
            scales.extend_from_slice(row.scales().host_bytes().unwrap());
            if let Some(bytes) = row.biases().and_then(|b| b.host_bytes()) {
                biases.extend_from_slice(bytes);
            }
        }
        // The row tensors are [1, N] packed 2D (the payload holds U32 words of 8 codes,
        // the scales/biases hold one entry per group), so the batched shapes take the
        // SECOND axis of each row tensor.
        let groups = host[0].scales().shape()[1];
        let payload_width = host[0].payload().shape()[1];
        let payload_t = crate::tensor::Tensor::try_from_host(
            host[0].payload().dtype(),
            vec![count, payload_width],
            payload,
        )?;
        let scales_t = crate::tensor::Tensor::try_from_host(
            host[0].scales().dtype(),
            vec![count, groups],
            scales,
        )?;
        let biases_t = if biases.is_empty() {
            None
        } else {
            Some(crate::tensor::Tensor::try_from_host(
                host[0].biases().unwrap().dtype(),
                vec![count, groups],
                biases,
            )?)
        };
        let packed = PackedWeight::try_new(
            payload_t,
            scales_t,
            biases_t,
            vec![count, hidden],
            host[0].quantization(),
        )?;
        let resident = ctx.kernels.import_packed(&packed)?;
        let h = ctx.kernels.dequantize(&resident)?;
        return to_act(ctx, &h);
    }
    let refs: Vec<&PackedWeight> = host.iter().collect();
    let residents = ctx.kernels.import_packed_many(&refs)?;
    if residents.len() != host.len() {
        return Err(short_import());
    }
    let rows = residents
        .iter()
        .map(|row| ctx.kernels.dequantize(row))
        .collect::<Result<Vec<_>, _>>()?;
    let parts: Vec<&ExecutionTensor> = rows.iter().collect();
    let rows = ctx.kernels.concatenate(&parts, 0)?;
    to_act(ctx, &rows)
}

fn last_row(
    ctx: &mut Ctx<'_>,
    h: &ExecutionTensor,
    rows: u32,
    hidden: u32,
) -> Result<ExecutionTensor, EngError> {
    let last = rows
        .checked_sub(1)
        .ok_or_else(|| bad("a chunk needs a row"))?;
    ctx.kernels.slice(h, &[last, 0], &[rows, hidden])
}

/// Builds the chunk graph, evaluates it once, reads back, and commits. `permit` moves into the
/// commit. Every earlier return drops it.
fn run(
    decoder: &mut ResidentDecoder<'_>,
    state: &mut ResidentState,
    old: Vec<LayerState>,
    permit: GrowthPermit,
    tokens: &[u32],
    mode: StepMode,
    cap: u64,
) -> Result<StepResult, EngError> {
    let rows = row_count(tokens)?;
    let ckpt = decoder.ckpt;
    let weights = &decoder.weights;
    let shape = &weights.shape;
    let pos = state.pos();
    let mut timing = ForwardTiming::begin(&decoder.kernels, weights, pos);
    let hidden = dim(shape.hidden)?;
    let per_token = delta_retire_per_token(
        dim(shape.delta.value_heads)?,
        dim(shape.delta.key_dim)?,
        dim(shape.delta.value_dim)?,
    )?;
    let sub = delta_subchunk(rows, cap, per_token)?;
    let last = weights.layers.len().saturating_sub(1);
    let mut ctx = Ctx {
        kernels: &mut decoder.kernels,
        consts: &weights.consts,
        compile: false,
    };
    let mut h = embed_rows(&mut ctx, ckpt, &weights.embed, tokens)?;
    let mut layers = Vec::with_capacity(old.len());
    let mut records = Vec::new();
    // The device routing collects one health node per layer and checks
    // the stacked vector once at the chunk end. The host path checks every row inside
    // `route_experts` and holds no node.
    let mut healths: Vec<ExecutionTensor> = Vec::new();
    for (index, (layer, old_layer)) in weights.layers.iter().zip(old).enumerate() {
        // (`Q36_COMPILED_LAYER=1`): one DELTA-mixer layer with a device-routed MoE runs as
        // ONE compiled closure instead of ~395 eager native entries. The states the closure
        // does not cover keep the eager body below: `Record` (its recorded rows), the last
        // layer of a `Prompt` chunk (it skips its MoE), host routing, and any non-Delta or
        // non-Moe layer.
        if mode != StepMode::Record
            && !(mode == StepMode::Prompt && index == last)
            && decoder.routing == Routing::Device
            && compiled_layer_on()
            // The closure serves only the verify-window regime: it needs T >= 2 (a 1-row
            // replay tail stays eager), stays under the T where the eager chunk switches to
            // the WY `flash_delta` kernel (different numerics by design, and faster), and
            // inside the native body's 1024-row bound - a 2048-row prompt chunk must keep
            // the eager path rather than fail the adapter.
            && (2..16).contains(&rows)
            // The closure bakes the fused `gdn_prep`/`gdn_post` kernels and the production
            // head layout, so it routes only when the eager fused prefill is on too; the
            // kill switches stay effective.
            && fused_prefill_enabled()
            // (the same dims gate as the eager fused prefill); other dims stay eager.
            && shape.delta.key_heads == 16
            && shape.delta.key_dim == 128
            && shape.delta.value_heads == 32
            && shape.delta.value_dim == 128
            && let (RMixer::Delta(w), LayerState::Delta { rec, ring }, RFeedForward::Moe(moe_w)) =
                (&layer.mixer, &old_layer, &layer.feed_forward)
        {
            let d = &shape.delta;
            let s = ctx.kernels.compiled_delta_layer(&CompileDeltaLayerArgs {
                x: &h,
                rec,
                ring,
                dims: [
                    d.key_heads as u32,
                    d.key_dim as u32,
                    d.value_heads as u32,
                    d.value_dim as u32,
                    d.conv_dim() as u32,
                    (d.conv_kernel - 1) as u32,
                ],
                packed: [&w.qkv, &w.z, &w.b, &w.a, &w.out],
                plain: [
                    &w.conv_taps,
                    &w.conv_last,
                    &w.neg_exp_a_log,
                    &w.dt_bias,
                    &w.norm,
                ],
                qk_eps: &ctx.consts.qk_eps,
                sqrt_kd: &ctx.consts.sqrt_kd,
                in_norm: &layer.input_norm,
                post_norm: &layer.post_norm,
                router_t: &moe_w.router_t,
                shared: [&moe_w.shared_gate, &moe_w.shared_up, &moe_w.shared_down],
                shared_scalar_t: &moe_w.shared_scalar_t,
                stacks: [&moe_w.expert_pages()?.gate_up, &moe_w.expert_pages()?.down],
                hidden: shape.hidden as u32,
                experts: shape.moe.experts as u32,
                top_k: shape.moe.top_k as u32,
                renorm: shape.moe.renorm,
                eps: shape.eps,
                act: ctx.consts.act,
            })?;
            h = s.out;
            healths.push(s.health);
            layers.push(LayerState::Delta {
                rec: s.rec,
                ring: s.ring,
            });
            check_dtype("compiled layer output", &h, ctx.consts.act)?;
            continue;
        }
        // (`Q36_COMPILED_LAYER=1`): one ATTN-mixer layer runs as TWO compiled closures -
        // PRE (the input norm, the q/k/v projections, the q/k head norms, the gate slice) and
        // POST (the composite gate chain, the output projection, the mixer residual, and the
        // folded device-routed MoE rows sequence) - with the eager window attention middle
        // (`attn::chunk_core`: RoPE, the cache-form casts, the append, and the
        // position-dependent prefix attention) between them. The regime gates mirror the
        // delta closure (fused prefill included, so the fused-prefill kill switch also
        // disarms these closures); the dims gate keeps the closures on the production
        // attention layout of the 35B A3B (16 query heads, 2 KV heads, width 256 - also
        // the fused attn_gate regime, whose kernel the POST body's composite chain
        // replaces byte-equal, proven by the oracle), so the flag keeps changing nothing
        // where the closure is unqualified. The query-slice block setting does not apply:
        // the closure reads one attention call over the whole chunk.
        if mode != StepMode::Record
            && !(mode == StepMode::Prompt && index == last)
            && decoder.routing == Routing::Device
            && compiled_layer_on()
            && fused_prefill_enabled()
            && (2..16).contains(&rows)
            && shape.attn.heads_q == 16
            && shape.attn.heads_kv == 2
            && shape.attn.head_dim == 256
            && let (RMixer::Attn(w), LayerState::Attn(cache), RFeedForward::Moe(moe_w)) =
                (&layer.mixer, &old_layer, &layer.feed_forward)
            // The acceptance oracle proves byte parity for the F32 and Q8 cache forms; the
            // BF16 cache stays eager until an oracle arm covers it (its casts live in the
            // shared eager middle, but the form stays unproven, so it does not enter).
            && !matches!(cache.kv, KvDtype::Bf16)
        {
            let a = &shape.attn;
            let pre = ctx
                .kernels
                .compiled_attn_pre_layer(&CompileAttnPreLayerArgs {
                    x: &h,
                    in_norm: &layer.input_norm,
                    packed: [&w.q, &w.k, &w.v],
                    norms: [&w.q_norm, &w.k_norm],
                    hidden: shape.hidden as u32,
                    heads: a.heads_q as u32,
                    kv_heads: a.heads_kv as u32,
                    width: a.head_dim as u32,
                    eps: shape.eps,
                    act: ctx.consts.act,
                })?;
            // The state is borrowed, so `chunk_core` receives a share and the old
            // binding stays alive through the iteration. Measured on the two-fill
            // probe (`compiled_layer_window_peak_at_large_cache`, 8-row Window steps
            // on 65,536- and 65,520-token F32 fills, MLX on the 36 GB Mac Studio):
            // cold - the first window after the flag flip - the closure arm peaked
            // 0.25-0.48 GiB above the eager arm, but with a warm-up window absorbing
            // the one-off compile work the steady transient is about 0.05 GiB at both
            // fills, growth boundary or not. The by-value variant measured MORE cold
            // (about 0.81 GiB at a plain append), so the borrow stays; what the
            // remaining ~0.05 GiB is made of is not settled.
            let (att, cache) = attn::chunk_core(
                &mut ctx,
                shape,
                cache.share(),
                pos,
                rows,
                &pre.q,
                &pre.k,
                &pre.v,
                None,
            )?;
            let post = ctx
                .kernels
                .compiled_attn_post_layer(&CompileAttnPostLayerArgs {
                    att: &att,
                    gate: &pre.gate,
                    h: &h,
                    packed: &w.o,
                    post_norm: &layer.post_norm,
                    router_t: &moe_w.router_t,
                    shared: [&moe_w.shared_gate, &moe_w.shared_up, &moe_w.shared_down],
                    shared_scalar_t: &moe_w.shared_scalar_t,
                    stacks: [&moe_w.expert_pages()?.gate_up, &moe_w.expert_pages()?.down],
                    hidden: shape.hidden as u32,
                    heads: a.heads_q as u32,
                    width: a.head_dim as u32,
                    experts: shape.moe.experts as u32,
                    top_k: shape.moe.top_k as u32,
                    renorm: shape.moe.renorm,
                    eps: shape.eps,
                    act: ctx.consts.act,
                })?;
            h = post.out;
            healths.push(post.health);
            layers.push(LayerState::Attn(cache));
            check_dtype("compiled attn layer output", &h, ctx.consts.act)?;
            continue;
        }
        let normed = ctx.kernels.rms_norm(&h, &layer.input_norm, shape.eps)?;
        // The same dtype guard as the decode step. MLX promotes mixed operands,
        // so a stray F32 operand would turn BF16 activations back to F32 without an error.
        check_dtype("input norm output", &normed, ctx.consts.act)?;
        // The old layer state moves into its arm: an attention cache is consumed by `kv_append`
        // (a growth replaces the buffer), and a DeltaNet state drops at the end of the arm, after
        // the replacement graph exists. The next synchronization frees the dropped arrays.
        let (mixed, next) = match (&layer.mixer, old_layer) {
            (RMixer::Delta(w), LayerState::Delta { rec, ring }) => {
                let s = delta::chunk(&mut ctx, shape, w, &rec, &ring, &normed, sub)?;
                (
                    s.out,
                    LayerState::Delta {
                        rec: s.rec,
                        ring: s.ring,
                    },
                )
            }
            (RMixer::Attn(w), LayerState::Attn(cache)) => {
                let s = attn::chunk(&mut ctx, shape, w, cache, pos, &normed)?;
                (s.out, LayerState::Attn(s.cache))
            }
            _ => return Err(bad("layer state kind does not match its weights")),
        };
        layers.push(next);
        let mid = ctx.kernels.binary(BinaryOp::Add, &h, &mixed)?;
        if mode == StepMode::Prompt && index == last {
            // The last layer's MoE output feeds only the head, which `Prompt` skips, so no post
            // norm runs after this `mid` and the recorded rows are gone: without this guard a
            // dropped `to_act` at a mixer out-projection would pass unnoticed on the last layer
            // of a Prompt chunk. Every other layer, and every other
            // mode, is already covered: its `mid` meets the guarded post norm below.
            check_dtype("last layer mid", &mid, ctx.consts.act)?;
            h = mid;
            break;
        }
        let normed = ctx.kernels.rms_norm(&mid, &layer.post_norm, shape.eps)?;
        check_dtype("post norm output", &normed, ctx.consts.act)?;
        let mut skip_add = false;
        let routed = match (&layer.feed_forward, decoder.routing) {
            (RFeedForward::Dense(w), _) => {
                // dense_rows folds the post norm and the residual add itself.
                skip_add = true;
                super::super::moe::dense_rows(&mut ctx, shape, w, &mid, &layer.post_norm)?
            }
            (RFeedForward::StagedDense(stage), _) => {
                skip_add = true;
                stage.evaluate(&mut ctx, ckpt, shape, &mid, &layer.post_norm)?
            }
            (RFeedForward::Moe(w), Routing::Host) => {
                moe::chunk_with_checkpoint(&mut ctx, shape, w, &normed, Some(ckpt), &mut timing)?.0
            }
            (RFeedForward::Moe(w), Routing::Device) => {
                let device = moe::chunk_device(&mut ctx, shape, w, &normed)?;
                healths.push(device.health);
                device.out
            }
        };
        h = if skip_add {
            routed
        } else {
            ctx.kernels.binary(BinaryOp::Add, &mid, &routed)?
        };
        check_dtype("layer output", &h, ctx.consts.act)?;
        if mode == StepMode::Record {
            // The recorded last row reads back as F32.
            let row = last_row(&mut ctx, &h, rows, hidden)?;
            records.push(cast_to(&mut ctx, &row, Dtype::F32)?);
        }
        // The evaluation cadence of the device path (see `EVAL_CADENCE`): evaluating the layer
        // output frees the layer's retired temporaries at the next flush without reading anything
        // back, so the lazy graph of the chunk stays bounded without the host routing
        // synchronizations. The last layer feeds the final evaluate, so it needs no own evaluate.
        if decoder.routing == Routing::Device
            && index != last
            && (index + 1).is_multiple_of(EVAL_CADENCE)
        {
            ctx.kernels.evaluate(&[&h])?;
        }
    }
    // The head runs on the last row only, except `Window`, which runs it on every row of the
    // chunk. `Prompt` skips it.
    let head = match mode {
        StepMode::Prompt => None,
        StepMode::Window => {
            let final_h = ctx.kernels.rms_norm(&h, &weights.final_norm, shape.eps)?;
            let logits = linear_rows(&mut ctx, &weights.lm_head, &final_h)?;
            Some((logits, None))
        }
        StepMode::Generate | StepMode::Logits | StepMode::Record => {
            let row = last_row(&mut ctx, &h, rows, hidden)?;
            let final_h = ctx.kernels.rms_norm(&row, &weights.final_norm, shape.eps)?;
            let logits = linear(&mut ctx, &weights.lm_head, &final_h)?;
            let next = ctx.kernels.argmax(&logits, 1, false)?;
            Some((logits, Some(next)))
        }
    };
    let record_rows = if mode == StepMode::Record {
        let parts: Vec<&ExecutionTensor> = records.iter().collect();
        Some(ctx.kernels.concatenate(&parts, 0)?)
    } else {
        None
    };
    // The recurrent state and the convolution ring stay F32 whatever the activation dtype; the
    // key-value cache keeps its form's dtypes, and the chunk refuses a graph that planned
    // otherwise.
    for layer in &layers {
        match layer {
            LayerState::Delta { rec, ring } => {
                check_dtype("recurrent state", rec, Dtype::F32)?;
                check_dtype("convolution ring", ring, Dtype::F32)?;
            }
            LayerState::Attn(cache) => match cache.kv {
                KvDtype::F32 => {
                    if let Some(KvBuffers::F32 { k, v }) = &cache.buffers {
                        check_dtype("key-value cache", k, Dtype::F32)?;
                        check_dtype("key-value cache", v, Dtype::F32)?;
                    }
                }
                // The BF16 form's state check: both buffers at BF16.
                KvDtype::Bf16 => {
                    if let Some(KvBuffers::Bf16 { k, v }) = &cache.buffers {
                        check_dtype("key-value cache", k, Dtype::Bf16)?;
                        check_dtype("key-value cache", v, Dtype::Bf16)?;
                    }
                }
                KvDtype::Q8 => {
                    if let Some(KvBuffers::Q8 { k, v }) = &cache.buffers {
                        for (side, tensor) in [("key codes", &k.codes), ("value codes", &v.codes)] {
                            check_dtype(side, tensor, Dtype::U32)?;
                        }
                        for tensor in [&k.scales, &k.biases, &v.scales, &v.biases] {
                            check_dtype("key-value scales", tensor, ctx.consts.act)?;
                        }
                    }
                }
                KvDtype::F16 => {
                    return Err(crate::family::qwen::qwen36::settings::mlx_f16_refused());
                }
            },
        }
    }
    // One evaluate of the new state and the head outputs. A device-routed chunk also evaluates
    // the stacked health of its router blocks, so the readback of the stack that follows the
    // evaluate is the one extra synchronization per chunk.
    let health_stack = if healths.is_empty() {
        None
    } else {
        let parts: Vec<&ExecutionTensor> = healths.iter().collect();
        Some(ctx.kernels.concatenate(&parts, 0)?)
    };
    let mut outputs: Vec<&ExecutionTensor> = Vec::new();
    for layer in &layers {
        match layer {
            LayerState::Delta { rec, ring } => outputs.extend([rec, ring]),
            LayerState::Attn(cache) => outputs.extend(cache.tensors()),
        }
    }
    if let Some((logits, next)) = &head {
        if let Some(next) = next {
            outputs.push(next);
        }
        if matches!(mode, StepMode::Logits | StepMode::Record | StepMode::Window) {
            outputs.push(logits);
        }
    }
    if let Some(rows) = &record_rows {
        outputs.push(rows);
    }
    if let Some(health) = &health_stack {
        outputs.push(health);
    }
    ctx.kernels.evaluate(&outputs)?;
    // The health of every routed layer, read back once: a non-finite value is the same failure
    // that `route_experts` reports per row under host routing, checked before any head output is
    // used. This is after `begin`, so the failure poisons the state like a native failure.
    if let Some(health) = &health_stack {
        check_health(&values(ctx.kernels, health)?)?;
    }
    let token_out = match &head {
        Some((_, Some(next))) => Some(read_token(ctx.kernels, next, shape.vocab)?),
        _ => None,
    };
    let logits_out = match (&head, mode) {
        (Some((logits, _)), StepMode::Logits | StepMode::Record) => {
            Some(values(ctx.kernels, logits)?)
        }
        _ => None,
    };
    let window_logits = match (&head, mode) {
        (Some((logits, _)), StepMode::Window) => {
            let row_count = usize::try_from(rows)
                .map_err(|_| bad("the window row count exceeds the platform size"))?;
            Some(split_rows(values(ctx.kernels, logits)?, row_count)?)
        }
        _ => None,
    };
    let layer_out = match &record_rows {
        Some(rows) => Some(split_rows(values(ctx.kernels, rows)?, records.len())?),
        None => None,
    };
    state.commit_rows(rows, layers, permit)?;
    if let Some(timing) = timing {
        timing.finish(ctx.kernels, rows, mode);
    }
    Ok(StepResult {
        window_logits,
        token: token_out,
        logits: logits_out,
        layer_out,
        routes: None,
        probs: None,
    })
}

/// The tiny affine embedding has a payload, scales and biases. The fused form
/// imports these three tensors separately by default. Both grouped paths sync once.
#[cfg(all(test, feature = "native-fault-qualification"))]
pub(in super::super) fn fixture_embedding_imports() -> u64 {
    if fused_prefill_enabled()
        && std::env::var_os("Q36_NO_EMBEDDED").is_none()
        && !crate::kernels::mlx::grouped_import()
    {
        3
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::qwen::qwen36::host::{self, HostState, LayerState as HostLayer};
    use crate::family::qwen::qwen36::host_cpu::CpuProjector;
    use crate::family::qwen::qwen36::host_load::HostWeights;
    use crate::family::qwen::qwen36::resident::decoder::{
        DECODE_RETIRE_CAP, MAX_CHUNK_ROWS, ResidentDecoder, StepMode, StepResult,
    };
    use crate::family::qwen::qwen36::resident::kv_plan::KV_STEP;
    use crate::family::qwen::qwen36::resident::moe::Routing;
    use crate::family::qwen::qwen36::resident::ops::{assert_parity, values};
    use crate::family::qwen::qwen36::resident::parity::{cosine, top5};
    use crate::family::qwen::qwen36::resident::state::{LayerState, kv_storage_bytes};
    use crate::family::qwen::qwen36::settings::Activation;
    use crate::family::qwen::qwen36::tiny::{self, TINY_GQA};
    use crate::kernels::MlxKernels;
    use crate::sched::SessionBudget;
    use crate::weights::StreamedCheckpoint;

    /// Bytes that one position adds: two attention layers, 2 key-value heads of 32, keys and values, F32.
    const GROWTH: u64 = 2 * 2 * 2 * 32 * 4;

    /// The retire cap whose sub-chunk size is 2 tokens on the tiny model: one token retires
    /// `3 * 2 * 32 * 32 * 4 = 24,576` bytes, and the room above the 64 MiB that `delta_subchunk`
    /// reserves is two tokens. The gated delta kernel ignores the size. This 64 MiB is not the decoder's cap: that is
    /// `DECODE_RETIRE_CAP` (4 GiB), and the tests below read it back after a chunk.
    const CAP_FOR_TWO: u64 = (64 << 20) + 2 * 24_576;

    /// The value of a result that must succeed. A failure is an assertion failure that shows the
    /// error, not an `unwrap` panic.
    fn ok<T: std::fmt::Debug>(result: Result<T, EngError>, what: &str) -> T {
        assert!(result.is_ok(), "{what}: {result:?}");
        result.unwrap()
    }

    fn some<T>(value: Option<T>, what: &str) -> T {
        assert!(value.is_some(), "{what}: missing");
        value.unwrap()
    }

    fn setup() -> StreamedCheckpoint {
        tiny::checkpoint(&TINY_GQA)
    }

    /// A decoder over the four-layer tiny model, and a second host load for the oracle.
    fn decoder_and_oracle(
        ckpt: &StreamedCheckpoint,
        limit: u32,
    ) -> (ResidentDecoder<'_>, HostWeights) {
        let config = tiny::config(&TINY_GQA);
        let oracle = HostWeights::load(ckpt, &TINY_GQA, &config).unwrap();
        let host = HostWeights::load(ckpt, &TINY_GQA, &config).unwrap();
        let decoder =
            ResidentDecoder::new(MlxKernels::try_new().unwrap(), ckpt, host, limit).unwrap();
        (decoder, oracle)
    }

    /// The lowest index of the largest logit: the device `argmax` tie rule.
    fn host_argmax(logits: &[f32]) -> u32 {
        let mut best = 0;
        for (i, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                best = i;
            }
        }
        best as u32
    }

    /// Token `t` of the test sequence: 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, ... (vocabulary 8).
    fn token(t: u32) -> u32 {
        (t + 1) % 8
    }

    /// The recurrent state of each DeltaNet layer of the host. The resident layout `[VH, VD, KD]`
    /// is the host layout.
    fn host_recs(host_state: &HostState) -> Vec<Vec<f32>> {
        host_state
            .layers()
            .iter()
            .filter_map(|layer| match layer {
                HostLayer::Delta(h) => Some(h.rec().to_vec()),
                HostLayer::Attn(_) => None,
            })
            .collect()
    }

    /// Runs `count` tokens through the host step, then through the resident decoder once per mode in
    /// `modes`, and compares them. `chunk_rows` sets the chunk size of `prefill`. With `cap` the
    /// tokens run as one `chunk_with_cap` instead. Each resident state is compared after the
    /// tokens (result, recurrent states, cache length and bytes) and again after one more
    /// `Record` step, which reads every part of the state.
    fn prefill_matches_the_host(count: u32, chunk_rows: u32, cap: Option<u64>, modes: &[StepMode]) {
        let ckpt = setup();
        let (mut decoder, oracle) = decoder_and_oracle(&ckpt, 1024);
        decoder.set_chunk_rows(chunk_rows).unwrap();
        let shape = oracle.shape().clone();
        let model = oracle.view();
        let mut cpu = CpuProjector::new(&ckpt, 1);
        let mut host_state = HostState::new(&shape);
        let tokens: Vec<u32> = (0..count).map(token).collect();
        let mut want = None;
        for &t in &tokens {
            want = Some(host::step(&mut cpu, &shape, &model, &mut host_state, t, true).unwrap());
        }
        let want = want.unwrap();
        let recs = host_recs(&host_state);
        let more = token(count);
        let after = host::step(&mut cpu, &shape, &model, &mut host_state, more, false).unwrap();
        for &mode in modes {
            let what = format!("{count} tokens {mode:?}");
            let mut state = decoder.zero_state().unwrap();
            let got = match cap {
                None => decoder.prefill(&mut state, &tokens, mode),
                Some(cap) => chunk_with_cap(&mut decoder, &mut state, &tokens, mode, cap),
            };
            let got = ok(got, &what);
            assert_eq!(state.pos(), count, "{what}: position");
            assert!(!state.is_poisoned(), "{what}: poison");
            match mode {
                StepMode::Prompt => assert_eq!(
                    got,
                    StepResult {
                        window_logits: None,
                        token: None,
                        logits: None,
                        layer_out: None,
                        routes: None,
                        probs: None
                    },
                    "{what}"
                ),
                StepMode::Generate => assert_eq!(
                    got,
                    StepResult {
                        window_logits: None,
                        token: Some(host_argmax(&want.logits)),
                        logits: None,
                        layer_out: None,
                        routes: None,
                        probs: None
                    },
                    "{what}"
                ),
                StepMode::Window => unreachable!("the chunk parity tests do not run Window"),
                StepMode::Logits | StepMode::Record => {
                    assert_eq!(got.token, Some(host_argmax(&want.logits)), "{what}: argmax");
                    assert!(got.routes.is_none(), "{what}: a chunk never reports routes");
                    assert_parity(
                        &some(got.logits, &format!("{what} logits")),
                        &want.logits,
                        &format!("{what} logits"),
                    );
                    if mode == StepMode::Record {
                        let rows = some(got.layer_out, &format!("{what} layer rows"));
                        assert_eq!(rows.len(), want.layer_outputs.len(), "{what}: layers");
                        for (l, (g, w)) in rows.iter().zip(&want.layer_outputs).enumerate() {
                            assert_parity(g, w, &format!("{what} layer {l}"));
                        }
                    } else {
                        assert!(got.layer_out.is_none(), "{what}: no rows");
                    }
                }
            }
            let mut compared = 0;
            for (l, layer) in state.layers().iter().enumerate() {
                match layer {
                    LayerState::Delta { rec, .. } => {
                        let got = ok(values(&mut decoder.kernels, rec), &what);
                        assert_parity(&got, &recs[compared], &format!("{what} layer {l} rec"));
                        compared += 1;
                    }
                    LayerState::Attn(cache) => {
                        assert_eq!(cache.len, count as usize, "{what} layer {l} cache length");
                    }
                }
            }
            assert_eq!(compared, 2, "{what}: both DeltaNet layers compared");
            // The logical charge follows the position; the storage is the exact hand-derived
            // capacity: every count of this helper (1, 8, and 40 positions)
            // fits one default quantum of 256, so each layer stores exactly `KV_STEP` positions.
            let logical = u64::from(count) * GROWTH;
            let stored = kv_storage_bytes(state.layers());
            assert_eq!(
                stored,
                KV_STEP as u64 * GROWTH,
                "{what}: the cache storage is exactly one quantum"
            );
            assert!(
                stored >= logical,
                "{what}: the buffers hold at least the valid rows"
            );
            assert_eq!(
                decoder.budget.used(),
                u64::from(count) * GROWTH,
                "{what}: charge"
            );
            let next = decoder.step(&mut state, more, StepMode::Record);
            let next = ok(next, &format!("{what}: next step"));
            assert_eq!(next.token, Some(host_argmax(&after.logits)), "{what}: next");
            assert_parity(
                &some(next.logits, &format!("{what} next logits")),
                &after.logits,
                &format!("{what} next logits"),
            );
        }
    }

    #[test]
    fn the_compiled_layer_flag_keeps_non_fused_dims_on_the_eager_chunk() {
        let _serial = crate::native_test_lock();
        use crate::family::qwen::qwen36::resident::executor::COMPILED_LAYER_TEST;
        use std::sync::atomic::Ordering;
        let ckpt = setup();
        let (mut decoder, _) = decoder_and_oracle(&ckpt, 1024);
        decoder.set_routing(Routing::Device);
        // The tiny model's head layout is not the fused `gdn_prep` layout the closure bakes, so
        // the forced flag must NOT route any layer: identical native-entry count and identical
        // step result. (Byte parity of the routed closure itself is the ignored real-checkpoint
        // test below - the production head layout only exists there.)
        for rows in [2u32, 3, 8] {
            let tokens: Vec<u32> = (0..rows).map(token).collect();
            let mut a = decoder.zero_state().unwrap();
            let eager = ok(decoder.prefill(&mut a, &tokens, StepMode::Window), "eager");
            COMPILED_LAYER_TEST.store(true, Ordering::Relaxed);
            let mut b = decoder.zero_state().unwrap();
            let flagged = ok(
                decoder.prefill(&mut b, &tokens, StepMode::Window),
                "flagged",
            );
            COMPILED_LAYER_TEST.store(false, Ordering::Relaxed);
            assert_eq!(eager, flagged, "rows {rows}: the flag changes nothing here");
            // Result equality alone proves the gate held: the closure's fused `gdn_prep`
            // kernel cannot trace the tiny head layout (it failed with a reshape error before
            // the gate existed), so a routed layer would fail loudly instead of matching.
        }
    }

    /// The compiled-layer acceptance oracle on the production checkpoint, run once per
    /// covered KV cache form (F32 and Q8 - the two forms the closures admit; BF16 stays
    /// eager until an arm covers it): the same device-routed Window chunk runs eager and
    /// through the compiled whole-layer closure, and EVERY compared byte must match - the
    /// step result, each DeltaNet layer's recurrent state and ring, and each attention
    /// layer's full KV capacity buffers. This also decides the
    /// `moe::chunk_device`-versus-rows-sequence numerics question at batch T: the closure
    /// replays the rows sequence, so byte equality proves the two agree exactly. Ignored
    /// without the checkpoint: run on the Mac with `Q36_CKPT_DIR` set (the tokenizer file
    /// is not needed - fixed token ids keep the comparison input-identical).
    #[test]
    #[ignore = "needs the real checkpoint: set Q36_CKPT_DIR"]
    fn the_compiled_layer_chunk_is_byte_equal_on_the_real_checkpoint() {
        let _serial = crate::native_test_lock();
        compiled_layer_chunk_parity_on(KvDtype::F32);
        compiled_layer_chunk_parity_on(KvDtype::Q8);
    }

    /// One KV-form arm of the acceptance oracle above: `kv` fixes the cache form the
    /// decoder plans, and the byte comparison below covers that form's buffers.
    fn compiled_layer_chunk_parity_on(kv: KvDtype) {
        use crate::family::qwen::qwen36::resident::executor::COMPILED_LAYER_TEST;
        use std::sync::atomic::Ordering;
        let dir = crate::family::qwen::qwen36::resident::real::env_path("Q36_CKPT_DIR");
        let real = crate::family::qwen::qwen36::resident::real::open(&dir);
        let host = crate::family::qwen::qwen36::host_load::HostWeights::load(
            &real.ckpt,
            &crate::family::spec::QWEN3_6_35B_A3B,
            &real.config,
        )
        .unwrap();
        let mut decoder =
            crate::family::qwen::qwen36::resident::decoder::ResidentDecoder::new_with_kv(
                crate::kernels::MlxKernels::try_new().unwrap(),
                &real.ckpt,
                host,
                512,
                crate::family::qwen::qwen36::settings::Activation::Bf16,
                kv,
            )
            .unwrap();
        decoder.routing = Routing::Device;
        let bits = |kernels: &mut crate::kernels::MlxKernels, t: &ExecutionTensor| -> Vec<u32> {
            ok(values(kernels, t), "values")
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        // Raw storage bytes of one readback: dtype-agnostic, so the U32 codes and the
        // BF16 scales/biases of the Q8 arm compare without a typed reader.
        let raw = |kernels: &mut crate::kernels::MlxKernels, t: &ExecutionTensor| -> Vec<u8> {
            let host = ok(kernels.readback(t), "readback");
            some(host.host_bytes(), "host bytes").to_vec()
        };
        let tokens: Vec<u32> = (11..75).collect();
        // Serve-order coverage, corrected by review: with the flag ON below, this 64-row
        // `Prompt` chunk stays EAGER by the (2..16) window gate (the eager WY path serves
        // large chunks) - so a misrouted large chunk cannot poison the adapter silently.
        // The windows then trace at 2, 3 and 8 in rising order: successive compiles under
        // one adapter must reuse the cache across T, never alias it, so the rising order
        // exercises the cross-T cache-reuse contract of the closures.
        // Each arm seeds its own state with the same eager prompt, so every compared
        // window appends onto a POPULATED cache - the path the ownership change touches -
        // and the third arm holds a decoder snapshot across the compiled window: the
        // verify regime, where a share of the KV buffers stays alive by design.
        for rows in [2usize, 3, 8] {
            let toks = &tokens[..rows];
            let mut eager_state = decoder.zero_state().unwrap();
            ok(
                decoder.prefill(&mut eager_state, &tokens[..64], StepMode::Prompt),
                "eager prompt",
            );
            crate::kernels::mlx::reset_dispatch_count();
            let eager = ok(
                decoder.prefill(&mut eager_state, toks, StepMode::Window),
                "eager",
            );
            let eager_ops = crate::kernels::mlx::dispatch_count();
            COMPILED_LAYER_TEST.store(true, Ordering::Relaxed);
            let mut compiled_state = decoder.zero_state().unwrap();
            ok(
                decoder.prefill(&mut compiled_state, &tokens[..64], StepMode::Prompt),
                "compiled-arm prompt",
            );
            crate::kernels::mlx::reset_dispatch_count();
            let attn_calls_before = decoder.kernels.compile_counters().attn.calls;
            let compiled = ok(
                decoder.prefill(&mut compiled_state, toks, StepMode::Window),
                "compiled",
            );
            let compiled_ops = crate::kernels::mlx::dispatch_count();
            // The verify regime: the same compiled window with a held snapshot share of
            // the KV buffers. Its step result must equal the eager arm byte for byte.
            let mut shared_state = decoder.zero_state().unwrap();
            ok(
                decoder.prefill(&mut shared_state, &tokens[..64], StepMode::Prompt),
                "shared-arm prompt",
            );
            let held_snapshot = decoder.snapshot(&shared_state).expect("snapshot");
            // The snapshot's own bytes, read before and after the window: the append
            // through the share must leave the held prefix untouched (a shared buffer
            // is copied on write, never moved). F32 only - the Q8 form has no
            // non-F32 readback in the test support.
            let snapshot_f32 =
                |snap: &crate::family::qwen::qwen36::resident::state::ResidentSnapshot,
                 kernels: &mut crate::kernels::MlxKernels| {
                    snap.attn_f32_values(kernels).unwrap()
                };
            let snapshot_before = if kv == KvDtype::F32 {
                Some(snapshot_f32(&held_snapshot, &mut decoder.kernels))
            } else {
                None
            };
            let shared = ok(
                decoder.prefill(&mut shared_state, toks, StepMode::Window),
                "compiled with a held snapshot",
            );
            assert_eq!(
                eager, shared,
                "rows {rows}: the held-snapshot compiled window matches the eager step"
            );
            if let Some(before) = snapshot_before {
                assert_eq!(
                    before,
                    snapshot_f32(&held_snapshot, &mut decoder.kernels),
                    "rows {rows}: the held snapshot's KV bytes are unchanged by the window"
                );
            }
            drop(held_snapshot);
            COMPILED_LAYER_TEST.store(false, Ordering::Relaxed);
            // The attention closures must actually have run: each attention layer pays one
            // PRE and one POST call per compiled chunk, so a silent gate failure leaves the
            // count flat and fails here instead of passing vacuously on the eager fallback.
            let attn_calls = {
                let after = decoder.kernels.compile_counters().attn.calls;
                after - attn_calls_before
            };
            assert_eq!(
                eager, compiled,
                "rows {rows}: the whole step result matches"
            );
            let mut attn_layers = 0usize;
            for (l, (a, b)) in eager_state
                .layers()
                .iter()
                .zip(compiled_state.layers())
                .enumerate()
            {
                if matches!(a, LayerState::Attn(_)) {
                    attn_layers += 1;
                }
                match (a, b) {
                    (
                        LayerState::Delta {
                            rec: a_rec,
                            ring: a_ring,
                        },
                        LayerState::Delta {
                            rec: b_rec,
                            ring: b_ring,
                        },
                    ) => {
                        assert_eq!(
                            bits(&mut decoder.kernels, a_rec),
                            bits(&mut decoder.kernels, b_rec),
                            "rows {rows} layer {l}: the recurrent state is byte equal"
                        );
                        assert_eq!(
                            bits(&mut decoder.kernels, a_ring),
                            bits(&mut decoder.kernels, b_ring),
                            "rows {rows} layer {l}: the ring is byte equal"
                        );
                    }
                    (LayerState::Attn(a), LayerState::Attn(b)) => {
                        assert_eq!(a.len, b.len, "rows {rows} layer {l}: cache length");
                        // the attention layers run through the PRE/POST closures with
                        // the eager middle shared, so the cache buffers themselves must be
                        // byte equal, not just the length. Both covered cache forms compare
                        // here: F32 (the control) and Q8 (the serve-quantized form).
                        match (a.buffers.as_ref(), b.buffers.as_ref()) {
                            (
                                Some(KvBuffers::F32 { k: ak, v: av }),
                                Some(KvBuffers::F32 { k: bk, v: bv }),
                            ) => {
                                assert_eq!(
                                    bits(&mut decoder.kernels, ak),
                                    bits(&mut decoder.kernels, bk),
                                    "rows {rows} layer {l}: the key cache is byte equal"
                                );
                                assert_eq!(
                                    bits(&mut decoder.kernels, av),
                                    bits(&mut decoder.kernels, bv),
                                    "rows {rows} layer {l}: the value cache is byte equal"
                                );
                            }
                            // The Q8 arm (the serve-quantized form): the codes,
                            // scales, and biases of each side compare as raw bits.
                            (
                                Some(KvBuffers::Q8 { k: ak, v: av }),
                                Some(KvBuffers::Q8 { k: bk, v: bv }),
                            ) => {
                                assert_eq!(
                                    raw(&mut decoder.kernels, &ak.codes),
                                    raw(&mut decoder.kernels, &bk.codes),
                                    "rows {rows} layer {l}: the key codes are byte equal"
                                );
                                assert_eq!(
                                    raw(&mut decoder.kernels, &ak.scales),
                                    raw(&mut decoder.kernels, &bk.scales),
                                    "rows {rows} layer {l}: the key scales are byte equal"
                                );
                                assert_eq!(
                                    raw(&mut decoder.kernels, &ak.biases),
                                    raw(&mut decoder.kernels, &bk.biases),
                                    "rows {rows} layer {l}: the key biases are byte equal"
                                );
                                assert_eq!(
                                    raw(&mut decoder.kernels, &av.codes),
                                    raw(&mut decoder.kernels, &bv.codes),
                                    "rows {rows} layer {l}: the value codes are byte equal"
                                );
                                assert_eq!(
                                    raw(&mut decoder.kernels, &av.scales),
                                    raw(&mut decoder.kernels, &bv.scales),
                                    "rows {rows} layer {l}: the value scales are byte equal"
                                );
                                assert_eq!(
                                    raw(&mut decoder.kernels, &av.biases),
                                    raw(&mut decoder.kernels, &bv.biases),
                                    "rows {rows} layer {l}: the value biases are byte equal"
                                );
                            }
                            (None, None) => {}
                            _ => panic!("rows {rows} layer {l}: cache form mismatch"),
                        }
                    }
                    _ => panic!("rows {rows} layer {l}: state kind mismatch"),
                }
            }
            println!(
                "COMPILED_LAYER_PARITY kv={kv:?} rows={rows} attn_layers={attn_layers} attn_calls={attn_calls} eager_ops={eager_ops} compiled_ops={compiled_ops}"
            );
            // The layer-kind count comes from the eager state: a zero would let the call and
            // saving checks below pass vacuously, so pin it first.
            assert!(
                attn_layers > 0,
                "rows {rows}: the parity state must hold attention layers (found {attn_layers})"
            );
            assert!(
                attn_calls >= 2 * attn_layers as u64,
                "rows {rows}: the attention closures must run once per layer pair (calls {attn_calls} < 2 x {attn_layers})"
            );
            // The eager baseline is not a constant (main wiring compiled delta rows into the
            // chunk path moved it), so the saving is pinned per attention layer instead of as
            // a ratio: each closed attention layer removes the eager qkv/moe dispatch storm.
            // Measured savings run 7.8 to 11.7 entries per attention layer on the 35B A3B
            // family shape (10 attention layers), so 2 per layer is a conservative floor.
            assert!(
                compiled_ops < eager_ops,
                "rows {rows}: compiled {compiled_ops} entries must stay under eager {eager_ops} (the residue is the eager window attention middle, the still-shared head, and the chunk edges)"
            );
            assert!(
                eager_ops - compiled_ops >= (attn_layers as u64) * 2,
                "rows {rows}: the compiled chunk must save at least 2 entries per attention layer (saved {}, layers {attn_layers})",
                eager_ops - compiled_ops
            );
        }
    }

    /// Peak-memory probe of a compiled 2..15-row Window chunk that CROSSES a capacity
    /// growth step at a large fill (the regime the KV-copy limit was stated for: the
    /// cache grows in KV_STEP=256 steps, so a window whose rows cross a 256 boundary
    /// rebuilds every buffer). Each arm starts from a fresh state and the same
    /// 65,536-token prompt (len == cap exactly), resets the process-wide peak counter
    /// right before the 8-row window step, and prints the peak after it. The peaks are
    /// the measurement, so nothing asserts on them. Ignored without the checkpoint
    /// (Mac, `Q36_CKPT_DIR`).
    #[test]
    #[ignore = "needs the real checkpoint on the Mac; run with --ignored"]
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64",))]
    fn compiled_layer_window_peak_at_large_cache() {
        let _serial = crate::native_test_lock();
        use crate::family::qwen::qwen36::resident::executor::COMPILED_LAYER_TEST;
        use std::sync::atomic::Ordering;
        let dir = crate::family::qwen::qwen36::resident::real::env_path("Q36_CKPT_DIR");
        let real = crate::family::qwen::qwen36::resident::real::open(&dir);
        let host = crate::family::qwen::qwen36::host_load::HostWeights::load(
            &real.ckpt,
            &crate::family::spec::QWEN3_6_35B_A3B,
            &real.config,
        )
        .unwrap();
        let mut decoder =
            crate::family::qwen::qwen36::resident::decoder::ResidentDecoder::new_with_kv(
                crate::kernels::MlxKernels::try_new().unwrap(),
                &real.ckpt,
                host,
                262_144,
                crate::family::qwen::qwen36::settings::Activation::Bf16,
                KvDtype::F32,
            )
            .unwrap();
        decoder.routing = Routing::Device;
        let tokens: Vec<u32> = (0..65_544).map(|i| token(i as u32)).collect();
        // Two fills: 65,536 (len == cap, the 8-row window crosses a KV_STEP growth) and
        // 65,520 (8 rows fit the spare capacity, no growth) - the second separates the
        // plain append from the rebuild. The premise itself is asserted from the
        // capacity rule, not from the fill comments: at 65,536 the rule grows the
        // cache for 8 more rows, at 65,520 (cap 65,792) it does not.
        let step = crate::family::qwen::qwen36::resident::kv_plan::KV_STEP;
        let cap_at = |len: usize| {
            crate::family::qwen::qwen36::resident::kv_plan::next_capacity(len, 0, 0, step, 0)
                .unwrap()
        };
        let cap_65536 = cap_at(65_536);
        let cap_65520 = cap_at(65_520);
        assert!(
            crate::family::qwen::qwen36::resident::kv_plan::next_capacity(
                65_536, 8, cap_65536, step, 0
            )
            .unwrap()
                > cap_65536,
            "the 65,536 fill must cross a growth boundary for 8 rows"
        );
        assert_eq!(
            crate::family::qwen::qwen36::resident::kv_plan::next_capacity(
                65_520, 8, cap_65520, step, 0
            )
            .unwrap(),
            cap_65520,
            "the 65,520 fill must fit its 8 rows in spare capacity"
        );
        for fill in [65_536usize, 65_520] {
            for (label, on) in [("eager", false), ("compiled", true)] {
                let mut state = decoder.zero_state().unwrap();
                ok(
                    decoder.prefill(&mut state, &tokens[..fill], StepMode::Prompt),
                    "prompt",
                );
                // A warm-up window under the same flag, dropped from the peak: the
                // first compiled window pays the closures' one-off compile work and
                // the flag flip's first allocation, none of which is the window's
                // steady transient under measurement.
                COMPILED_LAYER_TEST.store(on, Ordering::Relaxed);
                ok(
                    decoder.prefill(&mut state, &tokens[..8], StepMode::Record),
                    "warm-up",
                );
                COMPILED_LAYER_TEST.store(false, Ordering::Relaxed);
                decoder.kernels.reset_peak_memory().unwrap();
                let calls_before = decoder.kernels.compile_counters().attn.calls;
                COMPILED_LAYER_TEST.store(on, Ordering::Relaxed);
                ok(
                    decoder.prefill(&mut state, &tokens[65_536..65_544], StepMode::Window),
                    "window",
                );
                COMPILED_LAYER_TEST.store(false, Ordering::Relaxed);
                // The measured arm must have run the attention closures: a silent
                // gate failure would leave the counter flat and the peak vacuous.
                let calls = decoder.kernels.compile_counters().attn.calls - calls_before;
                assert!(
                    !on || calls > 0,
                    "the compiled window must call the attention closures (calls {calls})"
                );
                let peak = decoder.kernels.memory_stats().unwrap().peak;
                println!(
                    "COMPILED_LAYER_PEAK fill={fill} {label} peak_bytes={peak} attn_calls={calls}"
                );
            }
        }
    }

    /// Wall probe of the capacity-growth rebuild: successive 8-row Window steps through
    /// two KV_STEP=256 boundaries at a 64K fill, each step timed around the whole
    /// synchronous prefill call. A step that starts at a 256 multiple crosses a boundary
    /// and rebuilds every attention layer's buffers (one `grown` copy per side); the
    /// others append in place. Prints the mean wall of the crossing and non-crossing
    /// steps; the difference is the per-crossing rebuild cost of all attention layers.
    /// Ignored without the checkpoint (Mac, `Q36_CKPT_DIR`).
    #[test]
    #[ignore = "needs the real checkpoint on the Mac; run with --ignored"]
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64",))]
    /// NOTE: valid only with `Q36_KV_GEOMETRIC` unset. The bucket labels below are the
    /// quantum law's crossings (`from` 65,280 and 65,536 grow to 65,536 and 65,792);
    /// the probe compares against a plain append and pins nothing about the geometric
    /// law's capacities or crossing positions.
    fn window_step_wall_at_capacity_boundaries() {
        let _serial = crate::native_test_lock();
        let dir = crate::family::qwen::qwen36::resident::real::env_path("Q36_CKPT_DIR");
        let real = crate::family::qwen::qwen36::resident::real::open(&dir);
        let host = crate::family::qwen::qwen36::host_load::HostWeights::load(
            &real.ckpt,
            &crate::family::spec::QWEN3_6_35B_A3B,
            &real.config,
        )
        .unwrap();
        let kv = match std::env::var("Q36_KV_DTYPE").as_deref() {
            Ok("q8") => KvDtype::Q8,
            _ => KvDtype::F32,
        };
        let mut decoder =
            crate::family::qwen::qwen36::resident::decoder::ResidentDecoder::new_with_kv(
                crate::kernels::MlxKernels::try_new().unwrap(),
                &real.ckpt,
                host,
                262_144,
                crate::family::qwen::qwen36::settings::Activation::Bf16,
                kv,
            )
            .unwrap();
        decoder.routing = Routing::Device;
        // Start just below the 65_536 boundary and step 8 rows at a time through two
        // boundaries (65_536 and 65_792): 40 steps, the two at multiples of 256 cross.
        let start = 65_280usize;
        let tokens: Vec<u32> = (0..start + 8 * 40).map(|i| token(i as u32)).collect();
        let mut state = decoder.zero_state().unwrap();
        ok(
            decoder.prefill(&mut state, &tokens[..start], StepMode::Prompt),
            "prompt",
        );
        let mut crossing = Vec::new();
        let mut steady = Vec::new();
        for step in 0..40u32 {
            let from = start + (step as usize) * 8;
            let t0 = std::time::Instant::now();
            ok(
                decoder.prefill(&mut state, &tokens[from..from + 8], StepMode::Window),
                "window",
            );
            let wall = t0.elapsed().as_secs_f64() * 1e3;
            if from.is_multiple_of(256) {
                crossing.push(wall);
            } else {
                steady.push(wall);
            }
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        println!(
            "BOUNDARY_WALL kv={kv:?} crossing_ms={} n={} steady_ms={} n={}",
            mean(&crossing),
            crossing.len(),
            mean(&steady),
            steady.len(),
        );
    }

    /// Byte parity of the KV caches across growth boundaries, asserted in-process: one
    /// prompt of 1,300 tokens fed in 256-row chunks crosses five quantum boundaries
    /// (capacities 256..1,536) or three geometric doublings (256, 512, 1,024, 2,048);
    /// after the two shared growths, every later capacity differs between the laws. The
    /// cache VALUES must be identical under either law, so the test prefills a quantum
    /// state and a geometric state from the same decoder and asserts the value vectors
    /// equal while the capacities differ. A per-law digest is still printed for the
    /// external runs. Ignored without the checkpoint (Mac, `Q36_CKPT_DIR`).
    #[test]
    #[ignore = "needs the real checkpoint on the Mac; run with --ignored"]
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64",))]
    fn kv_values_match_across_growth_boundaries() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let _serial = crate::native_test_lock();
        let dir = crate::family::qwen::qwen36::resident::real::env_path("Q36_CKPT_DIR");
        let real = crate::family::qwen::qwen36::resident::real::open(&dir);
        let host = crate::family::qwen::qwen36::host_load::HostWeights::load(
            &real.ckpt,
            &crate::family::spec::QWEN3_6_35B_A3B,
            &real.config,
        )
        .unwrap();
        let mut decoder =
            crate::family::qwen::qwen36::resident::decoder::ResidentDecoder::new_with_kv(
                crate::kernels::MlxKernels::try_new().unwrap(),
                &real.ckpt,
                host,
                262_144,
                crate::family::qwen::qwen36::settings::Activation::Bf16,
                KvDtype::F32,
            )
            .unwrap();
        decoder.routing = Routing::Device;
        // 256-row chunks make every 256-token quantum a growth event; the decoder's
        // default 512 would merge the boundaries in pairs.
        decoder.set_chunk_rows(256).unwrap();
        let tokens: Vec<u32> = (0..1_300u32).map(token).collect();
        let a = &decoder.weights.shape.attn;
        let (kv_heads, width) = (a.heads_kv as u32, a.head_dim as u32);

        // A fn, not a closure: a closure would hold its borrow of `decoder.kernels`
        // across the `decoder.prefill` calls below.
        fn digest(
            state: &mut crate::family::qwen::qwen36::resident::state::ResidentState,
            kernels: &mut crate::kernels::MlxKernels,
            kv_heads: u32,
            width: u32,
            geometric: bool,
        ) -> (Vec<Vec<f32>>, u64, usize) {
            let values = state.attn_kv_values(kernels, kv_heads, width).unwrap();
            let mut hasher = DefaultHasher::new();
            for side in &values {
                side.len().hash(&mut hasher);
                for word in side {
                    word.to_bits().hash(&mut hasher);
                }
            }
            let cap = state.attn_cap();
            println!(
                "KV_GROWTH_DIGEST geometric={geometric} cap={cap} sides={} values={} digest={:016x}",
                values.len(),
                values.iter().map(Vec::len).sum::<usize>(),
                hasher.finish(),
            );
            (values, hasher.finish(), cap)
        }

        // Both laws in one process: the quantum state from `zero`, the geometric state
        // from `zero_geometric`, regardless of the ambient Q36_KV_GEOMETRIC.
        let mut quantum = crate::family::qwen::qwen36::resident::state::ResidentState::zero(
            &mut decoder.kernels,
            &decoder.weights,
        )
        .unwrap();
        ok(
            decoder.prefill(&mut quantum, &tokens, StepMode::Prompt),
            "quantum prompt",
        );
        let (quantum_values, quantum_digest, quantum_cap) =
            digest(&mut quantum, &mut decoder.kernels, kv_heads, width, false);

        let mut geometric =
            crate::family::qwen::qwen36::resident::state::ResidentState::zero_geometric(
                &mut decoder.kernels,
                &decoder.weights,
                262_144,
            )
            .unwrap();
        ok(
            decoder.prefill(&mut geometric, &tokens, StepMode::Prompt),
            "geometric prompt",
        );
        let (geometric_values, geometric_digest, geometric_cap) =
            digest(&mut geometric, &mut decoder.kernels, kv_heads, width, true);

        assert_eq!(
            quantum_values, geometric_values,
            "the KV values must be identical under either growth law"
        );
        assert_eq!(quantum_digest, geometric_digest);
        // 1,300 tokens at step 256. Capacity sequences: quantum 256, 512, 768, 1,024,
        // 1,280, 1,536 (six allocations); geometric 256, 512, 1,024, 2,048 (four). The
        // first two allocations coincide, and every capacity from the third differs.
        assert_eq!(quantum_cap, 1_536, "the quantum capacity");
        assert_eq!(geometric_cap, 2_048, "the geometric capacity");
    }

    /// Under the geometric law admission charges the ALLOCATED capacity, not the valid
    /// length: sessions ending just past a doubling charge the doubled capacity, several
    /// sessions sum, and a session that cannot afford its next capacity is refused by the
    /// budget. The quantum control first proves the same fill charges its length only.
    #[test]
    fn geometric_admission_charges_the_allocated_capacity() {
        let _serial = crate::native_test_lock();
        let ckpt = setup();
        let (mut decoder, _) = decoder_and_oracle(&ckpt, 1_024);
        // 256-row chunks: the first chunk allocates 256 (a quantum from empty), the SECOND
        // chunk's 4 rows cross the 256 boundary and double to 512 - a session ends just
        // past a true doubling, not a first allocation.
        decoder.set_chunk_rows(256).unwrap();
        let tokens: Vec<u32> = (0..260).map(token).collect();

        // Quantum control: the charge is the valid length. Built with `zero`, so the
        // ambient Q36_KV_GEOMETRIC cannot flip the control's law.
        decoder.set_session_budget(SessionBudget::new(260 * GROWTH));
        let mut quantum = crate::family::qwen::qwen36::resident::state::ResidentState::zero(
            &mut decoder.kernels,
            &decoder.weights,
        )
        .unwrap();
        ok(
            decoder.prefill(&mut quantum, &tokens, StepMode::Prompt),
            "quantum prompt",
        );
        assert_eq!(decoder.session_used(), 260 * GROWTH);

        // Geometric: one session charges the ALLOCATED capacity (512 rows), two fit the
        // cap, the third is refused before it allocates anything.
        let one = 512 * GROWTH;
        decoder.set_session_budget(SessionBudget::new(2 * one));
        let mut first =
            crate::family::qwen::qwen36::resident::state::ResidentState::zero_geometric(
                &mut decoder.kernels,
                &decoder.weights,
                1_024,
            )
            .unwrap();
        ok(
            decoder.prefill(&mut first, &tokens, StepMode::Prompt),
            "first geometric prompt",
        );
        assert_eq!(
            first.attn_cap(),
            512,
            "260 tokens cross 256, so the cache doubles"
        );
        assert_eq!(
            decoder.session_used(),
            one,
            "the charge is the allocated capacity, not the valid length"
        );
        let mut second =
            crate::family::qwen::qwen36::resident::state::ResidentState::zero_geometric(
                &mut decoder.kernels,
                &decoder.weights,
                1_024,
            )
            .unwrap();
        ok(
            decoder.prefill(&mut second, &tokens, StepMode::Prompt),
            "second geometric prompt",
        );
        assert_eq!(decoder.session_used(), 2 * one);
        let mut third =
            crate::family::qwen::qwen36::resident::state::ResidentState::zero_geometric(
                &mut decoder.kernels,
                &decoder.weights,
                1_024,
            )
            .unwrap();
        let refused = decoder.prefill(&mut third, &tokens, StepMode::Prompt);
        assert!(
            matches!(refused, Err(EngError::MemoryPlan(_))),
            "{refused:?}"
        );
        assert_eq!(third.pos(), 0, "no chunk ran");
        assert!(!third.is_poisoned(), "a denial does not poison");
        assert_eq!(
            decoder.session_used(),
            2 * one,
            "the denial charges nothing"
        );
    }

    /// The geometric law holds at the Q8 form too: the same fill doubles the capacity
    /// through the Q8 append path. Ignored without the checkpoint (Mac, `Q36_CKPT_DIR`).
    #[test]
    #[ignore = "needs the real checkpoint on the Mac; run with --ignored"]
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64",))]
    fn geometric_growth_holds_at_the_q8_form() {
        let _serial = crate::native_test_lock();
        let dir = crate::family::qwen::qwen36::resident::real::env_path("Q36_CKPT_DIR");
        let real = crate::family::qwen::qwen36::resident::real::open(&dir);
        let host = crate::family::qwen::qwen36::host_load::HostWeights::load(
            &real.ckpt,
            &crate::family::spec::QWEN3_6_35B_A3B,
            &real.config,
        )
        .unwrap();
        let mut decoder =
            crate::family::qwen::qwen36::resident::decoder::ResidentDecoder::new_with_kv(
                crate::kernels::MlxKernels::try_new().unwrap(),
                &real.ckpt,
                host,
                262_144,
                crate::family::qwen::qwen36::settings::Activation::Bf16,
                KvDtype::Q8,
            )
            .unwrap();
        decoder.routing = Routing::Device;
        decoder.set_chunk_rows(256).unwrap();
        let tokens: Vec<u32> = (0..600u32).map(token).collect();
        let mut state =
            crate::family::qwen::qwen36::resident::state::ResidentState::zero_geometric(
                &mut decoder.kernels,
                &decoder.weights,
                262_144,
            )
            .unwrap();
        ok(
            decoder.prefill(&mut state, &tokens, StepMode::Prompt),
            "q8 prompt",
        );
        assert_eq!(
            state.attn_cap(),
            1_024,
            "600 tokens double 512 to 1,024 at Q8"
        );
    }

    /// A reset keeps the geometric law (`Q36_KV_GEOMETRIC` semantics, built directly):
    /// after a reset the caches grow by doubling again, not by one `KV_STEP`. Ignored
    /// without the checkpoint (Mac, `Q36_CKPT_DIR`).
    #[test]
    #[ignore = "needs the real checkpoint on the Mac; run with --ignored"]
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64",))]
    fn a_reset_keeps_the_geometric_law() {
        let _serial = crate::native_test_lock();
        let dir = crate::family::qwen::qwen36::resident::real::env_path("Q36_CKPT_DIR");
        let real = crate::family::qwen::qwen36::resident::real::open(&dir);
        let host = crate::family::qwen::qwen36::host_load::HostWeights::load(
            &real.ckpt,
            &crate::family::spec::QWEN3_6_35B_A3B,
            &real.config,
        )
        .unwrap();
        let mut decoder =
            crate::family::qwen::qwen36::resident::decoder::ResidentDecoder::new_with_kv(
                crate::kernels::MlxKernels::try_new().unwrap(),
                &real.ckpt,
                host,
                262_144,
                crate::family::qwen::qwen36::settings::Activation::Bf16,
                KvDtype::F32,
            )
            .unwrap();
        decoder.routing = Routing::Device;
        decoder.set_chunk_rows(256).unwrap();
        let tokens: Vec<u32> = (0..600u32).map(token).collect();
        let mut state =
            crate::family::qwen::qwen36::resident::state::ResidentState::zero_geometric(
                &mut decoder.kernels,
                &decoder.weights,
                262_144,
            )
            .unwrap();
        ok(
            decoder.prefill(&mut state, &tokens, StepMode::Prompt),
            "first prompt",
        );
        assert_eq!(state.attn_cap(), 1_024, "600 tokens double 512 to 1,024");
        decoder.reset(&mut state).unwrap();
        assert_eq!(state.attn_cap(), 0, "the reset state has no capacity");
        ok(
            decoder.prefill(&mut state, &tokens, StepMode::Prompt),
            "second prompt",
        );
        assert_eq!(
            state.attn_cap(),
            1_024,
            "after the reset the caches double again, not one KV_STEP (would be 768)"
        );
    }

    /// A prompt ending just past a doubling: 1,030 tokens cross 1,024, so the geometric
    /// law allocates 2,048 while the quantum law stays at 1,280. The charge EQUALS the
    /// allocated storage. Ignored without the checkpoint (Mac, `Q36_CKPT_DIR`).
    #[test]
    #[ignore = "needs the real checkpoint on the Mac; run with --ignored"]
    #[cfg(all(feature = "native-mlx", target_os = "macos", target_arch = "aarch64",))]
    fn a_prompt_just_past_a_doubling_charges_the_allocated_storage() {
        let _serial = crate::native_test_lock();
        let dir = crate::family::qwen::qwen36::resident::real::env_path("Q36_CKPT_DIR");
        let real = crate::family::qwen::qwen36::resident::real::open(&dir);
        let host = crate::family::qwen::qwen36::host_load::HostWeights::load(
            &real.ckpt,
            &crate::family::spec::QWEN3_6_35B_A3B,
            &real.config,
        )
        .unwrap();
        let mut decoder =
            crate::family::qwen::qwen36::resident::decoder::ResidentDecoder::new_with_kv(
                crate::kernels::MlxKernels::try_new().unwrap(),
                &real.ckpt,
                host,
                262_144,
                crate::family::qwen::qwen36::settings::Activation::Bf16,
                KvDtype::F32,
            )
            .unwrap();
        decoder.routing = Routing::Device;
        decoder.set_chunk_rows(256).unwrap();
        let tokens: Vec<u32> = (0..1_030u32).map(token).collect();
        let mut state =
            crate::family::qwen::qwen36::resident::state::ResidentState::zero_geometric(
                &mut decoder.kernels,
                &decoder.weights,
                262_144,
            )
            .unwrap();
        ok(
            decoder.prefill(&mut state, &tokens, StepMode::Prompt),
            "prompt",
        );
        let cap = state.attn_cap();
        assert_eq!(cap, 2_048, "1,030 crosses 1,024, so the cache doubles");
        // The charge is the ALLOCATED capacity: the stored bytes and the session charge
        // are equal, with no logical-vs-allocated gap to bound.
        let charged = state.charged_bytes().unwrap();
        let stored = crate::family::qwen::qwen36::resident::state::kv_storage_bytes(state.layers());
        assert_eq!(
            stored, charged,
            "the geometric charge must equal the allocated storage"
        );
    }

    #[test]
    fn a_chunk_matches_the_host_step_in_every_mode() {
        let _serial = crate::native_test_lock();
        let modes = [
            StepMode::Record,
            StepMode::Generate,
            StepMode::Logits,
            StepMode::Prompt,
        ];
        prefill_matches_the_host(8, 512, None, &modes);
        prefill_matches_the_host(1, 512, None, &[StepMode::Record]);
    }

    /// Forty tokens in chunks of 16, 16, and 8: the second and third chunk start at cached positions,
    /// and the DeltaNet ring wraps.
    #[test]
    fn forty_tokens_in_three_chunks_keep_parity() {
        let _serial = crate::native_test_lock();
        prefill_matches_the_host(40, 16, None, &[StepMode::Record, StepMode::Prompt]);
    }

    /// The tiny GQA checkpoint with the embedding scales of row `token` set to NaN, so that the
    /// row dequantizes to NaN and every router block of a chunk on that token is NaN (the fixture
    /// of the decode tests, copied for the chunk tests).
    fn nan_embedding_checkpoint(token: u32) -> StreamedCheckpoint {
        let mut entries = tiny::entries(&TINY_GQA);
        for (name, _, shape, bytes) in &mut entries {
            if name == "language_model.model.embed_tokens.scales" {
                let row_bytes = shape[1] as usize * 2;
                let at = token as usize * row_bytes;
                for pair in bytes[at..at + row_bytes].as_chunks_mut::<2>().0 {
                    *pair = crate::family::qwen::qwen36::fixtures::bf16(f32::NAN);
                }
            }
        }
        crate::family::qwen::qwen36::fixtures::checkpoint(entries)
    }

    /// A chunk whose first row dequantizes to NaN has NaN router blocks.
    /// The device path cannot check a row before it picks experts, so it fails at the chunk-end
    /// health readback with the `Backend` error of `route_experts`, after `begin`, and the state
    /// is poisoned until `reset`; the growth permit is released and the retire cap restored, as
    /// for any failed chunk. The host path fails inside `route_experts` at the first layer with
    /// the same error.
    #[test]
    fn a_nan_router_row_fails_the_chunk_at_the_health_readback() {
        let _serial = crate::native_test_lock();
        let ckpt = nan_embedding_checkpoint(7);
        let (mut decoder, _) = decoder_and_oracle(&ckpt, 1024);
        for routing in [Routing::Device, Routing::Host] {
            decoder.set_routing(routing);
            let mut state = decoder.zero_state().unwrap();
            let failed = decoder.prefill(&mut state, &[7, 1, 2], StepMode::Generate);
            assert!(
                matches!(
                    &failed,
                    Err(EngError::Backend {
                        operation: "route_experts",
                        ..
                    })
                ),
                "{routing:?}: {failed:?}"
            );
            assert!(state.is_poisoned(), "{routing:?}: a failed chunk poisons");
            assert_eq!(state.pos(), 0, "{routing:?}: position");
            assert_eq!(
                decoder.session_used(),
                0,
                "{routing:?}: the failed chunk released its permit"
            );
            let cap = decoder.kernels.set_retire_cap(1 << 20).unwrap();
            assert_eq!(
                cap, DECODE_RETIRE_CAP,
                "{routing:?}: the failed chunk restored the cap of the decoder"
            );
            decoder.kernels.set_retire_cap(DECODE_RETIRE_CAP).unwrap();
            decoder.reset(&mut state).unwrap();
            assert!(
                !state.is_poisoned() && state.pos() == 0,
                "{routing:?}: reset recovers"
            );
            let again = decoder.prefill(&mut state, &[1], StepMode::Generate);
            assert!(again.is_ok(), "{routing:?}: after reset {again:?}");
            assert_eq!(state.pos(), 1, "{routing:?}: position after reset");
        }
    }

    /// Eight tokens as one chunk under a small cap. The kernel ignores the sub-chunk size, so the
    /// result equals the whole chunk.
    #[test]
    fn sub_chunks_of_the_delta_layers_keep_parity() {
        let _serial = crate::native_test_lock();
        prefill_matches_the_host(
            8,
            512,
            Some(CAP_FOR_TWO),
            &[StepMode::Record, StepMode::Prompt],
        );
    }

    /// The same 8-token chunk under both routings. Both select experts
    /// from the same F32 probability bits with the same tie rule, so every recorded layer row and
    /// the logits agree within 1e-6 relative (stated; the only differences are the F32 summation
    /// order of the gate renormalization and the place of the gate product). The device run goes
    /// through the whole chunk step - the device MoE, the cadence evaluates, the health stack and
    /// its readback - and the host run keeps the reference path.
    #[test]
    fn the_same_chunk_under_host_and_device_routing_agrees() {
        let _serial = crate::native_test_lock();
        let ckpt = setup();
        let (mut decoder, _) = decoder_and_oracle(&ckpt, 1024);
        decoder.set_chunk_rows(8).unwrap();
        let tokens: Vec<u32> = (0..8).map(token).collect();
        let mut run = |routing: Routing, what: &str| -> StepResult {
            decoder.set_routing(routing);
            let mut state = decoder.zero_state().unwrap();
            ok(decoder.prefill(&mut state, &tokens, StepMode::Record), what)
        };
        let host = run(Routing::Host, "the host-routed chunk");
        let device = run(Routing::Device, "the device-routed chunk");
        assert!(
            host.routes.is_none() && device.routes.is_none(),
            "a chunk never reports routes"
        );
        assert_eq!(host.token, device.token, "the argmax of both routings");
        let relative = |got: &[f32], want: &[f32]| {
            let (mut diff, mut top) = (0f64, 0f64);
            for (&g, &w) in got.iter().zip(want) {
                diff = diff.max((f64::from(g) - f64::from(w)).abs());
                top = top.max(f64::from(w).abs());
            }
            diff / top
        };
        let host_rows = some(host.layer_out, "the host layer rows");
        let device_rows = some(device.layer_out, "the device layer rows");
        assert_eq!(device_rows.len(), host_rows.len(), "the layer count");
        for (l, (d, h)) in device_rows.iter().zip(&host_rows).enumerate() {
            assert_eq!(d.len(), h.len(), "layer {l} width");
            let error = relative(d, h);
            assert!(
                error <= 1e-6,
                "layer {l}: device against host relative error {error}"
            );
        }
        let error = relative(
            &some(device.logits, "the device logits"),
            &some(host.logits, "the host logits"),
        );
        assert!(
            error <= 1e-6,
            "logits: device against host relative error {error}"
        );
    }

    #[test]
    fn a_prompt_past_the_context_limit_is_refused_before_any_chunk_runs() {
        let _serial = crate::native_test_lock();
        let ckpt = setup();
        let (mut decoder, _) = decoder_and_oracle(&ckpt, 6);
        decoder.set_chunk_rows(3).unwrap();
        let mut state = decoder.zero_state().unwrap();
        // The first two chunks of 3 would fit; the whole prompt of 8 does not.
        let tokens: Vec<u32> = (0..8).map(token).collect();
        let refused = decoder.prefill(&mut state, &tokens, StepMode::Prompt);
        assert!(
            matches!(refused, Err(EngError::ContextLimit(_))),
            "{refused:?}"
        );
        assert_eq!(state.pos(), 0, "no chunk ran");
        assert!(!state.is_poisoned(), "a refusal does not poison");
        assert_eq!(decoder.budget.used(), 0, "no charge");
        let fits = decoder.prefill(&mut state, &tokens[..6], StepMode::Prompt);
        assert!(fits.is_ok(), "exactly the limit: {fits:?}");
        assert_eq!(state.pos(), 6);
    }

    #[test]
    fn a_denied_growth_permit_returns_memory_plan_and_publishes_the_earlier_chunks() {
        let _serial = crate::native_test_lock();
        let ckpt = setup();
        let (mut decoder, _) = decoder_and_oracle(&ckpt, 1024);
        // Cap 5 positions: a chunk of 8 is denied at once; chunks of 4 fit once and then are denied.
        decoder.set_session_budget(SessionBudget::new(5 * GROWTH));
        let tokens: Vec<u32> = (0..8).map(token).collect();
        let mut state = decoder.zero_state().unwrap();
        let denied = decoder.prefill(&mut state, &tokens, StepMode::Prompt);
        assert!(
            matches!(&denied, Err(EngError::MemoryPlan(m)) if m == "session growth requires 8192 bytes, available 5120"),
            "{denied:?}"
        );
        assert_eq!(state.pos(), 0, "nothing ran");
        assert!(!state.is_poisoned(), "a denial does not poison");
        assert_eq!(decoder.session_used(), 0, "a denial charges nothing");
        decoder.set_chunk_rows(4).unwrap();
        let second = decoder.prefill(&mut state, &tokens, StepMode::Prompt);
        assert!(
            matches!(&second, Err(EngError::MemoryPlan(m)) if m == "session growth requires 4096 bytes, available 1024"),
            "{second:?}"
        );
        assert_eq!(state.pos(), 4, "the first chunk stays published");
        assert!(!state.is_poisoned(), "a denial does not poison");
        assert_eq!(
            decoder.session_used(),
            4 * GROWTH,
            "the first chunk's charge"
        );
    }

    #[test]
    fn a_failed_chunk_poisons_the_state_releases_its_permit_restores_the_cap_and_reset_recovers() {
        let _serial = crate::native_test_lock();
        let ckpt = setup();
        let (mut decoder, _) = decoder_and_oracle(&ckpt, 1024);
        let mut state = decoder.zero_state().unwrap();
        let mut control = decoder.zero_state().unwrap();
        // Token 8 is outside the 8-row embedding. The read fails on the host after `begin` has
        // poisoned the state, so the adapter stays usable.
        let failed = decoder.prefill(&mut state, &[1, 2, 8, 3], StepMode::Generate);
        assert!(
            matches!(
                failed,
                Err(EngError::BadRequest(_) | EngError::Checkpoint(_))
            ),
            "{failed:?}"
        );
        assert!(state.is_poisoned(), "a failed chunk poisons the state");
        assert_eq!(state.pos(), 0, "a failed chunk does not advance");
        assert_eq!(
            decoder.session_used(),
            0,
            "the failed chunk released its permit"
        );
        let again = decoder.prefill(&mut state, &[1], StepMode::Generate);
        assert!(
            matches!(&again, Err(EngError::BadRequest(m)) if m.contains("reset")),
            "{again:?}"
        );
        let cap = decoder.kernels.set_retire_cap(1 << 20).unwrap();
        assert_eq!(
            cap, DECODE_RETIRE_CAP,
            "the failed chunk restored the cap of the decoder"
        );
        decoder.kernels.set_retire_cap(DECODE_RETIRE_CAP).unwrap();
        decoder.reset(&mut state).unwrap();
        assert!(!state.is_poisoned() && state.pos() == 0, "reset recovers");
        let got = decoder.prefill(&mut state, &[1, 2], StepMode::Record);
        let got = ok(got, "after reset");
        let want = decoder.prefill(&mut control, &[1, 2], StepMode::Record);
        let want = ok(want, "control");
        assert_parity(
            &some(got.logits, "logits after reset"),
            &some(want.logits, "control logits"),
            "logits after reset",
        );
    }

    #[test]
    fn an_empty_prompt_and_a_bad_chunk_size_are_bad_requests() {
        let _serial = crate::native_test_lock();
        let ckpt = setup();
        let (mut decoder, _) = decoder_and_oracle(&ckpt, 1024);
        let mut state = decoder.zero_state().unwrap();
        let empty = decoder.prefill(&mut state, &[], StepMode::Prompt);
        assert!(matches!(empty, Err(EngError::BadRequest(_))), "{empty:?}");
        for rows in [0, MAX_CHUNK_ROWS + 1] {
            let bad = decoder.set_chunk_rows(rows);
            assert!(
                matches!(bad, Err(EngError::BadRequest(_))),
                "{rows}: {bad:?}"
            );
        }
        assert_eq!(decoder.chunk_rows, 512, "a refused size changes nothing");
        assert!(decoder.set_chunk_rows(2_048).is_ok(), "the largest size");
        assert_eq!(state.pos(), 0);
        assert!(!state.is_poisoned());
    }

    /// The cap applies during the chunk and the previous cap returns afterwards. A cap of 1 byte
    /// forces a flush at every retire, so the chunk makes forced flushes. The default cap of
    /// `prefill` makes none on the tiny model.
    #[cfg(feature = "native-fault-qualification")]
    #[test]
    fn the_retire_cap_applies_during_the_chunk_and_returns_afterwards() {
        let _serial = crate::native_test_lock();
        let ckpt = setup();
        let (mut decoder, _) = decoder_and_oracle(&ckpt, 1024);
        let tokens: Vec<u32> = (0..3).map(token).collect();
        let mut state = decoder.zero_state().unwrap();
        let f0 = decoder.kernels.qualification_retire_stats().0;
        let tight = chunk_with_cap(&mut decoder, &mut state, &tokens, StepMode::Prompt, 1);
        ok(tight, "a 1-byte cap");
        let flushes = decoder.kernels.qualification_retire_stats().0 - f0;
        assert!(flushes > 0, "a 1-byte cap forces flushes: {flushes}");
        let restored = decoder.kernels.set_retire_cap(1 << 20).unwrap();
        assert_eq!(
            restored, DECODE_RETIRE_CAP,
            "the chunk restored the previous cap"
        );
        decoder.kernels.set_retire_cap(DECODE_RETIRE_CAP).unwrap();
        let mut again = decoder.zero_state().unwrap();
        let f1 = decoder.kernels.qualification_retire_stats().0;
        let loose = decoder.prefill(&mut again, &tokens, StepMode::Prompt);
        ok(loose, "the prefill cap");
        assert_eq!(
            decoder.kernels.qualification_retire_stats().0 - f1,
            0,
            "no flush at the prefill cap"
        );
        let after = decoder.kernels.set_retire_cap(1 << 20).unwrap();
        assert_eq!(
            after, DECODE_RETIRE_CAP,
            "the prefill restored the previous cap"
        );
    }

    /// End-to-end embedding latency with a synchronous host readback and a CPU oracle.
    /// Run the same probe in fresh processes with FIFI_MLX_GROUPED_IMPORT unset or 1.
    #[cfg(feature = "native-fault-qualification")]
    #[test]
    #[ignore = "times a synthetic affine embedding on Apple Silicon"]
    fn packed_embedding_import_timing() {
        let _serial = crate::native_test_lock();
        let ckpt = setup();
        let (mut decoder, _) = decoder_and_oracle(&ckpt, 1024);
        let weights = &decoder.weights;
        let mut ctx = Ctx {
            kernels: &mut decoder.kernels,
            consts: &weights.consts,
            compile: false,
        };
        let oracle = (0..8)
            .map(|id| {
                let row = stored::read_slice(&ckpt, &weights.embed, id).unwrap();
                crate::family::qwen::qwen36::host_cpu::dequantize_matrix(&row).unwrap()
            })
            .collect::<Vec<_>>();
        for rows in [8, 128] {
            for sample in 0..36 {
                let tokens: Vec<_> = (sample..sample + rows).map(token).collect();
                let before = ctx.kernels.qualification_sync_count();
                let started = std::time::Instant::now();
                let output = embed_rows(&mut ctx, &ckpt, &weights.embed, &tokens).unwrap();
                let host = ctx.kernels.readback(&output).unwrap();
                let elapsed = started.elapsed();
                let syncs = ctx.kernels.qualification_sync_count() - before;
                assert_eq!(syncs, fixture_embedding_imports() + 1);
                assert_eq!(host.shape(), &[rows, weights.shape.hidden as u32]);
                let expected = tokens.iter().flat_map(|&id| &oracle[id as usize]);
                assert!(
                    host.host_bytes()
                        .unwrap()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|bytes| u32::from_le_bytes(*bytes))
                        .eq(expected.map(|value| value.to_bits())),
                    "embedding differs from CPU for {rows} rows at sample {sample}"
                );
                if sample >= 4 {
                    println!(
                        "embed_sample rows={rows} sample={} syncs={syncs} ns={}",
                        sample - 4,
                        elapsed.as_nanos()
                    );
                }
            }
        }
    }

    /// Four layers, two DeltaNet layers. After the embedding import a device-routed
    /// Prompt chunk needs three layer evaluations, one final evaluation and one
    /// health readback. Generate, Logits and Record also read their requested outputs.
    /// The gated DeltaNet kernel adds no waits when the recurrence cap falls.
    #[cfg(feature = "native-fault-qualification")]
    #[test]
    fn each_prefill_uses_its_planned_synchronizations() {
        let _serial = crate::native_test_lock();
        let ckpt = setup();
        let (mut decoder, _) = decoder_and_oracle(&ckpt, 1024);
        let tokens: Vec<u32> = (0..8).map(token).collect();
        let syncs = |decoder: &ResidentDecoder<'_>| decoder.kernels.qualification_sync_count();
        let imports = fixture_embedding_imports();
        for (routing, after_import) in [
            (Routing::Device, [5, 6, 7, 8]),
            (Routing::Host, [7, 10, 11, 12]),
        ] {
            decoder.set_routing(routing);
            for (mode, want) in [
                (StepMode::Prompt, imports + after_import[0]),
                (StepMode::Generate, imports + after_import[1]),
                (StepMode::Logits, imports + after_import[2]),
                (StepMode::Record, imports + after_import[3]),
            ] {
                let mut state = decoder.zero_state().unwrap();
                let before = syncs(&decoder);
                ok(decoder.prefill(&mut state, &tokens, mode), "one chunk");
                assert_eq!(
                    syncs(&decoder) - before,
                    want,
                    "one chunk {routing:?} {mode:?}"
                );
            }
        }
        // The loop above ends on `Routing::Host`: the sub-chunk and three-chunk cases below count
        // the device-routed chunk, the production default, so they set it again.
        decoder.set_routing(Routing::Device);
        for (mode, want) in [
            (StepMode::Prompt, imports + 5),
            (StepMode::Record, imports + 8),
        ] {
            let mut state = decoder.zero_state().unwrap();
            let before = syncs(&decoder);
            let split = chunk_with_cap(&mut decoder, &mut state, &tokens, mode, CAP_FOR_TWO);
            ok(split, "sub-chunks");
            assert_eq!(syncs(&decoder) - before, want, "sub-chunks {mode:?}");
        }
        decoder.set_chunk_rows(3).unwrap();
        let mut state = decoder.zero_state().unwrap();
        let before = syncs(&decoder);
        let three = decoder.prefill(&mut state, &tokens, StepMode::Record);
        ok(three, "three chunks");
        assert_eq!(
            syncs(&decoder) - before,
            3 * imports + 5 + 5 + 8,
            "three chunks"
        );
    }

    /// `max|got - want| / max|want|`, the F32 gate metric, reported for the BF16 run.
    fn relative_error(got: &[f32], want: &[f32]) -> f64 {
        let (mut diff, mut top) = (0f64, 0f64);
        for (&g, &w) in got.iter().zip(want) {
            let (g, w) = (f64::from(g), f64::from(w));
            diff = diff.max((g - w).abs());
            top = top.max(w.abs());
        }
        if top > 0.0 { diff / top } else { f64::INFINITY }
    }

    /// A BF16 decoder runs the chunk path, and the chunk equals the BF16 one-token steps within the
    /// mode: every recorded layer row and the logits keep a cosine of at least 0.99999, the top 5
    /// and the argmax are equal, and the next 8 greedy tokens are equal. The max relative error is
    /// reported, not gated: BF16 rounding moves a row by more than the 1e-4 of the F32 gates
    /// without changing the mode's decisions. The committed state is F32 in every part with the
    /// position and charge of the chunk itself (asserted right after the chunk, before the
    /// one-token steps and the greedy loop move them on), a `Prompt` chunk commits the same F32
    /// state through the last-layer mid guard, and the chunk runs the default `Routing::Device`
    /// against `Host` one-token steps (the shape of the real-checkpoint gate 2): both paths select
    /// experts from the same F32 probability bits with the same tie rule, so no device-routing near
    /// tie can flake the comparison.
    #[test]
    fn a_bf16_chunk_matches_the_bf16_one_token_steps_within_the_mode() {
        let _serial = crate::native_test_lock();
        let ckpt = setup();
        let config = tiny::config(&TINY_GQA);
        let host = HostWeights::load(&ckpt, &TINY_GQA, &config).unwrap();
        let mut decoder = ResidentDecoder::new_with_activation(
            MlxKernels::try_new().unwrap(),
            &ckpt,
            host,
            1024,
            Activation::Bf16,
        )
        .unwrap();
        assert_eq!(
            decoder.weights.consts.act,
            Dtype::Bf16,
            "the decoder holds BF16"
        );
        decoder.set_chunk_rows(8).unwrap();
        let tokens: Vec<u32> = (0..16).map(token).collect();
        let mut chunked = decoder.zero_state().unwrap();
        let got = ok(
            decoder.prefill(&mut chunked, &tokens, StepMode::Record),
            "the BF16 chunk",
        );
        // The state of the chunk itself, before the one-token steps and the greedy loop below
        // move the position and the charge on.
        assert_eq!(chunked.pos(), tokens.len() as u32, "position");
        assert!(!chunked.is_poisoned(), "the chunk committed");
        assert_eq!(
            decoder.budget.used(),
            u64::from(tokens.len() as u32) * GROWTH,
            "the charge of the chunk"
        );
        for (l, layer) in chunked.layers().iter().enumerate() {
            match layer {
                LayerState::Delta { rec, ring } => {
                    assert_eq!(rec.dtype(), Dtype::F32, "layer {l} rec dtype");
                    assert_eq!(ring.dtype(), Dtype::F32, "layer {l} ring dtype");
                }
                LayerState::Attn(cache) => {
                    for tensor in cache.tensors() {
                        assert_eq!(tensor.dtype(), Dtype::F32, "layer {l} cache dtype");
                    }
                }
            }
        }
        let mut stepped = decoder.zero_state().unwrap();
        let (last, before) = tokens.split_last().unwrap();
        // The chunk above ran the default device routing; the one-token path routes on the host
        // (as in the real gate): both select from the same probability bits, so only the
        // accumulation of M > 1 against M = 1 differs, and no device near tie can flake the
        // top-5 and greedy equality below.
        decoder.set_routing(Routing::Host);
        for &t in before {
            ok(
                decoder.step(&mut stepped, t, StepMode::Prompt),
                "a BF16 one-token step",
            );
        }
        let want = ok(
            decoder.step(&mut stepped, *last, StepMode::Record),
            "the last BF16 step",
        );
        let mut max_rel = 0f64;
        for (l, (g, w)) in got
            .layer_out
            .as_ref()
            .unwrap()
            .iter()
            .zip(want.layer_out.as_ref().unwrap())
            .enumerate()
        {
            let cos = cosine(g, w);
            assert!(cos >= 0.99999, "layer {l}: cosine {cos}");
            max_rel = max_rel.max(relative_error(g, w));
        }
        let (g, w) = (got.logits.as_ref().unwrap(), want.logits.as_ref().unwrap());
        let logits_cos = cosine(g, w);
        assert!(logits_cos >= 0.99999, "logits cosine {logits_cos}");
        assert_eq!(top5(g), top5(w), "the top 5 of the mode");
        assert_eq!(got.token, want.token, "the argmax of the mode");
        max_rel = max_rel.max(relative_error(g, w));
        eprintln!(
            "bf16 chunk against steps: max relative error {max_rel:.3e} (reported, not gated)"
        );
        let (mut a, mut b) = (vec![got.token.unwrap()], vec![want.token.unwrap()]);
        for _ in 1..8 {
            let next = ok(
                decoder.step(&mut chunked, *a.last().unwrap(), StepMode::Generate),
                "greedy after the chunk",
            );
            a.push(next.token.unwrap());
            let next = ok(
                decoder.step(&mut stepped, *b.last().unwrap(), StepMode::Generate),
                "greedy after the steps",
            );
            b.push(next.token.unwrap());
        }
        assert_eq!(a, b, "the next 8 greedy tokens of the mode");
        // A `Prompt` chunk runs the same guards without the head and without the last layer's
        // MoE, so the last layer's `mid` carries the guard alone: it commits an F32 state
        // at the same position and returns nothing.
        let mut prompt = decoder.zero_state().unwrap();
        let got = ok(
            decoder.prefill(&mut prompt, &tokens, StepMode::Prompt),
            "a BF16 chunk in Prompt mode",
        );
        assert_eq!(
            got,
            StepResult {
                window_logits: None,
                token: None,
                logits: None,
                layer_out: None,
                routes: None,
                probs: None
            },
            "a Prompt chunk returns nothing"
        );
        assert_eq!(prompt.pos(), tokens.len() as u32, "the Prompt position");
        assert!(!prompt.is_poisoned(), "the Prompt chunk committed");
        for (l, layer) in prompt.layers().iter().enumerate() {
            match layer {
                LayerState::Delta { rec, ring } => {
                    assert_eq!(rec.dtype(), Dtype::F32, "layer {l} rec dtype");
                    assert_eq!(ring.dtype(), Dtype::F32, "layer {l} ring dtype");
                }
                LayerState::Attn(cache) => {
                    for tensor in cache.tensors() {
                        assert_eq!(tensor.dtype(), Dtype::F32, "layer {l} cache dtype");
                    }
                }
            }
        }
    }

    /// The state guards are pinned separately from the casts. A BF16
    /// convolution ring handed to the chunk makes the mixed concatenate produce a BF16 new ring,
    /// and the chunk refuses it before the `evaluate` with the dtype guard text; the error leaves
    /// the state poisoned, because it happens after `begin`.
    #[test]
    fn a_chunk_refuses_a_bf16_ring_through_the_state_dtype_guard() {
        let _serial = crate::native_test_lock();
        let ckpt = setup();
        let config = tiny::config(&TINY_GQA);
        let host = HostWeights::load(&ckpt, &TINY_GQA, &config).unwrap();
        let mut decoder = ResidentDecoder::new_with_activation(
            MlxKernels::try_new().unwrap(),
            &ckpt,
            host,
            1024,
            Activation::Bf16,
        )
        .unwrap();
        decoder.set_chunk_rows(8).unwrap();
        let mut state = decoder.zero_state().unwrap();
        // Take the committed layers out, as the chunk does, and cast one Delta ring to BF16: the
        // graph builder then plans a BF16 new ring, which only the guard refuses.
        let mut old = state.begin();
        let at = old
            .iter()
            .position(|layer| matches!(layer, LayerState::Delta { .. }))
            .unwrap();
        if let LayerState::Delta { ring, .. } = &old[at] {
            let bad = decoder.kernels.cast(ring, Dtype::Bf16).unwrap();
            if let LayerState::Delta { ring, .. } = &mut old[at] {
                *ring = bad;
            }
        }
        assert_eq!(
            old.iter()
                .filter(|layer| matches!(layer, LayerState::Delta { ring, .. } if ring.dtype() == Dtype::Bf16))
                .count(),
            1,
            "exactly one ring is BF16"
        );
        let tokens: Vec<u32> = (0..8).map(token).collect();
        let rows = row_count(&tokens).unwrap();
        let growth = advance_charge(&state, &decoder.weights, rows).unwrap();
        let permit = decoder.budget.acquire_growth(growth).unwrap();
        let refused = run(
            &mut decoder,
            &mut state,
            old,
            permit,
            &tokens,
            StepMode::Generate,
            PREFILL_RETIRE_CAP,
        );
        assert!(
            matches!(&refused, Err(EngError::Backend { message, .. }) if message.contains("has dtype")),
            "the dtype guard refuses the BF16 ring: {:?}",
            refused.as_ref().err()
        );
    }

    /// The Q8 form through the decoder's chunked prefill, in both
    /// activation dtypes: eight tokens in chunks of 3 rows (3, 3, 2) commit without a dtype-guard
    /// refusal, leave every attention cache in the Q8 form with U32 codes and scales and biases of
    /// the ACTIVATION dtype, hold all eight positions, charge the hand-derived Q8 bytes to the
    /// session budget, and return finite logits. On the tiny KV8 model (2 key-value heads of
    /// width 64, two attention layers) one layer and position takes 288 bytes with F32 scales and
    /// 272 with BF16 scales (codes 2 * 2 * 64 = 256, plus 2 sides * 2 arrays * 2 heads * 1 group
    /// * the scale width), so the charge is 2 * 8 * 288 = 4,608 or 2 * 8 * 272 = 4,352.
    fn q8_prefill_keeps_the_form_and_the_charge(
        activation: Activation,
        scale_dtype: Dtype,
        per_layer: u64,
    ) {
        use crate::family::qwen::qwen36::settings::KvDtype;
        let _serial = crate::native_test_lock();
        let ckpt = tiny::checkpoint(&tiny::TINY_KV8);
        let host =
            HostWeights::load(&ckpt, &tiny::TINY_KV8, &tiny::config(&tiny::TINY_KV8)).unwrap();
        let mut decoder = ResidentDecoder::new_with_kv(
            MlxKernels::try_new().unwrap(),
            &ckpt,
            host,
            64,
            activation,
            KvDtype::Q8,
        )
        .unwrap();
        decoder.set_chunk_rows(3).unwrap();
        let tokens: Vec<u32> = (0..8u32).map(|t| t % 7 + 1).collect();
        let mut state = decoder.zero_state().unwrap();
        let got = ok(
            decoder.prefill(&mut state, &tokens, StepMode::Logits),
            "the Q8 chunked prefill",
        );
        assert_eq!(state.pos(), 8, "position");
        assert!(!state.is_poisoned(), "the chunks committed");
        assert_eq!(
            decoder.budget.used(),
            2 * 8 * per_layer,
            "the Q8 charge of the eight positions"
        );
        let mut caches = 0;
        for layer in state.layers() {
            if let LayerState::Attn(cache) = layer {
                caches += 1;
                assert_eq!(cache.len, 8, "valid positions");
                for (index, tensor) in cache.tensors().iter().enumerate() {
                    let want = if index % 3 == 0 {
                        Dtype::U32
                    } else {
                        scale_dtype
                    };
                    assert_eq!(tensor.dtype(), want, "part {index} of the Q8 cache");
                }
            }
        }
        assert_eq!(caches, 2, "two attention layers");
        let logits = some(got.logits, "the logits of the last chunk");
        assert!(logits.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn a_q8_chunked_prefill_keeps_the_q8_form_and_charge_with_f32_scales() {
        q8_prefill_keeps_the_form_and_the_charge(Activation::F32, Dtype::F32, 288);
    }

    #[test]
    fn a_q8_chunked_prefill_keeps_the_q8_form_and_charge_with_bf16_scales() {
        q8_prefill_keeps_the_form_and_the_charge(Activation::Bf16, Dtype::Bf16, 272);
    }
}
