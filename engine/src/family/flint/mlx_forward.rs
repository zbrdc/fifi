//! One T-row Flint forward, shared by prefill chunks and one-row decode.

use super::{
    factory::context_limit,
    mlx_expert_cache::LayerExpertCache,
    mlx_model::{Ffn, Layer, Model, Routed, SwiGlu, expert_pipeline_flagged, expert_read_runs},
    mlx_route,
    mlx_state::{ChunkCachePlan, Plane, State, WINDOW},
    precision_native,
};
use crate::{
    EngError,
    kernels::{
        BinaryOp, BoundedIndices, MlxKernels,
        mlx::{KvBlock, SharedAttention, native::compile::FlintTailArgs},
    },
    tensor::{Dtype, ExecutionTensor, Tensor},
};

/// Graph-cache routing: the compiled tail serves only one-row chunks (decode steps and
/// single-row prefill pieces) with the flag armed. Multi-row prefill chunks keep the
/// eager tail unconditionally (their row counts would multiply the compile cache keys).
pub(in crate::family::flint) fn compiled_tail_routes(rows: u32) -> bool {
    crate::kernels::mlx::compile_layer_flagged() && rows == 1
}

#[cfg(test)]
use super::{
    mlx_math,
    mlx_qualification::{Span, capture, injected_input, wanted},
};

type Result<T> = std::result::Result<T, EngError>;

#[path = "mlx_prefill_pair.rs"]
mod prefill_pair;
pub(super) use prefill_pair::{PairPlan, PairStaging};

/// pp attribution probe (test builds): under FLINT_QUAL_STAGE_SYNC, fence
/// `tensor` (evaluate + synchronize) so the enclosing span's elapsed time
/// includes the GPU work instead of only host submission. Perturbs the
/// async chain on purpose — the two trace modes bracket dispatch vs GPU
/// per stage. No-op in every other test run and absent from production.
#[cfg(test)]
fn stage_fence(k: &mut MlxKernels, label: &str, tensor: &ExecutionTensor) -> Result<()> {
    if std::env::var_os("FLINT_QUAL_STAGE_SYNC").is_some() {
        use std::sync::Mutex;
        use std::time::Instant;
        static LAST: Mutex<Option<Instant>> = Mutex::new(None);
        let before = Instant::now();
        k.evaluate(&[tensor])?;
        let done = Instant::now();
        // Fence-to-fence delta: GPU wall for the sub-stage this fence closes.
        let mut last = LAST.lock().expect("fence lock");
        let delta = last.map_or(0, |l| done.duration_since(l).as_micros() as u64);
        *last = Some(done);
        drop(last);
        eprintln!(
            "flint_fence {} {} {}",
            label,
            done.duration_since(before).as_micros(),
            delta
        );
    }
    Ok(())
}

/// Async chain: decode layers per evaluate group with the chain on. 49 layers -> 13 roots.
pub(crate) const GROUP_LAYERS: usize = 4;

/// Async-chain switch: one-row chunks (decode steps and single-row prefill pieces) are grouped into
/// `GROUP_LAYERS`-layer evaluate chains. Default ON (an A/B run measured step 0.1038 -> 0.0774 s
/// with bitwise-identical logits). The fail-safe rollback is `FIFI_FLINT_MLX_ASYNC_CHAIN=0` (or any
/// non-enable value — see `env_switch::env_allows_default_on`). Read once per process, and the
/// effective state is logged once at that read.
pub(in crate::family::flint) fn async_chain_flagged() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        let on = crate::env_switch::env_allows_default_on("FIFI_FLINT_MLX_ASYNC_CHAIN");
        // The one load line an operator needs to confirm a rollback.
        eprintln!("flint: async chain {}", if on { "on" } else { "off" });
        on
    })
}

/// Residual-coalesce switch: same fail-safe default-on polarity and once-per-process read as the
/// async chain. Default on (an A/B run measured 83.0 -> 72.1 ms/forward with bitwise-identical
/// trajectories). The rollback is any non-enable value, `=0` documented.
pub(in crate::family::flint) fn coalesce_residual_flagged() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        let on = crate::env_switch::env_allows_default_on("FIFI_FLINT_MLX_COALESCE_RESIDUAL");
        eprintln!("flint: residual coalesce {}", if on { "on" } else { "off" });
        on
    })
}

/// FIFI_FLINT_MLX_RING_VIEW routes full-attention KV planes onto the shape of the Qwen3.6 KV path.
/// The plane is appended in place, and attention consumes the whole plane instead of materializing
/// the chronological union per step. The kernel receives len = p0+1 separately from the plane's row
/// count. At a 4k prefix, the union measured ~227k KV rows/step. The history side of that union was
/// already a view. SWA planes keep their bounded two-slice union. Safety rests on MLX donating in
/// place only with a unique handle, never on any capacity change. Default ON. The fail-safe
/// rollback (`=0`, any non-enable value, non-UTF-8) stays off, so a mis-set rollback cannot fail
/// silently. Pure mapping from the environment value to the flag, testable without poisoning the
/// process-wide OnceLock: absent keeps the default ON. For a set value, only the explicit enable
/// words stay on. Non-UTF-8 and every other value roll back OFF (the
/// `env_allows_default_on` polarity).
pub(in crate::family::flint) fn ring_view_env_flag(
    value: std::result::Result<String, std::env::VarError>,
) -> bool {
    crate::env_switch::env_result_allows_default_on(value)
}

/// Reads FIFI_FLINT_MLX_RING_VIEW once per process and logs the one load
/// line an operator needs to confirm a rollback.
pub(in crate::family::flint) fn ring_view_flagged() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        let on = ring_view_env_flag(std::env::var("FIFI_FLINT_MLX_RING_VIEW"));
        // The one load line an operator needs to confirm a rollback. The
        // route additionally requires the chained commit, so report the
        // EFFECTIVE state: with ASYNC_CHAIN=0 the flag is armed but inert.
        // Reading the chain env directly (not via its OnceLock) keeps this
        // line side-effect-free and order-independent.
        let chain = crate::env_switch::env_allows_default_on("FIFI_FLINT_MLX_ASYNC_CHAIN");
        let state = if !on {
            "off"
        } else if chain {
            "on"
        } else {
            "on (inert: async chain off)"
        };
        eprintln!("flint: ring view {state}");
        on
    })
}

/// The geometry a chunk must have before the ring-view route may arm. Bundled (not five positional
/// bools) because every field is part of one safety argument. In that argument, `chained` comes
/// from the CALLER's commit choice, never from the global chain flag. Thus a fenced caller cannot
/// meet the route by accident and then hit the guarded-commit rejection.
pub(in crate::family::flint) struct RingViewGeometry {
    pub(in crate::family::flint) full: bool,
    pub(in crate::family::flint) wrapped: bool,
    pub(in crate::family::flint) one_row: bool,
    pub(in crate::family::flint) chained: bool,
}

/// The pure routing predicate: arm only for a full-attention plane whose one-row chunk does not
/// wrap the ring, committed by the chained commit. The flag must also be set. Pure in `flagged`
/// so both polarities are unit-tested without poisoning the process-wide OnceLock.
pub(in crate::family::flint) fn ring_view_routes_with(
    geo: RingViewGeometry,
    flagged: bool,
) -> bool {
    geo.chained && geo.one_row && geo.full && !geo.wrapped && flagged
}

/// Process-flag wrapper around [`ring_view_routes_with`].
pub(in crate::family::flint) fn ring_view_routes(geo: RingViewGeometry) -> bool {
    ring_view_routes_with(geo, ring_view_flagged())
}

/// Prefill-group chaining switch (an attribution run measured the fenced `Plane::commit_chunk`
/// costs 8.4 ms x 392 on pp4096 while the chained commit is graph-ordered and fence-free). Default
/// OFF: multi-row chunks keep the reviewed per-layer-fence path until the A/B proves >=+10% pp4096
/// tok/s. Rollback is `FIFI_FLINT_MLX_PREFILL_CHAIN=0` (or any non-enable value). Memory note: a
/// chained multi-row group holds up to GROUP_LAYERS layers of un-rooted graph (chunk-sized
/// activations) before the boundary evaluate retires them. The retire cap still bounds that graph.
pub(in crate::family::flint) fn prefill_chain_flagged() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        let on = match std::env::var("FIFI_FLINT_MLX_PREFILL_CHAIN") {
            Err(_) => false,
            Ok(value) => crate::env_switch::env_allows_value(Some(&value)),
        };
        // The one load line an operator needs to confirm a rollback.
        eprintln!("flint: prefill chain {}", if on { "on" } else { "off" });
        on
    })
}

/// The chain routes one-row chunks (decode steps and single-row prefill pieces) on the async-chain
/// flag alone. The chain routes multi-row prefill chunks only with the prefill-chain switch
/// additionally arming them. The switch is OFF by default. The fenced per-layer commit stays the
/// reviewed default for prefill.
fn chain_routes_with(rows: u32, prefill_armed: bool) -> bool {
    rows == 1 || (prefill_armed && rows > 1)
}

fn chain_routes(rows: u32) -> bool {
    async_chain_flagged() && chain_routes_with(rows, prefill_chain_flagged())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeadMode {
    None,
    Logits,
    LogitsRows,
    Greedy(u32),
}

enum HeadResult {
    None,
    Logits(Vec<f32>),
    LogitsRows(Vec<Vec<f32>>),
    Greedy(u32),
}

impl Model {
    /// Family-private teacher-forcing seam. No sampling, template, or public debug API.
    pub(super) fn step(
        &mut self,
        state: &mut State,
        token: u32,
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        self.prefill_rows(state, &[token], logits)
    }

    /// Runs one greedy step over `sampler_vocab` visible ids without reading back full logits.
    pub(super) fn step_greedy(
        &mut self,
        state: &mut State,
        token: u32,
        sampler_vocab: u32,
    ) -> Result<u32> {
        match self.run_rows(state, &[token], HeadMode::Greedy(sampler_vocab))? {
            HeadResult::Greedy(id) => Ok(id),
            _ => Err(step_err("greedy step returned no token id")),
        }
    }

    pub(super) fn prefill_rows(
        &mut self,
        state: &mut State,
        tokens: &[u32],
        logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let mode = if logits {
            HeadMode::Logits
        } else {
            HeadMode::None
        };
        match self.run_rows(state, tokens, mode)? {
            HeadResult::None => Ok(None),
            HeadResult::Logits(row) => Ok(Some(row)),
            HeadResult::Greedy(_) | HeadResult::LogitsRows(_) => {
                Err(step_err("logits step returned a non-single-row result"))
            }
        }
    }

    fn run_rows(
        &mut self,
        state: &mut State,
        tokens: &[u32],
        mode: HeadMode,
    ) -> Result<HeadResult> {
        let rows = u32::try_from(tokens.len())
            .map_err(|_| EngError::BadRequest("Flint chunk row count exceeds u32".into()))?;
        check_step_inputs(state, tokens, context_limit(), rows)?;
        // Partial layer writes never become a usable state. Reset discards all planes.
        state.valid = false;
        #[cfg(feature = "native-fault-qualification")]
        let timing = (self.streamed_expert_bytes != 0)
            .then(|| super::mlx_expert_timing::ForwardTiming::begin(&self.kernels, state.pos))
            .flatten();
        let result = self.forward(&mut [&mut *state], tokens, mode);
        if result.is_ok() {
            state.valid = true;
            #[cfg(feature = "native-fault-qualification")]
            if let Some(timing) = timing {
                timing.finish(&self.kernels, rows, state.full_capacity);
            }
        }
        result
    }

    fn forward(
        &mut self,
        states: &mut [&mut State],
        tokens: &[u32],
        mode: HeadMode,
    ) -> Result<HeadResult> {
        let multi = mode == HeadMode::LogitsRows;
        let rows = tokens.len() as u32;
        let per_row = if multi { 1 } else { rows };
        let chain = !multi && chain_routes(rows);
        #[cfg(test)]
        let pos0 = states[0].pos;
        #[cfg(test)]
        let span = Span::begin("embedding_read", pos0, None, None);
        let packed = self.source.embedding_rows(tokens)?;
        #[cfg(test)]
        span.finish(Some((packed.payload().dtype(), packed.payload().shape())));
        #[cfg(test)]
        let span = Span::begin(
            "embedding_dequantize",
            pos0,
            None,
            Some((packed.payload().dtype(), packed.payload().shape())),
        );
        let embedding = super::precision::embedding(&packed)?;
        #[cfg(test)]
        span.finish(Some((embedding.dtype(), embedding.shape())));
        #[cfg(test)]
        let span = Span::begin(
            "embedding_import",
            pos0,
            None,
            Some((embedding.dtype(), embedding.shape())),
        );
        let mut x = self.kernels.import_tensor(&embedding)?;
        #[cfg(test)]
        span.finish(Some((x.dtype(), x.shape())));
        drop((embedding, packed));
        let mut health = Vec::new();
        let coalesce_residual = coalesce_residual_flagged();
        let group = GROUP_LAYERS;
        for (index, layer) in self.layers.iter().enumerate() {
            #[cfg(test)]
            if !multi
                && rows == 1
                && let Some(input) = injected_input((index, pos0), &mut self.kernels)?
            {
                x = input;
            }
            #[cfg(test)]
            let span = Span::begin(
                "layer_attention",
                pos0,
                Some(index),
                Some((x.dtype(), x.shape())),
            );
            #[cfg(test)]
            capture((index, pos0), "input", &mut self.kernels, &x)?;
            #[cfg(test)]
            stage_fence(&mut self.kernels, "attn_out", &x)?;
            let normalized = self.kernels.rms_norm(&x, &layer.input_norm, 1e-6)?;
            #[cfg(test)]
            capture((index, pos0), "norm-input", &mut self.kernels, &normalized)?;
            let n = states.len();
            let (mut plans, mut planes) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for s in states.iter_mut() {
                s.ensure_full_capacity(&mut self.kernels, s.pos + per_row)?;
                plans.push(ChunkCachePlan::new(index, s.pos, per_row, s.full_capacity)?);
                planes.push(&mut s.planes[index]);
            }
            let attended = attention_rows(
                &mut self.kernels,
                layer,
                &normalized,
                &mut planes,
                &plans,
                chain,
            )?;
            drop(planes);
            #[cfg(test)]
            capture(
                (index, pos0),
                "attention-projection",
                &mut self.kernels,
                &attended,
            )?;
            #[cfg(test)]
            stage_fence(&mut self.kernels, "attn_commit", &attended)?;
            #[cfg(test)]
            span.finish(Some((attended.dtype(), attended.shape())));
            #[cfg(test)]
            let span = Span::begin("layer_ffn", pos0, Some(index), Some((x.dtype(), x.shape())));
            #[cfg(test)]
            let layer_evaluate_span: Span;
            let eager_tail_keepalive: (Option<ExecutionTensor>, Option<ExecutionTensor>);
            if !multi && compiled_tail_routes(rows) && matches!(layer.ffn, Ffn::Dense(_)) {
                eager_tail_keepalive = (None, None);
                let Ffn::Dense(dense) = &layer.ffn else {
                    return Err(EngError::BadRequest(
                        "flint compiled tail needs a dense FFN".into(),
                    ));
                };
                let width = match x.shape() {
                    [_, width] => *width,
                    _ => {
                        return Err(EngError::BadRequest(
                            "flint compiled tail input must be two dimensional".into(),
                        ));
                    }
                };
                x = self.kernels.flint_compiled_tail(&FlintTailArgs {
                    x: &x,
                    attended: &attended,
                    gamma: &layer.post_norm,
                    packed: [&dense.gate, &dense.up, &dense.down],
                    hidden: width,
                    eps: 1e-6,
                })?;
                #[cfg(test)]
                span.finish(Some((x.dtype(), x.shape())));
                #[cfg(test)]
                {
                    layer_evaluate_span = Span::begin(
                        "layer_evaluate",
                        pos0,
                        Some(index),
                        Some((x.dtype(), x.shape())),
                    );
                }
            } else {
                x = self.kernels.binary(BinaryOp::Add, &x, &attended)?;
                #[cfg(test)]
                capture(
                    (index, pos0),
                    "post-attention-residual",
                    &mut self.kernels,
                    &x,
                )?;
                let normalized = self.kernels.rms_norm(&x, &layer.post_norm, 1e-6)?;
                #[cfg(test)]
                capture(
                    (index, pos0),
                    "norm-post-attention",
                    &mut self.kernels,
                    &normalized,
                )?;
                let (ff, route_health) = ffn(&mut self.kernels, &layer.ffn, &normalized)?;
                if let Some(row) = route_health {
                    health.push(row);
                }
                #[cfg(test)]
                capture((index, pos0), "ffn-output", &mut self.kernels, &ff)?;
                #[cfg(test)]
                stage_fence(&mut self.kernels, "ffn_out", &ff)?;
                #[cfg(test)]
                span.finish(Some((ff.dtype(), ff.shape())));
                #[cfg(test)]
                {
                    layer_evaluate_span = Span::begin(
                        "layer_evaluate",
                        pos0,
                        Some(index),
                        Some((ff.dtype(), ff.shape())),
                    );
                }
                x = self.kernels.binary(BinaryOp::Add, &x, &ff)?;
                // (ff, normalized): tuple fields drop in declaration order (reverse local creation).
                eager_tail_keepalive = (Some(ff), Some(normalized));
            }
            #[cfg(test)]
            capture((index, pos0), "output", &mut self.kernels, &x)?;
            let final_layer = index + 1 == self.layers.len();
            if chain && ((index + 1) % group == 0 || final_layer) {
                let mut roots: Vec<&ExecutionTensor> = vec![&x];
                let first = index - index % group;
                for plane in &states[0].planes[first..=index] {
                    if let Some(held) = plane.as_ref() {
                        roots.extend(held.append_roots());
                    }
                }
                self.kernels.evaluate(&roots)?;
            }
            if !chain && (multi || !coalesce_residual || (final_layer && mode == HeadMode::None)) {
                self.kernels.evaluate(&[&x])?;
            }
            #[cfg(test)]
            layer_evaluate_span.finish(Some((x.dtype(), x.shape())));
            drop(eager_tail_keepalive);
        }
        for s in states.iter_mut() {
            s.pos += per_row; // bounded by ChunkCachePlan before any layer write
        }
        self.finish_head(x, &health, mode, rows, states[0].pos - 1)
    }

    fn finish_head(
        &mut self,
        x: ExecutionTensor,
        health: &[ExecutionTensor],
        mode: HeadMode,
        rows: u32,
        head_pos: u32,
    ) -> Result<HeadResult> {
        let _ = head_pos;
        if mode == HeadMode::None {
            return mlx_route::read_step(&mut self.kernels, None, health).map(|_| HeadResult::None);
        }
        #[cfg(test)]
        let span = Span::begin("final_head", head_pos, None, Some((x.dtype(), x.shape())));
        let head_in = if mode == HeadMode::LogitsRows {
            x
        } else {
            self.kernels.slice(&x, &[rows - 1, 0], &[rows, 2048])?
        };
        let normalized = self.kernels.rms_norm(&head_in, &self.norm, 1e-6)?;
        let logits = self.kernels.qmm(&normalized, &self.head)?;
        #[cfg(test)]
        span.finish(Some((logits.dtype(), logits.shape())));
        #[cfg(test)]
        let span = Span::begin(
            "head_readback",
            head_pos,
            None,
            Some((logits.dtype(), logits.shape())),
        );
        let result = match mode {
            HeadMode::Greedy(sampler_vocab) => {
                mlx_route::read_greedy_step(&mut self.kernels, &logits, health, sampler_vocab)
                    .map(HeadResult::Greedy)
            }
            HeadMode::Logits => mlx_route::read_step(&mut self.kernels, Some(&logits), health)
                .and_then(|opt| {
                    opt.map(HeadResult::Logits)
                        .ok_or_else(|| step_err("head returned no logits"))
                }),
            HeadMode::LogitsRows => {
                mlx_route::read_step_rows(&mut self.kernels, &logits, health, rows)
                    .map(HeadResult::LogitsRows)
            }
            HeadMode::None => Ok(HeadResult::None),
        };
        #[cfg(test)]
        if result.is_ok() {
            let shape: &[u32] = match mode {
                HeadMode::Greedy(_) => &[1, 1],
                HeadMode::LogitsRows => &[rows, mlx_route::VOCAB],
                _ => &[1, mlx_route::VOCAB],
            };
            span.finish(Some((Dtype::F32, shape)));
        }
        result
    }

    /// Runs M1 row-batched decode across concurrent sessions.
    ///
    /// Batches embedding, norms, QKV/O projections, MoE, and LM head while running
    /// sinks-aware attention per slot on each session's KV plane. Refuses invalid
    /// requests before mutating any state.
    pub(super) fn decode_rows(
        &mut self,
        states: &mut [&mut State],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        if states.is_empty() || states.len() != tokens.len() || u32::try_from(tokens.len()).is_err()
        {
            return Err(EngError::BadRequest(
                "Flint decode_rows input mismatch".into(),
            ));
        }
        let limit = context_limit();
        for (s, &t) in states.iter().zip(tokens) {
            check_step_inputs(s, &[t], limit, 1)?;
        }
        for s in states.iter_mut() {
            s.valid = false;
        }
        let HeadResult::LogitsRows(rows) = self.forward(states, tokens, HeadMode::LogitsRows)?
        else {
            return Err(step_err("unexpected batched decode result"));
        };
        for s in states.iter_mut() {
            s.valid = true;
        }
        Ok(rows)
    }
}

fn step_err(message: &str) -> EngError {
    EngError::Backend {
        operation: "flint step",
        message: message.into(),
    }
}

/// Rejects invalid state, out-of-range tokens, and row counts past `limit`.
pub(super) fn check_step_inputs(
    state: &State,
    tokens: &[u32],
    limit: u32,
    rows: u32,
) -> Result<()> {
    if !state.valid {
        return Err(EngError::BadRequest("Flint state needs reset".into()));
    }
    if tokens.iter().any(|&t| t >= mlx_route::VOCAB) {
        return Err(EngError::BadRequest("Flint token exceeds vocab".into()));
    }
    ChunkCachePlan::new(0, state.pos, rows, limit).map(|_| ())
}

fn attend_projected_row(
    k: &mut MlxKernels,
    w: &Layer,
    [q, keys, values]: [&ExecutionTensor; 3],
    held: &mut Option<Plane>,
    plan: &ChunkCachePlan,
    chain: bool,
) -> Result<(ExecutionTensor, Option<super::mlx_state::ChunkGuard>)> {
    let (q, keys, values) = (
        split_heads(k, q, 32)?,
        split_heads(k, keys, 4)?,
        split_heads(k, values, 4)?,
    );
    #[cfg(test)]
    if wanted(plan.step.debug_layer, plan.p0) {
        let (pre_q, pre_k) =
            precision_native::normalize_qk(k, (&q, &keys), (&w.q_norm, &w.k_norm), None)?;
        capture((plan.step.debug_layer, plan.p0), "q-pre", k, &pre_q)?;
        capture((plan.step.debug_layer, plan.p0), "k-pre", k, &pre_k)?;
    }
    let rope = plan.step.rope.map(|_| plan.p0);
    let (q, keys) = precision_native::normalize_qk(k, (&q, &keys), (&w.q_norm, &w.k_norm), rope)?;
    #[cfg(test)]
    {
        capture((plan.step.debug_layer, plan.p0), "q-post", k, &q)?;
        capture((plan.step.debug_layer, plan.p0), "k-post", k, &keys)?;
        capture((plan.step.debug_layer, plan.p0), "sink", k, &w.sink)?;
    }
    #[cfg(test)]
    let sub = Span::begin(
        "attn_prepare",
        plan.p0,
        Some(plan.step.debug_layer),
        Some((keys.dtype(), keys.shape())),
    );
    let (union_keys, union_values, guard) =
        Plane::prepare_chunk(k, held, plan, &keys, &values, chain)?;
    #[cfg(test)]
    sub.finish(Some((union_keys.dtype(), union_keys.shape())));
    let slots = union_keys.shape()[1];
    let q = k.reshape(&q, &[1, 32, plan.rows, 128])?;
    let keys = k.reshape(&union_keys, &[1, 4, slots, 128])?;
    let values = k.reshape(&union_values, &[1, 4, slots, 128])?;
    let window = rope.map(|_| WINDOW);
    let key_origin = if window.is_some() {
        plan.p0.saturating_sub(WINDOW - 1)
    } else {
        0
    };
    let output = k.shared_attention(SharedAttention {
        q: &q,
        kv: KvBlock::Float {
            keys: &keys,
            values: &values,
        },
        query_start: plan.p0,
        key_origin,
        window,
        sinks: Some(&w.sink),
        scale: 1.0 / 128.0_f32.sqrt(),
    })?;
    if chain {
        Plane::commit_chunk_chained(k, held, guard, &union_keys, &union_values)?;
        return Ok((merge_heads(k, &output)?, None));
    }
    Ok((merge_heads(k, &output)?, Some(guard)))
}

fn attention_rows(
    k: &mut MlxKernels,
    w: &Layer,
    x: &ExecutionTensor,
    planes: &mut [&mut Option<Plane>],
    plans: &[ChunkCachePlan],
    chain: bool,
) -> Result<ExecutionTensor> {
    #[cfg(test)]
    let p0 = plans[0].p0;
    #[cfg(test)]
    let dbg_layer = plans[0].step.debug_layer;
    #[cfg(test)]
    let qkv_span = Span::begin(
        "attn_qkv",
        p0,
        Some(dbg_layer),
        Some((x.dtype(), x.shape())),
    );
    let (q, keys, values) = (k.qmm(x, &w.q)?, k.qmm(x, &w.k)?, k.qmm(x, &w.v)?);
    #[cfg(test)]
    if planes.len() == 1 {
        capture((dbg_layer, p0), "q-projection", k, &q)?;
        capture((dbg_layer, p0), "k-projection", k, &keys)?;
        capture((dbg_layer, p0), "v-projection", k, &values)?;
    }
    #[cfg(test)]
    qkv_span.finish(Some((keys.dtype(), keys.shape())));
    #[cfg(test)]
    let sdpa_span = Span::begin(
        "attn_sdpa",
        p0,
        Some(dbg_layer),
        Some((q.dtype(), q.shape())),
    );
    let (output, guards) = if planes.len() == 1 {
        let (out, g) =
            attend_projected_row(k, w, [&q, &keys, &values], planes[0], &plans[0], chain)?;
        (out, vec![g])
    } else {
        let (qw, kw, vw) = (q.shape()[1], keys.shape()[1], values.shape()[1]);
        let n = planes.len();
        let (mut outs, mut gs) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for (slot, (held, plan)) in planes.iter_mut().zip(plans.iter()).enumerate() {
            let s = slot as u32;
            let (qs, ks, vs) = (
                k.slice(&q, &[s, 0], &[s + 1, qw])?,
                k.slice(&keys, &[s, 0], &[s + 1, kw])?,
                k.slice(&values, &[s, 0], &[s + 1, vw])?,
            );
            let (out, g) = attend_projected_row(k, w, [&qs, &ks, &vs], held, plan, false)?;
            outs.push(out);
            gs.push(g);
        }
        let refs: Vec<_> = outs.iter().collect();
        (k.concatenate(&refs, 0)?, gs)
    };
    #[cfg(test)]
    if planes.len() == 1 {
        capture((dbg_layer, p0), "attention-out", k, &output)?;
    }
    #[cfg(test)]
    sdpa_span.finish(Some((output.dtype(), output.shape())));
    #[cfg(test)]
    let oproj_span = Span::begin(
        "attn_oproj",
        p0,
        Some(dbg_layer),
        Some((output.dtype(), output.shape())),
    );
    #[cfg(test)]
    let oqmm_span = Span::begin(
        "attn_oproj_qmm",
        p0,
        Some(dbg_layer),
        Some((output.dtype(), output.shape())),
    );
    let projected = k.qmm(&output, &w.o)?;
    #[cfg(test)]
    oqmm_span.finish(Some((projected.dtype(), projected.shape())));
    #[cfg(test)]
    let commit_span = Span::begin(
        "attn_commit",
        p0,
        Some(dbg_layer),
        Some((projected.dtype(), projected.shape())),
    );
    for (held, g) in planes.iter_mut().zip(guards) {
        if let Some(g) = g {
            Plane::commit_chunk(k, held, g, &projected)?;
        }
    }
    #[cfg(test)]
    commit_span.finish(Some((projected.dtype(), projected.shape())));
    #[cfg(test)]
    oproj_span.finish(Some((projected.dtype(), projected.shape())));
    Ok(projected)
}

fn split_heads(k: &mut MlxKernels, x: &ExecutionTensor, heads: u32) -> Result<ExecutionTensor> {
    let &[rows, _] = x.shape() else {
        return Err(EngError::BadRequest(
            "Flint projection must be [T,H*D]".into(),
        ));
    };
    let x = k.reshape(x, &[rows, heads, 128])?;
    k.transpose(&x, &[1, 0, 2])
}

fn merge_heads(k: &mut MlxKernels, x: &ExecutionTensor) -> Result<ExecutionTensor> {
    let &[1, 32, rows, 128] = x.shape() else {
        return Err(EngError::BadRequest(
            "Flint attention must be [1,32,T,128]".into(),
        ));
    };
    let x = k.reshape(x, &[32, rows, 128])?;
    let x = k.transpose(&x, &[1, 0, 2])?;
    k.reshape(&x, &[rows, 4096])
}

fn ffn(
    k: &mut MlxKernels,
    w: &Ffn,
    x: &ExecutionTensor,
) -> Result<(ExecutionTensor, Option<ExecutionTensor>)> {
    match w {
        Ffn::Dense(w) => Ok((w.apply(k, x)?, None)),
        Ffn::Moe {
            router,
            routed,
            shared,
        } => {
            // pp attribution subs (test builds): ffn carries no position, so
            // these spans carry pos 0 + no layer; the analyzer keys them by
            // stage name only.
            #[cfg(test)]
            let span = Span::begin("ffn_router", 0, None, Some((x.dtype(), x.shape())));
            let logits = k.mm(x, router)?;
            let route = mlx_route::select(k, &logits)?;
            #[cfg(test)]
            stage_fence(k, "ffn_router", route.ids.ids())?;
            #[cfg(test)]
            span.finish(Some((logits.dtype(), logits.shape())));
            #[cfg(test)]
            let span = Span::begin("ffn_experts", 0, None, Some((x.dtype(), x.shape())));
            let (rows, shared_in_flight) = match routed {
                Routed::Resident(weights) => (grouped_experts(k, weights, x, &route.ids)?, None),
                Routed::Disk {
                    source,
                    stem,
                    cache,
                    staging,
                } => stage_disk_experts(
                    k,
                    source,
                    stem,
                    x,
                    &route.ids,
                    Some(shared),
                    *staging,
                    cache.as_deref(),
                )?,
            };
            #[cfg(test)]
            span.finish(Some((rows.dtype(), rows.shape())));
            #[cfg(test)]
            let span = Span::begin("ffn_shared", 0, None, Some((x.dtype(), x.shape())));
            let shared = match shared_in_flight {
                Some(output) => output,
                None => shared.apply(k, x)?,
            };
            #[cfg(test)]
            stage_fence(k, "ffn_shared", &shared)?;
            #[cfg(test)]
            span.finish(Some((shared.dtype(), shared.shape())));
            let out = precision_native::combine(k, &rows, &route.weights, &shared)?;
            Ok((out, Some(route.health)))
        }
    }
}

#[cfg(test)]
pub(super) fn disk_experts(
    k: &mut MlxKernels,
    source: &super::weights::FlintCheckpoint,
    stem: &str,
    x: &ExecutionTensor,
    ids: &BoundedIndices,
    pipeline: bool,
) -> Result<ExecutionTensor> {
    let staging = crate::family::prefill::mlx::StagingReads {
        read_runs: false,
        overlap: pipeline,
        positioned: false,
    };
    stage_disk_experts(k, source, stem, x, ids, None, staging, None).map(|(rows, _)| rows)
}

#[allow(clippy::too_many_arguments)] // the staging inputs of one layer, passed once by each caller
fn stage_disk_experts(
    k: &mut MlxKernels,
    source: &super::weights::FlintCheckpoint,
    stem: &str,
    x: &ExecutionTensor,
    ids: &BoundedIndices,
    shared: Option<&SwiGlu>,
    staging: crate::family::prefill::mlx::StagingReads,
    cache: Option<&std::cell::RefCell<LayerExpertCache>>,
) -> Result<(ExecutionTensor, Option<ExecutionTensor>)> {
    let pipeline = expert_pipeline_flagged(staging);
    let cache = cache.filter(|_| x.shape()[0] == 1);
    let host = k.readback(ids.ids())?;
    // The router results are available now. The shared expert only needs
    // the same input and can run while the host stages the routed experts.
    let shared = shared
        .filter(|_| pipeline || cache.is_some())
        .map(|shared| {
            let output = shared.apply(k, x)?;
            crate::family::prefill::mlx::submit_shared_expert(k, output)
        })
        .transpose()?;
    let selected = host_expert_ids(&host)?;
    // Preserve the group order while remapping the expert IDs into the compact stack.
    use crate::family::prefill::mlx::{local_expert_ids, sorted_expert_ids};
    let experts = sorted_expert_ids(&selected);
    if let Some(cache) = cache.filter(|_| experts.len() == 6)
        && let Ok(route) = <&[u32; 6]>::try_from(selected.as_slice())
    {
        let rows = cache.borrow_mut().evaluate(k, source, x, route)?;
        #[cfg(feature = "native-fault-qualification")]
        trace_expert_accesses(stem, 1, &experts);
        return Ok((rows, shared));
    }
    let remapped = local_expert_ids(&selected, &experts)?
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let local = Tensor::try_from_host(Dtype::U32, host.shape().to_vec(), remapped)?;
    let (stack, local, _pages) = if pipeline {
        let coalesce_reads = expert_read_runs(staging).coalesce(x.shape()[0]);
        let (stack, local, pages) =
            SwiGlu::load_expert_pages(k, source, stem, &experts, &local, coalesce_reads)?;
        (stack, local, Some(pages))
    } else {
        let (stack, local) = SwiGlu::load_experts(k, source, stem, &experts, &local)?;
        (stack, local, None)
    };
    let local = k.bound_indices(&local, experts.len() as u32)?;
    let rows = grouped_experts(k, &stack, x, &local)?;
    // Retire this layer's staged arrays before opening the next disk bank.
    k.evaluate(&[&rows])?;
    #[cfg(feature = "native-fault-qualification")]
    trace_expert_accesses(stem, x.shape()[0], &experts);
    Ok((rows, shared))
}

fn host_expert_ids(host: &Tensor) -> Result<Vec<u32>> {
    let bytes = host
        .host_bytes()
        .ok_or_else(|| EngError::Checkpoint("Flint expert IDs have no host bytes".into()))?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&bytes| u32::from_le_bytes(bytes))
        .collect())
}

/// The disk path already has the sorted, distinct checkpoint IDs on the host.
/// Recording a completed stage adds no GPU readback and exposes no prompt text.
#[cfg(feature = "native-fault-qualification")]
fn trace_expert_accesses(stem: &str, rows: u32, experts: &[u32]) {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ENABLED.get_or_init(|| {
        std::env::var_os("FIFI_FLINT_EXPERT_TRACE").is_some_and(|value| value == "1")
    }) {
        eprintln!(
            "flint_expert_access {}",
            serde_json::json!({"stem": stem, "rows": rows, "experts": experts})
        );
    }
}

pub(super) fn grouped_experts(
    k: &mut MlxKernels,
    w: &SwiGlu,
    x: &ExecutionTensor,
    ids: &BoundedIndices,
) -> Result<ExecutionTensor> {
    let &[tokens, hidden] = x.shape() else {
        return Err(EngError::BadRequest(
            "Flint expert input must be [T,H]".into(),
        ));
    };
    let pairs = tokens
        .checked_mul(6)
        .ok_or_else(|| EngError::MemoryPlan("Flint expert pair count overflows".into()))?;
    if tokens == 0 || hidden == 0 || pairs > (1 << 24) || ids.ids().shape() != [pairs] {
        return Err(EngError::BadRequest(
            "Flint expert pair geometry is invalid".into(),
        ));
    }
    let keys = k.u32_to_f32(ids.ids())?;
    let order = k.argsort(&keys, 0)?;
    let sorted_ids = k.take_along_axis(ids.ids(), &order, 0)?;
    let sorted_ids = k.bound_indices(&sorted_ids, ids.bound())?;
    let repeated = k.repeat(x, 6, 0)?;
    let sorted_x = k.take(&repeated, &order, 0)?;
    let sorted_x = k.reshape(&sorted_x, &[pairs, 1, hidden])?;
    let output = sorted_expert_pairs(k, w, &sorted_x, &sorted_ids)?;
    // Restore token/rank order before BF16 weighted reduction, not after it.
    let order = k.u32_to_f32(&order)?;
    let inverse = k.argsort(&order, 0)?;
    let ordered = k.take(&output, &inverse, 0)?;
    k.reshape(&ordered, &[tokens, 6, hidden])
}

fn sorted_expert_pairs(
    k: &mut MlxKernels,
    w: &SwiGlu,
    sorted_x: &ExecutionTensor,
    sorted_ids: &BoundedIndices,
) -> Result<ExecutionTensor> {
    let pairs = sorted_x.shape()[0];
    let hidden = sorted_x.shape()[2];
    let gate = k.gather_qmm_sorted_bounded(sorted_x, &w.gate, sorted_ids)?;
    let up = k.gather_qmm_sorted_bounded(sorted_x, &w.up, sorted_ids)?;
    let gate = k.silu(&gate)?;
    let product = k.binary(BinaryOp::Mul, &gate, &up)?;
    #[cfg(test)]
    stage_fence(k, "ffn_gate_up", &product)?;
    let output = k.gather_qmm_sorted_bounded(&product, &w.down, sorted_ids)?;
    let output = k.reshape(&output, &[pairs, hidden])?;
    #[cfg(test)]
    stage_fence(k, "ffn_down", &output)?;
    Ok(output)
}

#[cfg(all(test, feature = "native-fault-qualification"))]
#[path = "mlx_prefill_reuse_fixture.rs"]
mod prefill_reuse_fixture;

#[cfg(test)]
pub(super) fn import_f32(
    k: &mut MlxKernels,
    shape: &[u32],
    values: &[f32],
) -> Result<ExecutionTensor> {
    let host = Tensor::try_from_host(
        Dtype::F32,
        shape.to_vec(),
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )?;
    k.import_tensor(&host)
}

#[cfg(test)]
#[path = "mlx_forward_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "mlx_row_layout_tests.rs"]
mod row_layout_tests;
